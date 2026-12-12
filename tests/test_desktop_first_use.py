"""First-use operations exercise the real desktop HTTP service and local store."""

import json
import logging
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import pytest

from lmem import apiprofiles, desktop
from lmem.runtime import RuntimeConfig


NOTE = "小猫叫团团，周六打疫苗。"


@pytest.fixture
def fresh_desktop(tmp_path, monkeypatch):
    from systems import config

    monkeypatch.setattr(config, "load_env", lambda *_: None)
    monkeypatch.setattr(apiprofiles, "_STATE", None)
    for key in ("LMEM_SPACE", "LMEM_STORE", "LMEM_LISTEN_DIR", "LMEM_CONFIG", "LMEM_LLM",
                "LMEM_API_KEY", "LMEM_EMBED", "LMEM_EMBED_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("LMEM_DATA_DIR", str(tmp_path))
    state = desktop.State(config_path=tmp_path / "lmem.json")
    monkeypatch.setattr(desktop, "STATE", state)
    with ThreadingHTTPServer(("127.0.0.1", 0), desktop.make_handler()) as server:
        monkeypatch.setattr(desktop, "_bound_port", [server.server_port])
        listener = threading.Thread(target=server.serve_forever)
        listener.start()

        def request(path, body=None, view=None):
            headers = {} if view is None else {"X-LMem-View": view}
            data = None
            if body is not None:
                headers["Content-Type"] = "application/json"
                data = json.dumps(body).encode("utf-8")
            req = Request(f"http://127.0.0.1:{server.server_port}{path}", data, headers)
            with urlopen(req, timeout=10) as response:
                return json.load(response)

        try:
            yield state, request
        finally:
            server.shutdown()
            listener.join()
            state.close()


def test_first_use_trial_then_persistent_note_without_a_model(fresh_desktop):
    state, request = fresh_desktop
    initial = request("/api/state")
    assert not initial["running"]
    assert not Path(state.store_path).exists()

    trial = request("/api/try-offline", {})
    assert trial["query"] in trial["result"]
    assert desktop._TRIAL_NOTE not in trial["result"]
    assert request("/api/state")["memory_revision"] == initial["memory_revision"]
    assert not Path(state.store_path).exists()

    created = request("/api/note", {"text": NOTE}, initial["memory_revision"])
    ready = request("/api/state")
    assert ready["running"] and ready["llm"] == "mock" and ready["embed_tier"] == "none"
    assert created["status"] == "inserted" and created["persistent"]
    assert "团团" in created["content"] and "周六" in created["content"]
    assert NOTE not in json.dumps(created, ensure_ascii=False)
    assert ready["memory_revision"] == created["memory_revision"]
    assert ready["cards"] == 1

    with pytest.raises(HTTPError) as stale:
        request("/api/note", {"text": "内容来自过期页面"}, initial["memory_revision"])
    assert stale.value.code == 409
    assert request("/api/note", {"text": NOTE}, ready["memory_revision"])["status"] == "already_saved"
    state.close()
    request("/api/start", {})
    for keyword in ("", "团团", "周六"):
        found = request("/api/records?q=" + quote(keyword))
        assert [row["content"] for row in found["rows"]] == [created["content"]]
        assert NOTE not in json.dumps(found, ensure_ascii=False)
        assert found["total"] == 1


def test_unrecognized_manual_note_is_archived_without_a_visible_card(fresh_desktop, monkeypatch):
    from systems import write

    monkeypatch.setattr(write, "invalidate_session_cache", lambda _: 0)
    state, request = fresh_desktop
    original = "也许明天会下雨？"
    out = request("/api/note", {"text": original})
    assert out["status"] == "archived_only" and not out["id"]
    assert original not in json.dumps(out, ensure_ascii=False)
    state.memory.source_excerpts = True
    assert not request("/api/records")["rows"]
    assert not request("/api/records?q=" + quote("下雨"))["rows"]
    target = {"session_id": out["session_id"]}
    route = "/api/session/purge"
    preview = request(route, target, out["memory_revision"])
    assert original not in json.dumps(preview, ensure_ascii=False)
    assert preview["counts"]["source_messages"] == 1 and preview["counts"]["cards"] == 0
    assert request(route, target)["counts"]["source_messages"] == 1
    request(route, {**target, "execute": True}, out["memory_revision"])
    assert request(route, target)["counts"]["source_messages"] == 0


def test_desktop_type_filter_applies_before_recent_record_limit(fresh_desktop):
    from lmem.memory.schema import MemoryCard

    state, request = fresh_desktop
    request("/api/start", {})
    state.memory.store.add_card(MemoryCard(id="old", session_id="s", content="Old note", kind="note"))
    for i in range(51):
        state.memory.store.add_card(MemoryCard(id=f"recent-{i}", session_id="s",
                                               content=f"Fact {i}", kind="fact"))
    assert len(request("/api/records")["rows"]) == 50
    found = request("/api/records?kind=note")
    assert found["total"] == 52
    assert [row["id"] for row in found["rows"]] == ["old"]


def test_saved_note_is_grounded_and_cannot_bypass_forget_on_retry():
    with RuntimeConfig(store_path=":memory:").create_memory() as memory:
        note = memory.save_note(NOTE)
        assert memory.sources.evidence_for(note["id"])[0]["quote"] == NOTE
        assert memory.store.get(note["id"]).subject == "user"
        memory.store.apply_forget("forget-note", [note["id"]], [(note["id"], NOTE)], "")
        assert memory.save_note(NOTE)["status"] == "skipped_tombstone"
        assert memory.search("团团", use_source_excerpts=True) == []


def test_desktop_profile_catalog_before_save_and_while_editing(fresh_desktop, monkeypatch):
    from systems import model_catalog

    _, request = fresh_desktop
    calls = []

    def catalog(url, headers, timeout):
        calls.append((url, headers.get("Authorization")))
        return {"data": [{"id": "chat-b"}, {"id": "chat-a"}]}

    monkeypatch.setattr(model_catalog, "_request_json", catalog)
    root = "https://gateway.test/v1"
    draft = {"protocol": "openai_responses", "base_url": root + "/responses",
             "purpose": "llm", "original": None, "api_key": "profile-key"}
    path = "/api/profiles/models"
    initial = request(path, {"draft": draft})
    assert initial["models"] == ["chat-a", "chat-b"]
    assert calls.pop() == (root + "/models", "Bearer profile-key")

    request("/api/profiles", {"original": None, "profile": {
        "name": "reader", "protocol": draft["protocol"], "base_url": root,
        "model": initial["models"][1], "api_key": draft["api_key"],
    }})
    editing = {**draft, "original": "reader", "api_key": ""}
    result = request(path, {"draft": editing})
    assert result["models"] == initial["models"] and "profile-key" not in json.dumps(result)
    assert calls.pop() == (root + "/models", "Bearer profile-key")

    for changed in ({"clear_api_key": True}, {"base_url": "https://other.test/v1"},
                    {"protocol": "openai"}, {"original": None}):
        request(path, {"draft": {**editing, **changed}})
        assert calls.pop()[1] is None


def test_desktop_requests_keep_client_and_conflict_statuses(fresh_desktop):
    _, request = fresh_desktop
    cases = (
        ("/api/ask", [], 400),
        ("/api/ask", {"question": 42}, 400),
        ("/api/ask", {"question": "回忆会议", "as_of": "2026-02-30"}, 400),
        ("/api/ask", {"question": "回忆会议"}, 409),
        ("/api/config/validate", {"document": {"version": "invalid"}}, 400),
        ("/api/config", {"revision": "stale", "document": {}}, 409),
        ("/api/listen/install", {"agent": "unknown"}, 400),
        ("/api/onboarding/status?agent=unsupported", None, 400),
        ("/api/session/purge", {"session_id": ""}, 400),
        ("/api/forget/preview", {"request": "我的笔记", "request_type": []}, 400),
        ("/api/forget/confirm", {"token": "local", "approved_ids": [{}]}, 400),
        ("/api/forget/restore", {"request_id": {}}, 400),
    )
    for path, body, status in cases:
        with pytest.raises(HTTPError) as failed:
            request(path, body)
        with failed.value as response:
            assert response.code == status
            assert json.load(response)["error"]


def test_desktop_service_failures_are_logged_without_leaking_details(fresh_desktop, monkeypatch, caplog):
    from lmem import autoconfig, settings
    from lmem.listener.fileops import LockTimeout
    from lmem.memory.store import DatabaseBusy

    state, request = fresh_desktop
    config = request("/api/config")
    detail = "private credential from the failed service"

    def busy(*_args):
        raise DatabaseBusy(detail)

    def unexpected(*_args, **_kwargs):
        raise ValueError(detail)

    def locked(*_args, **_kwargs):
        raise LockTimeout(detail)

    monkeypatch.setattr(state, "start", busy)
    monkeypatch.setattr(state, "records", busy)
    monkeypatch.setattr(state, "snapshot", unexpected)
    monkeypatch.setattr(state, "test_connection", unexpected)
    monkeypatch.setattr(autoconfig, "connect", unexpected)
    monkeypatch.setattr(settings, "file_lock", locked)
    cases = (
        ("/api/start", {}, 503),
        ("/api/records", None, 503),
        ("/api/config", config, 503),
        ("/api/agents/connect", {"agent": "codex"}, 500),
        ("/api/test", {}, 500),
        ("/api/state?token=private-query", None, 500),
    )
    with caplog.at_level(logging.WARNING, logger=desktop.__name__):
        for path, body, status in cases:
            with pytest.raises(HTTPError) as failed:
                request(path, body)
            with failed.value as response:
                assert response.code == status
                assert detail not in json.load(response)["error"]
    assert "POST /api/start" in caplog.text and "DatabaseBusy" in caplog.text
    assert "POST /api/config" in caplog.text and "LockTimeout" in caplog.text
    assert "GET /api/state" in caplog.text and "ValueError" in caplog.text
    assert detail not in caplog.text and "private-query" not in caplog.text


def test_desktop_start_reports_source_policy_conflict(fresh_desktop):
    _, request = fresh_desktop
    request("/api/start", {})
    ready = request("/api/state")
    config = request("/api/config")
    config["document"]["memory"]["derived_only"] = True
    request("/api/config", config)

    with pytest.raises(HTTPError) as failed:
        request("/api/start", {})
    with failed.value as response:
        assert response.code == 409
        assert "空间" in json.load(response)["error"]
    running = request("/api/state")
    assert running["memory_revision"] == ready["memory_revision"]
    assert not running["derived_only"] and running["configured_derived_only"]


@pytest.mark.parametrize(("route", "agent", "filename", "contents", "hint"), [
    ("custom", "", "mcp.json", '{"token":"private-assistant-credential","mcpServers":[]}', "mcpServers"),
    ("custom", "", "mcp.json", '{"token":"private-assistant-credential","mcpServers":}', "JSON"),
    ("connect", "claude-code", "claude.json", '{"token":"private-assistant-credential","mcpServers":7}', "mcpServers"),
    ("connect", "codex", "config.toml", 'token = "private-assistant-credential"\n[broken', "TOML"),
    ("disconnect", "claude-code", "claude.json", '{"token":"private-assistant-credential"', "JSON"),
])
def test_desktop_reports_repairable_assistant_config_errors(
        fresh_desktop, tmp_path, monkeypatch, caplog, route, agent, filename, contents, hint):
    from lmem import autoconfig

    _, request = fresh_desktop
    path = tmp_path / filename
    path.write_text(contents, encoding="utf-8")
    original = path.read_bytes()
    monkeypatch.setattr(autoconfig, "agent_config_path", lambda _: path)
    body = {"path": str(path)} if route == "custom" else {"agent": agent}

    with pytest.raises(HTTPError) as failed:
        request("/api/agents/" + route, body)
    with failed.value as response:
        assert response.code == 400
        error = json.load(response)["error"]
        assert hint in error and "请" in error
        assert "private-assistant-credential" not in error
    assert "private-assistant-credential" not in caplog.text
    assert path.read_bytes() == original
    assert not list(tmp_path.glob(filename + ".bak-*"))


def _archive_and_fact(memory):
    """An opt-in raw passage and an unrelated, independently searchable fact."""
    from lmem.memory.schema import MemoryCard, Session, Turn

    memory.source_excerpts = True
    memory.capture_source_session(Session("archive", "2026-01-04", [
        Turn("user", "Telescope message with raw-only-98421 details.")
    ]))
    memory.store.add_card(MemoryCard(id="visible", session_id="facts", valid_from="2026-01-06",
                                     kind="profile", predicate="likes", value="blue compass",
                                     content="likes: blue compass"))
    assert any(row["kind"] == "source_excerpt" for row in memory.search("Telescope"))


def test_desktop_typed_setting_and_scoped_fact_answer(fresh_desktop):
    state, request = fresh_desktop
    config = request("/api/config")
    config["document"]["memory"]["typed_memory"] = True
    config["document"]["memory"]["adaptive_retrieval"] = True
    request("/api/config", config)
    request("/api/start", {})
    assert state.memory.typed_memory and not state.memory.source_excerpts
    assert state.memory.adaptive_retrieval
    for cid, value in (("work", "蓝色"), ("home", "红色")):
        request("/api/ingest", {"text": f"我喜欢{value}。", "conversation_id": cid})
    out = request("/api/ask", {"question": "刚才我喜欢什么颜色？", "conversation_id": "work"})
    item, = out["evidence"]
    assert item["memory_type"] == "working" and item["memory_type_label"] == "工作记忆"
    assert "蓝色" in item["content"] and "红色" not in json.dumps(out, ensure_ascii=False)
    assert all(row["memory_type"] == "semantic" for row in request("/api/records")["rows"])
    assert request("/api/records/overview")["counts"]["profile"] == 2


def test_desktop_records_answers_and_forget_review_show_only_facts(fresh_desktop):
    state, request = fresh_desktop
    request("/api/start", {})
    _archive_and_fact(state.memory)
    overview = request("/api/records/overview")
    assert overview["profile"][0]["content"] == "用户 · 喜欢：blue compass"
    assert "raw-only-98421" not in json.dumps(overview)
    assert not state.memory.adaptive_retrieval
    for path in ("/api/records", "/api/records?q=compass"):
        records = request(path)
        assert [r["content"] for r in records["rows"]] == ["用户 · 喜欢：blue compass"]
        assert records["rows"][0]["memory_type"] == "semantic"
    answer = request("/api/ask", {"question": "blue compass"})
    assert "喜欢：blue compass" in answer["evidence"][0]["content"]
    assert "喜欢：blue compass" in answer["answer"]
    assert answer["evidence"][0]["memory_type"] == "semantic"
    assert not state.memory.typed_memory
    assert not request("/api/records?q=Telescope")["rows"]
    answer = request("/api/ask", {"question": "Telescope"})
    assert "raw-only-98421" not in json.dumps(answer)
    assert all(item["kind"] != "source_excerpt" for item in answer.get("evidence", []))
    assert state.memory.source_excerpts  # UI requests must not change other clients' policy.
    plan = request("/api/forget/preview", {"request": "forget my blue compass"})
    assert plan["selected"][0]["content"] == "用户 · 喜欢：blue compass"
    assert "request" not in plan and "evidence_span" not in plan["selected"][0]
    assert request("/api/forget/confirm", {"token": plan["token"], "approved_ids": ["visible"],
                                            "approval_hash": plan["approval_hash"]})["status"] == "executed"


def test_gradio_records_and_chat_exclude_opted_in_archive(fresh_desktop, monkeypatch):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    gr = pytest.importorskip("gradio")
    from lmem.ui.app import launch

    state, request = fresh_desktop
    request("/api/start", {})
    _archive_and_fact(state.memory)

    def check(blocks, **kwargs):
        handlers = {f.name: f.fn for f in blocks.fns.values()}
        rows, _ = handlers["refresh_table"]("compass")
        assert rows[0][0] == "用户 · 喜欢：blue compass"
        assert "语义记忆" in rows[0][3]
        assert not handlers["refresh_table"]("Telescope")[0]
        result = handlers["do_chat"]("Telescope", "", "", "", [])
        assert "raw-only-98421" not in json.dumps(result)
        assert state.memory.source_excerpts

    monkeypatch.setattr(gr.Blocks, "launch", check)
    launch(state.memory)


def test_ui_localizes_fact_labels_without_losing_qualifiers():
    from lmem.memory.facts import fact_text
    from lmem.memory.schema import MemoryCard
    from lmem.ui import fact_display

    props = dict(predicate="likes", subject="Lin", assertion_type="negated",
                 condition="有客人时", scope="project:Home")
    card = MemoryCard(kind="atom", value="茶", event_time="2026-02",
                      content=fact_text(dict(**props, object="茶", date="2026-02")), **props)
    display = fact_display(card)
    for detail in ("Lin", "否定", "喜欢：茶", "有客人时", "项目：Home", "2026-02"):
        assert detail in display["content"]

    props = dict(predicate="recommendation", subject="assistant", assertion_type="assistant_statement")
    card = MemoryCard(kind="note", value="喝水", content=fact_text(
        dict(**props, object="喝水", time_precision="unknown")), **props)
    display = fact_display(card)
    assert display["memory_type"] == "episodic"
    assert display["content"] == "助手陈述 · 建议：喝水（时间未明）"
