"""First-use operations exercise the real desktop HTTP service and local store."""

import json
import logging
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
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
    assert request("/api/state")["memory_revision"] == initial["memory_revision"]
    assert not Path(state.store_path).exists()

    created = request("/api/note", {"text": NOTE}, initial["memory_revision"])
    ready = request("/api/state")
    assert ready["running"] and ready["llm"] == "mock" and ready["embed_tier"] == "none"
    assert created["status"] == "inserted" and created["persistent"]
    assert ready["memory_revision"] == created["memory_revision"]
    assert ready["cards"] == 1

    with pytest.raises(HTTPError) as stale:
        request("/api/note", {"text": "内容来自过期页面"}, initial["memory_revision"])
    assert stale.value.code == 409
    assert request("/api/note", {"text": NOTE}, ready["memory_revision"])["status"] == "already_saved"
    state.close()
    request("/api/start", {})
    found = request("/api/records?q=%E5%9B%A2%E5%9B%A2")
    assert [row["content"] for row in found["rows"]] == [NOTE]
    assert found["total"] == 1


def test_saved_note_is_grounded_and_cannot_bypass_forget_on_retry():
    with RuntimeConfig(store_path=":memory:").create_memory() as memory:
        note = memory.save_note(NOTE)
        assert memory.sources.evidence_for(note["id"])[0]["quote"] == NOTE
        assert memory.store.get(note["id"]).subject == "user"
        memory.store.apply_forget("forget-note", [note["id"]], [(note["id"], NOTE)], "")
        assert memory.save_note(NOTE)["status"] == "skipped_tombstone"
        assert memory.search("团团", use_source_excerpts=True) == []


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
    assert request("/api/state")["memory_revision"] == ready["memory_revision"]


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
