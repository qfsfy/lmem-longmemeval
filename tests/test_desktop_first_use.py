"""First-use operations exercise the real desktop HTTP service and local store."""

import json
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
