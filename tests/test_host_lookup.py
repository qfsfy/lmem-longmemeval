import json
import os
import socket
import stat
import threading
from contextlib import ExitStack

import pytest

from lmem import settings
from lmem.listener import host_lookup
from lmem.listener.config import bind_shared_config
from lmem.runtime import RuntimeConfig


@pytest.fixture
def bound(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "profile"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "profile"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "profile"))
    target = tmp_path / "runtime.json"
    root = tmp_path / "listener"
    doc = settings.default_document()
    doc["listener"].update(enabled=True, require_consumer_alive=False)
    doc["listener"]["sources"].update(codex=True)
    settings.save_document(doc, path=target)
    cfg = RuntimeConfig.load({"space": "selected"}, config_path=target)
    bind_shared_config(root, target, space=cfg.space, store_path=cfg.effective_store_path)
    return root, target


def _wait_until_idle(server):
    assert server.busy.acquire(timeout=5), "Lookup server did not finish the preceding request"
    server.busy.release()


def test_warm_result_empty_result_and_revocation(bound):
    root, target = bound
    calls = []

    def lookup(prompt):
        calls.append(prompt)
        return ["a derived fact"] if prompt == "private question" else []

    srv = host_lookup.start_lookup(root, "codex", lookup)
    assert srv
    try:
        assert host_lookup.try_lookup(root, "codex", "private question") == ["a derived fact"]
        _wait_until_idle(srv)
        assert host_lookup.try_lookup(root, "codex", "no match") == []
        _wait_until_idle(srv)
        assert host_lookup.try_lookup(root, "claude-code", "private question") is None
        if os.name != "nt":
            assert stat.S_IMODE(srv.address_file.stat().st_mode) == 0o600
            assert stat.S_IMODE(srv.address_file.parent.stat().st_mode) == 0o700
        assert "private question" not in srv.address_file.read_text(encoding="ascii")
        settings.patch_document({"listener": {"enabled": False}}, path=target)
        assert host_lookup.try_lookup(root, "codex", "revoked") is None
        assert calls == ["private question", "no match"]
    finally:
        srv.close()
    assert not srv.address_file.exists()
    assert host_lookup.try_lookup(root, "codex", "offline") is None


def test_concurrent_clients_and_independent_discovery(bound, monkeypatch):
    root, _ = bound
    entered = threading.Event()
    release = threading.Event()

    def slow(_prompt):
        entered.set()
        release.wait()
        return ["slow"]

    results = []

    def first_lookup():
        results.append(host_lookup.try_lookup(root, "codex", "one", timeout=15))

    with ExitStack() as cleanup:
        # Force the discovery order even on Windows clocks with coarse ticks.
        with monkeypatch.context() as clock:
            clock.setattr(host_lookup.time, "time_ns", lambda: 1)
            other = host_lookup.start_lookup(root, "codex", lambda _: ["other"])
            assert other
            cleanup.callback(other.close)
            clock.setattr(host_lookup.time, "time_ns", lambda: 2)
            busy = host_lookup.start_lookup(root, "codex", slow)
            assert busy
            cleanup.callback(busy.close)
        worker = threading.Thread(target=first_lookup)
        worker.start()
        try:
            assert entered.wait(5)
            assert host_lookup.try_lookup(root, "codex", "two", timeout=5) == ["other"]
        finally:
            release.set()
            worker.join(timeout=5)
        assert not worker.is_alive()
        assert results == [["slow"]]
        busy.close()
        _wait_until_idle(other)
        assert host_lookup.try_lookup(root, "codex", "three") == ["other"]


def test_stale_port_cannot_obtain_prompt(bound):
    root, _ = bound
    directory = host_lookup._directory(root, "codex")
    host_lookup._make_private(directory)
    observed = []
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        (directory / "crashed.json").write_text(json.dumps([listener.getsockname()[1], "29" * 32]),
                                                encoding="ascii")

        def unrelated_service():
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(1)
                observed.append(conn.recv(1000))
                conn.sendall(b"?" * 64)
                observed.append(conn.recv(1000))

        thread = threading.Thread(target=unrelated_service, daemon=True)
        thread.start()
        assert host_lookup.try_lookup(root, "codex", "do not disclose me") is None
        thread.join(timeout=2)
        assert not thread.is_alive()
    assert len(observed[0]) == 32 and observed[1] == b""
