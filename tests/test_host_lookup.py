import json
import os
import socket
import stat
import threading
import time

import pytest

from lmem import settings
from lmem.listener import host_lookup
from lmem.listener.config import bind_shared_config
from lmem.runtime import RuntimeConfig


@pytest.fixture
def bound(tmp_path, monkeypatch):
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
        assert host_lookup.try_lookup(root, "codex", "no match") == []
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


def test_concurrent_clients_and_independent_discovery(bound):
    root, _ = bound
    entered = threading.Event()
    release = threading.Event()

    def slow(_prompt):
        entered.set()
        release.wait(2)
        return ["slow"]

    other = host_lookup.start_lookup(root, "codex", lambda _: ["other"])
    busy = host_lookup.start_lookup(root, "codex", slow)
    worker = threading.Thread(target=host_lookup.try_lookup, args=(root, "codex", "one", .15))
    try:
        worker.start()
        assert entered.wait(1)
        start = time.monotonic()
        assert host_lookup.try_lookup(root, "codex", "two", timeout=1) == ["other"]
        assert time.monotonic() - start < 1
        worker.join(timeout=1)
        assert not worker.is_alive()
        busy.close()
        assert host_lookup.try_lookup(root, "codex", "three") == ["other"]
    finally:
        release.set()
        busy.close()
        other.close()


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
