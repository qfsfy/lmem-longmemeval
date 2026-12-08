from __future__ import annotations

import json
import asyncio
import os
import sys

import pytest

from lmem import settings
from lmem.listener.config import bind_shared_config
from lmem.listener.recall import recall_context, recall_status, record_mcp_usage
from lmem.listener.service import ListenerService, _new_file_state
from lmem.runtime import RuntimeConfig


def test_native_lookup_is_bound_and_does_not_store_queries_in_receipts(tmp_path, monkeypatch):
    target, root = tmp_path / "runtime.json", tmp_path / "listener"
    doc = settings.default_document()
    doc["listener"].update(enabled=True, require_consumer_alive=False)
    doc["listener"]["sources"]["codex"] = True
    settings.save_document(doc, path=target)
    cfg = RuntimeConfig.load({"space": "selected"}, config_path=target)
    bind_shared_config(root, target, space=cfg.space, store_path=cfg.effective_store_path)
    with cfg.create_memory() as memory:
        memory.ingest_text("I adopted a corgi named Maple.")
    # The assistant process can select a different space. The installed hook cannot.
    monkeypatch.setenv("LMEM_SPACE", "elsewhere")
    prompt = "What was the corgi I adopted named?"
    context = recall_context(root, "codex", "new-session", prompt)
    assert "Maple" in context
    status = recall_status(root, "codex")
    assert status["last_recall_at"] and status["returned_cards"] == 1
    receipt = (root / "activity" / "codex-recall.json").read_text(encoding="utf-8")
    assert set(json.loads(receipt)) == {"at", "returned_cards"}
    assert not recall_context(root, "claude-code", "new-session", prompt)
    assert not recall_context(root, "codex", "new-session", "quasar beryllium xylophone")
    settings.patch_document({"listener": {"enabled": False}}, path=target)
    assert not recall_context(root, "codex", "new-session", prompt)


def test_probe_does_not_count_as_an_assistant_read(tmp_path, monkeypatch):
    monkeypatch.setenv("LMEM_ONBOARD_PROBE", "1")
    record_mcp_usage(tmp_path, "codex", "read")
    assert not recall_status(tmp_path, "codex")["last_mcp_read_at"]
    monkeypatch.delenv("LMEM_ONBOARD_PROBE")
    record_mcp_usage(tmp_path, "codex", "read")
    assert recall_status(tmp_path, "codex")["last_mcp_read_at"]


def test_automatic_stdio_client_consumes_while_desktop_is_closed(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from lmem.listener import alive, spool
    from lmem.listener.host_lookup import try_lookup
    monkeypatch.setenv("HOME", str(tmp_path / "profile"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "profile"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "profile"))
    target = tmp_path / "lmem.json"
    doc = settings.default_document()
    doc["listener"]["enabled"] = doc["listener"]["sources"]["codex"] = True
    settings.save_document(doc, path=target)
    cfg = RuntimeConfig.load(config_path=target, env={})
    root = cfg.listen_root(env={})
    block = StdioServerParameters(command=sys.executable, args=["-m", "lmem.mcp_server"],
        env={**os.environ, "LMEM_CONFIG": str(target), "LMEM_LISTEN_DIR": str(root),
             "LMEM_AGENT": "codex", "LMEM_SPACE": "default", "LMEM_ASSISTANT_AUTOMATIC": "1",
             "LMEM_ONBOARD_PROBE": "0"})

    async def exercise():
        with open(os.devnull, "w") as errlog:
            async with stdio_client(block, errlog=errlog) as streams, ClientSession(*streams) as session:
                await session.initialize()
                assert alive.is_fresh(root)
                meta = {"agent": "codex", "channel": "hook", "session_id": "first"}
                assert spool.append_event_result(root, {**meta, "event": "user_prompt",
                    "prompt": "I adopted a corgi named Rowan."}, from_hook=True).accepted
                assert spool.append_event_result(root, {**meta, "event": "stop",
                    "assistant": "Okay.", "auto_memory": True}, from_hook=True).accepted
                for _ in range(60):
                    reply = await session.call_tool("search_memory", {"query": "corgi I adopted"})
                    if "Rowan" in reply.content[0].text:
                        break
                    await asyncio.sleep(0.2)
                assert "Rowan" in reply.content[0].text
                query = "What was the corgi I adopted named?"
                assert any("Rowan" in fact for fact in try_lookup(root, "codex", query))
                assert "Rowan" in recall_context(root, "codex", "another-session", query)
    asyncio.run(exercise())


@pytest.mark.parametrize("agent,channel,automatic,ready", [
    ("claude-code", "hook", True, True), ("codex", "hook", True, True),
    ("codex", "hook", False, False), ("custom", "hook", True, False),
    ("codex", "rest", True, False)])
def test_only_automatic_completed_turn_can_flush_a_short_batch(tmp_path, agent, channel, automatic, ready):
    service = ListenerService(tmp_path, ingest_fn=lambda _: {})
    state = _new_file_state(f"{agent}__s.jsonl")
    props = {"agent": agent, "session_id": "s", "channel": channel, "ts": "2026-01-01T00:00:00"}
    service._fold_events(state, [{**props, "event": "user_prompt", "prompt": "Hello"}])
    assert service._select_batch(state, 5) is None
    service._fold_events(state, [{**props, "event": "stop", "assistant": "Hi", "auto_memory": automatic}])
    assert bool(service._select_batch(state, 5)) is ready


@pytest.mark.parametrize("bm25,cosine,expect", [
    (0.2999, 0.3499, False), (0.3, 0.0, True), (0.0, 0.35, True)])
def test_host_and_product_share_signal_boundary(monkeypatch, bm25, cosine, expect):
    from systems import retrieval
    from systems.interactive import InteractiveMemory
    with InteractiveMemory() as memory:
        memory.ingest_text("I adopted a corgi named Reed.")
        card = memory.store.all_cards()[0]
        def candidates(*args, **kwargs):
            return retrieval.Evidence(cards=[card], bm25_top=bm25, cos_top=cosine,
                                      info={"qtype": "single_session_user"})
        monkeypatch.setattr(retrieval, "hybrid_retrieve", candidates)
        # A ready dummy index permits testing the cosine-only boundary.
        monkeypatch.setattr(memory, "_ensure_index_fresh", lambda: None)
        monkeypatch.setattr(memory, "_ready_index", lambda: None)
        monkeypatch.setattr(memory, "index", object())
        assert bool(memory.recall_for_host("my corgi")) is expect
        assert bool(memory.answer("my corgi")["evidence"]) is expect
