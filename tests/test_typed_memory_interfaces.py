import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from lmem.agent_api import create_app
from lmem.mcp_server import SearchWhitelist, _serve_mcp
from lmem.runtime import RuntimeConfig
from lmem.settings import ConfigValidationError, validate_document


class MemoryStub:
    space = "default"

    def __init__(self):
        self.calls = []

    def search(self, query, k, **options):
        self.calls.append(("search", query, k, options))
        row = {"id": "m1", "kind": "atom", "date": "2024-01-01", "content": "A card", "score": 0.1}
        if options.get("conversation_id"):
            row["memory_type"] = "working"
        return [row]

    def answer(self, question, as_of=None, **options):
        self.calls.append(("answer", question, as_of, options))
        return {"answer": "An answer"}

    def ingest_text(self, text, **options):
        self.calls.append(("ingest", text, options))
        return {}

    def stats(self):
        return {"llm": "mock", "embed": "none"}

    def close(self):
        pass


def test_search_confirmation_touches_each_result_once_under_concurrency():
    whitelist = SearchWhitelist(capacity=1)
    first_write = threading.Event()
    finish_write = threading.Event()
    retry_started = threading.Event()
    retry_finished = threading.Event()
    writes = []

    def touch(ids):
        writes.append(ids)
        first_write.set()
        assert finish_write.wait(3)
        return {"touched": len(ids), "unknown": 0}

    memory = SimpleNamespace(store=SimpleNamespace(touch=touch))
    search_id = whitelist.put(["card"])

    def retry():
        retry_started.set()
        result = whitelist.touch(memory, search_id, ["card"])
        retry_finished.set()
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(whitelist.touch, memory, search_id, ["card"])
        try:
            assert first_write.wait(3)
            second = pool.submit(retry)
            assert retry_started.wait(3)
            retry_finished.wait(0.1)
        finally:
            finish_write.set()
        assert first.result()["touched"] == 1
        assert second.result()["already_touched"] == 1
    assert writes == [["card"]]
    new_search_id = whitelist.put(["card"])
    assert whitelist.touch(memory, search_id, ["card"])["rejected"] == 1
    assert whitelist.touch(memory, new_search_id, ["card"])["touched"] == 1


def test_typed_memory_config_defaults_off_and_enables_the_kernel():
    assert validate_document({})["memory"]["typed_memory"] is False
    with pytest.raises(ConfigValidationError, match="typed_memory"):
        validate_document({"memory": {"typed_memory": "true"}})

    config = RuntimeConfig.from_document({
        "storage": {"path": ":memory:"}, "memory": {"typed_memory": True},
    }, env={})
    with config.create_memory() as memory:
        assert memory.typed_memory is True


def test_rest_reads_use_only_a_supplied_conversation_id(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    monkeypatch.delenv("LMEM_API_TOKEN", raising=False)
    memory = MemoryStub()
    with TestClient(create_app(memory)) as client:
        for route, body in (("/memory/search", {"query": "test"}), ("/chat", {"question": "test"})):
            assert client.post(route, json=body).status_code == 200
            assert client.post(route, json={**body, "conversation_id": "chat-1"}).status_code == 200
            invalid = client.post(route, json={**body, "conversation_id": False})
            assert invalid.status_code == 422
    assert memory.calls == [
        ("search", "test", 8, {}), ("search", "test", 8, {"conversation_id": "chat-1"}),
        ("answer", "test", None, {}), ("answer", "test", None, {"conversation_id": "chat-1"}),
    ]


@pytest.mark.parametrize("conversation_id", ["", "chat-1"])
def test_cli_chat_uses_the_same_conversation_for_writes_and_questions(monkeypatch, conversation_id):
    from lmem import cli

    memory = MemoryStub()
    lines = iter([":m A card", "test", "/quit"])
    monkeypatch.setattr(cli, "_load_env_file", lambda: None)
    monkeypatch.setattr(cli, "make_memory", lambda args: memory)
    monkeypatch.setattr("builtins.input", lambda prompt: next(lines))
    options = {"conversation_id": conversation_id} if conversation_id else {}
    argv = ["chat", "--known-at", "2024-01-01"]
    if conversation_id:
        argv.extend(["--conversation-id", conversation_id])
    assert cli.main(argv) == 0
    assert memory.calls == [
        ("ingest", "A card", options),
        ("answer", "test", None, {"known_at": "2024-01-01", **options}),
    ]


def test_mcp_reads_expose_conversation_context(tmp_path, monkeypatch):
    fastmcp = pytest.importorskip("mcp.server.fastmcp")
    monkeypatch.setenv("LMEM_AGENT", "custom")
    monkeypatch.setenv("LMEM_LISTEN_DIR", str(tmp_path / "listener"))
    memory = MemoryStub()

    class LocalMCP(fastmcp.FastMCP):
        def run(self, *, transport):
            asyncio.run(self.exercise_tools())

        async def exercise_tools(self):
            tools = {tool.name: tool.inputSchema for tool in await self.list_tools()}
            for name in ("search_memory", "answer_question"):
                assert tools[name]["properties"]["conversation_id"]["type"] == "string"
                assert "conversation_id" not in tools[name]["required"]
            await self.call_tool("search_memory", {"query": "test"})
            found = await self.call_tool("search_memory", {"query": "test", "conversation_id": "chat-1"})
            # SDK versions can also return structured content alongside the text result.
            if isinstance(found, tuple):
                found = found[0]
            assert json.loads(found[0].text)["results"][0]["memory_type"] == "working"
            await self.call_tool("answer_question", {"question": "test"})
            await self.call_tool("answer_question", {
                "question": "test", "valid_at": "2024-01-01", "conversation_id": "chat-1",
            })

    _serve_mcp(memory, RuntimeConfig(store_path=":memory:"), ":memory:", LocalMCP)
    assert memory.calls == [
        ("search", "test", 8, {}), ("search", "test", 8, {"conversation_id": "chat-1"}),
        ("answer", "test", None, {}),
        ("answer", "test", None, {"valid_at": "2024-01-01", "conversation_id": "chat-1"}),
    ]
