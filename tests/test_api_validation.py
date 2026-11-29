from types import SimpleNamespace

import pytest

from lmem.agent_api import create_app, create_server


@pytest.mark.parametrize(("path", "payload"), [
    ("/memory/add", {"text": "a fact", "conversation_id": False}),
    ("/memory/search", {"query": 17}),
    ("/memory/touch", {"search_id": "sr-1", "card_ids": [{}]}),
    ("/memory/forget", {"request": ["a fact"]}),
    ("/memory/forget", {"request": "a fact", "dry_run": 0}),
    ("/memory/forget/confirm", {"token": "tok", "approved_ids": False}),
    ("/memory/delete", {"id": {}}),
    ("/memory/validity", {"id": "card", "active": "false"}),
    ("/chat", {"question": []}),
])
def test_rest_rejects_invalid_field_types_before_calling_memory(monkeypatch, path, payload):
    from fastapi.testclient import TestClient

    monkeypatch.delenv("LMEM_API_TOKEN", raising=False)
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid input reached the memory kernel")

    memory = SimpleNamespace(ingest_text=unexpected, search=unexpected, forget=unexpected,
                             forget_confirm=unexpected, delete_card=unexpected,
                             set_card_validity=unexpected, answer=unexpected)
    with TestClient(create_app(memory)) as client:
        assert client.post(path, json=payload).status_code == 422


def test_rest_servers_keep_their_own_ports(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("LMEM_API_PORT", "8000")
    memory = SimpleNamespace(stats=lambda: {})
    first = create_server(memory, port=8011)
    second = create_server(memory, port=8012)
    with TestClient(first.config.app, base_url="http://127.0.0.1:8011") as client:
        assert client.get("/health").status_code == 200
    with TestClient(second.config.app, base_url="http://127.0.0.1:8012") as client:
        assert client.get("/health").status_code == 200
