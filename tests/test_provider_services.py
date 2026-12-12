"""Exercise discovery, probes, embeddings and backup routing against local HTTP."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from lmem.runtime import FallbackConfig
from systems.embedders import make_embedder
from systems.health import check_embedding_protocol, check_llm, fallback_available
from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice
from systems.model_catalog import discover_models


@pytest.fixture
def services():
    routes, calls = {}, []

    class Handler(BaseHTTPRequestHandler):
        def handle_request(self):
            size = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(size)) if size else None
            calls.append((self.command, self.path, self.headers, body))
            responder = routes.get(self.path, (404, {"error": "missing endpoint"}))
            code, payload, *extra = responder(body) if callable(responder) else responder
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            for key, value in (extra[0] if extra else {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())

        do_GET = do_POST = handle_request

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", routes, calls
        finally:
            server.shutdown()
            thread.join(timeout=2)


def test_gemini_catalog_pages_and_credential_isolation(services, monkeypatch):
    base, routes, calls = services
    monkeypatch.setenv("PROFILE_SECRET", "fixture-secret")
    first = "/gateway/v1beta/models"
    second = first + "?pageToken=cursor%2F%2B"
    routes[first] = (200, {"models": [{"name": "models/text"}], "nextPageToken": "cursor/+"})
    routes[second] = (200, {"models": [{"name": "models/vector"}]})
    result = discover_models("gemini", base + "/gateway/v1beta", "ENV:PROFILE_SECRET")
    assert result["models"] == ["text", "vector"]
    assert [c[1] for c in calls] == [first, second]
    assert all(c[2]["x-goog-api-key"] == "fixture-secret" and not c[2]["Authorization"] for c in calls)
    routes[second] = (403, {"error": "access denied for fixture-secret"})
    result = discover_models("gemini", base + "/gateway/v1beta", "ENV:PROFILE_SECRET")
    assert result["partial"] and result["models"] == ["text"] and "fixture-secret" not in str(result)


@pytest.mark.parametrize(("protocol", "base_path", "catalog", "probe", "header", "body_field"), [
    ("openai_responses", "/gateway/v1", "/models", "/responses", "Authorization", "input"),
    ("gemini", "/gateway/v1beta", "/models", "/models/test:generateContent", "x-goog-api-key", "contents"),
    ("ollama", "/gateway", "/api/tags", "/api/chat", "Authorization", "messages"),
    ("anthropic", "/gateway/v1", "/models", "/messages", "x-api-key", "messages"),
])
def test_catalog_and_health_preserve_gateway_prefix(services, protocol, base_path, catalog, probe, header, body_field):
    base, routes, calls = services
    response = {"models": [{"name": "test"}]} if protocol in {"ollama", "gemini"} else {"data": [{"id": "test"}]}
    routes[base_path + catalog] = (200, response)
    routes[base_path + probe] = (200, {})
    assert discover_models(protocol, base + base_path, "explicit")["models"] == ["test"]
    assert check_llm(protocol, base + base_path, "explicit", "test").ok
    assert [call[:2] for call in calls] == [("GET", base_path + catalog), ("POST", base_path + probe)]
    assert all(call[2][header].endswith("explicit") and "explicit" not in call[1] for call in calls)
    assert calls[-1][3][body_field]


@pytest.mark.parametrize("protocol", ["openai", "openai_responses"])
def test_openai_catalog_fallback_is_shared_and_only_for_missing_routes(services, protocol):
    base, routes, calls = services
    routes["/models"] = (200, {"data": [{"id": "chat-b"}, {"id": "chat-a"}, {"id": "chat-b"}]})
    result = discover_models(protocol, base, "explicit")
    assert result["ok"] and result["models"] == ["chat-a", "chat-b"]
    assert [c[:2] for c in calls] == [("GET", "/v1/models"), ("GET", "/models")]
    assert all(c[2]["Authorization"] == "Bearer explicit" for c in calls)

    calls.clear()
    routes["/v1/models"] = (401, {"error": "unauthorized"})
    assert discover_models(protocol, base, "explicit")["status"] == "auth_error"
    assert [c[1] for c in calls] == ["/v1/models"]

    calls.clear()
    assert discover_models(protocol, base + "/private/v1", "explicit")["status"] == "unsupported"
    assert [c[1] for c in calls] == ["/private/v1/models"]


def test_openai_reasoning_health_retry(services):
    base, routes, calls = services
    routes["/v1/chat/completions"] = lambda req: (
        (400, {"error": {"message": "max_tokens is unsupported"}}) if "max_tokens" in req else (200, {}))
    assert check_llm("openai", base, "", "model").ok
    assert [c[3].get("max_completion_tokens") for c in calls] == [None, 1]


@pytest.mark.parametrize("protocol", ["gemini", "ollama"])
@pytest.mark.parametrize("single_only", [False, True])
def test_native_embedding_requests_validate_batches_and_single_fallback(services, protocol, single_only):
    base, routes, calls = services
    url = base + ("/proxy/v1beta" if protocol == "gemini" else "/proxy")
    model = "models/vector" if protocol == "gemini" else "vector:latest"
    if protocol == "gemini":
        def gemini(req):
            assert all(item["model"] == "models/vector" for item in req["requests"])
            vectors = [{"values": [len(item["content"]["parts"][0]["text"]), 1]} for item in req["requests"]]
            return (405, {}) if single_only else (200, {"embeddings": vectors})

        routes["/proxy/v1beta/models/vector:batchEmbedContents"] = gemini
        routes["/proxy/v1beta/models/vector:embedContent"] = lambda req: (
            200, {"embedding": {"values": [len(req["content"]["parts"][0]["text"]), 1]}})
    else:
        def ollama(req):
            assert req["model"] == model
            batch = req["input"]
            if isinstance(batch, list) and single_only:
                return 422, {"error": "expected string"}
            texts = [batch] if isinstance(batch, str) else batch
            return 200, {"embeddings": [[len(text), 1] for text in texts]}
        routes["/proxy/api/embed"] = ollama
    with make_embedder(protocol, url=url, model=model, api_key="explicit") as embedder:
        assert np.asarray(embedder.embed(["x", "abc"])).tolist() == [[1, 1], [3, 1]]
    assert len(calls) == (3 if single_only else 1)
    assert all("explicit" not in c[1] for c in calls)
    assert all(c[2]["x-goog-api-key"] == "explicit" if protocol == "gemini" else
               c[2]["Authorization"] == "Bearer explicit" for c in calls)
    assert check_embedding_protocol(protocol, url, model, "", timeout=2).ok


@pytest.mark.parametrize(("code", "body"), [
    (200, {"embeddings": []}), (200, {"embeddings": [[1.0], [2.0]]}),
    (200, {"embeddings": [[float("nan")]]}), (200, {"embeddings": [[]]}),
])
def test_invalid_native_vectors_do_not_enter_index(services, code, body):
    base, routes, _ = services
    routes["/api/embed"] = (code, body)
    with make_embedder("ollama", url=base, model="m") as embedder:
        with pytest.raises(ValueError):
            embedder.embed(["a"])


def test_embedding_redirects_and_server_errors_hide_credentials(services):
    base, routes, calls = services
    path = "/v1beta/models/m:batchEmbedContents"
    routes[path] = (307, {}, {"Location": base + "/destination"})
    health = check_embedding_protocol("gemini", base + "/v1beta", "m", "provided-secret", 2)
    assert not health.ok and [c[1] for c in calls] == [path]
    routes[path] = (401, {"error": "x-goog-api-key: provided-secret"})
    health = check_embedding_protocol("gemini", base + "/v1beta", "m", "provided-secret", 2)
    assert health.status == "auth_error" and "provided-secret" not in health.detail


@pytest.mark.parametrize(("protocol", "base_path", "operation", "response"), [
    ("openai_responses", "/gateway/v1", "/responses", {
        "status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": "ready"}]}]}),
    ("gemini", "/gateway/v1beta", "/models/backup:generateContent", {
        "candidates": [{"content": {"parts": [{"text": "ready"}]}, "finishReason": "STOP"}]}),
    ("ollama", "/gateway", "/api/chat", {"message": {"content": "ready"}, "done_reason": "stop"}),
    ("anthropic", "/gateway/v1", "/messages", {"content": [{"type": "text", "text": "ready"}], "stop_reason": "end_turn"}),
])
def test_real_primary_failure_routes_to_configured_backup_protocol(services, protocol, base_path, operation, response):
    base, routes, calls = services
    routes["/api/chat"] = (401, {"error": "primary denied"})
    routes[base_path + operation] = (200, response)
    main = LLMChoice("ollama", "primary", base)
    fallback = FallbackConfig(True, protocol, base + base_path, "backup", "backup-key")
    with InteractiveMemory(llm=main, embed=EmbedChoice(), fallback=fallback) as memory:
        output = memory._complete(task="generate", system="be concise", user="test")
        assert output.text == "ready" and memory.degraded_to == "fallback"
    assert [c[1] for c in calls] == ["/api/chat", base_path + operation]
    assert "backup-key" not in str(calls[0][2]) and "backup-key" in str(calls[1][2])


def test_offline_backup_accepts_no_endpoint_or_credentials():
    with InteractiveMemory(fallback=FallbackConfig(enabled=True, protocol="mock")) as memory:
        cfg = memory._fallback_cfg()
        assert cfg.protocol == "mock" and cfg.base_url == "" and cfg.api_key() is None
        assert type(memory._fallback_backend(cfg)).__name__ == "MockBackend"


def test_explicit_offline_backup_is_independent_of_keys_and_remote_backup_requires_its_reference(monkeypatch):
    for variable in ("LMEM_FALLBACK_URL", "LMEM_FALLBACK_MODEL", "MISSING_BACKUP_KEY"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("LMEM_FALLBACK_PROTOCOL", "mock")
    assert fallback_available()
    monkeypatch.setenv("LMEM_FALLBACK_PROTOCOL", "gemini")
    monkeypatch.setenv("LMEM_FALLBACK_URL", "http://not-contacted.invalid/v1beta")
    monkeypatch.setenv("LMEM_FALLBACK_MODEL", "backup")
    monkeypatch.setenv("LMEM_FALLBACK_API_KEY", "ENV:MISSING_BACKUP_KEY")
    monkeypatch.setenv("GEMINI_API_KEY", "unrelated-host-key")
    assert not fallback_available()
    with InteractiveMemory() as memory:
        assert memory._fallback_cfg() is None


@pytest.mark.parametrize("protocol", ["gemini", "ollama", "openai_responses"])
def test_missing_explicit_connection_reference_never_probes_or_generates(services, protocol, monkeypatch):
    base, _, calls = services
    monkeypatch.delenv("MISSING_EXPLICIT", raising=False)
    for name in ("GEMINI_API_KEY", "OPENAI_API_KEY", "OLLAMA_API_KEY"):
        monkeypatch.setenv(name, "ambient-key")
    key = "ENV:MISSING_EXPLICIT"
    assert discover_models(protocol, base, key)["status"] == "not_configured"
    assert check_llm(protocol, base, key, "example").status == "not_configured"
    with InteractiveMemory(llm=LLMChoice(protocol, "example", base, key),
                           fallback=FallbackConfig()) as memory:
        output = memory._complete(task="generate", user="test", system="")
        assert output.model == "evidence"
    if protocol in {"gemini", "ollama"}:
        assert check_embedding_protocol(protocol, base, "example", key, 2).status == "not_configured"
    assert not calls
