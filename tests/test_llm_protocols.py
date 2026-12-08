"""Exercise real protocol transports on loopback, without installed services or keys."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from lmem.config import ModelConfig
from lmem.llm.client import (AnthropicMessagesBackend, ProtocolStatusError,
                             make_protocol_backend, operation_deadline)
from lmem.network import gemini_model_path, normalize_base_url, redact_detail


class Answer(BaseModel):
    answer: str


@pytest.fixture
def endpoint(monkeypatch):
    monkeypatch.setenv("LLM_MIN_INTERVAL", "0")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    calls, replies = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, {k.lower(): v for k, v in self.headers.items()}, payload))
            code, response, headers = replies.pop(0) if replies else (500, {"error": "unexpected request"}, {})
            body = json.dumps(response).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.02), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/proxy", calls, replies
        finally:
            server.shutdown()
            thread.join()


CHAT = {"id": "test", "object": "chat.completion", "created": 0, "model": "wire-test",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"answer":"ok"}'},
                     "finish_reason": "stop"}], "usage": {"prompt_tokens": 7, "completion_tokens": 3,
                                                        "total_tokens": 10}}
GEMINI = {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [
    {"thought": True, "text": "private reasoning"}, {"text": '{"answer":"ok"}'}]}}],
          "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3}}


@pytest.mark.parametrize(("protocol", "path", "response", "finish"), [
    ("openai", "/chat/completions", CHAT, "stop"),
    ("openai_responses", "/responses", {
        "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"},
        "output": [{"type": "reasoning", "summary": []},
                   {"type": "message", "content": [{"type": "output_text", "text": '{"answer":'},
                                                   {"type": "output_text", "text": '"ok"}'}]}],
        "usage": {"input_tokens": 7, "output_tokens": 3}}, "length"),
    ("anthropic", "/v1/messages", {"content": [{"type": "text", "text": '{"answer":"ok"}'}],
                                   "usage": {"input_tokens": 7, "output_tokens": 3},
                                   "stop_reason": "end_turn"}, "stop"),
    ("gemini", "/models/wire-test:generateContent", GEMINI, "length"),
    ("ollama", "/api/chat", {"message": {"content": '{"answer":"ok"}'}, "done_reason": "stop",
                             "prompt_eval_count": 7, "eval_count": 3}, "stop"),
])
def test_protocol_round_trip(endpoint, protocol, path, response, finish, monkeypatch):
    url, calls, replies = endpoint
    key = "explicit-test-key"
    monkeypatch.setenv("TEST_MODEL_KEY", key)
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "x-host-secret: ambient-secret")
    cfg = ModelConfig(name="wire-test", base_url=url, api_key_value="ENV:TEST_MODEL_KEY",
                      temperature=0.4, max_tokens=32)
    replies.append((200, response, {}))
    with make_protocol_backend(protocol) as backend:
        result = backend.complete(task="extract", model_cfg=cfg, system="policy", user="prompt",
                                  schema=Answer, fast_fail=True)
    assert result.data == Answer(answer="ok")
    assert result.finish_reason == finish
    assert result.usage == {"prompt_tokens": 7, "completion_tokens": 3}
    (target, headers, body), = calls
    assert target == "/proxy" + path and key not in target
    assert "x-host-secret" not in headers
    if protocol == "anthropic":
        assert headers["x-api-key"] == key and headers["anthropic-version"] == "2023-06-01"
        assert "authorization" not in headers
        assert "policy" in body["system"] and body["max_tokens"] == 32
    elif protocol == "gemini":
        assert headers["x-goog-api-key"] == key and "authorization" not in headers
        assert "policy" in body["systemInstruction"]["parts"][0]["text"]
        assert body["contents"][0]["parts"][0]["text"] == "prompt"
        assert body["generationConfig"] == {"temperature": .4, "maxOutputTokens": 32,
                                            "responseMimeType": "application/json"}
    else:
        assert headers["authorization"] == "Bearer " + key
        if protocol == "ollama":
            assert body["stream"] is False and body["format"] == "json"
            assert body["options"] == {"temperature": .4, "num_predict": 32}
        elif protocol == "openai_responses":
            assert body["input"] == "prompt" and "policy" in body["instructions"]
            assert body["max_output_tokens"] == 32
        else:
            assert body["response_format"] == {"type": "json_object"}


def test_chat_retries_rejected_options_once_each(endpoint):
    url, calls, replies = endpoint
    for status, message in [(400, "unknown max_tokens, use max_completion_tokens"),
                            (422, "temperature is not supported"),
                            (400, "response_format json_object is not supported")]:
        replies.append((status, {"error": {"message": message}}, {}))
    replies.append((200, CHAT, {}))
    cfg = ModelConfig(name="test", base_url=url, extra_body={"reasoning_effort": "low"})
    with make_protocol_backend("openai") as backend:
        assert backend.complete(task="generate", user="test", model_cfg=cfg,
                                schema=Answer, fast_fail=True).data.answer == "ok"
    bodies = [item[2] for item in calls]
    assert len(bodies) == 4
    assert "max_tokens" in bodies[0] and "max_tokens" not in bodies[1]
    assert bodies[1]["max_completion_tokens"] == cfg.max_tokens
    assert "temperature" not in bodies[2] and "response_format" not in bodies[3]
    assert all("JSON Schema" in body["messages"][0]["content"] for body in bodies)
    assert all(body["reasoning_effort"] == "low" for body in bodies)


def test_gemini_downgrades_json_mode_without_losing_prompt(endpoint):
    url, calls, replies = endpoint
    replies.extend([(400, {"error": {"message": "responseMimeType not supported"}}, {}), (200, GEMINI, {})])
    cfg = ModelConfig(name="models/wire-test", base_url=url)
    result = make_protocol_backend("gemini").complete(task="test", model_cfg=cfg, schema=Answer, fast_fail=True)
    assert result.data.answer == "ok" and len(calls) == 2
    assert "responseMimeType" not in calls[1][2]["generationConfig"]
    assert calls[1][2]["systemInstruction"] == calls[0][2]["systemInstruction"]


@pytest.mark.parametrize("protocol", ["openai", "gemini"])
@pytest.mark.parametrize("message, attempts", [("Invalid argument", 2), ("", 2),
                                               ("model_not_found", 1), ("API key not valid", 1)])
def test_ambiguous_rejection_has_one_prompt_only_retry(endpoint, protocol, message, attempts):
    url, calls, replies = endpoint
    replies.extend((422, {"error": {"message": message}}, {}) for _ in range(attempts))
    with make_protocol_backend(protocol) as backend, pytest.raises(ProtocolStatusError, match="422"):
        backend.complete(task="test", model_cfg=ModelConfig(name="test", base_url=url),
                         schema=Answer, fast_fail=True)
    assert len(calls) == attempts
    if attempts == 2:
        if protocol == "openai":
            assert "response_format" not in calls[1][2]
            assert calls[0][2]["messages"] == calls[1][2]["messages"]
        else:
            assert "responseMimeType" not in calls[1][2]["generationConfig"]
            assert calls[0][2]["systemInstruction"] == calls[1][2]["systemInstruction"]


def test_responses_reasoning_models_can_reject_temperature(endpoint):
    url, calls, replies = endpoint
    replies.extend([(400, {"error": {"message": "temperature unsupported"}}, {}),
                    (200, {"status": "completed", "output_text": "ok"}, {})])
    cfg = ModelConfig(name="test", base_url=url, extra_body={"reasoning": {"effort": "low"}})
    result = make_protocol_backend("openai_responses").complete(task="test", model_cfg=cfg, fast_fail=True)
    assert (result.text, result.finish_reason) == ("ok", "stop")
    assert calls[0][2]["temperature"] == cfg.temperature and "temperature" not in calls[1][2]
    assert calls[1][2]["reasoning"] == {"effort": "low"}


def test_chat_compatibility_retry_shares_operation_deadline(monkeypatch):
    with make_protocol_backend("openai") as backend:
        calls = []
        monkeypatch.setattr(backend, "_client", lambda cfg: None)
        def reject(*args, **kwargs):
            calls.append(kwargs)
            time.sleep(0.025)
            raise ProtocolStatusError(422, "unsupported response_format")
        monkeypatch.setattr(backend, "_create_with_retry", reject)
        token = operation_deadline.set(time.monotonic() + 0.015)
        try:
            with pytest.raises(TimeoutError, match="budget"):
                backend.complete(task="test", model_cfg=ModelConfig(), schema=Answer, fast_fail=True)
        finally:
            operation_deadline.reset(token)
        assert len(calls) == 1


@pytest.mark.parametrize("effort", [None, "high"])
def test_old_saved_endpoint_does_not_implicitly_select_reasoning_settings(monkeypatch, effort):
    cfg = ModelConfig(name="glm-5.3-flash", base_url="https://open.bigmodel.cn/api/coding/paas/v4",
                      extra_body={"reasoning_effort": effort} if effort else {})
    with make_protocol_backend("openai") as backend:
        monkeypatch.setattr(backend, "_client", lambda cfg: None)
        def capture(client, request, **retry):
            assert request.get("extra_body", {}) == cfg.extra_body
            message = SimpleNamespace(content='{"answer":"ok"}')
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])
        monkeypatch.setattr(backend, "_create_with_retry", capture)
        backend.complete(task="extract", model_cfg=cfg, schema=Answer, fast_fail=True)


def test_anthropic_explicit_keyless_connection_never_receives_another_models_key(endpoint):
    url, calls, replies = endpoint
    replies.append((200, {"content": [{"type": "text", "text": "ok"}]}, {}))
    cfg = ModelConfig(name="test", base_url="https://another.invalid", api_key_value="other-key")
    AnthropicMessagesBackend(url, "", "test").complete(task="test", model_cfg=cfg, fast_fail=True)
    assert "x-api-key" not in calls[0][1]


@pytest.mark.parametrize("protocol", ["openai", "openai_responses", "anthropic", "gemini", "ollama"])
def test_redirect_never_forwards_key_and_deadline_prevents_io(endpoint, protocol):
    url, calls, replies = endpoint
    cfg = ModelConfig(name="test", base_url=url, api_key_value="explicit-key")
    replies.append((307, {}, {"Location": url + "/wrong"}))
    with make_protocol_backend(protocol) as backend:
        with pytest.raises(ProtocolStatusError, match="307"):
            backend.complete(task="test", model_cfg=cfg, fast_fail=True)
        token = operation_deadline.set(time.monotonic() - 1)
        try:
            with pytest.raises(TimeoutError, match="budget"):
                backend.complete(task="test", model_cfg=cfg, fast_fail=True)
        finally:
            operation_deadline.reset(token)
    assert len(calls) == 1


@pytest.mark.parametrize("protocol", ["openai", "openai_responses", "anthropic", "gemini", "ollama"])
def test_errors_redact_credentials_and_do_not_read_ambient_keys(endpoint, monkeypatch, protocol):
    url, calls, replies = endpoint
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(var, "ambient-secret")
    replies.append((401, {"error": {"message": "x-goog-api-key: header-secret, sk-echoed123 AIzaEchoed123"}}, {}))
    with make_protocol_backend(protocol) as backend:
        with pytest.raises(ProtocolStatusError) as caught:
            backend.complete(task="test", model_cfg=ModelConfig(name="test", base_url=url), fast_fail=True)
    assert all(s not in str(caught.value) for s in ["header-secret", "sk-echoed123", "AIzaEchoed123"])
    assert not ({"authorization", "x-goog-api-key", "x-api-key"} & calls[0][1].keys())


def test_url_and_credential_guards(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://ambient.invalid")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ambient-secret")
    with pytest.raises(ValueError, match="配置服务地址"):
        AnthropicMessagesBackend().complete(task="test", model_cfg=ModelConfig(), fast_fail=True)
    for bad in (" https://host", "https://host/ ", "https://host/?", "https://host/#", "https://a\\b",
                "https://user:secret@host", "https://host/\u00a0path"):
        with pytest.raises(ValueError):
            normalize_base_url("gemini", bad)
    for model in ("../escape", "models/a/b", "test?key=bad", "%2f"):
        with pytest.raises(ValueError):
            gemini_model_path(model)
    assert "secret" not in redact_detail('{"Authorization":"Bearer secret","X-Api-Key":"secret"}')
