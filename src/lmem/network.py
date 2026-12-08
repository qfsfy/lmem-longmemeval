"""Shared endpoint URL handling and proxy defaults for LMem clients."""

from __future__ import annotations

import os
import re
from contextlib import contextmanager
from urllib.parse import quote, urlsplit, urlunsplit
from urllib.request import ProxyHandler

_OPERATIONS = ("/chat/completions", "/embeddings", "/messages", "/responses", "/models")
_LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")


def normalize_base_url(protocol: str, base_url: str) -> str:
    """Return the client API root, preserving explicit gateway path prefixes.

    Complete operation URLs are accepted as a convenience. Query parameters,
    fragments and embedded credentials are rejected rather than copied into a
    different request or exposed in diagnostics.
    """
    value = base_url or ""
    if any(char.isspace() or ord(char) < 32 or ord(char) == 127 or char == "\\" for char in value):
        raise ValueError("Base URL 不能包含空格、控制字符或反斜杠")
    try:
        parsed = urlsplit(value)
    except ValueError as exc:
        raise ValueError("Base URL 地址格式无效") from exc
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or "?" in value or "#" in value):
        raise ValueError("Base URL 必须是 http(s) 地址，且不含用户名、密码、查询参数或片段")
    try:
        parsed.port
    except ValueError as exc:
        raise ValueError("Base URL 的端口无效") from exc
    path = parsed.path.rstrip("/")
    if protocol == "gemini":
        path = re.sub(r"/models/[^/]+:(?:generateContent|embedContent|batchEmbedContents)$", "", path)
    operations = ("/api/chat", "/api/tags", "/api/embed") if protocol == "ollama" else _OPERATIONS
    for suffix in operations:
        if path.endswith(suffix):
            path = path[:-len(suffix)]
            break
    if protocol == "anthropic":
        # AnthropicMessagesBackend appends /v1/messages itself.
        path = path.removesuffix("/v1")
    elif protocol == "ollama":
        path = path.removesuffix("/api") + "/api"
    elif protocol == "openai" and path in {"/api", "/api/tags"}:
        # An Ollama catalog URL is often pasted from its native API docs.
        # OpenAI clients must use its compatible /v1 root for inference too.
        path = "/v1"
    elif not path:
        path = "/v1beta" if protocol == "gemini" else "/v1"
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def gemini_model_path(model: str) -> str:
    name = model.removeprefix("models/")
    if not name or name in {".", ".."} or any(c in name for c in "/\\?#%") or any(
        c.isspace() or ord(c) < 32 or ord(c) == 127 for c in name
    ):
        raise ValueError("Gemini 模型名称无效")
    return "models/" + quote(name, safe="")


def protocol_headers(protocol: str, api_key: str = "") -> dict[str, str]:
    if api_key and any(ord(c) < 32 or ord(c) > 126 for c in api_key):
        raise ValueError("API Key 含无效字符")
    if protocol == "anthropic":
        return {"anthropic-version": "2023-06-01", **({"x-api-key": api_key} if api_key else {})}
    if not api_key:
        return {}
    if protocol == "gemini":
        return {"x-goog-api-key": api_key}
    return {"Authorization": f"Bearer {api_key}"}


def redact_detail(detail: str, key: str = "") -> str:
    """Sanitize upstream error text before returning it to clients or logs."""
    text = str(detail)
    if key:
        text = text.replace(key, "[已隐藏密钥]")
    text = re.sub(r'''(?i)(["']?(?:authorization|x-goog-api-key|x-api-key|api[_-]key)["']?\s*[:=]\s*)'''
                  r'''(?:\[[^\]\r\n]*\]|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\r\n,;}\]]+)''',
                  r"\1[已隐藏密钥]", text)
    text = re.sub(r'''(?i)(bearer\s+)[^\s"',;]+''', r"\1[已隐藏密钥]", text)
    text = re.sub(r"(?:sk-|AIza)[A-Za-z0-9_-]+", "[已隐藏密钥]", text)
    return " ".join(text.split())[:300]


def _default_loopback_bypass() -> bool:
    return "NO_PROXY" not in os.environ and "no_proxy" not in os.environ


def loopback_proxy_mounts() -> dict[str, None] | None:
    """Keep direct loopback defaults local to a client and respect explicit settings."""
    if not _default_loopback_bypass():
        return None
    return {f"all://{host}": None for host in ("localhost", "127.0.0.1", "[::1]")}


@contextmanager
def default_loopback_proxy_environment():
    """Supply loopback defaults while running a library that creates its own clients."""
    if not _default_loopback_bypass():
        yield
        return
    bypass = ",".join(_LOOPBACK_HOSTS)
    added = []
    try:
        for key in ("NO_PROXY", "no_proxy"):
            if key not in os.environ:
                os.environ.setdefault(key, bypass)
                added.append(key)
        yield
    finally:
        for key in added:
            if os.environ.get(key) == bypass:
                os.environ.pop(key, None)


def openai_http_client(*, api_key: str | None = None):
    from openai import DefaultHttpxClient

    hooks = {}
    if api_key is not None:
        auth = protocol_headers("openai", api_key)
        # Some SDK versions inherit arbitrary OPENAI_CUSTOM_HEADERS and account
        # identifiers. Product connections carry only explicitly configured auth.
        ambient = {line.partition(":")[0].strip().lower() for line in
                   os.environ.get("OPENAI_CUSTOM_HEADERS", "").splitlines() if ":" in line}
        def explicit_auth(request):
            for name in ambient | {"authorization", "openai-organization", "openai-project"}:
                request.headers.pop(name, None)
            request.headers.update(auth)
        hooks["request"] = [explicit_auth]
    return DefaultHttpxClient(mounts=loopback_proxy_mounts(), follow_redirects=False, event_hooks=hooks)


class LoopbackProxyHandler(ProxyHandler):
    """Apply the same default to urllib, with routing decided on every hop."""

    def proxy_open(self, req, proxy, type):
        if _default_loopback_bypass() and urlsplit(req.full_url).hostname in _LOOPBACK_HOSTS:
            return None
        return super().proxy_open(req, proxy, type)
