"""Shared endpoint URL handling and proxy defaults for LMem clients."""

from __future__ import annotations

import os
from contextlib import contextmanager
from urllib.parse import urlsplit, urlunsplit
from urllib.request import ProxyHandler

_OPERATIONS = ("/chat/completions", "/embeddings", "/messages", "/responses", "/models")
_LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")


def normalize_base_url(protocol: str, base_url: str) -> str:
    """Return the client API root, preserving explicit gateway path prefixes.

    Complete operation URLs are accepted as a convenience. Query parameters,
    fragments and embedded credentials are rejected rather than copied into a
    different request or exposed in diagnostics.
    """
    value = (base_url or "").strip()
    if any(ord(char) < 33 or char == "\\" for char in value):
        raise ValueError("Base URL 不能包含空格、控制字符或反斜杠")
    try:
        parsed = urlsplit(value)
    except ValueError as exc:
        raise ValueError("Base URL 地址格式无效") from exc
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment):
        raise ValueError("Base URL 必须是 http(s) 地址，且不含用户名、密码、查询参数或片段")
    try:
        parsed.port
    except ValueError as exc:
        raise ValueError("Base URL 的端口无效") from exc
    path = parsed.path.rstrip("/")
    for suffix in _OPERATIONS:
        if path.endswith(suffix):
            path = path[:-len(suffix)]
            break
    if protocol == "anthropic":
        # AnthropicMessagesBackend appends /v1/messages itself.
        path = path.removesuffix("/v1")
    elif protocol == "ollama":
        path = "/api"
    elif protocol == "openai" and path in {"/api", "/api/tags"}:
        # An Ollama catalog URL is often pasted from its native API docs.
        # OpenAI clients must use its compatible /v1 root for inference too.
        path = "/v1"
    elif not path:
        path = "/v1"
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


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


def openai_http_client():
    mounts = loopback_proxy_mounts()
    if mounts is None:
        return None
    from openai import DefaultHttpxClient

    return DefaultHttpxClient(mounts=mounts)


class LoopbackProxyHandler(ProxyHandler):
    """Apply the same default to urllib, with routing decided on every hop."""

    def proxy_open(self, req, proxy, type):
        if _default_loopback_bypass() and urlsplit(req.full_url).hostname in _LOOPBACK_HOSTS:
            return None
        return super().proxy_open(req, proxy, type)
