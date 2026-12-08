"""API 可用性健康检查（中立模块）—— 写入前探明限额/余额，失败时给出可操作诊断。

CLI、MCP、桌面和网页的状态面板共用此探测，报告协议、端点、模型及配额问题。

诊断分类：
  ok                 正常（附延迟）
  rate_limited       429 —— 附可提取的重置时刻（若响应含）
  insufficient_balance 402 —— 余额不足
  auth_error         401/403 —— 密钥无效
  model_error        400 —— 模型名/参数不被端点接受（F5 类）
  not_configured     未配置密钥/协议为 mock
  network_error      连不上端点
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from lmem.network import (LoopbackProxyHandler, gemini_model_path, loopback_proxy_mounts,
                          normalize_base_url, protocol_headers, redact_detail)

_RESET_PATTERNS = [
    re.compile(r"(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2})?)"),          # 2026-10-22 18:00(:00)
    re.compile(r"(\d{1,2}:\d{2}:\d{2})"),                                # 18:00:00
    re.compile(r"(after\s+\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2})?)", re.I),
]

_STATUS_ORDER = ["ok", "rate_limited", "insufficient_balance", "auth_error",
                 "model_error", "network_error", "not_configured"]


@dataclass
class EndpointHealth:
    status: str = "not_configured"
    detail: str = ""
    http_code: int | None = None
    reset_at: str = ""          # 限流重置时刻（若端点给出）
    latency_ms: int = 0
    model: str = ""
    backend: str = ""           # openai / anthropic / mock

    def as_dict(self) -> dict:
        return {"status": self.status, "detail": self.detail,
                "http_code": self.http_code, "reset_at": self.reset_at,
                "latency_ms": self.latency_ms, "model": self.model,
                "backend": self.backend}

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def summary(self) -> str:
        zh = {"ok": "✅ 可用", "rate_limited": "⛔ 限流中",
              "insufficient_balance": "💰 余额不足", "auth_error": "🔑 密钥无效",
              "model_error": "❓ 模型名/参数错误", "network_error": "🌐 网络不通",
              "not_configured": "⚪ 未配置"}
        out = f"{zh.get(self.status, self.status)} {self.backend}"
        if self.model:
            out += f"({self.model})"
        if self.latency_ms:
            out += f" {self.latency_ms}ms"
        if self.reset_at:
            out += f" 重置≈{self.reset_at}"
        if self.detail and self.status != "ok":
            out += f"｜{self.detail[:80]}"
        return out


def _extract_reset(text: str) -> str:
    for pat in _RESET_PATTERNS:
        m = pat.search(text or "")
        if m:
            return m.group(1)
    return ""


def check_llm(protocol: str, base_url: str | None, api_key: str | None,
              model: str | None, timeout: float = 20.0) -> EndpointHealth:
    """对 LLM 端点发一次 max_tokens=1 的探测请求并分类结果。

    零依赖实现（urllib），不经 OpenAICompatBackend——避免退避重试拖慢探测。
    """
    if protocol == "mock":
        return EndpointHealth(status="ok", detail="mock 离线后端（无需 API）",
                              backend="mock", model="mock")
    if protocol not in {"openai", "openai_responses", "anthropic", "gemini", "ollama"}:
        return EndpointHealth(status="not_configured", detail="不支持的连接协议", backend=protocol)
    if not base_url or not model:
        return EndpointHealth(status="not_configured",
                              detail="请填写 Base URL 并查询或输入模型名后再测试连接", backend=protocol)

    import json as _json
    import urllib.request
    import urllib.error

    from systems.model_catalog import resolve_api_key, _NoRedirect
    key, key_error = resolve_api_key(api_key)
    if key_error:
        return EndpointHealth(status="not_configured", detail=key_error, backend=protocol)
    try:
        base = normalize_base_url(protocol, base_url)
    except ValueError as exc:
        return EndpointHealth(status="not_configured", detail=str(exc), backend=protocol)

    message = {"role": "user", "content": "ping"}
    if protocol == "anthropic":
        url = base + "/v1/messages"
        payload = {"model": model, "max_tokens": 1, "messages": [message]}
    elif protocol == "openai_responses":
        url = base + "/responses"
        payload = {"model": model, "input": "ping", "max_output_tokens": 16}
    elif protocol == "gemini":
        try:
            url = f"{base}/{gemini_model_path(model)}:generateContent"
        except ValueError as exc:
            return EndpointHealth(status="not_configured", detail=str(exc), backend=protocol)
        payload = {"contents": [{"parts": [{"text": "ping"}]}],
                   "generationConfig": {"maxOutputTokens": 1}}
    elif protocol == "ollama":
        url = base + "/chat"
        payload = {"model": model, "messages": [message], "stream": False,
                   "options": {"num_predict": 1}}
    else:
        url = base + "/chat/completions"
        payload = {"model": model, "messages": [message], "max_tokens": 1}
    headers = {"content-type": "application/json", **protocol_headers(protocol, key)}
    mname = model

    import time
    t0 = time.monotonic()
    try:
        opener = urllib.request.build_opener(LoopbackProxyHandler(), _NoRedirect())
        def probe(budget):
            req = urllib.request.Request(url, data=_json.dumps(payload).encode(), headers=headers)
            return opener.open(req, timeout=budget)
        try:
            response = probe(timeout)
        except urllib.error.HTTPError as error:
            if protocol != "openai" or error.code not in (400, 422):
                raise
            # Some reasoning servers only accept max_completion_tokens.
            with error:
                body = error.read(8192).decode("utf-8", "replace")
            remaining = timeout - (time.monotonic() - t0)
            if not any(field in body.lower() for field in ("max_tokens", "max_completion_tokens")) or remaining <= 0:
                return EndpointHealth(status="model_error", http_code=error.code,
                                      detail=redact_detail(body, key), model=model, backend=protocol)
            payload["max_completion_tokens"] = payload.pop("max_tokens")
            response = probe(remaining)
        with response as r:
            return EndpointHealth(status="ok", http_code=r.status,
                                  latency_ms=int((time.monotonic() - t0) * 1000),
                                  model=mname, backend=protocol)
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = redact_detail(e.read(8192).decode("utf-8", "replace"), key)
        except Exception:  # noqa: BLE001
            pass
        finally:
            e.close()
        lat = int((time.monotonic() - t0) * 1000)
        common = dict(http_code=e.code, latency_ms=lat, model=mname,
                      backend=protocol, detail=body)
        if e.code == 429:
            return EndpointHealth(status="rate_limited",
                                  reset_at=_extract_reset(body), **common)
        if e.code == 402:
            return EndpointHealth(status="insufficient_balance", **common)
        if e.code in (401, 403):
            return EndpointHealth(status="auth_error", **common)
        if e.code in (400, 404, 422):
            return EndpointHealth(status="model_error", **common)
        return EndpointHealth(status="network_error", **common)
    except Exception as e:  # noqa: BLE001 - 超时/DNS/连接拒绝
        return EndpointHealth(status="network_error", detail=redact_detail(str(e), key),
                              model=mname, backend=protocol)


def get_embedding_health(url: str, timeout: float):
    """Request /health and limit every hop to HTTP or HTTPS."""
    import httpx

    def require_http(request: httpx.Request) -> None:
        if request.url.scheme not in {"http", "https"}:
            raise httpx.UnsupportedProtocol("Embedding health requires HTTP or HTTPS.",
                                            request=request)

    with httpx.Client(timeout=timeout, follow_redirects=True, mounts=loopback_proxy_mounts(),
                      event_hooks={"request": [require_http]}) as client:
        base = normalize_base_url("openai", url)
        return client.get(base.removesuffix("/v1") + "/health")


def check_embed(url: str, timeout: float = 2.0) -> EndpointHealth:
    """本地 GPU 嵌入服务探活（/health）。"""
    try:
        response = get_embedding_health(url, timeout)
        response.raise_for_status()
        return EndpointHealth(status="ok", http_code=response.status_code, backend="embed",
                              detail=url)
    except Exception as e:  # noqa: BLE001
        return EndpointHealth(status="network_error", detail=redact_detail(str(e)),
                              backend="embed")


def check_embedding_protocol(tier, url, model, api_key, timeout) -> EndpointHealth:
    from systems.embedders import make_embedder
    from systems.model_catalog import resolve_api_key
    import httpx
    key, error = resolve_api_key(api_key)
    if error or not url or not model:
        return EndpointHealth(status="not_configured", backend=tier,
                              detail=error or "请填写嵌入连接的 Base URL 和模型名")
    try:
        with make_embedder(tier, url=url, model=model, api_key=key, timeout_s=timeout) as embedder:
            embedder.embed(["ping"])
        return EndpointHealth(status="ok", backend=tier, model=model)
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        status = {401: "auth_error", 403: "auth_error", 402: "insufficient_balance",
                  429: "rate_limited", 400: "model_error", 404: "model_error", 422: "model_error"}
        return EndpointHealth(status=status.get(code, "network_error"), backend=tier, model=model,
                              http_code=code, detail=redact_detail(exc.response.text[:8192], key))
    except (OSError, httpx.HTTPError, ValueError) as exc:
        return EndpointHealth(status="network_error", backend=tier, model=model,
                              detail=redact_detail(str(exc), key))


def fallback_available() -> bool:
    """Only an explicitly configured fallback counts as available."""
    from lmem.runtime import FallbackConfig
    from systems.model_catalog import resolve_api_key
    choice = FallbackConfig.from_env()
    if not choice.enabled:
        return False
    if choice.protocol == "mock":
        return True
    if choice.protocol not in {"openai", "openai_responses", "anthropic", "gemini", "ollama"}:
        return False
    try:
        normalize_base_url(choice.protocol, choice.base_url)
    except ValueError:
        return False
    _, error = resolve_api_key(choice.api_key)
    return bool(choice.model.strip()) and not error


def health_report(protocol: str, base_url: str | None, api_key: str | None,
                  model: str | None, embed_url: str | None = None, *,
                  fallback: bool | None = None, configuration_error: str = "",
                  timeout_s: float = 20.0, embed_protocol: str | None = None,
                  embed_model: str | None = None, embed_api_key: str | None = None,
                  embed_timeout_s: float = 2.0) -> dict:
    """一次生成 LLM + 嵌入 + 降级链可用性报告（CLI probe / MCP api_status / UI 共用）。"""
    llm = (EndpointHealth(status="not_configured", detail=configuration_error,
                          backend=protocol, model=model or "") if configuration_error else
           check_llm(protocol, base_url, api_key, model, timeout=timeout_s))
    if embed_protocol in {"openai", "gemini", "ollama"}:
        emb = check_embedding_protocol(embed_protocol, embed_url, embed_model, embed_api_key, embed_timeout_s)
    else:
        emb = check_embed(embed_url, embed_timeout_s) if embed_url and embed_protocol != "none" else None
    fallback = fallback_available() if fallback is None else fallback
    return {
        "llm": llm.as_dict(),
        "llm_summary": llm.summary(),
        "embed": emb.as_dict() if emb else None,
        "embed_summary": emb.summary() if emb else "",
        "fallback": {
            "available": fallback,
            "provider": "configured" if fallback else "",
            "offline_available": True,
        },
    }


def list_models(base_url: str, api_key: str | None,
                timeout: float = 15.0) -> list[str] | None:
    """Compatibility wrapper; new callers should use structured discovery."""
    from systems.model_catalog import discover_models
    result = discover_models("openai", base_url, api_key, timeout)
    return result["models"] if result["ok"] else None
