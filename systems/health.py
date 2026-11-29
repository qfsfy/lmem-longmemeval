"""API 可用性健康检查（中立模块）—— 写入前探明限额/余额，失败时给出可操作诊断。

设计动机（可用性测试 F3）：记忆写入单点依赖 LLM 配额——429 限流（智谱 coding plan
5 小时窗，错误含重置时刻）或 402 余额不足会让 add_memory 直接失败。本模块把
"端点现在能不能用"变成一次廉价、分类明确的探测，供 CLI probe / MCP api_status /
桌面版与 Web GUI 的状态面板共用。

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

from lmem.network import LoopbackProxyHandler, loopback_proxy_mounts, normalize_base_url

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
    if protocol not in {"openai", "anthropic"}:
        return EndpointHealth(status="not_configured", detail="不支持的连接协议", backend=protocol)
    if not base_url or not model:
        return EndpointHealth(status="not_configured",
                              detail="请填写 Base URL 并查询或输入模型名后再测试连接", backend=protocol)

    import json as _json
    import urllib.request
    import urllib.error

    from systems.model_catalog import redact_detail, resolve_api_key, _NoRedirect
    key, key_error = resolve_api_key(api_key)
    if key_error:
        return EndpointHealth(status="not_configured", detail=key_error, backend=protocol)
    try:
        base = normalize_base_url(protocol, base_url)
    except ValueError as exc:
        return EndpointHealth(status="not_configured", detail=str(exc), backend=protocol)

    if protocol == "anthropic":
        url = base + "/v1/messages"
        payload = _json.dumps({"model": model,
                               "max_tokens": 1,
                               "messages": [{"role": "user", "content": "ping"}]}).encode()
        headers = {"anthropic-version": "2023-06-01",
                   "content-type": "application/json"}
        if key:
            headers["x-api-key"] = key
    else:
        url = base + "/chat/completions"
        payload = _json.dumps({"model": model,
                               "messages": [{"role": "user", "content": "ping"}],
                               "max_tokens": 1}).encode()
        headers = {"content-type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
    mname = model

    import time
    t0 = time.time()
    try:
        req = urllib.request.Request(url, data=payload, headers=headers)
        opener = urllib.request.build_opener(LoopbackProxyHandler(), _NoRedirect())
        with opener.open(req, timeout=timeout) as r:
            return EndpointHealth(status="ok", http_code=r.status,
                                  latency_ms=int((time.time() - t0) * 1000),
                                  model=mname, backend=protocol)
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = redact_detail(e.read(8192).decode("utf-8", "replace"), key)
        except Exception:  # noqa: BLE001
            pass
        lat = int((time.time() - t0) * 1000)
        common = dict(http_code=e.code, latency_ms=lat, model=mname,
                      backend=protocol, detail=body)
        if e.code == 429:
            return EndpointHealth(status="rate_limited",
                                  reset_at=_extract_reset(body), **common)
        if e.code == 402:
            return EndpointHealth(status="insufficient_balance", **common)
        if e.code in (401, 403):
            return EndpointHealth(status="auth_error", **common)
        if e.code == 400:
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
        return client.get(url.rstrip("/").removesuffix("/v1") + "/health")


def check_embed(url: str = "http://127.0.0.1:8322", timeout: float = 2.0) -> EndpointHealth:
    """本地 GPU 嵌入服务探活（/health）。"""
    try:
        response = get_embedding_health(url, timeout)
        response.raise_for_status()
        return EndpointHealth(status="ok", http_code=response.status_code, backend="embed",
                              detail=url)
    except Exception as e:  # noqa: BLE001
        return EndpointHealth(status="network_error", detail=str(e)[:80],
                              backend="embed")


def fallback_available() -> bool:
    """Only an explicitly configured fallback counts as available."""
    import os
    from systems.model_catalog import resolve_api_key
    url = os.environ.get("LMEM_FALLBACK_URL", "").strip()
    model = os.environ.get("LMEM_FALLBACK_MODEL", "").strip()
    if not url or not model:
        return False
    try:
        normalize_base_url("openai", url)
    except ValueError:
        return False
    _, error = resolve_api_key(os.environ.get("LMEM_FALLBACK_API_KEY"))
    return not error


def health_report(protocol: str, base_url: str | None, api_key: str | None,
                  model: str | None, embed_url: str | None = None, *,
                  fallback: bool | None = None, configuration_error: str = "",
                  timeout_s: float = 20.0) -> dict:
    """一次生成 LLM + 嵌入 + 降级链可用性报告（CLI probe / MCP api_status / UI 共用）。"""
    llm = (EndpointHealth(status="not_configured", detail=configuration_error,
                          backend=protocol, model=model or "") if configuration_error else
           check_llm(protocol, base_url, api_key, model, timeout=timeout_s))
    emb = check_embed(embed_url) if embed_url else None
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
