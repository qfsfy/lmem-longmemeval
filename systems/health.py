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
    if not api_key:
        return EndpointHealth(status="not_configured",
                              detail="未配置密钥（.env 或 --api-key）", backend=protocol)

    import json as _json
    import urllib.request
    import urllib.error

    key = api_key[4:] if api_key.startswith("ENV:") and False else api_key
    if api_key.startswith("ENV:"):
        import os
        key = os.environ.get(api_key[4:]) or ""
        if not key:
            return EndpointHealth(status="not_configured",
                                  detail=f"环境变量 {api_key[4:]} 为空", backend=protocol)

    if protocol == "anthropic":
        url = (base_url or "https://api.anthropic.com").rstrip("/") + "/v1/messages"
        payload = _json.dumps({"model": model or "claude-sonnet-4-20250514",
                               "max_tokens": 1,
                               "messages": [{"role": "user", "content": "ping"}]}).encode()
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01",
                   "content-type": "application/json"}
        mname = model or "claude-sonnet-4-20250514"
    else:
        url = (base_url or "https://api.deepseek.com/v1").rstrip("/") + "/chat/completions"
        payload = _json.dumps({"model": model or "deepseek-chat",
                               "messages": [{"role": "user", "content": "ping"}],
                               "max_tokens": 1}).encode()
        headers = {"Authorization": f"Bearer {key}",
                   "content-type": "application/json"}
        mname = model or "deepseek-chat"

    import time
    t0 = time.time()
    try:
        req = urllib.request.Request(url, data=payload, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return EndpointHealth(status="ok", http_code=r.status,
                                  latency_ms=int((time.time() - t0) * 1000),
                                  model=mname, backend=protocol)
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", "replace")[:400]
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
        return EndpointHealth(status="network_error", detail=str(e)[:120],
                              model=mname, backend=protocol)


def check_embed(url: str = "http://127.0.0.1:8322", timeout: float = 2.0) -> EndpointHealth:
    """本地 GPU 嵌入服务探活（/health）。"""
    import urllib.request
    try:
        r = urllib.request.urlopen(url.rstrip("/").removesuffix("/v1") + "/health",
                                   timeout=timeout)
        return EndpointHealth(status="ok", http_code=r.status, backend="embed",
                              detail=url)
    except Exception as e:  # noqa: BLE001
        return EndpointHealth(status="network_error", detail=str(e)[:80],
                              backend="embed")


def fallback_available() -> bool:
    """是否存在可切换的备用供应商（当前：.env 配置了 DEEPSEEK_API_KEY）。"""
    import os
    from systems.config import load_env
    load_env()
    return bool(os.environ.get("DEEPSEEK_API_KEY"))


def health_report(protocol: str, base_url: str | None, api_key: str | None,
                  model: str | None, embed_url: str | None = None) -> dict:
    """一次生成 LLM + 嵌入 + 降级链可用性报告（CLI probe / MCP api_status / UI 共用）。"""
    llm = check_llm(protocol, base_url, api_key, model)
    emb = check_embed(embed_url) if embed_url else None
    return {
        "llm": llm.as_dict(),
        "llm_summary": llm.summary(),
        "embed": emb.as_dict() if emb else None,
        "embed_summary": emb.summary() if emb else "",
        "fallback": {
            "available": fallback_available(),
            "provider": "deepseek" if fallback_available() else "",
        },
    }


def list_models(base_url: str, api_key: str | None,
                timeout: float = 15.0) -> list[str] | None:
    """查询 OpenAI 兼容端点的可用模型列表（GET /v1/models）。

    返回模型 id 列表（排序）；端点不提供该服务/认证失败/网络失败返回 None
    ——调用方应降级为让用户手输模型名。
    """
    if not api_key:
        return None
    import json as _json
    import urllib.request
    key = api_key
    if api_key.startswith("ENV:"):
        import os
        key = os.environ.get(api_key[4:]) or ""
        if not key:
            return None
    url = base_url.rstrip("/") .removesuffix("/v1") + "/v1/models"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = _json.loads(r.read().decode("utf-8", "replace"))
        ids = [m.get("id", "") for m in data.get("data", []) if m.get("id")]
        return sorted(set(ids)) or None
    except Exception:  # noqa: BLE001 - 任何失败都降级为手输
        return None
