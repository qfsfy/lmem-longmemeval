"""LLM 后端抽象。

- 在线协议：OpenAI Chat Completions、Responses、Anthropic Messages、Gemini 与 Ollama。
- MockBackend：零依赖离线演示——规则化抽取 + 启发式查询分析 + 模板生成，
  让未配 Key 的用户也能完整体验 harness 全流程（含 UI）。

complete() 按 task 区分用途：extract / conflict / analyze_query / generate / judge。
Mock 后端依赖 extra 里的结构化数据，不解析自然语言提示词。
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Optional, Type

from pydantic import BaseModel, ValidationError

from ..config import ModelConfig
from ..network import (gemini_model_path, loopback_proxy_mounts, normalize_base_url,
                       openai_http_client, protocol_headers, redact_detail)
from ..textutils import tokenize


operation_deadline: ContextVar[float | None] = ContextVar("llm_operation_deadline", default=None)


class OperationBudgetExceeded(TimeoutError):
    """The caller's shared model budget expired before another request."""


class ProtocolStatusError(RuntimeError):
    """Provider status and sanitized diagnostics safe for the product's fallback trace."""

    def __init__(self, status_code: int, detail: str, api_key: str = ""):
        self.status_code = status_code
        super().__init__(f"HTTP {status_code}: {redact_detail(detail, api_key)}")


class GenerationFailed(RuntimeError):
    """A provider can report billable usage even when generation failed."""

    def __init__(self, detail, api_key, usage):
        super().__init__(redact_detail(detail, api_key))
        self.usage = {name: n for name, n in usage.items() if type(n) is int and n > 0}


def _deadline(total_budget_s: float) -> float | None:
    local = time.monotonic() + total_budget_s if total_budget_s > 0 else None
    shared = operation_deadline.get()
    if shared is None:
        return local
    return min(local, shared) if local is not None else shared


def remaining_request_budget(timeout_s: float) -> float:
    deadline = operation_deadline.get()
    if deadline is None:
        return timeout_s
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise OperationBudgetExceeded("LLM operation budget exhausted")
    return min(timeout_s, remaining)


def _visible_reply(task: str, text: str) -> tuple[str, bool]:
    """Strip only leading gateway reasoning blocks before parsing generated JSON."""
    if task != "generate" or not text.lstrip().startswith("<think>"):
        return text, False
    # partition also returns an empty suffix when the block was cut off.
    while text.lstrip().startswith("<think>"):
        text = text.partition("</think>")[2].lstrip()
    return text, not text


@dataclass
class Completion:
    text: str = ""
    data: Optional[BaseModel] = None
    usage: dict = field(default_factory=dict)
    model: str = ""
    latency_ms: int = 0
    # 归一化结束原因（design §3.2）：OpenAI 原样；Anthropic stop_reason 按
    # max_tokens→length / end_turn→stop 映射；Mock 恒空串。
    # 旧测试 FakeComp 无此字段——消费方一律 getattr(comp, "finish_reason", "")。
    finish_reason: str = ""
    # Keep the diagnostic only, never the provider's private reasoning.
    reasoning_only: bool = False


class BaseBackend:
    fast_fail_timeout_s: float = 15.0

    def _timeout(self, task, extra):
        if task == "generate" and extra and "answer_timeout_s" in extra:
            return extra["answer_timeout_s"]
        return self.fast_fail_timeout_s

    def complete(
        self,
        *,
        task: str,
        model_cfg: ModelConfig,
        system: str = "",
        user: str = "",
        schema: Optional[Type[BaseModel]] = None,
        extra: Optional[dict] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        fast_fail: bool = False,
    ) -> Completion:
        """fast_fail=True uses one attempt with the instance request budget.

        评测路径保持默认（12 次长退避等限流恢复）。
        """
        raise NotImplementedError


    def close(self) -> None:
        """Release owned resources; stateless backends need no cleanup."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


class _RateLimiter:
    """进程内全局限速：相邻请求最小间隔（ coding plan 的 RPM 限制按突发计）。

    环境变量 LLM_MIN_INTERVAL 可调（秒），默认 1.0。
    """

    _lock = threading.Lock()
    _last = 0.0

    @classmethod
    def wait_turn(cls, deadline: float | None = None) -> None:
        import os
        interval = float(os.environ.get("LLM_MIN_INTERVAL", "1.0"))
        if interval <= 0:
            return
        while True:
            with cls._lock:
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    raise TimeoutError("LLM request budget exhausted while waiting for rate limit")
                wait = cls._last + interval - now
                if wait <= 0:
                    cls._last = time.monotonic()
                    return
            delay = min(wait, 0.5)
            if deadline is not None:
                delay = min(delay, max(0, deadline - time.monotonic()))
            time.sleep(delay)


_rate_limiter = _RateLimiter()

# 可重试异常族：按异常类名子串匹配。注意 openai 新版把 429 抛成 APIStatusError
# 子类 RateLimitError，但部分版本只抛 APIStatusError——"Status" 必须在列（F3 修复）。
RETRYABLE_EXC_FRAGMENTS = ("RateLimit", "APIError", "APIStatus", "APIConnection",
                           "InternalServerError", "Timeout", "ReadTimeout",
                           "RemoteProtocolError")


class OpenAICompatBackend(BaseBackend):
    """OpenAI 兼容 Chat Completions 客户端（含 JSON 模式 + 一次解析重试）。"""

    def __init__(self) -> None:
        self._clients: dict[tuple[str, str], Any] = {}
        self._client_lock = threading.RLock()
        self._closed = False

    def _client(self, model_cfg: ModelConfig):
        with self._client_lock:
            if self._closed:
                raise RuntimeError("LLM backend is closed")
            if not model_cfg.name or not model_cfg.base_url:
                raise ValueError("请配置服务地址并查询选择模型")
            key = (normalize_base_url("openai", model_cfg.base_url), model_cfg.api_key() or "")
            if key not in self._clients:
                from openai import OpenAI
                self._clients[key] = OpenAI(
                    base_url=key[0], api_key=key[1] or "EMPTY",
                    max_retries=0, http_client=openai_http_client(api_key=key[1]),
                )
            return self._clients[key]

    def close(self) -> None:
        """Close every cached HTTP client once, including after partial failure."""
        with self._client_lock:
            if self._closed:
                return
            self._closed = True
            clients, self._clients = list(self._clients.values()), {}
        failures = []
        for client in clients:
            try:
                client.close()
            except Exception as exc:
                failures.append(exc)
        if failures:
            raise RuntimeError("Could not close all LLM clients") from failures[0]

    @staticmethod
    def _create_with_retry(client: Any, kwargs: dict,
                           max_attempts: int = 12,
                           total_budget_s: float = 0.0) -> Any:
        """退避重试：HTTP 状态类（429/5xx）长退避等限流恢复；连接类（连不上/超时）
        仅 2 次快速重试即抛出——交给上层降级链切供应商。

        max_attempts / total_budget_s 由调用方按场景收窄（D17 修复）：
        交互路径（MCP/UI）传 max_attempts=1——快速失败交给降级链
        （原 12 次退避累计 ~10 分钟，MCP 30s 工具时限必超）；评测路径保留长退避。
        total_budget_s>0 时超预算立即抛出。
        """
        last_exc: Optional[Exception] = None
        conn_fails = 0
        deadline = _deadline(total_budget_s)
        for attempt in range(max_attempts):
            _rate_limiter.wait_turn(deadline=deadline)
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise last_exc or TimeoutError("LLM request budget exhausted")
                kwargs["timeout"] = remaining
            try:
                return client.chat.completions.create(**kwargs)
            except Exception as e:  # noqa: BLE001 - 按异常类名分流
                name = type(e).__name__
                code = getattr(e, "status_code", None)
                if code is not None and code not in {408, 429} and code < 500:
                    raise
                if not any(s in name for s in RETRYABLE_EXC_FRAGMENTS):
                    raise
                last_exc = e
                if attempt + 1 >= max_attempts:
                    raise
                is_conn = any(x in name for x in ("APIConnection", "Timeout",
                                                  "RemoteProtocol"))
                if is_conn:
                    conn_fails += 1
                    if conn_fails > 2:
                        raise
                    wait = 2.0 * conn_fails
                else:
                    wait = min(90.0, (2 ** min(attempt, 5)) * 2.5)
                if deadline is not None and time.monotonic() + wait > deadline:
                    raise last_exc  # type: ignore[misc]
                print(f"[llm] {name}, backoff {wait:.0f}s (attempt {attempt + 1})",
                      file=sys.stderr, flush=True)
                time.sleep(wait)
        raise last_exc  # type: ignore[misc]

    @staticmethod
    def _extra_body(model_cfg: ModelConfig) -> dict:
        body = dict(model_cfg.extra_body)
        if model_cfg.thinking is not None:
            body.setdefault("thinking", {"type": "enabled" if model_cfg.thinking else "disabled"})
        return body

    @staticmethod
    def _reply(resp, task):
        choices = getattr(resp, "choices", None)
        choice = choices[0] if choices else None
        message = getattr(choice, "message", None)
        text, only_thoughts = _visible_reply(task, getattr(message, "content", None) or "")
        details = getattr(getattr(resp, "usage", None), "completion_tokens_details", None)
        reasoned = bool(getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)
                        or getattr(details, "reasoning_tokens", 0))
        return text, getattr(choice, "finish_reason", "") or "", only_thoughts or (reasoned and not text.strip())

    def complete(self, *, task, model_cfg, system="", user="", schema=None,
                 extra=None, temperature=None, max_tokens=None,
                 fast_fail: bool = False) -> Completion:
        client = self._client(model_cfg)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if schema is not None:
            messages[0]["content"] += _schema_instructions(schema, task, system)
        kwargs: dict[str, Any] = dict(
            model=model_cfg.name,
            messages=messages,
            temperature=model_cfg.temperature if temperature is None else temperature,
            max_tokens=model_cfg.max_tokens if max_tokens is None else max_tokens,
        )
        eb = self._extra_body(model_cfg)
        if "max_completion_tokens" in eb:
            # Never send both aliases, including on SDKs predating this field.
            limit = kwargs.pop("max_tokens")
            if type(eb["max_completion_tokens"]) is int:
                eb["max_completion_tokens"] = min(limit, eb["max_completion_tokens"])
            eb.pop("max_tokens", None)
        if eb:
            kwargs["extra_body"] = eb
        if schema is not None:
            kwargs["response_format"] = {"type": "json_object"}

        t0 = time.time()
        budget = remaining_request_budget(self._timeout(task, extra)) if fast_fail else 0.0
        deadline = _deadline(budget)

        def request():
            remaining = budget
            while True:
                retry = dict(max_attempts=1, total_budget_s=remaining) if fast_fail else {}
                try:
                    return self._create_with_retry(client, kwargs, **retry)
                except Exception as exc:
                    code = getattr(exc, "status_code", None)
                    if code is None:
                        raise
                    detail = redact_detail(str(exc), model_cfg.api_key() or "")
                    if code not in (400, 422) or not _adapt_chat_request(kwargs, detail, exc):
                        raise ProtocolStatusError(code, detail) from None
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise OperationBudgetExceeded("LLM operation budget exhausted")

        resp = request()
        text, finish, reasoning_only = self._reply(resp, task)
        usage = {}
        if getattr(resp, "usage", None):
            usage = {
                "prompt_tokens": getattr(resp.usage, "prompt_tokens", 0),
                "completion_tokens": getattr(resp.usage, "completion_tokens", 0),
            }

        data = None
        if schema is not None:
            data = _try_parse(schema, text)
            if data is None and not fast_fail:  # Interactive calls degrade without another request.
                retry_user = (
                    f"{user}\n\n你上一次的输出无法按 Schema 解析，请严格重新输出 JSON：\n{text[:2000]}"
                )
                kwargs["messages"] = messages + [{"role": "user", "content": retry_user}]
                resp = request()
                text, finish, reasoning_only = self._reply(resp, task)
                data = _try_parse(schema, text)
        return Completion(
            text=text,
            data=data,
            usage=usage,
            model=model_cfg.name,
            latency_ms=int((time.time() - t0) * 1000),
            finish_reason=finish,
            reasoning_only=reasoning_only,
        )


def _may_reject_json_mode(detail: str) -> bool:
    # Older gateways sometimes return only "invalid argument" or an empty 422.
    # Never treat a content refusal as a request for a different output format.
    # Native HTTP transports can supply JSON-escaped text. Decode only for
    # classification, leaving the redacted error and wire payload untouched.
    detail = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), detail)
    return not re.search(
        r"""["']?code["']?\s*[:=]\s*["']?1301\b|content[ _-]?(?:filter|policy|moderation)|"""
        r"safety[ _-]?(?:policy|filter|block)|unsafe or sensitive content|不安全或敏感内容|内容安全|内容审核|"
        r"api[ _-]?key|unauthori[sz]ed|authentication|permission|credential|access denied|quota|billing|"
        r"(?:invalid|unknown|unsupported|missing|unavailable)\s+model\b|"
        r"\bmodel\b.{0,100}?(?:not found|does not exist|not available)|model[_-]not[_-]found|"
        r"密钥|鉴权|模型不存在|无效模型", detail, flags=re.I)


def _adapt_chat_request(kwargs: dict, detail: str, error: Exception) -> bool:
    """Negotiation only removes each compatibility option once."""
    # SDKs may show just the message in str(error). Use structured fields
    # for classification only, never append them to the public diagnostic.
    fields = []
    for name in ("code", "type", "param"):
        value = getattr(error, name, None)
        if isinstance(value, (str, int)):
            fields.append(f"{name}={str(value)[:128]}")
    detail = " ".join([*fields, detail]).lower()
    if not _may_reject_json_mode(detail):
        return False
    changed = False
    if "max_tokens" in kwargs and ("max_tokens" in detail or "max_completion_tokens" in detail):
        # extra_body also works with older supported SDKs whose method signature
        # predates max_completion_tokens.
        kwargs.setdefault("extra_body", {}).setdefault("max_completion_tokens", kwargs.pop("max_tokens"))
        changed = True
    if "temperature" in kwargs and "temperature" in detail:
        del kwargs["temperature"]
        changed = True
    rejects_format = any(name in detail for name in ("response_format", "json_object", "json mode"))
    if "response_format" in kwargs and (rejects_format or not changed):
        del kwargs["response_format"]
        changed = True
    return changed


def _post_json(url, payload, headers, api_key, max_attempts, total_budget_s):
    import httpx

    deadline = _deadline(total_budget_s)
    with httpx.Client(follow_redirects=False, mounts=loopback_proxy_mounts()) as client:
        for attempt in range(max_attempts):
            _rate_limiter.wait_turn(deadline=deadline)
            timeout = deadline - time.monotonic() if deadline is not None else 300.0
            if timeout <= 0:
                raise OperationBudgetExceeded("LLM operation budget exhausted")
            try:
                resp = client.post(url, json=payload, headers=headers, timeout=timeout)
            except httpx.TransportError as exc:
                # Connection details may contain proxy credentials. Report only the category.
                err = ConnectionError(f"Connection error ({type(exc).__name__})")
                if attempt >= 1:
                    raise err from None
            else:
                if resp.is_success:
                    data = resp.json()
                    if not isinstance(data, dict):
                        raise ValueError("模型接口返回的 JSON 格式无效")
                    return data
                err = ProtocolStatusError(resp.status_code, resp.text, api_key)
                if resp.status_code not in (408, 429) and resp.status_code < 500:
                    raise err
            wait = min(60.0, (2 ** attempt) * 2.5)
            if attempt + 1 == max_attempts or (deadline is not None and time.monotonic() + wait >= deadline):
                raise err from None
            time.sleep(wait)


class AnthropicMessagesBackend(BaseBackend):
    """Anthropic Messages 协议客户端（httpx 直连，兼容任何 anthropic-messages 端点）。

    连接来自显式构造参数或当前 ModelConfig，JSON Schema 附在系统提示词中。
    """

    def __init__(self, base_url: Optional[str] = None, api_key: Optional[str] = None,
                 model: Optional[str] = None) -> None:
        self.base_url = base_url
        self.api_key = (ModelConfig(api_key_value=api_key).api_key() or "") if api_key is not None else None
        self.model = model

    def _post(self, payload: dict, max_attempts: int = 8, total_budget_s: float = 0.0,
              *, base_url: str | None = None, api_key: str | None = None) -> dict:
        base = normalize_base_url("anthropic", self.base_url if base_url is None else base_url)
        key = (self.api_key if api_key is None else api_key) or ""
        return _post_json(base + "/v1/messages", payload, protocol_headers("anthropic", key),
                          key, max_attempts, total_budget_s)

    def complete(self, *, task, model_cfg, system="", user="", schema=None,
                 extra=None, temperature=None, max_tokens=None,
                 fast_fail: bool = False) -> Completion:
        model = model_cfg.name or self.model
        base = self.base_url if self.base_url is not None else model_cfg.base_url
        if not base or not model:
            raise ValueError("请配置服务地址并查询选择模型")
        t0 = time.time()
        sys_text = system
        if schema is not None:
            sys_text += _schema_instructions(schema, task, system)
        payload = {
            "model": model,
            "max_tokens": model_cfg.max_tokens if max_tokens is None else max_tokens,
            "temperature": model_cfg.temperature if temperature is None else temperature,
            "system": sys_text,
            "messages": [{"role": "user", "content": user}],
        }
        payload.update(model_cfg.extra_body)
        thinking = payload.get("thinking")
        if isinstance(thinking, dict) and thinking.get("type") in ("enabled", "adaptive"):
            # Manual thinking requires a budget below max_tokens, at least 1024.
            # Small helper tasks cannot use that mode within their own cap.
            if thinking["type"] == "enabled" and payload["max_tokens"] <= 1024:
                payload.pop("thinking")
            else:
                payload.pop("temperature", None)
                if thinking["type"] == "enabled" and type(thinking.get("budget_tokens")) is int:
                    reserved = max(1024, payload["max_tokens"] - 512)
                    payload["thinking"] = {**thinking, "budget_tokens": min(thinking["budget_tokens"], reserved)}
        retry_kw = dict(max_attempts=1, total_budget_s=remaining_request_budget(
            self._timeout(task, extra))) if fast_fail else {}
        if self.base_url is None:
            retry_kw["base_url"] = base
        if self.api_key is None:
            retry_kw["api_key"] = model_cfg.api_key() or ""
        data = self._post(payload, **retry_kw)
        blocks = data.get("content") or []
        text, only_thoughts = _visible_reply(task, "".join(
            b.get("text") or "" for b in blocks if b.get("type") == "text"))
        usage_raw = data.get("usage", {}) or {}
        usage = {"prompt_tokens": usage_raw.get("input_tokens", 0),
                 "completion_tokens": usage_raw.get("output_tokens", 0)}
        parsed = None
        if schema is not None and text:
            parsed = _try_parse(schema, text)
            if parsed is None and not fast_fail:
                retry_user = (
                    f"{user}\n\n你上一次的输出无法按 Schema 解析，请严格重新输出 JSON：\n{text[:2000]}"
                )
                payload["messages"] = payload["messages"] + [
                    {"role": "user", "content": retry_user}]
                data = self._post(payload, **retry_kw)
                blocks = data.get("content") or []
                text, only_thoughts = _visible_reply(task, "".join(
                    b.get("text") or "" for b in blocks if b.get("type") == "text"))
                parsed = _try_parse(schema, text)
        return Completion(text=text, data=parsed, usage=usage,
                          model=data.get("model", model),
                          latency_ms=int((time.time() - t0) * 1000),
                          reasoning_only=only_thoughts or not text.strip() and any(
                              b.get("type") in ("thinking", "redacted_thinking") for b in blocks),
                          finish_reason=_normalize_stop_reason(
                              data.get("stop_reason", "")))


class NativeAPIBackend(BaseBackend):
    """REST transports sharing the product's timeout, authentication and JSON contracts."""

    def __init__(self, protocol: str):
        self.protocol = protocol

    def _request(self, cfg, system, user, temperature, tokens, structured):
        base = normalize_base_url(self.protocol, cfg.base_url)
        if self.protocol == "openai_responses":
            return base + "/responses", {"model": cfg.name, "instructions": system, "input": user,
                                         "temperature": temperature, "max_output_tokens": tokens}
        if self.protocol == "gemini":
            generation = {"temperature": temperature, "maxOutputTokens": tokens}
            if structured:
                generation["responseMimeType"] = "application/json"
            return base + "/" + gemini_model_path(cfg.name) + ":generateContent", {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": generation,
            }
        payload = {"model": cfg.name, "stream": False,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                   "options": {"temperature": temperature, "num_predict": tokens}}
        if structured:
            payload["format"] = "json"
        return base + "/chat", payload

    def _usage(self, data: dict) -> dict:
        if self.protocol == "openai_responses":
            usage = data.get("usage") or {}
            counts = (usage.get("input_tokens", 0), usage.get("output_tokens", 0))
        elif self.protocol == "gemini":
            usage = data.get("usageMetadata") or {}
            counts = (usage.get("promptTokenCount", 0),
                      (usage.get("candidatesTokenCount") or 0) + (usage.get("thoughtsTokenCount") or 0))
        else:
            counts = (data.get("prompt_eval_count", 0), data.get("eval_count", 0))
        return {"prompt_tokens": counts[0], "completion_tokens": counts[1]}

    def _completion(self, data: dict, cfg: ModelConfig, key: str) -> Completion:
        usage = self._usage(data)
        if data.get("error") or data.get("status") == "failed":
            raise GenerationFailed(data.get("error") or "模型请求失败", key, usage)
        if self.protocol == "openai_responses":
            output = data.get("output") or []
            text = data.get("output_text") or "".join(
                part.get("text") or "" for item in output
                if item.get("type") == "message"
                for part in (item.get("content") or []) if part.get("type") == "output_text")
            finish = data.get("status", "")
            if finish == "completed":
                finish = "stop"
            elif finish == "incomplete":
                finish = (data.get("incomplete_details") or {}).get("reason") or finish
                if finish == "max_output_tokens":
                    finish = "length"
            details = (data.get("usage") or {}).get("output_tokens_details") or {}
            reasoned = bool(details.get("reasoning_tokens")) or any(item.get("type") == "reasoning" for item in output)
        elif self.protocol == "gemini":
            candidates = data.get("candidates") or []
            first = candidates[0] if candidates else {}
            parts = (first.get("content") or {}).get("parts") or []
            text = "".join(part.get("text") or "" for part in parts if not part.get("thought"))
            reason = first.get("finishReason") or (data.get("promptFeedback") or {}).get("blockReason", "")
            finish = {"MAX_TOKENS": "length", "STOP": "stop"}.get(reason, reason)
            thoughts = (data.get("usageMetadata") or {}).get("thoughtsTokenCount")
            reasoned = bool(thoughts) or any(part.get("thought") for part in parts)
        else:
            text = (data.get("message") or {}).get("content") or ""
            finish = data.get("done_reason") or ("stop" if data.get("done") else "")
            reasoned = bool((data.get("message") or {}).get("thinking"))
        return Completion(text=text, model=data.get("model") or data.get("modelVersion") or cfg.name,
                          finish_reason=finish, reasoning_only=reasoned and not text.strip(), usage=usage)

    def complete(self, *, task, model_cfg, system="", user="", schema=None, extra=None,
                 temperature=None, max_tokens=None, fast_fail=False) -> Completion:
        if not model_cfg.name or not model_cfg.base_url:
            raise ValueError("请配置服务地址并查询选择模型")
        key = model_cfg.api_key() or ""
        headers = protocol_headers(self.protocol, key)
        if schema is not None:
            system += _schema_instructions(schema, task, system)
        temp = model_cfg.temperature if temperature is None else temperature
        tokens = model_cfg.max_tokens if max_tokens is None else max_tokens
        url, payload = self._request(model_cfg, system, user, temp, tokens, schema is not None)
        # Merge nested thinking/sampling options into the generated request.
        # A shallow update would erase the token limit and JSON output mode.
        for name, value in model_cfg.extra_body.items():
            if name in ("generationConfig", "options") and name in payload:
                if not isinstance(value, dict):
                    raise ValueError(f"extra_body.{name} 需要 JSON 对象")
                payload[name].update(value)
            else:
                payload[name] = value
        started = time.monotonic()
        deadline = _deadline(self._timeout(task, extra) if fast_fail else 0)
        while True:
            remaining = (deadline - time.monotonic()) if deadline is not None else 0
            if deadline is not None and remaining <= 0:
                raise OperationBudgetExceeded("LLM operation budget exhausted")
            try:
                data = _post_json(url, payload, headers, key, 1 if fast_fail else 8, remaining)
                break
            except ProtocolStatusError as exc:
                detail = str(exc).lower()
                if exc.status_code not in (400, 422) or not _may_reject_json_mode(detail):
                    raise
                if self.protocol == "openai_responses" and "temperature" in detail and "temperature" in payload:
                    del payload["temperature"]
                    continue
                generation = payload.get("generationConfig", {})
                if self.protocol != "gemini" or "responseMimeType" not in generation:
                    raise
                # Keep the schema in the system prompt for older compatible gateways.
                del generation["responseMimeType"]
        result = self._completion(data, model_cfg, key)
        result.text, only_thoughts = _visible_reply(task, result.text)
        result.reasoning_only = result.reasoning_only or only_thoughts
        result.latency_ms = int((time.monotonic() - started) * 1000)
        if schema is not None:
            result.data = _try_parse(schema, result.text)
        return result


def make_protocol_backend(protocol: str, model_cfg: ModelConfig | None = None) -> BaseBackend:
    if protocol == "mock":
        return MockBackend()
    if protocol == "openai":
        return OpenAICompatBackend()
    if protocol == "anthropic":
        if model_cfg is None:
            return AnthropicMessagesBackend()
        return AnthropicMessagesBackend(model_cfg.base_url, model_cfg.api_key() or "", model_cfg.name)
    if protocol in {"openai_responses", "gemini", "ollama"}:
        return NativeAPIBackend(protocol)
    raise ValueError(f"不支持的 LLM 协议：{protocol}")


def make_backend(cfg) -> BaseBackend:
    if isinstance(cfg, ModelConfig):
        return make_protocol_backend(cfg.protocol, cfg)
    mode = cfg.effective_backend() if hasattr(cfg, "effective_backend") else str(cfg)
    return make_protocol_backend(mode)


# Anthropic stop_reason → 统一 finish_reason（design §3.2 评审第 2 条）：
# 截断判定只看归一化后的 == "length"，原样透传会让 anthropic 永不命中。
_ANTHROPIC_STOP_MAP = {
    "max_tokens": "length",
    "end_turn": "stop",
    "stop_sequence": "stop_sequence",
    "tool_use": "tool_use",
}


def _normalize_stop_reason(v) -> str:
    v = str(v or "")
    return _ANTHROPIC_STOP_MAP.get(v, v)


class MockBackend(BaseBackend):
    """离线规则后端：演示模式下撑起全部 task。"""

    def complete(self, *, task, model_cfg, system="", user="", schema=None,
                 extra=None, temperature=None, max_tokens=None,
                 fast_fail: bool = False) -> Completion:
        extra = extra or {}
        data = None
        if task == "extract":
            data = _mock_extract(schema, extra) if schema is not None else None
            if data is None:  # 无 schema：以宽松 JSON 文本输出同一规则抽取结果
                text = json.dumps({"atoms": _mock_extract_rules(extra)}, ensure_ascii=False)
                return Completion(text=text, data=None, model="mock", usage={},
                                  latency_ms=0)
        elif task == "analyze_query":
            data = _mock_analyze(schema, extra.get("question", ""))
        elif task == "generate":
            if schema is not None:
                data = _mock_generate(schema, extra)
            else:  # 无 schema：纯文本模板答案
                text = _mock_generate_text(extra)
                return Completion(text=text, data=None, model="mock", usage={},
                                  latency_ms=0)
        elif task == "judge":
            data = _mock_judge(schema, extra)
        elif extra.get("purpose") == "forget_scope":
            data = _mock_forget_scope(schema, extra)
        elif extra.get("purpose") == "forget_rewrite":
            data = _mock_forget_rewrite(schema, extra)
        else:
            data = None
        text = data.model_dump_json() if data is not None else ""
        return Completion(text=text, data=data, model="mock", usage={}, latency_ms=0)


def _mock_forget_scope(schema, extra: dict):
    """forget_scope 的离线规则实现：复用 ForgetService 的保守规则选择。"""
    from lmem.memory.forget import rule_scope_selection
    from lmem.memory.schema import MemoryCard
    request = str(extra.get("request", ""))
    cards = []
    for c in (extra.get("candidates") or []):
        if isinstance(c, MemoryCard):
            cards.append(c)
    selected = rule_scope_selection(request, cards)
    return schema.model_validate({
        "selected": [{"id": s.id, "evidence_span": s.evidence_span} for s in selected],
        "confidence": 0.9 if selected else 0.3,
        "reason_code": "mock_rule_scope" if selected else "mock_no_match"})


def _mock_forget_rewrite(schema, extra: dict):
    from lmem.textutils import tokenize
    kws = list(dict.fromkeys(tokenize(str(extra.get("request", "")))))[:12]
    return schema.model_validate({"keywords": kws})


# ---------------------------------------------------------------- 工具函数

def _schema_instructions(schema: Type[BaseModel], task: str = "", system: str = "") -> str:
    """Keep nested definitions so each local JSON Schema reference resolves."""
    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False, separators=(",", ":"))
    # Keep the extraction instruction and its suffix in the same language.
    # Switching languages just before a reply can translate literal evidence.
    if (task == "extract" and system.lstrip()[:1].isascii()
            and getattr(schema, "localize_schema_hint", True)):
        return ("\n\nReturn a JSON object conforming to this schema, without other text. "
                "Keep all source languages unchanged.\n" + schema_json)
    return "\n\n输出要求：只输出一个符合以下 JSON Schema 的 JSON 对象，不要输出任何其他文字。\n" + schema_json


def _try_parse(schema: Type[BaseModel], text: str) -> Optional[BaseModel]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return schema.model_validate_json(m.group(0))
    except ValidationError:
        return None


def _mock_extract_rules(extra: dict) -> list[dict]:
    """规则化抽取（返回原子 dict 列表）：schema 版与非 schema 版共用。

    P2 契约（design §3.3）：只扫描 role=="user"——Mock 不把助手建议伪装成
    用户事实；助手侧由规则提炼可识别的建议。每条 fact 附 quote
    （用户原文匹配片段，非生成的陈述句）。
    """
    from ..memory.updates import move_commitments, residence_claims

    turns = extra.get("turns", [])
    date = extra.get("date", "")
    facts: list[dict] = []
    pats = [
        (r"(?:我叫作|我叫|我的名字是)\s*([\u4e00-\u9fa5A-Za-z]{1,12})(?=[，。；,.!！;\s]|$)", "name", "名字"),
        (r"(?:我(?:现在|以前|一直|最近)?(?:特别|更|最)?(?:喜欢|爱)|我喜欢上了)\s*"
         r"(?:穿|吃|用|听|玩|看)?\s*"
         r"([\u4e00-\u9fa5A-Za-z0-9 ]{1,20}?)(?:[，。,.!！]|$)", "likes", "喜好"),
        (r"(?:我是一名|我是|我担任|我在做|我做|现在做|如今做|I (?:am|work as))\s*(?:一名)?"
         r"([\u4e00-\u9fa5A-Za-z]{1,12}?)(?:[，。,.!！]|$)", "job", "职业"),
        (r"(?:我(?:的生日)?(?:是|在)\s*(\d{4}[-/年]\d{1,2}[-/月]\d{1,2})|my birthday is (\S+))",
         "birthday", "生日"),
    ]
    cleanups = {"job": lambda v: re.sub(r"(的)?(新)?工作$", "", v)}

    def _clean(v: str, pred: str) -> str:
        v = re.sub(r"[了的啦哦]+$", "", v).strip()
        if pred in cleanups:
            v = cleanups[pred](v).strip()
        return v

    for t in turns:
        if t.get("role") != "user":
            continue
        content = t.get("content", "")
        homes, _ = residence_claims(content)
        for home in homes:
            facts.append(dict(subject="user", predicate="lives_in", value=home.value,
                              content=f"用户居住地：{home.value}", confidence=0.9,
                              quote=home.quote, date=home.effective_on or date))
        for kind, value, quote, _ in move_commitments(content):
            facts.append(dict(subject="user", predicate=kind, value=value, quote=quote,
                              assertion_type="plan" if kind == "plan" else "fact",
                              content=f"{kind}: {value}", confidence=0.9, date=date))
        for pat, pred, label in pats:
            matches = [(next((g for g in m.groups() if g), ""), m.group(0))
                       for m in re.finditer(pat, content)]
            for value, quote in matches:
                value = _clean(value.strip(), pred)
                if value:
                    facts.append({
                        "subject": "user", "predicate": pred, "value": value,
                        "content": f"用户{label}：{value}", "confidence": 0.9,
                        "quote": quote, "date": date,
                    })
    facts = [f for f in facts if f["confidence"] >= 0.5]
    return facts


# Mock 原子 kind 映射（design §3.3 第 2 条）
_MOCK_KIND = {"name": "profile", "lives_in": "profile", "job": "profile",
              "birthday": "profile", "likes": "preference", "dislikes": "preference",
              "cancelled_move": "event", "plan": "event"}


def _mock_extract(schema, extra: dict) -> BaseModel:
    """按 schema 分派（design §3.3）：
    - AtomOut（含 atoms）：每项 predicate/object/kind/date/quote/importance，
      object 取规则 value、importance 取 confidence、quote 是用户原文片段；
    - ExtractOut（含 cards）：保持旧字典字段（subject/predicate/value/
      content/confidence），保护 MemoryHarness 离线演示。"""
    fields = getattr(schema, "model_fields", {})
    if fields.keys() == {"topic", "entries"}:
        # A rule-only mock cannot infer missing options from free-form text.
        return schema.model_validate({"topic": "", "entries": []})
    facts = _mock_extract_rules(extra)
    if "atoms" in fields:
        atoms = [{
            "predicate": f["predicate"],
            "object": f["value"],
            "kind": _MOCK_KIND.get(f["predicate"], "other"),
            "assertion_type": f.get("assertion_type", "fact"),
            "date": f.get("date", ""),
            "quote": f.get("quote", ""),
            "importance": float(f["confidence"]),
        } for f in facts]
        return schema.model_validate({"atoms": atoms})
    cards = [{k: v for k, v in f.items() if k in
              ("subject", "predicate", "value", "content", "confidence")}
             for f in facts]
    return schema.model_validate({"cards": cards, "date": extra.get("date", "")})


def _mock_generate_text(extra: dict) -> str:
    """纯文本模板答案（供无 schema 的交互模式）。"""
    evidence = extra.get("evidence", [])
    if not evidence:
        return "(Mock 演示) 记忆中没有足够的证据回答这个问题。"
    top = evidence[:2]
    return "(Mock 演示) 根据记忆：" + "；".join(
        f"{e.get('content', '')}（{e.get('date', '')}）" for e in top)


def _mock_analyze(schema, question: str) -> BaseModel:
    q = question.lower()
    time_hit = re.search(
        r"(昨天|今天|去年|今年|上周|上个月|现在|最近|\d{4}年|\d{1,2}月|\d{1,2}日|yesterday|last \w+|now)", q
    )
    if time_hit:
        qtype = "temporal_reasoning"
    elif re.search(r"(以前|之前|原来|曾经|过去|used to)", q):
        qtype = "knowledge_update"
    elif re.search(r"(哪些|几次|每次|分别|一共|all|how many|every)", q):
        qtype = "multi_session"
    elif re.search(r"(喜欢|爱好|偏好|讨厌|like|prefer|favorite)", q):
        qtype = "single_session_preference"
    elif re.search(r"我|i ", q):
        qtype = "single_session_user"
    else:
        qtype = "single_session_assistant"
    kws = list(dict.fromkeys(tokenize(question)))
    return schema.model_validate({
        "qtype": qtype,
        "entities": [],
        "time_expressions": [time_hit.group(0)] if time_hit else [],
        "subqueries": [],
        "keywords": kws[:24],
    })


def _mock_generate(schema, extra: dict) -> BaseModel:
    evidence = extra.get("evidence", [])
    abstain_hint = extra.get("abstain_hint", False)
    if not evidence or abstain_hint:
        return schema.model_validate({
            "answer": "（Mock 演示）记忆中没有足够的证据回答这个问题，我选择拒答。",
            "citations": [], "confidence": 0.9, "abstained": True,
        })
    question = extra.get("question", "").lower()
    field = ""
    if re.search(r"住在|住哪|住址|where.*liv", question):
        field = "lives_in"
    elif re.search(r"喜欢|偏好|favorite|prefer", question):
        field = "likes"
    selected = [e for e in evidence if field and e.get("predicate") == field] or evidence
    if field:
        past = bool(re.search(r"以前|曾经|previously|used to|\bbefore\b", question))
        historical = [e for e in selected if e.get("valid_to")]
        if past:
            historical = historical or [e for e in selected if re.search(
                r"以前|曾经|previously|used to", e.get("content", ""), re.I)]
            if not historical and field == "likes":
                # Preferences can coexist. A dated earlier statement supports what
                # the user liked then even when that preference is still active.
                dated = [e for e in selected if e.get("predicate") == field and e.get("valid_from")]
                days = sorted({e["valid_from"] for e in dated})
                if len(days) > 1:
                    historical = [e for e in dated if e["valid_from"] == days[-2]]
            if not historical:
                return schema.model_validate({"answer": "（Mock 演示）缺少此前状态的证据。",
                                              "citations": [], "confidence": 0.9, "abstained": True})
        selected = historical if past else [e for e in selected if not e.get("valid_to")] or selected
    chosen = selected[0]
    cites = [chosen["cite"]]
    answer = (
        "（Mock 演示）" + chosen["content"]
    )
    return schema.model_validate({
        "answer": answer, "citations": cites,
        "claims": [{"claim": answer, "citations": cites}],
        "confidence": 0.8, "abstained": False,
    })


def _mock_judge(schema, extra: dict) -> BaseModel:
    # 演示判卷：答案与标准答案有任意重叠 token 即算 correct
    hyp = set(tokenize(extra.get("hypothesis", "")))
    gold = set(tokenize(extra.get("answer", "")))
    overlap = hyp & gold
    verdict = "correct" if overlap and len(overlap) >= max(1, len(gold) * 0.3) else "incorrect"
    return schema.model_validate({"verdict": verdict, "reason": "mock 重叠率判定"})
