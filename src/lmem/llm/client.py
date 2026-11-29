"""LLM 后端抽象。

- OpenAICompatBackend：任何 OpenAI 兼容端点（智谱/Z.ai/OpenAI/本地 vLLM）；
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
from ..network import loopback_proxy_mounts, openai_http_client
from ..textutils import tokenize


operation_deadline: ContextVar[float | None] = ContextVar("llm_operation_deadline", default=None)


class OperationBudgetExceeded(TimeoutError):
    """The caller's shared model budget expired before another request."""


def remaining_request_budget(timeout_s: float) -> float:
    deadline = operation_deadline.get()
    if deadline is None:
        return timeout_s
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise OperationBudgetExceeded("LLM operation budget exhausted")
    return min(timeout_s, remaining)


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


class BaseBackend:
    fast_fail_timeout_s: float = 15.0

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
        key = (model_cfg.base_url, model_cfg.api_key() or "")
        with self._client_lock:
            if self._closed:
                raise RuntimeError("LLM backend is closed")
            if key not in self._clients:
                from openai import OpenAI
                self._clients[key] = OpenAI(
                    base_url=model_cfg.base_url, api_key=model_cfg.api_key() or "EMPTY",
                    max_retries=0, http_client=openai_http_client(),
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
        deadline = (time.monotonic() + total_budget_s) if total_budget_s > 0 else None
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

    def complete(self, *, task, model_cfg, system="", user="", schema=None,
                 extra=None, temperature=None, max_tokens=None,
                 fast_fail: bool = False) -> Completion:
        if not model_cfg.base_url or not model_cfg.name:
            raise ValueError("请配置服务地址并查询选择模型")
        client = self._client(model_cfg)
        retry_kw = dict(max_attempts=1, total_budget_s=remaining_request_budget(
            self.fast_fail_timeout_s)) if fast_fail else {}
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if schema is not None:
            messages[0]["content"] += _schema_instructions(schema)
        kwargs: dict[str, Any] = dict(
            model=model_cfg.name,
            messages=messages,
            temperature=model_cfg.temperature if temperature is None else temperature,
            max_tokens=model_cfg.max_tokens if max_tokens is None else max_tokens,
        )
        eb = self._extra_body(model_cfg)
        if (fast_fail and schema is not None and task in ("extract", "adjudicate_update", "read_update_timeline")
                and model_cfg.name == "glm-5.3-flash"
                and model_cfg.base_url.rstrip("/") == "https://open.bigmodel.cn/api/coding/paas/v4"):
            # Reasoning and JSON share the output budget on this endpoint.
            eb.setdefault("reasoning_effort", "low")
        if eb:
            kwargs["extra_body"] = eb
        if schema is not None:
            kwargs["response_format"] = {"type": "json_object"}

        t0 = time.time()
        resp = self._create_with_retry(client, kwargs, **retry_kw)
        text = resp.choices[0].message.content or ""
        usage = {}
        if getattr(resp, "usage", None):
            usage = {
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
            }

        data = None
        if schema is not None:
            data = _try_parse(schema, text)
            if data is None and not fast_fail:  # Interactive calls degrade without another request.
                retry_user = (
                    f"{user}\n\n你上一次的输出无法按 Schema 解析，请严格重新输出 JSON：\n{text[:2000]}"
                )
                kwargs["messages"] = messages + [{"role": "user", "content": retry_user}]
                resp = self._create_with_retry(client, kwargs, **retry_kw)
                text = resp.choices[0].message.content or ""
                data = _try_parse(schema, text)
        return Completion(
            text=text,
            data=data,
            usage=usage,
            model=model_cfg.name,
            latency_ms=int((time.time() - t0) * 1000),
            finish_reason=(getattr(resp.choices[0], "finish_reason", "")
                           or "" if resp.choices else ""),
        )


class AnthropicMessagesBackend(BaseBackend):
    """Anthropic Messages 协议客户端（httpx 直连，兼容任何 anthropic-messages 端点）。

    环境变量/参数：ANTHROPIC_BASE_URL（默认 https://api.anthropic.com）、
    ANTHROPIC_API_KEY、ANTHROPIC_MODEL（默认 claude-sonnet-4-20250514）。
    JSON Schema 约束以提示词后缀方式下发（该协议无 response_format）。
    """

    def __init__(self, base_url: Optional[str] = None, api_key: Optional[str] = None,
                 model: Optional[str] = None) -> None:
        import os
        self.base_url = (base_url if base_url is not None else os.environ.get(
            "ANTHROPIC_BASE_URL", "https://api.anthropic.com")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        self.model = model if model is not None else os.environ.get("ANTHROPIC_MODEL", "")

    def _post(self, payload: dict, max_attempts: int = 8,
              total_budget_s: float = 0.0) -> dict:
        """POST /v1/messages：HTTP 状态类长退避；fast_fail 时 1 次 + 15s 预算
        （design §3.2，与 OpenAICompatBackend 的 fast_fail 语义对齐——交互
        路径总是传 fast_fail=True，不支持该形参会直接 TypeError）。"""
        import httpx
        base = self.base_url.removesuffix("/messages").removesuffix("/v1")
        url = f"{base}/v1/messages"
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01",
                   "content-type": "application/json"}
        last = None
        deadline = (time.monotonic() + total_budget_s) if total_budget_s > 0 else None
        for attempt in range(max_attempts):
            _rate_limiter.wait_turn(deadline=deadline)
            remaining = deadline - time.monotonic() if deadline is not None else 300.0
            if remaining <= 0:
                raise last or TimeoutError("LLM request budget exhausted")
            try:
                with httpx.Client(timeout=remaining if deadline else 300.0,
                                  mounts=loopback_proxy_mounts()) as cli:
                    r = cli.post(url, json=payload, headers=headers)
                if r.status_code in (429, 500, 502, 503, 529):
                    last = RuntimeError(f"{r.status_code}: {r.text[:200]}")
                else:
                    r.raise_for_status()
                    return r.json()
            except Exception as e:  # noqa: BLE001
                resp = getattr(e, "response", None)
                if resp is not None and getattr(resp, "status_code", 0) \
                        not in (408, 429, 500, 502, 503, 529):
                    raise  # 永久性 4xx（密钥/参数错误）不重试，快速暴露
                name = type(e).__name__
                if not any(x in name for x in RETRYABLE_EXC_FRAGMENTS + ("Status", "HTTP")):
                    raise
                last = e
            if attempt + 1 >= max_attempts:
                raise last
            wait = min(60.0, (2 ** attempt) * 2.5)
            if deadline is not None and time.monotonic() + wait > deadline:
                raise last  # type: ignore[misc]
            print(f"[anthropic] backoff {wait:.0f}s (attempt {attempt + 1})",
                  file=sys.stderr, flush=True)
            time.sleep(wait)
        raise last  # type: ignore[misc]

    def complete(self, *, task, model_cfg, system="", user="", schema=None,
                 extra=None, temperature=None, max_tokens=None,
                 fast_fail: bool = False) -> Completion:
        if not self.base_url or not model_cfg.name:
            raise ValueError("请配置服务地址并查询选择模型")
        t0 = time.time()
        sys_text = system
        if schema is not None:
            sys_text += _schema_instructions(schema)
        payload = {
            "model": model_cfg.name,
            "max_tokens": model_cfg.max_tokens if max_tokens is None else max_tokens,
            "temperature": model_cfg.temperature if temperature is None else temperature,
            "system": sys_text,
            "messages": [{"role": "user", "content": user}],
        }
        retry_kw = dict(max_attempts=1, total_budget_s=remaining_request_budget(
            self.fast_fail_timeout_s)) if fast_fail else {}
        data = self._post(payload, **retry_kw)
        blocks = data.get("content", [])
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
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
                blocks = data.get("content", [])
                text = "".join(b.get("text", "") for b in blocks
                               if b.get("type") == "text")
                parsed = _try_parse(schema, text)
        return Completion(text=text, data=parsed, usage=usage,
                          model=data.get("model", model_cfg.name),
                          latency_ms=int((time.time() - t0) * 1000),
                          finish_reason=_normalize_stop_reason(
                              data.get("stop_reason", "")))


def make_backend(cfg) -> BaseBackend:
    mode = cfg.effective_backend() if hasattr(cfg, "effective_backend") else str(cfg)
    return MockBackend() if mode == "mock" else OpenAICompatBackend()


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

def _schema_instructions(schema: Type[BaseModel]) -> str:
    """Keep nested definitions so each local JSON Schema reference resolves."""
    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False, separators=(",", ":"))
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
    用户事实；助手侧只经 _assistant_notes 成为笔记卡。每条 fact 附 quote
    （用户原文匹配片段，非生成的陈述句）。
    """
    from ..memory.updates import residence_in

    turns = extra.get("turns", [])
    date = extra.get("date", "")
    facts: list[dict] = []
    pats = [
        (r"(?:我叫|我的名字是|我叫作)\s*([\u4e00-\u9fa5A-Za-z]{1,12})", "name", "名字"),
        (r"(?:我(?:现在|以前|一直|最近)?(?:特别|更|最)?(?:喜欢|爱)|我喜欢上了)\s*"
         r"(?:穿|吃|用|听|玩|看)?\s*"
         r"([\u4e00-\u9fa5A-Za-z0-9 ]{1,20}?)(?:[，。,.!！]|$)", "likes", "喜好"),
        # Fallback for implicit Chinese move phrases such as “移居上海”.
        (r"(?:我住在|我搬到了?|搬到|移居(?:到|在)?|定居(?:在|于)?|搬去)\s*"
         r"([\u4e00-\u9fa5A-Za-z]{1,20}?)(?:[，。,.!！]|$)", "lives_in", "居住地"),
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
        residence, _ = residence_in(content)
        for pat, pred, label in pats:
            fact_date = date
            if pred == "lives_in" and residence:
                matches = [(residence.value, residence.quote)]
                fact_date = residence.effective_on or date
            else:
                matches = [(next((g for g in m.groups() if g), ""), m.group(0))
                           for m in re.finditer(pat, content)]
            for value, quote in matches:
                value = _clean(value.strip(), pred)
                if value:
                    facts.append({
                        "subject": "user", "predicate": pred, "value": value,
                        "content": f"用户{label}：{value}", "confidence": 0.9,
                        "quote": quote, "date": fact_date,
                    })
    facts = [f for f in facts if f["confidence"] >= 0.5]
    return facts


# Mock 原子 kind 映射（design §3.3 第 2 条）
_MOCK_KIND = {"name": "profile", "lives_in": "profile", "job": "profile",
              "birthday": "profile", "likes": "preference", "dislikes": "preference"}


def _mock_extract(schema, extra: dict) -> BaseModel:
    """按 schema 分派（design §3.3）：
    - AtomOut（含 atoms）：每项 predicate/object/kind/date/quote/importance，
      object 取规则 value、importance 取 confidence、quote 是用户原文片段；
    - ExtractOut（含 cards）：保持旧字典字段（subject/predicate/value/
      content/confidence），保护 MemoryHarness 离线演示。"""
    facts = _mock_extract_rules(extra)
    fields = getattr(schema, "model_fields", {})
    if "atoms" in fields:
        atoms = [{
            "predicate": f["predicate"],
            "object": f["value"],
            "kind": _MOCK_KIND.get(f["predicate"], "other"),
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
