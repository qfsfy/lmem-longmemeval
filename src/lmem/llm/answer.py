"""Per-question allowance for the reader, independent of retrieval and writes."""
from __future__ import annotations

import time
from dataclasses import replace

from .client import BaseBackend, Completion, GenerationFailed, OperationBudgetExceeded, remaining_request_budget
from ..config import ModelConfig
from ..resilience import ResilienceConfig

_INITIAL_TOKENS = 1024


class AnswerIncomplete(Exception):
    """A generation limit is local to the question, not a provider outage."""


def _thinking_enabled(cfg: ModelConfig) -> bool:
    body = cfg.extra_body
    thinking = body.get("thinking", cfg.thinking)
    if isinstance(thinking, dict):
        thinking = thinking.get("type")
    reasoning = body.get("reasoning")
    generation = body.get("generationConfig")
    gemini = generation.get("thinkingConfig") if isinstance(generation, dict) else None
    if isinstance(gemini, dict) and gemini and gemini.get("thinkingBudget") != 0:
        return True
    template = body.get("chat_template_kwargs")
    options = (thinking, body.get("think"), body.get("enable_thinking"), body.get("reasoning_effort"),
               template.get("enable_thinking") if isinstance(template, dict) else None,
               reasoning.get("effort") if isinstance(reasoning, dict) else None)
    return any(value in (True, "enabled", "adaptive", "minimal", "low", "medium", "high", "xhigh", "max")
               for value in options)


def bounded_reader_config(cfg: ModelConfig) -> ModelConfig:
    """Keep lower provider ceilings, without letting extra_body override a later cap."""
    body = dict(cfg.extra_body)
    limits = [cfg.max_tokens]
    for key in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
        limits.append(body.pop(key, None))
    for section, key in (("generationConfig", "maxOutputTokens"), ("options", "num_predict")):
        if isinstance(body.get(section), dict):
            body[section] = dict(body[section])
            limits.append(body[section].pop(key, None))
    limit = min(n for n in limits if type(n) is int and n > 0)
    # Only the first candidate is read. Don't multiply the bill for unused candidates.
    if "n" in body:
        body["n"] = 1
    if isinstance(body.get("generationConfig"), dict) and "candidateCount" in body["generationConfig"]:
        body["generationConfig"]["candidateCount"] = 1
    if "max_completion_tokens" in cfg.extra_body:
        body["max_completion_tokens"] = limit
    return replace(cfg, max_tokens=limit, extra_body=body)


class AnswerBudget:
    """One instance per answer, shared across primary, backup and optional revisions."""

    def __init__(self, limit: int, timeout_s: float | None, resilience: ResilienceConfig, meta: dict):
        self.remaining = limit
        self.timeout_s = timeout_s
        self.resilience = resilience
        self.meta = meta
        meta.update(answer_max_tokens=limit, answer_attempts=0, answer_retried=False, usage={})

    def _record(self, usage: dict, allowance: int) -> None:
        for key in ("prompt_tokens", "completion_tokens"):
            count = usage.get(key)
            if type(count) is int and count > 0:
                totals = self.meta["usage"]
                totals[key] = totals.get(key, 0) + count
        used = usage.get("completion_tokens")
        # A number of compatible gateways omit usage or return zero on truncation.
        # Reserve the entire request in that case, without inventing billed usage.
        if type(used) is not int or used <= 0:
            used = allowance
            if allowance:
                self.meta["answer_usage_incomplete"] = True
        self.remaining -= used

    def _timeout(self, expanded: bool) -> float:
        timeout = self.timeout_s or self.resilience.llm_timeout_s
        if expanded and self.timeout_s is None and timeout == ResilienceConfig.llm_timeout_s:
            # Spend the remainder of the original operation deadline. Keep a
            # manually shortened per-request timeout, even on the second call.
            return min(ResilienceConfig.operation_timeout_s, self.resilience.operation_timeout_s)
        return timeout

    def complete(self, backend: BaseBackend, *, model_cfg: ModelConfig, extra=None, **request) -> Completion:
        model_cfg = bounded_reader_config(model_cfg)
        limit = min(model_cfg.max_tokens, self.remaining)
        expanded = _thinking_enabled(model_cfg) or self.meta["answer_retried"]
        allowance = limit if expanded or limit <= 2 * _INITIAL_TOKENS else _INITIAL_TOKENS
        retry = False
        while allowance >= 16:
            timeout = self._timeout(expanded)
            deadline = time.monotonic() + remaining_request_budget(timeout)
            if retry:
                self.meta["answer_retried"] = True
            self.meta["answer_attempts"] += 1
            try:
                out = backend.complete(model_cfg=replace(model_cfg, max_tokens=allowance),
                                       extra={**(extra or {}), "answer_timeout_s": timeout}, **request)
            except GenerationFailed as exc:
                self._record(exc.usage, 0)
                raise
            except Exception:
                # SDKs report elapsed deadlines as several different network errors.
                # An early connection failure still goes through the normal circuit.
                if time.monotonic() < deadline:
                    raise
                self._record({}, allowance)
                raise OperationBudgetExceeded("Answer deadline reached") from None
            usage = getattr(out, "usage", None) or {}
            self._record(usage, allowance)
            finish = getattr(out, "finish_reason", "")
            empty = not (out.text or "").strip() and getattr(out, "data", None) is None
            at_cap = usage.get("completion_tokens") == allowance
            reasoned = empty and finish in ("", "stop") and (getattr(out, "reasoning_only", False) or at_cap)
            truncated = finish == "length" or reasoned
            if not truncated:
                if empty:
                    raise AnswerIncomplete("empty_completion")
                return out
            # Don't trust even parseable, partially generated JSON. Increase the
            # allowance at most once, only when another call can get more space.
            available = min(limit, self.remaining)
            if ((extra or {}).get("reader_stage") == "source_recall"
                    or self.meta["answer_retried"] or available <= allowance):
                break
            expanded = retry = True
            allowance = available
        raise AnswerIncomplete("answer_token_limit")
