"""InteractiveMemory —— Web GUI / CLI 对话 / REST API / MCP 四端共用的记忆系统门面。

协议选择（--llm）：
- mock       零 API 离线演示（规则抽取 + 模板生成）
- openai / openai_responses / anthropic / gemini / ollama 使用显式选择的远端或本地服务

嵌入档位（--embed）：
- none    纯词法（BM25，默认，零模型）
- openai / gemini / ollama 使用显式嵌入服务；已保存的历史档位继续兼容
"""

from __future__ import annotations

import hashlib
from functools import wraps
import os
import sys
import threading
import time
import weakref
from dataclasses import dataclass, field, replace
from typing import Optional
from lmem.verification import (DEFAULT_VERIFICATION_STRATEGY, VerificationStrategy,
                               validate_verification_strategy)

from lmem.llm.client import (BaseBackend, OperationBudgetExceeded, make_protocol_backend,
                             operation_deadline, remaining_request_budget)
from lmem.llm.answer import AnswerBudget, AnswerIncomplete, bounded_reader_config
from lmem.memory.forget import ForgetService
from lmem.memory.excerpts import (MAX_CONFIGURED_EXCERPTS, MAX_EXCERPTS, MAX_FUSED_EXCERPTS,
                                 interleave_excerpts, retrieve_excerpts)
from lmem.memory.memory_types import (focus_working_answer, memory_type, prioritize_recent_facts,
                                     rank_memory_types, refers_to_working_memory)
from lmem.memory.facts import direct_fact_hit
from lmem.memory.routing import plan_evidence, prefer_direct_excerpt, route_cards
from lmem.memory.schema import MemoryCard, Session, Turn
from lmem.memory.input_pipeline import SourceSpan, parse_text_sessions
from lmem.memory.grounding import contextual_episodes
from lmem.memory.sources import SourceRevisionChanged
from lmem.memory.source_recall import linked_sentence, still_visible
from lmem.memory.strength import DecayConfig, load_decay_config
from lmem.memory.store import MemoryStore
from lmem.memory.timebase import normalize_day_strict, query_dates, today_iso
from lmem.memory.writer import delete_session_cards
from lmem.network import normalize_base_url, redact_detail
from systems.index import DenseIndex
from systems.write import (AtomStore, ExtractionResult, _EXTRACT_REASON_CN, dedupe_atoms,
                           extract_atoms_with_status)
from systems.update_review import load_prior_states
from systems.retrieval import retrieve_atoms
from systems.query import analyze_query_rules
from systems.prompts import ABSTAIN_PHRASE, GEN_SYSTEM_V3
from systems.prompts import evidence_lines, build_prompt, RETRY_ADDON
from systems.evidence import (bind_numbered_replies, budget_evidence, DEFAULT_EVIDENCE_TOKENS,
                              host_fact, numbered_reference)
from systems.runner import ABSTAIN   # 官方拒答串唯一来源（版本文件各自冻结不改）

# 提示级别排序（§3.6）：warning > info > none
_LEVEL_ORDER = {"none": 0, "info": 1, "warning": 2}
_HEALTHY_EXTRACTION_REASONS = {"ok", "valid_empty", "empty_input", "deferred"}

# 首次检索等待后台索引预热的预算（秒，评审：首个 search/answer 工具调用不得
# 同步嵌入整库——10^4 卡约 70s 会超 agent 侧工具超时）。预热未完成时本轮
# 退化为纯 BM25，索引建好后自动恢复混合检索。
_INDEX_WAIT_S = 2.0
# 预热失败后的后台退避重试（检索路径只调度，不同步重建整库）
_INDEX_RETRY_MIN_S = 5.0
_INDEX_RETRY_MAX_S = 60.0


def _tracked_operation(method=None, *, answer=False):
    if method is None:
        return lambda fn: _tracked_operation(fn, answer=answer)

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        self._begin_operation()
        token = None
        deadline = operation_deadline.get()
        if deadline is None or (answer and self.answer_timeout_s is not None):
            timeout = (self.answer_timeout_s if answer else None) or self.resilience.operation_timeout_s
            local_deadline = time.monotonic() + timeout
            token = operation_deadline.set(min(local_deadline, deadline) if deadline is not None else local_deadline)
        try:
            # On reopening or after sleep, expire plaintext before any public read.
            self.sources.expire_due()
            return method(self, *args, **kwargs)
        finally:
            if token is not None:
                operation_deadline.reset(token)
            self._end_operation()
    return wrapped


def _guard_initialization(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        try:
            method(self, *args, **kwargs)
        except BaseException:
            # Constructors may fail after opening a database or HTTP pool.
            if hasattr(self, "_close_lock"):
                self._release_resources()
            raise
    return wrapped


# ---------------------------------------------------------------- 配置解析

@dataclass
class LLMChoice:
    protocol: str = "mock"
    model: Optional[str] = None
    base_url: Optional[str] = None
    api_key: Optional[str] = field(default=None, repr=False)   # 明文或 ENV:VARNAME
    extra_body: dict = field(default_factory=dict, repr=False)

    def resolve_key(self) -> Optional[str]:
        if not self.api_key:
            return None
        if self.api_key.startswith("ENV:"):
            return os.environ.get(self.api_key[4:])
        return self.api_key


@dataclass
class EmbedChoice:
    tier: str = "none"
    url: Optional[str] = None
    model: Optional[str] = None
    api_key: Optional[str] = field(default=None, repr=False)
    timeout_s: float = 15.0
    cache_path: Optional[str] = None


def resolve_embedder(choice: EmbedChoice):
    from systems.embedders import make_embedder
    from systems.model_catalog import resolve_api_key
    if choice.tier not in ("openai", "gemini", "ollama", "none", "small", "qwen4b", "qwen8b", "zhipu", "onnx",
                            "onnx_sub", "auto", "fastembed"):
        raise ValueError(f"未知嵌入档位: {choice.tier}")
    key, error = resolve_api_key(choice.api_key)
    if error and choice.tier not in ("none",):
        raise ValueError(error)
    kwargs = {"cache_path": choice.cache_path} if choice.cache_path is not None else {}
    return make_embedder(choice.tier, url=choice.url, model=choice.model, api_key=key,
                         timeout_s=choice.timeout_s, **kwargs)


def resolve_openai_endpoint(c: LLMChoice) -> tuple[str, str, str]:
    """Compatibility helper for callers inspecting an OpenAI-compatible profile."""
    try:
        base = normalize_base_url("openai", c.base_url) if c.base_url else ""
    except ValueError:
        base = ""
    return base, (c.model or "").strip(), c.resolve_key() or ""


def _connection_model(choice, max_tokens):
    from lmem.config import ModelConfig
    if choice.protocol == "mock":
        return ModelConfig(protocol="mock", name="mock", temperature=0.0, max_tokens=max_tokens)
    return ModelConfig(protocol=choice.protocol, name=(choice.model or "").strip(),
                       base_url=normalize_base_url(choice.protocol, choice.base_url) if choice.base_url else "",
                       api_key_value=choice.api_key or "", temperature=0.0, max_tokens=max_tokens,
                       extra_body=dict(choice.extra_body))


# ---------------------------------------------------------------- 门面

class InteractiveMemory:
    """长期记忆系统交互式门面：可对话、可写入、可检索、可统计、可重置。

    遗忘与强度衰减（design.md §4/§6）：
    - 构造时经唯一 loader 解析 DecayConfig（默认关闭）并挂到 store；
    - answer 的 final_evidence = 实际送入最终一次生成调用的卡（重试为 focus），
      生产路径默认 touch（A0/A1/A2 与 unlearning 各臂用 touch_on_answer=False 关闭）；
    - forget()/forget_confirm()/restore_forget() 委托 ForgetService（软失效）。
    """

    @_guard_initialization
    def __init__(self, llm: LLMChoice | None = None, embed: EmbedChoice | None = None,
                 store_path: Optional[str] = None, verify: bool | None = None,
                 decay_cfg: DecayConfig | None = None,
                 touch_on_answer: bool = True, *, store=None, backend=None,
                 model_config=None, owns_store=None, owns_backend=None,
                 harness_config=None, evidence_tokens: int = DEFAULT_EVIDENCE_TOKENS,
                 supersede_on_conflict: bool = True, capacity: int | None = 400,
                 fallback=None, resilience=None, space: str = "default",
                 semantic_updates: bool = True, semantic_update_lookup: bool = True,
                 contrastive_updates: bool = True, derived_only: bool = False,
                 source_retention_minutes: int | None = 30, source_recall: bool = True,
                 source_excerpts: bool = False, avoid_full_source_sessions: bool = False,
                 verification_strategy: VerificationStrategy | None = None,
                 excerpt_ranking: str = "passage", excerpt_limit: int = MAX_EXCERPTS,
                 typed_memory: bool = False, answer_max_tokens: int = 8192,
                 answer_timeout_s: float | None = None, adaptive_retrieval: bool = False,
                 detailed_events: bool = False, repair_replies: bool = False,
                 recover_zh_replies: bool = False, link_zh_states: bool = False,
                 structured_retrieval: bool = False) -> None:
        from lmem.spaces import validate_space
        if verification_strategy is None:
            verification_strategy = getattr(harness_config, "verification_strategy", DEFAULT_VERIFICATION_STRATEGY)
        self.verification_strategy = validate_verification_strategy(verification_strategy)
        self.space = validate_space(space)
        if excerpt_ranking not in {"passage", "dialogue", "dialogue_fused"}:
            raise ValueError(f"Unknown excerpt ranking: {excerpt_ranking}")
        self.excerpt_ranking = excerpt_ranking
        max_excerpts = MAX_FUSED_EXCERPTS if excerpt_ranking == "dialogue_fused" else MAX_CONFIGURED_EXCERPTS
        if type(excerpt_limit) is not int or not 1 <= excerpt_limit <= max_excerpts:
            raise ValueError(f"excerpt_limit must be an integer from 1 to {max_excerpts}")
        self.excerpt_limit = excerpt_limit
        self.typed_memory = typed_memory
        if type(recover_zh_replies) is not bool:
            raise ValueError("recover_zh_replies must be a boolean")
        if type(link_zh_states) is not bool:
            raise ValueError("link_zh_states must be a boolean")
        if type(structured_retrieval) is not bool:
            raise ValueError("structured_retrieval must be a boolean")
        self.structured_retrieval = structured_retrieval
        self.detailed_events = detailed_events
        self.repair_replies = repair_replies
        self.recover_zh_replies = recover_zh_replies
        self.adaptive_retrieval = adaptive_retrieval
        if derived_only and source_excerpts:
            raise ValueError("Source excerpts require archive storage (derived_only=False)")
        self.source_retention_minutes = 0 if derived_only else source_retention_minutes
        self.source_recall = bool(source_recall and self.source_retention_minutes != 0)
        self.source_excerpts = source_excerpts and self.source_retention_minutes != 0
        self.avoid_full_source_sessions = (avoid_full_source_sessions or excerpt_limit > MAX_EXCERPTS
                                         or excerpt_ranking == "dialogue_fused")
        if store is not None and getattr(store, "space", "default") != self.space:
            raise ValueError("Injected store belongs to a different memory space")
        self._closed = False
        self._close_lock = threading.RLock()
        self._resources_released = False
        self._operation_condition = threading.Condition(threading.RLock())
        self._active_operations = 0
        self._operation_threads: dict[int, int] = {}
        self._closing = False
        self._stop_event = threading.Event()
        self._owns_store = store is None if owns_store is None else owns_store
        self._owns_backend = backend is None if owns_backend is None else owns_backend
        self._injected_model_config = model_config
        self.harness_config = harness_config
        self.evidence_tokens = evidence_tokens
        if type(answer_max_tokens) is not int or not 64 <= answer_max_tokens <= 65536:
            raise ValueError("answer_max_tokens must be an integer from 64 to 65536")
        if answer_timeout_s is not None and (
                type(answer_timeout_s) not in (int, float) or not 0 < answer_timeout_s <= 600):
            raise ValueError("answer_timeout_s must be greater than 0 and at most 600")
        self.answer_max_tokens = answer_max_tokens
        self.answer_timeout_s = answer_timeout_s
        self._fallback_instance = None
        self._route_lock = threading.RLock()
        self._route_trace = threading.local()
        from lmem.runtime import FallbackConfig, ResilienceConfig
        from systems.model_catalog import resolve_api_key
        self.resilience = resilience if resilience is not None else ResilienceConfig.from_env()
        self.fallback = fallback if fallback is not None else FallbackConfig.from_env()
        choice = llm or LLMChoice()
        key, self._llm_key_error = resolve_api_key(choice.api_key)
        self.llm_choice = replace(choice, api_key=key)
        self.semantic_updates = semantic_updates and self.llm_choice.protocol != "mock"
        self.semantic_update_lookup = semantic_update_lookup
        self.contrastive_updates = self.semantic_updates and contrastive_updates
        fallback_key, self._fallback_key_error = resolve_api_key(self.fallback.api_key)
        self.fallback = replace(self.fallback, api_key=fallback_key)
        self.embed_choice = replace(embed or EmbedChoice(),
                                    timeout_s=self.resilience.embedding_timeout_s)
        self.backend: BaseBackend = backend if backend is not None else self._make_backend()
        self.backend.fast_fail_timeout_s = self.resilience.llm_timeout_s
        self.store = store if store is not None else MemoryStore(store_path or ":memory:", space=self.space)
        if self.space != "default":
            from pathlib import Path
            cache_path = (":memory:" if self.store.path == ":memory:" else
                          str(Path(self.store.path).parent / "emb_cache.sqlite3"))
            self.embed_choice = replace(self.embed_choice, cache_path=cache_path)
        # design §4.1：InteractiveMemory 构造时 loader 并传 store（桌面 State.start
        # 与 MCP 共用）；优先级 代码默认 < 显式入参 < LMEM_DECAY_* 环境变量
        self.store.decay_cfg = decay_cfg if decay_cfg is not None \
            else load_decay_config()
        self.atoms = AtomStore(
            self.store,
            derived_only=derived_only,
            guard_updates=harness_config is None,
            capacity=(harness_config.writer.capacity if harness_config is not None else capacity))
        self.atoms.supersede_on_conflict = supersede_on_conflict
        if harness_config is not None:
            self.atoms.supersede_on_conflict = harness_config.writer.supersede_on_conflict
        self.sources = self.atoms.sources
        self.event_history = None
        if link_zh_states and semantic_updates:
            from lmem.memory.event_history import EventHistory
            self.event_history = self.atoms.event_history = EventHistory(self.sources)
        self.sources.configure_retention(self.source_retention_minutes)
        self.sources.expire_due()
        self.embed_status = "ok"
        try:
            self.embedder = resolve_embedder(self.embed_choice)
        except Exception as exc:
            self.embedder = None
            reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            self.embed_status = f"unavailable: {reason}; using BM25"
        self.index = None
        if self.embedder is not None:
            self.index = DenseIndex(self.embedder, cooldown_s=self.resilience.embedding_cooldown_s)
        # mock 无需核验；真实模型默认开启证据核验
        self.verify = (self.llm_choice.protocol != "mock") if verify is None else verify
        self.touch_on_answer = touch_on_answer   # 评测臂/unlearning 置 False
        self._forget_service: Optional[ForgetService] = None
        # 评审 Bug2：构造期不再全量嵌入整库（万卡级同步嵌入会重新拖爆 MCP
        # 启动预算）——改为后台 daemon 预热；首次检索有界等待（见
        # _ensure_index_fresh），未就绪本轮退化为 BM25，不再把整库嵌入塞进
        # 工具调用（10^4 卡约 70s 会超 agent 工具超时）。
        self._synced_index_revision: Optional[int] = None
        self._index_thread: Optional[threading.Thread] = None
        self._index_build_error: Optional[BaseException] = None
        self._index_build_lock = threading.Lock()
        self._index_retry_at = 0.0            # 预热失败后的下次重试时刻（monotonic）
        self._index_retry_delay = self.resilience.index_retry_min_s
        if self.index is not None:
            self._start_index_prewarm()
        self.t0 = time.time()
        # 降级链状态（供 stats()/api_status 暴露）：主端点失败原因 + 当前实际供应商
        self.llm_status = "ok"
        self.degraded_to: Optional[str] = None
        self._degrade_until = 0.0     # 熔断窗口：降级后 5 分钟内直接走备用端点
        self._fallback_retry_at = 0.0
        self._resolved_cache: dict = {}
        if not self.atoms.derived_only and self.store.path != ":memory:":
            threading.Thread(target=self._run_recovery, args=(weakref.ref(self), self._stop_event),
                             name="lmem-memory-recovery", daemon=True).start()

    # ------------------------------------------------------------ forget 门面
    @property
    def forget_service(self) -> ForgetService:
        """惰性构造（scope 模型与 extract 同 cfg；dense 路复用主索引）。"""
        if self._forget_service is None:
            self._ensure_index_fresh()   # 惰性索引：遗忘候选的 dense 路需要已建索引
            cfg = self._model_cfg("extract")
            self._forget_service = ForgetService(
                self.store, backend=self.backend, model_cfg=cfg,
                dense_index=self.index, fast_fail=True)
        return self._forget_service

    @_tracked_operation
    def forget(self, request: str, request_type: str = "factual",
               dry_run: bool = True) -> dict:
        """自然语言遗忘（预览优先；MCP/REST 默认 dry_run=true，桌面永远预览）。"""
        return self.forget_service.plan_forget(request, request_type,
                                               dry_run=dry_run)

    @_tracked_operation
    def forget_confirm(self, token: str, approved_ids: Optional[list[str]] = None,
                       approval: Optional[str] = None) -> dict:
        return self.forget_service.confirm_forget(token, approved_ids, approval)

    @_tracked_operation
    def restore_forget(self, request_id: Optional[str] = None,
                       card_id: Optional[str] = None) -> dict:
        return self.forget_service.restore_forget(request_id, card_id)

    @_tracked_operation
    def forget_audit(self, limit: int = 100) -> list[dict]:
        return self.store.forget_audit_rows(limit)

    # ------------------------------------------------------------ 后端/配置
    def _make_backend(self) -> BaseBackend:
        # Defer endpoint validation until a model operation so an incomplete
        # profile still permits local memory management and diagnostics.
        from lmem.config import ModelConfig
        c = self.llm_choice
        cfg = ModelConfig(protocol=c.protocol, name=c.model or "", base_url=c.base_url or "",
                          api_key_value=c.api_key or "")
        return make_protocol_backend(c.protocol, cfg)

    def _model_cfg(self, purpose: str = "gen"):
        """解析当前 LLM 配置（生成、核验与抽取的输出预算相互独立）。

        配置只来自当前连接，缺失模型保持空值；查询按钮负责模型发现。
        解析结果缓存到 _resolved_cache，供降级链与 api_health 复用。
        """
        if self._injected_model_config is not None:
            return self._injected_model_config
        max_tokens = {"extract": 800, "verify": 400, "gen": self.answer_max_tokens}[purpose]
        c = self.llm_choice
        key_error = self._llm_key_error
        if c.protocol != "mock" and key_error:
            raise ValueError("连接配置不可用：" + key_error)
        cfg = _connection_model(c, max_tokens)
        self._resolved_cache = {"base_url": cfg.base_url, "model": cfg.name, "key": cfg.api_key() or ""}
        return cfg

    # ------------------------------------------------------------ 降级链
    @staticmethod
    def _is_infra_error(exc: Exception) -> bool:
        """配额/网络类失败（可降级）：429 限流、402/余额、认证、连接失败。"""
        name = type(exc).__name__
        msg = str(exc)
        if any(x in name for x in ("RateLimit", "APIStatus", "APIConnection",
                                   "InsufficientQuota", "Authentication")):
            return True
        return any(k in msg for k in ("429", "402", "1308", "Insufficient Balance",
                                       "balance", "Connection", "Timed out"))

    def _fallback_cfg(self):
        """Read the instance snapshot; other connections cannot change this backup."""
        choice = self.fallback
        if not choice.enabled:
            return None
        if choice.protocol != "mock" and (not choice.base_url or not choice.model or self._fallback_key_error):
            return None
        try:
            return _connection_model(choice, 800)
        except ValueError:
            return None

    def _fallback_backend(self, fb=None):
        """The backup has its own protocol, credentials and request budget."""
        fb = fb or self._fallback_cfg()
        if fb is None:
            return None
        with self._route_lock:
            if self._fallback_instance is None:
                self._fallback_instance = make_protocol_backend(self.fallback.protocol, fb)
                self._fallback_instance.fast_fail_timeout_s = self.resilience.llm_timeout_s
            return self._fallback_instance

    def _record_route(self, status: str, target: str | None) -> None:
        if target == "rules" and self.atoms.derived_only:
            target = None
        self._route_trace.result = (status, target)
        with self._route_lock:
            self.llm_status = status
            self.degraded_to = target

    def _reset_degrade_state(self) -> None:
        """主端点成功后复位全局降级态（design §3.9 评审第 11 条）。

        此前 degraded_to 只在降级时设置、从不复位，stats()/MCP 会长期误报
        「当前经备用供应商」。主端点成功即复位；备用成功不复位（本批次仍
        显示 degraded_to=fallback）。
        """
        with self._route_lock:
            self._degrade_until = 0.0
            self._record_route("ok", None)

    def _complete(self, *, task: str, system: str, user: str, extra=None,
                  purpose: str = "gen", schema=None, budget=None, primary_failure=""):
        """Try the configured service, then an explicit fallback, then evidence.

        The circuit also applies when no backup is configured. Local evidence is
        reported as retrieval, never as a successful model-generated answer.
        """
        if task == "generate" and budget is None:
            budget = AnswerBudget(self.answer_max_tokens, self.answer_timeout_s, self.resilience, {})

        def request(backend, cfg):
            kwargs = dict(task=task, model_cfg=cfg, system=system, user=user, extra=extra,
                          schema=schema, fast_fail=True)
            if task == "generate":
                return budget.complete(backend, **kwargs)
            remaining_request_budget(self.resilience.llm_timeout_s)
            if task == "verify":
                kwargs["model_cfg"] = bounded_reader_config(cfg)
            try:
                result = backend.complete(**kwargs)
            except Exception:
                # HTTP libraries can wrap an expired verification deadline as a
                # connection failure. Don't cool down either provider for it.
                remaining_request_budget(self.resilience.llm_timeout_s)
                raise
            if task == "verify" and getattr(result, "finish_reason", "") == "length":
                raise AnswerIncomplete("verification_token_limit")
            return result

        # A linked source is private to the primary reader. In particular, no
        # secondary provider or local evidence fallback may receive that body.
        private = [item for item in (extra or {}).get("evidence", ())
                   if isinstance(item, dict) and item.get("retrieval_mode") == "on_demand"]
        if private:
            if time.time() < self._degrade_until or not all(
                    still_visible(self.sources, item["id"], item["source_refs"][0]) for item in private):
                raise AnswerIncomplete("source_unavailable")
            return request(self.backend, self._model_cfg("verify" if task == "verify" else purpose))

        status = primary_failure or "unavailable: primary cooling down"
        if not primary_failure and time.time() >= self._degrade_until:
            try:
                cfg = self._model_cfg("verify" if task == "verify" else purpose)
                out = request(self.backend, cfg)
                self._reset_degrade_state()
                return out
            except AnswerIncomplete as exc:
                status = str(exc)
            except OperationBudgetExceeded:
                status = "operation_budget_exhausted"
            except Exception as exc:
                if self.llm_choice.protocol == "mock":
                    raise
                reason = str(exc) if str(exc).startswith("连接配置不可用：") else type(exc).__name__
                status = f"unavailable: {reason}"
                with self._route_lock:
                    self._degrade_until = time.time() + self.resilience.llm_cooldown_s
        fb = self._fallback_cfg()
        if (fb is not None and time.time() >= getattr(self, "_fallback_retry_at", 0)
                and (budget is None or budget.remaining >= 16)):
            try:
                if task == "generate":
                    fb = replace(fb, max_tokens=self.answer_max_tokens)
                out = request(self._fallback_backend(fb), fb)
                self._record_route(status, "fallback")
                return out
            except AnswerIncomplete as exc:
                status = str(exc)
            except OperationBudgetExceeded:
                status = "operation_budget_exhausted"
            except Exception as exc:
                status = f"fallback_unavailable: {type(exc).__name__}"
                with self._route_lock:
                    self._fallback_retry_at = time.time() + self.resilience.llm_cooldown_s
        self._record_route(status, "rules" if task == "extract" else "evidence")
        if task != "generate":
            raise RuntimeError(status)
        from lmem.llm.client import Completion
        evidence = (extra or {}).get("evidence", [])
        lines = [f"[{item.get('cite', i)}] {item['content']}"
                 for i, item in enumerate(evidence, 1) if item.get("content")]
        message = {"answer_token_limit": "回答达到输出预算，未能生成完整内容",
                   "empty_completion": "模型没有返回可见回答",
                   "operation_budget_exhausted": "本轮回答超时"}.get(status, "模型服务暂不可用")
        text = (message + "，以下是检索到的记忆卡：\n" + "\n".join(lines) if lines else ABSTAIN)
        return Completion(text=text, model="evidence")

    def _extract_session(self, backend, config, session, capture_episode, episodes=None):
        """Use the same update and evidence policies for foreground, backup and replay."""
        # A saved conversation may outlive every message in its source buffer.
        # Do not supplement a live overlap with a second copy of its facts.
        facts = None
        if session.conversation_id and not session.context_spans and not session.context:
            from lmem.memory.fact_context import followup_facts
            facts = followup_facts(self.store, session)
        current, choice = self.atoms.checked_choice(session, facts)
        if not current:
            return ExtractionResult([], "valid_empty", {})
        if choice and not choice.claim and not choice.reply:
            facts = ()  # Never supply a different list when the selected entry is missing.
        if episodes is None and session.context_spans:
            refreshed = self.sources.refresh_context(session)
            if refreshed is None:
                return ExtractionResult([], "valid_empty", {})
            session = replace(session, context_spans=refreshed)
        # A pinned choice can only use the selected reply. A model-requested
        # second lookup must not substitute another list for a missing entry.
        return extract_atoms_with_status(
            backend, config, session, fast_fail=True, retry_empty=False,
            fact_context=facts or (), detailed_events=self.detailed_events, repair_replies=self.repair_replies,
            context_lookup=None if choice else self._lookup_update_history,
            update_slot_lookup=self._lookup_update_slot if self.semantic_updates and not choice else None,
            prior_states=self._prior_states if self.contrastive_updates and not choice else None,
            on_episode=capture_episode, episodes=episodes)

    def _extract_via_fallback(self, session):
        """主端点失败后：切备用供应商重试抽取（fast_fail 预算，design §3.5）。

        成功返回 ExtractionResult，失败/无备用返回 None。
        备用后端使用备用连接的协议、模型与密钥。
        """
        status, _ = getattr(self._route_trace, "result", (self.llm_status, None))
        self._record_route(status, "rules")
        fb = self._fallback_cfg()
        if fb is None:
            return None
        if time.time() < self._fallback_retry_at:
            return None
        try:
            remaining_request_budget(self.resilience.llm_timeout_s)
            capture_episode = (self.sources.capture_current_episode if operation_deadline.get() is not None
                               else self.sources.capture_episode)
            res = self._extract_session(self._fallback_backend(fb), fb, session, capture_episode)
            if res.reason not in _HEALTHY_EXTRACTION_REASONS:
                self._record_route(f"fallback_extract_failed: {res.reason}", "rules")
                return res  # Preserve grounded partial atoms and the failure reason.
            self._record_route(status, "fallback")
            print(f"[lmem] 备用模型抽取完成（{len(res.atoms)} 原子）",
                  file=sys.stderr, flush=True)
            return res
        except OperationBudgetExceeded:
            self._record_route("operation_budget_exhausted", "rules")
            return None
        except SourceRevisionChanged:
            raise
        except Exception as exc:  # noqa: BLE001
            with self._route_lock:
                self._fallback_retry_at = time.time() + self.resilience.llm_cooldown_s
            self._record_route(f"fallback_also_failed: {type(exc).__name__}", "rules")
            return None

    def api_health(self, embed_url: Optional[str] = None) -> dict:
        """API 可用性报告（CLI probe / MCP api_status / UI 面板共用）。"""
        from systems.health import health_report
        try:
            self._model_cfg()  # Ensure diagnostic settings match the active connection.
        except ValueError:
            self._resolved_cache = {"base_url": self.llm_choice.base_url,
                                    "model": self.llm_choice.model,
                                    "key": self.llm_choice.api_key}
        r = self._resolved_cache
        return health_report(self.llm_choice.protocol, r.get("base_url"),
                             r.get("key") or self.llm_choice.api_key,
                             r.get("model"), embed_url or self.embed_choice.url,
                             embed_protocol=self.embed_choice.tier if not embed_url else None,
                             embed_model=self.embed_choice.model, embed_api_key=self.embed_choice.api_key,
                             embed_timeout_s=self.resilience.embedding_timeout_s,
                             fallback=self._fallback_cfg() is not None,
                             configuration_error=self._llm_key_error,
                             timeout_s=self.resilience.llm_timeout_s)

    # ------------------------------------------------------------ 写入
    @staticmethod
    def _valid_date(s: str) -> bool:
        """D2 修复：会话日期必须是真实 ISO 日历日（防 2024/13/45 破坏 as-of 字典序）。"""
        from datetime import date as _d
        try:
            return bool(s) and _d.fromisoformat(s).isoformat() == s
        except ValueError:
            return False

    @_tracked_operation
    def ingest_text(self, text: str, session_date: Optional[str] = None,
                    conversation_id: str = "") -> dict:
        """自由文本导入：保留段落与角色；`YYYY-MM-DD |` 指定会话边界和日期。

        P2（design §3.8 评审第 5 条）：除 warning 外同时聚合 info/notice_level/
        atoms_added 与各会话局部降级 trace（degraded_to/llm_status 取最后一
        个非空值），供 MCP/桌面/Gradio 入口传播。
        """
        date = session_date or today_iso()
        warnings: list[str] = []
        if not self._valid_date(date):
            warnings.append("会话日期非法，采用当前日期" if self.atoms.derived_only
                            else "会话日期非法，采用当前日期；原文仍完整保留")
            date = today_iso()
        sessions = parse_text_sessions(text, date)
        n_sessions, n_atoms, n_atoms_added = 0, 0, 0
        cards_added = superseded = cards_evicted = 0
        superseded_ids: list[str] = []
        corrected_ids: list[str] = []
        updates_pending = 0
        write_counts = dict.fromkeys(("atoms_accounted", "atoms_deduped", "atoms_skipped_tombstone",
                                     "atoms_skipped_source_copy", "atoms_held_for_review",
                                     "atoms_withdrawn", "rule_cards_deduped", "note_cards_deduped"), 0)
        requires_resubmission = False
        infos: list[str] = []
        level = "none"
        degraded_to = ""
        llm_status = ""
        input_diagnostics: list[dict] = []
        for session in sessions:
            if conversation_id:
                # Identical text can belong to distinct conversations. Namespace
                # before capture so sources, pending input and retries stay isolated.
                identity = (conversation_id + "\0" + session.session_id).encode("utf-8")
                session = replace(session,
                                  session_id="ui-c-" + hashlib.sha256(identity).hexdigest()[:24],
                                  conversation_id=conversation_id)
            stat = self.ingest_session(session)
            input_diagnostics.append(stat.get("input", {}))
            n_sessions += 1
            n_atoms += stat.get("atoms", 0)
            n_atoms_added += stat.get("atoms_added", 0)
            cards_added += (stat.get("atoms_added", 0)
                            + stat.get("rule_cards_added", 0)
                            + stat.get("note_cards_added", 0))
            superseded += stat.get("superseded", 0)
            superseded_ids.extend(stat.get("superseded_ids", []))
            corrected_ids.extend(stat.get("corrected_ids", []))
            updates_pending += stat.get("updates_pending", 0)
            for field in write_counts:
                write_counts[field] += stat.get(field, 0)
            requires_resubmission |= bool(stat.get("requires_resubmission"))
            cards_evicted += stat.get("cards_evicted", 0)
            if stat.get("warning"):
                warnings.append(stat["warning"])
            if stat.get("info"):
                infos.append(stat["info"])
            lv = stat.get("notice_level", "none")
            if _LEVEL_ORDER.get(lv, 0) > _LEVEL_ORDER.get(level, 0):
                level = lv
            if stat.get("degraded_to"):
                degraded_to = stat["degraded_to"]
            if stat.get("llm_status") and stat["llm_status"] != "ok":
                llm_status = stat["llm_status"]
        self._refresh_index_if_built()
        out = {"space": self.space, "persistent": self.store.path != ":memory:",
               "sessions": n_sessions, "atoms": n_atoms, "atoms_extracted": n_atoms,
               "atoms_added": n_atoms_added,
               "requires_resubmission": requires_resubmission, **write_counts,
               "cards_added": cards_added, "superseded": superseded,
               "superseded_ids": list(dict.fromkeys(superseded_ids)),
               "corrected_ids": list(dict.fromkeys(corrected_ids)),
               "updates_pending": updates_pending,
               "cards_evicted": cards_evicted,
               "cards": self.store.stats()["cards"],
               "notice_level": level, "input": input_diagnostics}
        if infos:
            out["info"] = "；".join(dict.fromkeys(infos))
        if degraded_to:
            out["degraded_to"] = degraded_to
        if llm_status:
            out["llm_status"] = llm_status
        if warnings:
            out["warning"] = "；".join(dict.fromkeys(warnings))
        if self.store.path == ":memory:":
            out["warning"] = "；".join(filter(None, [out.get("warning"),
                "当前为临时内存库，数据未持久化，进程退出后丢失"]))
            out["notice_level"] = "warning"
        return out

    def _excerpts_enabled(self, override):
        enabled = self.source_excerpts if override is None else override
        if enabled and self.atoms.derived_only:
            raise ValueError("Source excerpts require archive storage (derived_only=False)")
        return enabled and self.source_retention_minutes != 0

    @_tracked_operation
    def capture_source_session(self, session: Session) -> dict:
        """Archive one source revision without extracting, retrying, or changing evidence cards."""
        self._require_open()
        self._excerpts_enabled(True)
        day = normalize_day_strict(session.date)
        if not session.session_id or not day:
            raise ValueError("A session_id and a valid source date are required")
        source = replace(session, date=day, context=[], context_spans=[])
        def save():
            self.sources.capture(source, (), record_attempts=False)
            self.sources.finalize_retention(source)
        self.store.write_txn(save)
        return {"session_id": source.session_id, "turns": len(source.turns)}

    @_tracked_operation
    def save_note(self, text: str) -> dict:
        """Publish only recognized facts, with the same source lifetime as imports."""
        from lmem.memory.facts import note_projection
        self._require_open()
        if not isinstance(text, str) or not text.strip():
            raise ValueError("请填写笔记内容")
        if self.atoms.derived_only:
            raise ValueError("当前空间仅保存派生事实，请使用会话导入")
        day = today_iso()
        digest = hashlib.sha256(f"manual-note\0{day}\0{text}".encode()).hexdigest()
        session = Session(f"note-{digest[:24]}", day, [Turn("user", text)])
        episodes = contextual_episodes(session)
        summary, kind = note_projection(text)
        if not summary and self.source_retention_minutes == 0:
            raise ValueError("没有提炼出可保存的事实。当前设置会立即清除原文，笔记未保存。")
        card = MemoryCard(kind="note", content=summary, atom_kind=kind, id=digest[:12], subject="user",
                          assertion_type="user_statement", valid_from=day, observed_at=day,
                          session_id=session.session_id)

        def write():
            existing = self.store.get(card.id)
            if existing is not None:
                return "skipped_tombstone" if existing.forgotten else "already_saved"
            status = self.store.add_card(card) if summary else "archived_only"
            if status == "skipped_tombstone":
                return status
            self.sources.capture(session, episodes, record_attempts=False)
            self.store.add_session(session.session_id, day, 1)
            self.sources.finalize_retention(session)
            if not summary:
                return status
            refs = [dict(source_id=span.source_id, session_id=span.session_id,
                         start=span.start, end=span.end, quote=span.text)
                    for episode in episodes for span in episode.spans]
            self.sources.record_evidence(card.id, refs)
            self.store.upsert_atom_meta(card.id, 1.0)
            self.atoms._enforce_capacity(day)
            return status

        status = self.store.write_txn(write)
        if status == "inserted":
            self._refresh_index_if_built()
        saved = status in ("inserted", "already_saved")
        return {"status": status, "id": card.id if saved else "", "content": summary if saved else "",
                "session_id": session.session_id if status != "skipped_tombstone" else "",
                "space": self.space, "persistent": self.store.path != ":memory:"}

    @_tracked_operation
    def ingest_session(self, session: Session) -> dict:
        """Save the source revision, extract outside the write transaction, then publish."""
        self._require_open()
        session, choice = self.atoms.write_context(session)
        episodes = contextual_episodes(session)
        is_mock = self.llm_choice.protocol == "mock"

        def capture():
            if self.sources.contains_purged_input(session):
                return False, None
            self.sources.capture(session, episodes, choice_digest=choice)
            self.store.add_session(session.session_id, session.date, len(session.turns))
            if not self.atoms.derived_only and not is_mock and self.store.path != ":memory:" and episodes:
                return True, self.sources.schedule_retry(
                    session, time.time() + self.resilience.operation_timeout_s + 30)
            return True, None

        accepted, revision = self.store.write_txn(capture)
        trace = {"llm": self.llm_choice.protocol, "llm_status": "ok",
                 "degraded_to": "", "primary_extract_status": "",
                 "fallback_extract_status": "", "extract_status": ""}
        if not accepted:
            from systems.write import AtomApplyStats
            trace["extract_status"] = "purged"
            return self._ingest_report(AtomApplyStats(), trace, {}, 0, 0, False, "warning", "",
                                       "输入含已主动清除的消息，已跳过本次写入。")
        atoms: list = []
        atoms_extracted = 0
        exc_name = ""
        raw_detail: dict = {}
        pending: list[dict] = []
        retained_slots = set()
        try:
            if not is_mock and time.time() < self._degrade_until:
                raise RuntimeError("模型连接冷却中，使用降级路径")
            remaining_request_budget(self.resilience.llm_timeout_s)
            cfg = self._model_cfg("extract")
            res = self._extract_session(self.backend, cfg, session,
                                        self.sources.capture_current_episode, episodes)
            atoms = res.atoms
            pending = getattr(res, "pending", [])
            retained_slots.update(getattr(res, "retained_slots", ()))
            atoms_extracted = len(res.atoms)
            raw_detail = res.detail
            trace["primary_extract_status"] = res.reason
            trace["extract_status"] = res.reason
            if res.reason in _HEALTHY_EXTRACTION_REASONS:
                if res.reason != "empty_input":
                    self._reset_degrade_state()
            else:
                self._record_route(f"extract_failed: {res.reason}", None)
                if not is_mock:
                    # A returned extraction status belongs to this input; transport
                    # failures raise and are handled by the endpoint circuit below.
                    fb_res = self._extract_via_fallback(session)
                    if fb_res is not None:
                        trace["fallback_extract_status"] = fb_res.reason
                        atoms = [*atoms, *fb_res.atoms]
                        pending = [*pending, *getattr(fb_res, "pending", [])]
                        retained_slots.update(getattr(fb_res, "retained_slots", ()))
                        raw_detail = {**raw_detail, "fallback": fb_res.detail}
                        atoms_extracted = len(atoms)
                route_status, target = self._route_trace.result
                trace["llm_status"] = route_status
                trace["degraded_to"] = target or ""
        except SourceRevisionChanged:
            raise
        except Exception as exc:  # noqa: BLE001 - 抽取失败 → 降级链 → 规则卡兜底
            exc_name = type(exc).__name__
            trace["extract_status"] = "extract_exception"
            trace["primary_extract_status"] = "extract_exception"
            if is_mock:
                # Mock 异常必须可见（§3.4）：无备用可降级
                trace["llm_status"] = f"extract_failed: {exc_name}: {redact_detail(str(exc), self.llm_choice.api_key or '')[:100]}"
                self.llm_status = trace["llm_status"]
            else:
                detail = str(exc) if str(exc).startswith("连接配置不可用：") else exc_name
                if not isinstance(exc, OperationBudgetExceeded):
                    with self._route_lock:
                        now = time.time()
                        if now >= self._degrade_until:
                            self._degrade_until = now + self.resilience.llm_cooldown_s
                self._record_route(f"extract_failed: {detail}", None)
                fb_res = self._extract_via_fallback(session)
                route_status, target = self._route_trace.result
                trace["llm_status"] = route_status
                trace["degraded_to"] = target or ""
                if fb_res is not None:
                    trace["fallback_extract_status"] = fb_res.reason
                    atoms = fb_res.atoms
                    pending = getattr(fb_res, "pending", [])
                    retained_slots.update(getattr(fb_res, "retained_slots", ()))
                    raw_detail = fb_res.detail
                    atoms_extracted = len(fb_res.atoms)
        # 唯一一次规则层写入（§3.4/§3.7）：原子 + 规则情景 + 助手笔记
        # Preserve prior valid memories on extraction failure. Deduplication makes
        # replay idempotent; source hashes retain changed versions for inspection.
        effective_status = (trace["fallback_extract_status"] if trace["degraded_to"] == "fallback"
                            else trace["extract_status"])

        # The optional second pass has no fallback or retry. Only use a healthy
        # foreground extraction, never a saved conversation or a pinned choice.
        extra = []
        if (self.recover_zh_replies and not (self.repair_replies or self.detailed_events or choice)
                and trace["primary_extract_status"] == "ok" and not trace["degraded_to"]
                and not (pending or raw_detail.get("history_lookup") or raw_detail.get("update_review_calls"))
                and self.atoms.reply_detail_room()):
            from systems.zh_recovery import recover
            extra, info = recover(self.backend, cfg, session, episodes, atoms, self.sources)
            if info["reply_recovery_calls"] or "reply_recovery_status" in info:
                raw_detail.update(info)
                raw_detail["model_calls"] = raw_detail.get("model_calls", 0) + info["reply_recovery_calls"]
                atoms_extracted += len(extra)
                raw_detail["kept_count"] = atoms_extracted

        def publish():
            self.sources.require_current(session)
            stats = self.atoms.apply_atoms_with_stats(session, atoms, sources_captured=True,
                                                       deferred_inputs=pending,
                                                       retained_slots=retained_slots,
                                                       semantic_updates=self.semantic_updates)
            if stats.choice_unavailable:
                pending.clear()
            if extra:
                raw_detail["recovered_replies"] = self.atoms.publish_reply_details(session, extra, stats)
            self.sources.defer(session, pending)
            self.sources.finish(session, effective_status)
            if revision:
                retry_at = (None if effective_status in _HEALTHY_EXTRACTION_REASONS else
                            time.time() + max(30, self.resilience.llm_cooldown_s))
                self.sources.finish_retry(session.session_id, revision, ready_at=retry_at)
            if not revision or effective_status in _HEALTHY_EXTRACTION_REASONS:
                self.sources.finalize_retention(session)
            return stats

        stats = self.store.write_txn(publish)
        user_output = stats.atoms_added + stats.rule_cards_added
        reason = trace["extract_status"]
        warning = ""
        info = ""
        level = "none"
        requires_resubmission = self.atoms.derived_only and (
            effective_status not in _HEALTHY_EXTRACTION_REASONS or stats.atoms_skipped_source_copy > 0)
        if reason == "empty_input":
            pass   # 会话没有非空 turn：不调用模型、不报错（§3.6）
        elif self.atoms.derived_only and (reason != "ok" or stats.atoms_skipped_source_copy):
            route = "备用模型" if trace["degraded_to"] == "fallback" else ""
            if requires_resubmission:
                outcome = (f"跳过原文复制 {stats.atoms_skipped_source_copy} 条"
                           if stats.atoms_skipped_source_copy else effective_status)
                warning = (f"派生事实抽取未完成（{outcome}），本次新增 {stats.atoms_added} 条。"
                           "此空间只保存派生事实，请调用方重新提交原始会话以重试。")
                level = "warning"
            elif effective_status == "deferred":
                info = (f"{route}有 {len(pending)} 条信息待补全。"
                        "请调用方连同相关原句补充指代或条件。")
                level = "info"
            elif effective_status == "valid_empty":
                info = f"{route}完成抽取，本次没有可写入的派生事实。"
                level = "info"
            else:
                info = f"{route}完成抽取，本次新增 {stats.atoms_added} 条派生事实。"
                level = "info"
        elif reason == "ok":
            disposition = (f"去重 {stats.atoms_deduped}，墓碑跳过 {stats.atoms_skipped_tombstone}，"
                           f"待确认 {stats.atoms_held_for_review}，已撤回 {stats.atoms_withdrawn}")
            if user_output > 0:
                if stats.atoms_added < atoms_extracted:
                    info = f"抽取 {atoms_extracted} 条，落库 {stats.atoms_added} 条（{disposition}）"
                    level = "info"
            elif not stats.updates_pending:
                warning = (f"抽取 {atoms_extracted} 条但落库 0（{disposition}）；规则卡 0；"
                           f"仅落库助手笔记 {stats.note_cards_added}。")
                level = "warning"
        elif reason == "deferred":
            info = f"{len(pending)} 条信息等待补全指代或条件"
            level = "info"
        elif reason == "valid_empty":
            if user_output > 0:
                info = (f"模型合法返回 0 原子；落库用户原子 {stats.atoms_added}、"
                        f"规则卡 {stats.rule_cards_added}，"
                        f"助手笔记 {stats.note_cards_added}。")
                level = "info"
            elif stats.note_cards_added > 0:
                warning = ("模型合法返回 0 原子；未形成用户原子/规则卡"
                           f"（atoms_added=0, rule_cards_added=0），"
                           f"仅落库助手笔记 {stats.note_cards_added}。")
                level = "warning"
            else:
                warning = ("模型合法返回 0 原子；用户原子/规则卡/助手笔记均落库 0"
                           "（输入可能无长期记忆价值，或中文规则未覆盖）。")
                level = "warning"
        elif reason == "extract_exception":
            if not is_mock and trace["degraded_to"] == "fallback":
                warning = (f"主端点失败（{exc_name}）；已降级到备用模型，"
                           f"落库用户原子 {stats.atoms_added}、"
                           f"规则卡 {stats.rule_cards_added}、"
                           f"助手笔记 {stats.note_cards_added}。")
            elif not is_mock:
                # 保留「降级」字样（兼容既有测试断言，design §3.4 评审第 15 条）
                warning = (f"LLM 抽取失败（{exc_name}）；已降级写入规则情景卡；"
                           f"规则卡 {stats.rule_cards_added}、"
                           f"笔记 {stats.note_cards_added}。")
            else:
                warning = (f"Mock 主抽取异常（{exc_name}）；无备用供应商可降级；"
                           f"规则卡 {stats.rule_cards_added}、"
                           f"笔记 {stats.note_cards_added}。")
            level = "warning"
        else:
            # empty_completion / parse_failed / filtered_empty / truncated
            cn = _EXTRACT_REASON_CN.get(reason, reason)
            if reason == "filtered_empty" and raw_detail:
                cn = (f"原始 {raw_detail.get('raw_count', 0)} 条，"
                      "object 全空，保留 0 条")
            warning = (f"抽取失败（{reason}）：{cn}；"
                       f"用户原子 {stats.atoms_added}、"
                       f"规则卡 {stats.rule_cards_added}、"
                       f"笔记 {stats.note_cards_added}。")
            if trace["degraded_to"]:
                destination = "备用模型" if trace["degraded_to"] == "fallback" else "规则写入"
                warning += f"已降级到{destination}。"
            if trace["fallback_extract_status"] not in ("", *_HEALTHY_EXTRACTION_REASONS):
                warning += f"备用抽取失败（{trace['fallback_extract_status']}）。"
            level = "warning"
        if stats.choice_unavailable:
            info = ""
            warning = "原清单的选项已无法核实，本次选择未写入记忆。"
            level = "warning"
        if not self.atoms.derived_only and stats.atoms_skipped_source_copy:
            warning = "；".join(filter(None, [warning,
                f"跳过 {stats.atoms_skipped_source_copy} 条含原文的候选"]))
            level = "warning"
        if stats.reply_items_withheld:
            warning = "；".join(filter(None, [warning,
                f"助手清单中有 {stats.reply_items_withheld} 项含原文，已标记为未收录"]))
            level = "warning"
        update_info = []
        if stats.updates_pending:
            update_info.append(f"{stats.updates_pending} 条状态更新待确认，当前记忆保持原值")
        if stats.corrected_ids:
            update_info.append(f"已更正 {len(stats.corrected_ids)} 张记忆卡")
        if update_info:
            info = "；".join(filter(None, [info, *update_info]))
            if level == "none":
                level = "info"
        if is_mock:
            # Mock 前缀与级别正交（§3.6 评审第 4/17 条 + B8）：前缀总是加，
            # 但零用户产出不得因前缀降为 info
            prefix = "Mock 离线演示（非真实 LLM）"
            if info:
                info = f"{prefix}；{info}"
            if warning:
                warning = f"{prefix}；{warning}"
            if level == "none":
                info = prefix if not info else info
                level = "info"
        try:
            self._refresh_index_if_built()
        except Exception as exc:  # noqa: BLE001 - D18 配套：索引失败不丢已写卡
            warning = (warning + "；" if warning else "") + \
                f"索引更新失败（{type(exc).__name__}），本批卡已入库但暂不可语义检索"
            level = "warning"
        return self._ingest_report(stats, trace, raw_detail, atoms_extracted, len(pending),
                                   requires_resubmission, level, info, warning)

    def _ingest_report(self, stats, trace, raw_detail, atoms_extracted, pending_count,
                       requires_resubmission, level, info, warning):
        return {
            "space": self.space,
            "persistent": self.store.path != ":memory:",
            "input": raw_detail,
            "pending_inputs": pending_count + stats.updates_pending,
            "requires_resubmission": requires_resubmission,
            "updates_pending": stats.updates_pending,
            "corrected_ids": stats.corrected_ids,
            "atoms": atoms_extracted,
            "atoms_extracted": atoms_extracted,
            "atoms_accounted": stats.atoms_accounted,
            "atoms_added": stats.atoms_added,
            "cards_added": stats.atoms_added + stats.rule_cards_added + stats.note_cards_added,
            "superseded": getattr(stats, "superseded", 0),
            "superseded_ids": list(getattr(stats, "superseded_ids", [])),
            "cards_evicted": getattr(stats, "cards_evicted", 0),
            "atoms_deduped": stats.atoms_deduped,
            "atoms_skipped_tombstone": stats.atoms_skipped_tombstone,
            "atoms_skipped_source_copy": stats.atoms_skipped_source_copy,
            "reply_items_withheld": stats.reply_items_withheld,
            "atoms_held_for_review": stats.atoms_held_for_review,
            "atoms_withdrawn": stats.atoms_withdrawn,
            "rule_cards_added": stats.rule_cards_added,
            "rule_cards_deduped": stats.rule_cards_deduped,
            "rule_cards_skipped_tombstone": stats.rule_cards_skipped_tombstone,
            "note_cards_added": stats.note_cards_added,
            "note_cards_deduped": stats.note_cards_deduped,
            "note_cards_skipped_tombstone": stats.note_cards_skipped_tombstone,
            "cards_after": len(self.store.all_cards()),
            "extract_status": trace["extract_status"],
            "llm": trace["llm"],
            "llm_status": trace["llm_status"],
            "degraded_to": trace["degraded_to"],
            "primary_extract_status": trace["primary_extract_status"],
            "fallback_extract_status": trace["fallback_extract_status"],
            "effective_llm": trace["degraded_to"] or trace["llm"],
            "notice_level": level,
            "info": info,
            "warning": warning,
        }

    @staticmethod
    def _run_recovery(owner, stop_event) -> None:
        # Don't keep the facade (and its database) alive between sweeps.
        # A caller may also close a borrowed store independently.
        while not stop_event.wait(30):
            memory = owner()
            if memory is None or memory.store._closed:
                return
            try:
                memory._recover_one()
            except Exception as exc:
                if stop_event.is_set() or memory.store._closed:
                    return
                print(f"[lmem] recovery: {type(exc).__name__}", file=sys.stderr, flush=True)
            finally:
                del memory

    @_tracked_operation
    def _recover_one(self) -> bool:
        """Retry one stored revision, with database locks held only at claim and publish."""
        now = time.time()
        if self.llm_choice.protocol == "mock" or now < self._degrade_until:
            return False
        job = self.sources.claim_retry(now, now + self.resilience.operation_timeout_s + 30)
        if job is None:
            return False
        session, revision, claim, offset = job
        session, _ = self.atoms.write_context(session, retry=True)
        episodes = contextual_episodes(session)

        def capture_episode(current, episode):
            def record():
                if not self.sources.retry_is_current(current, revision, claim):
                    raise RuntimeError("Source revision changed during recovery")
                self.sources.capture_episode(current, episode)
            self.store.write_txn(record)

        try:
            result = self._extract_session(self.backend, self._model_cfg("extract"), session,
                                           capture_episode, episodes[offset:offset + 1])
        except Exception:
            result = None

        def publish():
            if not self.sources.retry_is_current(session, revision, claim):
                self.sources.finish_retry(session.session_id, revision, claim)
                return False
            if result is None or result.reason not in _HEALTHY_EXTRACTION_REASONS:
                self.sources.finish_retry(session.session_id, revision, claim,
                                          time.time() + max(30, self.resilience.llm_cooldown_s))
                return False
            stats = self.atoms.apply_atoms_with_stats(session, result.atoms, sources_captured=True,
                                                      deferred_inputs=result.pending,
                                                      retained_slots=getattr(result, "retained_slots", ()),
                                                      semantic_updates=self.semantic_updates)
            if not stats.choice_unavailable:
                self.sources.defer(session, result.pending)
            final = offset + 1 >= len(episodes)
            if final:
                self.sources.finish(session, result.reason)
            self.sources.finish_retry(session.session_id, revision, claim,
                                      None if final else time.time() + 30, advance=not final)
            if final:
                self.sources.finalize_retention(session)
            return True

        return self.store.write_txn(publish)

    def _start_index_prewarm(self) -> None:
        """后台预热/重试稠密索引（daemon）：不占构造与检索预算。

        失败只记录并安排退避重试——绝不把整库嵌入塞进一次工具调用
        （评审：真实 embedder 自带 9 次退避重试，单次可能阻塞数分钟）。
        """
        if self._stop_event.is_set() or (self._index_thread is not None and self._index_thread.is_alive()):
            return

        def _run() -> None:
            try:
                with self._index_build_lock:
                    if not self._stop_event.is_set() and self._synced_index_revision is None:
                        self._refresh_index()
                self._index_build_error = None
                self._index_retry_at = 0.0
                self._index_retry_delay = self.resilience.index_retry_min_s
            except Exception as exc:  # noqa: BLE001 - 预热失败不致命，退避重试
                self._index_build_error = exc
                self._index_retry_delay = min(
                    self._index_retry_delay * 2, self.resilience.index_retry_max_s)
            finally:
                if self._stop_event.is_set():
                    self._release_if_idle()

        th = threading.Thread(target=_run, name="lmem-index-prewarm", daemon=True)
        self._index_thread = th
        th.start()

    def _maybe_retry_index_prewarm(self) -> None:
        """预热失败后的后台退避重试：检索路径只调度，不做同步整库嵌入（评审④）。"""
        th = self._index_thread
        if th is not None and th.is_alive():
            return
        now = time.monotonic()
        if now < self._index_retry_at:
            return
        self._index_retry_at = now + self._index_retry_delay
        self._start_index_prewarm()

    def _ensure_index_fresh(self) -> None:
        """Wait briefly for prewarm, then sync writes made since its snapshot."""
        if self.index is None:
            return
        if self._synced_index_revision is None and self._index_thread is not None:
            if self._index_thread.is_alive():
                self._index_thread.join(self.resilience.index_wait_s)
            if self._synced_index_revision is None:
                self._maybe_retry_index_prewarm()
                return
        self._sync_index_if_stale()

    def _sync_index_if_stale(self) -> None:
        if self._synced_index_revision == self.store.index_signature():
            return
        if self._index_build_error is not None and time.monotonic() < self._index_retry_at:
            return
        with self._index_build_lock:
            if self._synced_index_revision == self.store.index_signature():
                return
            try:
                self._refresh_index()
                self._index_build_error = None
                self._index_retry_at = 0.0
                self._index_retry_delay = self.resilience.index_retry_min_s
            except Exception as exc:  # noqa: BLE001
                self._index_build_error = exc
                self._index_retry_at = time.monotonic() + self._index_retry_delay
                self._index_retry_delay = min(self._index_retry_delay * 2, self.resilience.index_retry_max_s)

    def _ready_index(self):
        if self.index is not None and self._synced_index_revision == self.store.index_signature():
            return self.index
        return None

    def _lookup_update_history(self, query: str, session: Session) -> list[SourceSpan]:
        """Use a ready snapshot for optional history lookup without waiting for index work."""
        if not self.semantic_update_lookup or self.index is None:
            return self.sources.lookup(query, session)
        deadline = operation_deadline.get()
        if deadline is not None and deadline - time.monotonic() < self.resilience.embedding_timeout_s:
            return self.sources.lookup(query, session)
        if self._index_build_lock.acquire(blocking=False):
            try:
                revision = self._synced_index_revision
                if revision is not None and revision == self.store.index_signature():
                    return self.sources.lookup(query, session, index=self.index,
                                               index_revision=revision)
            finally:
                self._index_build_lock.release()
        return self.sources.lookup(query, session)

    def _prior_states(self, session: Session):
        return load_prior_states(self.store, self.sources, session)

    def _lookup_update_slot(self, atom: dict, session: Session) -> list[SourceSpan]:
        """Recover the source of an exact prior fact before broadening the search."""
        subject = atom.get("subject", "user")
        scope = atom.get("scope", "personal")
        predicate = atom.get("predicate")
        query = str(atom.get("intent_quote") or atom.get("quote") or "").strip()
        if all(isinstance(field, str) and field.strip() for field in (subject, scope, predicate)):
            cards = self.store.active_slot(subject, scope, predicate, session.date)
            ids = [card.id for card in reversed(cards) if card.forget_request_id is None]
            evidence = self.sources.lookup(query, session, card_ids=ids)
            if evidence:
                return evidence
        return self._lookup_update_history(query, session)

    def _refresh_index_if_built(self) -> None:
        """写入后的增量刷新；稠密索引尚未建立时**不做**全量嵌入。

        评审 Bug2：惰性化之后，若首次写入就触发 _refresh_index 的全量分支，
        等于把「整库嵌入」从启动挪到首个 add_memory 工具调用里，同样超预算。
        预热期间的写入由首次检索的就绪补嵌兜底（_ensure_index_fresh）。
        索引刷新失败不影响已落库的卡（调用方只关心写入结果）。
        """
        if self.index is not None and self._synced_index_revision is not None:
            self._sync_index_if_stale()

    def _refresh_index(self) -> None:
        """Sync the card snapshot in place, reusing unchanged embeddings."""
        if self.index is None:
            return
        with self.store._lock:
            revision = self.store.index_signature()
            cards = self.store.all_cards()
        self.index.sync(cards)
        self._synced_index_revision = revision

    def _rebuild_index_full(self) -> None:
        """全量重建（reset/外部大改后调用）——就地复位，保持对象身份稳定。"""
        if self.index is None:
            return
        with self._index_build_lock:
            self._refresh_index()

    # ------------------------------------------------------------ P1-3：单卡管理
    @_tracked_operation
    def delete_card(self, card_id: str) -> bool:
        """删除派生记忆卡及证据链接；原文保留，彻底移除请使用 purge_session。"""
        self._require_open()
        def _op() -> bool:
            cur = self.store.conn.execute("SELECT 1 FROM cards WHERE id=?",
                                          (card_id,)).fetchone()
            if not cur:
                return False
            self.store.conn.execute("DELETE FROM cards WHERE id=?", (card_id,))
            self.store.conn.execute("DELETE FROM atom_meta WHERE id=?", (card_id,))
            self.store.conn.execute("DELETE FROM memory_evidence WHERE card_id=?", (card_id,))
            self.store.conn.commit()
            return True   # 幽灵向量由检索层 allowed-id 过滤
        return self.store.run_write(_op)   # Bug1：串行 + 锁竞争有界重试

    @_tracked_operation
    def set_card_validity(self, card_id: str, active: bool,
                          date: Optional[str] = None) -> bool:
        """手动失效（active=False → valid_to=今日/指定日）或恢复（valid_to=None）。

        design §6.1：active=True 遇 forgotten/superseded 必须拒绝——
        forgotten 走 restore_forget；superseded 保留历史，禁止复活为并存 current。
        """
        card = self.store.get(card_id)
        if not card:
            return False
        if active and (card.superseded_by or card.card_status in ("forgotten", "corrected")):
            return False

        def _op() -> bool:
            if active:
                self.store.conn.execute(
                    "UPDATE cards SET valid_to=NULL, superseded_by=NULL WHERE id=?",
                    (card_id,))
            else:
                today = date or today_iso()
                self.store.conn.execute(
                    "UPDATE cards SET valid_to=? WHERE id=?", (today, card_id))
            self.store.conn.commit()
            return True
        return self.store.run_write(_op)   # Bug1：串行 + 锁竞争有界重试

    @_tracked_operation
    def purge_session(self, session_id: str, *, preview: bool = True) -> dict:
        """Preview/delete source text and dependent cards; no device-erasure claim."""
        self._require_open()
        result = self.sources.purge_session(session_id, preview=preview)
        if not preview:
            from systems.write import invalidate_session_cache
            try:
                result["managed_eval_cache_files_removed"] = (
                    invalidate_session_cache(session_id) if self.space == "default" else 0)
                result["managed_eval_cache_cleanup"] = (
                    "best_effort_completed" if self.space == "default" else "outside_memory_space")
            except OSError as exc:
                # Source deletion already committed; do not imply file-system
                # failure rolled back the SQLite transaction.
                result["managed_eval_cache_cleanup"] = "failed"
                result["managed_eval_cache_error_type"] = type(exc).__name__
            self._resolved_cache.clear()
            self._rebuild_index_full()
        return result

    # ------------------------------------------------------------ 检索+作答
    def _select_answer_evidence(self, question, as_of, valid_at, known_at, excerpts_enabled,
                                *, for_host=False, conversation_id=""):
        """Search, apply the product signal gate and budget the visible evidence."""
        working_conversation = self._working_conversation(question, conversation_id)
        self._ensure_index_fresh()   # D13：answer 路径与 search 同步检测跨进程写入
        # design §2.1 第 2 层：读取路径 as_of 先规范化，非空非法直接参数错误
        if as_of is not None and str(as_of).strip() != "":
            as_of = normalize_day_strict(as_of)
            if as_of is None:
                raise ValueError(f"非法 as_of: {as_of!r}（需 YYYY-MM-DD）")
        from systems.retrieval import hybrid_retrieve
        retrieval_config = self.harness_config.retriever if self.harness_config is not None else None
        options = {"as_of_filter": True}
        if retrieval_config is not None:
            options = {"bm25_top_k": retrieval_config.bm25_top_k,
                       "profile_max": retrieval_config.profile_max,
                       "as_of_filter": retrieval_config.as_of_filter}
        if for_host:
            options["include_profile_padding"] = False
        if self.event_history is not None:
            options["event_history"] = self.event_history
        if excerpts_enabled:
            options["exclude_forgotten"] = True
        reference = numbered_reference(question, host=for_host,
                                       scoped_history=bool(conversation_id and (as_of or valid_at or known_at)))
        if self.recover_zh_replies and not reference:
            options.update(read_reply_details=True, conversation_id=conversation_id)
        if (self.structured_retrieval and not for_host and not reference and not excerpts_enabled
                and not self.typed_memory and not self.adaptive_retrieval and self.harness_config is None
                and not numbered_reference(question, host=True)):
            from systems.fact_links import chinese_request
            if chinese_request(question):
                options.update(structured_retrieval=True, conversation_id=conversation_id)
        ev = hybrid_retrieve(self.store, self._ready_index(), question, as_of,
                             valid_at=valid_at, known_at=known_at,
                             include_visible_ids=excerpts_enabled or bool(reference), **options)
        as_of = ev.as_of
        excerpts = []
        excerpt_trace = {}
        if excerpts_enabled:
            excerpts, excerpt_trace = retrieve_excerpts(
                self.sources, question, ev.visible_ids, known_at or as_of or today_iso(),
                avoid_full_sessions=self.avoid_full_source_sessions,
                embedder=self.embedder, dense_requested=self.embed_choice.tier != "none",
                ranking=self.excerpt_ranking, limit=self.excerpt_limit,
                working_conversation_id=working_conversation)
            if excerpts:
                ev.bm25_top = max(ev.bm25_top, excerpt_trace["bm25_top"])
                ev.cos_top = max(ev.cos_top, excerpt_trace["cos_top"])
                ev.lexical_hits += min(len(excerpts), excerpt_trace["lexical_hits"])
        cards, bm25_top, info, cos_top = ev.cards, ev.bm25_top, ev.info, ev.cos_top
        meta = {"qtype": info["qtype"], "top_bm25": round(bm25_top, 2),
                "n_evidence": len(cards),
                "evidence_chars": sum(len(c.content) for c in cards)}
        if excerpts_enabled:
            meta.update(source_excerpt_retrieval=excerpt_trace, source_excerpt_count=0)
        if valid_at or known_at:
            meta.update(valid_at=as_of, known_at=normalize_day_strict(known_at) or None)
        # D5 修复：拒答门控基于检索信号而非"卡片非空"——画像直取让 cards 恒非空，
        # 原判定被短路（无关问题也带证据交给生成端白耗 token）。
        # 信号判定用阈值（BM25/余弦对虚词交集恒有微弱分，==0 永假）：
        # 实测虚词交集 <0.3、同义改述弱命中 0.4（pets→corgi 卡）、实质命中 >0.6。
        # 取 0.3：只滤纯虚词噪声，不误伤同义改述。
        ZERO_SIGNAL_BM25 = 0.3
        if not excerpts and (not cards or (bm25_top < ZERO_SIGNAL_BM25
                             and (self.index is None or cos_top < 0.35)
                             and not (ev.lexical_hits and direct_fact_hit(question, cards)))):
            if not ev.reply_details:
                return ev, None, meta
            cards = []

        if ev.fact_route in ("episode", "relation"):
            # A linked packet contains structured facts only. Never silently
            # omit an anchor, a condition, or one half of a comparison.
            selected, costs = budget_evidence(cards, question, max_tokens=self.evidence_tokens)
            if len(selected) != len(cards) or costs["evidence_clipped_cards"]:
                selected = []
                costs.update(evidence_omitted_cards=len(cards), evidence_estimated_tokens=0,
                             evidence_clipped_cards=0)
            meta.update(costs, fact_route=ev.fact_route, n_evidence=len(selected),
                        evidence_chars=sum(len(c.content) for c in selected))
            return ev, selected or None, meta

        cards = dedupe_atoms(cards, info["qtype"] in ("temporal_reasoning",
                                                       "knowledge_update"))
        if ev.fact_route == "focus":
            # Legacy deduplication also partitions notes from atoms. Respect
            # its exclusions without silently losing the field ranking.
            remaining = {c.id for c in cards}
            cards = [c for c in ev.cards if c.id in remaining]
            meta["fact_route"] = ev.fact_route
        if excerpts:
            cards = interleave_excerpts(cards, excerpts)
            if (not self.typed_memory and self.excerpt_ranking.startswith("dialogue") and excerpts
                    and cards[0].kind != "source_excerpt" and prefer_direct_excerpt(cards[0], excerpts[0], question)):
                cards[0], cards[1] = cards[1], cards[0]
        cards, compare_replies = bind_numbered_replies(
            self.store, cards, question, conversation_id, normalize_day_strict(known_at) or as_of,
            reference, ev.visible_ids)
        if self.typed_memory:
            if working_conversation and not excerpts_enabled:
                cards = prioritize_recent_facts(self.store, cards, question, working_conversation,
                                                known_at or as_of or valid_at or today_iso())
            cards = rank_memory_types(cards, question, info)
            if working_conversation:
                cards = focus_working_answer(cards, question)
        if self.adaptive_retrieval:
            cards, routing = plan_evidence(cards, question, info, self.evidence_tokens)
            meta.update(routing)
        # Supplemental evidence uses only the remaining room. It never enters
        # RRF, list binding, profile padding, or the next write's antecedents.
        if ev.reply_details:
            cards = [*cards, *ev.reply_details]
            ev.cards = [*ev.cards, *ev.reply_details]
        cards, budget_meta = budget_evidence(cards, question, max_tokens=self.evidence_tokens)
        if compare_replies:
            # A comparison cannot be answered from one surviving side. Account
            # for the host's smaller character and card limits as well.
            if for_host:
                cards = [c for c in cards if host_fact(c, question)][:3]
            if len({(c.session_id, c.turn_start) for c in cards}) < 2:
                budget_meta["evidence_omitted_cards"] += len(cards)
                budget_meta.update(evidence_estimated_tokens=0, evidence_clipped_cards=0)
                cards = []
        meta.update(budget_meta)
        meta["n_evidence"] = len(cards)
        meta["evidence_chars"] = sum(len(c.content) for c in cards)
        if excerpts_enabled:
            meta["source_excerpt_count"] = sum(c.kind == "source_excerpt" for c in cards)
        return ev, cards or None, meta

    def _working_conversation(self, question, conversation_id):
        if not isinstance(conversation_id, str):
            raise ValueError("conversation_id must be a string")
        if self.typed_memory and conversation_id.strip() and refers_to_working_memory(question):
            return conversation_id
        return ""

    @_tracked_operation
    def recall_for_host(self, question: str) -> list[str]:
        """Return up to three derived facts for a host, without running a reader."""
        self._require_open()
        _, cards, _ = self._select_answer_evidence(question, None, None, None, False,
                                                   for_host=True)
        facts = []
        for card in cards or ():
            if fact := host_fact(card, question):
                facts.append(fact)
                if len(facts) == 3:
                    break
        return facts

    @_tracked_operation(answer=True)
    def answer(self, question: str, as_of: Optional[str] = None, *,
               valid_at: Optional[str] = None, known_at: Optional[str] = None,
               use_source_excerpts: bool | None = None,
               use_source_recall: bool | None = None,
               verification_strategy: VerificationStrategy | None = None,
               conversation_id: str = "") -> dict:
        self._require_open()
        policy = validate_verification_strategy(
            self.verification_strategy if verification_strategy is None else verification_strategy)
        excerpts_enabled = self._excerpts_enabled(use_source_excerpts)
        ev, cards, meta = self._select_answer_evidence(
            question, as_of, valid_at, known_at, excerpts_enabled, conversation_id=conversation_id)
        meta["verification_strategy"] = policy
        if cards is None:
            return self._no_evidence(meta)
        budget = AnswerBudget(self.answer_max_tokens, self.answer_timeout_s, self.resilience, meta)
        as_of, bm25_top, info = ev.as_of, ev.bm25_top, ev.info
        if self.harness_config is not None:
            try:
                if time.time() < self._degrade_until:
                    raise RuntimeError("模型连接冷却中")
                return self._answer_configured(question, cards, as_of, meta, info, budget, ev=ev)
            except Exception as exc:
                if not isinstance(exc, (OperationBudgetExceeded, AnswerIncomplete)):
                    with self._route_lock:
                        if time.time() >= self._degrade_until:
                            self._degrade_until = time.time() + self.resilience.llm_cooldown_s
                evidence = [c.brief(i) for i, c in enumerate(cards, 1)]
                comp, answer_obj = self._generate_cited(
                    question, build_prompt(cards, question, as_of, info["qtype"], typed_memory=self.typed_memory), evidence,
                    budget=budget, primary_failure=str(exc) if isinstance(exc, AnswerIncomplete) else "")
                route_status, target = self._route_trace.result
                generated = target != "evidence"
                meta.update(degraded=True, confidence=0.0, abstained=False,
                            gate_action="fallback", model_used=comp.model,
                            warning="主模型不可用；已使用备用模型" if generated else "模型不可用；已返回检索记录")
                return self._finish_reader(question, cards, as_of, meta, answer_obj, {
                    "generated": generated, "degraded_to": target, "llm_status": route_status})
        final_cards = cards              # final_evidence 追踪点（design §3.1）
        user = build_prompt(final_cards, question, as_of, info["qtype"], typed_memory=self.typed_memory)
        briefs = [c.brief(i) for i, c in enumerate(final_cards, 1)]
        comp, answer_obj = self._generate_cited(question, user, briefs, budget=budget)
        ans = answer_obj.answer

        allow_recall = self.source_recall and not ev.fact_route and not excerpts_enabled and (
            use_source_recall if use_source_recall is not None else use_source_excerpts is not False)
        if (allow_recall and self.llm_choice.protocol != "mock" and self._route_trace.result == ("ok", None)
                and answer_obj.abstained and getattr(comp, "data", None) is not None and budget.remaining >= 64):
            recovered = self._recall_detail(question, cards, as_of, meta, info, budget,
                                            conversation_id=conversation_id)
            if recovered is not None:
                return recovered

        # 假拒答恢复（真实模型才值得重试）；final_evidence 切换为 focus
        if (not ev.fact_route and not meta.get("source_recall_attempted")
                and self.llm_choice.protocol != "mock" and budget.remaining >= 64
                and ans.lower().strip(". !") == ABSTAIN_PHRASE and bm25_top >= 3):
            focus = final_cards[:8]
            lines2 = evidence_lines(focus, question=question)
            _, retry_answer = self._generate_cited(
                question, (f"Question date: {as_of or 'unknown'}\nQuestion: {question}\n"
                      "\nMemories:\n" + "\n".join(lines2)),
                [c.brief(i) for i, c in enumerate(focus, 1)], budget=budget, retry=True)
            ans2 = retry_answer.answer
            meta["retried"] = True
            if ans2.lower().strip(". !") != ABSTAIN_PHRASE:
                ans = ans2
                answer_obj = retry_answer
                final_cards = focus   # final_evidence = 重试 focus（design §3.1）
                meta["recovered"] = True
                if excerpts_enabled:
                    meta["n_evidence"] = len(focus)
                    meta["evidence_chars"] = sum(len(c.content) for c in focus)
                    meta["source_excerpt_count"] = sum(c.kind == "source_excerpt" for c in focus)

        # Capture the generation route before a verifier call can change it.
        route_status, target = self._route_trace.result
        gen_trace = {"generated": target != "evidence",
                     "degraded_to": target or "",
                     "llm_status": route_status}
        def revise(verdict):
            _, revised = self._generate_cited(question, build_prompt(final_cards, question, as_of),
                [c.brief(i) for i, c in enumerate(final_cards, 1)], budget=budget, reader_feedback=verdict)
            status, destination = self._route_trace.result
            return revised, {"generated": destination != "evidence", "degraded_to": destination or "",
                             "llm_status": status}

        return self._finish_reader(question, final_cards, as_of, meta, answer_obj, gen_trace,
                                   revise=None if meta.get("retried") else revise)

    def _recall_detail(self, question, cards, as_of, meta, info, budget, *, conversation_id):
        """Spend the existing abstention retry on one fact's own source, never another search."""
        from lmem.memory.input_pipeline import estimate_tokens

        cutoff = meta.get("known_at") or as_of or today_iso()
        hit = linked_sentence(self.sources, question, cards, as_of=cutoff,
                              conversation_id=conversation_id.strip())
        if hit is None:
            return None
        index, quote = hit
        # The public evidence stays on the original fact and citation number.
        # The reader sees the source sentence in that slot for this request only.
        public = list(cards[:8])
        private = public.copy()
        private[index] = quote
        while estimate_tokens("\n".join(evidence_lines(private, question=question))) > self.evidence_tokens:
            if len(private) == index + 1:
                return None  # Never truncate or splice the source to make it fit.
            private.pop()
            public.pop()
        meta.update(source_recall_attempted=True, source_recall_used=False, retried=True)
        prompt = build_prompt(private, question, as_of, info["qtype"], typed_memory=self.typed_memory)
        evidence = [c.brief(i) for i, c in enumerate(private, 1)]
        try:
            _, candidate = self._generate_cited(question, prompt, evidence, budget=budget, retry=True)
        except Exception:
            # Do not interpolate provider errors: they can echo private request data.
            meta["source_recall_status"] = "unavailable"
            return None
        claims = candidate.supported_claims(len(private))
        if (not any(index + 1 in c["citations"] for c in claims)
                or not still_visible(self.sources, quote.id, quote.source_ref)):
            meta["source_recall_status"] = "unsupported"
            return None
        trace = {"generated": True, "degraded_to": "", "llm_status": "ok"}
        result = self._finish_reader(question, public, as_of, meta, candidate, trace, review_cards=private)
        used = result["generated"] and not meta["abstained"]
        meta.update(source_recall_used=used, source_recall_status="supported" if used else "rejected",
                    n_evidence=len(public), evidence_chars=sum(len(c.content) for c in public))
        if used:
            meta["recovered"] = True
            item = result["evidence"][index]
            item["source_refs"] = [dict(quote.source_ref)]
            item["source_checked"] = True
        return result

    def _no_evidence(self, meta):
        meta.update(abstain="no_evidence", abstained=True, gate_action="abstain_coverage",
                    coverage=0.0, confidence=0.0, route="flash", model_used=(
                        self._injected_model_config.name if self._injected_model_config is not None
                        else self.llm_choice.model or self.llm_choice.protocol))
        meta["reader_verification"] = {"strategy": meta["verification_strategy"],
                                       "initial": "not_run", "revision": "not_attempted"}
        return {"answer": ABSTAIN, "meta": meta, "evidence": [], "claim_citations": [],
                "citations": [], "citation_status": "abstain",
                "generated": False, "degraded_to": "", "llm_status": "ok"}

    def _generate_cited(self, question, prompt, evidence, *, budget, retry=False,
                        reader_feedback=None, primary_failure=""):
        from lmem.pipeline.generator import (AnswerObj, CLAIM_INSTRUCTIONS, REVISION_SYSTEM,
                                             REVISION_OUTPUT_RULES, with_reader_feedback)
        from systems.prompts import SOURCE_QUOTE_INSTRUCTIONS
        quote_rules = SOURCE_QUOTE_INSTRUCTIONS if any(e.get("kind") == "source_excerpt" for e in evidence) else ""
        if reader_feedback:
            prompt = with_reader_feedback(prompt, reader_feedback)
        stage = "revision" if reader_feedback else "abstention_retry" if retry else "initial"
        if any(e.get("retrieval_mode") == "on_demand" for e in evidence):
            stage = "source_recall"
            quote_rules += (" Answer just the requested detail. Do not reproduce the passage or unrelated "
                            "details. Cite its memory number in the supported claim, or abstain.")
        comp = self._complete(task="generate", schema=AnswerObj, budget=budget, primary_failure=primary_failure,
                              system=(REVISION_SYSTEM if reader_feedback else GEN_SYSTEM_V3) + quote_rules
                                     + (RETRY_ADDON if retry else "")
                                     + (REVISION_OUTPUT_RULES if reader_feedback else CLAIM_INSTRUCTIONS),
                              user=prompt, extra={"question": question, "evidence": evidence, "reader_stage": stage})
        answer = getattr(comp, "data", None)
        if not isinstance(answer, AnswerObj):
            # Plain text from an older backend or the retrieval fallback has no attribution.
            text = (comp.text or "").strip()
            if text.startswith(("{", "```")):
                text = ""
            answer = AnswerObj(answer=text or ABSTAIN)
        if answer.abstained or not answer.answer.strip():
            answer.answer = ABSTAIN
        return comp, answer

    def _attribution(self, cards, evidence, answer, generated, quality=0.5, *, known_at=None):
        abstained = answer.abstained or answer.answer.lower().strip(". !") == ABSTAIN_PHRASE
        claims = answer.supported_claims(len(cards)) if generated and not abstained else []
        citations = list(dict.fromkeys(i for row in claims for i in row["citations"]))
        for i in citations:
            if cards[i - 1].kind != "source_excerpt":
                evidence[i - 1]["source_refs"] = self.sources.reference_locations(cards[i - 1].id, known_at)
        if self.touch_on_answer and cards:
            self.store.touch([cards[i - 1].id for i in citations if cards[i - 1].kind != "source_excerpt"],
                             quality=quality, retrieved_ids=[c.id for c in cards if c.kind != "source_excerpt"])
        status = ("abstain" if abstained else "retrieval" if not generated else
                  "explicit" if answer.claims_cover_answer(claims) else
                  "partial" if claims else "unattributed")
        return {"citations": citations, "claim_citations": claims, "citation_status": status}

    def _answer_configured(self, question, cards, as_of, meta, info, budget, *, ev=None):
        """Compatibility configuration executes inside the same retrieval/kernel path."""
        from lmem.pipeline.generator import generate_answer
        from lmem.pipeline.router import pick_model, should_upgrade
        from lmem.pipeline.gate import apply_gate
        cfg = self.harness_config
        qtype = info["qtype"]
        model = pick_model(cfg.router, qtype, cfg.flash, cfg.flagship)
        route = "flagship" if model is cfg.flagship else "flash"
        started = time.perf_counter()
        def generate(feedback=None):
            return generate_answer(self.backend, model, question, cards, as_of, qtype,
                                   evidence_budgeted=True, fast_fail=True, reader_feedback=feedback,
                                   answer_budget=budget, typed_memory=self.typed_memory)

        answer = generate()
        if should_upgrade(cfg.router, answer, qtype):
            model = cfg.flagship
            answer = generate()
            route = "flash->flagship"
        # Record the successful generation now. Verification can subsequently
        # fail and must retain its own, newer endpoint cooldown for the next call.
        self._reset_degrade_state()
        # Coverage is a bounded retrieval signal, never a model correctness claim.
        from systems.retrieval import evidence_coverage
        coverage = evidence_coverage(ev) if ev is not None else 0.0
        answer, action = apply_gate(answer, coverage, cfg.gate)
        meta.update(confidence=answer.confidence, abstained=answer.abstained,
                    route=route, model_used=model.name, gate_action=action, coverage=coverage,
                    timings_ms={"generate_ms": int((time.perf_counter()-started)*1000)})
        trace = {"generated": True, "degraded_to": "", "llm_status": "ok"}
        def revise(verdict):
            revised = generate(verdict)
            revised, _ = apply_gate(revised, coverage, cfg.gate)
            return revised, trace
        return self._finish_reader(question, cards, as_of, meta, answer, trace,
                                   revise=None if route == "flash->flagship" else revise)

    def _verify_quality(self, question, check, final_cards):
        """Verify one group using only its own sources, preserving original numbers."""
        from lmem.pipeline.generator import parse_verdict, ReaderVerdict
        from systems.prompts import SOURCE_QUOTE_INSTRUCTIONS, VERIFY_SYSTEM
        indices, proposed = check
        lines = evidence_lines(final_cards, question=question)
        body = "\n".join(lines[i - 1] for i in indices)
        selected = [final_cards[i - 1].brief(i) for i in indices]
        quote_rules = SOURCE_QUOTE_INSTRUCTIONS if any(e["kind"] == "source_excerpt" for e in selected) else ""
        try:
            comp = self._complete(
                task="verify", system=VERIFY_SYSTEM + quote_rules,
                user=f"Question: {question}\nDraft and claims to check: {proposed}\nMemories:\n{body}",
                extra={"evidence": selected, "question": question, "reader_stage": "verify"})
            return parse_verdict(comp.text, question)
        except Exception:
            return ReaderVerdict(0.5)

    def _check_legacy_reader(self, question, answer, cards):
        """Released whole-packet yes/no protocol; an explicit no shows the records."""
        from lmem.pipeline.generator import ReaderVerdict
        from systems.prompts import LEGACY_VERIFY_SYSTEM, SOURCE_QUOTE_INSTRUCTIONS
        evidence = [c.brief(i) for i, c in enumerate(cards, 1)]
        claims = answer.supported_claims(len(cards))
        mapping = "\n".join(f"{item['claim']} -> {item['citations']}" for item in claims)
        proposed = answer.answer
        if mapping:
            proposed += "\nCheck each claim using ONLY its indicated memory numbers:\n" + mapping
        body = "\n".join(evidence_lines(cards, question=question))
        quote_rules = SOURCE_QUOTE_INSTRUCTIONS if any(c.kind == "source_excerpt" for c in cards) else ""
        try:
            result = self._complete(
                task="verify", system=LEGACY_VERIFY_SYSTEM + quote_rules,
                user=f"Question: {question}\nProposed answer: {proposed}\nMemories:\n{body}",
                extra={"evidence": evidence, "question": question, "reader_stage": "verify"})
            text = (result.text or "").strip().lower()
            if text.startswith("yes"):
                return ReaderVerdict(1.0, checks=1)
            if text.startswith("no"):
                return ReaderVerdict(0.0, checks=1)
        except Exception:
            pass
        return ReaderVerdict(0.5, checks=1)

    def _check_reader(self, question, answer, cards, as_of):
        from lmem.pipeline.generator import ReaderVerdict, reader_checks
        pending = ReaderVerdict(1.0)
        checks = 0
        for index, check in enumerate(reader_checks(answer, len(cards), as_of)):
            if index == 4:
                return ReaderVerdict(0.5, "check_limit", checks=checks)
            result = self._verify_quality(question, check, cards)
            checks += 1
            if isinstance(result, (float, int)):
                result = ReaderVerdict(result)
            if result.quality == 0.0:
                return replace(result, checks=checks)
            if result.quality == 0.5:
                pending = result
        return replace(pending, checks=checks) if checks else ReaderVerdict(0.5)

    def _finish_reader(self, question, cards, as_of, meta, answer, trace, revise=None, *, review_cards=None):
        from lmem.pipeline.generator import AnswerObj, ReaderVerdict
        evidence = [c.brief(i) for i, c in enumerate(cards, 1)]
        if self.typed_memory:
            for item, card in zip(evidence, cards):
                item["memory_type"] = memory_type(card)
        policy = meta["verification_strategy"]
        review = meta["reader_verification"] = {"strategy": policy, "initial": "not_run",
                                                "revision": "not_attempted"}
        verdict = ReaderVerdict(0.5)
        # Released Harness routes apply their configured gate without a second reviewer.
        legacy_configured = policy == "legacy" and self.harness_config is not None
        if (self.verify and not legacy_configured and cards and trace["generated"]
                and answer.answer.lower().strip(". !") != ABSTAIN_PHRASE
                and (policy == "legacy" or not answer.abstained)):
            if review_cards is not None and policy != "legacy":
                # At most one check with the temporary sentence, never a chain of
                # per-claim reviews or revisions containing the same private text.
                import json
                draft = json.dumps({"draft_answer": answer.answer,
                                    "claims": answer.supported_claims(len(cards))}, ensure_ascii=False)
                verdict = self._verify_quality(question, (list(range(1, len(cards) + 1)), draft), review_cards)
                scope = "linked_source"
            elif policy == "legacy":
                verdict = self._check_legacy_reader(question, answer, review_cards or cards)
                scope = "whole_packet"
            else:
                verdict = self._check_reader(question, answer, review_cards or cards, as_of)
                claims = answer.supported_claims(len(cards))
                scope = "answer_text" if not claims else (
                    "cited_claims" if answer.claims_cover_answer(claims) else "cited_and_unattributed")
            if review_cards is not None and (verdict.quality != 1 or not all(
                    still_visible(self.sources, c.id, c.source_ref)
                    for c in review_cards if c.kind == "source_excerpt")):
                # An error/uncertain verdict must not expose a rejected private
                # draft in diagnostics, nor degrade to rendering its source.
                verdict = ReaderVerdict(0.0, "unverified_source", checks=verdict.checks)
            review.update(initial=verdict.status, issue=verdict.issue, question_part=verdict.question_part,
                          initial_checks=verdict.checks, scope=scope)
            if (verdict.quality == 0 and verdict.issue and revise is not None
                    and self.llm_choice.protocol != "mock"):
                review["revision"] = "unavailable"
                try:
                    remaining_request_budget(self.resilience.llm_timeout_s)
                    candidate, generation = revise(verdict)
                    if generation["generated"]:
                        if candidate.abstained or candidate.answer.lower().strip(". !") == ABSTAIN_PHRASE:
                            answer, trace = candidate, generation
                            verdict = ReaderVerdict(0.5)
                            review["revision"] = "abstained"
                            meta["gate_action"] = "revision_abstained"
                        else:
                            checked = self._check_reader(question, candidate, cards, as_of)
                            review.update(revision=checked.status, revision_issue=checked.issue,
                                          revision_question_part=checked.question_part,
                                          revision_checks=checked.checks)
                            if checked.quality == 1:
                                answer, trace, verdict = candidate, generation, checked
                except Exception:
                    # A failed optional repair cannot reinstate the rejected draft.
                    pass
            meta["verify_quality"] = verdict.quality
        text = answer.answer
        if verdict.quality == 0:
            trace["generated"] = False
            meta["gate_action"] = "verify_rejected"
            if verdict.issue:
                answer = AnswerObj(answer=ABSTAIN, abstained=True)
                text = ABSTAIN
                trace["degraded_to"] = ""
                meta["unsupported_question_part"] = review.get("revision_question_part") or verdict.question_part
                meta["warning"] = ("缺少支持该问项的证据：" + meta["unsupported_question_part"]
                                   if meta["unsupported_question_part"] else "现有证据未能支持所问内容")
            else:
                trace["degraded_to"] = "evidence"
                meta["warning"] = "回答未通过证据核验，已返回检索记录"
                text = "回答未通过证据核验。以下是检索到的记录：\n" + "\n".join(
                    f"[{i}] {item['content']}" for i, item in enumerate(evidence, 1))
        if trace["degraded_to"] == "evidence":
            meta["degraded"] = True
            if trace["llm_status"] == "answer_token_limit":
                meta["warning"] = "回答达到输出预算。可调高单轮输出上限或降低模型思考强度。"
            elif trace["llm_status"] == "empty_completion":
                meta["warning"] = "模型没有返回可见回答，以下为检索记录"
            elif trace["llm_status"] == "operation_budget_exhausted":
                meta["warning"] = "本轮回答超时，以下为检索记录"
            else:
                meta.setdefault("warning", "模型服务不可用，以下为检索记录")
        meta["abstained"] = answer.abstained or text.lower().strip(". !") == ABSTAIN_PHRASE
        if "confidence" in meta:
            meta["confidence"] = answer.confidence if trace["generated"] else 0.0
        return {"answer": text, "meta": meta, "evidence": evidence,
                **self._attribution(cards, evidence, answer, trace["generated"], verdict.quality,
                                    known_at=meta.get("known_at", as_of)), **trace}

    # ------------------------------------------------------------ 查询/统计
    @_tracked_operation
    def search(self, query: str, k: int = 8,
               include_invalid: bool = False, *, use_source_excerpts: bool | None = None,
               as_of=None, valid_at=None, known_at=None, conversation_id: str = "") -> list[dict]:
        """混合检索（BM25 ∥ 稠密 RRF，支持跨语言）。

        design §6.1：include_invalid=True 且无 date 时映射 MANAGE（管理视图，
        可见 forgotten/superseded）；默认 CURRENT（对话检索，排除失效与遗忘卡）。
        返回含 card_status（统一状态派生，禁止 bool(valid_to) 推断 forgotten）。
        """
        self._require_open()
        excerpts_enabled = self._excerpts_enabled(use_source_excerpts)
        working_conversation = self._working_conversation(query, conversation_id)
        self._ensure_index_fresh()
        as_of, valid_at, known_at = query_dates(as_of, valid_at, known_at)
        visibility = "MANAGE" if include_invalid else "CURRENT"
        fact_followup = working_conversation and not excerpts_enabled and not include_invalid
        adaptive = self.adaptive_retrieval and not include_invalid and not excerpts_enabled
        candidate_k = max(k, 8) if fact_followup or adaptive else k
        if as_of or valid_at or known_at:
            if include_invalid:
                raise ValueError("Historical search cannot be combined with include_invalid")
            pool = self.store.temporal_cards(valid_at or as_of or known_at, known_at or as_of,
                                             legacy_as_of=bool(as_of))
            if self.event_history is not None:
                pool = self.event_history.project(pool, valid_at=valid_at or as_of or known_at,
                                                  known_at=known_at or as_of)
            if excerpts_enabled:
                pool = [c for c in pool if not c.forgotten]
        else:
            pool = self.store.candidate_cards(visibility)
            if self.event_history is not None and not include_invalid:
                pool = self.event_history.project(pool)
        details = [c for c in pool if c.is_reply_detail] if not include_invalid else []
        if details:
            pool = [c for c in pool if not c.is_reply_detail]
            if self.recover_zh_replies:
                from systems.zh_recovery import matched_details
                pool.extend(matched_details(self.store, query, details, conversation_id))
        if as_of or valid_at or known_at or details or self.event_history is not None and not include_invalid:
            cards = self.store.rank_lexical(query, candidate_k, {c.id: c for c in pool})
        else:
            cards = self.store.search(query, k=candidate_k, visibility=visibility, apply_decay=False)
        allowed = {c.id for c in pool}
        by_id = {c.id: (c, s) for c, s in cards}
        scores: dict[str, float] = {c.id: 1.0 / (60 + r + 1)
                                    for r, (c, _) in enumerate(cards)}
        index = self._ready_index()
        if index is not None:
            dense = index.search(query, allowed, candidate_k)
            for r, (cid, _) in enumerate(dense):
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (60 + r + 1)
                if cid not in by_id:
                    hit = next(c for c in pool if c.id == cid)
                    by_id[cid] = (hit, 0.0)
        ranked = sorted(scores.items(), key=lambda x: -x[1])[:candidate_k]
        results = [{"id": by_id[cid][0].id, "kind": by_id[cid][0].kind,
                 "session_id": by_id[cid][0].session_id,
                 "content": by_id[cid][0].content, "date": by_id[cid][0].valid_from,
                 "valid_to": by_id[cid][0].valid_to or "",
                 "status": by_id[cid][0].card_status,
                 "access_count": by_id[cid][0].access_count,
                 "score": round(sc, 4)} for cid, sc in ranked]
        excerpts = []
        if excerpts_enabled and not include_invalid:
            excerpts, _ = retrieve_excerpts(
                self.sources, query, allowed, known_at or as_of or valid_at or today_iso(),
                limit=min(k, self.excerpt_limit),
                avoid_full_sessions=self.avoid_full_source_sessions,
                embedder=self.embedder, dense_requested=self.embed_choice.tier != "none",
                ranking=self.excerpt_ranking,
                working_conversation_id=working_conversation)
            items = [{**card.brief(), "date": card.observed_at, "status": "source",
                      "access_count": 0, "score": round(1 / (61 + rank), 4)}
                     for rank, card in enumerate(excerpts)]
            results = interleave_excerpts(results, items)
            if (not self.typed_memory and self.excerpt_ranking.startswith("dialogue") and excerpts and ranked
                    and prefer_direct_excerpt(by_id[ranked[0][0]][0], excerpts[0], query)):
                results[0], results[1] = results[1], results[0]
        if self.typed_memory or adaptive:
            hits = interleave_excerpts([by_id[cid][0] for cid, _ in ranked], excerpts)
            if fact_followup:
                hits = prioritize_recent_facts(self.store, hits, query, working_conversation,
                                               known_at or as_of or valid_at or today_iso())
            if self.typed_memory and not include_invalid:
                hits = rank_memory_types(hits, query, analyze_query_rules(query))
            if adaptive:
                hits, _ = route_cards(hits, query, analyze_query_rules(query))
            rows = {item["id"]: item for item in results}
            results = [{**rows[hit.id], "memory_type": memory_type(hit)} if self.typed_memory else rows[hit.id]
                       for hit in hits]
        if (excerpts_enabled or fact_followup or adaptive) and not include_invalid:
            results = results[:k]
        if self.touch_on_answer and results and not include_invalid:
            self.store.touch([], retrieved_ids=[row["id"] for row in results if row["kind"] != "source_excerpt"])
        return results

    @_tracked_operation
    def stats(self) -> dict:
        st = self.store.stats()
        st["space"] = self.space
        st["persistent"] = getattr(self.store, "path", ":memory:") != ":memory:"
        st["llm"] = self.llm_choice.protocol
        st["embed"] = (self.embed_choice.tier if self.embedder is not None
                       else "none(纯词法)")
        embed_error = (str(type(self._index_build_error).__name__) if self._index_build_error
                       else getattr(self.index, "last_error", ""))
        st["requested_embed"] = self.embed_choice.tier
        st["embed_status"] = f"unavailable: {embed_error}; using BM25" if embed_error else self.embed_status
        if embed_error:
            st["embed"] = "none(纯词法)"
        st["uptime_s"] = round(time.time() - self.t0, 1)
        st["llm_status"] = self.llm_status
        if self.degraded_to:
            st["degraded_to"] = self.degraded_to
        return st

    @_tracked_operation
    def reset(self) -> None:
        """全清（design §2.4）：cards/sessions/meta/atom_meta 与四张 forget 表。"""
        self.store.reset()
        self._rebuild_index_full()

    def _require_open(self) -> None:
        if self._closed and not self._operation_threads.get(threading.get_ident(), 0):
            raise RuntimeError("memory kernel is closed")

    def _begin_operation(self) -> None:
        ident = threading.get_ident()
        with self._operation_condition:
            depth = self._operation_threads.get(ident, 0)
            if (self._closed or self._closing) and depth == 0:
                raise RuntimeError("memory kernel is closed")
            self._operation_threads[ident] = depth + 1
            if depth == 0:
                self._active_operations += 1

    def _end_operation(self) -> None:
        ident = threading.get_ident()
        with self._operation_condition:
            depth = self._operation_threads.get(ident, 0)
            if depth <= 1:
                self._operation_threads.pop(ident, None)
                self._active_operations = max(0, self._active_operations - 1)
            else:
                self._operation_threads[ident] = depth - 1
            self._operation_condition.notify_all()
        self._release_if_idle()

    def _release_if_idle(self) -> None:
        with self._operation_condition:
            worker = self._index_thread
            if not self._closing or self._active_operations:
                return
            if worker is not None and worker.is_alive() and worker is not threading.current_thread():
                return
        self._release_resources()

    def _release_resources(self) -> None:
        with self._close_lock:
            if getattr(self, "_resources_released", False):
                return
            self._resources_released = True
            resources = [getattr(self, name, None)
                         for name in ("index", "embedder", "_fallback_instance")]
            if getattr(self, "_owns_backend", False):
                resources.append(getattr(self, "backend", None))
            if getattr(self, "_owns_store", False):
                resources.append(getattr(self, "store", None))
            errors = []
            seen = set()
            for resource in resources:
                if resource is None or id(resource) in seen:
                    continue
                seen.add(id(resource))
                closer = getattr(resource, "close", None)
                if closer:
                    try:
                        closer()
                    except Exception as exc:
                        errors.append(type(exc).__name__)
            self._close_errors = errors

    def close(self, timeout: float = 5.0) -> bool:
        """Stop new operations and release owned resources after active work exits."""
        deadline = time.monotonic() + max(0.0, timeout)
        ident = threading.get_ident()
        with self._operation_condition:
            self._closing = True
            self._closed = True
            self._stop_event.set()
            if self._operation_threads.get(ident, 0):
                return False
            while self._active_operations:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._operation_condition.wait(remaining)
        thread = self._index_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(max(0.0, deadline - time.monotonic()))
            if thread.is_alive():
                return False  # The worker releases resources in its finally block.
        self._release_resources()
        return True

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *exc):
        self.close()

