"""InteractiveMemory —— Web GUI / CLI 对话 / REST API / MCP 四端共用的记忆系统门面。

协议选择（--llm）：
- mock       零 API 离线演示（规则抽取 + 模板生成）
- openai     任意显式配置的 OpenAI 兼容端点
- anthropic  Anthropic Messages 协议

嵌入档位（--embed）：
- none    纯词法（BM25，默认，零模型）
- openai  通用嵌入服务（显式地址、模型和可选密钥）
- small   旧版 bge-small-en-v1.5 兼容档（需可选依赖）
- qwen4b  本地 GPU Qwen3-Embedding-4B（llama.cpp --embedding 服务，8322 端口）
- zhipu   智谱 embedding-3 API
- onnx    直连 ONNX（备用）
"""

from __future__ import annotations

import hashlib
from functools import wraps
import os
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Optional

from lmem.llm.client import (AnthropicMessagesBackend, BaseBackend, MockBackend,
                             OpenAICompatBackend)
from lmem.memory.forget import ForgetService
from lmem.memory.schema import MemoryCard, Session, Turn
from lmem.memory.input_pipeline import parse_text_sessions
from lmem.memory.grounding import contextual_episodes
from lmem.memory.strength import DecayConfig, load_decay_config
from lmem.memory.store import MemoryStore
from lmem.memory.timebase import normalize_day_strict, today_iso
from lmem.memory.writer import delete_session_cards
from systems.index import DenseIndex
from systems.write import (AtomStore, _EXTRACT_REASON_CN, dedupe_atoms,
                           extract_atoms_with_status)
from systems.retrieval import retrieve_atoms
from systems.prompts import ABSTAIN_PHRASE, GEN_SYSTEM_V3, QTYPE_HINTS
from systems.prompts import evidence_lines, build_prompt, RETRY_ADDON
from systems.evidence import budget_evidence, DEFAULT_EVIDENCE_TOKENS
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


def _tracked_operation(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        self._begin_operation()
        try:
            return method(self, *args, **kwargs)
        finally:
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
    protocol: str = "mock"          # mock | openai | anthropic
    model: Optional[str] = None
    base_url: Optional[str] = None
    api_key: Optional[str] = field(default=None, repr=False)   # 明文或 ENV:VARNAME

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
    if choice.tier not in ("openai", "none", "small", "qwen4b", "qwen8b", "zhipu", "onnx",
                            "onnx_sub", "auto", "fastembed"):
        raise ValueError(f"未知嵌入档位: {choice.tier}")
    key, error = resolve_api_key(choice.api_key)
    if error and choice.tier not in ("none",):
        raise ValueError(error)
    kwargs = {"cache_path": choice.cache_path} if choice.cache_path is not None else {}
    return make_embedder(choice.tier, url=choice.url, model=choice.model, api_key=key,
                         timeout_s=choice.timeout_s, **kwargs)


def resolve_openai_endpoint(c: "LLMChoice") -> tuple[str, str, str]:
    """LLMChoice(openai) → explicit (base_url, model, key), without host discovery.

    _model_cfg 与 desktop /api/status 共用，保证探测端点 == 实际调用端点。
    """
    from systems.model_catalog import normalize_base_url
    try:
        base = normalize_base_url("openai", c.base_url) if c.base_url else ""
    except ValueError:
        base = ""  # An invalid connection still permits local memory operations.
    return base, (c.model or "").strip(), c.resolve_key() or ""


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
                 fallback=None, resilience=None, space: str = "default") -> None:
        from lmem.spaces import validate_space
        self.space = validate_space(space)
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
        self._fallback_instance = None
        from lmem.runtime import FallbackConfig, ResilienceConfig
        from systems.model_catalog import resolve_api_key
        self.resilience = resilience if resilience is not None else ResilienceConfig.from_env()
        self.fallback = fallback if fallback is not None else FallbackConfig.from_env()
        choice = llm or LLMChoice()
        key, self._llm_key_error = resolve_api_key(choice.api_key)
        self.llm_choice = replace(choice, api_key=key)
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
            capacity=(harness_config.writer.capacity if harness_config is not None else capacity))
        self.atoms.supersede_on_conflict = supersede_on_conflict
        if harness_config is not None:
            self.atoms.supersede_on_conflict = harness_config.writer.supersede_on_conflict
        self.sources = self.atoms.sources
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
        self._index_sig: Optional[tuple] = None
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
        self._resolved_cache: dict = {}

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
        c = self.llm_choice
        if c.protocol == "mock":
            return MockBackend()
        if c.protocol == "anthropic":
            return AnthropicMessagesBackend(base_url=c.base_url or "",
                                            api_key=c.resolve_key() or "", model=c.model or "")
        return OpenAICompatBackend()

    def _model_cfg(self, purpose: str = "gen"):
        """解析当前 LLM 配置（purpose ∈ gen/extract 决定 max_tokens 预算）。

        配置只来自当前连接，缺失模型保持空值；查询按钮负责模型发现。
        解析结果缓存到 _resolved_cache，供降级链与 api_health 复用。
        """
        from lmem.config import ModelConfig
        if self._injected_model_config is not None:
            return self._injected_model_config
        max_tokens = 800 if purpose == "extract" else 400   # 抽取 JSON 易截断，800 安全
        c = self.llm_choice
        if c.protocol == "mock":
            return ModelConfig(name="mock", temperature=0.0, max_tokens=max_tokens)
        key_error = self._llm_key_error
        if key_error:
            raise ValueError("连接配置不可用：" + key_error)
        if c.protocol == "anthropic":
            self._resolved_cache = {"base_url": c.base_url or "", "model": c.model or "", "key": c.resolve_key() or ""}
            return ModelConfig(name=c.model or "",
                               base_url=c.base_url or "",
                               api_key_value=c.resolve_key() or "", temperature=0.0,
                               max_tokens=max_tokens, thinking=False)
        base, model, key = resolve_openai_endpoint(c)
        self._resolved_cache = {"base_url": base, "model": model, "key": key}
        return ModelConfig(name=model, base_url=base,
                           api_key_value=key, temperature=0.0,
                           max_tokens=max_tokens)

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
        from lmem.config import ModelConfig
        choice = self.fallback
        url, model = choice.base_url, choice.model
        if not choice.enabled or not url or not model or self._fallback_key_error:
            return None
        from systems.model_catalog import normalize_base_url
        try:
            url = normalize_base_url(choice.protocol, url)
        except ValueError:
            return None
        return ModelConfig(
            name=model, base_url=url,
            api_key_value=choice.api_key, temperature=0.0, max_tokens=800)

    def _fallback_backend(self, fb=None):
        """The backup has its own protocol, credentials and request budget."""
        from lmem.llm.client import OpenAICompatBackend, AnthropicMessagesBackend
        fb = fb or self._fallback_cfg()
        if fb is None:
            return None
        if self._fallback_instance is None:
            if self.fallback.protocol == "anthropic":
                self._fallback_instance = AnthropicMessagesBackend(
                    base_url=fb.base_url, api_key=fb.api_key(), model=fb.name)
            else:
                self._fallback_instance = OpenAICompatBackend()
            self._fallback_instance.fast_fail_timeout_s = self.resilience.llm_timeout_s
        return self._fallback_instance

    def _reset_degrade_state(self) -> None:
        """主端点成功后复位全局降级态（design §3.9 评审第 11 条）。

        此前 degraded_to 只在降级时设置、从不复位，stats()/MCP 会长期误报
        「当前经备用供应商」。主端点成功即复位；备用成功不复位（本批次仍
        显示 degraded_to=fallback）。
        """
        self.degraded_to = None
        self._degrade_until = 0.0
        self._fallback_retry_at = 0.0
        self.llm_status = "ok"

    def _call_fb(self, *, task, model_cfg, system, user, extra=None, schema=None):
        """备用端点调用（匹配协议的后端 + fast_fail 预算，design §3.5/§3.9）。"""
        backend = self._fallback_backend(model_cfg)
        return backend.complete(task=task, model_cfg=model_cfg, system=system,
                                user=user, extra=extra, schema=schema,
                                fast_fail=True)

    def _complete(self, *, task: str, system: str, user: str, extra=None,
                  purpose: str = "gen", schema=None):
        """Try the configured service, then an explicit fallback, then evidence.

        The circuit also applies when no backup is configured. Local evidence is
        reported as retrieval, never as a successful model-generated answer.
        """
        if time.time() >= self._degrade_until:
            try:
                cfg = self._model_cfg(purpose)
                out = self.backend.complete(task=task, model_cfg=cfg, system=system,
                                            user=user, extra=extra, schema=schema,
                                            fast_fail=True)
                if task == "generate" and not (out.text or "").strip():
                    raise ValueError("模型返回空内容")
                self._reset_degrade_state()
                return out
            except Exception as exc:
                if self.llm_choice.protocol == "mock":
                    raise
                reason = str(exc) if str(exc).startswith("连接配置不可用：") else type(exc).__name__
                self.llm_status = f"unavailable: {reason}"
                self._degrade_until = time.time() + self.resilience.llm_cooldown_s
        fb = self._fallback_cfg()
        if fb is not None and time.time() >= getattr(self, "_fallback_retry_at", 0):
            try:
                out = self._call_fb(task=task, model_cfg=fb, system=system,
                                    user=user, extra=extra, schema=schema)
                if task == "generate" and not (out.text or "").strip():
                    raise ValueError("备用模型返回空内容")
                self.degraded_to = "fallback"
                return out
            except Exception as exc:
                self.llm_status = f"fallback_unavailable: {type(exc).__name__}"
                self._fallback_retry_at = time.time() + self.resilience.llm_cooldown_s
        self.degraded_to = "rules" if task == "extract" else "evidence"
        if task != "generate":
            raise RuntimeError(self.llm_status)
        from lmem.llm.client import Completion
        evidence = (extra or {}).get("evidence", [])
        lines = [f"[{item.get('cite', i)}] {item['content']}"
                 for i, item in enumerate(evidence, 1) if item.get("content")]
        text = ("模型服务暂不可用，以下是检索到的记忆原文：\n" + "\n".join(lines)
                if lines else ABSTAIN)
        return Completion(text=text, model="evidence")

    def _extract_via_fallback(self, session):
        """主端点失败后：切备用供应商重试抽取（fast_fail 预算，design §3.5）。

        成功返回 ExtractionResult，失败/无备用返回 None。
        备用后端按备用协议构造（OpenAICompatBackend），不复用主协议 backend。
        """
        if time.time() >= self._degrade_until:
            self._degrade_until = time.time() + self.resilience.llm_cooldown_s
        self.degraded_to = "rules"
        fb = self._fallback_cfg()
        if fb is None:
            return None
        if time.time() < getattr(self, "_fallback_retry_at", 0):
            return None
        try:
            res = extract_atoms_with_status(self._fallback_backend(fb), fb,
                                            session, fast_fail=True,
                                            retry_empty=False, context_lookup=self.sources.lookup,
                                            on_episode=self.sources.capture_episode)
            if res.reason not in _HEALTHY_EXTRACTION_REASONS:
                self.llm_status = f"fallback_extract_failed: {res.reason}"
                self._fallback_retry_at = time.time() + self.resilience.llm_cooldown_s
                return res  # Preserve grounded partial atoms and the failure reason.
            self.degraded_to = "fallback"
            print(f"[lmem] 备用模型抽取完成（{len(res.atoms)} 原子）",
                  file=sys.stderr, flush=True)
            return res
        except Exception as exc:  # noqa: BLE001
            self.llm_status = f"fallback_also_failed: {type(exc).__name__}"
            self._fallback_retry_at = time.time() + self.resilience.llm_cooldown_s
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
                             r.get("model"), embed_url,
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
            warnings.append("会话日期非法，采用当前日期；原文仍完整保留")
            date = today_iso()
        sessions = parse_text_sessions(text, date)
        n_sessions, n_atoms, n_atoms_added = 0, 0, 0
        cards_added = superseded = cards_evicted = 0
        superseded_ids: list[str] = []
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
               "sessions": n_sessions, "atoms": n_atoms,
               "atoms_added": n_atoms_added,
               "cards_added": cards_added, "superseded": superseded,
               "superseded_ids": list(dict.fromkeys(superseded_ids)),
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

    @_tracked_operation
    def ingest_session(self, session: Session) -> dict:
        """单会话写入：原子抽取（原因码 + 降级链）→ 双层落库 → 空结果边界。

        P2（design §3.2/§3.4/§3.6/§3.7/§3.8/§3.9）：
        - 直接调用 extract_atoms_with_status（fast_fail=True, retry_empty=True），
          reason/detail 全程保留；不再有 extract_atoms_fast 中间层；
        - 规则层只由 apply_atoms_with_stats 写一次（删除异常分支的手工写库）；
        - user_memory_output = atoms_added + rule_cards_added（助手笔记不计）；
          合法空原子 + 零用户产出 → warning（不再静默"健康但零产出"）；
        - Mock：info/warning 一律带「Mock 离线演示（非真实 LLM）」前缀且级别
          正交；Mock 主抽取异常如实可见（不再被 protocol != mock 静默跳过）；
        - history/返回值携带本次局部降级 trace；主端点成功复位全局降级态。
        """
        self._require_open()
        if session.conversation_id:
            session = replace(session, context_spans=self.sources.context_for(session))
        episodes = contextual_episodes(session)
        self.sources.capture(session, episodes)
        self.store.add_session(session.session_id, session.date, len(session.turns))
        is_mock = self.llm_choice.protocol == "mock"
        trace = {"llm": self.llm_choice.protocol, "llm_status": "ok",
                 "degraded_to": "", "primary_extract_status": "",
                 "fallback_extract_status": "", "extract_status": ""}
        atoms: list = []
        atoms_extracted = 0
        exc_name = ""
        raw_detail: dict = {}
        pending: list[dict] = []
        try:
            if not is_mock and time.time() < self._degrade_until:
                raise RuntimeError("模型连接冷却中，使用降级路径")
            cfg = self._model_cfg("extract")
            res = extract_atoms_with_status(
                self.backend, cfg, session,
                fast_fail=True, retry_empty=False, context_lookup=self.sources.lookup,
                on_episode=self.sources.capture_episode, episodes=episodes)
            atoms = res.atoms
            pending = getattr(res, "pending", [])
            atoms_extracted = len(res.atoms)
            raw_detail = res.detail
            trace["primary_extract_status"] = res.reason
            trace["extract_status"] = res.reason
            if res.reason in _HEALTHY_EXTRACTION_REASONS:
                if res.reason != "empty_input":
                    self._reset_degrade_state()
            else:
                self.llm_status = f"extract_failed: {res.reason}"
                if not is_mock:
                    fb_res = self._extract_via_fallback(session)
                    if fb_res is not None:
                        trace["fallback_extract_status"] = fb_res.reason
                        atoms = [*atoms, *fb_res.atoms]
                        pending = [*pending, *getattr(fb_res, "pending", [])]
                        raw_detail = {**raw_detail, "fallback": fb_res.detail}
                        atoms_extracted = len(atoms)
                trace["llm_status"] = self.llm_status
                trace["degraded_to"] = self.degraded_to or ""
        except Exception as exc:  # noqa: BLE001 - 抽取失败 → 降级链 → 规则卡兜底
            exc_name = type(exc).__name__
            trace["extract_status"] = "extract_exception"
            trace["primary_extract_status"] = "extract_exception"
            if is_mock:
                # Mock 异常必须可见（§3.4）：无备用可降级
                trace["llm_status"] = f"extract_failed: {exc_name}: {str(exc)[:100]}"
                self.llm_status = trace["llm_status"]
            else:
                detail = str(exc) if str(exc).startswith("连接配置不可用：") else exc_name
                self.llm_status = f"extract_failed: {detail}"
                fb_res = self._extract_via_fallback(session)
                trace["llm_status"] = self.llm_status
                trace["degraded_to"] = self.degraded_to or ""
                if fb_res is not None:
                    trace["fallback_extract_status"] = fb_res.reason
                    atoms = fb_res.atoms
                    pending = getattr(fb_res, "pending", [])
                    raw_detail = fb_res.detail
                    atoms_extracted = len(fb_res.atoms)
        # 唯一一次规则层写入（§3.4/§3.7）：原子 + 规则情景 + 助手笔记
        # Preserve prior valid memories on extraction failure. Deduplication makes
        # replay idempotent; source hashes retain changed versions for inspection.
        stats = self.atoms.apply_atoms_with_stats(session, atoms, sources_captured=True)
        self.sources.defer(session, pending)
        self.sources.finish(session, trace["extract_status"])
        user_output = stats.atoms_added + stats.rule_cards_added
        reason = trace["extract_status"]
        warning = ""
        info = ""
        level = "none"
        if reason == "empty_input":
            pass   # 会话没有非空 turn：不调用模型、不报错（§3.6）
        elif reason == "ok":
            if user_output > 0:
                if stats.atoms_added < atoms_extracted:
                    info = (f"抽取 {atoms_extracted} 条，落库 {stats.atoms_added} 条"
                            f"（去重 {stats.atoms_deduped}，"
                            f"墓碑跳过 {stats.atoms_skipped_tombstone}）")
                    level = "info"
            else:
                warning = (f"抽取 {atoms_extracted} 条但落库 0"
                           f"（去重 {stats.atoms_deduped}，"
                           f"墓碑跳过 {stats.atoms_skipped_tombstone}）；规则卡 0；"
                           f"仅落库助手笔记 {stats.note_cards_added}。")
                level = "warning"
        elif reason == "deferred":
            info = f"已保存原文；{len(pending)} 条信息等待补全指代或条件"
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
                warning += f"已降级到{destination}；原文已保存。"
            if trace["fallback_extract_status"] not in ("", *_HEALTHY_EXTRACTION_REASONS):
                warning += f"备用抽取失败（{trace['fallback_extract_status']}）。"
            level = "warning"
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
        return {
            "space": self.space,
            "persistent": self.store.path != ":memory:",
            "input": raw_detail,
            "pending_inputs": len(pending),
            "atoms": atoms_extracted,
            "atoms_extracted": atoms_extracted,
            "atoms_added": stats.atoms_added,
            "cards_added": stats.atoms_added + stats.rule_cards_added + stats.note_cards_added,
            "superseded": getattr(stats, "superseded", 0),
            "superseded_ids": list(getattr(stats, "superseded_ids", [])),
            "cards_evicted": getattr(stats, "cards_evicted", 0),
            "atoms_deduped": stats.atoms_deduped,
            "atoms_skipped_tombstone": stats.atoms_skipped_tombstone,
            "rule_cards_added": stats.rule_cards_added,
            "rule_cards_skipped_tombstone": stats.rule_cards_skipped_tombstone,
            "note_cards_added": stats.note_cards_added,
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
                    if not self._stop_event.is_set() and not hasattr(self, "_indexed_ids"):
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
        """D13：跨进程写入检测 + 稠密索引就绪保障（评审修复）。

        - 首次检索：等待后台预热**有界**预算；预热仍在跑或已失败 → 本轮
          BM25-only，仅调度后台退避重试——绝不在检索里同步整库嵌入。
        - 预热/构建期间的写入可能不在构建快照里：就绪后先做一次增量补嵌
          （评审③：否则这些卡在签名记账后永远不会被嵌入）。
        - 签名只在索引**确实就绪**后才记账；失败不推进 → 不会静默永久降级。
        """
        sig = self.store.index_signature()   # 入口快照：期间新写入下次补嵌
        if self._index_sig is None:
            if self.index is not None:
                if not hasattr(self, "_indexed_ids"):
                    th = self._index_thread
                    if th is not None and th.is_alive():
                        th.join(self.resilience.index_wait_s)
                    if not hasattr(self, "_indexed_ids"):
                        # 预热仍在跑/已失败：后台重试，本轮 BM25-only
                        self._maybe_retry_index_prewarm()
                        return
                # 预热快照之后的写入：先增量补嵌再记签名
                if not self._rebuild_index_for_sig():
                    return          # 补嵌失败：签名不落账，下次检索再试
            self._index_sig = sig
            return
        if sig != self._index_sig:
            # 外部写入绕过了本进程 add_card → BM25 的 _dirty 未置位，
            # 稠密增量索引也缺新卡。双索引统一在此同步。
            self.store._dirty = True
            if self.index is not None:
                if not self._rebuild_index_for_sig():
                    return          # 重建失败：签名不推进，下次检索继续重试
            self._index_sig = sig

    def _rebuild_index_for_sig(self) -> bool:
        """按跨进程签名增量重建；失败返回 False（不推进签名）。"""
        if self._index_build_error is not None and time.monotonic() < self._index_retry_at:
            return False
        with self._index_build_lock:
            try:
                self._refresh_index()
                self._index_build_error = None
                self._index_retry_at = 0.0
                self._index_retry_delay = self.resilience.index_retry_min_s
                return True
            except Exception as exc:  # noqa: BLE001
                self._index_build_error = exc
                self._index_retry_at = time.monotonic() + self._index_retry_delay
                self._index_retry_delay = min(self._index_retry_delay * 2, self.resilience.index_retry_max_s)
                return False

    def _refresh_index_if_built(self) -> None:
        """写入后的增量刷新；稠密索引尚未建立时**不做**全量嵌入。

        评审 Bug2：惰性化之后，若首次写入就触发 _refresh_index 的全量分支，
        等于把「整库嵌入」从启动挪到首个 add_memory 工具调用里，同样超预算。
        预热期间的写入由首次检索的就绪补嵌兜底（_ensure_index_fresh）。
        索引刷新失败不影响已落库的卡（调用方只关心写入结果）。
        """
        if self.index is not None and hasattr(self, "_indexed_ids"):
            self._rebuild_index_for_sig()

    def _refresh_index(self) -> None:
        """P1-4：增量索引——只嵌入新增卡，不再全库重建（万卡级写入从 O(N) 降为 O(Δ)）。

        删除卡产生的幽灵向量由检索层按 allowed-id 自然过滤（DenseIndex.search
        只返回池内 id），无需即时清除。

        评审①：重建**就地复位**同一个 DenseIndex 对象——外部（ForgetService）
        可能缓存了引用，替换新对象会让其永久持有空索引。
        """
        if self.index is None:
            return
        if not hasattr(self, "_indexed_ids"):
            # 首次（含外部进程写入后的兜底）：全量建一次。先嵌入再落标记——
            # 中途抛错不得留下「已初始化」的空壳，否则后续只做增量、永不重建。
            cards = self.store.all_cards()
            if not cards:
                self._indexed_ids = set()
                return
            self.index.reset()
            self.index.add(cards)
            self._indexed_ids = {c.id for c in cards}
            return
        new_cards = [c for c in self.store.all_cards()
                     if c.id not in self._indexed_ids]
        if new_cards:
            self.index.add(new_cards)
            self._indexed_ids.update(c.id for c in new_cards)

    def _rebuild_index_full(self) -> None:
        """全量重建（reset/外部大改后调用）——就地复位，保持对象身份稳定。"""
        if self.index is None:
            return
        cards = self.store.all_cards()
        self.index.reset()
        if cards:
            self.index.add(cards)
        self._indexed_ids = {c.id for c in cards}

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
            self.store._dirty = True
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
        if active and card.card_status in ("forgotten", "superseded"):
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
            self.store._dirty = True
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
            self._index_sig = None
            if self.index is not None:
                with self._index_build_lock:
                    self._rebuild_index_full()
        return result

    # ------------------------------------------------------------ 检索+作答
    @_tracked_operation
    def answer(self, question: str, as_of: Optional[str] = None) -> dict:
        self._require_open()
        self._ensure_index_fresh()   # D13：answer 路径与 search 同步检测跨进程写入
        # design §2.1 第 2 层：读取路径 as_of 先规范化，非空非法直接参数错误
        if as_of is not None and str(as_of).strip() != "":
            as_of = normalize_day_strict(as_of)
            if as_of is None:
                raise ValueError(f"非法 as_of: {as_of!r}（需 YYYY-MM-DD）")
        from systems.retrieval import evidence_coverage, hybrid_retrieve
        retrieval_config = self.harness_config.retriever if self.harness_config is not None else None
        options = {"as_of_filter": True}
        if retrieval_config is not None:
            options = {"bm25_top_k": retrieval_config.bm25_top_k,
                       "profile_max": retrieval_config.profile_max,
                       "as_of_filter": retrieval_config.as_of_filter}
        ev = hybrid_retrieve(self.store, self.index, question, as_of,
                             **options)
        cards, bm25_top, info, cos_top = ev.cards, ev.bm25_top, ev.info, ev.cos_top
        meta = {"qtype": info["qtype"], "top_bm25": round(bm25_top, 2),
                "n_evidence": len(cards),
                "evidence_chars": sum(len(c.content) for c in cards)}
        # D5 修复：拒答门控基于检索信号而非"卡片非空"——画像直取让 cards 恒非空，
        # 原判定被短路（无关问题也带证据交给生成端白耗 token）。
        # 信号判定用阈值（BM25/余弦对虚词交集恒有微弱分，==0 永假）：
        # 实测虚词交集 <0.3、同义改述弱命中 0.4（pets→corgi 卡）、实质命中 >0.6。
        # 取 0.3：只滤纯虚词噪声，不误伤同义改述。
        ZERO_SIGNAL_BM25 = 0.3
        if not cards or (bm25_top < ZERO_SIGNAL_BM25
                         and (self.index is None or cos_top < 0.35)):
            meta["abstain"] = "no_evidence"
            meta.update(abstained=True, gate_action="abstain_coverage", coverage=0.0,
                        confidence=0.0, route="flash", model_used=(
                            self._injected_model_config.name if self._injected_model_config is not None
                            else self.llm_choice.model or self.llm_choice.protocol))
            # §3.9 第 5 条：拒答/早退未调用 LLM——generated=False 且 trace 为空
            return {"answer": ABSTAIN, "meta": meta, "evidence": [],
                    "citations": [], "citation_status": "abstain",
                    "generated": False, "degraded_to": "", "llm_status": "ok"}

        cards = dedupe_atoms(cards, info["qtype"] in ("temporal_reasoning",
                                                       "knowledge_update"))
        cards, budget_meta = budget_evidence(cards, question, max_tokens=self.evidence_tokens)
        meta.update(budget_meta)
        meta["n_evidence"] = len(cards)
        if self.harness_config is not None:
            try:
                if time.time() < self._degrade_until:
                    raise RuntimeError("模型连接冷却中")
                result = self._answer_configured(question, cards, as_of, meta, info, ev=ev)
                self._reset_degrade_state()
                return result
            except Exception as exc:
                self.llm_status = f"unavailable: {type(exc).__name__}"
                if time.time() >= self._degrade_until:
                    self._degrade_until = time.time() + self.resilience.llm_cooldown_s
                evidence = [c.brief(i) for i, c in enumerate(cards, 1)]
                comp = self._complete(task="generate", system=GEN_SYSTEM_V3,
                                      user=build_prompt(cards, question, as_of, info["qtype"]),
                                      extra={"question": question, "evidence": evidence})
                generated = self.degraded_to != "evidence"
                meta.update(degraded=True, confidence=0.0, abstained=False,
                            gate_action="fallback", model_used=comp.model,
                            warning="主模型不可用；已使用备用模型" if generated else "模型不可用；已返回记忆原文")
                return {"answer": comp.text, "meta": meta, "evidence": evidence,
                        "citations": list(range(1, len(cards) + 1)),
                        "citation_status": "implicit" if generated else "retrieval",
                        "generated": generated, "degraded_to": self.degraded_to,
                        "llm_status": self.llm_status}
        final_cards = cards              # final_evidence 追踪点（design §3.1）
        hint = QTYPE_HINTS.get(info["qtype"], "")
        lines = evidence_lines(final_cards)
        user = (f"Question date: {as_of or 'unknown'}\nQuestion: {question}\n"
                + (f"Hint: {hint}\n" if hint else "")
                + "\nMemories:\n" + ("\n".join(lines) if lines else "(none)"))
        briefs = [c.brief(i) for i, c in enumerate(final_cards, 1)]
        comp = self._complete(task="generate", system=GEN_SYSTEM_V3,
                              user=user, extra={"question": question, "evidence": briefs})
        ans = (comp.text or "").strip() or ABSTAIN
        meta["usage"] = comp.usage

        # 假拒答恢复（真实模型才值得重试）；final_evidence 切换为 focus
        if (self.llm_choice.protocol != "mock"
                and ans.lower().strip(". !") == ABSTAIN_PHRASE and bm25_top >= 3):
            focus = final_cards[:8]
            lines2 = evidence_lines(focus)
            comp2 = self._complete(
                task="generate",
                system=GEN_SYSTEM_V3 + RETRY_ADDON,
                user=(f"Question date: {as_of or 'unknown'}\nQuestion: {question}\n"
                      "\nMemories:\n" + "\n".join(lines2)),
                extra={"question": question, "evidence": [c.brief(i) for i, c in enumerate(focus, 1)]})
            ans2 = (comp2.text or "").strip()
            meta["retried"] = True
            if ans2.lower().strip(". !") != ABSTAIN_PHRASE:
                ans = ans2
                final_cards = focus   # final_evidence = 重试 focus（design §3.1）
                meta["recovered"] = True

        # §3.9 第 4/7 条：generate 阶段（含假拒答第二次 generate）全部结束后、
        # 进入 _verify_quality() 之前立即快照本次生成 trace——后者会再调用
        # _complete(task="verify")，若 verify 主端点成功会复位全局降级态，
        # 事后再读全局就会丢掉 generate 的真实降级。
        gen_trace = {"generated": self.degraded_to != "evidence",
                     "degraded_to": self.degraded_to or "",
                     "llm_status": self.llm_status}

        evidence = [c.brief(i) for i, c in enumerate(final_cards, 1)]
        citations = list(range(1, len(evidence) + 1))
        # 生产 touch（design §3.2）：final_evidence 的 active 卡才强化；
        # forgotten 三字段不变、valid_to 非空只计 historical_touch；
        # accessed_at 与 effective_now 同源。评测臂/unlearning 用
        # touch_on_answer=False 关闭（回放不 touch，保证确定性与归因）。
        # 质量信号 q ∈ {1, 0, 0.5}：核验通过 / 明确不通过 / 无质量信号——
        # verify 开启（真实模型默认）且答案非拒答时用 VERIFY_SYSTEM 核验
        # final_evidence；核验失败/异常按无信号 0.5 处理（不伪装通过）。
        if self.touch_on_answer and final_cards:
            now = as_of or today_iso()
            quality = 0.5
            if self.verify and gen_trace["generated"] and ans.lower().strip(". !") != ABSTAIN_PHRASE:
                quality = self._verify_quality(question, ans, final_cards)
                meta["verify_quality"] = quality
            self.store.touch([c.id for c in final_cards], now_day=now,
                             quality=quality)
        if not gen_trace["generated"]:
            meta.update(degraded=True, warning="模型服务不可用；已返回记忆原文，未生成答案")
        return {"answer": ans, "meta": meta, "evidence": evidence,
                "citations": citations, "citation_status": "retrieval" if not gen_trace["generated"] else "implicit",
                **gen_trace}

    def _answer_configured(self, question, cards, as_of, meta, info, *, ev=None):
        """Compatibility configuration executes inside the same retrieval/kernel path."""
        from lmem.pipeline.generator import generate_answer
        from lmem.pipeline.router import pick_model, should_upgrade
        from lmem.pipeline.gate import apply_gate
        cfg = self.harness_config
        qtype = info["qtype"]
        model = pick_model(cfg.router, qtype, cfg.flash, cfg.flagship)
        route = "flagship" if model is cfg.flagship else "flash"
        started = time.perf_counter()
        answer = generate_answer(self.backend, model, question, cards, as_of, qtype,
                                 evidence_budgeted=True, fast_fail=True)
        if should_upgrade(cfg.router, answer, qtype):
            model = cfg.flagship
            answer = generate_answer(self.backend, model, question, cards, as_of, qtype,
                                     evidence_budgeted=True, fast_fail=True)
            route = "flash->flagship"
        # Coverage is a bounded retrieval signal, never a model correctness claim.
        from systems.retrieval import evidence_coverage
        coverage = evidence_coverage(ev) if ev is not None else 0.0
        answer, action = apply_gate(answer, coverage, cfg.gate)
        meta.update(confidence=answer.confidence, abstained=answer.abstained,
                    route=route, model_used=model.name, gate_action=action, coverage=coverage,
                    timings_ms={"generate_ms": int((time.perf_counter()-started)*1000)})
        evidence = [c.brief(i) for i, c in enumerate(cards, 1)]
        if self.touch_on_answer and cards and not answer.abstained:
            self.store.touch([c.id for c in cards], now_day=as_of or today_iso(), quality=0.5)
        return {"answer": answer.answer, "meta": meta, "evidence": evidence,
                "citations": answer.citations, "citation_status": "explicit",
                "generated": True, "degraded_to": "", "llm_status": "ok"}

    def _verify_quality(self, question: str, ans: str,
                        final_cards: list) -> float:
        """证据核验 → touch 质量（1=通过 / 0=明确不通过 / 0.5=无信号）。"""
        from systems.prompts import VERIFY_SYSTEM
        body = "\n".join(evidence_lines(final_cards))
        try:
            comp = self._complete(
                task="verify", system=VERIFY_SYSTEM,
                user=f"Question: {question}\nProposed answer: {ans}\n"
                     f"Memories:\n{body}")
            verdict = (comp.text or "").strip().lower()
            if verdict.startswith("yes"):
                return 1.0
            if verdict.startswith("no"):
                return 0.0
        except Exception:  # noqa: BLE001 - 核验失败按无信号，不阻塞作答
            pass
        return 0.5

    # ------------------------------------------------------------ 查询/统计
    @_tracked_operation
    def search(self, query: str, k: int = 8,
               include_invalid: bool = False) -> list[dict]:
        """混合检索（BM25 ∥ 稠密 RRF，支持跨语言）。

        design §6.1：include_invalid=True 且无 date 时映射 MANAGE（管理视图，
        可见 forgotten/superseded）；默认 CURRENT（对话检索，排除失效与遗忘卡）。
        返回含 card_status（统一状态派生，禁止 bool(valid_to) 推断 forgotten）。
        """
        self._require_open()
        self._ensure_index_fresh()
        visibility = "MANAGE" if include_invalid else "CURRENT"
        pool = self.store.candidate_cards(visibility)
        allowed = {c.id for c in pool}
        cards = self.store.search(query, k=k, visibility=visibility,
                                  apply_decay=False)
        by_id = {c.id: (c, s) for c, s in cards}
        scores: dict[str, float] = {c.id: 1.0 / (60 + r + 1)
                                    for r, (c, _) in enumerate(cards)}
        if self.index is not None:
            dense = self.index.search(query, allowed, k)
            for r, (cid, _) in enumerate(dense):
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (60 + r + 1)
                if cid not in by_id:
                    hit = next(c for c in pool if c.id == cid)
                    by_id[cid] = (hit, 0.0)
        ranked = sorted(scores.items(), key=lambda x: -x[1])[:k]
        return [{"id": by_id[cid][0].id, "kind": by_id[cid][0].kind,
                 "session_id": by_id[cid][0].session_id,
                 "content": by_id[cid][0].content, "date": by_id[cid][0].valid_from,
                 "valid_to": by_id[cid][0].valid_to or "",
                 "status": by_id[cid][0].card_status,
                 "access_count": by_id[cid][0].access_count,
                 "score": round(sc, 4)} for cid, sc in ranked]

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

