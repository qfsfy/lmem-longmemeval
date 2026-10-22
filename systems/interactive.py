"""InteractiveMemory —— Web GUI / CLI 对话 / REST API / MCP 四端共用的记忆系统门面。

协议选择（--llm）：
- mock       零 API 离线演示（规则抽取 + 模板生成）
- openai     任意 OpenAI 兼容端点（智谱/DeepSeek/vLLM/llama-server，默认智谱）
- anthropic  Anthropic Messages 协议

嵌入档位（--embed）：
- none    纯词法（BM25，V1/V4 路线，零模型）
- small   本地 bge-small-en-v1.5（子进程隔离，CPU，默认）
- qwen4b  本地 GPU Qwen3-Embedding-4B（llama.cpp --embedding 服务，8322 端口）
- zhipu   智谱 embedding-3 API
- onnx    直连 ONNX（备用）
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional

from lmem.llm.client import (AnthropicMessagesBackend, BaseBackend, MockBackend,
                             OpenAICompatBackend)
from lmem.memory.schema import MemoryCard, Session, Turn
from lmem.memory.store import MemoryStore
from systems.index import DenseIndex
from systems.write import AtomStore, dedupe_atoms, extract_atoms
from systems.retrieval import retrieve_atoms
from systems.prompts import ABSTAIN_PHRASE, GEN_SYSTEM_V3, QTYPE_HINTS
from systems.config import deepseek_config, zhipu_config

ABSTAIN = "I don't have that information in my memory."


# ---------------------------------------------------------------- 配置解析

@dataclass
class LLMChoice:
    protocol: str = "mock"          # mock | openai | anthropic
    model: Optional[str] = None
    base_url: Optional[str] = None
    api_key: Optional[str] = None   # 明文或 ENV:VARNAME

    def resolve_key(self) -> Optional[str]:
        if not self.api_key:
            return None
        if self.api_key.startswith("ENV:"):
            return os.environ.get(self.api_key[4:])
        return self.api_key


@dataclass
class EmbedChoice:
    tier: str = "qwen4b"            # 默认 GPU 4B；qwen8b/small/auto 见 embedders 档位表
    url: Optional[str] = None       # qwen4b 的 llama-server 地址


def resolve_embedder(choice: EmbedChoice):
    from systems.embedders import make_embedder
    if choice.tier not in ("none", "small", "qwen4b", "qwen8b", "zhipu", "onnx",
                            "onnx_sub", "auto", "fastembed"):
        raise ValueError(f"未知嵌入档位: {choice.tier}")
    os.environ["EMBED_BACKEND"] = choice.tier
    return make_embedder()


# ---------------------------------------------------------------- 门面

class InteractiveMemory:
    """长期记忆系统交互式门面：可对话、可写入、可检索、可统计、可重置。"""

    def __init__(self, llm: LLMChoice | None = None, embed: EmbedChoice | None = None,
                 store_path: Optional[str] = None, verify: bool | None = None) -> None:
        self.llm_choice = llm or LLMChoice()
        self.embed_choice = embed or EmbedChoice()
        self.backend: BaseBackend = self._make_backend()
        self.store = MemoryStore(store_path or ":memory:")
        self.atoms = AtomStore(self.store)
        self.embedder = resolve_embedder(self.embed_choice)
        self.index = None
        if self.embedder is not None:
            self.index = DenseIndex(self.embedder)
        # mock 无需核验；真实模型默认开启证据核验
        self.verify = (self.llm_choice.protocol != "mock") if verify is None else verify
        self._rebuild_index()
        self.t0 = time.time()
        # 降级链状态（供 stats()/api_status 暴露）：主端点失败原因 + 当前实际供应商
        self.llm_status = "ok"
        self.degraded_to: Optional[str] = None
        self._degrade_until = 0.0     # 熔断窗口：降级后 5 分钟内直接走备用端点
        self._resolved_cache: dict = {}

    # ------------------------------------------------------------ 后端/配置
    def _make_backend(self) -> BaseBackend:
        c = self.llm_choice
        if c.protocol == "mock":
            return MockBackend()
        if c.protocol == "anthropic":
            return AnthropicMessagesBackend(base_url=c.base_url,
                                            api_key=c.resolve_key(), model=c.model)
        return OpenAICompatBackend()

    def _model_cfg(self, purpose: str = "gen"):
        """解析当前 LLM 配置（purpose ∈ gen/extract 决定 max_tokens 预算）。

        F5 修复：显式 base_url 而 model 缺省时按端点推断（deepseek→deepseek-chat、
        bigmodel→glm-5.3-flash），不再落 gpt-4o-mini 触发 400。
        降耦合：解析结果缓存到 _resolved_cache，供降级链与 api_health 复用。
        """
        from lmem.config import ModelConfig
        max_tokens = 800 if purpose == "extract" else 400   # 抽取 JSON 易截断，800 安全
        c = self.llm_choice
        if c.protocol == "mock":
            return ModelConfig(name="mock", temperature=0.0, max_tokens=max_tokens)
        if c.protocol == "anthropic":
            return ModelConfig(name=c.model or "claude-sonnet-4-20250514",
                               base_url=c.base_url or "https://api.anthropic.com",
                               api_key_env="ANTHROPIC_API_KEY", temperature=0.0,
                               max_tokens=max_tokens, thinking=False)
        base = c.base_url or os.environ.get("DEEPSEEK_BASE_URL")
        model = c.model
        key = c.resolve_key()
        if not base:
            if key or os.environ.get("ZAI_CODING_KEY"):
                base = "https://open.bigmodel.cn/api/coding/paas/v4"
                key = key or os.environ.get("ZAI_CODING_KEY")
            else:
                base = "https://api.deepseek.com/v1"
        # F5：按端点推断缺省模型名
        if not model:
            model = ("glm-5.3-flash" if "bigmodel" in base
                     else "deepseek-chat" if "deepseek" in base
                     else os.environ.get("DEEPSEEK_MODEL", "") or "gpt-4o-mini")
        if key:
            os.environ["INTERACTIVE_API_KEY"] = key
        self._resolved_cache = {"base_url": base, "model": model, "key": key or ""}
        return ModelConfig(name=model, base_url=base,
                           api_key_env="INTERACTIVE_API_KEY", temperature=0.0,
                           max_tokens=max_tokens)

    def _gen_cfg(self):
        return self._model_cfg("gen")

    def _rebuild_index(self) -> None:
        self._refresh_index()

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
        """备用供应商配置（DeepSeek）。不可用时返回 None。"""
        from lmem.config import ModelConfig
        key = os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            return None
        os.environ.setdefault("INTERACTIVE_FALLBACK_KEY", key)
        return ModelConfig(
            name=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
            base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
            api_key_env="INTERACTIVE_FALLBACK_KEY", temperature=0.0, max_tokens=800)

    def _complete(self, *, task: str, system: str, user: str, extra=None,
                  purpose: str = "gen", schema=None):
        """带跨供应商降级的调用：主端点失败(配额/网络) → DeepSeek 重试一次。

        降级状态记入 self.llm_status / degraded_to，stats() 与 MCP api_status 可见。
        """
        # 熔断窗口内直接走备用端点（主端点刚失败过，避免每次重试多耗数秒）
        fb = self._fallback_cfg() if time.time() < self._degrade_until else None
        if fb is not None:
            self.degraded_to = "deepseek"
            return self.backend.complete(task=task, model_cfg=fb, system=system,
                                         user=user, extra=extra, schema=schema)
        cfg = self._model_cfg(purpose)
        try:
            out = self.backend.complete(task=task, model_cfg=cfg, system=system,
                                        user=user, extra=extra, schema=schema)
            return out
        except Exception as exc:  # noqa: BLE001
            if self.llm_choice.protocol == "mock" or not self._is_infra_error(exc):
                raise
            self.llm_status = f"{type(exc).__name__}: {str(exc)[:120]}"
            fb = self._fallback_cfg()
            if fb is None:
                raise
            self.degraded_to = "deepseek"
            self._degrade_until = time.time() + 300
            print(f"[lmem] 主端点失败，降级 DeepSeek（熔断 5 分钟）：{self.llm_status}",
                  flush=True)
            return self.backend.complete(task=task, model_cfg=fb, system=system,
                                         user=user, extra=extra, schema=schema)

    def _extract_via_fallback(self, session) -> Optional[list]:
        """主端点失败后：切备用供应商重试抽取。成功返回原子列表，失败返回 None。"""
        fb = self._fallback_cfg()
        if fb is None:
            return None
        self._degrade_until = time.time() + 300   # 抽取路径同样进入熔断窗口
        self.degraded_to = "deepseek"
        try:
            atoms = extract_atoms(self.backend, fb, session)
            print(f"[lmem] 抽取已降级 DeepSeek 成功（{len(atoms)} 原子）", flush=True)
            return atoms
        except Exception as exc:  # noqa: BLE001
            self.llm_status = f"fallback_also_failed: {str(exc)[:100]}"
            return None

    def api_health(self, embed_url: Optional[str] = None) -> dict:
        """API 可用性报告（CLI probe / MCP api_status / UI 面板共用）。"""
        from systems.health import health_report
        self._model_cfg()  # 确保解析缓存就绪
        r = self._resolved_cache
        return health_report(self.llm_choice.protocol, r.get("base_url"),
                             r.get("key") or self.llm_choice.api_key,
                             r.get("model"), embed_url)

    # ------------------------------------------------------------ 写入
    def ingest_text(self, text: str, session_date: Optional[str] = None) -> dict:
        """自由文本导入：空行分段=多会话；`YYYY-MM-DD |` 前缀可显式指定会话日期。"""
        import re
        blocks = [b.strip() for b in re.split(r"\n\s*\n", text.strip()) if b.strip()]
        n_sessions, n_atoms, warnings = 0, 0, []
        for b in blocks:
            m = re.match(r"^(\d{4}-\d{2}-\d{2})\s*\|\s*(.*)$", b, re.S)
            date = m.group(1) if m else (session_date or "")
            content = m.group(2) if m else b
            sid = f"ui-{int(time.time()*1000)}-{n_sessions}"
            session = Session(sid, date, [Turn("user", content)])
            stat = self.ingest_session(session)
            n_sessions += 1
            n_atoms += stat.get("atoms", 0)
            if stat.get("warning"):
                warnings.append(stat["warning"])
        self._refresh_index()
        out = {"sessions": n_sessions, "atoms": n_atoms,
               "cards": self.store.stats()["cards"]}
        if warnings:
            out["warning"] = "；".join(dict.fromkeys(warnings))
        return out

    def ingest_session(self, session: Session) -> dict:
        """单会话写入：原子抽取（降级链保护）→ 双层落库。

        F1-遗留修复：返回逐会话原子数；抽取全失败时落规则情景卡兜底
        （extract_cards_rules 零 LLM），并标记 warning——绝不静默归零。
        """
        from systems.write import extract_cards_rules
        self.store.add_session(session.session_id, session.date, len(session.turns))
        before = len(self.store.all_cards())
        atoms: list = []
        warning = ""
        try:
            atoms = extract_atoms(self.backend, self._model_cfg("extract"), session)
        except Exception as exc:  # noqa: BLE001 - 抽取失败 → 降级链 → 规则卡兜底
            if self.llm_choice.protocol != "mock":
                self.llm_status = f"extract_failed: {str(exc)[:100]}"
                atoms = self._extract_via_fallback(session)   # 切供应商重试抽取
                if atoms is None:
                    for card in extract_cards_rules(session):
                        self.store.add_card(card)
                    warning = (f"⚠ LLM 抽取失败（{type(exc).__name__}），"
                               "已降级写入规则情景卡")
        # 无条件 apply：原子层可空，情景层（规则句+助手笔记）始终落库——
        # mock 与降级路径正是依赖这一语义保证"写必落"
        self.atoms.apply_atoms(session, atoms)
        if (not warning and atoms == [] and self.llm_choice.protocol != "mock"
                and session.turns and any(t.content.strip() for t in session.turns)
                and len(self.store.all_cards()) == before):
            warning = "⚠ 抽取结果为空（0 原子且 0 规则卡），建议重试或检查 API 状态"
        self._refresh_index()
        return {"atoms": len(atoms),
                "cards_after": len(self.store.all_cards()),
                "warning": warning}

    def _refresh_index(self) -> None:
        if self.index is None:
            return
        self.index = DenseIndex(self.embedder)
        self.index.add(self.store.all_cards())

    # ------------------------------------------------------------ 检索+作答
    def answer(self, question: str, as_of: Optional[str] = None) -> dict:
        cards, bm25_top, info, cos_top = retrieve_atoms(
            self.store, self.index, question, as_of)
        meta = {"qtype": info["qtype"], "top_bm25": round(bm25_top, 2),
                "n_evidence": len(cards),
                "evidence_chars": sum(len(c.content) for c in cards)}
        if not cards:
            meta["abstain"] = "no_evidence"
            return {"answer": ABSTAIN, "meta": meta, "evidence": []}

        cards = dedupe_atoms(cards, info["qtype"] in ("temporal_reasoning",
                                                       "knowledge_update"))
        meta["n_evidence"] = len(cards)
        hint = QTYPE_HINTS.get(info["qtype"], "")
        lines = [f"[{i}] ({c.valid_from}{'→' + c.valid_to if c.valid_to else ''}) {c.content}"
                 for i, c in enumerate(cards, 1)]
        user = (f"Question date: {as_of or 'unknown'}\nQuestion: {question}\n"
                + (f"Hint: {hint}\n" if hint else "")
                + "\nMemories:\n" + ("\n".join(lines) if lines else "(none)"))
        briefs = [c.brief(i + 1) for i, c in enumerate(cards, 1)]
        comp = self._complete(task="generate", system=GEN_SYSTEM_V3,
                              user=user, extra={"question": question, "evidence": briefs})
        ans = (comp.text or "").strip() or ABSTAIN
        meta["usage"] = comp.usage

        # 假拒答恢复（真实模型才值得重试）
        if (self.llm_choice.protocol != "mock"
                and ans.lower().strip(". !") == ABSTAIN_PHRASE and bm25_top >= 3):
            focus = cards[:8]
            lines2 = [f"[{i}] ({c.valid_from}{'→' + c.valid_to if c.valid_to else ''}) {c.content}"
                      for i, c in enumerate(focus, 1)]
            comp2 = self._complete(
                task="generate",
                system=GEN_SYSTEM_V3 +
                "\n\nIMPORTANT second pass: re-examine the memories carefully; the answer is "
                "usually implied by one of them (counts = enumerate items; durations = subtract "
                "dates; latest date = current state). If ANY memory is relevant, answer from it. "
                "Keep the abstention ONLY if nothing relates to the question.",
                user=(f"Question date: {as_of or 'unknown'}\nQuestion: {question}\n"
                      "\nMemories:\n" + "\n".join(lines2)),
                extra={"question": question, "evidence": [c.brief(i + 1) for i, c in enumerate(focus, 1)]})
            ans2 = (comp2.text or "").strip()
            meta["retried"] = True
            if ans2.lower().strip(". !") != ABSTAIN_PHRASE:
                ans = ans2
                meta["recovered"] = True

        return {"answer": ans, "meta": meta,
                "evidence": [c.brief(i + 1) for i, c in enumerate(cards, 1)]}

    # ------------------------------------------------------------ 查询/统计
    def search(self, query: str, k: int = 8) -> list[dict]:
        scored = self.store.search(query, k=k)
        return [{"id": c.id, "kind": c.kind, "content": c.content,
                 "date": c.valid_from, "score": round(s, 2)} for c, s in scored]

    def stats(self) -> dict:
        st = self.store.stats()
        st["llm"] = self.llm_choice.protocol
        st["embed"] = (self.embed_choice.tier if self.embedder is not None
                       else "none(纯词法)")
        st["uptime_s"] = round(time.time() - self.t0, 1)
        st["llm_status"] = self.llm_status
        if self.degraded_to:
            st["degraded_to"] = self.degraded_to
        return st

    def reset(self) -> None:
        for t in ("cards", "sessions", "meta", "atom_meta"):
            try:
                self.store.conn.execute(f"DELETE FROM {t}")
            except Exception:
                pass
        self.store.conn.commit()
        self._refresh_index()

