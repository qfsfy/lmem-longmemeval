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

    @staticmethod
    def extract_atoms_fast(backend, cfg, session):
        """extract_atoms + fast_fail（交互路径，D17）。"""
        from systems import write as _w
        # write.extract_atoms 内部调 backend.complete——通过临时参数注入不可行，
        # 这里直接用 fast_fail 版本调用（与 write.extract_atoms 同逻辑）
        from lmem.memory.schema import MemoryCard
        dialogue = "\n".join(f"[{t.role}] {t.content[:1500]}" for t in session.turns)
        from systems.prompts import EXTRACT_SYSTEM
        from systems.write import AtomOut, _lenient_atoms
        import re as _re
        comp = backend.complete(
            task="extract", model_cfg=cfg, system=EXTRACT_SYSTEM,
            user=f"Session date: {session.date}\n\nConversation:\n{dialogue}",
            schema=AtomOut, extra={"date": session.date}, fast_fail=True)
        atoms = None
        if comp.data is not None:
            atoms = [a.model_dump() for a in comp.data.atoms]
        else:
            atoms = _lenient_atoms(comp.text)
        if not atoms:
            return []
        out = []
        for a in atoms:
            date = a["date"].strip()
            if not _re.match(r"^\d{4}-\d{2}-\d{2}$", date):
                date = session.date if a.get("kind") == "event" else ""
            out.append({
                "predicate": a["predicate"], "object": a["object"],
                "kind": a["kind"] if a["kind"] in ("profile", "event", "preference", "opinion") else "other",
                "date": date, "quote": a["quote"], "importance": a["importance"],
            })
        return [a for a in out if a["object"]]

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

    def _call(self, *a, **kw):
        """交互路径统一 LLM 调用入口：fast_fail（D17）+ 原样透传。"""
        return self.backend.complete(*a, **kw, fast_fail=True)

    def _complete(self, *, task: str, system: str, user: str, extra=None,
                  purpose: str = "gen", schema=None):
        """带跨供应商降级的调用：主端点失败(配额/网络) → DeepSeek 重试一次。

        降级状态记入 self.llm_status / degraded_to，stats() 与 MCP api_status 可见。
        """
        # 熔断窗口内直接走备用端点（主端点刚失败过，避免每次重试多耗数秒）
        fb = self._fallback_cfg() if time.time() < self._degrade_until else None
        if fb is not None:
            self.degraded_to = "deepseek"
            return self._call(task=task, model_cfg=fb, system=system,
                                         user=user, extra=extra, schema=schema)
        cfg = self._model_cfg(purpose)
        try:
            out = self._call(task=task, model_cfg=cfg, system=system,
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
            return self._call(task=task, model_cfg=fb, system=system,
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
    @staticmethod
    def _valid_date(s: str) -> bool:
        """D2 修复：会话日期必须是真实 ISO 日历日（防 2024/13/45 破坏 as-of 字典序）。"""
        from datetime import date as _d
        try:
            return bool(s) and _d.fromisoformat(s).isoformat() == s
        except ValueError:
            return False

    def ingest_text(self, text: str, session_date: Optional[str] = None) -> dict:
        """自由文本导入：空行分段=多会话；`YYYY-MM-DD |` 前缀可显式指定会话日期。"""
        import hashlib
        import re
        blocks = [b.strip() for b in re.split(r"\n\s*\n", text.strip()) if b.strip()]
        n_sessions, n_atoms, warnings = 0, 0, []
        for b in blocks:
            m = re.match(r"^(\d{4}-\d{2}-\d{2})\s*\|\s*(.*)$", b, re.S)
            date = m.group(1) if m else (session_date or "")
            content = m.group(2) if m else b
            if date and not self._valid_date(date):
                warnings.append(f"⚠ 会话日期 {date!r} 非法（需 YYYY-MM-DD 真实日期），已忽略")
                date = ""
            # D7 修复：sid 由 内容+日期 决定 → 同文本重复导入幂等（配合 ingest_session 清同 sid）
            sid = "ui-" + hashlib.md5((date + "\x00" + content).encode("utf-8")).hexdigest()[:12]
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
        # D7：同 session 重复入库先清旧卡（会话级幂等）
        for old in self.store.all_cards():
            if old.session_id == session.session_id:
                self.store.conn.execute("DELETE FROM cards WHERE id=?", (old.id,))
        self.store.add_session(session.session_id, session.date, len(session.turns))
        before = len(self.store.all_cards())
        atoms: list = []
        warning = ""
        try:
            atoms = extract_atoms_fast(self.backend, self._model_cfg("extract"), session)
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
        try:
            self._refresh_index()
        except Exception as exc:  # noqa: BLE001 - D18 配套：索引失败不丢已写卡
            warning = (warning + "；" if warning else "") + \
                f"⚠ 索引更新失败（{type(exc).__name__}），本批卡已入库但暂不可语义检索"
        return {"atoms": len(atoms),
                "cards_after": len(self.store.all_cards()),
                "warning": warning}

    def _ensure_index_fresh(self) -> None:
        """D13：跨进程写入检测——外部进程（MCP/CLI）写库后，本进程的检索索引
        不会自动更新（"列表有、搜索无"割裂）。用 (count, max_rowid) 轻量探测，
        变化即同步（BM25 重建 + 稠密增量嵌入；被删卡由 allowed-id 过滤）。
        embed=none 档 index 为 None 也需要检测（BM25 同样陈旧）。"""
        row = self.store.conn.execute(
            "SELECT COUNT(*), COALESCE(MAX(rowid),0) FROM cards").fetchone()
        sig = (row[0], row[1])
        if not hasattr(self, "_index_sig"):
            self._index_sig = sig
            return
        if sig != self._index_sig:
            # 外部写入绕过了本进程 add_card → BM25 的 _dirty 未置位，
            # 稠密增量索引也缺新卡。双索引统一在此同步。
            self.store._dirty = True
            if self.index is not None:
                self._refresh_index()   # 稠密：只嵌入新 id
            self._index_sig = sig

    def _refresh_index(self) -> None:
        """P1-4：增量索引——只嵌入新增卡，不再全库重建（万卡级写入从 O(N) 降为 O(Δ)）。

        删除卡产生的幽灵向量由检索层按 allowed-id 自然过滤（DenseIndex.search
        只返回池内 id），无需即时清除。
        """
        if self.index is None:
            return
        if not hasattr(self, "_indexed_ids"):
            self._indexed_ids: set[str] = set()
            # 首次（含外部进程写入后的兜底）：全量建一次
            cards = self.store.all_cards()
            if cards:
                self.index = DenseIndex(self.embedder)
                self.index.add(cards)
                self._indexed_ids = {c.id for c in cards}
            return
        new_cards = [c for c in self.store.all_cards()
                     if c.id not in self._indexed_ids]
        if new_cards:
            self.index.add(new_cards)
            self._indexed_ids.update(c.id for c in new_cards)

    def _rebuild_index_full(self) -> None:
        """全量重建（reset/外部大改后调用）。"""
        if self.index is None:
            return
        self.index = DenseIndex(self.embedder)
        cards = self.store.all_cards()
        if cards:
            self.index.add(cards)
        self._indexed_ids = {c.id for c in cards}

    # ------------------------------------------------------------ P1-3：单卡管理
    def delete_card(self, card_id: str) -> bool:
        """删除单张记忆卡。返回是否删除成功。"""
        cur = self.store.conn.execute("SELECT 1 FROM cards WHERE id=?",
                                      (card_id,)).fetchone()
        if not cur:
            return False
        self.store.conn.execute("DELETE FROM cards WHERE id=?", (card_id,))
        self.store.conn.execute("DELETE FROM atom_meta WHERE id=?", (card_id,))
        self.store.conn.commit()
        self.store._dirty = True
        return True   # 幽灵向量由检索层 allowed-id 过滤

    def set_card_validity(self, card_id: str, active: bool,
                          date: Optional[str] = None) -> bool:
        """手动失效（active=False → valid_to=今日/指定日）或恢复（valid_to=None）。"""
        card = self.store.get(card_id)
        if not card:
            return False
        if active:
            self.store.conn.execute(
                "UPDATE cards SET valid_to=NULL, superseded_by=NULL WHERE id=?",
                (card_id,))
        else:
            import datetime as _dt
            today = date or _dt.date.today().isoformat()
            self.store.conn.execute(
                "UPDATE cards SET valid_to=? WHERE id=?", (today, card_id))
        self.store.conn.commit()
        self.store._dirty = True
        return True

    # ------------------------------------------------------------ 检索+作答
    def answer(self, question: str, as_of: Optional[str] = None) -> dict:
        self._ensure_index_fresh()   # D13：answer 路径与 search 同步检测跨进程写入
        cards, bm25_top, info, cos_top = retrieve_atoms(
            self.store, self.index, question, as_of)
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
        """混合检索（D3 修复：BM25 ∥ 稠密 RRF，支持跨语言），带失效标注（观察2）。"""
        self._ensure_index_fresh()
        cards = self.store.search(query, k=k, date=None)
        by_id = {c.id: (c, s) for c, s in cards}
        scores: dict[str, float] = {c.id: 1.0 / (60 + r + 1)
                                    for r, (c, _) in enumerate(cards)}
        if self.index is not None:
            pool = self.store.all_cards()
            dense = self.index.search(query, {c.id for c in pool}, k)
            for r, (cid, _) in enumerate(dense):
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (60 + r + 1)
                if cid not in by_id:
                    hit = next(c for c in pool if c.id == cid)
                    by_id[cid] = (hit, 0.0)
        ranked = sorted(scores.items(), key=lambda x: -x[1])[:k]
        return [{"id": by_id[cid][0].id, "kind": by_id[cid][0].kind,
                 "content": by_id[cid][0].content, "date": by_id[cid][0].valid_from,
                 "valid_to": by_id[cid][0].valid_to or "",
                 "score": round(sc, 4)} for cid, sc in ranked]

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
        self._rebuild_index_full()

