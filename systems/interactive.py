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
from systems.v3_layered import AtomStore, _dedupe_atoms, extract_atoms, retrieve_atoms
from systems.v1_lexical import QTYPE_HINTS
from systems.v4_route import ABSTAIN_PHRASE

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
    tier: str = "small"             # none | small | qwen4b | zhipu | onnx | onnx_sub
    url: Optional[str] = None       # qwen4b 的 llama-server 地址


def resolve_embedder(choice: EmbedChoice):
    from systems.embedders import (FastembedEmbedder, LlamaCppEmbedder,
                                   SubprocessEmbedder, ZhipuEmbedder)
    if choice.tier == "none":
        return None
    if choice.tier == "small":
        return SubprocessEmbedder(worker_embedder="fastembed")
    if choice.tier == "qwen4b":
        return LlamaCppEmbedder(base_url=choice.url or "http://127.0.0.1:8322/v1")
    if choice.tier == "zhipu":
        key = os.environ.get("ZHIPU_EMBED_KEY")
        if not key:
            raise RuntimeError("zhipu 嵌入需要 ZHIPU_EMBED_KEY（.env 或环境变量）")
        return ZhipuEmbedder(api_key=key)
    if choice.tier == "onnx":
        from systems.embedders import DirectOnnxEmbedder
        return DirectOnnxEmbedder()
    if choice.tier == "onnx_sub":
        return SubprocessEmbedder(worker_embedder="onnx")
    raise ValueError(f"未知嵌入档位: {choice.tier}")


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
            from systems.v2_dense import DenseIndex
            self.index = DenseIndex(self.embedder)
        self.flagship: Optional[ModelCfgLite] = None
        # mock 无需核验；真实模型默认开启证据核验
        self.verify = (self.llm_choice.protocol != "mock") if verify is None else verify
        self._rebuild_index()
        self.t0 = time.time()

    # ------------------------------------------------------------ 后端/配置
    def _make_backend(self) -> BaseBackend:
        c = self.llm_choice
        if c.protocol == "mock":
            return MockBackend()
        if c.protocol == "anthropic":
            return AnthropicMessagesBackend(base_url=c.base_url,
                                            api_key=c.resolve_key(), model=c.model)
        return OpenAICompatBackend()

    def _model_cfg(self):
        """交互模式下抽取与生成共用同一模型。"""
        from lmem.config import ModelConfig
        c = self.llm_choice
        if c.protocol == "mock":
            return ModelConfig(name="mock", temperature=0.0, max_tokens=400)
        if c.protocol == "anthropic":
            return ModelConfig(name=c.model or "claude-sonnet-4-20250514",
                               base_url=c.base_url or "https://api.anthropic.com",
                               api_key_env="ANTHROPIC_API_KEY", temperature=0.0,
                               max_tokens=1200, thinking=False)
        # openai 兼容：显式 url/model 优先，否则按环境回退（智谱 coding plan -> DeepSeek）
        base = c.base_url or os.environ.get("DEEPSEEK_BASE_URL")
        model = c.model
        key = c.resolve_key()
        if not base:
            if key or os.environ.get("ZAI_CODING_KEY"):
                base = "https://open.bigmodel.cn/api/coding/paas/v4"
                model = model or "glm-5.3-flash"
                key = key or os.environ.get("ZAI_CODING_KEY")
            else:
                base = "https://api.deepseek.com/v1"
                model = model or "deepseek-chat"
        if key:
            os.environ["INTERACTIVE_API_KEY"] = key
        return ModelConfig(name=model or "gpt-4o-mini", base_url=base,
                           api_key_env="INTERACTIVE_API_KEY", temperature=0.0,
                           max_tokens=400)

    def _gen_cfg(self):
        return self._model_cfg()

    def _rebuild_index(self) -> None:
        self._refresh_index()

    # ------------------------------------------------------------ 写入
    def ingest_text(self, text: str, session_date: Optional[str] = None) -> dict:
        """自由文本导入：空行分段=多会话；`YYYY-MM-DD |` 前缀可显式指定会话日期。"""
        import re
        blocks = [b.strip() for b in re.split(r"\n\s*\n", text.strip()) if b.strip()]
        n_sessions, n_cards = 0, 0
        for b in blocks:
            m = re.match(r"^(\d{4}-\d{2}-\d{2})\s*\|\s*(.*)$", b, re.S)
            date = m.group(1) if m else (session_date or "")
            content = m.group(2) if m else b
            sid = f"ui-{int(time.time()*1000)}-{n_sessions}"
            session = Session(sid, date, [Turn("user", content)])
            stat = self.ingest_session(session)
            n_sessions += 1
            n_cards += stat.get("cards_after", stat.get("atoms", 0))
        self._refresh_index()
        return {"sessions": n_sessions, "cards": self.store.stats()["cards"]}

    def ingest_session(self, session: Session) -> dict:
        self.store.add_session(session.session_id, session.date, len(session.turns))
        atoms = extract_atoms(self.backend, self._model_cfg(), session)
        self.atoms.apply_atoms(session, atoms)
        self._refresh_index()
        return {"atoms": len(atoms),
                "cards_after": len(self.store.all_cards())}

    def _refresh_index(self) -> None:
        if self.index is None:
            return
        from systems.v2_dense import DenseIndex
        self.index = DenseIndex(self.embedder)
        self.index.add(self.store.all_cards())

    # ------------------------------------------------------------ 检索+作答
    def answer(self, question: str, as_of: Optional[str] = None) -> dict:
        from systems.v3_layered import GEN_SYSTEM_V3
        cards, bm25_top, info, cos_top = retrieve_atoms(
            self.store, self.index, question, as_of)
        meta = {"qtype": info["qtype"], "top_bm25": round(bm25_top, 2),
                "n_evidence": len(cards),
                "evidence_chars": sum(len(c.content) for c in cards)}
        if not cards:
            meta["abstain"] = "no_evidence"
            return {"answer": ABSTAIN, "meta": meta, "evidence": []}
        cards = _dedupe_atoms(cards, info["qtype"] in ("temporal_reasoning",
                                                       "knowledge_update"))
        meta["n_evidence"] = len(cards)
        hint = QTYPE_HINTS.get(info["qtype"], "")
        lines = [f"[{i}] ({c.valid_from}{'→' + c.valid_to if c.valid_to else ''}) {c.content}"
                 for i, c in enumerate(cards, 1)]
        user = (f"Question date: {as_of or 'unknown'}\nQuestion: {question}\n"
                + (f"Hint: {hint}\n" if hint else "")
                + "\nMemories:\n" + ("\n".join(lines) if lines else "(none)"))
        briefs = [c.brief(i + 1) for i, c in enumerate(cards, 1)]
        comp = self.backend.complete(
            task="generate", model_cfg=self._model_cfg(), system=GEN_SYSTEM_V3,
            user=user, extra={"question": question, "evidence": briefs})
        ans = (comp.text or "").strip() or ABSTAIN
        meta["usage"] = comp.usage

        # 假拒答恢复（真实模型才值得重试）
        if (self.llm_choice.protocol != "mock"
                and ans.lower().strip(". !") == ABSTAIN_PHRASE and bm25_top >= 3):
            focus = cards[:8]
            lines2 = [f"[{i}] ({c.valid_from}{'→' + c.valid_to if c.valid_to else ''}) {c.content}"
                      for i, c in enumerate(focus, 1)]
            comp2 = self.backend.complete(
                task="generate", model_cfg=self._model_cfg(),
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
        return st

    def reset(self) -> None:
        for t in ("cards", "sessions", "meta", "atom_meta"):
            try:
                self.store.conn.execute(f"DELETE FROM {t}")
            except Exception:
                pass
        self.store.conn.commit()
        self._refresh_index()

