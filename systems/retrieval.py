"""统一检索（中立模块）：BM25 ∥ 稠密 RRF 混合、as-of 时间旅行、召回预算、画像直取。

这是 V1/V2/V3/V5/V6 共用的唯一检索实现；此前三份近似重复的检索函数已合并于此。
index=None 时自动降级为纯 BM25（V1/V4 词法路线）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from lmem.memory.schema import MemoryCard
from lmem.memory.store import MemoryStore

from systems.query import analyze_query_rules

RRF_K = 60                 # 融合常数（只用排名，量纲无关）
AGG_BUDGET = 48            # 聚合类题型（multi_session）的召回预算
DEFAULT_TOP_K = 24         # 普通题型召回预算
PROFILE_MAX = 5            # 画像直取上限


@dataclass
class Evidence:
    """一次检索的完整结果。"""
    cards: list[MemoryCard] = field(default_factory=list)
    bm25_top: float = 0.0
    cos_top: float = 0.0
    info: dict = field(default_factory=dict)   # {"qtype": str, "include_past": bool}


def hybrid_retrieve(store: MemoryStore, index, question: str,
                    as_of: Optional[str], bm25_top_k: int = DEFAULT_TOP_K,
                    profile_max: int = PROFILE_MAX) -> Evidence:
    """混合检索入口。

    流程：查询分析 → as-of 过滤决策 → 召回预算 → BM25（必有）∥ 稠密（index 非空时）
    → RRF 融合 → 画像直取补齐。

    红线：任何题型都只按相关性排序取预算内证据，绝不拼塞全库/全历史（手册 F.1）。
    """
    info = analyze_query_rules(question)
    date = None
    if as_of and not info["include_past"] and info["qtype"] != "knowledge_update":
        date = as_of  # 只看当时仍有效的记忆；追问过去状态或更新类题型放开时间旅行

    k = AGG_BUDGET if info["qtype"] == "multi_session" else bm25_top_k
    bm25_hits = store.search(question, k=k, date=date)
    bm25_top = bm25_hits[0][1] if bm25_hits else 0.0

    # 稠密通道（可选）：index=None → 纯词法降级
    dense_hits: list[tuple[str, float]] = []
    if index is not None:
        pool = store.all_cards() if date is None else store.active_at(date)
        allowed = {c.id for c in pool}
        dense_hits = index.search(question, allowed, k)
    cos_top = dense_hits[0][1] if dense_hits else 0.0

    # RRF 融合（单通道时等价于该通道排序）
    scores: dict[str, float] = {}
    for rank, (card, _) in enumerate(bm25_hits):
        scores[card.id] = scores.get(card.id, 0.0) + 1.0 / (RRF_K + rank + 1)
    for rank, (cid, _) in enumerate(dense_hits):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
    by_id = {c.id: c for c, _ in bm25_hits}
    by_id.update({c.id: c for c in store.all_cards() if c.id in scores})
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    cards = [by_id[cid] for cid, _ in ranked if cid in by_id]

    # 画像直取（身份题免检索）
    existing = {c.id for c in cards}
    profiles = [c for c in (store.active_at(date) if date is not None
                            else store.all_cards()) if c.kind == "profile"]
    profiles.sort(key=lambda c: c.observed_at, reverse=True)
    cards += [c for c in profiles[:profile_max] if c.id not in existing]

    return Evidence(cards=cards, bm25_top=bm25_top, cos_top=cos_top, info=info)


# ---------------------------------------------------------------- 兼容薄包装
# 保留各版本历史函数名与返回签名，内部一律委托 hybrid_retrieve（消灭三份重复实现）。

def retrieve_lexical(store: MemoryStore, question: str, as_of: Optional[str],
                     bm25_top_k: int = DEFAULT_TOP_K,
                     profile_max: int = PROFILE_MAX):
    """V1/V4 路线：(cards, top_bm25, info)。"""
    ev = hybrid_retrieve(store, None, question, as_of, bm25_top_k, profile_max)
    return ev.cards, ev.bm25_top, ev.info


def retrieve_hybrid(store: MemoryStore, index, question: str, as_of: Optional[str],
                    bm25_top_k: int = DEFAULT_TOP_K,
                    dense_top_k: int = DEFAULT_TOP_K, rrf_k: int = RRF_K):
    """V2 路线：(cards, top_bm25, info, top_cos)。dense_top_k/rrf_k 仅兼容旧签名。"""
    ev = hybrid_retrieve(store, index, question, as_of, bm25_top_k)
    return ev.cards, ev.bm25_top, ev.info, ev.cos_top


def retrieve_atoms(store: MemoryStore, index, question: str, as_of: Optional[str],
                   bm25_top_k: int = DEFAULT_TOP_K):
    """V3/V5/V6 路线：(cards, top_bm25, info, top_cos)。"""
    ev = hybrid_retrieve(store, index, question, as_of, bm25_top_k)
    return ev.cards, ev.bm25_top, ev.info, ev.cos_top
