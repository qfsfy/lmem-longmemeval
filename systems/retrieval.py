"""统一检索（中立模块）：BM25 ∥ 稠密 RRF 混合、as-of 时间旅行、召回预算、画像直取。

这是 V1/V2/V3/V5/V6/V8 共用的唯一检索实现；此前三份近似重复的检索函数已合并于此。
index=None 时自动降级为纯 BM25（V1/V4 词法路线）。

遗忘与强度衰减改造（design.md §4.3/§6.1）：
- 单一 visibility 同池供 BM25/dense：include_past/include_future/knowledge_update
  → HISTORY；否则 as_of → AS_OF；否则 CURRENT；
- as_of 入口先规范化（非空非法直接参数错误，不退回 today）；
- RRF 集合固定后才在集合内乘 R 重排（不新增 final_top_k，进入生成前的候选
  id 集合不变）；decay off 时与改造前同一池排序一致（forgotten 卡除外）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from lmem.memory.schema import MemoryCard
from lmem.memory.store import MemoryStore
from lmem.memory.strength import effective_now
from lmem.memory.timebase import normalize_day, parse_day, query_dates, today_iso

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
    visibility: str = "CURRENT"
    as_of: Optional[str] = None
    lexical_hits: int = 0
    visible_ids: set[str] | None = None
    reply_details: list[MemoryCard] = field(default_factory=list)
    fact_route: str = ""


def hybrid_retrieve(store: MemoryStore, index, question: str,
                    as_of: Optional[str], bm25_top_k: int = DEFAULT_TOP_K,
                    profile_max: int = PROFILE_MAX,
                    stratify_sessions: bool = False,
                    session_quota: int = 3,
                    as_of_filter: bool = True, *, valid_at=None, known_at=None,
                    include_visible_ids: bool = False, include_profile_padding: bool = True,
                    exclude_forgotten: bool = False, event_history=None,
                    read_reply_details: bool = False, conversation_id: str = "",
                    structured_retrieval: bool = False) -> Evidence:
    """混合检索入口。

    流程：查询分析 → as-of 过滤决策 → 召回预算 → BM25（必有）∥ 稠密（index 非空时）
    → RRF 融合 →（decay 开启时）集合内乘 R 重排 →（可选）会话分层 → 画像直取补齐。

    红线：任何题型都只按相关性排序取预算内证据，绝不拼塞全库/全历史（手册 F.1）。
    stratify_sessions=True（聚合题）：先按会话配额轮流取卡（每会话 session_quota 张，
    保证跨会话枚举完整性），再用全局 RRF 序补满预算 —— 防止单个高相似会话独占窗口。
    """
    info = analyze_query_rules(question)
    as_of, valid_at, known_at = query_dates(as_of, valid_at, known_at)
    # 可见性决策（design §6.1）：三类放开——include_past（追问历史状态）/
    # knowledge_update（更新链）/ include_future（未来计划卡 valid_from>as_of，
    # F2：不放开则"什么时候要去X"必然拒答）→ HISTORY；否则 as_of → AS_OF。
    open_history = (info.get("include_past") or info.get("include_future")
                    or info["qtype"] == "knowledge_update")
    if valid_at or known_at:
        visibility, view_as_of = "AS_OF", valid_at or known_at
    elif open_history or (as_of is not None and not as_of_filter):
        visibility, view_as_of = "HISTORY", None
    elif as_of is not None:
        visibility, view_as_of = "AS_OF", as_of
    else:
        visibility, view_as_of = "CURRENT", None

    k = AGG_BUDGET if info["qtype"] == "multi_session" else bm25_top_k
    if valid_at or known_at:
        pool = store.temporal_cards(view_as_of, known_at)
    elif visibility == "AS_OF":
        pool = store.temporal_cards(as_of, as_of, legacy_as_of=True)
    else:
        pool = store.candidate_cards(visibility, as_of=view_as_of)
    if exclude_forgotten:
        # Archive-enabled reads always honor the current source barriers, even
        # when the legacy as_of timeline predates the forget request.
        pool = [c for c in pool if not c.forgotten]
    if as_of is not None and as_of_filter and visibility != "AS_OF":
        # Observation time limits what was known; future occurrence dates remain
        # visible for plans that had already been observed. HISTORY still excludes
        # currently forgotten cards, independently of historical observation time.
        pool = [c for c in pool if not normalize_day(c.observed_at)
                or normalize_day(c.observed_at) <= as_of]
    if (visibility == "HISTORY" and info["qtype"] == "knowledge_update"
            and not info["include_future"] and not info["include_past"] and (not as_of or as_of_filter)):
        cutoff = parse_day(as_of or today_iso())
        pool = [c for c in pool if c.assertion_type != "fact"
                or (parse_day(c.valid_from) or cutoff) <= cutoff]
    check_ownership = structured_retrieval
    if event_history is not None:
        original = {c.id: c for c in pool} if structured_retrieval else None
        pool = event_history.project(pool, history=visibility == "HISTORY", valid_at=view_as_of,
                                     known_at=known_at or (as_of if as_of_filter else None))
        # A partial state or a backdated correction is a derived view, not a
        # stored row. Never substitute its unprojected fields during validation.
        if original is not None and any(original.get(c.id) != c for c in pool):
            structured_retrieval = False
    details = [c for c in pool if c.is_reply_detail]
    if details:
        pool = [c for c in pool if not c.is_reply_detail]
    supplemental = []
    if details and read_reply_details:
        from systems.zh_recovery import matched_details
        supplemental = matched_details(store, question, details, conversation_id)
    allowed = {c.id for c in pool}
    by_id = {c.id: c for c in pool}

    # BM25 路 apply_decay=False：design §4.3.2 要求先固定「原始 BM25 序」参与
    # RRF（衰排序号进入 RRF 权重 = 双重衰减），bm25_top 也取原始第一名分数
    # （拒答门控/重试阈值信号在 decay 开启时与 A1 臂保持一致，不漂移）。
    # 衰减只在融合集合固定后重排一次（见下方）。
    bm25_hits = store.rank_lexical(question, k, by_id)
    bm25_top = bm25_hits[0][1] if bm25_hits else 0.0

    # 稠密通道（可选）：index=None → 纯词法降级；与 BM25 同一 visibility 池
    dense_hits: list[tuple[str, float]] = []
    if index is not None:
        dense_hits = index.search(question, allowed, k)
        if structured_retrieval:
            dense_hits = [(cid, score) for cid, score in dense_hits if cid in allowed]
        cos_top = dense_hits[0][1] if dense_hits else 0.0
    else:
        cos_top = 0.0

    # RRF 融合（单通道时等价于该通道排序）
    scores: dict[str, float] = {}
    for rank, (card, _) in enumerate(bm25_hits):
        scores[card.id] = scores.get(card.id, 0.0) + 1.0 / (RRF_K + rank + 1)
    for rank, (cid, _) in enumerate(dense_hits):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
    for cid in scores:
        if cid not in by_id:
            by_id[cid] = store.get(cid)

    # decay：RRF 集合固定后集合内重排（design §4.3 第 2 条）
    if store.decay_cfg.enabled:
        from lmem.memory.strength import rerank_in_place
        now = effective_now(as_of or view_as_of)
        ranked = rerank_in_place(sorted(scores.items(), key=lambda x: -x[1]),
                                 by_id, now, store.decay_cfg)
    else:
        ranked = sorted(scores.items(), key=lambda x: -x[1])
    ordered = [cid for cid, _ in ranked if cid in by_id]

    if stratify_sessions and ordered:
        # 会话配额轮转：会话顺序按其最高排名卡确定；每会话先入 1 张、
        # 轮转 session_quota 轮，再用全局排名补满 —— 保证跨会话枚举完整性
        per_sess: dict[str, list[str]] = {}
        for cid in ordered:
            per_sess.setdefault(by_id[cid].session_id or "", []).append(cid)
        sess_order = sorted(per_sess, key=lambda s: per_sess[s][0])
        stratified: list[str] = []
        taken: set[str] = set()
        for round_i in range(session_quota):
            for sid in sess_order:
                if round_i < len(per_sess[sid]):
                    cid = per_sess[sid][round_i]
                    stratified.append(cid)
                    taken.add(cid)
        stratified.extend(cid for cid in ordered if cid not in taken)
        ordered = stratified

    cards = [by_id[cid] for cid in ordered]

    # 画像直取（身份题免检索）——D5 修复：仅当检索已有命中或身份类题型时注入。
    # 无条件注入会让无关问题（"法国的首都"）也带 5 张画像卡，短路拒答门控
    # 且白耗生成 token；身份题（single_session_user/preference）仍免检索直取。
    existing = {c.id for c in cards}
    if include_profile_padding and (cards or info["qtype"] in (
            "single_session_user", "single_session_preference")):
        profiles = [c for c in pool if c.kind == "profile"]
        profiles.sort(key=lambda c: c.observed_at, reverse=True)
        cards += [c for c in profiles[:profile_max] if c.id not in existing]

    route = ""
    if structured_retrieval and ordered and not supplemental and (bm25_top >= 0.3 or cos_top >= 0.35):
        from systems.fact_links import select_linked
        from systems.fact_ranking import focus_facts
        from systems.fact_sources import current_fact_ids

        # No profile padding as a seed. Expand only inside the projected,
        # time-filtered pool, never via a store fetch or the dense index.
        seeds = [by_id[cid] for cid in ordered]
        linked = select_linked(question, seeds, pool, limit=k)
        if linked:
            originals = [by_id[c.id] for c in linked.cards]
            verified = current_fact_ids(store, originals, conversation_id, single_message=True)
            route = linked.kind
            cards = linked.cards if len(verified) == len(originals) else []
        elif focused := focus_facts(question, seeds, pool, k=k):
            padding = cards[len(seeds):]
            current = current_fact_ids(store, [*focused, *padding], conversation_id, single_message=True)
            route = "focus"
            # Limit the reader to the original number of RRF slots. Apply
            # the bound after validation so rejected additions cost no slot.
            ordered_facts = [c for c in focused if c.id in current]
            cards = ordered_facts[:len(seeds)] + [c for c in padding if c.id in current]

    if check_ownership and cards and not route:
        # A history projection can remove one endpoint before matching. An
        # ordinary result still must not expose a relabelled surviving turn.
        from systems.fact_sources import relabelled_fact_ids
        moved = relabelled_fact_ids(store, cards)
        cards = [c for c in cards if c.id not in moved]

    return Evidence(cards=cards, bm25_top=bm25_top, cos_top=cos_top, info=info, fact_route=route,
                    visibility=visibility, as_of=as_of or view_as_of, lexical_hits=len(bm25_hits),
                    visible_ids=allowed if include_visible_ids else None, reply_details=supplemental)


def evidence_coverage(evidence: Evidence) -> float:
    """Compatibility gate signal based on actual retrieval, excluding padding."""
    if evidence.bm25_top < 0.3 and evidence.cos_top < 0.35:
        return 0.0
    return min(1.0, 0.45 + 0.05 * max(evidence.lexical_hits, 1))


# ---------------------------------------------------------------- 兼容薄包装
# 保留各版本历史函数名与返回签名，内部一律委托 hybrid_retrieve（消灭三份重复实现）。

def retrieve_lexical(store: MemoryStore, question: str, as_of: Optional[str],
                     bm25_top_k: int = DEFAULT_TOP_K,
                     profile_max: int = PROFILE_MAX):
    """V1/V4 路线：(cards, top_bm25, info)。"""
    ev = hybrid_retrieve(store, None, question, as_of, bm25_top_k, profile_max)
    return ev.cards, ev.bm25_top, ev.info


def retrieve_hybrid(store: MemoryStore, index, question: str, as_of: Optional[str],
                    bm25_top_k: int = DEFAULT_TOP_K):
    """V2 路线：(cards, top_bm25, info, top_cos)。"""
    ev = hybrid_retrieve(store, index, question, as_of, bm25_top_k)
    return ev.cards, ev.bm25_top, ev.info, ev.cos_top


# V3/V5/V6/V8 历史名：与 V2 同实现同签名，保留旧入口名即可。
retrieve_atoms = retrieve_hybrid
