"""Query-specific evidence selection over an already visible candidate set."""

from __future__ import annotations

import re

from .input_pipeline import estimate_tokens
from .memory_types import _ASSISTANT_RECALL, _anchors, _matches, memory_type
from .schema import canonical_predicate


# Full matches deliberately exclude questions about another person, an earlier
# residence, comparisons and multi-part requests, even when a slot name occurs.
_SLOTS = {
    "lives_in": r"我(?:现在|目前|如今)?(?:住在?|居住在?|定居在?)哪(?:里|儿|个城市)|"
                r"where do i (?:currently )?live(?: now)?|what city do i live in",
    "job": r"我(?:现在|目前)?(?:是做什么的|做什么工作)|我(?:现在)?的职业是什么|"
           r"what is my (?:current )?(?:job|occupation)|what do i do for a living",
    "name": r"我叫什么(?:名字)?|我的名字是什么|what is my name",
    "birthday": r"我(?:的)?生日是?(?:哪天|几月几号|什么时候)|when is my birthday",
    "salary": r"我(?:现在|目前)?的(?:薪水|工资|薪资)是?多少|what is my (?:current )?salary",
    "weight": r"我(?:现在|目前)?(?:体重多少|有多重)|how much do i weigh",
    "cat_name": r"我的(?:小猫|猫咪|猫)叫什么(?:名字)?|what is my cat's name",
    "dog_name": r"我的(?:小狗|狗狗|狗)叫什么(?:名字)?|what is my dog's name",
}
_BROAD = re.compile(
    r"\b(?:before|after|previous|changed?|difference|both|and|or|between|which|compared?|"
    r"first|last|each|all|total|sum|every|since|different|earlier|later|ago|"
    r"recommend|suggest|advice|tips|why|how (?:much|many|long|often))\b"
    r"|对比|比较|以前|之前|之后|曾经|一共|分别|先后|变化|每次|推荐|建议|为什么|几个|哪些|[和与及]", re.I)


def direct_slot(question):
    q = question.casefold().strip(" \t\n。？?!！.吗呢").replace("what's ", "what is ")
    return next((slot for slot, pattern in _SLOTS.items() if re.fullmatch(pattern, q)), None)


def prefer_direct_excerpt(fact, excerpt, question):
    """Don't let a padding fact displace a direct match in opt-in dialogue search."""
    terms = _anchors(question)
    return bool(terms and not _matches(fact, terms) and _matches(excerpt, terms))


def _personal(card, slot):
    return (card.subject == "user" and card.scope == "personal" and card.value
            and canonical_predicate(card.predicate) == slot and not card.forgotten
            and not card.corrected_by and card.assertion_type != "assistant_statement")


def route_cards(cards, question, info):
    """Choose a channel only with explicit intent. Never introduce a new card."""
    if not cards or any(c.kind == "source_excerpt" for c in cards):
        return cards, "mixed"
    if getattr(cards[0], "working", False):
        return cards, "working"
    if slot := direct_slot(question):
        exact = [c for c in cards if _personal(c, slot)]
        if any(c.assertion_type == "fact" and not c.condition and c.card_status == "active" for c in exact):
            return exact, "profile"
    # For explicit assistant recall, send relevant statements first, with
    # contextual user facts still available. Requests for *new* advice differ.
    if _ASSISTANT_RECALL.search(question):
        anchors = _anchors(question)
        selected = {c.id for c in cards[:8] if c.assertion_type == "assistant_statement"
                    and _matches(c, anchors)}
        if selected:
            return sorted(cards, key=lambda c: c.id not in selected), "assistant"
    if info.get("include_future") or info.get("include_past") or info["qtype"] == "temporal_reasoning":
        return cards, "timeline"
    if info["qtype"] == "multi_session" or _BROAD.search(question):
        return cards, "aggregate"
    if info["qtype"] == "single_session_preference":
        return cards, "preference"
    return cards, "mixed" if info["qtype"] == "knowledge_update" else "lookup"


def plan_evidence(cards, question, info, limit):
    """Use a soft target for simple lookups. Do not cut facts to meet it.

    Preserve all matching slots, same-turn evidence and topic hits. When
    evidence is weak, aggregated, time-sensitive or quoted keep the full limit.
    The normal renderer still enforces the configured hard token ceiling.
    """
    ordered, channel = route_cards(cards, question, info)
    target = limit
    if channel == "lookup" and len(ordered) > 6 and limit > 512:
        anchors = _anchors(question)
        direct = [c for c in ordered if _matches(c, anchors)]
        if direct and len(_matches(ordered[0], anchors)) >= 2:
            target = 512
            slots = {(c.scope, c.subject, canonical_predicate(c.predicate)) for c in direct if c.predicate}
            turns = {(c.session_id, c.turn_start) for c in direct if c.session_id}
            retained = []
            cost = 0
            for rank, c in enumerate(ordered):
                if (rank < 6 or cost < target or memory_type(c) == "unclassified"
                        or (c.scope, c.subject, canonical_predicate(c.predicate)) in slots
                        or (c.session_id, c.turn_start) in turns or _matches(c, anchors)):
                    retained.append(c)
                    cost += estimate_tokens(c.content) + 12
            ordered = retained
    return ordered, {"evidence_channel": channel, "evidence_soft_target": target,
                     "evidence_filtered_cards": len(cards) - len(ordered)}
