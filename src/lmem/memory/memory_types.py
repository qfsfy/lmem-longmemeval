"""Read-time memory types based on provenance and existing card metadata."""

from __future__ import annotations

import re

from .schema import UPDATE_PREDICATES, MemoryCard, canonical_predicate

_WORKING_REFERENCE = re.compile(
    r"\b(?:just now|(?:i|we|you) just (?:discussed|said|mentioned|chose|picked|decided|agreed|set)|"
    r"(?:that|those)\b[^.!?]{0,42}\bagain|(?:the|that) (?:one|option) (?:above|we just))\b"
    r"|刚才|刚刚|方才|前面(?:那个|提到的|选的|说的)|上面(?:那个|提到的|选的|说的)|这轮(?:对话|讨论)",
    re.I,
)
_EPISODIC_QUERY = re.compile(
    r"\b(?:what (?:did|happened)|where (?:did|was|were)|who did|how did|when did|"
    r"which .{1,45} did|did (?:i|we|you)|you (?:recommended|suggested|told me|mentioned))\b"
    r"|发生了什么|(?:哪次|那次|上次|当时|之前).{0,12}(?:做|去了|说|推荐|建议|提到)",
    re.I,
)
_STATES = frozenset(UPDATE_PREDICATES) | {"name", "birthday", "birth_date", "likes"}


def refers_to_working_memory(question: str) -> bool:
    return bool(_WORKING_REFERENCE.search(question))


def memory_type(card: MemoryCard) -> str:
    if card.kind == "source_excerpt":
        return "working" if getattr(card, "working", False) else "episodic"
    if card.kind in {"event", "summary"} or card.assertion_type in {"plan", "assistant_statement"}:
        return "episodic"
    if card.kind == "profile":
        return "semantic"
    if card.event_time and canonical_predicate(card.predicate) not in _STATES:
        return "episodic"
    if card.predicate and card.value and card.assertion_type in {"fact", "opinion", "negated", "conditional"}:
        return "semantic"
    return "unclassified"


def rank_memory_types(cards: list[MemoryCard], question: str, query_info: dict) -> list[MemoryCard]:
    """Prefer the matching type within the existing ranking and token budget."""
    qtype = query_info["qtype"]
    if qtype in {"knowledge_update", "single_session_preference"}:
        preferred = "semantic"
    elif (qtype in {"temporal_reasoning", "multi_session"} or query_info["include_past"]
          or query_info["include_future"] or _EPISODIC_QUERY.search(question)):
        preferred = "episodic"
    else:
        preferred = None

    def priority(entry):
        rank, card = entry
        kind = memory_type(card)
        if kind == "working":
            return 0, rank
        # The offset gives the preferred type a small advantage at the head.
        return 1, (rank + 4) * (0.72 if kind == preferred else 1)

    return [card for _, card in sorted(enumerate(cards), key=priority)]
