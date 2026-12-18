"""Read-time memory types based on provenance and existing card metadata."""

from __future__ import annotations

import json
import re

from ..textutils import tokenize
from .dialogue_ranking import _NUMBER, _PERSONAL, _QUANTITY
from .facts import direct_fact_hit
from .schema import UPDATE_PREDICATES, MemoryCard, canonical_predicate

_WORKING_REFERENCE = re.compile(
    r"\b(?:just now|(?:i|we|you) just (?:discuss(?:ed)?|say|said|mention(?:ed)?|choose|chose|"
    r"pick(?:ed)?|decided?|agreed?|set)|"
    r"(?:i|we|you) (?:mention(?:ed)?|discuss(?:ed)?|say|said|talk(?:ed)? about) "
    r"(?:a moment ago|earlier(?=\s*(?:[.!?,;]|$))|above|in this (?:conversation|chat))|"
    r"(?:that|those)\b[^.!?]{0,42}\bagain|(?:the|that) (?:one|option) (?:above|we just))\b"
    r"|刚才|刚刚|方才|(?:前面|上面|上文)(?:那个|提到的|选的|说的)|(?:这轮|本轮)(?:对话|讨论)"
    r"|上一(?:句|条消息|轮对话)",
    re.I,
)
_EPISODIC_QUERY = re.compile(
    r"\b(?:what (?:did|happened)|where (?:did|was|were)|who did|how did|when did|"
    r"which .{1,45} did|did (?:i|we|you)|you (?:recommended|suggested|told me|mentioned))\b"
    r"|发生了什么|(?:哪次|那次|上次|当时|之前|什么时候|哪天|哪年).{0,12}"
    r"(?:做|去过|去了|到访|买|购入|领养|说|推荐|建议|提到)",
    re.I,
)
_STATES = frozenset(UPDATE_PREDICATES) | {
    "name", "birthday", "birth_date", "likes", "dislikes", "works_at", "owns", "cat_name", "dog_name",
}
_EVENTS = {"visited", "traveled_to", "travelled_to", "bought", "purchased", "attended", "moved_to",
           "adopted", "decision", "started", "finished", "completed", "watched"}
_STOP = frozenset("""
    about again all am an and are as at be before by can could did do does for from had has have
    he her him his how if in is it its just last like love many me mention most my now of on or
    our prefer said say she so than that the their them then these they this to us was we were
    what when where which who why will with would you your favorite favourite currently recently
    different much time number list total long days ago day year month week first new several often
    various want tell told remind remember previous earlier past conversation chat
""".split())
_ASSISTANT_RECALL = re.compile(
    r"\byou (?:mentioned|suggested|gave|provided|told|said|recommended|listed|shared)\b"
    r"|\b(?:did|have) you (?:ever |previously )?(?:mention|suggest|give|provide|tell|say|recommend|list|share)\b"
    r"|你(?:曾经|当时|上次|之前|刚才|给我|向我)?(?:推荐|建议|说|提到|告诉|列出|提供)", re.I)
_ZH_GENERIC = re.compile(r"现在|目前|之前|过去|那次|上次|最近|当时|什么时候|什么|哪[里个些]|喜欢|偏好|请问|[我你的了吗呢]")
_SLOT_TERMS = {
    "lives_in": re.compile(r"住在|住哪|居住地|住所|\b(?:where|city|town)\b.{0,36}\b(?:live|reside)\b", re.I),
    "job": re.compile(r"工作|职业|\b(?:job|occupation)\b", re.I),
    "salary": re.compile(r"工资|薪水|薪资"),
    "birthday": re.compile(r"生日"),
    "weight": re.compile(r"体重"),
    "visited": re.compile(r"去过|去了|到访"),
    "bought": re.compile(r"买了|买过|购入"),
    "adopted": re.compile(r"领养"),
    "recommendation": re.compile(r"推荐|建议"),
}


def refers_to_working_memory(question: str) -> bool:
    return bool(_WORKING_REFERENCE.search(question))


_BROADER_CONTEXT = re.compile(
    r"\b(?:compar\w*|versus|vs|both|all|every|across|between|other|previous|before|"
    r"history|different|and|also|those|these|how many|last (?:week|month|year))\b"
    r"|对比|比较|区别|差异|以往|以前|之前|上次|另[一外]|其他|所有|全部|汇总|分别|哪些|几个|多少次|合计|总共|以及|[和与及]",
    re.I,
)


def focus_working_answer(cards: list[MemoryCard], question: str) -> list[MemoryCard]:
    """A narrow reference points to the current conversation, even if another
    conversation happens to share the same terms. Leave search and comparisons broad.
    """
    if _BROADER_CONTEXT.search(question):
        return cards
    return [card for card in cards if getattr(card, "working", False)] or cards


def memory_type(card: MemoryCard) -> str:
    if getattr(card, "working", False):
        return "working"
    if card.kind == "source_excerpt":
        return "episodic"
    if card.kind in {"event", "summary"} or card.assertion_type in {"plan", "assistant_statement"}:
        return "episodic"
    if card.atom_kind == "event":
        return "episodic"
    if card.kind == "profile" or card.atom_kind in {"profile", "preference", "opinion"}:
        return "semantic"
    # Older stores did not persist the extractor subtype. A missing date
    # doesn't turn an explicit visit into a permanent attribute.
    predicate = canonical_predicate(card.predicate)
    if predicate in _EVENTS or (card.event_time and predicate not in _STATES):
        return "episodic"
    if card.predicate and card.value and card.assertion_type in {"fact", "opinion", "negated", "conditional"}:
        return "semantic"
    return "unclassified"


class _WorkingFact(MemoryCard):
    """Read-only classification for this retrieval, preserved by evidence truncation."""

    working = True


def prioritize_recent_facts(store, cards, question, conversation_id, cutoff):
    """Resolve follow-ups using current revision IDs and offsets, never message text.

    Work only with already retrieved, visible cards. No persistent label or
    change to the card's long-term identity is made.
    """
    if not cards or not conversation_id:
        return cards
    recent = {}
    with store.read_snapshot():
        revisions = store.conn.execute(
            "SELECT r.message_ids FROM source_heads h JOIN source_revisions r USING(revision_id)"
            " WHERE r.conversation_id=? AND r.date<=? ORDER BY r.date DESC,r.rowid DESC LIMIT 6",
            (conversation_id, cutoff))
        mids = [mid for row in revisions for mid in reversed(json.loads(row[0])[-6:])][:6]
        for rank, mid in enumerate(mids):
            for (cid,) in store.conn.execute(
                    "SELECT e.card_id FROM source_spans s JOIN memory_evidence e USING(source_id)"
                    " WHERE s.message_id=? AND NOT EXISTS"
                    " (SELECT 1 FROM source_forget_barriers b WHERE b.message_id=s.message_id)", (mid,)):
                recent.setdefault(cid, rank)
    eligible = [c for c in cards if c.id in recent and not c.forgotten
                and direct_fact_hit(question, [c])]
    picked = sorted(eligible, key=lambda c: recent[c.id])[:2]
    if not picked:
        return cards
    working = [_WorkingFact.from_row(card.to_row()) for card in picked]
    ids = {c.id for c in picked}
    return working + [c for c in cards if c.id not in ids]


def _preferred_type(question: str, info: dict) -> str | None:
    # Aggregation and time arithmetic alone don't identify a useful evidence type.
    event_query = _EPISODIC_QUERY.search(question)
    if info["qtype"] in {"knowledge_update", "single_session_preference"}:
        if event_query or info["include_past"] or info["include_future"]:
            return None
        return "semantic"
    if event_query:
        return "episodic"
    return None


def _anchors(question: str) -> set[str]:
    terms = {t for part in _ZH_GENERIC.split(question) for t in tokenize(part)
             if (len(t) > 1 or t.isdigit()) and t not in _STOP}
    terms.update(slot for slot, pattern in _SLOT_TERMS.items() if pattern.search(question))
    return terms


def _matches(card: MemoryCard, anchors: set[str]) -> set[str]:
    # Dates and assertion qualifiers printed next to a claim are not topics.
    text = f"{card.predicate} {card.value}" if card.value else card.content
    terms = set(tokenize(text))
    terms.add(canonical_predicate(card.predicate))
    return terms & anchors


def _rank_head(ordered, question, info, anchors, speaker):
    """Rank a bounded head. Keep unknown and working cards at their assigned positions."""
    quantity = _QUANTITY.search(question)
    slots = [i for i, card in enumerate(ordered[:8]) if memory_type(card) in {"semantic", "episodic"}]

    def score(pos):
        card = ordered[pos]
        role = "assistant" if card.is_assistant_statement else (
            "user" if card.subject == "assistant" else card.subject)
        # An assistant's advice is a different kind of evidence from a user's own report.
        if speaker and role in {"user", "assistant"} and speaker != role:
            return pos + 2
        matched = _matches(card, anchors)
        if not matched:
            return pos
        # Each distinct topic can offset two positions. A number only helps a
        # matching quantity question. Plans are weak support for completed events.
        priority = pos - 2 * min(5, len(matched))
        if quantity and _NUMBER.search(card.value or card.content):
            priority -= 1.5
        if card.assertion_type == "plan" and not info["include_future"]:
            priority += 2
        return priority

    order = sorted(slots, key=score)
    ranked = ordered.copy()
    for pos, source in zip(slots, order):
        ranked[pos] = ordered[source]
    return ranked


def rank_memory_types(cards: list[MemoryCard], question: str, query_info: dict) -> list[MemoryCard]:
    """Separate provenance and topic relevance from the semantic/episodic tie-break."""
    ordered = sorted(cards, key=lambda c: memory_type(c) != "working")
    if len(ordered) < 2 or getattr(ordered[0], "working", False) or not (anchors := _anchors(question)):
        return ordered
    speaker = "assistant" if _ASSISTANT_RECALL.search(question) else (
        "user" if _PERSONAL.search(question) else None)
    preferred = "episodic" if speaker == "assistant" else _preferred_type(question, query_info)
    if not speaker and not preferred and query_info["qtype"] == "single_session_user":
        return ordered
    ordered = _rank_head(ordered, question, query_info, anchors, speaker)
    if not preferred:
        return ordered

    # Only one type tie-break. Never displace a distinct topical match.
    other = "episodic" if preferred == "semantic" else "semantic"
    for i in range(1, min(4, len(ordered))):
        previous, candidate = ordered[i - 1:i + 1]
        if memory_type(candidate) != preferred or memory_type(previous) != other:
            continue
        if candidate.assertion_type == "plan" and not query_info["include_future"]:
            continue
        if candidate.assertion_type == "assistant_statement" and speaker == "user":
            continue
        matched = _matches(candidate, anchors)
        if matched and matched.issuperset(_matches(previous, anchors)):
            ordered[i - 1], ordered[i] = candidate, previous
            break
    return ordered
