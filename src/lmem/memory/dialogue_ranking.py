"""Select verbatim dialogue windows using provenance, local turn context and coverage."""
from __future__ import annotations

import re
from collections import Counter, defaultdict

_PERSONAL = re.compile(r"\b(i|my|mine|me|we|our)\b|我|我们", re.I)
_ASSISTANT = re.compile(r"\b(you|your)\b.{0,40}\b(suggest|recommend|tell|told|give|gave|list|mention|say|said|advise|provid)|\b(suggested|recommended|provided|listed)\s+(?:by\s+you|to\s+me)|你.{0,12}(?:建议|推荐|说|提到|列出|告诉|提供)|你的(?:建议|推荐)", re.I)
_AGGREGATE = re.compile(r"\b(total|altogether|across|combined|both|each|compare|between|different|changes?|history|before|after|first|last)\b|\bhow (?:many|long|much)\b|总共|一共|分别|之间|多久|变化", re.I)
_QUANTITY = re.compile(r"\bhow (many|much|long|far|often)\b|\b(total|number|amount|cost|paid|spent|duration|price|age|year)\b|多少|多久|多远|几次|总共", re.I)
_NUMBER = re.compile(r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|half|dozen|hundred|thousand)\b|[一二三四五六七八九十百千万]+[个年月日次元]", re.I)


def rank_dialogue(query, windows, lexical, ranked, *, hybrid=False, role_weight=1.4,
                  context_weight=.60, spread=.50, numbers=.22):
    """Return source IDs only; neighboring text never replaces the selected quotation."""
    if not ranked or not lexical and not hybrid:
        return ranked
    highest = max((s for _, s in lexical), default=1.) or 1.
    direct = {key: score / highest for key, score in lexical}
    if hybrid:
        for rank, key in enumerate(ranked):
            direct[key] = .5 * direct.get(key, 0) + .5 * (16 / (16 + rank))
    turn_best = defaultdict(float)
    for key, relevance in direct.items():
        _, sid, _, turn, _, rev, *_ = windows[key]
        handle = (sid, rev, turn)
        turn_best[handle] = max(turn_best[handle], relevance)
    prefer = "assistant" if _ASSISTANT.search(query) else "user"
    role_boost = role_weight if prefer == "assistant" or _PERSONAL.search(query) else .45 * role_weight
    numeric = bool(_QUANTITY.search(query))
    best = {}
    for key, (mid, sid, _, turn, role, rev, start, end, quote) in windows.items():
        own = direct.get(key, 0.)
        adjacent = max(turn_best.get((sid, rev, turn - 1), 0), turn_best.get((sid, rev, turn + 1), 0))
        inherited = context_weight * adjacent
        # Discount unanchored long text carried by a neighbor, especially distant chunks.
        if start:
            inherited *= .65
        relevance = max(own, inherited) + .18 * min(own, inherited)
        if not relevance:
            continue
        if role == prefer:
            relevance *= 1 + role_boost
        if numeric and _NUMBER.search(quote):
            relevance *= 1 + numbers
        if mid not in best or relevance > best[mid][0]:
            best[mid] = (relevance, key, sid, turn)
    remaining = sorted(best.values(), key=lambda x: -x[0])
    # Re-order only the bounded candidate head. Keep the tail for revision rechecks.
    head, tail = remaining[:64], remaining[64:]
    penalty = spread if _AGGREGATE.search(query) else spread * .35
    session_counts = Counter()
    selected = []
    while head and len(selected) < 16:
        pos = max(range(len(head)), key=lambda i: head[i][0] / (1 + penalty * session_counts[head[i][2]]))
        _, key, sid, _ = head.pop(pos)
        selected.append(key)
        session_counts[sid] += 1
    return selected + [key for _, key, _, _ in head + tail]
