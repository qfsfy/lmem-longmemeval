"""Audit overlap in an isolated evaluation, independent of questions and scoring.

A match can be a legitimate name, a measurement or a sentence fragment.
The hypothetical deletion here is deliberately destructive. It never edits
product data and never returns source words in the counters.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from lmem.memory.source_copy import _normal, _tokens


def _windows(words, size):
    for i in range(len(words) - size + 1):
        yield words[i : i + size]


def _values(card):
    frame = card.event
    if not frame:
        yield card.value
        return
    yield frame.focus
    for attr in frame.arguments:
        yield attr.value
    if frame.group:
        for option in frame.options:
            if option:
                yield option.name
                for attr in option.fields:
                    yield attr.value
    else:
        yield from (value for value in frame.items if value)


def _fields(card):
    for field in (
        "content",
        "value",
        "subject",
        "predicate",
        "scope",
        "condition",
        "valid_from",
        "valid_to",
        "assertion_type",
        "event_time",
        "time_precision",
    ):
        yield getattr(card, field) or ""
    if card.event:
        for attr in card.event.arguments:
            yield attr.role
        yield from (s for s in card.event.items if s)


def measure_overlap(sessions, cards, window):
    """Return aggregate counts and the original cards surviving a literal-window ablation.

    Check each field, then values in order without labels, then concatenate
    cards having the same primary source turn in their stored order. Never
    bridge two input turns or compare against an unrelated session.
    """
    if type(window) is not int or window < 1:
        raise ValueError("Expected a positive integer window")
    sources = {}
    for session in sessions:
        if session.session_id in sources:
            raise ValueError("Ambiguous source session")
        sources[session.session_id] = {
            part for turn in session.turns for part in _windows(_tokens(_normal(turn.content)), window)
        }
    cards = list(cards)
    if len({card.id for card in cards}) != len(cards):
        raise ValueError("Duplicate card ID")
    counts = {k: Counter() for k in ("all", "assistant", "user")}
    removed = {}
    by_turn = defaultdict(list)
    for card in cards:
        if card.session_id not in sources:
            raise ValueError("Unknown card session")
        pool = sources[card.session_id]
        values = tuple(_values(card))
        fields = dict.fromkeys((*_fields(card), *values))
        if any(w in pool for part in fields for w in _windows(_tokens(_normal(part)), window)):
            removed[card.id] = "direct"
            continue
        joined = _tokens(_normal(" ".join(values)))
        if any(w in pool for w in _windows(joined, window)):
            removed[card.id] = "reassembled"
            continue
        by_turn[card.session_id, card.turn_start].append((card.id, joined))

    for (sid, _), group in by_turn.items():
        # Simultaneous removal is order-independent within a round. Removing
        # one run may create a new seam between previously separated values.
        while len(group) > 1:
            pairs = [(cid, word) for cid, words in group for word in words]
            windows = _windows(tuple(word for _, word in pairs), window)
            hits = {
                cid
                for i, part in enumerate(windows)
                if part in sources[sid]
                for cid, _ in pairs[i : i + window]
            }
            if not hits:
                break
            removed.update(dict.fromkeys(hits, "across_cards"))
            group = [(cid, words) for cid, words in group if cid not in hits]

    for c in cards:
        for name in ("all", "assistant" if c.is_assistant_statement else "user"):
            counts[name]["cards"] += 1
            counts[name][removed.get(c.id, "retained")] += 1
            if c.id in removed:
                counts[name]["removed"] += 1
    kept = [c for c in cards if c.id not in removed]
    counts["all"].update(packets=1, empty=int(not kept))
    return counts, kept
