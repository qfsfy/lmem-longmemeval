"""Shared, language-aware evidence limits for product and evaluation readers."""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, replace

from lmem.memory.input_pipeline import _token_units, estimate_tokens
from lmem.memory.events import requested_items as _requested_items
from lmem.textutils import tokenize

EVIDENCE_VERSION = "bounded-evidence-v3"
DEFAULT_EVIDENCE_TOKENS = 6000
DEFAULT_CARD_TOKENS = 1000


def bounded_text(text: str, budget: int, question: str = "") -> str:
    """Return a labelled contiguous excerpt; the stored card remains untouched."""
    if estimate_tokens(text) <= budget:
        return text
    if budget < 32:
        return ""
    words = [w for w in re.findall(r"[a-zA-Z0-9_]{3,}|[\u3400-\u9fff]{2,}", question)
             if w.lower() not in {"what", "when", "where", "does", "have", "with", "that", "which"}]
    lowered = text.lower()
    positions = [lowered.find(w.lower()) for w in words if w.lower() in lowered]
    anchor = min(positions) if positions else 0
    start = max(0, anchor - budget // 8)
    lo, hi = start, min(len(text), start + budget * 6)
    while lo < hi:
        end = (lo + hi + 1) // 2
        excerpt = ("[excerpt] " if start else "") + text[start:end] + " [excerpt ends]"
        if estimate_tokens(excerpt) <= budget:
            lo = end
        else:
            hi = end - 1
    return (("[excerpt] " if start else "") + text[start:lo] + " [excerpt ends]") if lo > start else ""


@dataclass(frozen=True)
class _Choice:
    item_index: int
    group: int | None
    number: int
    title: str


_TIME_UNIT = re.compile(r"\s*(?:月|周|星期|礼拜|季度|学期|工作日|交易日|小时|钟头|年|节假日)")


def _position_text(text: str) -> str:
    """Normalize read-side typography without broadening the write grammar."""
    from lmem.memory.event_dates import calendar_number

    def compact(match):
        number, unit = match.groups()
        # In 第一个月 the classifier belongs to the time expression.
        if unit == "个" and _TIME_UNIT.match(match.string, match.end()):
            return " "
        if not number:
            return "最后一" + unit
        if len(number) > 3:
            return "第0" + unit
        try:
            n = int(number) if number.isdecimal() else calendar_number(number)
        except ValueError:
            n = 0
        return f"第{n}{unit}"

    return re.sub(r"(?:第\s*([\d一二三四五六七八九十]+)|最后\s*一)\s*([项条个种款])",
                  compact, unicodedata.normalize("NFKC", text))


def _original_positions(card, question) -> tuple[_Choice, ...] | None:
    """Resolve only indexed options. A missing target cannot be substituted."""
    frame = card.event
    if (not question or not frame or not (frame.layout or frame.group)
            or not card.is_assistant_statement):
        return ()
    question = _position_text(question)
    if not _requested_items(question, 1):
        return ()
    from lmem.memory.fact_context import referenced_group

    if not card.value or card.content.count(card.value) != 1 or frame.render() != card.value:
        return None
    group = referenced_group(question, reject_unknown=True)
    if frame.group:
        # Independently extracted sections already have one slot per option.
        g, total = frame.group
        if group is not None and group != g:
            return None
        options = frame.options
        targets = []
        for n in sorted(_requested_items(question, len(options))):
            if not 1 <= n <= len(options) or options[n - 1] is None:
                return None
            targets.append(_Choice(n - 1, g if total > 1 else None, n, options[n - 1].name))
        return tuple(targets)
    if group is not None and (len(frame.layout) == 1 or not 1 <= group <= len(frame.layout)):
        return None
    # Without a group number do not silently choose a group by summary
    # order. The last position may differ between sections.
    targets = []
    for g, row in enumerate(frame.layout, 1):
        if group is not None and g != group:
            continue
        for n in sorted(_requested_items(question, len(row))):
            if not 1 <= n <= len(row) or row[n - 1] is None:
                return None
            index, start, end = row[n - 1]
            title = frame.items[index][start:end]
            targets.append(_Choice(index, g if len(frame.layout) > 1 else None, n, title))
    return tuple(targets)


def option_hint(card, question: str) -> str:
    """Label only requested titles still present in the evidence view."""
    positions = _original_positions(card, question)
    if not positions:
        return ""
    hints = []
    for target in positions:
        group = f"group {target.group} " if target.group else ""
        title = json.dumps(target.title, ensure_ascii=False)
        hints.append(f"[original {group}option {target.number}={title}] ")
    return "".join(hints)


def _fit_event(card, limit: int, question: str, targets: tuple[_Choice, ...], *, measure):
    """Keep a complete event or shorten an ordered reply by whole entries.

    Preserve the original list positions, topic, speaker, date and qualifiers.
    A partial reply has the same visible fields in the prompt and brief.
    """
    units = measure(card.content)
    if units <= limit:
        return replace(card)
    frame = card.event
    if (not frame.items or not card.is_assistant_statement or not card.value
            or card.content.count(card.value) != 1 or frame.render() != card.value):
        return None
    left, _, right = card.content.partition(card.value)
    terms = {s for s in tokenize(question) if len(s) > 1}
    # A single summary item can contain several requested names. Protect
    # the whole item including prices, conditions and times. Never fill its
    # place with another option if the requested item cannot fit.
    required = {target.item_index for target in targets}
    positions = set() if frame.layout or frame.group else _requested_items(question, len(frame.items))
    # Both character counts and unrounded token units are additive.
    omitted = measure(frame.omission_marker)
    candidates = []
    for i, item in enumerate(frame.items):
        if i not in required and item and (saving := measure(item) - omitted) > 0:
            overlap = len(terms.intersection(tokenize(item)))
            candidates.append((i + 1 in positions, overlap, -i, saving))
    shown = list(frame.items)
    for _, _, offset, saving in sorted(candidates):
        shown[-offset] = None
        units -= saving
        if units <= limit:
            break
    if units > limit or not any(shown):
        return None
    view = frame.with_items(shown)
    value = view.render()
    return replace(card, event=view, value=value, content=left + value + right)


def host_fact(card, question: str, limit: int = 400) -> str:
    """Respect the host's character cap without cutting an event in half."""
    if not card.event:
        return card.content[:limit]
    targets = _original_positions(card, question)
    if targets is None:
        return ""
    hint = option_hint(card, question)
    view = _fit_event(card, limit - len(hint), question, targets, measure=len)
    return hint + view.content if view else ""


def budget_evidence(cards, question: str = "", *, max_tokens: int = DEFAULT_EVIDENCE_TOKENS,
                    per_card_tokens: int = DEFAULT_CARD_TOKENS, mark_superseded: bool = False):
    """Budget actual rendered evidence lines, retaining order and stable card IDs."""
    from systems.prompts import evidence_line
    selected, used_units, clipped = [], 0, 0
    for card in cards:
        remaining = max_tokens - (used_units + 5) // 6
        if remaining <= 0:
            break
        cite = len(selected) + 1
        start = used_units + (1 if selected else 0)  # One unit for the separating newline.
        limit = min(per_card_tokens, remaining - 48)
        targets = _original_positions(card, question)
        if targets is None:
            continue
        if targets:
            # The visible names remain fixed during clipping. Charge their
            # actual rendered cost, including citation numbers and dates.
            line = evidence_line(card, cite, mark_superseded, question=question)
            overhead = _token_units(line) - _token_units(card.content)
            room = max_tokens * 6 - start - overhead
            candidate = _fit_event(card, min(per_card_tokens * 6, room), question, targets, measure=_token_units)
        elif remaining < 64:
            continue
        elif card.event:
            candidate = _fit_event(card, limit * 6, question, targets, measure=_token_units)
        else:
            content = bounded_text(card.content, limit, question)
            candidate = replace(card, content=content) if content else None
        if not candidate or (card.kind == "source_excerpt" and candidate.content != card.content):
            continue
        cost = start + _token_units(evidence_line(candidate, cite, mark_superseded, question=question))
        if cost > max_tokens * 6:
            continue
        clipped += candidate.content != card.content
        selected.append(candidate)
        used_units = cost
    return selected, {"evidence_budget_tokens": max_tokens, "evidence_estimated_tokens": (used_units + 5) // 6,
                      "evidence_clipped_cards": clipped, "evidence_omitted_cards": len(cards) - len(selected),
                      "evidence_budget_version": EVIDENCE_VERSION}


def split_note(text: str, *, max_tokens: int = 360, max_words: int = 45):
    """Keep full note text in bounded chunks, including single-line CJK messages."""
    result, start = [], 0
    while start < len(text):
        lo, hi = start + 1, min(len(text), start + max_tokens * 6)
        best = start
        while lo <= hi:
            end = (lo + hi) // 2
            candidate = text[start:end]
            if estimate_tokens(candidate) <= max_tokens and len(candidate.split()) <= max_words:
                best, lo = end, end + 1
            else:
                hi = end - 1
        if best == start:
            raise ValueError("note budget cannot hold one character")
        if best < len(text):
            breaks = [text.rfind(mark, start + (best-start)//2, best) for mark in ("\n", "。", "！", "？", " ")]
            boundary = max(breaks)
            if boundary >= start:
                best = boundary + 1
        result.append(text[start:best])
        start = best
    return result
