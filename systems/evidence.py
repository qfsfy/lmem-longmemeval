"""Shared, language-aware evidence limits for product and evaluation readers."""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, replace

from lmem.memory import chinese_choice
from lmem.memory.input_pipeline import _token_units, estimate_tokens
from lmem.memory.events import _ORDINALS, requested_items as _requested_items
from lmem.textutils import tokenize

EVIDENCE_VERSION = "bounded-evidence-v6"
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


_TIME_UNIT = re.compile(r"\s*(?:(?:自然|工作|交易)\s*[年月周日]|[年月周]|星期|礼拜|季度|学期|小时|钟头|节假日)")
_NUMBER = r"[\d一二三四五六七八九十]+"
_ZH_ORDINAL = rf"(?:第\s*{_NUMBER}|最后\s*一)"
_ZH_POSITIONS = re.compile(
    rf"({_ZH_ORDINAL}(?:\s*(?:或者|[和或与及、,/])\s*(?:{_ZH_ORDINAL}|{_NUMBER}))*)\s*([{chinese_choice.UNITS}组組])")
_EN_ORDINAL = r"\b(?:" + "|".join(_ORDINALS) + r"|last|\d{1,3}(?:st|nd|rd|th))\b"
_EN_SERIES = re.compile(
    rf"({_EN_ORDINAL}(?:\s*(?:(?:,\s*)?(?:and|or)\b|[,&/])\s*(?:the\s+)?{_EN_ORDINAL})+)\s+(\w+)", re.I)


def _position_text(text: str) -> str:
    """Normalize read-side typography without broadening the write grammar."""
    from lmem.memory.event_dates import calendar_number

    def ordinal(number):
        if number.startswith("最后"):
            return "最后一"
        if len(number) > 3:
            return "第0"
        try:
            n = int(number) if number.isdecimal() else calendar_number(number)
        except ValueError:
            n = 0
        return f"第{n}"

    # Expand a shared classifier before resolving positions. Several options
    # can be protected together, but several groups do not identify one list.
    def chinese(match):
        words, unit = match.groups()
        if unit == "个" and _TIME_UNIT.match(match.string, match.end()):
            return " "
        numbers = re.findall(r"最后\s*一|" + _NUMBER, words)
        if unit in "组組":
            return "第0组" if len(numbers) > 1 else match[0]
        return " ".join(ordinal(number) + unit for number in numbers)

    def english(match):
        words, noun = match.groups()
        noun = "entry" if noun.casefold() == "entries" else noun.casefold().removesuffix("s")
        if noun in {"group", "section"}:
            return "group 0"
        if not _requested_items("first " + noun, 1):
            return match[0]
        return " ".join(word + " option" for word in re.findall(_EN_ORDINAL, words, re.I))

    text = _ZH_POSITIONS.sub(chinese, unicodedata.normalize("NFKC", text))
    return _EN_SERIES.sub(english, text)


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
        names = tuple(o.name if o else None for o in options)
        positions = _requested_items(question, len(options), topic=(frame.focus, names))
        if not positions:
            return ()
        targets = []
        for n in sorted(positions):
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
        positions = _requested_items(question, len(row), topic=(frame.focus, frame.section_labels[g - 1]))
        if not positions:
            return ()
        for n in sorted(positions):
            if not 1 <= n <= len(row) or row[n - 1] is None:
                return None
            index, start, end = row[n - 1]
            title = frame.items[index][start:end]
            targets.append(_Choice(index, g if len(frame.layout) > 1 else None, n, title))
    return tuple(targets)


_RECENT_LIST = re.compile(r"\byou just (?:recommended|suggested|listed|gave)\b", re.I)
_CROSS_REPLY = re.compile(
    r"\b(?:both|two|earlier|previous|older|other|last)\s+(?:lists?|replies|responses?|turns?)\b"
    r"|上次|上(?:一)?(?:轮|份|个)清单|两(?:份|次|个)清单|之前的(?:清单|列表|回答)", re.I)
_COMPARE = re.compile(r"\b(?:compar\w*|versus|vs|differ\w*|between|both)\b|对比|比较|区别|差异|分别", re.I)


def numbered_reference(question, *, host=False, scoped_history=False):
    """Only explicit list references need the pre-ranking visibility set."""
    from lmem.memory.memory_types import refers_to_working_memory

    recent = refers_to_working_memory(question) or bool(_RECENT_LIST.search(question))
    compare = bool(_CROSS_REPLY.search(question) and _COMPARE.search(question))
    if (recent or compare or host or scoped_history) and _requested_items(_position_text(question), 1):
        return "compare" if compare else "recent" if recent else "lookup"
    return ""


def bind_numbered_replies(store, cards, question, conversation_id, cutoff, reference, visible_ids):
    """Restrict a recent reference before a gap or the budget can hide its source."""
    from lmem.memory.fact_context import select_reply_cards
    from lmem.memory.timebase import today_iso

    if not reference:
        return cards, False
    compare = reference == "compare"
    lists = [c for c in cards if c.is_assistant_statement and c.event and c.event.items]
    if not any(c.event.layout or c.event.group for c in lists):
        return cards, False
    folded = question.casefold()
    named = [c for c in lists if c.event.focus.casefold() in folded]
    candidates = named or lists
    selected = select_reply_cards(store, candidates, conversation_id, cutoff or today_iso(), visible_ids,
                                  compare=compare, recent=reference == "recent")
    if compare and len({c.event.focus.casefold() for c in selected}) != 1:
        return [], True
    turns = {(c.session_id, c.turn_start) for c in selected}
    # Only an already permitted excerpt of the same reply may add detail.
    ids = {c.id for c in selected}
    return [c for c in cards if c.id in ids or (
        c.kind == "source_excerpt" and (c.session_id, c.turn_start) in turns)], compare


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
    from systems.prompts import chinese_question, evidence_line, turn_tags
    ordered = chinese_question(question)
    tag_units = 0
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
        # Including a second turn can add a label retroactively. Charge the
        # change for the whole visible packet, including multi-digit ranks.
        new_tags = _token_units("".join(turn_tags([*selected, card]))) if ordered else 0
        start += new_tags - tag_units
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
        tag_units = new_tags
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
