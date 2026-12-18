"""Shared, language-aware evidence limits for product and evaluation readers."""
from __future__ import annotations

import re
from dataclasses import replace

from lmem.memory.input_pipeline import _token_units, estimate_tokens
from lmem.textutils import tokenize

EVIDENCE_VERSION = "bounded-evidence-v2"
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


_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh",
             "eighth", "ninth", "tenth")
_POSITION = re.compile(
    r"\b(" + "|".join(_ORDINALS) + r"|last|\d{1,3}(?:st|nd|rd|th))\s+"
    r"(?:option|item|entry|one|choice|suggestion|recommendation|alternative)\b"
    r"|(?:第([一二三四五六七八九十]|\d{1,3})|最后一)[项条个种款]", re.I)


def _requested_items(question: str, count: int) -> set[int]:
    """Only use ordinals that explicitly refer to a list entry."""
    wanted = set()
    for match in _POSITION.finditer(question.casefold()):
        en, zh = match.groups()
        if en in _ORDINALS:
            wanted.add(1 + _ORDINALS.index(en))
        elif zh and not zh.isdecimal():
            wanted.add(1 + "一二三四五六七八九十".index(zh))
        elif zh or (en and en[0].isdigit()):
            wanted.add(int(zh or en[:-2]))
        else:
            wanted.add(count)
    return wanted


def _fit_event(card, budget: int, question: str):
    """Keep a complete event or shorten an ordered reply by whole entries.

    Preserve the original list positions, topic, speaker, date and qualifiers.
    A partial reply has the same visible fields in the prompt and brief.
    """
    if estimate_tokens(card.content) <= budget:
        return replace(card)
    frame = card.event
    if (not frame.items or not card.is_assistant_statement or not card.value
            or card.content.count(card.value) != 1 or frame.render() != card.value):
        return None
    left, _, right = card.content.partition(card.value)
    terms = {s for s in tokenize(question) if len(s) > 1}
    positions = _requested_items(question, len(frame.items))
    # Remove low-overlap entries from the end first. Cost is additive at the
    # unit level, before estimate_tokens rounds up to whole tokens.
    omitted = _token_units(frame.omission_marker)
    units = _token_units(card.content)
    candidates = []
    for i, item in enumerate(frame.items):
        if item and (saving := _token_units(item) - omitted) > 0:
            overlap = len(terms.intersection(tokenize(item)))
            candidates.append((i + 1 in positions, overlap, -i, saving))
    shown = list(frame.items)
    for _, _, offset, saving in sorted(candidates):
        shown[-offset] = None
        units -= saving
        if units <= budget * 6:
            break
    if units > budget * 6 or not any(shown):
        return None
    view = replace(frame, items=tuple(shown))
    value = view.render()
    return replace(card, event=view, value=value, content=left + value + right)


def budget_evidence(cards, question: str = "", *, max_tokens: int = DEFAULT_EVIDENCE_TOKENS,
                    per_card_tokens: int = DEFAULT_CARD_TOKENS):
    """Budget actual rendered evidence lines, retaining order and stable card IDs."""
    from systems.prompts import evidence_lines
    selected, used, clipped = [], 0, 0
    for card in cards:
        remaining = max_tokens - used
        if remaining < 64:
            break
        limit = min(per_card_tokens, remaining - 48)
        if card.event:
            candidate = _fit_event(card, limit, question)
        else:
            content = bounded_text(card.content, limit, question)
            candidate = replace(card, content=content) if content else None
        if not candidate or (card.kind == "source_excerpt" and candidate.content != card.content):
            continue
        trial = [*selected, candidate]
        cost = estimate_tokens("\n".join(evidence_lines(trial)))
        if cost > max_tokens:
            continue
        clipped += candidate.content != card.content
        selected, used = trial, cost
    return selected, {"evidence_budget_tokens": max_tokens, "evidence_estimated_tokens": used,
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
