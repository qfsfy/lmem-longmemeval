"""Shared, language-aware evidence limits for product and evaluation readers."""
from __future__ import annotations

import re
from dataclasses import replace

from lmem.memory.input_pipeline import estimate_tokens

EVIDENCE_VERSION = "bounded-evidence-v1"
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


def budget_evidence(cards, question: str = "", *, max_tokens: int = DEFAULT_EVIDENCE_TOKENS,
                    per_card_tokens: int = DEFAULT_CARD_TOKENS):
    """Budget actual rendered evidence lines, retaining order and stable card IDs."""
    from systems.prompts import evidence_lines
    selected, used, clipped = [], 0, 0
    for card in cards:
        remaining = max_tokens - used
        if remaining < 64:
            break
        content = bounded_text(card.content, min(per_card_tokens, remaining - 48), question)
        if not content or (card.kind == "source_excerpt" and content != card.content):
            continue
        candidate = replace(card, content=content)
        trial = [*selected, candidate]
        cost = estimate_tokens("\n".join(evidence_lines(trial)))
        if cost > max_tokens:
            continue
        clipped += content != card.content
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
