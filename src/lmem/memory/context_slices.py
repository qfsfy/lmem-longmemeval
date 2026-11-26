"""Choose traceable supplemental quotes from long, already retrieved dialogue turns."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from typing import NamedTuple
import math
import re

from lmem.textutils import tokenize
from .input_pipeline import estimate_tokens

_SENTENCE_BREAK = re.compile(r'\n+|(?<=[.!?。！？])\s+(?=[A-Z0-9"“([{])')
_LIST_ITEM = re.compile(r"(?:^|\n)\s*(?:\d{1,2}[.)]|[-*•]|\*\*)\s*\S")
_VALUE = re.compile(r"(?<!\w)(?:[$€¥£]\s*)?\d+(?:[.,:/-]\d+)*(?:%|\b)")
_REPLY = re.compile(r"\b(you|your|recommendations?|suggestions?|suggested|recommended|advice|ideas)\b"
                    r"|你(?:的|曾|给)|推荐|建议", re.I)
_WORD = re.compile(r"[a-zA-Z0-9]+|[^\W_]")
_STOP = set("i me my our you your do did does can how what which where when who was were the in for "
            "with that this and each many much some have has list tell".split())


class SourceSpan(NamedTuple):
    score: float
    message: str
    session: str
    date: str
    turn: int
    role: str
    revision: str
    start: int
    end: int


def whole_word_bounds(text):
    tokens = list(_WORD.finditer(text))
    return [token.start() for token in tokens], [token.end() for token in tokens]


def disjoint_part(span, occupied, word_bounds):
    """Clip a proposed span while leaving a complete original token on either side."""
    choices = [span]
    starts, ends = word_bounds
    for begin, finish in sorted(occupied):
        available = []
        before = bisect_right(ends, begin) - 1
        after = bisect_left(starts, finish)
        for lo, hi in choices:
            if lo < begin and before >= 0:
                left_end = min(hi, starts[before])
                if left_end - lo >= 24:
                    available.append((lo, left_end))
            if hi > finish and after < len(starts):
                right_start = max(lo, ends[after])
                if hi - right_start >= 24:
                    available.append((right_start, hi))
        choices = available
    return max(choices, key=lambda pair: pair[1] - pair[0], default=None)


def _sentence_spans(text, max_chars, max_tokens):
    starts = [0] + [match.end() for match in _SENTENCE_BREAK.finditer(text) if match.end() < len(text)]
    for start in starts:
        end = min(len(text), start + max_chars)
        if end < len(text):
            end = next((point for point in reversed(starts) if start + 90 <= point <= end), end)
        quote = text[start:end].rstrip()
        if len(quote) >= 28 and estimate_tokens(quote) <= max_tokens:
            yield start, start + len(quote)


def supplemental_quotes(query, windows, lexical, semantic, primary, slots, max_chars, max_tokens):
    """Append at most four disjoint snippets from the primary packet's original messages."""
    if not primary or slots < 1:
        return []
    by_message = defaultdict(list)
    position = {}
    query_terms = set(tokenize(query)) - _STOP
    frequencies = Counter()
    for key, item in windows.items():
        mid, sid, _, turn, _, rev, _, _, quote = item
        by_message[mid].append((key, item))
        position[sid, rev, turn] = mid
        frequencies.update(set(tokenize(quote)) & query_terms)
    weights = {term: math.log(1 + (len(windows) + .5) / (1 + frequencies[term])) for term in query_terms}
    total_weight = sum(weights.values()) or 1.
    top_lexical = max((score for _, score in lexical), default=1.) or 1.
    lexical_scores = {key: score / top_lexical for key, score in lexical}
    semantic_scores = {key: max(0., score) for key, score in semantic}
    session_chars = Counter()
    for pieces in by_message.values():
        session_chars[pieces[0][1][1]] += max(item[7] for _, item in pieces)

    relevance = {}
    occupied = defaultdict(list)
    released = Counter()
    for rank, key in enumerate(primary):
        mid, sid, _, turn, _, rev, start, end, _ = windows[key]
        occupied[mid].append((start, end))
        released[sid] += end - start
        for neighbor, factor in ((turn, 1.), (turn - 1, .70), (turn + 1, .82)):
            message = position.get((sid, rev, neighbor))
            if message:
                relevance[message] = max(relevance.get(message, 0), factor / (1 + rank * .10))
    preferred_role = "assistant" if _REPLY.search(query) else "user"
    originals, bounds, options = {}, {}, []
    for mid, origin in relevance.items():
        if mid not in occupied:
            continue
        pieces = sorted(by_message[mid], key=lambda pair: pair[1][6])
        text = ""
        passage_scores = []
        for key, item in pieces:
            start, end, quote = item[6:]
            if start > len(text):
                break  # There is no approved source text for the missing characters.
            text += quote[max(0, len(text) - start):]
            passage_scores.append((start, end, lexical_scores.get(key, 0.), semantic_scores.get(key, 0.)))
        if len(passage_scores) != len(pieces) or len(text) < max_chars:
            continue
        originals[mid] = text
        bounds[mid] = whole_word_bounds(text)
        _, sid, day, turn, role, revision = pieces[0][1][:6]
        spans = {(a, b) for a, b, _, _ in passage_scores}
        spans.update(_sentence_spans(text, max_chars, max_tokens))
        for span in sorted(spans):
            clipped = disjoint_part(span, occupied[mid], bounds[mid])
            if clipped is None:
                continue
            start, end = clipped
            quote = text[start:end]
            if not quote.strip() or estimate_tokens(quote) > max_tokens:
                continue
            matching = set(tokenize(quote)) & query_terms
            word_score = sum(weights[token] for token in matching) / total_weight
            passage_score = max((.5 * lx + .5 * sem if semantic_scores else lx
                                 for a, b, lx, sem in passage_scores
                                 if min(end, b) - max(start, a) > (end - start) * .45), default=0.)
            number_score = min(1., len(set(_VALUE.findall(quote))) / 3)
            list_score = min(1., len(_LIST_ITEM.findall(quote)) / 3)
            score = (.55 * word_score + .4 * passage_score + .28 * number_score + .28 * list_score + .16) * (.50 + origin)
            if role == preferred_role:
                score *= 1.18
            options.append(SourceSpan(score, mid, sid, day, turn, role, revision, start, end))

    selected, added = [], Counter()
    while options and len(selected) < min(slots, 4):
        index = max(range(len(options)), key=lambda i: options[i].score / (1 + added[options[i].message] * .65))
        option = options.pop(index)
        mid, sid = option.message, option.session
        if len(occupied[mid]) >= 3:
            continue
        clipped = disjoint_part((option.start, option.end), occupied[mid], bounds[mid])
        if clipped is None:
            continue
        start, end = clipped
        quote = originals[mid][start:end]
        if released[sid] + end - start > int(.90 * session_chars[sid]):
            continue
        if end - start < min(75, (option.end - option.start) * .65) or not quote.strip():
            continue
        key = f"excerpt-{mid}-{start}-{end}"
        windows[key] = (mid, sid, option.date, option.turn, option.role, option.revision, start, end, quote)
        selected.append(key)
        occupied[mid].append((start, end))
        added[mid] += 1
        released[sid] += end - start
    return selected
