"""Lossless, bounded dialogue preparation shared by all memory entry points.

The boundaries here are *candidates*, not claims of semantic understanding.
Structure and explicit topic changes provide cheap boundaries; the memory writer
resolves references with the overlapping context. Active spans partition the
original messages exactly. Context spans are labelled and never counted as new
input. No tokenizer, embedding service, or model is required by this module.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import date

from .schema import Session, Turn

INPUT_PIPELINE_VERSION = "episodes-v2"
PIPELINE_VERSION = INPUT_PIPELINE_VERSION + "-whole-turns-v1"


@dataclass(frozen=True)
class InputConfig:
    # This bounds format_episode(), not the additional system/schema prompt.
    max_input_tokens: int = 3000
    overlap_tokens: int = 400

    def __post_init__(self) -> None:
        if self.max_input_tokens < 128:
            raise ValueError("max_input_tokens must be at least 128")
        if not 0 <= self.overlap_tokens <= self.max_input_tokens // 2:
            raise ValueError("overlap_tokens must be between zero and half the input budget")


@dataclass(frozen=True)
class SourceSpan:
    source_id: str
    session_id: str
    turn_index: int
    start: int
    end: int
    text: str
    role: str
    date: str
    message_id: str = ""
    source_hash: str = ""
    revision_id: str = ""
    token_units: int = field(default=-1, repr=False, compare=False)
    focus_start: int = -1
    focus_end: int = -1


@dataclass
class Episode:
    episode_id: str
    spans: list[SourceSpan]
    context_spans: list[SourceSpan]
    source_session: Session
    boundary_reason: str = "session_end"


def estimate_tokens(text: str) -> int:
    """Conservative multilingual estimate, NOT an exact model token count.

    ASCII letters/digits cost 1/3, whitespace 1/6, punctuation 1, and non-ASCII
    characters 2. This deliberately budgets CJK more generously than English.
    A provider-specific tokenizer can replace this estimate in a later version.
    """
    return (_token_units(text) + 5) // 6


def _token_units(text: str) -> int:
    units = 0
    for char in text:
        if ord(char) > 127:
            units += 12
        elif char.isspace():
            units += 1
        elif char.isalnum():
            units += 2
        else:
            units += 6
    return units


def _source_span(session: Session, turn_index: int, start: int, end: int,
                 digest: str = "", units: int = -1) -> SourceSpan:
    turn = session.turns[turn_index]
    digest = digest or hashlib.sha256(turn.content.encode("utf-8")).hexdigest()
    identity = "\0".join((session.session_id, session.date, str(turn_index),
                           turn.role, digest, str(start), str(end)))
    return SourceSpan(
        source_id="span-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24],
        session_id=session.session_id, turn_index=turn_index, start=start, end=end,
        text=turn.content[start:end], role=turn.role, date=session.date,
        source_hash=digest, token_units=units,
    )


def source_span(session: Session, turn_index: int, start: int, end: int) -> SourceSpan:
    """Build a stable source reference; offsets are Python Unicode character offsets."""
    if not 0 <= turn_index < len(session.turns):
        raise ValueError("invalid source turn index")
    if not 0 <= start < end <= len(session.turns[turn_index].content):
        raise ValueError("invalid source span offsets")
    return _source_span(session, turn_index, start, end)


def _render_span(span: SourceSpan, context: bool = False, *, turn_handle: bool = False) -> str:
    label = "context" if context else "source"
    position = f"id=T{span.turn_index}" if turn_handle else f"chars={span.start}:{span.end}"
    return (f"[{label}={span.source_id} role={span.role} date={span.date} "
            f"turn={span.turn_index} {position}]\n{span.text}")


def render_span(span: SourceSpan, context: bool = True) -> str:
    return _render_span(span, context)


def _span_units(span: SourceSpan, context: bool = False) -> int:
    label = "context" if context else "source"
    header = (f"[{label}={span.source_id} role={span.role} date={span.date} "
              f"turn={span.turn_index} chars={span.start}:{span.end}]\n")
    return _token_units(header) + (span.token_units if span.token_units >= 0 else _token_units(span.text))


def span_token_cost(span: SourceSpan, context: bool = True) -> int:
    return (_span_units(span, context) + 5) // 6


def slice_span(span: SourceSpan, start: int, end: int) -> SourceSpan:
    """Slice using absolute original character offsets, retaining source identity."""
    if not span.start <= start < end <= span.end:
        raise ValueError("slice offsets must lie within the source span")
    if start == span.start and end == span.end:
        return span
    if not span.source_hash:
        raise ValueError("source_hash is required to derive a stable subspan")
    text = span.text[start - span.start:end - span.start]
    identity = "\0".join((span.session_id, span.date, str(span.turn_index),
                            span.role, span.source_hash, str(start), str(end)))
    return SourceSpan("span-" + hashlib.sha256(identity.encode()).hexdigest()[:24],
        span.session_id, span.turn_index, start, end, text, span.role, span.date,
        message_id=span.message_id, source_hash=span.source_hash,
        revision_id=span.revision_id, token_units=_token_units(text),
        focus_start=span.focus_start, focus_end=span.focus_end)


def fit_span(span: SourceSpan, budget: int, *, keep: str = "tail") -> SourceSpan | None:
    """Fit one source fragment under its rendered context budget without fake offsets."""
    if span_token_cost(span) <= budget:
        return span
    lo, hi, best = 1, len(span.text), None
    while lo <= hi:
        length = (lo + hi) // 2
        if keep == "tail":
            start = span.end - length
        elif keep == "focus" and span.focus_start >= span.start:
            start = max(span.start, min(span.focus_start, span.end - length))
        else:
            start = span.start
        candidate = slice_span(span, start, start + length)
        if span_token_cost(candidate) <= budget:
            best, lo = candidate, length + 1
        else:
            hi = length - 1
    if (best is not None and keep == "focus" and span.focus_start >= 0
            and not best.start <= span.focus_start < span.focus_end <= best.end):
        return None  # A truncated evidence quote must not masquerade as support.
    return best


def format_episode(episode: Episode, *, turn_handles: bool = False) -> str:
    """Render complete source text with explicitly marked historical context."""
    return "\n".join([*(_render_span(s, True) for s in episode.context_spans),
                      *(_render_span(s, turn_handle=turn_handles) for s in episode.spans)])


def episode_token_count(episode: Episode) -> int:
    return estimate_tokens(format_episode(episode))


_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[。！？；])(?:[”’」』》]+)?|(?<=[.!?;])(?=\s)")
_CLAUSE_END = re.compile(r"[，、：,;:](?!\d)|\s+")
_TOPIC_RE = re.compile(
    r"^(?:另外(?:一件事)?|换个话题|说回|关于另一个|接下来(?:我们)?|"
    r"(?:on another (?:topic|note)|switching (?:topics|gears)|"
    r"back to|now (?:let's|let us)|next task)\b)", re.I)
_CONTINUATION_RE = re.compile(
    r"^(?:不[是对]|对[，。！\s]|是[的，。！\s]|她|他|它|那个|这个|其实|更正|"
    r"(?:yes|no|actually|rather|instead|she|he|it|that|this|correction)\b)", re.I)


def closed_time_scope(turn: str, span: SourceSpan, start: int, end: int) -> bool:
    """Can both sides of this anchor be checked for clock/date qualifiers?

    A budget cut can hide "until" before a day or "or later" after a
    clock. Use offsets only to test boundaries, never to borrow evidence
    from another span. A period in a.m. or p.m. may precede a time zone.
    """
    if not span.start and span.end == len(turn):
        return True
    left, right = not span.start, span.end == len(turn)
    for boundary in _SENTENCE_BOUNDARY.finditer(turn, span.start, span.end + 1):
        at = boundary.end()
        if at > span.end or turn[max(0, at - 4):at].casefold() in {"a.m.", "p.m."}:
            continue
        if at <= start:
            left = True
        if at >= end:
            right = True
            break
    return left and right


def _structure_ranges(text: str) -> list[tuple[int, int]]:
    """Paragraph/sentence ranges; fenced blocks stay intact until budget split."""
    ranges: list[tuple[int, int]] = []
    offset = 0
    plain_start = 0
    fence_start: int | None = None
    fence_char = ""
    fence_width = 0

    def plain(a: int, b: int) -> None:
        if a == b:
            return
        start = a
        for match in _SENTENCE_BOUNDARY.finditer(text, a, b):
            end = match.end()
            if end > start:
                ranges.append((start, end))
                start = end
        if start < b:
            ranges.append((start, b))

    for line in text.splitlines(keepends=True):
        end = offset + len(line)
        fence = _FENCE_RE.match(line)
        if fence_start is None and fence:
            plain(plain_start, offset)
            fence_start, fence_char = offset, fence.group(1)[0]
            fence_width = len(fence.group(1))
        elif fence_start is not None and fence:
            token = fence.group(1)
            if token[0] == fence_char and len(token) >= fence_width and not line[fence.end():].strip():
                ranges.append((fence_start, end))
                fence_start = None
                plain_start = end
        elif fence_start is None and not line.strip():
            plain(plain_start, end)
            plain_start = end
        offset = end
    if fence_start is not None:
        ranges.append((fence_start, len(text)))
    else:
        plain(plain_start, len(text))
    return ranges


def _append_span(spans: list[SourceSpan], span: SourceSpan, session: Session) -> list[SourceSpan]:
    if spans and spans[-1].turn_index == span.turn_index and spans[-1].end == span.start:
        previous = spans[-1]
        units = ((_token_units(previous.text) if previous.token_units < 0 else previous.token_units)
                 + (_token_units(span.text) if span.token_units < 0 else span.token_units))
        return [*spans[:-1], _source_span(session, span.turn_index, previous.start, span.end,
                                        span.source_hash, units)]
    return [*spans, span]


def _payload_cost(spans: list[SourceSpan], context: list[SourceSpan]) -> int:
    units = sum(_span_units(s, True) for s in context) + sum(_span_units(s) for s in spans)
    return (units + max(0, len(spans) + len(context) - 1) + 5) // 6


def _tail_context(spans: list[SourceSpan], session: Session, budget: int) -> list[SourceSpan]:
    if budget <= 0:
        return []
    result: list[SourceSpan] = []
    for span in reversed(spans):
        candidate = [span, *result]
        if _payload_cost([], candidate) <= budget:
            result = candidate
            continue
        # A suffix keeps references closest to the next episode, with new offsets.
        lo, hi = span.start, span.end
        while lo < hi:
            mid = (lo + hi) // 2
            suffix = slice_span(span, mid, span.end)
            if _payload_cost([], [suffix, *result]) <= budget:
                hi = mid
            else:
                lo = mid + 1
        if lo < span.end:
            result.insert(0, slice_span(span, lo, span.end))
        break
    return result


def _episode_id(spans: list[SourceSpan]) -> str:
    identity = INPUT_PIPELINE_VERSION + "\0" + "\0".join(s.source_id for s in spans)
    return "episode-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]


def _rejoin_turns(episodes: list[Episode], session: Session, cfg: InputConfig) -> list[Episode]:
    """Prefer a whole turn to two fragments using the same number of windows.

    Work backwards so moving a prefix to the next window can free space for
    the previous one. A topic boundary is never moved. Reserve full overlap,
    then rebuild it from the final active offsets, never from stale fragments.
    """
    if len(episodes) < 2:
        return episodes
    groups = [ep.spans for ep in episodes]
    # Leave one token for the separator between CONTEXT and NEW.
    context_budget = cfg.overlap_tokens + 1 if cfg.overlap_tokens else 0
    active_budget = cfg.max_input_tokens - context_budget
    changed = False
    for i in range(len(groups) - 2, -1, -1):
        left, right = groups[i], groups[i + 1]
        if episodes[i].boundary_reason != "token_budget" or len(left) < 2:
            continue
        head, tail = left[-1], right[0]
        if (head.turn_index != tail.turn_index or head.end != tail.start or head.start
                or tail.end != len(session.turns[tail.turn_index].content)):
            continue
        whole = _append_span([head], tail, session)[0]
        take_request = (len(left) > 2 and head.role == "assistant"
                        and left[-2].role == "user" and not left[-2].start)
        for size in ((2, 1) if take_request else (1,)):
            merged = [*left[-size:-1], whole, *right[1:]]
            if _payload_cost(merged, []) <= active_budget:
                groups[i], groups[i + 1] = left[:-size], merged
                changed = True
                break
    if not changed:
        return episodes
    context: list[SourceSpan] = []
    packed = []
    for ep, spans in zip(episodes, groups):
        if _payload_cost(spans, context) > cfg.max_input_tokens:
            return episodes
        packed.append(Episode(_episode_id(spans), spans, context, session, ep.boundary_reason))
        context = _tail_context([*context, *spans], session, cfg.overlap_tokens)
    return packed


def build_episodes(session: Session, config: InputConfig | None = None) -> list[Episode]:
    """Partition every source character, keeping bounded overlapping context.

    Explicit topic markers are candidate event boundaries. Ambiguous boundaries
    remain in the same window; long units are split only when the budget requires
    it. Empty messages need no spans. Whitespace-only messages are preserved.
    """
    config = config or InputConfig()
    episodes: list[Episode] = []
    active: list[SourceSpan] = []
    context: list[SourceSpan] = []

    def flush(reason: str) -> None:
        nonlocal active, context
        if not active:
            return
        episodes.append(Episode(
            episode_id=_episode_id(active),
            spans=active, context_spans=context, source_session=session,
            boundary_reason=reason,
        ))
        context = _tail_context([*context, *active], session, config.overlap_tokens)
        active = []

    for ti, turn in enumerate(session.turns):
        text = turn.content or ""
        if not text:
            continue
        # Compute once per original message; hashing the entire message for every
        # sentence/subspan made long inputs quadratic in message length.
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        prefix = [0]
        for char in text:
            prefix.append(prefix[-1] + _token_units(char))

        def make_span(start: int, end: int) -> SourceSpan:
            return _source_span(session, ti, start, end, digest, prefix[end] - prefix[start])
        if (active and turn.role == "user" and _TOPIC_RE.match(text.lstrip())
                and not _CONTINUATION_RE.match(text.lstrip())):
            flush("explicit_topic_change")
        for start, end in _structure_ranges(text):
            # A single user message can itself contain multiple topics. Fenced
            # blocks arrive as a whole range beginning with the fence marker.
            if (active and turn.role == "user" and _TOPIC_RE.match(text[start:end].lstrip())
                    and not _CONTINUATION_RE.match(text[start:end].lstrip())):
                flush("explicit_topic_change")
            while start < end:
                span = make_span(start, end)
                candidate = _append_span(active, span, session)
                if _payload_cost(candidate, context) <= config.max_input_tokens:
                    active = candidate
                    break
                if active:
                    flush("token_budget")
                    continue
                # No existing active unit fits: split the current source span.
                lo, hi = start + 1, end
                best = start
                while lo <= hi:
                    mid = (lo + hi) // 2
                    part = make_span(start, mid)
                    if _payload_cost([part], context) <= config.max_input_tokens:
                        best, lo = mid, mid + 1
                    else:
                        hi = mid - 1
                if best == start:
                    # Extremely long metadata must not cause a silent drop/loop.
                    raise ValueError("input budget cannot fit one source character and metadata")
                # A bounded extraction window is never a stored message. Prefer
                # natural breaks in CJK as well as whitespace in Latin text.
                if best < end:
                    lower = max(start + (best - start) // 2, best - 96)
                    nearby = max((m.end() for m in _CLAUSE_END.finditer(text, lower, best)), default=0)
                    if nearby > start:
                        best = nearby
                active = [make_span(start, best)]
                start = best
                flush("token_budget")
    flush("session_end")
    return _rejoin_turns(episodes, session, config)


_DATE_PREFIX = re.compile(r"^(\d{4}-\d{2}-\d{2})\s*\|\s?")
_ROLE_PREFIX = re.compile(
    r"^\s*(?:\[(user|assistant|system|tool|用户|助手|系统|工具)\]\s*:?\s?"
    r"|(user|assistant|system|tool|用户|助手|系统|工具)\s*[:：]\s?)", re.I)
_ROLE_MAP = {"用户": "user", "助手": "assistant", "系统": "system", "工具": "tool"}


def parse_text_sessions(text: str, default_date: str) -> list[Session]:
    """Import plain text or labelled transcripts without treating blank lines as sessions.

    Only valid ``YYYY-MM-DD |`` lines create explicit session boundaries. Role
    prefixes outside fenced code become metadata; code contents are never parsed
    as role/date headers. Original message whitespace remains available as evidence.
    """
    date.fromisoformat(default_date)
    if not text.strip():
        return []
    sessions: list[Session] = []
    session_date = default_date
    turns: list[Turn] = []
    current_role = "user"
    contents: list[str] = []
    fence_char = ""
    fence_width = 0

    def finish_turn() -> None:
        nonlocal contents
        content = "".join(contents)
        if content:
            turns.append(Turn(current_role, content))
        contents = []

    def finish_session() -> None:
        nonlocal turns
        finish_turn()
        if not any(t.content.strip() for t in turns):
            turns = []
            return
        raw = session_date + "\0" + "\0".join(t.role + "\0" + t.content for t in turns)
        sid = "ui-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        sessions.append(Session(sid, session_date, turns))
        turns = []

    for raw_line in text.splitlines(keepends=True):
        line = raw_line
        if not fence_char:
            dated = _DATE_PREFIX.match(line)
            if dated:
                try:
                    date.fromisoformat(dated.group(1))
                except ValueError:
                    dated = None
            if dated:
                finish_session()
                session_date = dated.group(1)
                current_role = "user"
                line = line[dated.end():]
            role = _ROLE_PREFIX.match(line)
            if role:
                finish_turn()
                name = (role.group(1) or role.group(2)).lower()
                current_role = _ROLE_MAP.get(name, name)
                line = line[role.end():]
        contents.append(line)
        fence = _FENCE_RE.match(line)
        if fence and not fence_char:
            fence_char, fence_width = fence.group(1)[0], len(fence.group(1))
        elif fence and fence_char:
            token = fence.group(1)
            if token[0] == fence_char and len(token) >= fence_width and not line[fence.end():].strip():
                fence_char, fence_width = "", 0
    finish_session()
    return sessions
