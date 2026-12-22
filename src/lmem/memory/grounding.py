"""Deterministic source grounding; a supported quote is not an entailment score."""
from __future__ import annotations

import re
import math
from dataclasses import replace
from datetime import date

from .input_pipeline import (InputConfig, build_episodes, estimate_tokens, format_episode,
                             fit_span, span_token_cost)
from .schema import UPDATE_PREDICATES, canonical_predicate


ASSERTIONS = {"fact", "plan", "conditional", "negated", "opinion",
              "assistant_statement", "unresolved"}
GROUNDING_VERSION = "source-bound-event-calendar-v28"
MAX_ATOM_OBJECT_CHARS = 2000
MAX_ATOM_QUOTE_CHARS = 1000
UPDATE_INTENTS = {"statement", "change", "correction", "confirmation", "uncertain"}


def contextual_episodes(session, config=None):
    cfg = config or InputConfig()
    episodes = build_episodes(session, cfg)
    if not session.context and not session.context_spans:
        return episodes
    prior = [span for s in session.context for ep in build_episodes(s, cfg) for span in ep.spans]
    prior.extend(session.context_spans)
    result = []
    for ep in episodes:
        # Context spans preserve original offsets even when a long message needs
        # a bounded suffix. Exact rendered costs include every source header.
        context = list(ep.context_spans)
        used = estimate_tokens(format_episode(ep))
        extra = 0
        seen = {s.source_id for s in [*context, *ep.spans]}
        for span in reversed(prior):
            if span.source_id in seen:
                continue
            available = min(cfg.overlap_tokens - extra, cfg.max_input_tokens - used - 1)
            fitted = fit_span(span, available, keep="focus" if span.focus_start >= 0 else "tail")
            if fitted is None:
                continue
            cost = span_token_cost(fitted)
            context.insert(0, fitted)
            extra += cost + 1
            used += cost + 1
            seen.add(fitted.source_id)
        result.append(replace(ep, context_spans=context))
    return result


def validated_time(raw: str, precision: str) -> tuple[str, str]:
    raw = (raw or "").strip()
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
            date.fromisoformat(raw)
            return raw, "day"
        if re.fullmatch(r"\d{4}-\d{2}", raw):
            date.fromisoformat(raw + "-01")
            return raw, "month"
        if re.fullmatch(r"\d{4}", raw) and 1 <= int(raw) <= 9999:
            return raw, "year"
    except ValueError:
        pass
    return "", "unknown"


_NUMERIC_SEPARATORS = ".,:．，：٫٬"


def _cuts_number(text: str, at: int) -> bool:
    """Test a character boundary, including both sides of a decimal or clock separator."""
    if not 0 < at < len(text):
        return False
    left, right = text[at - 1], text[at]
    if left.isdecimal():
        return right.isdecimal() or (
            right in _NUMERIC_SEPARATORS and at + 1 < len(text) and text[at + 1].isdecimal()
        )
    return left in _NUMERIC_SEPARATORS and right.isdecimal() and at > 1 and text[at - 2].isdecimal()


def _quote_start(episode, span, literal: str) -> int:
    """Locate within the permitted span, returning the original turn offset."""
    pos = span.text.find(literal)
    if pos < 0:
        return -1
    if not any(c.isdecimal() or c in _NUMERIC_SEPARATORS for c in (literal[0], literal[-1])):
        return span.start + pos
    # A split window is not a numeric boundary. Only check adjacent characters
    # in the current in-memory turn. Never search beyond the permitted span.
    text, base = span.text, 0
    session = episode.source_session
    if span.session_id == session.session_id and 0 <= span.turn_index < len(session.turns):
        whole = session.turns[span.turn_index].content
        if whole.startswith(span.text, span.start):
            text, base = whole, span.start
    while pos >= 0:
        if not _cuts_number(text, base + pos) and not _cuts_number(text, base + pos + len(literal)):
            return span.start + pos
        pos = span.text.find(literal, pos + 1)
    return -1


def ground_atom(raw: dict, episode) -> tuple[dict | None, str]:
    """Validate offsets/role and retain semantic qualifiers, without guessing them."""
    if str(raw.get("predicate", "")).strip().lower() in {
        "update_intent", "intent_quote", "previous_value", "previous_source_id", "source_ids", "supporting_quotes",
        "antecedents", "fields", "replies"
    }:
        return None, "protocol_field_as_predicate"
    obj = str(raw.get("object") or "").strip()
    if not obj:
        return None, "empty_object"
    if len(obj) > MAX_ATOM_OBJECT_CHARS:
        return None, "object_too_long"
    quote = str(raw.get("quote") or "").strip()
    if not quote:
        return None, "missing_quote"
    if len(quote) > MAX_ATOM_QUOTE_CHARS:
        return None, "quote_too_long"
    spans = [*episode.context_spans, *episode.spans]
    by_id = {s.source_id: s for s in spans}
    # Short handles are local to this request. A turn can cross a window
    # boundary. Never let its historical prefix satisfy a NEW citation.
    turns = {}
    for span in episode.spans:
        handle = f"T{span.turn_index}"
        turns[handle] = span.source_id if handle not in turns else None
    requested = raw.get("source_ids") or []
    if not isinstance(requested, list) or any(not isinstance(sid, str) for sid in requested):
        return None, "invalid_source_ids"
    requested = [turns.get(sid, sid) for sid in requested]
    if any(sid not in by_id for sid in requested):
        return None, "unknown_source"
    candidates = [by_id[sid] for sid in requested] if requested else spans
    starts = {s.source_id: _quote_start(episode, s, quote) for s in candidates}
    matches = [s for s in candidates if starts[s.source_id] >= 0]
    if not matches:
        return None, "unsupported_quote"
    active_ids = {s.source_id for s in episode.spans}
    evidence = [s for s in matches if s.source_id in active_ids]
    if not evidence:
        return None, "context_only"
    if len({s.role for s in evidence}) > 1:
        return None, "ambiguous_speaker"
    refs = []
    for s in evidence:
        start = starts[s.source_id]
        refs.append(dict(source_id=s.source_id, session_id=s.session_id,
                         turn_index=s.turn_index, start=start, end=start + len(quote),
                         role=s.role, quote=quote, evidence_kind="primary"))
    assertion = raw.get("assertion_type", "fact")
    repeated_correction = assertion == "correction" and raw.get("update_intent") == "correction"
    if assertion not in ASSERTIONS and not repeated_correction:
        return None, "invalid_assertion_type"
    subject = str(raw.get("subject") or "user").strip()
    roles = {s.role for s in evidence}
    if "user" not in roles:
        if roles != {"assistant"}:
            return None, "non_conversational_source"
        subject, assertion = "assistant", "assistant_statement"
    elif assertion == "assistant_statement":
        # A user can describe prior advice. That is not a direct observation
        # of an assistant turn, even via the legacy atoms-only protocol.
        return None, "wrong_reply_speaker"
    # Extra context must have its own literal quote. It may resolve a reference,
    # but can never satisfy the active-quote requirement or change its speaker.
    support = raw.get("supporting_quotes") or []
    if not isinstance(support, list) or len(support) > 8:
        return None, "invalid_supporting_quotes"
    for item in support:
        if not isinstance(item, dict):
            return None, "invalid_supporting_quotes"
        sid, literal = item.get("source_id"), item.get("quote")
        if isinstance(sid, str):
            sid = turns.get(sid, sid)
        if not isinstance(sid, str) or sid not in by_id:
            return None, "unknown_support_source"
        s = by_id[sid]
        if (not isinstance(literal, str) or not literal.strip()
                or len(literal) > MAX_ATOM_QUOTE_CHARS or (start := _quote_start(episode, s, literal)) < 0):
            return None, "unsupported_context_quote"
        if s.role not in ("user", "assistant"):
            return None, "non_conversational_source"
        refs.append(dict(source_id=sid, session_id=s.session_id, turn_index=s.turn_index,
                         start=start, end=start + len(literal), role=s.role,
                         quote=literal, evidence_kind="supporting"))
    if repeated_correction:
        # Recover the redundant intent in the assertion column only for an
        # independently attributable correction with its actual earlier source.
        old_id = raw.get("previous_source_id")
        if (raw.get("kind") != "profile" or canonical_predicate(str(raw.get("predicate") or "")) not in UPDATE_PREDICATES
                or roles != {"user"} or subject != "user" or raw.get("condition")
                or raw.get("scope") not in (None, "", "personal")
                or not any(_quote_start(episode, s, obj) >= 0 and isinstance(raw.get("intent_quote"), str)
                           and raw["intent_quote"].strip() and _quote_start(episode, s, raw["intent_quote"]) >= 0
                           for s in evidence)
                or not any(r["source_id"] == old_id and r["role"] == "user" and r["evidence_kind"] == "supporting"
                           and r["session_id"] not in {s.session_id for s in evidence} for r in refs)):
            return None, "invalid_assertion_type"
        assertion = "fact"
    event_time, precision = validated_time(str(raw.get("date") or ""),
                                          str(raw.get("time_precision") or "unknown"))
    active = [r for r in refs if r["evidence_kind"] == "primary"]
    out = dict(raw, object=obj, quote=quote, subject=subject,
               scope=str(raw.get("scope") or "personal"), assertion_type=assertion,
               date=event_time, time_precision=precision,
               condition=str(raw.get("condition") or ""), source_refs=refs,
               source_ids=[r["source_id"] for r in refs],
               turn_start=min(r["turn_index"] for r in active),
               turn_end=max(r["turn_index"] for r in active))
    intent = raw.get("update_intent")
    if intent is not None:
        if not isinstance(intent, str) or intent not in UPDATE_INTENTS:
            intent = "uncertain"
        intent_quote = raw.get("intent_quote")
        intent_spans = [(s, offset) for s in evidence if s.role == "user" and s.turn_index == out["turn_start"]
                        and isinstance(intent_quote, str) and 0 < len(intent_quote.strip()) <= MAX_ATOM_QUOTE_CHARS
                        and (offset := _quote_start(episode, s, intent_quote)) >= 0]
        if intent in ("change", "correction", "confirmation") and len(intent_spans) != 1:
            intent = "uncertain"
        out.update(update_intent=intent, intent_quote=intent_quote if intent_spans else "",
                   intent_grounded=len(intent_spans) == 1)
        for key, limit in (("previous_value", MAX_ATOM_QUOTE_CHARS), ("previous_source_id", 128)):
            value = raw.get(key)
            out[key] = value.strip() if isinstance(value, str) and len(value) <= limit else ""
        if len(intent_spans) == 1 and intent_quote != quote:
            s, start = intent_spans[0]
            refs.append(dict(source_id=s.source_id, session_id=s.session_id, turn_index=s.turn_index,
                             start=start, end=start + len(intent_quote), role="user",
                             quote=intent_quote, evidence_kind="update_intent"))
    else:
        out.update(previous_value="", previous_source_id="")
    out["kind"] = raw.get("kind") if raw.get("kind") in {
        "profile", "event", "preference", "opinion"} else "other"
    try:
        importance = float(raw.get("importance", 0.5))
    except (ValueError, TypeError):
        return None, "invalid_importance"
    if not math.isfinite(importance):
        return None, "invalid_importance"
    out["importance"] = max(0.0, min(1.0, importance))
    return out, "supported_quote"
