"""Resolve an ambiguous profile update against a small set of source-backed incumbents."""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import Literal

from pydantic import BaseModel, Field

from lmem.llm.client import remaining_request_budget
from lmem.memory.grounding import ground_atom
from lmem.memory.input_pipeline import SourceSpan, estimate_tokens, slice_span
from lmem.memory.schema import UPDATE_PREDICATES, MemoryCard, canonical_predicate, fact_tokens, same_fact
from lmem.memory.timebase import normalize_day
from lmem.memory.updates import non_residence


@dataclass
class PriorState:
    card: MemoryCard
    source: SourceSpan


def load_prior_states(store, sources, session):
    """Use exact slots; only a uniquely active, visible, source-backed personal fact is eligible."""
    states = []
    for predicate in UPDATE_PREDICATES:
        cards = store.active_slot("user", "personal", predicate, session.date)
        if len({fact_tokens(card.value) for card in cards}) != 1 or len(cards[0].value) > 160:
            continue
        # The rule layer and the semantic layer may both own a card for the
        # same value. Prefer a recent row with primary, recoverable provenance.
        for card in reversed(cards):
            source = next((span for span in sources.lookup("", session, card_ids=[card.id])
                           if span.session_id == card.session_id and span.role == "user"
                           and 0 < span.focus_end - span.focus_start <= 300), None)
            if source:
                states.append(PriorState(card, slice_span(source, source.focus_start, source.focus_end)))
                break
    return states


class StateDecision(BaseModel):
    field: int
    turn: int
    evidence: str = Field(max_length=600, description="Verbatim NEW words establishing what happened")
    event: Literal["life_change", "report_error", "no_update"]
    value_now: str = Field(max_length=160, description="Copy the speaker's actual present value")
    effective_quote: str = Field(default="", max_length=300, description=(
        "For a life_change with an explicit full effective date, copy the NEW words "
        "linking that date to the change. Otherwise leave empty."))


class StateDecisions(BaseModel):
    decisions: list[StateDecision] = Field(max_length=12)


_REVIEW_SYSTEM = """Which event does the speaker describe in the NEW message? First copy the words that tell you what happened. Then classify that evidence and copy the actual present value. Answer each addressed field using its field and turn numbers.

life_change: Something in the person's life actually happened between the two dates. The previous state used to be true. A completed event or the end of an old arrangement counts.
report_error: The person explains that the PREVIOUS REPORT referred to the wrong thing, was a slip, or that the actual value was the same all along. Only the report changes. A present update by itself is not evidence of an earlier mistake.
no_update: Future plans, another person's experience, unexplained disagreement, same value, or insufficient evidence. For additional fields with no earlier report, copy the speaker's own asserted value if present.

Examples for a previously reported salary of 6000:
“签完新合同，工资已经涨到7200。” -> evidence="工资已经涨到7200", event="life_change", value_now="7200".
“填的是同事的收入，我的工资始终是5800。” -> evidence="填的是同事的收入", event="report_error", value_now="5800".
"My new contract kicked in. I now earn 6900." -> evidence="My new contract kicked in", event="life_change", value_now="6900".
"I used someone else's figure. My salary has always been 5200." -> evidence="I used someone else's figure", event="report_error", value_now="5200".
"I might ask for 8000." -> event="no_update", evidence="", value_now="".
Use original language and exact excerpts. Omit unrelated fields. Return one JSON object."""


class TimelineReading(BaseModel):
    past_answer: str = Field(max_length=160)
    today_answer: str = Field(max_length=160)
    past_evidence: str = Field(max_length=600)


_TIMELINE_SYSTEM = """Read the words of one person. Answer the field question at two times using ONLY the new account. In the past, before any real change described, what was the actual answer? What is the actual answer today? A form can contain an incorrect answer. Copy the truth from the speaker, never the incorrect entry. If there was a real change, give two different answers. If the speaker says the answer has always been the same, repeat that answer twice. If the utterance is about a short visit rather than the field, leave both empty. Use the original language. In past_evidence copy the exact words that establish the past answer. Leave it empty if absent. Return JSON. Example: "Ads received 300 views. My real subscriber count has always been 800" gives 800 / 800. Example: "I am staying at the conference hotel until the event ends." supplies no usual residence: past_answer="", today_answer="", past_evidence=""."""


def _read_timeline(backend, cfg, turn, question, fast_fail):
    prompt = json.dumps({"field_question": question, "speaker_message": turn.text}, ensure_ascii=False)
    try:
        remaining_request_budget(float("inf"))
        result = backend.complete(task="read_update_timeline", model_cfg=cfg, system=_TIMELINE_SYSTEM,
                                  user=prompt, schema=TimelineReading, fast_fail=fast_fail,
                                  temperature=0.0, max_tokens=320)
    except Exception:
        return None
    if isinstance(result.data, TimelineReading) and getattr(result, "finish_reason", "") != "length":
        return result.data
    return None


def _at_literal_boundary(text: str, offset: int) -> bool:
    if offset == 0 or offset == len(text):
        return True
    left, right = text[offset - 1], text[offset]
    if left == " " or right == " ":
        return True
    # East Asian scripts can abut names and quantities without spaces. Inside
    # a Latin word or a number, a substring is still not a complete value.
    return any(not c.isascii() and unicodedata.name(c, "").startswith((
        "CJK UNIFIED IDEOGRAPH-", "CJK COMPATIBILITY IDEOGRAPH-", "HIRAGANA ", "KATAKANA ", "HANGUL ",
    )) for c in (left, right))


def literal_value(value: str, text: str) -> bool:
    needle, passage = " ".join(fact_tokens(value)), " ".join(fact_tokens(text))
    if not needle:
        return False
    start = passage.find(needle)
    while start != -1:
        if _at_literal_boundary(passage, start) and _at_literal_boundary(passage, start + len(needle)):
            return True
        start = passage.find(needle, start + 1)
    return False


def _bare_substitution(state, turn, value):
    old, new = state.source.text.casefold(), turn.text.casefold()
    old_value, new_value = state.card.value.casefold(), value.casefold()
    if old.count(old_value) != 1 or new.count(new_value) != 1:
        return False
    old_prefix, _, old_suffix = old.partition(old_value)
    new_prefix, _, new_suffix = new.partition(new_value)
    return (fact_tokens(old_prefix), fact_tokens(old_suffix)) == (fact_tokens(new_prefix), fact_tokens(new_suffix))


def _new_quote(text, turn, value):
    quote = text.strip()
    return quote if quote and quote in turn.text and fact_tokens(quote) != fact_tokens(value) else ""


def _unchanged_reading(reading, turn):
    """Return a literal value corroborated at both times and its earlier basis."""
    past, today = reading.past_answer.strip(), reading.today_answer.strip()
    basis = _new_quote(reading.past_evidence, turn, today)
    if (today and basis and past in turn.text and today in turn.text
            and fact_tokens(past) == fact_tokens(today)):
        return today, basis
    return None


def _cites_prior(claim, state):
    return (claim.get("previous_source_id") in (None, "", state.source.source_id)
            and any(ref["evidence_kind"] == "supporting" and ref["source_id"] == state.source.source_id
                    for ref in claim["source_refs"]))


def _bind_named_correction(claim, state, turn_span, episode):
    """Ground the old value from the speaker's whole turn and the actual incumbent."""
    if turn_span is None or not literal_value(claim["object"], turn_span.text):
        return False
    if _cites_prior(claim, state):
        return True
    previous = claim["previous_value"]
    if (fact_tokens(previous) != fact_tokens(state.card.value)
            or not literal_value(previous, turn_span.text)
            or claim["previous_source_id"] not in ("", turn_span.source_id)
            or any(ref["evidence_kind"] == "supporting" and ref["session_id"] != turn_span.session_id
                   for ref in claim["source_refs"])):
        return False
    raw = dict(claim, previous_source_id=state.source.source_id,
               source_ids=[r["source_id"] for r in claim["source_refs"] if r["evidence_kind"] == "primary"],
               supporting_quotes=[*(claim.get("supporting_quotes") or ()),
                                  {"source_id": state.source.source_id, "quote": state.source.text}])
    bound, _ = ground_atom(raw, episode)
    if bound is None:
        return False
    claim.update(bound, reviewed_incumbent=(state.card.id, state.card.value),
                 reviewed_source=(state.source.message_id, state.source.start, state.source.end))
    return True


def _resolved_fields(states, atoms, episode):
    by_field = {canonical_predicate(state.card.predicate): state for state in states}
    groups = defaultdict(list)
    for atom in atoms:
        predicate = canonical_predicate(atom["predicate"])
        if (predicate in by_field and atom.get("intent_grounded") and atom.get("update_intent") != "statement"
                and atom["subject"] == "user" and atom["scope"] == "personal" and not atom["condition"]
                and atom["assertion_type"] == "fact"):
            groups[atom["turn_start"], predicate].append(atom)
    decided, unresolved = set(), set()
    for (turn, predicate), group in groups.items():
        state = by_field[predicate]
        # Without one coherent classification, or where a change could be a
        # correction of a prior report the model never saw, compare the original.
        conclusions = {(atom["update_intent"], fact_tokens(atom["object"])) for atom in group}
        atom = group[0]
        old_targets = {fact_tokens(a["previous_value"]) for a in group if a.get("previous_value")}
        if len(conclusions) > 1 or len(old_targets) > 1:
            unresolved.add((turn, "user", "personal", predicate))
            continue
        prior_cited = all(_cites_prior(claim, state) for claim in group)
        if atom["update_intent"] == "correction":
            turn_span = next((s for s in episode.spans if s.turn_index == turn), None)
            prior_cited = all(_bind_named_correction(claim, state, turn_span, episode) for claim in group)
        if ((atom["update_intent"] == "correction" and not prior_cited) or
                (atom["update_intent"] == "confirmation"
                 and not same_fact(predicate, atom["object"], predicate, state.card.value)) or
                (atom["update_intent"] == "change" and not prior_cited
                 and not all(literal_value(state.card.value, a["intent_quote"]) for a in group))):
            unresolved.add((turn, "user", "personal", predicate))
        else:
            decided.add((turn, predicate))
    return decided, unresolved


def review_updates(backend, cfg, session, ep, episode_atoms, get_prior_states, on_episode, fast_fail):
    """Return grounded replacements, fields explicitly kept, and optional model-call count."""
    turns = [s for s in ep.spans if s.role == "user"]
    if (not turns or len(turns) > 4
            or any(s.start or s.text != session.turns[s.turn_index].content or len(s.text) > 1000 for s in turns)):
        return [], set(), 0
    # A grounded classification can bypass review when it has already resolved the prior field.
    states = get_prior_states(session)
    known_fields = {canonical_predicate(state.card.predicate) for state in states}
    prior = {s.source_id: s for s in ep.context_spans}
    prior.update((state.source.source_id, state.source) for state in states)
    episode = replace(ep, context_spans=list(prior.values()))
    decided, retained = _resolved_fields(states, episode_atoms, episode)
    bound_ids = {atom["previous_source_id"] for atom in episode_atoms if atom.get("reviewed_incumbent")}
    if bound_ids and on_episode:
        on_episode(session, replace(ep, context_spans=[prior[sid] for sid in sorted(bound_ids)]))
    states = [state for state in states if any(
        (s.turn_index, canonical_predicate(state.card.predicate)) not in decided for s in turns)]
    if not states:
        return [], retained, 0
    request = {
        "existing_fields": [{"field": i, "name": canonical_predicate(state.card.predicate), "date": state.source.date,
                             "old_value": state.card.value, "old_message": state.source.text,
                             "question": UPDATE_PREDICATES[canonical_predicate(state.card.predicate)]}
                            for i, state in enumerate(states, 1)],
        "new_messages": [{"turn": i, "date": s.date, "text": s.text} for i, s in enumerate(turns, 1)],
    }
    # Ask for other proposed personal fields without showing the extracted
    # values: the reviewer must obtain them independently from the message.
    turn_numbers = {s.turn_index: i for i, s in enumerate(turns, 1)}
    additional = defaultdict(set)
    for atom in episode_atoms:
        name = canonical_predicate(atom["predicate"])
        if (name in UPDATE_PREDICATES and name not in known_fields and atom["turn_start"] in turn_numbers
                and atom["subject"] == "user" and atom["scope"] == "personal"
                and atom["assertion_type"] == "fact" and not atom["condition"]):
            additional[turn_numbers[atom["turn_start"]], name].add(fact_tokens(atom["object"]))
    extra_fields = [{"field": i, "turn": turn, "name": name, "question": UPDATE_PREDICATES[name]}
                    for i, (turn, name) in enumerate(additional, 1 + len(states))]
    if extra_fields and len(extra_fields) + len(states) <= 12:
        request["additional_fields"] = extra_fields
    prompt = json.dumps(request, ensure_ascii=False)
    if "additional_fields" in request and estimate_tokens(prompt) > 1700:
        del request["additional_fields"]
        prompt = json.dumps(request, ensure_ascii=False)
    if estimate_tokens(prompt) > 1700:
        return [], retained, 0
    episode = replace(ep, context_spans=[state.source for state in states])
    if on_episode:
        on_episode(session, episode)
    try:
        remaining_request_budget(float("inf"))
        result = backend.complete(task="adjudicate_update", model_cfg=cfg, system=_REVIEW_SYSTEM,
                                  user=prompt, schema=StateDecisions, fast_fail=fast_fail,
                                  temperature=0.0, max_tokens=480)
    except Exception:
        # This call refines a completed extraction. A transport failure leaves the
        # original facts and unresolved candidates available to the usual writer.
        return [], retained, 1
    if not isinstance(result.data, StateDecisions) or getattr(result, "finish_reason", "") == "length":
        return [], retained, 1
    duplicates = Counter((item.turn, item.field) for item in result.data.decisions)
    decisions = {(item.turn, item.field): item for item in result.data.decisions
                 if duplicates[item.turn, item.field] == 1}
    for field in request.get("additional_fields", ()):
        number, name = field["turn"], field["name"]
        turn = turns[number - 1]
        item = decisions.get((number, field["field"]))
        if (not item or not item.value_now or item.value_now not in turn.text
                or {fact_tokens(item.value_now)} != additional[number, name]):
            retained.add((turn.turn_index, "user", "personal", name))
    replacements = []
    review_calls = 1
    # Spend the single independent re-read in message and canonical field order.
    for item in sorted(decisions.values(), key=lambda row: (row.turn, row.field)):
        if not 1 <= item.turn <= len(turns) or not 1 <= item.field <= len(states):
            continue
        state, turn = states[item.field - 1], turns[item.turn - 1]
        card, source = state.card, state.source
        predicate = canonical_predicate(card.predicate)
        if (turn.turn_index, predicate) in decided:
            continue
        slot = (turn.turn_index, card.subject, card.scope, predicate)
        retained.add(slot)
        value = item.value_now.strip()
        event = item.event
        basis = _new_quote(item.evidence, turn, value)
        if event == "no_update" or not basis or (predicate == "lives_in" and non_residence(turn.text, basis)):
            continue
        if not value or value not in turn.text:
            # A multilingual reviewer can correctly identify the event but
            # translate the value. Require an independent, source-only recovery.
            if event != "report_error" or review_calls != 1:
                continue
            reading = _read_timeline(backend, cfg, turn, UPDATE_PREDICATES[predicate], fast_fail)
            review_calls += 1
            unchanged = _unchanged_reading(reading, turn) if reading else None
            if not unchanged or not literal_value(unchanged[0], basis):
                continue
            value, basis = unchanged
        if same_fact(predicate, value, predicate, card.value) or _bare_substitution(state, turn, value):
            continue
        # Re-read a proposed change independently of the old report and the
        # proposed answer. A source-backed account can describe a mistake in a
        # report or a short stay even when the initial event label says change.
        if event == "life_change" and review_calls == 1:
            reading = _read_timeline(backend, cfg, turn, UPDATE_PREDICATES[predicate], fast_fail)
            review_calls += 1
            if reading:
                past, today = reading.past_answer.strip(), reading.today_answer.strip()
                if not past and not today:
                    continue
                if today and today in turn.text and same_fact(predicate, today, predicate, card.value):
                    # A claimed reversal of the time points needs evidence for
                    # the distinct past value before vetoing a grounded change.
                    past_basis = _new_quote(reading.past_evidence, turn, past)
                    if (not past or same_fact(predicate, past, predicate, today)
                            or (past_basis and literal_value(past, past_basis))):
                        continue
                unchanged = _unchanged_reading(reading, turn)
                if unchanged and fact_tokens(unchanged[0]) == fact_tokens(value):
                    event, basis = "report_error", unchanged[1]
        # IDs, speaker, field, scope and evidence come from the selected rows,
        # never from a language model. Check the same incumbent again at commit.
        effective_on = ""
        if (event == "life_change" and item.effective_quote and item.effective_quote in turn.text
                and (basis in item.effective_quote or item.effective_quote in basis)):
            days = {normalize_day(f"{y}-{m}-{d}") for y, m, d in re.findall(
                r"(?<!\d)(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})(?:日)?(?!\d)", item.effective_quote)}
            if len(days) == 1:
                effective_on = days.pop()
        raw = {"predicate": predicate, "object": value, "kind": "profile", "date": effective_on,
               "importance": 0.8, "subject": card.subject, "scope": card.scope,
               "quote": turn.text.strip(), "intent_quote": basis,
               "update_intent": "change" if event == "life_change" else "correction",
               "source_ids": [turn.source_id],
               "previous_source_id": source.source_id,
               "supporting_quotes": [{"source_id": source.source_id, "quote": source.text}]}
        atom, _ = ground_atom(raw, episode)
        if atom is not None and atom["intent_grounded"]:
            atom["reviewed_incumbent"] = (card.id, card.value)
            atom["reviewed_source"] = (source.message_id, source.start, source.end)
            retained.discard(slot)
            replacements.append(atom)
    return replacements, retained, review_calls
