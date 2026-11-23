"""Resolve an ambiguous profile update against a small set of source-backed incumbents."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import Literal

from pydantic import BaseModel, Field

from lmem.llm.client import remaining_request_budget
from lmem.memory.grounding import ground_atom
from lmem.memory.input_pipeline import SourceSpan, estimate_tokens, slice_span
from lmem.memory.schema import MemoryCard, canonical_predicate, fact_tokens, same_fact


UPDATE_PREDICATES = {
    "lives_in": "Where does the speaker actually live?",
    "job": "What occupation does the speaker personally work in?",
    "salary": "What salary does the speaker personally earn?",
    "weight": "What is the speaker's own weight?",
    "followers_count": "How many followers does the speaker have?",
    "subscribers_count": "How many subscribers does the speaker have?",
}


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


def literal_value(value: str, text: str) -> bool:
    tokens, words = fact_tokens(value), fact_tokens(text)
    if not tokens:
        return False
    if any(words[i:i + len(tokens)] == tokens for i in range(len(words))):
        return True
    return any("\u3400" <= c <= "\u9fff" for c in value) and value.casefold() in text.casefold()


def _bare_substitution(state, turn, value):
    old, new = state.source.text.casefold(), turn.text.casefold()
    old_value, new_value = state.card.value.casefold(), value.casefold()
    if old.count(old_value) != 1 or new.count(new_value) != 1:
        return False
    old_prefix, _, old_suffix = old.partition(old_value)
    new_prefix, _, new_suffix = new.partition(new_value)
    return (fact_tokens(old_prefix), fact_tokens(old_suffix)) == (fact_tokens(new_prefix), fact_tokens(new_suffix))


def _resolved_fields(states, atoms):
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
        prior_cited = any(ref["evidence_kind"] == "supporting" and ref["source_id"] == state.source.source_id
                          for ref in atom["source_refs"])
        if (len(conclusions) > 1 or
                (atom["update_intent"] == "confirmation"
                 and not same_fact(predicate, atom["object"], predicate, state.card.value)) or
                (atom["update_intent"] == "change" and not prior_cited
                 and not literal_value(state.card.value, atom["intent_quote"]))):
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
    decided, retained = _resolved_fields(states, episode_atoms)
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
    prior = {state.source.source_id: state.source for state in states}
    episode = replace(ep, context_spans=list(prior.values()))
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
    for item in decisions.values():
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
        if not value or value not in turn.text or same_fact(predicate, value, predicate, card.value):
            continue
        if item.event == "no_update":
            continue
        basis = item.evidence.strip()
        if (not basis or basis not in turn.text or fact_tokens(basis) == fact_tokens(value)
                or _bare_substitution(state, turn, value)):
            continue
        # IDs, speaker, field, scope and evidence come from the selected rows,
        # never from a language model. Check the same incumbent again at commit.
        raw = {"predicate": predicate, "object": value, "kind": "profile", "date": "",
               "importance": 0.8, "subject": card.subject, "scope": card.scope,
               "quote": turn.text.strip(), "intent_quote": basis,
               "update_intent": "change" if item.event == "life_change" else "correction",
               "source_ids": [turn.source_id],
               "previous_source_id": source.source_id,
               "supporting_quotes": [{"source_id": source.source_id, "quote": source.text}]}
        atom, _ = ground_atom(raw, episode)
        if atom is not None and atom["intent_grounded"]:
            atom["reviewed_incumbent"] = (card.id, card.value)
            atom["reviewed_source"] = (source.message_id, source.start, source.end)
            retained.discard(slot)
            replacements.append(atom)
    return replacements, retained, 1
