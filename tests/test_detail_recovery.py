"""Writing-time binding checks using fresh, public-domain examples."""
import json
from dataclasses import replace

import pytest

from lmem.config import ModelConfig
from lmem.llm.client import Completion
from lmem.memory.grounding import contextual_episodes, ground_atom
from lmem.memory.input_pipeline import build_episodes, format_episode
from lmem.memory.schema import MemoryCard, Session, Turn
from lmem.memory.sources import SourceRepository
from lmem.memory.store import MemoryStore
from systems.write import (CompactAtomOut, CompactReferencedAtomOut, _extraction_budget, _ground_with_context,
                           extract_atoms_with_status)


def _claim(quote, sources=(), **attrs):
    return dict(predicate="delivered", kind="event", object="panels | qty=12",
                quote=quote, importance=0.7, date="", source_ids=list(sources), **attrs)


def _session():
    return Session("daily", "2026-03-12", [
        Turn("user", "I gave Ema 12 panels from the first delivery."),
        Turn("assistant", "You could order 12 panels for the next delivery."),
        Turn("user", "She returned 2 of them yesterday, 3 days after that delivery.")],
        context=[Session("earlier", "2026-03-01", [Turn("user", "A separate order was 4 panels.")])])


def test_same_quantity_two_roles_requires_explicit_new_turn():
    ep, = contextual_episodes(_session())
    assert ground_atom(_claim("12 panels"), ep)[1] == "ambiguous_speaker"
    for i, speaker in enumerate(("user", "assistant")):
        atom, reason = ground_atom(_claim("12 panels", [f"T{i}"]), ep)
        assert reason == "supported_quote"
        assert atom["subject"] == speaker and atom["turn_start"] == i
        assert atom["assertion_type"] == ("fact" if i == 0 else "assistant_statement")
        assert atom["source_ids"] == [ep.spans[i].source_id]
        ref, = atom["source_refs"]
        assert ep.spans[i].text[ref["start"]:ref["end"]] == "12 panels"


@pytest.mark.parametrize("anchor,handles,reason", [
    ("4 panels", ["T0"], "unsupported_quote"),
    ("12 panels", ["T2"], "unsupported_quote"),
    ("12 panels", ["T-1"], "unknown_source"),
    ("12 panels", ["T999"], "unknown_source"),
    ("12 panels", ["T0", "T1"], "ambiguous_speaker"),
    ("12 panels", ["T0", "bogus"], "unknown_source"),
])
def test_turn_handle_never_bypasses_literal_or_role_checks(anchor, handles, reason):
    ep, = contextual_episodes(_session())
    assert ground_atom(_claim(anchor, handles), ep) == (None, reason)


def test_turn_reference_has_exact_separate_antecedent():
    ep, = contextual_episodes(_session())
    raw = _claim("returned 2", ["T2"], supporting_quotes=[dict(source_id="T0", quote="gave Ema")])
    raw.update(subject="Ema", predicate="returned", date="2026-03-11",
               object="panels | qty=2 | 3 days after first delivery")
    atom, _ = ground_atom(raw, ep)
    assert atom["turn_start"] == atom["turn_end"] == 2
    assert atom["source_ids"] == [ep.spans[2].source_id, ep.spans[0].source_id]
    assert atom["time_precision"] == "day" and atom["date"] == "2026-03-11"
    assert atom["object"] == raw["object"]
    raw["supporting_quotes"][0]["source_id"] = "T1"
    assert ground_atom(raw, ep)[1] == "unsupported_context_quote"


def test_handle_is_unavailable_for_disjoint_fragments_of_one_turn():
    ep, = contextual_episodes(_session())
    ep = replace(ep, spans=[*ep.spans, replace(ep.spans[0], source_id="other")])
    assert ground_atom(_claim("12 panels", ["T0"]), ep)[1] == "unknown_source"


def test_rejections_are_counted_without_saving_text():
    class Backend:
        def complete(self, *, schema, user, **kwargs):
            assert "id=T0" in user and "id=T2" in user
            values = [_claim("12 panels", ["T0"]), _claim("12 panels"),
                      _claim("PRIVATE_ANCHOR", ["T0"]), _claim("12 panels", ["T8"])]
            data = schema(atoms=values)
            return Completion(data=data, text=data.model_dump_json())

    result = extract_atoms_with_status(Backend(), ModelConfig(), _session())
    assert result.detail["rejected_atoms"] == 3 and len(result.atoms) == 1
    assert result.detail["rejection_reasons"] == {
        "ambiguous_speaker": 1, "unsupported_quote": 1, "unknown_source": 1}
    assert "PRIVATE_ANCHOR" not in json.dumps(result.detail)


def test_turn_handles_do_not_change_raw_text_or_the_source_archive():
    session = Session("a", "2026-01-01", [Turn("user", "Literal header [source=x chars=0:4]")])
    ep, = contextual_episodes(session)
    assert "id=T0" in format_episode(ep, turn_handles=True)
    assert "chars=0:" in format_episode(ep) and "id=T0" not in format_episode(ep)
    assert format_episode(ep, turn_handles=True).endswith(session.turns[0].content)


def test_dense_turns_get_more_room_without_unbounded_output():
    def budget(n, content, floor=800):
        s = Session("a", "2026-01-01", [Turn("user", content) for _ in range(n)])
        ep = contextual_episodes(s)[0]
        return _extraction_budget(ep, format_episode(ep), floor)

    assert budget(1, "Hello") == 800
    assert budget(4, "4 kg at £15, 2 kg at £8.") > 800
    assert budget(40, "4 kg at £15, 2 kg at £8.") == 4096
    assert budget(1, "Hello", 5000) == 5000


def test_rich_reply_allowance_does_not_increase_compact_requests():
    session = Session("budget", "2026-01-01", [Turn("user", "Small fact.") for _ in range(8)])
    ep, = contextual_episodes(session)
    dialogue = format_episode(ep, turn_handles=True)
    assert _extraction_budget(ep, dialogue, 800) == 8 * 144
    assert _extraction_budget(ep, dialogue, 800, detailed_events=True) == 8 * 208


def test_retry_orders_by_capture_and_excludes_subsequent_replies():
    with MemoryStore(":memory:") as db:
        repo = SourceRepository(db)
        for sid in ("z", "a", "now", "after"):
            s = Session(sid, "2026-09-17", [Turn("user", "Item " + sid)], conversation_id="thread")
            episodes = build_episodes(s)
            repo.capture(s, episodes)
            if sid == "now":
                current = s
            if sid == "after":
                repo.defer(s, [dict(quote="Item after", reason="defer")])
                db.add_card(MemoryCard("atom", "Item after", session_id=sid, id="later",
                                       observed_at=s.date, valid_from=s.date))
                span = episodes[0].spans[0]
                repo.record_evidence("later", [dict(source_id=span.source_id, session_id=sid,
                                                   start=0, end=span.end)])
        assert [span.session_id for span in repo.context_for(current)] == ["z", "a"]
        assert not repo.lookup("item", current, card_ids=["later"])


def _pair(i, name):
    return str(i), json.dumps(dict(subject="user", value=name))


@pytest.mark.parametrize("ids", [[], ["T0"], ["T0", "F0"], ["T0", "F1", "F0"]])
def test_multi_entity_claim_binds_missing_and_partial_references(ids):
    ep, = contextual_episodes(Session("b", "2026-09-17", [
        Turn("user", "I moved 4 crates from the first truck to the other.")]))
    hints = [_pair(0, "Topaz van | year=2021"), _pair(1, "Sienna van")]
    raw = _claim("moved 4 crates", ids)
    raw["object"] = "4 crates | from=Topaz van | to=Sienna van"
    atom, _ = _ground_with_context(raw, ep, hints)
    assert set(atom["_fact_dependencies"]) == set(hints)


def test_contradictory_or_ambiguous_reference_is_not_guessed():
    ep, = contextual_episodes(Session("b", "2026-09-17", [Turn("user", "她借走两箱。")]))
    hints = [_pair(0, "赵可"), _pair(1, "孟雪")]
    raw = _claim("借走两箱", ["T0", "F0"], subject="孟雪")
    assert _ground_with_context(raw, ep, hints) == (None, "conflicting_antecedent")
    raw["source_ids"] = ["T0"]
    hints.append(_pair(2, "孟雪 | 负责后勤"))
    assert _ground_with_context(raw, ep, hints) == (None, "ambiguous_antecedent")
    raw["source_ids"].append("F2")
    assert _ground_with_context(raw, ep, hints)[0]["_fact_dependencies"] == [hints[2]]


def test_independently_named_or_substring_entity_has_no_inferred_dependency():
    ep, = contextual_episodes(Session("x", "2026-09-17", [Turn("user", "Anna took 4 boxes.")]))
    raw = _claim("4 boxes", ["T0"], subject="Anna")
    atom, _ = _ground_with_context(raw, ep, [_pair(0, "Ann"), _pair(1, "Anna")])
    assert "_fact_dependencies" not in atom


def test_antecedent_handle_never_substitutes_for_the_new_quote_or_leaks_to_storage():
    ep, = contextual_episodes(Session("b", "2026-09-17", [Turn("user", "I returned it Tuesday.")]))
    first = _pair(0, "Atlas trailer")
    item = _claim("returned it", antecedents=["F0"])
    item["object"] = "Atlas trailer | returned Tuesday"
    atom, _ = _ground_with_context(item, ep, [first])
    assert atom["_fact_dependencies"] == [first]
    assert atom["source_ids"] == [ep.spans[0].source_id]
    assert atom["source_refs"][0]["quote"] == "returned it"
    duplicate = dict(item, antecedents=["F0", "F0"])
    assert _ground_with_context(duplicate, ep, [first])[0]["_fact_dependencies"] == [first]
    assert _ground_with_context(dict(item, quote="Atlas trailer"), ep, [first])[1] == "unsupported_quote"
    assert _ground_with_context(dict(item, antecedents=["F8"]), ep, [first])[1] == "unknown_antecedent"
    assert _ground_with_context(dict(item, antecedents=["F0"] * 9), ep, [first])[1] == "invalid_antecedents"
    assert _ground_with_context(item, ep, [])[1] == "unknown_antecedent"


def test_only_extractions_with_prior_facts_pay_for_the_reference_field():
    seen = []

    class Backend:
        def complete(self, *, schema, user, **kwargs):
            seen.append((schema, user))
            data = schema(atoms=[])
            return Completion(data=data, text=data.model_dump_json())

    sample = _session()
    hint = _pair(0, "Ferry booking")
    for hints in ((), (hint,)):
        extract_atoms_with_status(Backend(), ModelConfig(), sample, fact_context=hints)
    assert seen[0][0] is CompactAtomOut and "Ferry booking" not in seen[0][1]
    assert seen[1][0] is CompactReferencedAtomOut and "Ferry booking" in seen[1][1]
    assert "antecedents" not in json.dumps(CompactAtomOut.model_json_schema())
    assert "antecedents" in json.dumps(CompactReferencedAtomOut.model_json_schema())
