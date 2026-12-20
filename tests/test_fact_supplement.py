"""Offline fact publication checks with grounded, synthetic extractor outputs."""

import pytest

from lmem.memory.grounding import contextual_episodes, ground_atom
from lmem.memory.schema import Session, Turn
from lmem.memory.store import MemoryStore
from systems.write import AtomStore


def publish(writer, text, predicate, value, *, quote="", sid="s", date="2025-04-01",
            kind="other", when="", status="fact", pending=None, **more):
    session = Session(sid, date, [Turn("user", text)])
    raw = dict(predicate=predicate, object=value, kind=kind, quote=quote or text, date=when,
               assertion_type=status, **more)
    atom, reason = ground_atom(raw, contextual_episodes(session)[0])
    assert atom, reason
    return writer.apply_atoms_with_stats(session, [atom], semantic_updates=True, deferred_inputs=pending)


@pytest.mark.parametrize("quote,extra,predicate,value,other", [
    ("I visited Granada.", "I visited Seville.", "visited", "Granada", "Seville"),
    ("我喜欢爵士乐。", "我喜欢陶艺。", "likes", "爵士乐", "陶艺"),
    ("I live in Bremen.", "I use Vim.", "lives_in", "Bremen", "Vim"),
    ("我住在大理。", "我喜欢游泳。", "lives_in", "大理", "游泳"),
])
def test_complete_independent_statement_is_supplemented_once(quote, extra, predicate, value, other):
    text = quote + " " + extra
    with MemoryStore() as store:
        writer = AtomStore(store, guard_updates=True)
        attrs = dict(update_intent="statement") if predicate == "lives_in" else {}
        for _ in range(2):
            publish(writer, text, predicate, value, quote=quote, **attrs)
        cards = store.all_cards()
        assert sorted(c.value for c in cards) == sorted([value, other])
        supplemental = next(c for c in cards if c.value == other)
        ref, = writer.sources.evidence_for(supplemental.id)
        assert text[ref["start"]:ref["end"]] == extra.rstrip(".。")
        assert all(extra not in c.content and quote not in c.content for c in cards)


@pytest.mark.parametrize("rest", [
    "I like coffee, tea and biscuits.", "I like coffee, if it is mild.",
    "I like coffee and my friend likes tea.", "I like jazz.", "I like coffee?",
    "I like painting and she likes pottery.",
])
def test_no_extra_card_from_split_list_condition_mixed_subject_or_same_value(rest):
    with MemoryStore() as store:
        writer = AtomStore(store, guard_updates=True)
        publish(writer, "I like jazz. " + rest, "likes", "jazz", quote="I like jazz.")
        assert [c.value for c in store.all_cards()] == ["jazz"]


@pytest.mark.parametrize("text,predicate,value,status,condition", [
    ("I don't like jazz.", "likes", "jazz", "negated", ""),
    ("我打算去看展，如果朋友有时间。", "visit", "展览", "conditional", "朋友有时间"),
])
def test_another_predicate_cannot_strip_qualifiers_from_the_same_evidence(
        text, predicate, value, status, condition):
    with MemoryStore() as store:
        publish(AtomStore(store, guard_updates=True), text, predicate, value,
                status=status, condition=condition)
        card, = store.all_cards()
        assert (card.predicate, card.assertion_type, card.condition) == (predicate, status, condition)


def test_distinct_speakers_need_their_own_evidence():
    text = "My sister likes tea. I like tea."
    with MemoryStore() as store:
        writer = AtomStore(store, guard_updates=True)
        publish(writer, text, "likes", "tea", quote="My sister likes tea.", subject="sister")
        assert {c.subject: writer.sources.evidence_for(c.id)[0]["quote"] for c in store.all_cards()} == {
            "sister": "My sister likes tea.", "user": "I like tea"}


def test_update_slots_pending_and_derived_only_remain_protected():
    text = "I live in Bremen. I work as a pilot. I like chess."
    for derived, pending, expected in [
        (False, None, {"Bremen", "chess"}),
        (False, [dict(semantic_turn=0, quote="pilot")], {"Bremen"}),
        (True, None, {"Bremen"}),
    ]:
        with MemoryStore() as store:
            writer = AtomStore(store, guard_updates=True, derived_only=derived)
            publish(writer, text, "lives_in", "Bremen", quote="I live in Bremen.",
                    update_intent="statement", pending=pending)
            assert {c.value for c in store.all_cards()} == expected


def test_distinct_occurrence_in_one_turn_keeps_the_right_day():
    first = "I ran 5 km on 2025-03-02."
    with MemoryStore() as store:
        writer = AtomStore(store, guard_updates=True)
        for _ in range(2):
            publish(writer, first + " I ran 5 km on 2025-03-15.", "ran", "5 km",
                    kind="event", quote=first, when="2025-03-02")
        assert sorted(c.event_time for c in store.all_cards()) == ["2025-03-02", "2025-03-15"]


@pytest.mark.parametrize("status,kinds", [
    ("negated", ("other", "other")), ("plan", ("other", "other")),
    ("fact", ("event", "other")), ("fact", ("other", "event")),
])
def test_distinct_explicit_dates_survive_kind_drift_and_replay(status, kinds):
    with MemoryStore() as store:
        writer = AtomStore(store, guard_updates=True)
        for index, kind in enumerate(kinds):
            day = f"2025-03-0{index + 1}"
            action = {"negated": "没乘坐", "plan": "计划乘坐", "fact": "乘坐了"}[status]
            for _ in range(2):
                publish(writer, f"我在{day}{action}高铁。", "travel_by", "高铁", sid=day,
                        kind=kind, when=day, status=status)
        assert sorted(c.event_time for c in store.all_cards()) == ["2025-03-01", "2025-03-02"]
        assert all(c.assertion_type == status for c in store.all_cards())


def test_single_state_and_undated_repetitions_still_deduplicate():
    with MemoryStore() as store:
        writer = AtomStore(store, guard_updates=True)
        for day in ("2025-03-01", "2025-03-02"):
            publish(writer, "I live in Bremen.", "lives_in", "Bremen", sid=day, kind="profile",
                    when=day, date=day, update_intent="statement")
            publish(writer, "I like tea.", "likes", "tea", sid="t" + day, kind="preference", date=day)
        assert sorted(c.value for c in store.all_cards()) == ["Bremen", "tea"]
