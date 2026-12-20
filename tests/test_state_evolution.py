"""Personal state changes must keep their effective and reporting dates separate."""
from unittest.mock import patch

import pytest

from lmem.memory.schema import Session, Turn
from lmem.memory.strength import DecayConfig
from lmem.runtime import FallbackConfig, ResilienceConfig
from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice


def offline(path=":memory:", *, derived=False):
    return InteractiveMemory(LLMChoice("mock"), EmbedChoice("none"), str(path), derived_only=derived,
                             fallback=FallbackConfig(), resilience=ResilienceConfig(), decay_cfg=DecayConfig(),
                             touch_on_answer=False)


def report(memory, day, text, *, role="user"):
    return memory.ingest_session(Session("report-" + day, day, [Turn(role, text)], "thread"))


def states(memory, day, known=None, *, plans=False):
    pool = memory.store.temporal_cards(day, known)
    return {c.value for c in pool if c.subject == "user" and (
        c.assertion_type == "plan" if plans else c.predicate == "lives_in" and c.assertion_type == "fact")}


@pytest.mark.parametrize("derived", [False, True])
@pytest.mark.parametrize("home,plan,moved,old,new", [
    ("I live in Bath.", "I plan to move to Bristol next month.",
     "I moved from Bath to Bristol on 2025-02-07.", "Bath", "Bristol"),
    ("我住在苏州。", "我计划下个月搬到宁波。", "2025年2月7日，我从苏州搬到了宁波。", "苏州", "宁波"),
])
def test_reported_move_retires_only_the_named_plan_across_reopen(tmp_path, derived, home, plan, moved, old, new):
    path = tmp_path / "home.sqlite3"
    with offline(path, derived=derived) as m, patch.object(m.backend, "complete", wraps=m.backend.complete) as calls:
        report(m, "2025-01-01", home)
        report(m, "2025-01-21", plan)
        assert states(m, "2026-01-01") == {old}
        assert len(states(m, "2025-01-21", plans=True)) == 1
        report(m, "2025-03-03", moved)
        assert [call.kwargs["task"] for call in calls.call_args_list] == ["extract"] * 3
    with offline(path, derived=derived) as m:
        assert states(m, "2025-02-06") == {old}
        assert states(m, "2025-02-07") == {new}
        assert not states(m, "2025-02-07", plans=True)
        assert states(m, "2025-02-09", "2025-03-02") == {old}
        assert len(states(m, "2025-02-09", "2025-03-02", plans=True)) == 1
        for known, expected in (("2025-03-02", old), ("2025-03-03", new)):
            query = dict(valid_at="2025-02-09", known_at=known)
            for items in (m.search("lives_in", **query), m.answer("Where do I live?", **query)["evidence"]):
                assert any(expected in hit["content"] for hit in items)
        current, = m.store.active_slot("user", "personal", "lives_in", "2025-02-07")
        assert current.observed_at == "2025-03-03"
        assert all(c.superseded_by == current.id and c.valid_to == "2025-02-07"
                   for c in m.store.all_cards() if c.id != current.id)
        ref, = m.sources.reference_locations(current.id)
        assert (ref["turn_index"], ref["session_id"]) == (0, "report-2025-03-03")
        assert new in moved[ref["start"]:ref["end"]]
        assert moved not in current.content
        if derived:
            assert not m.store.conn.execute("SELECT 1 FROM source_messages WHERE content<>''").fetchone()


@pytest.mark.parametrize("derived", [False, True])
@pytest.mark.parametrize("start,other,cancel,home,keep", [
    ("我住在无锡，但我计划下周搬到广州。", "我打算搬到广州市天河区。", "我取消了搬到广州的计划。", "无锡", "广州市天河区"),
    ("I live in Lima but I plan to move to York.", "I plan to move to New York.",
     "I cancelled my move to York.", "Lima", "New York"),
])
def test_cancellation_is_not_a_move_or_a_partial_place_match(derived, start, other, cancel, home, keep):
    with offline(derived=derived) as m:
        report(m, "2025-01-01", start)
        report(m, "2025-01-02", other)
        report(m, "2025-01-03", cancel)
        assert states(m, "2025-01-03") == {home}
        assert len(states(m, "2025-01-02", plans=True)) == 2
        remaining, = states(m, "2025-01-03", plans=True)
        assert keep in remaining
        canceled, = [c for c in m.store.all_cards() if c.predicate == "cancelled_move"]
        assert m.sources.reference_locations(canceled.id)[0]["session_id"] == "report-2025-01-03"


@pytest.mark.parametrize("text,first,second", [
    ("On 2025-01-10, I moved to Rio. I relocated to New York on 2025-01-28.", "Rio", "New York"),
    ("我于2025年1月28日搬到了大理。2025年1月10日，我搬到昆明了。", "昆明", "大理"),
])
def test_one_report_multiple_boundaries_in_either_order(text, first, second):
    with offline() as m:
        report(m, "2025-01-01", "I live in York.")
        report(m, "2025-02-01", text)
        assert [states(m, day) for day in ("2025-01-09", "2025-01-10", "2025-01-27", "2025-01-28")] == [
            {"York"}, {first}, {first}, {second}]
        assert states(m, "2025-01-28", "2025-01-31") == {"York"}
        for card in m.store.all_cards():
            if card.value in {first, second}:
                ref, = m.sources.reference_locations(card.id)
                assert card.value in text[ref["start"]:ref["end"]]
                assert (second if card.value == first else first) not in text[ref["start"]:ref["end"]]


@pytest.mark.parametrize("text", [
    "I moved from Hamburg to Bremen.", "I moved to Leipzig on 2025-02-30.",
    "I moved to Leeds on 2025-01-09. I moved to Bath on 2025-01-09.",
    "我姐姐已经搬到了郑州。", "他现在住在郑州。", "朋友建议我搬到上海。", "如果我搬到了武汉，会更方便吗？",
    "I moved to Montreal temporarily.", "I might move to Hamburg.",
])
def test_uncertain_or_inconsistent_transition_cannot_close_a_fact(text):
    with offline() as m:
        report(m, "2025-01-01", "I live in Dresden.")
        report(m, "2025-03-01", text)
        assert states(m, "2025-04-01") == {"Dresden"}
        assert not any(c.superseded_by for c in m.store.all_cards())


@pytest.mark.parametrize("text", ["I plan to move to Perth.", "I cancelled my move to Perth.",
                                  "My brother moved to Perth.", "You suggested I move to Perth."])
def test_incorrect_model_change_label_cannot_promote_a_nonassertion(text):
    with offline() as m:
        report(m, "2025-01-01", "I live in Auckland.")
        session = Session("typed", "2025-02-01", [Turn("user", text)])
        atom = dict(predicate="lives_in", object="Perth", kind="profile", quote="Perth",
                    date="", importance=0.9, update_intent="change", intent_grounded=True, intent_quote=text)
        result = m.atoms.apply_atoms_with_stats(session, [atom], semantic_updates=True)
        assert not result.superseded and states(m, session.date) == {"Auckland"}


def test_correction_of_a_completed_move_preserves_the_boundary_and_earlier_knowledge():
    with offline() as m:
        report(m, "2025-01-01", "I live in Hull.")
        report(m, "2025-01-20", "I confirm: I moved to Nork on 2025-01-14.")
        report(m, "2025-01-26", "I misspoke: I live in York, not Nork.")
        assert states(m, "2025-01-13") == {"Hull"}
        assert states(m, "2025-01-15", "2025-01-22") == {"Nork"}
        assert states(m, "2025-01-15", "2025-01-26") == {"York"}
        assert {c.value for c in m.store.candidate_cards("HISTORY")} == {"York", "Hull"}
        assert any(c.value == "Nork" and c.corrected_by for c in m.store.all_cards())


def test_repeated_plans_each_keep_their_own_cancellation_and_evidence():
    with offline() as m:
        report(m, "2025-01-01", "I live in Derby.")
        for month in ("02", "03"):
            report(m, f"2025-{month}-01", "I am moving to Leeds next month.")
            report(m, f"2025-{month}-05", "I decided not to move to Leeds.")
            assert len(states(m, f"2025-{month}-04", plans=True)) == 1
            assert not states(m, f"2025-{month}-05", plans=True)
        assert states(m, "2025-04-01") == {"Derby"}
        plans = [c for c in m.store.all_cards() if c.assertion_type == "plan"]
        assert len({plan.superseded_by for plan in plans}) == 2
        for plan in plans:
            cancel = m.store.get(plan.superseded_by)
            assert plan.valid_to == cancel.valid_from
            assert m.sources.reference_locations(cancel.id)[0]["session_id"] == cancel.session_id
