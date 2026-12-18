"""A rejected calendar date must not be asserted again by the event projection."""

import pytest

from lmem.memory.events import Argument, EventFrame, reconcile_event
from lmem.memory.grounding import contextual_episodes
from lmem.memory.schema import Session, Turn
from systems.write import _event_fields, _ground_event


def _ground(text, quote, when, proposed="", fields=()):
    session = Session("one", "2028-03-01", [Turn("user", text)])
    (episode,) = contextual_episodes(session)
    atom = _event_fields(
        dict(
            kind="event",
            predicate="returned",
            object="archive",
            quote=quote,
            when=when,
            fields=list(fields),
            date=proposed,
            importance=0.6,
        )
    )
    result, reason = _ground_event(atom, episode)
    assert result, reason
    return result, EventFrame.restore(result["_event"], result["object"])


@pytest.mark.parametrize(
    "text,quote,wrong,correct",
    [
        ("I returned it yesterday.", "returned", "2028-03-01", "2028-02-29"),
        ("Yesterday, I returned it.", "returned", "two days ago", "2028-02-29"),
        ("I bought it today, but returned it yesterday.", "returned", "today", "2028-02-29"),
        ("I returned it on February 29, 2024.", "returned", "2023-02-28", "2024-02-29"),
        ("I returned it two days ago.", "returned", "yesterday", "2028-02-28"),
        ("我昨天归还资料，今天完成审计。", "归还", "今天", "2028-02-29"),
        ("今天打印，不过我前天已归还资料。", "归还", "2028-03-01", "2028-02-28"),
        ("我今天归还资料。", "归还", "前天", "2028-03-01"),
    ],
)
@pytest.mark.parametrize("top", ["", "2028-03-01", "2028-02-29"])
def test_conflicting_occurrence_cannot_survive_in_value(text, quote, wrong, correct, top):
    result, frame = _ground(text, quote, wrong, top, fields=("operator=Lee", "operator=Rin"))
    assert result["date"] == correct and result["time_precision"] == "day"
    assert wrong not in frame.render()
    assert frame.arguments == (Argument("operator", "Lee"), Argument("operator", "Rin"))


@pytest.mark.parametrize(
    "text,quote,when",
    [
        ("I returned it yesterday.", "returned", "yesterday"),
        ("I returned it two days ago.", "returned", "2 days before 2028-03-01"),
        ("I returned it two days after the inspection.", "returned", "2 days after the inspection"),
        ("I returned it on the fifth day of the trip.", "returned", "day 5 of trip"),
        ("I returned it by yesterday.", "returned", "2028-02-27"),
        ("I returned it yesterday and mailed the receipt.", "returned", "2028-02-29"),
        ("I returned it yesterday, or maybe two days ago.", "returned", "yesterday"),
        ("I returned it last month.", "returned", "February 2028"),
        ("I returned a ticket for tomorrow.", "returned", "2028-02-28"),
        ("我两个月前归还资料。", "归还", "2028-01"),
        ("我昨天归还资料。", "归还", "2028-02-29"),
        ("我在交货三天后归还资料。", "归还", "交货三天后"),
    ],
)
def test_compatible_qualified_or_unchecked_times_are_not_silently_removed(text, quote, when):
    _, frame = _ground(text, quote, when, fields=("deadline=2028-03-19", "start=2028-01-01"))
    assert frame.when == when
    assert frame.arguments[-2:] == (Argument("deadline", "2028-03-19"), Argument("start", "2028-01-01"))


def test_date_property_in_compact_format_does_not_conflict_with_occurrence():
    session = Session("t", "2028-03-01", [Turn("user", "I returned it yesterday.")])
    (episode,) = contextual_episodes(session)
    atom = _event_fields(
        dict(
            kind="event",
            predicate="returned",
            object="archive | date=2028-03-01 | fee=£15 | start=2028-02-28",
            quote="returned",
            date="2028-02-29",
            importance=0.6,
        )
    )
    grounded, _ = _ground_event(atom, episode)
    assert grounded["date"] == "2028-02-29"
    assert grounded["object"] == "archive | fee=£15 | start=2028-02-28"
    assert EventFrame.restore(grounded["_event"], grounded["object"]).when == ""


@pytest.mark.parametrize(
    "text,anchor",
    [
        ("I returned the documents after the audit yesterday.", "returned"),
        ("I returned a permit issued yesterday.", "returned"),
        ("I returned the material I received yesterday.", "returned"),
        ("I returned the books for yesterday's course.", "returned"),
        ("I returned a ticket they booked yesterday.", "returned"),
        ("I returned the items. Yesterday I returned again.", "returned"),
        ("I returned the parcel on or before yesterday.", "returned"),
        ("我归还了昨天打印的发票。", "归还"),
        ("我前天归还了昨天寄出的物品。", "归还"),
        ("我归还了当天收到的资料，昨天出门了。", "归还"),
    ],
)
def test_no_correction_from_another_action_or_ambiguous_anchor(text, anchor):
    frame = EventFrame.from_fields("parcel", [], "2028-02-26")
    result, day = reconcile_event(frame, "2028-03-01", text, anchor, "", max_chars=2000)
    assert result == frame and not day


def test_new_clock_cannot_reintroduce_a_removed_contradiction_at_the_size_limit():
    frame = EventFrame.from_fields("archive", [], "今天")
    result, date = reconcile_event(
        frame, "2028-03-01", "我昨天晚上8点半归还资料。", "归还", "2028-03-01", max_chars=len(frame.render())
    )
    assert result == EventFrame("archive") and date == "2028-02-29"


def test_repeated_roles_are_checked_together_without_removing_bindings():
    frame = EventFrame.from_fields("receipt", ["when=today", "agent=Alice", "date=today", "agent=Sam"])
    result, date = reconcile_event(
        frame, "2028-03-01", "I returned it yesterday.", "returned", "2028-03-01", max_chars=2000
    )
    assert date == "2028-02-29"
    assert result.arguments == (Argument("agent", "Alice"), Argument("agent", "Sam"))
    assert reconcile_event(
        result, "2028-03-01", "I returned it yesterday.", "returned", date, max_chars=2000
    ) == (result, date)
