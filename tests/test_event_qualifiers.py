"""Calendar binding across actions. The examples use no external fixtures or model."""
import pytest

from lmem.memory.events import EventFrame, event_time, retain_time_labels
from lmem.memory.grounding import contextual_episodes
from lmem.memory.schema import Session, Turn
from systems.write import _event_fields, _ground_event


def _calendar(text, quote, when="", proposed=""):
    frame = EventFrame.from_fields("delivery", [], when)
    return event_time(frame, "2028-03-01", text, quote, proposed)


@pytest.mark.parametrize("text,quote,explicit,other,expected", [
    ("I printed it yesterday and I mailed it today.", "printed", "yesterday", "today", "2028-02-29"),
    ("I printed it yesterday and I mailed it today.", "mailed", "today", "yesterday", "2028-03-01"),
    ("我昨天打印并且我前天签字。", "签字", "前天", "昨天", "2028-02-28"),
    ("她今天报到而且我上个月离职。", "离职", "上个月", "今天", "2028-02"),
    ("The day before yesterday I registered and then she called yesterday.", "called", "yesterday",
     "the day before yesterday", "2028-02-29"),
])
def test_coordination_preserves_one_date_per_action(text, quote, explicit, other, expected):
    assert _calendar(text, quote, explicit) == _calendar(text, quote) == expected
    assert not _calendar(text, quote, other, "2028-03-01")


@pytest.mark.parametrize("text,quote,when,proposed", [
    ("I submitted the letter by November 4.", "submitted", "", "2027-11-04"),
    ("I reviewed tomorrow's passenger manifest.", "reviewed", "tomorrow", "2028-03-02"),
    ("I bought tea for yesterday's party.", "bought", "yesterday", "2028-02-29"),
    ("She reserved a slot for tomorrow.", "reserved", "tomorrow", "2028-03-02"),
    ("他翻阅了昨天的档案。", "翻阅", "昨天", "2028-02-29"),
    ("我把会议推迟至明天。", "推迟", "明天", "2028-03-02"),
    ("我收到了8月2日的简报。", "收到", "", "2027-08-02"),
    ("I entered 7/8 of the data.", "entered", "", "2027-07-08"),
    ("I may adjust the plan.", "adjust", "", "2028-05"),
    ("I attended on 11/2.", "attended", "", "2027-11-02"),
    ("I attended on April 31st.", "attended", "", "2027-04-31"),
    ("I logged it yesterday and amended it today.", "logged", "today", "2028-03-01"),
])
def test_do_not_assign_a_bound_a_fraction_or_a_neighboring_date(text, quote, when, proposed):
    assert not _calendar(text, quote, when, proposed)


@pytest.mark.parametrize("text,quote,expected", [
    ("We signed in Aug. 2020.", "signed", "2020-08"),
    ("They enrolled in December, 2021.", "enrolled", "2021-12"),
    ("我于二〇二六年十二月出发。", "出发", "2026-12"),
    ("她在2020年9月14日搬家。", "搬家", "2020-09-14"),
    ("I paid on Feb. 29, 2024.", "paid", "2024-02-29"),
    ("I paid the day before yesterday.", "paid", "2028-02-28"),
    ("I finished in 4 months.", "finished", ""),
])
def test_exact_statement_controls_precision(text, quote, expected):
    assert _calendar(text, quote) == expected


@pytest.mark.parametrize("text,quote,expected", [
    ("I left the pier at 16:03.", "left", ("clock=16:03",)),
    ("I checked out at 7:30 AM.", "checked out", ("clock=7:30 am",)),
    ("我昨天晚上8点半完成了交接。", "完成", ("时刻=晚上8点半",)),
    ("We ran on 8/2 at 06:17.", "ran", ("when=8/2", "clock=06:17")),
    ("我3月12日领取了证书。", "领取", ("时间=3月12日",)),
    ("I booked a tour for tomorrow at 12:30.", "booked", ()),
    ("He works at 09:30–12:00.", "works", ()),
    ("I left at 10 am and arrived at 11 am.", "left", ()),
    ("I received the gift. We ran at 10:40.", "received", ()),
    ("I arrived at 7:15 UTC.", "arrived", ()),
    ("她晚上九点归还了。", "归还", ("时刻=晚上九点",)),
    ("我下午两点四十分交接。", "交接", ("时刻=下午两点四十分",)),
    ("我下午两点多交接。", "交接", ()),
    ("我把课程改到明天上午10点。", "改到", ()),
    ("The score ended at 30:22.", "ended", ()),
])
def test_clock_labels_are_local_and_do_not_fabricate_calendar_precision(text, quote, expected):
    day = _calendar(text, quote)
    frame = retain_time_labels(EventFrame("item"), text, quote, day)
    assert tuple(a.render() for a in frame.arguments) == expected
    assert retain_time_labels(frame, text, quote, day) == frame


def test_grounded_compact_event_preserves_observed_clock_and_unknown_date():
    session = Session("day", "2028-02-01", [Turn("user", "I departed on 5/6 at 7 pm.")])
    episode, = contextual_episodes(session)
    atom = _event_fields(dict(kind="event", predicate="departed", object="harbor", quote="departed",
                              date="2027-05-06", importance=0.6))
    result, _ = _ground_event(atom, episode)
    assert not result["date"]
    assert result["object"] == "harbor | when=5/6 | clock=7 pm"
    assert EventFrame.restore(result["_event"], result["object"]).when == "5/6"
