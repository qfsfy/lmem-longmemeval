"""Keep a detached timestamp with its own action after the turn has expired."""

import pytest

from lmem.memory.events import Argument, EventFrame, reconcile_event
from lmem.memory.grounding import contextual_episodes
from lmem.memory.schema import Session, Turn
from systems.write import _event_fields, _ground_event

REPORT = "2028-03-01"
EVENT = EventFrame("equipment")


def _resolve(text, anchor, frame=EVENT):
    return reconcile_event(frame, REPORT, text, anchor, "", max_chars=300)


@pytest.mark.parametrize("text,anchor,day,clock", [
    ("昨天上午九点，我检查了设备。", "检查", "2028-02-29", "上午九点"),
    ("上周五，下午两点整，我们检查了设备。", "我们检查", "2028-02-25", "下午两点"),
    ("前天早上８：０５，我清点设备。", "清点", "2028-02-28", "早上8:05"),
    ("昨晚八點一刻，他送回了设备。", "送回", "2028-02-29", "昨晚八點一刻"),
    ("下午四点钟，她们签收了设备。", "签收", "", "下午四点"),
    ("那批设备到了。明早9:15，我会清点。", "清点", "2028-03-02", "明早9:15"),
    ("At 10:45, we delivered the package.", "we delivered", "", "10:45"),
    ("At 6 a.m. yesterday, I checked the pump.", "checked", "2028-02-29", "6 am"),
    ("Yesterday, at 1:00 p.m., she filed it.", "filed", "2028-02-29", "1:00 pm"),
    ("At 18:30 last week on Friday, I signed.", "signed", "2028-02-25", "18:30"),
    ("Tomorrow at 4 pm, I will deliver it.", "deliver", "2028-03-02", "4 pm"),
    ("On February 29, 2024 at 2 pm, they left.", "left", "2024-02-29", "2 pm"),
    ("We closed. At 7:30 pm today, I left.", "left", REPORT, "7:30 pm"),
])
def test_introductory_clock_is_attached_to_the_first_action(text, anchor, day, clock):
    frame, occurrence = _resolve(text, anchor)
    assert occurrence == day
    assert frame.arguments == (Argument("clock" if clock.isascii() else "时刻", clock),)
    assert _resolve(text, anchor, frame) == (frame, day)


@pytest.mark.parametrize("text,anchor", [
    ("他昨天上午九点离场，我到场。", "到场"),
    ("昨天上午九点，我检查了他搬运的设备。", "搬运"),
    ("昨晚十点，他们说我检查了设备。", "检查"),
    ("昨天上午九点，我先到场，随后他们离开。", "离开"),
    ("我昨天签收，下午四点，他搬走了箱子。", "搬走"),
    ("昨天上午九点以后，我归还了设备。", "归还"),
    ("昨天上午九点到十点，我清点设备。", "清点"),
    ("昨天上午九点左右，我签收了设备。", "签收"),
    ("大约昨晚七点半，我们见面了。", "见面"),
    ("北京时间今天上午九点，他们交接。", "交接"),
    ("我收到邮件。今天上午八点，我核对，下午三点我再次核对。", "核对"),
    ("Yesterday at 7 pm, we examined what she bought.", "bought"),
    ("At 10:30 a.m. yesterday, I reviewed the log she sent.", "sent"),
    ("Yesterday at 9 am, I arrived, then I left.", "left"),
    ("I arrived at 9 am, yesterday at 6 pm, she signed.", "signed"),
    ("At 1:00 pm or earlier, I borrowed it.", "borrowed"),
    ("At 2 p.m. UTC, we measured it.", "measured"),
    ("Before yesterday at 7 pm, I delivered it.", "delivered"),
    ("At 9:00 am–11:00 am, I attended class.", "attended"),
    ("Departure example, e.g. yesterday at 6 pm, we departed.", "departed"),
    ("She left yesterday at 10 a.m. I delivered it.", "delivered"),
    ("At 7 p.m.\nYesterday he arrived. I delivered it.", "delivered"),
])
def test_no_loan_from_a_different_or_qualified_clock(text, anchor):
    assert _resolve(text, anchor) == (EVENT, "")


def test_missing_clock_never_dates_an_ambiguous_weekday():
    frame, day = _resolve("Last Friday at 2 pm, I signed.", "signed")
    assert not day
    assert frame.arguments == (Argument("when", "last friday"), Argument("clock", "2 pm"))


def test_extracted_values_and_first_predicate_agree_after_grounding():
    session = Session("s", REPORT, [Turn("user", "昨天上午九点，我检查了仪表。")])
    episode, = contextual_episodes(session)
    atom = _event_fields(dict(kind="event", predicate="inspected", object="仪表", quote="我检查",
                              fields=["owner=本人"], when="昨天", date="", importance=0.6))
    result, reason = _ground_event(atom, episode)
    assert result, reason
    frame = EventFrame.restore(result["_event"], result["object"])
    assert frame.focus == "仪表" and result["date"] == "2028-02-29"
    assert frame.arguments == (Argument("时间", "昨天"), Argument("owner", "本人"), Argument("时刻", "上午九点"))
