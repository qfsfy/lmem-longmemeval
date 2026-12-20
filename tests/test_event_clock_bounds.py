"""A bound on a time of day is not an exact arrival time."""
import pytest

from lmem.memory.events import Argument, EventFrame, reconcile_event

DAY = "2028-03-01"


def resolve(quote, text, value, *, role="clock", extra=(), max_chars=250, linked=False):
    frame = EventFrame("ticket", (Argument("owner", "Ari"), Argument(role, value), *extra))
    changed, day = reconcile_event(frame, DAY, text, quote, "", max_chars=max_chars, linked=linked)
    assert not day
    assert changed.arguments[0] == frame.arguments[0] and changed.arguments[2:] == extra
    assert changed.arguments[1].role == role
    return changed.arguments[1].value


@pytest.mark.parametrize("quote,text,role,clock,expected", [
    ("signed", "I signed by 5 pm.", "time", "5 pm", "by 5 pm"),
    ("I signed", "I signed at around 10:20 a.m.", "clock", "10:20 AM", "around 10:20 am"),
    ("left", "I left no earlier than 8 pm.", "clock", "8pm", "no earlier than 8 pm"),
    ("closed", "She closed not after 21:30.", "clock", "at 21:30", "not after 21:30"),
    ("went home", "They went home not before 11 a.m.", "clock", "11 am", "not before 11 am"),
    ("checked out", "I checked out approximately 9:15 pm.", "clock", "9:15 pm", "approximately 9:15 pm"),
    ("交接", "我下午三点半之前交接。", "时间", "下午三点半", "下午三点半之前"),
    ("delivered", "They delivered by 8 am.", "when", "8 am", "by 8 am"),
    ("签收", "我会大约在上午十点签收。", "时刻", "上午十点", "大约在上午十点"),
    ("离开", "我们最迟在晚上八点半离开。", "钟点", "晚上八点半", "最迟在晚上八点半"),
    ("交付", "我不晚于下午4:15交付。", "时刻", "下午４：１５", "不晚于下午4:15"),
    ("清點", "我們最遲在下午兩點清點。", "時刻", "下午兩點", "最遲在下午兩點"),
    ("出发", "我上午十点一刻以后出发。", "时刻", "上午十点一刻", "上午十点一刻以后"),
    ("检查", "她在中午十二点左右检查。", "时刻", "中午十二点", "中午十二点左右"),
    ("出發", "我凌晨兩點之後出發。", "鐘點", "凌晨兩點", "凌晨兩點之後"),
])
def test_restore_existing_clock_without_losing_the_bound(quote, text, role, clock, expected):
    assert resolve(quote, text, clock, role=role) == expected
    assert resolve(quote, text, expected, role=role) == expected


@pytest.mark.parametrize("quote,text,clock", [
    ("departed", "I departed before about 7 pm.", "7 pm"),
    ("departed", "I departed before 7 pm or after 8 pm.", "7 pm"),
    ("departed", "I departed before 7 p.m. UTC.", "7 pm"),
    ("departed", "I departed before 7 p.m. to 8 p.m.", "7 pm"),
    ("departed", "I departed around 7 p.m. or later.", "7 pm"),
    ("departed", "I departed around 7 p.m. ± 30 min.", "7 pm"),
    ("departed", "I departed before 7 pm?", "7 pm"),
    ("departed", "I departed around 7 pm.", "7 am"),
    ("departed", "I departed around 7 pm.", "6 pm"),
    ("departed", "I departed around 7 pm.", "not before 7 pm"),
    ("departed", "Our pilot arrived before 7 pm. I departed.", "7 pm"),
    ("filed", "I filed the log they sent before 9 am.", "9 am"),
    ("sent", "I sent it by 9 am. She sent her part by 1 pm.", "9 am"),
    ("by 7 pm", "I arrived by 7 pm.", "7 pm"),
    ("签收", "我上午十点签收，下午三点以前交接。", "下午三点"),
    ("转交", "我大约在下午三点以前转交。", "下午三点"),
    ("转交", "她确认我大约在下午三点转交了。", "下午三点"),
    ("转交", "我在北京时间下午三点之前转交。", "下午三点"),
    ("转交", "我们在上午八点或下午三点之前转交。", "下午三点"),
    ("转交", "我预计大约在下午三点转交。", "下午三点"),
    ("查看", "我查看了下午三点以前交接的记录。", "下午三点"),
    ("走", "我在下午三点前往车站后走了。", "下午三点"),
])
def test_ambiguous_attachment_is_not_rewritten(quote, text, clock):
    assert resolve(quote, text, clock) == clock


@pytest.mark.parametrize("options", [
    {"linked": True},
    {"role": "duration"},
    {"role": "deadline"},
    {"extra": (Argument("clock", "9 pm"),)},
    {"extra": (Argument("deadline", "7 pm"),)},
    {"extra": (Argument("end", "21:30"),)},
    {"max_chars": len("ticket | owner=Ari | clock=7 pm")},
])
def test_preserve_dependencies_type_and_budget(options):
    assert resolve("delivered", "We delivered by 7 pm.", "7 pm", **options) == "7 pm"


@pytest.mark.parametrize("bound", ["直到", "从", "从来没有在", "大致在", "约在", "最早在", "最遲在",
                                   "大概在", "晚于", "早於", "大约在", "不迟于"])
@pytest.mark.parametrize("time", ["下午三点", "2027年3月5日"])
def test_never_synthesize_an_exact_point_for_a_bound(bound, time):
    frame = EventFrame("文件")
    text = f"我{bound}{time}签收了文件。"
    assert reconcile_event(frame, DAY, text, "签收", "", max_chars=150) == (frame, "")
