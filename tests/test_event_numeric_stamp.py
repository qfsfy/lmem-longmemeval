"""A leading Chinese date can touch a 24-hour clock without a space."""
import pytest

from lmem.memory.events import Argument, EventFrame, reconcile_event
from lmem.memory.grounding import contextual_episodes
from lmem.memory.schema import Session, Turn
from systems.write import _event_fields, _ground_event

REPORT = "2028-03-01"
FRAME = EventFrame("器材", (Argument("数量", "三台"),))


def resolve(text, frame=FRAME, quote="签收", proposed="", *, linked=False, capacity=250):
    return reconcile_event(frame, REPORT, text, quote, proposed, max_chars=capacity, linked=linked)


@pytest.mark.parametrize("text,clock,day", [
    ("我昨天15:30签收。", "15:30", "2028-02-29"),
    ("我在15:05签收器材。", "15:05", ""),
    ("昨天00:04，我签收了包裹。", "00:04", "2028-02-29"),
    ("明天 23:59，我们将签收。", "23:59", "2028-03-02"),
    ("我于2025年7月12日14时05分签收。", "14时05分", "2025-07-12"),
    ("我在二〇二八年二月二十九日05:07签收。", "05:07", "2028-02-29"),
    ("我后天１６：３０签收。", "16:30", "2028-03-03"),
    ("他在下周三00:30签收。", "00:30", "2028-03-08"),
    ("她于 2024-02-29 09:08 签收。", "09:08", "2024-02-29"),
    ("我们三天前17:28签收。", "17:28", "2028-02-27"),
    ("我于上週五１６時００分簽收。", "16時00分", "2028-02-25"),
])
def test_resolve_complete_numeric_stamp(text, clock, day):
    action = "签收" if "签收" in text else "簽收"
    changed, date = resolve(text, quote=action)
    assert (changed.arguments, date) == ((*FRAME.arguments, Argument("时刻", clock)), day)
    assert resolve(text, changed, quote=action, proposed=date) == (changed, day)


@pytest.mark.parametrize("text", [
    "他昨天15:30通知我签收。", "昨天15:30，我查看了她签收的凭据。",
    "我昨天15:30以后签收。", "我昨天15:30至17:30签收。", "我在15:30前签收。",
    "我在15:30左右签收。", "他在15:30或者16:30签收。",
    "她会在15:30签收吗？", "我大约在15:30签收。", "我最迟于15:30签收。",
    "如果我在15:30签收。", "我没有在15:30签收。", "我昨天15:30没签收。",
    "我在北京时间15:30签收。", "我在15:30 UTC签收。", "我在15:30:40签收。",
    "我昨天15:30签收（当地时间）。", "我在15:30签收的纸上盖章。",
    "昨天15:30，我先签收，后来又签收。", "我昨天15:30打球，签收在周末。",
    "我谈到比分15:30时签收。", "我在15:30的比分下签收。", "我在15:30。随后签收。",
    "我在24:05签收。", "我在19:60签收。", "今天13时1分，我签收。",
    "我于2027年2月29日15:30签收。", "我在周末15:30签收。",
    "我在2025-04-0114:30签收。", "我在明天15:30用完再签收。", "我在15:30签收还是退货？",
])
def test_do_not_promote_an_unrelated_number_to_a_clock(text):
    event, _ = resolve(text)
    assert event == FRAME


def test_month_and_day_without_a_year_remain_partial():
    event, day = resolve("我于2月29日15:30签收。")
    assert event.arguments == (*FRAME.arguments, Argument("时间", "2月29日"))
    assert not day


@pytest.mark.parametrize("arg", [
    Argument("clock", "10:30"), Argument("截止", "16:10"), Argument("when", "明天"),
    Argument("start", "12:00"), Argument("time", "下午三点半之前"),
])
def test_do_not_add_a_competing_time(arg):
    frame = EventFrame("器材", (arg,))
    assert resolve("我昨天15:30签收。", frame)[0] == frame


def test_existing_clock_gets_a_supported_day_without_repeating_the_minute():
    text = "我昨天15:30签收。"
    frame = EventFrame("器材", (Argument("clock", "15:30"),))
    assert resolve(text, frame) == (frame, "2028-02-29")
    assert resolve(text, frame.with_occurrence("昨天")) == (frame.with_occurrence("昨天"), "2028-02-29")
    assert resolve(text, capacity=len(FRAME.render())) == (FRAME, "2028-02-29")
    assert resolve(text, linked=True) == (FRAME, "")
    assert resolve(text, quote="昨天15:30") == (FRAME, "")
    assert resolve(text, proposed="2027-09-07")[0] == FRAME


def test_only_a_grounded_user_event_receives_a_clock():
    for speaker in ("user", "assistant"):
        source = Session("s", REPORT, [Turn(speaker, "前天08:16，我们签收了器材。")])
        episode, = contextual_episodes(source)
        atom = _event_fields(dict(kind="event", predicate="received", object="器材", quote="签收",
                                  fields=["数量=三台"], date="", importance=0.7))
        grounded, reason = _ground_event(atom, episode)
        assert grounded, reason
        frame = EventFrame.restore(grounded["_event"], grounded["object"])
        if speaker == "user":
            assert frame.arguments[-1] == Argument("时刻", "08:16")
            assert grounded["date"] == "2028-02-28"
        else:
            assert frame == FRAME and not grounded["date"]
            assert grounded["assertion_type"] == "assistant_statement"
