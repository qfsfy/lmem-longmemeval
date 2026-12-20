"""Scoped day and clock expressions, including Chinese quarter-hour and minute notation."""
from __future__ import annotations

import unicodedata

import pytest

from lmem.memory.events import Argument, EventFrame, reconcile_event, retain_time_labels

FRAME = EventFrame("钥匙")
REPORT = "2028-03-01"


def resolve(text, anchor="移交", frame=FRAME):
    return reconcile_event(frame, REPORT, text, anchor, "", max_chars=150)


@pytest.mark.parametrize(
    "phrase",
    [
        "下午三点一刻",
        "早上五点三刻",
        "上午十时二十分",
        "下午2时07分",
        "晚上八點半",
        "上午九點一刻",
        "傍晚六点半",
        "凌晨零点一刻",
        "上午九點零五分",
        "晚上十時四十分",
        "早上 8:09",
        "上午 ０９：１５",
        "中午十二点整",
        "下午两点钟",
        "下午兩點鐘",
        "晚上8点钟整",
    ],
)
def test_preserve_clock_detail_without_inventing_day(phrase):
    text = f"我在{phrase}移交了钥匙。"
    actual, day = resolve(text)
    stamp = unicodedata.normalize("NFKC", phrase).removesuffix("整").rstrip("钟鐘")
    assert actual.arguments == (Argument("时刻", stamp),)
    assert not day
    assert retain_time_labels(actual, text, "移交", day) == actual


@pytest.mark.parametrize(
    "phrase, date",
    [
        ("昨晚七点半", "2028-02-29"),
        ("昨晚8:45", "2028-02-29"),
        ("今早九点一刻", REPORT),
        ("今早 9:00", REPORT),
        ("今晨6点钟", REPORT),
        ("今晚8点半", REPORT),
        ("明早8點15分", "2028-03-02"),
        ("明晚十點三刻", "2028-03-02"),
        ("昨晚八時五分", "2028-02-29"),
    ],
)
def test_day_and_time_can_be_stated_in_one_expression(phrase, date):
    text = f"我{phrase}移交钥匙。"
    frame, day = resolve(text)
    assert day == date
    assert frame.arguments == (Argument("时刻", phrase.rstrip("钟")),)
    timed = EventFrame("钥匙", (Argument("when", phrase[:2]),))
    enriched, day = resolve(text, frame=timed)
    assert day == date
    assert enriched.arguments == (*timed.arguments, *frame.arguments)
    assert resolve(text, frame=enriched) == (enriched, date)


@pytest.mark.parametrize(
    "phrase",
    [
        "上午九点半到十点",
        "昨晚九点或者十点",
        "下午两点差一刻",
        "晚上七点过五分",
        "下午两点整过五分",
        "下午两点钟到三点",
        "下午两点钟左右",
        "下午两点钟整前",
        "上午八点整至九点",
        "下午两点钟以后",
        "下午三点整（北京时间）",
        "北京时间下午三点一刻",
        "晚上八點鐘到十點",
        "晚上八時三十五分左右",
        "晚上八點差一刻",
        "晚上八點過五分",
        "早上九点刚过",
        "昨晚8点已经过了五分钟才",
        "昨晚8点已过十分才",
        "昨天晚上十點剛剛過",
        "昨晚八點已經過了一刻才",
        "下午三点半之前",
        "下午两点两刻",
        "下午两点半钟后",
        "上午九点一刻之前",
        "早上六点几分",
        "早上六点不到",
        "下午两点零七分三十秒",
        "昨晚九点半左右",
        "今早 7:45 UTC+8",
        "今晚七点到八点",
        "明天上午八点三刻至九点",
        "明天上午八点一刻或下午三点",
        "今早约五点",
        "昨晚21:48:59",
        "今晚八点半和九点一刻",
        "晚上九点一刻（当地时间）",
        "昨晚八点半到九点之间",
        "明早8点40分前后",
    ],
)
def test_never_shorten_a_clock_to_a_false_point_estimate(phrase):
    frame, _ = resolve(f"我在{phrase}移交钥匙。")
    assert frame == FRAME


@pytest.mark.parametrize("stamp", ["昨晚8:30", "昨晚八点三刻", "昨晚8点一刻", "昨晚八點一刻"])
def test_never_reassign_a_time_in_an_object_modifier(stamp):
    text = f"我把{stamp}收到的包裹移交了。"
    outer, day = resolve(text)
    assert outer == FRAME and not day
    inner, day = resolve(text, "收到")
    assert inner.arguments == (Argument("时刻", stamp),)
    assert day == "2028-02-29"


@pytest.mark.parametrize("existing", ["八点一刻", "九时十分", "九點三刻", "9:00", "九點鐘"])
def test_new_clock_does_not_override_a_preexisting_separate_time(existing):
    assigned = EventFrame("教室", (Argument("开始", existing),))
    text = "我在昨晚八点一刻移交了钥匙。"
    assert retain_time_labels(assigned, text, "移交", "2028-02-29") == assigned


@pytest.mark.parametrize("stamp", ["昨晚8:30", "昨晚八点三刻", "昨晚8点一刻", "昨晚八點一刻",
                                   "昨天晚上7:30", "昨天傍晚六点整", "昨天上午九點一刻"])
@pytest.mark.parametrize(
    "pattern", [
        "我移交了{}收到的包裹。",
        "我把{}收到的包裹移交给了家人。",
        "她将{}收到的包裹移交了。",
        "我將{}收到的包裹移交給了家人。",
        "{}收到的包裹我移交了。",
    ],
)
def test_time_of_receipt_not_applied_to_main_action(pattern, stamp):
    text = pattern.format(stamp)
    assert resolve(text) == (FRAME, "")
    f, t = resolve(text, "收到")
    assert t == "2028-02-29"
    assert f.arguments[0].value == stamp.removeprefix("昨天").removesuffix("整")


@pytest.mark.parametrize("tail", ["和小范移交了设备", "把我的钥匙移交了", "将公司的钥匙移交了",
                                  "给我的同事移交了文件", "移交了昨天收到的设备"])
def test_preserve_ordinary_time_before_coordination(tail):
    text = "我在晚上八点半" + tail + "。"
    actual, _ = resolve(text)
    assert actual.arguments == (Argument("时刻", "晚上八点半"),)


@pytest.mark.parametrize(
    "stamp, date",
    [
        ("昨晚八点三刻", "2028-02-29"),
        ("昨天晚上8:15", "2028-02-29"),
        ("昨晚8:45", "2028-02-29"),
        ("今晚七點半", REPORT),
        ("今天上午八点", REPORT),
        ("明天上午十一点零七分", "2028-03-02"),
        ("yesterday at 8:20 am", "2028-02-29"),
        ("at 8:20 pm yesterday", "2028-02-29"),
        ("two days ago at 8 pm", "2028-02-28"),
        ("this morning at 7:30", REPORT),
        ("at 07:30 this morning", REPORT),
        ("last night at 9 pm", "2028-02-29"),
        ("yesterday at 9 P.M.", "2028-02-29"),
        ("2028-02-29 at 7:00 pm", "2028-02-29"),
    ],
)
def test_whole_calendar_and_clock_when_both_are_extracted_as_one_attribute(stamp, date):
    text, anchor = (("I arrived " + stamp.rstrip(".") + ".", "arrived")
                    if stamp.isascii() else ("我在" + stamp + "移交了文件。", "移交"))
    base = FRAME.with_occurrence(stamp)
    assert resolve(text, anchor, base) == (base, date)


@pytest.mark.parametrize(
    "stamp, text, anchor",
    [
        ("昨晚八点一刻", "我昨晚八点半移交了文件。", "移交"),
        ("昨晚八点", "我应该在昨晚八点前移交。", "移交"),
        ("昨晚八点", "我昨晚八点整至九点移交了钥匙。", "移交"),
        ("今早六点", "我今早六点钟左右移交了物品。", "移交"),
        ("昨晚八点", "我把昨晚八点收到的文件移交了。", "移交"),
        ("昨晚八点", "我移交了昨晚八点收到的文件。", "移交"),
        ("昨天晚上8点", "我昨天晚上8点差十分移交了钥匙。", "移交"),
        ("今天上午八点", "我今天上午八点过一刻移交了。", "移交"),
        ("今晚九点", "我要在今晚九点到十点之间移交。", "移交"),
        ("yesterday at 8 pm", "I arrived yesterday at 9 pm.", "arrived"),
        ("yesterday at 8 pm", "I arrived yesterday at 8 pm or 10 pm.", "arrived"),
        ("yesterday at 8 pm", "I returned a key I received yesterday at 8 pm.", "returned"),
        ("yesterday at 8 pm", "I returned a package sent yesterday at 8 pm.", "returned"),
        ("yesterday at 8 pm", "I arrived by yesterday at 8 pm.", "arrived"),
        ("at 8 pm yesterday", "I registered at 8 pm yesterday or this morning.", "registered"),
        ("tomorrow at 8 pm", "I was registered today. I'll check tomorrow at 8 pm.", "registered"),
        ("yesterday at 8 pm", "I arrived yesterday at 8 pm. I arrived early.", "arrived"),
        ("last night at 8 pm", "I arrived last night at 8 pm PDT.", "arrived"),
        ("tomorrow at 8 pm", "I filed a request for tomorrow at 8 pm.", "filed"),
        ("at 8 pm tomorrow", "I filed a request for at 8 pm tomorrow.", "filed"),
    ],
)
def test_combined_timestamp_cannot_be_resolved_from_a_different_or_partial_time(stamp, text, anchor):
    _, day = resolve(text, anchor, FRAME.with_occurrence(stamp))
    assert not day


def test_single_wrong_day_does_not_disable_existing_supported_correction():
    corrected = EventFrame(FRAME.focus, (Argument("clock", "8 pm"),))
    assert resolve("I returned today at 8 pm.", "returned", FRAME.with_occurrence("yesterday")) == (corrected, REPORT)


@pytest.mark.parametrize(
    "phrase",
    ["a package sent", "an article written", "a portrait drawn", "a movie shown", "a deposit paid",
     "a ring found", "a course chosen", "a ring sold", "a photo taken", "a toy purchased"],
)
@pytest.mark.parametrize("stamp", ["yesterday at 8 pm", "at 8 pm yesterday"])
def test_irregular_passive_modifiers(phrase, stamp):
    text = f"I reviewed {phrase} {stamp}."
    event = FRAME.with_occurrence(stamp)
    assert resolve(text, "reviewed", event) == (event, "")
    assert resolve(text, phrase.split()[-1], event) == (event, "2028-02-29")


@pytest.mark.parametrize("text,action", [
    ("I turned left yesterday at 8 pm.", "turned"),
    ("I sent a package yesterday at 8 pm.", "sent"),
    ("I completed my drawing yesterday at 8 pm.", "completed"),
    ("I paid the deposit yesterday at 8 pm.", "paid"),
])
def test_ordinary_verbs_and_direction(text, action):
    event = FRAME.with_occurrence("yesterday at 8 pm")
    assert resolve(text, action, event) == (event, "2028-02-29")
