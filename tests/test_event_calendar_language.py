"""Script variants and quantity scope must not change the calendar anchor."""

import pytest

from lmem.memory.events import EventFrame, anchored_time, event_time

DAY = "2028-03-01"


@pytest.mark.parametrize(
    "text,quote,when,expected",
    [
        ('My entry reads "yesterday I filed the forms."', "filed", "yesterday", "2028-02-29"),
        ("我的记录是“昨天我出发了”。", "出发", "昨天", "2028-02-29"),
        ("我昨日签收。", "签收", "昨日", "2028-02-29"),
        ("我明日啟程。", "啟程", "明日", "2028-03-02"),
        ("我後天啟程。", "啟程", "後天", "2028-03-03"),
        ("上週五我抵達。", "抵達", "上週五", "2028-02-25"),
        ("下個月二號我啟程。", "啟程", "下個月二號", "2028-04-02"),
        ("我在兩週前退租。", "退租", "兩週前", "2028-02-16"),
        ("我十二天前交付。", "交付", "十二天前", "2028-02-18"),
        ("我在二十一天前交付。", "交付", "二十一天前", "2028-02-09"),
        ("八十天后我出发。", "出发", "八十天后", "2028-05-20"),
        ("我在十五个月前归还。", "归还", "十五个月前", "2026-12"),
        ("十二週前，我搬家了。", "搬家", "十二週前", "2027-12-08"),
    ],
)
@pytest.mark.parametrize("explicit", [True, False])
def test_calendar_offsets(text, quote, when, expected, explicit):
    frame = EventFrame.from_fields("event", [], when if explicit else "")
    assert event_time(frame, DAY, text, quote, "") == expected


@pytest.mark.parametrize(
    "text,quote,when",
    [
        ("I left 3–5 days ago.", "left", "5 days ago"),
        ("I left 3 - 5 days ago.", "left", "5 days ago"),
        ("I left three–five days ago.", "left", "five days ago"),
        ("I left 3~5 days ago.", "left", "5 days ago"),
        ("I left >5 days ago.", "left", "5 days ago"),
        ('I bought the novel "Yesterday".', "bought", "yesterday"),
        ("我買了《昨日》。", "買了", "昨日"),
        ("我在3~5天前出发。", "出发", "5天前"),
        ("我在約 5天前出發。", "出發", "5天前"),
        ("我在約5天前出發。", "出發", "5天前"),
        ("我在三至五天前出发。", "出发", "五天前"),
        ("我在 3 至 5天前出发。", "出发", "5天前"),
        ("I left approximately two days ago.", "left", "two days ago"),
        ("I left at least two days ago.", "left", "two days ago"),
        ("I left at most two days ago.", "left", "two days ago"),
        ("I left two or three days ago.", "left", "three days ago"),
        ("我至少两天前出发。", "出发", "两天前"),
        ("約兩週前我退租。", "退租", "兩週前"),
        ("我大約十二天前出發。", "出發", "十二天前"),
        ("我二三十天前出发。", "出发", "三十天前"),
        ("我在一百二十天前出发。", "出发", "二十天前"),
        ("他交货十二天后才收到款。", "收到", "十二天后"),
        ("我在農曆二〇二四年一月一日出發。", "出發", "二〇二四年一月一日"),
        ("我在农历2024年1月1日出发。", "出发", "2024年1月1日"),
        ("我在阴历2024年8月15日离开。", "离开", "2024年8月15日"),
        ("我買了明日的車票。", "買了", "明日"),
        ("她將行程推遲至後天。", "推遲", "後天"),
    ],
)
@pytest.mark.parametrize("explicit", [True, False])
def test_imprecise_or_non_gregorian_offsets(text, quote, when, explicit):
    frame = EventFrame.from_fields("event", [], when if explicit else "")
    assert event_time(frame, DAY, text, quote, "") == ""
    if explicit:
        assert not anchored_time(frame, DAY, text, quote)
