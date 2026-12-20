"""Resolve only explicitly anchored calendar phrases. Preserve month precision."""

import calendar
from datetime import date

import pytest

from lmem.memory.events import EventFrame, anchored_time, event_time


def _date(text, quote, proposed="", report="2028-03-01"):
    return event_time(EventFrame("exhibit"), report, text, quote, proposed)


@pytest.mark.parametrize(
    "text,quote,expected",
    [
        ("The doors opened on the 29th of last month.", "opened", "2028-02-29"),
        ("I filed on the 7th of this month.", "filed", "2028-03-07"),
        ("I renewed it last month on the 12th.", "renewed", "2028-02-12"),
        ("I will move on August 18 next year.", "move", "2029-08-18"),
        ("She arrived last year on Feb. 22.", "arrived", "2027-02-22"),
        ("I visited on the 7th of June last year.", "visited", "2027-06-07"),
        ("We stopped in May of last year.", "stopped", "2027-05"),
        ("I checked out in July this year.", "checked out", "2028-07"),
        ("上月二十九日，我归还了键盘。", "归还", "2028-02-29"),
        ("这份文件在上个月17号提交了。", "提交", "2028-02-17"),
        ("我们本月三日开业。", "开业", "2028-03-03"),
        ("下个月10日出发。", "出发", "2028-04-10"),
        ("我们去年十一月二十六日就见过面了。", "见过面", "2027-11-26"),
        ("去年12月我去了美术馆。", "去了美术馆", "2027-12"),
        ("我明年二月去看展。", "看展", "2029-02"),
        ("我大前天取回了纪念册。", "取回", "2028-02-27"),
        ("我上个月2号到了影院。", "到了", "2028-02-02"),
        ("I left on June 4 last year to visit my aunt.", "left", "2027-06-04"),
        ("我大后天去拿寄存的货。", "去拿", "2028-03-04"),
    ],
)
def test_bound_calendar_day_or_month_controls_precision(text, quote, expected):
    assert _date(text, quote) == _date(text, quote, "2029-10-10") == expected


@pytest.mark.parametrize(
    "text,quote",
    [
        ("I am due by the 28th of last month.", "due"),
        ("I returned the documents for May of last year.", "returned"),
        ("I filed on the 31st of last month.", "filed"),
        ("She reported on February 29 last year.", "reported"),
        ("I ordered the invitation before March 21 this year.", "ordered"),
        ("我收到了上个月二十日的发票。", "收到"),
        ("我上个月三十日提交。", "提交"),
        ("我重新安排了日期，改至本月十一日。", "重新安排"),
        ("我昨天和上个月二号都去过。", "去过"),
        ("去年二月二十九日提交。", "提交"),
        ("我查阅了去年12月的账目。", "查阅"),
        ("我想赶在本月十二日之前提交。", "提交"),
        ("I rented it the 4th of this month through the 12th.", "rented"),
        ("我存了上个月5号到9号的凭证。", "存了"),
    ],
)
def test_period_qualifiers_and_impossible_days_are_not_an_occurrence(text, quote):
    assert not _date(text, quote)


@pytest.mark.parametrize(
    "start",
    [
        date(1899, 12, 31),
        date(1999, 12, 31),
        date(2000, 3, 15),
        date(2025, 1, 1),
        date(2100, 2, 8),
        date(2400, 2, 22),
    ],
)
def test_offsets_commute_with_locales_and_follow_gregorian_month_lengths(start):
    for shift, en, zh in [(-1, "last", "上个月"), (0, "this", "这个月"), (1, "next", "下月")]:
        y, m = divmod(start.year * 12 + start.month - 1 + shift, 12)
        last = calendar.monthrange(y, m + 1)[1]
        for n in (1, last, last + 1):
            answer = date(y, m + 1, n).isoformat() if n <= last else ""
            for value in (f"{zh}{n}日", f"the {n} of {en} month"):
                frame = EventFrame.from_fields("item", [], value)
                assert anchored_time(frame, start.isoformat(), value, value) == answer


@pytest.mark.parametrize(
    "text,quote,proposed",
    [
        ("I filed on February 29 last year.", "filed", "2024-02-29"),
        ("我去年二月二十九号办完了。", "办完", "2028-02-29"),
        ("I submitted it on the 31st of last month.", "submitted", "2028-03-31"),
    ],
)
def test_proposed_year_does_not_rescue_an_impossible_date(text, quote, proposed):
    assert not _date(text, quote, proposed)
