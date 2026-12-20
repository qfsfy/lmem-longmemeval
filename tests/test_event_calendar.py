"""Localized calendar evidence. None of these fixtures needs a model or benchmark."""
from datetime import date, timedelta

import pytest

from lmem.memory.events import EventFrame, anchored_time, event_time


def _date(phrase, text, quote, proposed="", reported="2024-03-01"):
    frame = EventFrame.from_fields("invoice", [], phrase)
    return event_time(frame, reported, text, quote, proposed)


@pytest.mark.parametrize("when,text,quote,proposed", [
    ("three days after delivery", "I paid three days after delivery.", "paid", "2024-03-04"),
    ("交货后三天", "我在交货后三天付款。", "付款", "2024-03-04"),
    ("two weeks before launch", "I paid two weeks before launch.", "paid", "2024-02-16"),
    ("开学前两周", "我在开学前两周付款。", "付款", "2024-02-16"),
    ("on the following day", "I paid on the following day.", "paid", "2024-03-02"),
    ("第二天", "出发的第二天我付了款。", "付了款", "2024-03-02"),
    ("yesterday", "I paid the day before yesterday.", "paid", "2024-02-29"),
    ("昨天", "我并非昨天付款。", "付款", "2024-02-29"),
    ("明天", "我绝不会在明天付款。", "付款", "2024-03-02"),
    ("five days ago", "I paid nearly five days ago.", "paid", "2024-02-25"),
    ("两天前", "我在两天前后付了款。", "付款", "2024-02-28"),
    ("last week", "I paid last week.", "paid", "2024-02-21"),
    ("本周", "我本周付款。", "付款", "2024-02-26"),
    ("every Sunday", "I pay every Sunday.", "pay", "2024-03-03"),
    ("每周六", "每周六付款。", "付款", "2024-03-02"),
    ("two days", "Payment took two days.", "Payment", "2024-02-28"),
    ("三小时", "完成付款花了三小时。", "付款", "2024-02-29"),
    ("", "I paid February 30th, 2024.", "paid", "2024-02-29"),
    ("", "I reached the terminal.", "reached", "2024-02-27"),
    ("", "我付款了。", "付款", "2024-02"),
    ("", "I paid. Yesterday I went out.", "paid", "2024-02-29"),
])
def test_model_cannot_invent_a_calendar_date(when, text, quote, proposed):
    assert not _date(when, text, quote, proposed)


@pytest.mark.parametrize("when,text,quote", [
    ("昨天", "我昨天收货，今天付款。", "付款"),
    ("yesterday", "I ordered the books yesterday, and I paid today.", "paid"),
    ("yesterday", "I ordered the books yesterday but paid today.", "paid"),
    ("明天", "我今天收货，明天付款。", "收货"),
    ("上个月", "我上个月买车，本月换了轮胎。", "轮胎"),
    ("2024-03-01", "I submitted on 2024-03-01, but nobody called back.", "called"),
])
def test_time_from_another_clause_is_not_evidence(when, text, quote):
    frame = EventFrame.from_fields("invoice", [], when)
    assert not anchored_time(frame, "2024-03-01", text, quote)


@pytest.mark.parametrize("reported", ["2024-03-01", "2026-01-01", "2000-02-29", "2100-03-01"])
@pytest.mark.parametrize("text,quote,days", [
    ("Yesterday, I paid in cash.", "paid", -1),
    ("Two days ago I paid in cash.", "paid", -2),
    ("I will pay in two weeks.", "pay", 14),
    ("We were billed the day before yesterday.", "billed", -2),
    ("昨天，我付了现金。", "付了现金", -1),
    ("我前天付了现金。", "付了现金", -2),
    ("从今天起三天后我们付款。", "付款", 3),
    ("The parcel arrived yesterday, and today I paid in cash.", "paid", 0),
    ("我昨天收货，今天付款。", "付款", 0),
    ("我昨天收货，今天付款。", "收货", -1),
])
def test_unambiguous_clause_can_supply_omitted_calendar_date(reported, text, quote, days):
    expected = (date.fromisoformat(reported) + timedelta(days=days)).isoformat()
    assert _date("", text, quote, "", reported) == expected
    assert _date("", text, quote, "2012-01-01", reported) == expected


@pytest.mark.parametrize("text,quote,proposed,expected", [
    ("I settled on February 28, 2024.", "settled", "", "2024-02-28"),
    ("2024年2月29日，我结清了货款。", "结清", "", "2024-02-29"),
    ("We paid on 2024/2/27.", "paid", "2024-02-26", "2024-02-27"),
    ("Last month we settled.", "settled", "2024-02-12", "2024-02"),
    ("我们去年付款。", "付款", "2023-03-01", "2023"),
    ("I paid on February 8th.", "paid", "2024-02-08", "2024-02-08"),
    ("我是在2月8号付款的。", "付款", "2024-02-08", "2024-02-08"),
    ("The fee is 2023 yen.", "fee", "", ""),
    ("I paid between yesterday and today.", "paid", "", ""),
    ("I paid for a show scheduled for tomorrow.", "paid", "", ""),
    ("我付了昨天那张订单的钱。", "付了", "", ""),
    ("I paid three days after delivery.", "paid", "", ""),
    ("我在交货三天后付款。", "付款", "", ""),
    ("I paid twice. I paid yesterday.", "paid", "2024-02-29", ""),
])
def test_preserve_precision_and_avoid_unrelated_dates(text, quote, proposed, expected):
    assert _date("", text, quote, proposed) == expected


def test_conflicting_occurrence_fields_are_not_resolved_by_a_model_guess():
    frame = EventFrame.from_fields("invoice", ["日期=昨天", "when=今天"])
    assert not event_time(frame, "2024-03-01", "昨天和今天各付了一笔。", "付了一笔", "2024-02-29")


@pytest.mark.parametrize("when,text,quote,proposed,expected", [
    ("later today", "I will pay later today.", "pay", "", "2024-03-01"),
    ("昨晚", "我昨晚收到包裹。", "收到", "", "2024-02-29"),
    ("", "我昨天收到了包裹。", "收到", "", "2024-02-29"),
    ("January", "I paid in January.", "paid", "2024-01", "2024-01"),
    ("2月", "我在2月付款。", "付款", "2024-02", "2024-02"),
    ("", "I paid on February 8th.", "paid", "2024-02-10", ""),
    ("", "I paid on February 8th, 2023.", "paid", "2024-02-08", "2023-02-08"),
    ("", "I paid in February 2023.", "paid", "2024-02", "2023-02"),
    ("", "I paid for tomorrow's show.", "paid", "2024-03-02", ""),
    ("", "I paid for the movie tomorrow.", "paid", "2024-03-02", ""),
    ("", "I paid for a ticket for tomorrow.", "paid", "", ""),
    ("", "I bought a Tin Lamp from Silo for 60 EUR last month.", "bought a Tin Lamp", "", "2024-02"),
    ("", "We ordered from the south wharf yesterday.", "ordered", "", "2024-02-29"),
    ("", "Service stops from tomorrow.", "stops", "", ""),
    ("", "I bought the vase for £15 yesterday.", "bought", "2024-02-13", "2024-02-29"),
    ("February 2024", "We bought a van last month.", "bought", "2024-02", "2024-02"),
    ("", "I got a refund today for that trip.", "refund", "", "2024-03-01"),
    ("", "I won't pay today.", "pay", "2024-03-01", ""),
    ("", "我今天不付款。", "付款", "2024-03-01", ""),
    ("", "I paid before yesterday.", "paid", "2024-02-29", ""),
    ("", "昨天以前我就付款了。", "付款", "", ""),
    ("", "我上个月就收到了货物。", "收到", "", "2024-02"),
    ("", "I collected the painting yesterday and paid today.", "paid", "2024-03-01", ""),
    ("yesterday", "I paid by yesterday.", "paid", "2024-02-29", ""),
    ("昨天", "我昨天以前就已经付款了。", "付款", "2024-02-29", ""),
])
def test_do_not_confuse_qualified_times_with_local_dates(when, text, quote, proposed, expected):
    assert _date(when, text, quote, proposed) == expected
