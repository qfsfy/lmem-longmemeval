"""Colloquial dates must be attributable to this action, at their stated precision."""
from datetime import date, timedelta

import pytest

from lmem.memory.events import EventFrame, reconcile_event
from lmem.memory.facts import rule_facts
from lmem.memory.schema import Session, Turn


def event(message, when="", *, quote="归还", day="2028-03-01", proposed="", linked=False):
    frame = EventFrame.from_fields("球拍", [], when)
    return reconcile_event(frame, day, message, quote, proposed, max_chars=160, linked=linked)


@pytest.mark.parametrize("day", ["2028-03-01", "2027-01-01", "2100-03-01"])
@pytest.mark.parametrize("phrase,offset", [
    ("昨儿个", 1), ("昨儿", 1), ("昨兒個", 1), ("前儿个", 2),
    ("大前儿", 3), ("今儿个", 0), ("昨日", 1), ("大前天", 3),
])
def test_calendar_and_explicit_rule_use_the_same_local_day(day, phrase, offset):
    expected = (date.fromisoformat(day) - timedelta(days=offset)).isoformat()
    text = f"我{phrase}归还了球拍。"
    for when in (phrase, ""):
        assert event(text, when, day=day)[1] == expected
    fact, = rule_facts(Session("rent", day, [Turn("user", f"我{phrase}购买了球拍。")]))
    assert (fact.card.event_time, fact.card.value) == (expected, "球拍")


@pytest.mark.parametrize("phrase,expected", [
    ("上月底", "2028-02"), ("上个月末", "2028-02"), ("本月上旬", "2028-03"),
    ("上上个月初", "2028-01"), ("下下月中旬", "2028-05"),
    ("上上个月", "2028-01"), ("下下个月", "2028-05"),
    ("前阵子", ""), ("前一阵子", ""), ("前些天", ""), ("前段时间", ""),
    ("昨儿傍晚", "2028-02-29"), ("昨天下午", "2028-02-29"),
    ("下下周", ""), ("上上周末", ""),
])
def test_partial_time_preserves_qualifier_even_when_extractor_omits_it(phrase, expected):
    text = f"我{phrase}归还球拍。"
    for when in ("", phrase):
        frame, at = event(text, when)
        assert at == expected
        assert frame.when == phrase


@pytest.mark.parametrize("phrase", ["上上个月", "上月底", "前阵子", "昨儿个", "昨天下午", "下下周"])
@pytest.mark.parametrize("form", [
    "我归还的是《{}》。", "我归还的是“{}”。", "我不是{}归还的。",
    "最晚{}归还。", "从{}起可以归还。", "我在{}以前就归还了。",
    "我把{}租来的球拍归还了。", "球拍到{}才需要归还。", "在{}至下月间归还。",
])
def test_do_not_recover_a_title_modifier_bound_or_range(form, phrase):
    frame, at = event(form.format(phrase))
    assert not at and not frame.when


@pytest.mark.parametrize("phrase", ["昨天", "上上个月", "上月底", "昨儿个", "昨天下午"])
@pytest.mark.parametrize("form", [
    "我将{}租的球拍归还了。", "{}租的球拍我已经归还。", "我归还了{}租的球拍。",
])
def test_explicit_model_date_cannot_move_between_actions(form, phrase):
    assert not event(form.format(phrase), phrase, proposed="2028-02-29")[1]


@pytest.mark.parametrize("text", [
    "我为学龄前儿童归还了球拍。", "我帮前儿媳归还了球拍。", "我替从前儿时的玩伴归还球拍。",
    "我前些天借的球拍昨儿归还了，明儿再打。",  # More than one possible reference.
])
def test_do_not_complete_substrings_or_pick_between_dates(text):
    frame, at = event(text)
    assert not at and not frame.when


def test_preserve_relative_anchor_instead_of_recasting_as_a_deictic_time():
    text = "我开学前几天归还球拍。"
    assert not event(text)[0].when
    assert event(text, "开学前几天")[0].when == "开学前几天"


def test_colloquial_date_does_not_hide_the_clock_period():
    frame, at = event("我昨儿傍晚六点归还了球拍。")
    assert at == "2028-02-29"
    assert [(a.role, a.value) for a in frame.arguments] == [("时刻", "傍晚六点")]


def test_relative_month_keeps_the_year_and_never_promotes_an_approximation_to_a_day():
    frame, at = event("我上上个月底归还的球拍。", "上上个月底", day="2027-01-04", proposed="2026-12-31")
    assert (at, frame.when) == ("2026-11", "上上个月底")
    assert event("我前阵子归还的球拍。", "前阵子", proposed="2028-02-28")[1] == ""


def test_linked_object_cannot_supply_time_for_an_undated_action_or_a_vague_period():
    assert event("我前阵子归还了它。", "前阵子", proposed="2028-02-29", linked=True)[1] == ""
    assert event("我上月底归还了它。", "上月底", proposed="2028-02-29", linked=True)[1] == "2028-02"
    assert event("我昨儿个归还了它。", "昨天", proposed="2028-02-14", linked=True)[1] == "2028-02-29"
