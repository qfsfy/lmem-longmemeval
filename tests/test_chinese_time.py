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


@pytest.mark.parametrize("when", ["", "2028-03-01", "当日", "今天", "会话当天", "会话当日（2028-03-01）",
                                 "2028-03-01 当天", "发言日 2028-03-01"])
@pytest.mark.parametrize("linked", [True, False])
def test_reporting_day_cannot_fill_a_missing_occurrence(when, linked):
    frame, at = event("我归还了那把球拍。", when, proposed="2028-03-01", linked=linked)
    assert not at and not frame.when
    assert "2028-03-01" not in frame.render()


@pytest.mark.parametrize("when", ["当日", "会话当天", "今天", "2028-03-01"])
@pytest.mark.parametrize("linked", [True, False])
@pytest.mark.parametrize("word,expected", [
    ("昨天", "2028-02-29"), ("昨儿个", "2028-02-29"), ("前阵子", ""), ("上月底", "2028-02"),
    ("今天", "2028-03-01"), ("2028年3月1日", "2028-03-01"), ("2028-03-01", "2028-03-01"),
])
def test_spurious_report_placeholder_does_not_mask_local_time(word, expected, when, linked):
    frame, at = event(f"我在{word}归还了它。", when, proposed="2028-03-01", linked=linked)
    assert at == expected
    if expected != "2028-03-01":
        assert frame.when in ("", word)
        assert "2028-03-01" not in frame.render()
    if not expected or len(expected) == 7:
        assert frame.when == word


@pytest.mark.parametrize("label", [
    "当天", "那天", "同一天", "当时", "同日", "今天", "今儿", "刚才", "2028年3月1日",
])
def test_contextual_time_reference_is_not_a_default(label):
    frame, at = event(f"我{label}归还了它。", label, proposed="2028-03-01", linked=True)
    assert at == "2028-03-01" and frame.when == label


@pytest.mark.parametrize("word", ["今天", "今日"])
@pytest.mark.parametrize("linked", [True, False])
@pytest.mark.parametrize("form", ["我{}没有归还球拍。", "我归还球拍的日期是{}。"])
def test_stated_time_is_preserved_even_when_auto_completion_is_disabled(word, linked, form):
    frame, day = event(form.format(word), word, proposed="2028-03-01", linked=linked)
    assert (frame.when, day) == (word, "2028-03-01")


def test_ordinal_is_not_a_time_qualifier_for_a_linked_choice():
    quote = "我今天买了最后一个"
    frame, day = event(quote, quote=quote, linked=True, proposed="2028-03-01")
    assert day == "2028-03-01" and not frame.when


def test_only_the_standalone_unsupported_occurrence_field_is_removed():
    frame = EventFrame.from_fields("球拍", ["截止日=2028-03-01", "数量=2", "时刻=两点"], "会话当天")
    corrected, day = reconcile_event(frame, "2028-03-01", "我两点归还了球拍。", "归还",
                                     "2028-03-01", max_chars=180, linked=True)
    assert day == "" and corrected.arguments == frame.arguments[1:]
    for label in ("开学当天", "归还前一周", "2028-03-01 前后", "借出次日"):
        assert event("我归还了球拍。", label)[0].when == label


@pytest.mark.parametrize("raw", [
    "我昨天去过球场。归还了球拍。", "我归还了今天领的球拍。", "他今天说我归还过球拍。",
    "我读完《今天》后归还球拍。", "我今天之前就归还了。", "我最晚今天归还。",
    "我在2028-03-01以前归还。", "我归还了编号2028-03-01的器材。", "我归还了《2028-03-01》。",
    "我归还了2028-03-01版的资料。", "从2028-03-01到下周我归还器材。", "今天借的球拍我已归还。",
])
def test_unrelated_report_marker_does_not_lend_an_occurrence(raw):
    assert not event(raw, "2028-03-01", proposed="2028-03-01", linked=True)[1]


@pytest.mark.parametrize("name,stamp,extra", [
    ("Anne", "on March 1", ""), ("王海", "on March 1", ""),
    ("王海", "March 1st", ""), ("Anne", "on 1 March", " Next week I'll see 王海."),
])
@pytest.mark.parametrize("when", ["", "2028-03-01"])
def test_english_month_and_day_survive_a_chinese_name(name, stamp, extra, when):
    from lmem.memory.grounding import contextual_episodes
    from systems.write import _event_fields, _ground_event, atom_to_card

    text = f"I met {name} {stamp}." + extra
    session = Session("m", "2028-03-01", [Turn("user", text)])
    episode, = contextual_episodes(session)
    raw = dict(kind="event", predicate="met", object=name, quote=f"met {name}",
               date=session.date, when=when, importance=.7)
    atom, error = _ground_event(_event_fields(raw), episode)
    assert atom, error
    card = atom_to_card(atom, session)
    assert (card.event_time, card.time_precision) == (session.date, "day")


@pytest.mark.parametrize("raw", [
    "I met 王海. I left on March 1.", "I met 王海 on March 1 or March 2.",
    "I met 王海 on March 1–2.", "I met 王海 on Friday, March 1, 2028.",
    "I met 王海 before March 1.", "I met 王海 on 3/1.", "I met 王海 on March 2.",
    "I did not meet 王海 on March 1.", "I met 王海 on March 1 of last year.",
    "I met 王海 on March 2 instead of March 1.", "I met 王海 on March 1 (Friday).",
])
def test_mixed_name_does_not_authorize_a_guessed_report_date(raw):
    quote = "meet 王海" if "meet 王海" in raw else "met 王海"
    frame, at = event(raw, "2028-03-01", quote=quote, proposed="2028-03-01", linked=True)
    assert at != "2028-03-01" and frame.when != "2028-03-01"


@pytest.mark.parametrize("when", ["昨天（相对2028-03-01）", "昨天（相对发言日2028-03-01，即2028-02-29）"])
def test_calendar_gloss_is_not_a_second_reference(when):
    frame, at = event("我昨儿归还了这套器材。", when, proposed="2028-03-01", linked=True)
    assert (frame.when, at) == ("昨儿", "2028-02-29")


@pytest.mark.parametrize("kind", ["event", "other", "preference"])
def test_removed_report_tag_cannot_survive_in_user_card_or_display(kind):
    from lmem.memory.grounding import contextual_episodes
    from systems.write import _event_fields, _ground_event, atom_to_card

    session = Session("m", "2028-03-01", [Turn("user", "我把渔网留在了渔具店。")])
    ep, = contextual_episodes(session)
    raw = dict(kind=kind, predicate="left", object="渔网", fields=["地点=渔具店"],
               quote="渔网", date=session.date, when=session.date, importance=0.7)
    atom, error = _ground_event(_event_fields(raw), ep)
    assert atom, error
    card = atom_to_card(atom, session)
    assert card.event_time == "" and card.time_precision == "unknown"
    assert card.observed_at == card.valid_from == session.date
    assert session.date not in card.content and card.value == "渔网 | 地点=渔具店"
