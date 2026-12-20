"""Do not silently resolve a date paired with a contradictory weekday."""
import pytest

from lmem.memory.events import EventFrame, anchored_time, reconcile_event

REF = "2028-04-16"
DAY = "2028-02-29"  # Tuesday
FRAME = EventFrame.from_fields("dispatch", ["package=thermos"])


def resolve(text, quote, label="", proposed="", linked=False):
    frame = FRAME.with_occurrence(label)
    return reconcile_event(frame, REF, text, quote, proposed, max_chars=250, linked=linked)


@pytest.mark.parametrize("phrase,other", [
    ("Tuesday, February 29, 2028", "Thursday"),
    ("Tuesday 29 February 2028", "Monday"),
    ("Tuesday (29 February 2028)", "Monday"),
    ("Tuesday ( February 29, 2028 )", "Sunday"),
    ("Tuesday (2028-02-29)", "Friday"),
    ("Tuesday, 2028-02-29", "Sunday"),
    ("29/02/2028 (Tuesday)", "Friday"),
    ("29/02/2028 ( Tuesday )", "Friday"),
    ("February 29, 2028 (Tuesday)", "Monday"),
    ("2028年2月29日（周二）", "周五"),
    ("2028年2月29日星期二", "星期六"),
    ("2028年2月29日（禮拜二）", "禮拜四"),
    ("星期二，2028年2月29日", "星期三"),
    ("星期二（2028年2月29日）", "星期五"),
    ("周二（ 2028-02-29 ）", "周日"),
    ("2028年2月29日（ 禮拜二 ）", "禮拜三"),
    ("周二，二〇二八年二月二十九日", "周五"),
    ("2028-02-29（周二）", "周日"),
])
def test_day_and_weekday_are_a_single_checked_label(phrase, other):
    en = phrase.isascii()
    text = ("We shipped on {}." if en else "我们在{}寄出。").format(phrase)
    action = "shipped" if en else "寄出"
    assert anchored_time(FRAME.with_occurrence(phrase), REF, phrase, phrase) == DAY
    assert resolve(text, action, phrase)[1] == resolve(text, action)[1] == DAY
    word = next(w for w in ("Tuesday", "周二", "星期二", "禮拜二") if w in phrase)
    contrary = phrase.replace(word, other)
    wrong = text.replace(phrase, contrary)
    assert anchored_time(FRAME.with_occurrence(contrary), REF, contrary, contrary) == ""
    for label in ("", contrary, DAY):
        event, date = resolve(wrong, action, label, DAY)
        assert not date and event == FRAME.with_occurrence(label)
        assert not resolve(wrong, action, label, DAY, linked=True)[1]


@pytest.mark.parametrize("text,action,label", [
    ("We shipped before Tuesday, February 29, 2028.", "shipped", "February 29, 2028"),
    ("We shipped on Tuesday, February 29, 2028 (Saturday).", "shipped", ""),
    ("We shipped on Tuesday, February 29, 2028 (Saturday).", "shipped", DAY),
    ("On Friday, 02/03/2028, we shipped.", "shipped", ""),
    ("We shipped Tuesday, February 29, 2028 I moved.", "shipped", ""),
    ("We shipped on February 29, 2028, Tuesday I moved.", "moved", ""),
    ("我们截至2028年2月29日（周二）寄出。", "寄出", "2028年2月29日"),
    ("我们在2028年2月29日（周二）之前寄出。", "寄出", "2028年2月29日"),
    ("我们在2028年2月29日（周二）之前寄出。", "寄出", ""),
    ("我寄出于2028年2月29日，周二他搬家。", "搬家", ""),
    ("我寄出于2027年2月29日（周二）。", "寄出", ""),
])
def test_qualifiers_and_competing_events_cannot_lend_their_day(text, action, label):
    assert not resolve(text, action, label)[1]


def test_a_conflict_does_not_affect_another_sentence():
    text = "I moved on Monday, February 29, 2028. I shipped yesterday."
    assert resolve(text, "shipped")[1] == "2028-04-15"
    assert not resolve(text, "moved")[1]
    assert resolve("我在2028年2月29日（周五）搬家，昨天寄出。", "寄出")[1] == "2028-04-15"


@pytest.mark.parametrize("phrase", [
    "next Tuesday (February 29, 2028)",
    "last Tuesday (February 29, 2028)",
    "下星期二2028年2月29日",
    "上个星期二（2028年2月29日）",
    "本周二（2028年2月29日）",
    "這禮拜二2028年2月29日",
])
def test_week_relative_to_report_cannot_be_dropped_from_full_date(phrase):
    # February 29 is a Tuesday, but the report is in mid-April.
    text = ("We shipped {}." if phrase.isascii() else "我们在{}寄出。").format(phrase)
    action = "shipped" if phrase.isascii() else "寄出"
    for linked in (False, True):
        assert not resolve(text, action, "", "", linked)[1]
        assert not resolve(text, action, DAY, DAY, linked)[1]
