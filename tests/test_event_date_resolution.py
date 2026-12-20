"""Independent calendar invariants, no remote data or model needed."""
from datetime import date, timedelta

import pytest

from scripts import benchmark_event_dates
from lmem.memory.events import EventFrame, anchored_time, event_time, retain_relative_week
from scripts.benchmark_event_dates import measure


def resolve(phrase, day="2026-01-01"):
    frame = EventFrame.from_fields("meeting", [], phrase)
    return anchored_time(frame, day, phrase, phrase)


@pytest.mark.parametrize("phrase", [
    "February 29, 2024", "the 29th of February 2024", "29 Feb 2024", "Feb 29th 2024",
    "2024-02-29", "2024/2/29", "29/02/2024", "2/29/2024",
    "2024年2月29日", "二零二四年二月二十九号", "二〇二四年二月二十九日",
])
def test_explicit_dates_have_the_same_day_in_both_orders(phrase):
    assert resolve(phrase) == "2024-02-29"


@pytest.mark.parametrize("phrase", [
    "February 29, 2100", "29 February 2023", "二零二六年二月三十日", "2025年十五月六日",
    "2/5/2026", "2024/01-07", "02/03/04", "March 12th", "每周五", "on Wednesday",
    "one month", "三个月", "two months after the race", "交付前两年", "年底", "2023年后",
    "2.5 days ago", "three business days ago", "about a week ago", "半个月前", "2025-W05",
])
def test_unsupported_ambiguous_and_invalid_dates_remain_unspecified(phrase):
    assert resolve(phrase) == ""


@pytest.mark.parametrize("report", ["2026-01-01", "2000-02-29", "2024-12-30", "2027-01-03"])
def test_calendar_week_across_leap_years_and_year_changes(report):
    day = date.fromisoformat(report)
    monday = day - timedelta(days=day.weekday())
    for delta, zh, en in [(-1, "上", "last"), (0, "本", "this"), (1, "下", "next")]:
        for i, name in enumerate("Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()):
            expected = (monday + timedelta(days=7 * delta + i)).isoformat()
            assert resolve(zh + "周" + "一二三四五六日"[i], report) == expected
            assert resolve(zh + "星期" + "一二三四五六天"[i], report) == expected
            assert resolve(f"{name} of {en} week", report) == expected
            assert resolve(f"{en} week on {name}", report) == expected


@pytest.mark.parametrize("expression,day,expected", [
    ("a month ago", "2024-03-31", "2024-02"), ("两个月前", "2024-01-01", "2023-11"),
    ("in three months", "2026-11-30", "2027-02"), ("3 years ago", "2024-02-29", "2021"),
    ("两年后", "2024-02-29", "2026"), ("in a year", "9999-02-01", ""),
    ("2 months ago", "0001-01-02", ""), ("a week ago", "2024-03-01", "2024-02-23"),
    ("two weeks from now", "2024-02-16", "2024-03-01"),
])
def test_calendar_units_do_not_invent_a_finer_precision(expression, day, expected):
    assert resolve(expression, day) == expected


@pytest.mark.parametrize("text,quote,expected", [
    ("我上个星期五接了新项目。", "接了", "2025-12-26"),
    ("上周四，我收到了申请。", "收到", "2025-12-25"),
    ("I paid on Tuesday of this week.", "paid", "2025-12-30"),
    ("I paid on 13 February 2021.", "paid", "2021-02-13"),
    ("我在两个月前付款了。", "付款", "2025-11"),
    ("I paid 1.5 days ago.", "paid", ""),
    ("I paid half a week ago.", "paid", ""),
    ("I finished in two days.", "finished", ""),
    ("I'll finish in two days.", "finish", "2026-01-03"),
    ("I paid for next week on Friday.", "paid", ""),
    ("我在交货两个月后付款。", "付款", ""),
    ("我下周一收货，上周五已付款。", "付款", "2025-12-26"),
])
def test_calendar_rules_apply_in_the_event_clause(text, quote, expected):
    assert event_time(EventFrame("fee"), "2026-01-01", text, quote, "") == expected


@pytest.mark.parametrize("text,quote,expected", [
    ("I returned the bike last week.", "returned", "last week"),
    ("Last Friday, I returned the bike.", "returned", "last friday"),
    ("我上周末归还了自行车。", "归还", "上周末"),
    ("上周，我送还了单车。", "送还", "上周"),
    ("上周借的车我今天归还了。", "归还", ""),
    ("我上周四归还了单车。", "归还", ""),
    ("I returned it the week before last week.", "returned", ""),
    ("I returned it by last week.", "returned", ""),
    ("I didn't return it last Friday.", "return", ""),
    ("I will pay for next week's order.", "pay", ""),
    ("I might return it this week or next week.", "return", ""),
    ("I booked a flight for next Friday.", "booked", ""),
    ("I borrowed it last week. Then I returned it.", "returned", ""),
])
def test_unknown_week_keeps_only_a_bounded_time_qualifier(text, quote, expected):
    frame = EventFrame.from_fields("bike", ["fee=12"])
    enriched = retain_relative_week(frame, text, quote)
    assert enriched.when == expected
    assert enriched.focus == frame.focus and enriched.arguments[:1] == frame.arguments
    assert retain_relative_week(enriched, text, quote) == enriched
    if expected:
        assert not event_time(enriched, "2026-01-01", text, quote, "")


def test_never_replace_or_duplicate_an_existing_time_qualifier():
    for fields in [["when=4 pm"], ["start=last Friday"], ["day=next week"], ["at=tomorrow"]]:
        frame = EventFrame.from_fields("trip", fields)
        assert retain_relative_week(frame, "I returned last Friday.", "returned") == frame


def test_calendar_probe_counts_ambiguous_duplicate_and_incomplete_data_separately():
    def entry(text, past, future):
        return {"Type": "date", "Text": text,
                "Value": {"PastResolution": {"date": past}, "FutureResolution": {"date": future}}}

    good = entry("上周三", "2025-12-24", "2025-12-24")
    ambiguous = entry("March 1", "2025-03-01", "2026-03-01")
    counts = measure([{"Context": {"ReferenceDateTime": "2026-01-01T09:00:00"},
                       "Results": [good, good, ambiguous, {}, entry("on sale", "2025-01-01", "2025-01-01")]}])
    assert counts["results"] == 5 and counts["duplicates"] == counts["excluded"] == 1
    assert counts["unambiguous"] == 2 and counts["correct_day"] == counts["unknown"] == 1
    assert counts["ambiguous"] == 1 and counts["ambiguous_specific_day"] == 0


def test_weekday_probe_checks_all_forms_on_both_sides_of_leap_day():
    days = (date(2024, 2, 26) + timedelta(days=i) for i in range(7))
    report = benchmark_event_dates.measure_weekdays(days)
    assert set(report) == {"standard", "parenthetical"}
    for groups in report.values():
        assert set(groups) == {"consistent", "conflict"}
        for counts in groups.values():
            assert dict(counts) == {"cases": 56, "complete_errors": 0, "omitted_errors": 0, "proposed_errors": 0}


def test_weekday_probe_detects_blind_acceptance_of_a_suggested_date(monkeypatch):
    def trust_suggestion(event, reference, text, action, proposed, **kwargs):
        return event, proposed

    monkeypatch.setattr(benchmark_event_dates, "reconcile_event", trust_suggestion)
    report = benchmark_event_dates.measure_weekdays([date(2026, 1, 1)])
    for groups in report.values():
        assert groups["consistent"]["omitted_errors"] == groups["conflict"]["proposed_errors"] == 8
        assert groups["consistent"]["proposed_errors"] == groups["conflict"]["omitted_errors"] == 0


@pytest.mark.parametrize("options", [[], ["--weekday-year", "999"], ["--weekday-year", "10000"]])
def test_calendar_probe_rejects_missing_input_or_invalid_year(monkeypatch, options):
    monkeypatch.setattr("sys.argv", ["benchmark_event_dates.py", *options])
    with pytest.raises(SystemExit) as exc:
        benchmark_event_dates.main()
    assert exc.value.code == 2
