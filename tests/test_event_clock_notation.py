"""A partial timestamp, zone or interval must not become a naked time of day."""

from dataclasses import replace

import pytest
from lmem.memory.events import Argument, EventFrame, retain_time_labels, reconcile_event

BASE = EventFrame("ferry")


@pytest.mark.parametrize(
    "surface, expected",
    [
        ("8:30 p.m.", "8:30 pm"),
        ("8:30 p.m", "8:30 pm"),
        ("8:30 P.M.", "8:30 pm"),
        ("8:30 a.m.", "8:30 am"),
        ("8:30 a. m.", "8:30 am"),
        ("12 A.M.", "12 am"),
        ("7 p.m.", "7 pm"),
        ("8P.M.", "8 pm"),
        ("7 AM", "7 am"),
        ("10:45pm", "10:45pm"),
        ("15:20", "15:20"),
        ("０９：０８ Ｐ．Ｍ．", "09:08 pm"),
    ],
)
def test_keep_meridiem_on_recovered_time(surface, expected):
    s = "I boarded at " + surface
    if not s.endswith("."):
        s += "."
    frame = retain_time_labels(BASE, s, "boarded", "")
    assert frame.arguments == (Argument("clock", expected),)
    assert retain_time_labels(frame, s, "boarded", "") == frame
    enriched, when = reconcile_event(BASE, "2025-01-04", s, "boarded", "", max_chars=128)
    assert enriched == frame and not when


@pytest.mark.parametrize(
    "surface",
    [
        "7:20 p.m. to 7:40 p.m.",
        "7:20 through 9:30",
        "7:20 p.m. or 8:20 p.m.",
        "7:20 p.m. and 8:20 p.m.",
        "7:20 p.m. until midnight",
        "7:20 p.m. — 9:00",
        "7:20 p.m. EDT",
        "7:20 pm Eastern time",
        "7:20 p.m. (PDT)",
        "7:20 pm ET",
        "7:20 pm UTC-7",
        "7:20 +04:00",
        "7:20pm+0100",
        "7:20 pm (UTC+1)",
        "7:20 p.m. +/- 15 min",
        "7:20 ±5 min",
        "7:20 instead of 8:00",
        "7:20 rather than 8:00",
        "7:20:15",
        "23:00 p.m.",
        "7:20 p.m.-ish",
        "7:20 p.m. sharp or later",
        "7:20 p.m. every day",
        "7:20 p.m. on weekdays",
    ],
)
def test_no_unqualified_clock_from_longer_time_expression(surface):
    s = "I boarded at " + surface
    assert retain_time_labels(BASE, s, "boarded", "") == BASE


@pytest.mark.parametrize("surface", ["8 p.m.", "8:00 p. m.", "８ Ｐ．Ｍ．"])
def test_existing_clock_is_never_duplicated(surface):
    obj = replace(BASE, arguments=(Argument("departure", surface),))
    assert retain_time_labels(obj, "I boarded at 8:00 pm.", "boarded", "") == obj


@pytest.mark.parametrize(
    "s",
    [
        "I boarded at 8:00 p.m. Yesterday I ran.",
        "I boarded at 8:00 p.m. I met Rui at dawn.",
    ],
)
def test_clock_abbreviation_does_not_import_the_next_event_date(s):
    a, b = reconcile_event(BASE, "2025-06-18", s, "boarded", "", max_chars=128)
    assert not b and a.arguments == (Argument("clock", "8:00 pm"),)


@pytest.mark.parametrize(
    "s",
    [
        "我在下午三点半至五点之间登船。",
        "我在下午三点半左右登船。",
        "我在下午三点半（北京时间）登船。",
        "我在下午三点半 UTC+8 登船。",
        "我在下午三点半或四点登船。",
        "我在下午三点半或者四点登船。",
        "我在下午三点半到下午四点之间登船。",
    ],
)
def test_zh_zone_and_range_never_lose_the_qualifier(s):
    assert retain_time_labels(BASE, s, "登船", "") == BASE


@pytest.mark.parametrize(
    "surface, role, bare, expected",
    [
        ("8:30 p.m.", "clock", "8:30", "8:30 pm"),
        ("8:30 pm", "time", "8:30", "8:30 pm"),
        ("8:30 am", "clock", "8:30", "8:30 am"),
        ("8:30 p.m.", "时刻", "８：３０", "8:30 pm"),
        ("12:00 a.m.", "clock", "12:00", "12:00 am"),
        ("8:30 p.m.", "clock", "7:30", "7:30"),
        ("8:30 p.m.", "clock", "20:30", "20:30"),
        ("8:30 p.m.", "clock", "8:30 am", "8:30 am"),
        ("8:30 p.m.", "duration", "8:30", "8:30"),
        ("8:30 p.m.", "clock", "8:30 approx", "8:30 approx"),
        ("8:30 p.m. ET", "clock", "8:30", "8:30"),
        ("8:30 p.m. through 9:00 p.m.", "clock", "8:30", "8:30"),
    ],
)
def test_recover_only_an_explicit_meridiem_on_same_clock(surface, role, bare, expected):
    obj = replace(BASE, arguments=(Argument(role, bare),))
    text = "I boarded at " + surface
    result = retain_time_labels(obj, text, "boarded", "")
    assert result.arguments == (Argument(role, expected),)
    assert retain_time_labels(result, text, "boarded", "") == result


def test_repeated_clock_values_do_not_acquire_the_same_period():
    obj = replace(BASE, arguments=(Argument("clock", "8:30"), Argument("clock", "8:30")))
    assert retain_time_labels(obj, "I boarded at 8:30 p.m.", "boarded", "") == obj


@pytest.mark.parametrize(
    "s",
    [
        "我在北京时间下午三点半登船。",
        "我在当地时间下午三点半登船。",
        "我在下午三点半（當地時間）登船。",
        "我在下午三点半及四点半各登船一次。",
    ],
)
def test_competing_zh_clock_and_local_time(s):
    assert retain_time_labels(BASE, s, "登船", "") == BASE


@pytest.mark.parametrize(
    "s",
    [
        "I boarded at 8:30 pm plus or minus 15 minutes.",
        "I boarded at 8:30 p.m. every Sunday.",
        "I boarded at 8:30 p.m. (local time).",
        "I boarded at 8:30 p.m. each month.",
        "I boarded at 8:30 P.M. UTC+1.",
    ],
)
def test_qualification_after_abbreviation(s):
    assert retain_time_labels(BASE, s, "boarded", "") == BASE
