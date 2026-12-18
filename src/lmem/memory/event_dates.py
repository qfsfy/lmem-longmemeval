"""Calendar arithmetic for explicitly anchored English and Chinese dates.

No prompt or corpus knowledge. Weekdays without a week, ambiguous numeric
dates, and unqualified durations do not identify an occurrence day.
"""
from __future__ import annotations

from datetime import date
import re

from .fact_relations import MONTH_NAMES

_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_WEEKDAY = "(?:" + "|".join(_WEEKDAYS) + ")"
_WEEK = r"(?:last|this|next) week"
_WEEK_EN = re.compile(
    rf"(?:on )?(?:({_WEEKDAY}) (?:of )?({_WEEK})|({_WEEK})(?:'s| on)? ({_WEEKDAY}))")
_WEEK_ZH = re.compile(r"(上上|下下|上|本|这|下)个?(?:周|星期|礼拜)([一二三四五六日天])")
# Retain a relative week or weekday as such. 'Next Monday' can mean the
# coming Monday or the Monday of next week. Never choose between them.
WEEK_PHRASE = re.compile(
    rf"\b(?:last|this|next) (?:weekend|week|{_WEEKDAY})\b"
    r"|(?:上上|下下|上|本|这|下)个?(?:周末|周|星期|礼拜)(?![一二三四五六日天])", re.I)
_MONTH_ALIASES = {word: i for i, name in enumerate(MONTH_NAMES, 1) for word in (name, name[:3])}
_MONTH_ALIASES["sept"] = 9
MONTH_END = re.compile(r"\b(?:" + "|".join(_MONTH_ALIASES) + r")$", re.I)
_MONTH = "(?:" + "|".join(_MONTH_ALIASES) + r")\.?"
_DAY = r"[0-9]{1,2}(?:st|nd|rd|th)?"
_NAMED = re.compile(
    rf"(?:on )?(?:({_MONTH}) (?:the )?({_DAY})|(?:the )?({_DAY}) (?:of )?({_MONTH})),? ([0-9]{{4}})")
_NUMERALS = str.maketrans("零〇一二三四五六七八九", "00123456789")
_NUM = r"(?:[0-9]{1,2}|[一二三四五六七八九十]{1,3})"
_NAMED_ZH = re.compile(rf"([0-9零〇一二三四五六七八九]{{4}})年({_NUM})月({_NUM})[日号]")
_NAMED_MONTH = re.compile(rf"(?:in )?({_MONTH}),? ([0-9]{{4}})")
_NAMED_MONTH_ZH = re.compile(rf"([0-9零〇一二三四五六七八九]{{4}})年({_NUM})月(?![0-9一二三四五六七八九十])")
_YEAR_FIRST = re.compile(r"([0-9]{4})([-/.])([0-9]{1,2})\2([0-9]{1,2})")
_YEAR_LAST = re.compile(r"([0-9]{1,2})([-/])([0-9]{1,2})\2([0-9]{4})")

# Calendar labels missing a year or a date convention remain literal. Do
# not turn bare ratios, sports scores or clock ranges into timestamps.
PARTIAL_DAY = re.compile(
    rf"\bon (?:{_MONTH} (?:the )?{_DAY}|{_DAY} (?:of )?{_MONTH}|"
    rf"(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01]))(?![\d/]|,?\s+\d{{4}}|\s+of\b)"
    r"|(?<![\d年])(?:0?[1-9]|1[0-2])月(?:0?[1-9]|[12]\d|3[01])[日号]", re.I)
_CLOCK_HM = r"(?:[01]?\d|2[0-3]):[0-5]\d"
_MERIDIEM = r"(?:0?[1-9]|1[012])(?::[0-5]\d)?\s*(?:am|pm)"
_HOUR_ZH = r"(?:0?\d|1[0-2]|零|一|二|两|三|四|五|六|七|八|九|十[一二]?)"
_MINUTE_ZH = r"(?:[0-5]?\d|[零一二三四五]?[一二三四五六七八九]|[一二三四五]?十[一二三四五六七八九]?)"
CLOCK = re.compile(
    rf"\bat (?P<en>{_MERIDIEM}|{_CLOCK_HM})(?![\w:]|\s*(?:am|pm)\b)"
    rf"|(?P<zh>(?:上午|下午|早上|晚上|中午|凌晨)(?:{_CLOCK_HM}|"
    rf"{_HOUR_ZH}点(?:半|{_MINUTE_ZH}分)?))(?![\d:一二三四五六七八九十零多刻])", re.I)

# The same grammar is used to find potential anchors and to resolve a selected
# phrase. More than one anchor in the local clause usually means abstention.
DAY_PATTERNS = (_WEEK_EN, _WEEK_ZH, _NAMED, _NAMED_ZH,
                re.compile(r"(?:on )?[0-9]{1,2}[-/][0-9]{1,2}[-/][0-9]{4}"))
MONTH_PATTERNS = (_NAMED_MONTH, _NAMED_MONTH_ZH)


def _number(value: str) -> int:
    if value.isascii():
        return int(value)
    if not re.fullmatch(r"(?:[一二三四五六七八九]|[一二三]?十[一二三四五六七八九]?)", value):
        raise ValueError("Invalid day or month")
    tens, sep, units = value.translate(_NUMERALS).partition("十")
    return int(tens or "1") * 10 + int(units or "0") if sep else int(tens)


def absolute_month(phrase: str) -> str:
    """Keep the stated year and month, including the month in a past report."""
    try:
        if m := _NAMED_MONTH.fullmatch(phrase):
            month = _MONTH_ALIASES[m[1].rstrip(".")]
            return date(int(m[2]), month, 1).isoformat()[:7]
        if m := _NAMED_MONTH_ZH.fullmatch(phrase):
            return date(int(m[1].translate(_NUMERALS)), _number(m[2]), 1).isoformat()[:7]
    except ValueError:
        return ""
    return ""


def absolute_day(phrase: str) -> str:
    """Parse a fully specified day. Never assume a numeric date convention."""
    try:
        if m := _YEAR_FIRST.fullmatch(phrase.removeprefix("on ")):
            return date(int(m[1]), int(m[3]), int(m[4])).isoformat()
        if m := _YEAR_LAST.fullmatch(phrase.removeprefix("on ")):
            a, b = int(m[1]), int(m[3])
            if a <= 12 and b <= 12 and a != b:
                return ""
            return date(int(m[4]), min(a, b), max(a, b)).isoformat()
        if m := _NAMED.fullmatch(phrase):
            month = _MONTH_ALIASES[(m[1] or m[4]).rstrip(".")]
            number = (m[2] or m[3]).rstrip("stndrh")
            return date(int(m[5]), month, int(number)).isoformat()
        if m := _NAMED_ZH.fullmatch(phrase):
            return date(int(m[1].translate(_NUMERALS)), _number(m[2]), _number(m[3])).isoformat()
    except ValueError:
        return ""
    return ""


def weekday_shift(phrase: str, day: date) -> int | None:
    """Monday-based explicit calendar weeks, including year boundaries."""
    if m := _WEEK_ZH.fullmatch(phrase):
        week = {"上上": -2, "上": -1, "这": 0, "本": 0, "下": 1, "下下": 2}[m[1]]
        weekday = "一二三四五六日".index(m[2].replace("天", "日"))
    elif m := _WEEK_EN.fullmatch(phrase):
        week = {"last week": -1, "this week": 0, "next week": 1}[m[2] or m[3]]
        weekday = _WEEKDAYS.index(m[1] or m[4])
    else:
        return None
    return week * 7 + weekday - day.weekday()
