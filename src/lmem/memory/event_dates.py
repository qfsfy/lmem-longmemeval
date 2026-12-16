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
_MONTH = "(?:" + "|".join(_MONTH_ALIASES) + r")\.?"
_DAY = r"[0-9]{1,2}(?:st|nd|rd|th)?"
_NAMED = re.compile(
    rf"(?:on )?(?:({_MONTH}) (?:the )?({_DAY})|(?:the )?({_DAY}) (?:of )?({_MONTH})),? ([0-9]{{4}})")
_NUMERALS = str.maketrans("零〇一二三四五六七八九", "00123456789")
_NUM = r"(?:[0-9]{1,2}|[一二三四五六七八九十]{1,3})"
_NAMED_ZH = re.compile(rf"([0-9零〇一二三四五六七八九]{{4}})年({_NUM})月({_NUM})[日号]")
_YEAR_FIRST = re.compile(r"([0-9]{4})([-/.])([0-9]{1,2})\2([0-9]{1,2})")
_YEAR_LAST = re.compile(r"([0-9]{1,2})([-/])([0-9]{1,2})\2([0-9]{4})")

# The same grammar is used to find potential anchors and to resolve a selected
# phrase. More than one anchor in the local clause usually means abstention.
DAY_PATTERNS = (_WEEK_EN, _WEEK_ZH, _NAMED, _NAMED_ZH,
                re.compile(r"(?:on )?[0-9]{1,2}[-/][0-9]{1,2}[-/][0-9]{4}"))


def _number(value: str) -> int:
    if value.isascii():
        return int(value)
    if not re.fullmatch(r"(?:[一二三四五六七八九]|[一二三]?十[一二三四五六七八九]?)", value):
        raise ValueError("Invalid day or month")
    tens, sep, units = value.translate(_NUMERALS).partition("十")
    return int(tens or "1") * 10 + int(units or "0") if sep else int(tens)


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
