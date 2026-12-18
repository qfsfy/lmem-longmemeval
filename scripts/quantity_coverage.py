"""Offline diagnostics independent of extraction and the QA task.

Counts distinct literal value/unit pairs per source turn. A hit is weaker
than entailment: it cannot establish owner, event, qualifiers or rate basis.
This intentionally does not resolve calendar dates or infer implied units.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal
import re
import unicodedata

_UNITS = {
    "duration": {
        "day": r"days?|天",
        "week": r"weeks?|wks?|周|星期",
        "month": r"months?|个月",
        "year": r"years?|yrs?|年",
        "hour": r"hours?|hrs?|小时",
        "minute": r"minutes?|mins?|分钟",
        "second": r"seconds?|secs?|秒",
    },
    "amount": {
        "mi": r"miles?|mi",
        "km": r"km|kilomet(?:er|re)s?|公里|千米",
        "m": r"met(?:er|re)s?|米",
        "cm": r"cm|厘米",
        "kg": r"kg|kilograms?|公斤|千克",
        "g": r"grams?|克",
        "lb": r"lbs?|pounds?|磅",
        "oz": r"ounces?|oz",
        "ft": r"feet|foot|ft|英尺",
        "in": r"inches|inch|英寸",
        "l": r"lit(?:er|re)s?|升",
        "usd": r"dollars?|usd|美元",
        "eur": r"euros?|eur|欧元",
        "gbp": r"gbp|英镑",
        "cny": r"rmb|cny|人民币|元",
        "percent": r"%|percent",
    },
}
_KIND = {unit: kind for kind, names in _UNITS.items() for unit in names}
_SUFFIX = "|".join(f"(?P<{unit}>{pattern})" for units in _UNITS.values() for unit, pattern in units.items())
_CURRENCY = {"$": "usd", "€": "eur", "£": "gbp", "¥": "¥"}
_NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_VALUE = re.compile(
    rf"(?<![a-z\d.+:$€£¥-])(?<!\d,)(?:(?P<sign>[+-])\s*)?(?:"
    rf"(?P<currency>[$€£¥])\s*(?P<price>[+-]?(?:{_NUMBER}))(?!\d|[.,]\d)"
    rf"|(?P<number>{_NUMBER})\s*(?:{_SUFFIX})(?![a-z]))"
)
_CLOCK = re.compile(
    r"(?<![a-z\d:.])(\d{1,2})(?::([0-5]\d))?(?:\s*([ap])\.?m\.?|(?!\s*[ap]\.?m\b))(?![:\da-z])"
)
_SMALL = r"(?:\d{1,2}|[零一二两三四五六七八九十]{1,3})"
_LOCAL_CLOCK = re.compile(
    rf"(凌晨|早上|上午|中午|下午|晚上)\s*({_SMALL})"
    rf"(?::(\d\d)|点(?:(半)|({_SMALL})分)?)(?![\d:零一二两三四五六七八九十半多刻])"
)
_DIGITS = str.maketrans("零一二两三四五六七八九", "01223456789")


def _small_integer(text):
    value = text.translate(_DIGITS)
    if value.isdecimal():
        return int(value)
    if re.fullmatch(r"[1-5]?十[1-9]?", value):
        tens, units = value.split("十")
        return int(tens or 1) * 10 + int(units or 0)
    return -1


def _local_time(match):
    period, hour, minute, half, minutes = match.groups()
    h = _small_integer(hour)
    m = 30 if half else _small_integer(minutes or minute or "0")
    if not 0 <= m < 60 or not 0 <= h <= 23 or h == 0 and period != "凌晨":
        return " "
    if h > 12 and period not in {"下午", "晚上", "中午"}:
        return " "
    if h == 12 and period in {"早上", "上午", "晚上"}:
        return " "
    if period == "中午" and h not in {1, 2, 11, 12, 13, 14}:
        return " "
    if period in {"下午", "晚上"} or period == "中午" and h < 11:
        h = h % 12 + 12
    elif period == "凌晨":
        h = h % 12
    return f" {h:02d}:{m:02d} "


def literal_pairs(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("−", "-")
    pairs = set()
    for m in _VALUE.finditer(text):
        if m["currency"]:
            if m["sign"] and m["price"].startswith(("+", "-")):
                continue
            value = Decimal(((m["sign"] or "") + m["price"]).replace(",", ""))
            pairs.add(("amount", _CURRENCY[m["currency"]], value))
        else:
            unit = m.lastgroup
            value = Decimal(((m["sign"] or "") + m["number"]).replace(",", ""))
            if unit == "year" and abs(value) >= 1000:
                continue
            pairs.add((_KIND[unit], unit, value))
    for hour, minute, period in _CLOCK.findall(_LOCAL_CLOCK.sub(_local_time, text)):
        if not minute and not period:
            continue
        h = int(hour)
        if h > 23 or period and not 1 <= h <= 12:
            continue
        if period:
            h = h % 12 + (12 if period == "p" else 0)
        pairs.add(("clock", "minute_of_day", h * 60 + int(minute or 0)))
    return pairs


def tally(sessions, cards, refs):
    """Compare each turn with facts citing that turn in the same speaker's voice."""
    observed = {
        (s.session_id, i, t.role): literal_pairs(t.content)
        for s in sessions
        for i, t in enumerate(s.turns)
        if t.role in ("user", "assistant")
    }
    shown = defaultdict(set)
    for card in cards:
        speaker = "assistant" if card.is_assistant_statement else "user"
        # Keep the condition separate: its first word cannot complete a unit in value.
        pairs = literal_pairs(card.value) | literal_pairs(card.condition)
        for ref in refs[card.id]:
            if ref["role"] == speaker:
                shown[ref["session_id"], ref["turn_index"], speaker].update(pairs)
    result = defaultdict(Counter)
    for key, expected in observed.items():
        for item in expected:
            counts = result[f"{key[2]}/{item[0]}"]
            counts["observed"] += 1
            counts["kept"] += int(item in shown[key])
    return dict(result)
