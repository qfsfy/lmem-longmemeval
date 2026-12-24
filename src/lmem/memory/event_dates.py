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

# An adjacent weekday is independent evidence for a complete date. Never
# use a weekday to choose between two plausible numeric date conventions.
_ZH_WEEK_LABEL = r"(?:周|星期|礼拜)[一二三四五六日天]"
_WEEK_LABEL = re.compile(rf"(?:{_WEEKDAY}|{_ZH_WEEK_LABEL})", re.I)
_COMPLETE_DAY = (rf"(?:{_NAMED.pattern}|{_NAMED_ZH.pattern}|\d{{4}}[-/.]\d\d?[-/.]\d\d?"
                 r"|\d\d?[-/]\d\d?[-/]\d{4})")
_WEEKDAY_DATE = re.compile(
    rf"(?<![a-z0-9])(?:on )?(?:{_WEEK_LABEL.pattern}(?![a-z])[ \t]*(?:,[ \t]*)?"
    rf"(?:{_COMPLETE_DAY}|\([ \t]*{_COMPLETE_DAY}[ \t]*\))"
    rf"|{_COMPLETE_DAY}[ \t]*(?:\([ \t]*{_WEEK_LABEL.pattern}[ \t]*\)|{_ZH_WEEK_LABEL}"
    rf"|(?:,[ \t]*)?{_WEEK_LABEL.pattern}(?=[ \t]*(?:$|[.。!?！？,;；]))))"
    r"(?![a-z0-9])", re.I)

_RELATIVE = r"(last|this|next)"
_MONTH_DAY = rf"(?:{_MONTH} (?:the )?{_DAY}|(?:the )?{_DAY} (?:of )?{_MONTH})"
_DAY_IN_MONTH_ZH = re.compile(rf"(上|下|本|这)个?月({_NUM})[日号]")
_DAY_IN_MONTH_EN = re.compile(rf"(?:on )?(?:the )?({_DAY}) of {_RELATIVE} month")
_MONTH_THEN_DAY = re.compile(rf"{_RELATIVE} month on (?:the )?({_DAY})")
_DATE_IN_YEAR_ZH = re.compile(rf"(去|今|明)年({_NUM})月(?:({_NUM})[日号])?(?![0-9一二三四五六七八九十])")
_DATE_IN_YEAR = re.compile(rf"((?:on )?{_MONTH_DAY}) (?:of )?{_RELATIVE} year")
_YEAR_THEN_DATE = re.compile(rf"{_RELATIVE} year (on {_MONTH_DAY})")
_MONTH_IN_YEAR = re.compile(rf"(?:in ({_MONTH}) (?:of )?|({_MONTH}) of ){_RELATIVE} year")
_PERIODS = (_DAY_IN_MONTH_ZH, _DAY_IN_MONTH_EN, _MONTH_THEN_DAY, _DATE_IN_YEAR_ZH,
            _DATE_IN_YEAR, _YEAR_THEN_DATE, _MONTH_IN_YEAR)
PERIOD = re.compile("|".join(p.pattern for p in _PERIODS))
PERIOD_RANGE = re.compile(
    rf"\s*(?:[–~—-]|(?:到|至)\s*(?=[0-9一二三四五六七八九十上下本这去今明])"
    rf"|(?:to|through)\s+(?:the )?(?=[0-9]|{_MONTH}\b))")
_SHIFT = {"last": -1, "this": 0, "next": 1, "去": -1, "今": 0, "明": 1,
          "上": -1, "下": 1, "本": 0, "这": 0}


def date_in_period(phrase: str, reported: date) -> str:
    """Calendar fields inside an explicit relative month/year, with no day clamping."""
    try:
        if m := (_DAY_IN_MONTH_ZH.fullmatch(phrase) or _DAY_IN_MONTH_EN.fullmatch(phrase)
                 or _MONTH_THEN_DAY.fullmatch(phrase)):
            direction, num = (m[2], m[1]) if m.re is _DAY_IN_MONTH_EN else (m[1], m[2])
            y, index = divmod(reported.year * 12 + reported.month - 1 + _SHIFT[direction], 12)
            return date(y, index + 1, calendar_number(num.rstrip("strdnh"))).isoformat()
        if m := _DATE_IN_YEAR_ZH.fullmatch(phrase):
            value = date(reported.year + _SHIFT[m[1]], calendar_number(m[2]), calendar_number(m[3] or "1"))
            return value.isoformat() if m[3] else value.isoformat()[:7]
        if m := (_DATE_IN_YEAR.fullmatch(phrase) or _YEAR_THEN_DATE.fullmatch(phrase)):
            direction, label = (m[2], m[1]) if m.re is _DATE_IN_YEAR else (m[1], m[2])
            return absolute_day(f"{label} {reported.year + _SHIFT[direction]:04d}")
        if m := _MONTH_IN_YEAR.fullmatch(phrase):
            return absolute_month(f"{m[1] or m[2]} {reported.year + _SHIFT[m[3]]:04d}")
    except ValueError:
        return ""
    return ""


# Calendar labels missing a year or a date convention remain literal. Do
# not turn bare ratios, sports scores or clock ranges into timestamps.
PARTIAL_DAY = re.compile(
    rf"\bon (?:{_MONTH} (?:the )?{_DAY}|{_DAY} (?:of )?{_MONTH}|"
    rf"(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01]))(?![\d/]|,?\s+\d{{4}}|\s+of\b)"
    r"|(?<![\d年])(?:0?[1-9]|1[0-2])月(?:0?[1-9]|[12]\d|3[01])[日号]", re.I)
_CLOCK_HM = r"(?:[01]?\d|2[0-3]):[0-5]\d"
_MERIDIEM = r"(?:0?[1-9]|1[012])(?::[0-5]\d)?\s*(?:am|pm)"
_HOUR_ZH = r"(?:0?\d|1[0-2]|零|一|二|两|兩|三|四|五|六|七|八|九|十[一二]?)"
_MINUTE_ZH = r"(?:[0-5]?\d|[零一二三四五]?[一二三四五六七八九]|[一二三四五]?十[一二三四五六七八九]?)"
# A relative day part can itself be the period of a clock ("昨晚8:30").
# Keep both pieces literal and require a complete hour/minute expression.
_DAY_PART = r"(?:今早|今晨|今晚|昨晚|明早|明晚)"
_LOCAL_PERIOD = rf"(?:上午|下午|早上|晚上|中午|凌晨|傍晚|{_DAY_PART})"
_LOCAL_HOUR = rf"(?:{_CLOCK_HM}|{_HOUR_ZH}[点點时時](?:半|[一三]刻|{_MINUTE_ZH}分)?)"
_CLOCK_END = r"(?![\d:一二三四五六七八九十零两兩半多刻几幾余餘])"
JOINED_DAY = rf"{_DAY_PART}(?=\d)(?={_LOCAL_HOUR}{_CLOCK_END})"
_CLOCK_EN = rf"(?P<en>{_MERIDIEM}|{_CLOCK_HM})(?![\w:]|\s*(?:am|pm)\b)"
_CLOCK_ZH = rf"(?P<zh>{_LOCAL_PERIOD}[ \t]*{_LOCAL_HOUR}){_CLOCK_END}"
CLOCK = re.compile(rf"\bat {_CLOCK_EN}|{_CLOCK_ZH}", re.I)
_LITERAL_CLOCK = re.compile(rf"(?<![\w:.]){_CLOCK_EN}|{_CLOCK_ZH}", re.I)
_PRONOUN = r"[我你他她][们們]?[将將会會]?"
_STAMP = re.compile(
    rf"(?:(?P<subject>{_PRONOUN})[ \t]*)?(?:(?P<at>[于於在])[ \t]*)?"
    r"(?:(?P<day>[\u3400-\u9fff〇0-9]{1,18}(?<!\d)|\d{4}[-/.]\d\d?[-/.]\d\d?(?=[ \t]))[ \t]*)?"
    r"(?P<time>(?:[01]\d|2[0-3])(?::[0-5]\d|[时時][0-5]\d分))[ \t]*"
    rf"(?(subject)|,[ \t]*{_PRONOUN}[ \t]*)")


def numeric_stamp(text: str, anchor: str) -> tuple[str, str] | None:
    """A Chinese pre-verbal HH:MM stamp, with no meridiem or extra precision.

    Match the quoted predicate directly. A colon between numbers alone
    does not establish a time. The caller must resolve the entire day label.
    """
    if not anchor or len(text) > 256 or text.count(anchor) != 1:
        return None
    source = text.strip()
    m = _STAMP.match(source)
    if not m or not (m["day"] or m["at"]):
        return None
    day = m["day"] or ""
    if day and (day.endswith(("早", "晨", "晚", "午")) or day == "刚才"):
        return None  # Day parts already have their own, more precise grammar.
    start = text.index(anchor) - (len(text) - len(text.lstrip()))
    action = source[m.end():].rstrip("。!.")
    if (start != m.end()
            or not re.fullmatch(r"[\u3400-\u9fff]{2,48}", action)
            or re.match(r"[前后後至约約差过過分秒]|左右|上下|[之以][前后後]", action)
            or re.search(r"[的没沒不或及和再才后前一二三四五六七八九十]", action)):
        return None
    return day, m["time"]


_EN_BOUND = re.compile(
    r"\b(?:no (?:earlier|later) than|(?:not )?(?:before|after)|by|around|about|approximately|roughly)[ \t]+$")
_ZH_BOUND = re.compile(r"(?:(?:大?[约約]|大概|大致|最早|最晚|最[迟遲])在?|不?[早晚迟遲][于於])$")
_ZH_BOUND_END = re.compile(r"(?:[之以][前后後]|左右|上下)")


def qualified_clock(value: str, clause: str, anchor: str) -> str:
    """Restore a qualifier on one existing clock. Never infer a different time.

    All inputs have case and punctuation normalized. Require a direct
    attachment to the quoted action, not just a clock elsewhere in the turn.
    """
    literal = _LITERAL_CLOCK.fullmatch(value.removeprefix("at "))
    if not literal or not anchor or clause.count(anchor) != 1 or len(clause) > 512:
        return ""
    matches = list(_LITERAL_CLOCK.finditer(clause))
    if len(matches) != 1:
        return ""
    clock, = matches
    if clock[0].replace(" ", "") != literal[0].replace(" ", ""):
        return ""
    start, end = clock.span()
    left, right = clause[:start], clause[end:]
    pos = clause.index(anchor)
    if clock["en"]:
        # Only an adjacent post-verbal bound at the end of the clause.
        prefix = _EN_BOUND.search(left)
        if (not prefix or right.strip(" \t.!") or pos >= prefix.start()
                or _EN_BOUND.search(left[:prefix.start()])
                or re.search(r"\b(?:not|nor|or|and|instead of|except|either)\s+$", left[:prefix.start()])
                or clause[pos + len(anchor):prefix.start()].strip() not in ("", "at")):
            return ""
        start = prefix.start()
    else:
        # A single pre-verbal bound immediately before the action.
        prefix, suffix = _ZH_BOUND.search(left), _ZH_BOUND_END.match(right)
        if bool(prefix) == bool(suffix):
            return ""
        if prefix:
            start = prefix.start()
        else:
            end += suffix.end()
        if (not re.fullmatch(r"\s*[我你他她][们們]?[会會将將]?在?", clause[:start])
                or not pos <= end < pos + len(anchor)
                or re.match(r"(?:[前后後或至到]|左右|上下|[之以][前后後]|[一二三四五六七八九十\d])", clause[end:])):
            return ""
    return clause[start:end]


# The same grammar is used to find potential anchors and to resolve a selected
# phrase. More than one anchor in the local clause usually means abstention.
DAY_PATTERNS = (PERIOD, _WEEK_EN, _WEEK_ZH, _WEEKDAY_DATE, _NAMED, _NAMED_ZH,
                re.compile(r"(?:on )?[0-9]{1,2}[-/][0-9]{1,2}[-/][0-9]{4}"))
MONTH_PATTERNS = (_NAMED_MONTH, _NAMED_MONTH_ZH)


def calendar_number(value: str) -> int:
    if value.isascii():
        return int(value)
    if not re.fullmatch(r"(?:[一二三四五六七八九]|[一二三四五六七八九]?十[一二三四五六七八九]?)", value):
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
            return date(int(m[1].translate(_NUMERALS)), calendar_number(m[2]), 1).isoformat()[:7]
    except ValueError:
        return ""
    return ""


def absolute_day(phrase: str) -> str:
    """Parse a fully specified day. Never assume a numeric date convention."""
    if _WEEKDAY_DATE.fullmatch(phrase):
        day = _WEEK_LABEL.search(phrase)
        name = day[0].casefold()
        if name in _WEEKDAYS:
            number = _WEEKDAYS.index(name)
        elif re.fullmatch(_ZH_WEEK_LABEL, name):
            number = "一二三四五六日".index(name[-1].replace("天", "日"))
        else:
            return ""  # Unicode case-insensitive matches need not be valid weekday names.
        literal = (phrase[:day.start()] + phrase[day.end():]).removeprefix("on ").strip(" ,()\t")
        resolved = _plain_day(literal)
        return resolved if resolved and date.fromisoformat(resolved).weekday() == number else ""
    return _plain_day(phrase)


def weekday_commas(text: str, left: int) -> set[int]:
    """Keep punctuation internal to a weekday/date pair inside its clause."""
    if text.find(",", left) < 0 or not _WEEK_LABEL.search(text, left):
        return set()
    return {i for pair in _WEEKDAY_DATE.finditer(text, left)
            for i in range(pair.start(), pair.end()) if text[i] == ","}


_PARTIAL_OR_NAMED = re.compile(rf"{PARTIAL_DAY.pattern}|\b{_MONTH_DAY}\b", re.I)


def english_partial_day(clause: str) -> re.Match | None:
    """Accept one local month/day, with or without 'on'. Weekday pairs need a full date."""
    if _WEEK_LABEL.search(clause):
        return None
    matches = list(_PARTIAL_OR_NAMED.finditer(clause))
    if len(matches) == 1 and matches[0][0].isascii() and not PERIOD_RANGE.match(clause, matches[0].end()):
        return matches[0]
    return None


def paired_weekday(clause: str) -> tuple[re.Match | None, bool]:
    """A paired weekday must be unique and consistent with the absolute date."""
    pair = _WEEKDAY_DATE.search(clause) if _WEEK_LABEL.search(clause) else None
    conflict = bool(pair and (not absolute_day(pair[0]) or len(_WEEK_LABEL.findall(clause)) != 1
                              or re.search(r"(?:\b(?:next|this|last)\s+|[上下本这]个?\s*)$", clause[:pair.start()])))
    return pair, conflict


def _plain_day(phrase: str) -> str:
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
            return date(int(m[1].translate(_NUMERALS)), calendar_number(m[2]), calendar_number(m[3])).isoformat()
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
