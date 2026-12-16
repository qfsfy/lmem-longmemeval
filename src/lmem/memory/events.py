"""Structured event arguments and ordered replies, independent of source text.

Actor, predicate, assertion, observation day and calendar date already belong
to MemoryCard. This is the structured part of its value. Every stored field
must also be present in the plain projection used for indexing and recall.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import json
import re
import unicodedata

from .fact_relations import DATE_PREFIX, MONTH_NAMES, calendar_day
from .timebase import parse_day


@dataclass(frozen=True)
class Argument:
    role: str
    value: str

    def render(self) -> str:
        return f"{self.role}={self.value}" if self.role else self.value


@dataclass(frozen=True)
class EventFrame:
    """Arguments are ordered and repeatable. Reply items retain list boundaries."""

    focus: str
    arguments: tuple[Argument, ...] = ()
    # An explicit gap preserves the order of a list when a copied item must
    # be withheld. It is never filled with a snippet or a shortened sentence.
    items: tuple[str | None, ...] = ()

    @classmethod
    def from_compact(cls, value: str, *, assistant: bool = False) -> EventFrame | None:
        """Decode the writer's compact format only when it round-trips exactly.

        This operates on a new model fact, never on an archived utterance or a
        legacy card. Unnumbered attributes do not imply an ordered choice list.
        """
        focus, *parts = value.split(" | ")
        if not focus.strip() or any(not p.strip() for p in parts):
            return None
        if assistant:
            if len(parts) < 2 or not all(option_label(p, i) for i, p in enumerate(parts, 1)):
                return None
            return cls(focus, items=tuple(parts))
        args = []
        for part in parts:
            key, sep, tail = part.partition("=")
            if (sep and key == key.strip() and tail == tail.strip() and tail
                    and re.fullmatch(r"[\w][\w -]{0,47}", key)):
                args.append(Argument(key, tail))
            else:
                args.append(Argument("", part))
        return cls(focus, tuple(args))

    @classmethod
    def from_fields(cls, focus: str, fields: list[str], when: str = "") -> EventFrame:
        args = []
        for field in fields:
            field = field.strip()
            if not field:
                continue
            key, _, value = field.partition("=")
            if not value.strip() or not key.strip():
                args.append(Argument("", field))
            else:
                args.append(Argument(key.strip(), value.strip()))
        when = when.strip()
        if when and not any(a.role.casefold() in _WHEN and a.value == when for a in args):
            role = "时间" if re.search(r"[\u3400-\u9fff]", when) else "when"
            args.insert(0, Argument(role, when))
        return cls(focus.strip(), tuple(args))

    @property
    def when(self) -> str:
        """One time expression or empty if several different anchors compete."""
        values = {a.value for a in self.arguments if a.role.casefold() in _WHEN}
        return next(iter(values)) if len(values) == 1 else ""

    def render(self) -> str:
        missing = "[未收录]" if re.search(r"[\u3400-\u9fff]", self.focus) else "[item omitted]"
        return " | ".join((self.focus, *(a.render() for a in self.arguments),
                           *(v or missing for v in self.items)))

    def as_dict(self) -> dict:
        return {"focus": self.focus,
                "arguments": [{"role": a.role, "value": a.value} for a in self.arguments],
                "items": list(self.items)}

    def serialize(self, projection: str) -> str:
        if self.render() != projection:
            raise ValueError("Event no longer matches its projected value")
        return json.dumps(self.as_dict(), ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def restore(cls, data: dict | str, projection: str) -> EventFrame:
        if isinstance(data, str):
            data = json.loads(data)
        args = tuple(Argument(**entry) for entry in data["arguments"])
        result = cls(data["focus"], args, tuple(data["items"]))
        if (not isinstance(result.focus, str) or not result.focus.strip()
                or (args and result.items)
                or any(not isinstance(a.role, str) or not isinstance(a.value, str) or not a.value
                       for a in args)
                or (result.items and not any(result.items))
                or any(not isinstance(v, str) or not v for v in result.items if v is not None)
                or result.render() != projection):
            raise ValueError("Invalid event projection")
        return result


def option_label(item: str, position: int) -> str:
    """Strip an explicit matching ordinal, without treating a price or year as one."""
    match = re.match(r"(\d{1,3})(?:[.、)]\s*|\s+)(?!\d)(.+)", item)
    return match[2].strip() if match and int(match[1]) == position else ""


_WHEN = {"when", "event_date", "date", "日期", "发生时间", "时间"}
_BOUNDARY = re.compile(r"[.!?;](?=\s|$)|[。！？；\n]")
_DAYS = {"today": 0, "yesterday": -1, "tomorrow": 1, "day before yesterday": -2,
         "day after tomorrow": 2, "今天": 0, "昨天": -1, "前天": -2, "明天": 1, "后天": 2,
         "later today": 0, "earlier today": 0, "this morning": 0,
         "this afternoon": 0, "this evening": 0, "tonight": 0, "last night": -1,
         "昨晚": -1, "今早": 0, "今晚": 0, "今天上午": 0, "今天下午": 0, "明早": 1, "明晚": 1,
         "just now": 0, "今日": 0, "今晨": 0, "今儿": 0, "刚才": 0}
_MONTHS = {"last month": -1, "this month": 0, "next month": 1,
           "上个月": -1, "上月": -1, "本月": 0, "这个月": 0, "下个月": 1, "下月": 1}
_YEARS = {"last year": -1, "this year": 0, "next year": 1,
          "去年": -1, "今年": 0, "明年": 1}
_COUNT = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
          "seven": 7, "eight": 8, "nine": 9, "ten": 10, "一": 1, "两": 2, "二": 2,
          "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _options(values):
    return "|".join(map(re.escape, sorted(values, key=len, reverse=True)))


# This small grammar enumerates calendar expressions, not event topics. A
# duration, clock, week number or bare integer is not an occurrence date.
_DEICTIC = _options((*_DAYS, *_MONTHS, *_YEARS))
_NUMBER = rf"(?:[0-9]{{1,4}}|{_options(_COUNT)})"
_MARKER = re.compile(
    rf"(?<![a-z0-9])(?:{_DEICTIC}|{DATE_PREFIX.pattern}|in {_NUMBER} (?:days?|weeks?)"
    rf"|{_NUMBER} (?:days?|weeks?) ago|{_NUMBER}(?:天|周)(?:前|后))(?![a-z0-9])", re.I)
_CLAUSE = re.compile(r"[,，]|\b(?:but|whereas|while|then)\b|但是|不过|然后|而我", re.I)
_INDIRECT = re.compile(
    r"\b(?:before|after|since|until|following|prior to|later|earlier|every|each|within|during"
    r"|last week|next week|this week|weekend|for the past)\b"
    r"|(?:之?[前后]|以来|次日|翌日|第[一二两三四五六七八九十\d]+天|每[天日周月年]|[上下本这]周|周末)", re.I)


def _relative_days(value: str) -> int | None:
    """Only direct offsets from the reporting day. No fuzzy/weekday arithmetic."""
    if value in _DAYS:
        return _DAYS[value]
    m = re.fullmatch(r"(?:(in) )?(\w+) (days?|weeks?)( ago)?", value)
    if m and bool(m[1]) != bool(m[4]):
        direction = 1 if m[1] else -1
        count, week = m[2], m[3].startswith("week")
    elif m := re.fullmatch(r"(\d{1,4}|[一二两三四五六七八九十])(天|周)(前|后)", value):
        direction = 1 if m[3] == "后" else -1
        count, week = m[1], m[2] == "周"
    else:
        return None
    n = int(count) if re.fullmatch(r"[0-9]{1,4}", count) else _COUNT.get(count)
    return direction * n * (7 if week else 1) if n is not None else None


def _at_quote(text: str, quote: str) -> str:
    """Limit calendar evidence to the unique clause containing the primary quote."""
    if not quote:
        return text
    if text.count(quote) != 1 or _BOUNDARY.search(quote.rstrip(".!?;。！？；")):
        return ""
    start = text.index(quote)
    end = start + len(quote)
    left = 0
    for boundary in _BOUNDARY.finditer(text):
        if boundary.end() <= start:
            left = boundary.end()
        elif boundary.end() >= end:
            text = text[:boundary.end()]
            break
    # A fronted date and a comma inside a calendar date belong to the
    # following event. Other clauses must not lend their dates to this one.
    for boundary in _CLAUSE.finditer(text, left):
        if boundary[0] in {",", "，"}:
            prefix = text[left:boundary.start()].strip()
            if (_MARKER.fullmatch(prefix) or
                    (re.search(r"\d(?:st|nd|rd|th)?$", prefix, re.I)
                     and re.match(r"\s*\d{4}\b", text[boundary.end():]))):
                continue
        if boundary.end() <= start:
            left = boundary.end()
        elif boundary.start() >= end:
            return text[left:boundary.start()]
    return text[left:]


def _direct_time(phrase: str) -> bool:
    return (phrase in _MONTHS or phrase in _YEARS or _relative_days(phrase) is not None
            or bool(calendar_day(phrase)))


def anchored_time(frame: EventFrame, reported: str, evidence: str, quote: str = "") -> str:
    """Resolve an explicitly selected, literal deictic expression, if unambiguous.

    Never scan all numbers in a turn for dates. An interval such as 'two days
    after delivery' must keep its own anchor, not silently attach to today.
    """
    day = parse_day(reported)
    if not day or not frame.when:
        return ""
    phrase = unicodedata.normalize("NFKC", frame.when).casefold()
    delta = _relative_days(phrase)
    absolute = calendar_day(phrase)
    if not absolute and delta is None and phrase not in _MONTHS and phrase not in _YEARS:
        return ""
    text = unicodedata.normalize("NFKC", evidence).casefold()
    # A bare 'yesterday' inside 'the day before yesterday' or a clipped
    # '2 days ago' inside '12 days ago' is not the same reference.
    en = phrase.isascii()
    pattern = (r"(?<!\w)" + re.escape(phrase) + r"(?!\w)" if en
               else r"(?<![\d一二两三四五六七八九十百千万大])" + re.escape(phrase))
    hits = list(re.finditer(pattern, text))
    if len(hits) != 1:
        return ""
    prefix = text[:hits[0].start()]
    if re.search(r"(?:\b(?:before|after|by|until|about|around|roughly|almost|nearly|not|over|than)\s+"
                 r"|大约|大概|约|近|不是|不到|超过|并非|绝非|不会在)$", prefix):
        return ""
    if re.match(r"(?:[以之]?[前后]|左右|上下)", text[hits[0].end():]):
        return ""
    # An unqualified Chinese offset can also be an interval from a named
    # event (e.g. 交货三天后). Only resolve it at a boundary or clear deictic.
    if (not en and delta is not None and phrase not in _DAYS
            and re.search(r"[\u3400-\u9fff]$", prefix)
            and not re.search(r"(?:我|我们|今天起|现在起|今天算起|现在算起)$", prefix)):
        return ""
    anchor = unicodedata.normalize("NFKC", quote).casefold()
    if not re.search(pattern, _at_quote(text, anchor)):
        return ""
    if absolute:
        return absolute
    if phrase in _MONTHS:
        year, month = divmod(day.year * 12 + day.month - 1 + _MONTHS[phrase], 12)
        return f"{year:04d}-{month+1:02d}" if 1 <= year <= 9999 else ""
    if phrase in _YEARS:
        year = day.year + _YEARS[phrase]
        return f"{year:04d}" if 1 <= year <= 9999 else ""
    try:
        return (day + timedelta(days=delta)).isoformat()
    except OverflowError:
        return ""


def _local_time(clause: str, quote: str, reported: str) -> str:
    """Use a single clear date near the action when no occurrence was extracted."""
    markers = list(_MARKER.finditer(clause))
    # In '从今天起三天后', '今天' introduces the offset, not a second event.
    if len(markers) == 2 and clause[markers[0].start():markers[1].start()] in {"今天起", "今天算起"}:
        markers = markers[1:]
    if len(markers) != 1 or not quote or quote not in clause:
        return ""
    m, = markers
    # Without an explicit binding from the extractor, abstain for ranges,
    # negation, competing actions and dates describing a nested object.
    gap = re.sub(r"^\s*and\s+", "", clause[:m.start()] + " " + clause[m.end():])
    between = clause[clause.index(quote) + len(quote):m.start()]
    if (_INDIRECT.search(gap)
            or re.search(r"\b(?:between|and|or|not)\b|n['’]t\b|或者|并非|不|没", gap)
            or re.search(r"\b(?:from|to|by|until|for)\s*$", clause[:m.start()])
            or re.search(r"\bfor\s+(?![£€$¥]?\s*\d)|\b(?:that|which|scheduled|due)\b|计划于|的|至", between)
            or re.match(r"(?:'s|’s|那|这)", clause[m.end():])):
        return ""
    return anchored_time(EventFrame.from_fields("event", [], m[0]), reported, clause, quote)


def _supports_precision(clause: str, proposed: str) -> bool:
    """Allow a contextual year on a matching month/day, never on a bare count."""
    if not re.fullmatch(r"[0-9]{4}(?:-[0-9]{2}){0,2}", proposed):
        return False
    if len(proposed) == 4:
        return bool(re.search(rf"(?:\b(?:in|since|during) {proposed}\b|(?<!\d){proposed}年)", clause))
    year, month = proposed.split("-")[:2]
    if not 1 <= int(month) <= 12:
        return False
    if re.search(rf"(?<!\d){year}[-/年]0?{int(month)}(?!\d)", clause) and len(proposed) == 7:
        return True
    word = MONTH_NAMES[int(month) - 1]
    if len(proposed) == 7:
        return bool(re.search(rf"\b{word}\b(?:\s+{year}|(?!\s+\d))|(?<![\d年])0?{int(month)}月", clause))
    day = int(proposed[8:])
    # A stated year, including an invalid date, cannot be replaced by an
    # invented one. Fully specified days are handled by calendar_day.
    return bool(re.search(
        rf"(?<![\d/年-])(?:\b{word}\s+0?{day}(?:st|nd|rd|th)?\b"
        rf"|0?{int(month)}月0?{day}[日号]|0?{int(month)}/0?{day}(?![\d/]))(?!,?\s*\d{{4}})", clause))


def event_time(frame: EventFrame, reported: str, evidence: str, quote: str, proposed: str) -> str:
    """Calendar precision for one event. Observation is already stored separately."""
    when = anchored_time(frame, reported, evidence, quote)
    if when:
        return when
    if not frame.when and any(a.role.casefold() in _WHEN for a in frame.arguments):
        return ""  # Conflicting occurrence arguments.
    clause = unicodedata.normalize("NFKC", _at_quote(evidence, quote)).casefold()
    if not clause:
        return ""
    phrase = unicodedata.normalize("NFKC", frame.when).casefold()
    if phrase:
        # An explicitly selected expression that failed its evidence check
        # cannot be rescued by a guessed date or a different, nearby anchor.
        if _direct_time(phrase) and phrase in unicodedata.normalize("NFKC", evidence).casefold():
            return ""
        if _INDIRECT.search(phrase):
            return ""
    local = _local_time(clause, unicodedata.normalize("NFKC", quote).casefold(), reported)
    if local and (not phrase or local == proposed):
        return local
    if proposed and _supports_precision(clause, proposed) and (
            not _INDIRECT.search(clause) or phrase and phrase in clause and _supports_precision(phrase, proposed)):
        return proposed
    return ""
