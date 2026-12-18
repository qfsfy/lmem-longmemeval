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

from .event_dates import DAY_PATTERNS, WEEK_PHRASE, absolute_day, weekday_shift
from .fact_relations import DATE_PREFIX, MONTH_NAMES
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
            labels = [option_label(p, i).casefold() for i, p in enumerate(parts, 1)]
            # A sequence like "1 hour | 2 hours" can just be measurements.
            if (len(parts) < 2 or not all(labels)
                    or len({s.removesuffix("s") for s in labels}) == 1):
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

    @property
    def omission_marker(self) -> str:
        return "[未收录]" if re.search(r"[\u3400-\u9fff]", self.focus) else "[item omitted]"

    def render(self) -> str:
        missing = self.omission_marker
        return " | ".join((self.focus, *(a.render() for a in self.arguments),
                           *(v or missing for v in self.items)))

    def as_dict(self) -> dict:
        return {"focus": self.focus,
                "arguments": [{"role": a.role, "value": a.value} for a in self.arguments],
                "items": list(self.items)}

    def serialize(self, projection: str) -> str:
        self._validate(projection)
        return json.dumps(self.as_dict(), ensure_ascii=False, separators=(",", ":"))

    def _validate(self, projection: str) -> None:
        if (not isinstance(self.focus, str) or not self.focus.strip()
                or not isinstance(self.arguments, tuple) or not isinstance(self.items, tuple)
                or (self.arguments and self.items)
                or any(not isinstance(a, Argument) or not isinstance(a.role, str)
                       or not isinstance(a.value, str) or not a.value.strip() for a in self.arguments)
                or (self.items and not any(self.items))
                or any(not isinstance(v, str) or not v.strip() for v in self.items if v is not None)):
            raise ValueError("Invalid event projection")
        if self.render() != projection:
            raise ValueError("Event no longer matches its projected value")

    @classmethod
    def restore(cls, data: dict | str, projection: str) -> EventFrame:
        if isinstance(data, str):
            data = json.loads(data)
        if (not isinstance(data, dict) or not {"focus", "arguments", "items"} <= data.keys()
                or not isinstance(data["items"], (list, tuple))
                or not isinstance(data["arguments"], (list, tuple))
                or any(not isinstance(a, dict) or set(a) != {"role", "value"} for a in data["arguments"])):
            raise ValueError("Invalid event shape")
        args = tuple(Argument(**entry) for entry in data["arguments"])
        result = cls(data["focus"], args, tuple(data["items"]))
        result._validate(projection)
        return result


def option_label(item: str, position: int) -> str:
    """Strip an explicit matching ordinal, without treating a price or year as one."""
    match = re.fullmatch(r"(\d{1,3})(?:[.、)]\s*|\s+)([^\s\d$€£¥￥].*)", item)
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
_COUNT = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
          "seven": 7, "eight": 8, "nine": 9, "ten": 10, "一": 1, "两": 2, "二": 2,
          "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _options(values):
    return "|".join(map(re.escape, sorted(values, key=len, reverse=True)))


# This small grammar enumerates calendar expressions, not event topics. A
# duration, clock, week number or bare integer is not an occurrence date.
_DEICTIC = _options((*_DAYS, *_MONTHS, *_YEARS))
_NUMBER = rf"(?:[0-9]{{1,4}}|{_options(_COUNT)})"
_CALENDAR_DAYS = "|".join(p.pattern for p in DAY_PATTERNS)
_OFFSET = re.compile(
    rf"(?:(in) )?({_NUMBER}) (days?|weeks?|months?|years?)( ago| from now)?"
    rf"|([0-9]{{1,4}}|[一二两三四五六七八九十])(天|周|个月|年)(前|后)")
_MARKER = re.compile(
    rf"(?<![a-z0-9])(?:{_CALENDAR_DAYS}|{_DEICTIC}|{DATE_PREFIX.pattern}"
    rf"|in {_NUMBER} (?:days?|weeks?|months?|years?)"
    rf"|{_NUMBER} (?:days?|weeks?|months?|years?) (?:ago|from now)"
    rf"|{_NUMBER}(?:天|周|个月|年)(?:前|后))(?![a-z0-9])", re.I)
_CLAUSE = re.compile(r"[,，]|\b(?:but|whereas|while|then)\b|但是|不过|然后|而我", re.I)
_INDIRECT = re.compile(
    r"\b(?:before|after|since|until|following|prior to|later|earlier|every|each|within|during"
    r"|last week|next week|this week|weekend|for the past)\b"
    r"|(?:之?[前后]|以来|次日|翌日|第[一二两三四五六七八九十\d]+天|每[天日周月年]|[上下本这]周|周末)", re.I)


def _relative(value: str) -> tuple[str, int] | None:
    """Pairs of calendar unit and offset. A month is never a fixed number of days."""
    if value in _DAYS:
        return "day", _DAYS[value]
    if value in _MONTHS:
        return "month", _MONTHS[value]
    if value in _YEARS:
        return "year", _YEARS[value]
    m = _OFFSET.fullmatch(value)
    if m and m[5]:
        count = m[5]
        unit = {"天": "day", "周": "week", "个月": "month", "年": "year"}[m[6]]
        direction = 1 if m[7] == "后" else -1
    elif m and bool(m[1]) != bool(m[4]):
        count, unit = m[2], m[3].rstrip("s")
        direction = -1 if m[4] == " ago" else 1
    else:
        return None
    n = int(count) if count.isdigit() else _COUNT[count]
    if unit == "year" and m[5] and n >= 1000:
        return None  # 2023年后 is after a calendar year.
    return ("day", direction * n * 7) if unit == "week" else (unit, direction * n)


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
            if (_MARKER.fullmatch(prefix) or WEEK_PHRASE.fullmatch(prefix) or
                    (re.search(r"\d(?:st|nd|rd|th)?$", prefix, re.I)
                     and re.match(r"\s*\d{4}\b", text[boundary.end():]))):
                continue
        if boundary.end() <= start:
            left = boundary.end()
        elif boundary.start() >= end:
            return text[left:boundary.start()]
    return text[left:]


def _direct_time(phrase: str) -> bool:
    return bool(_relative(phrase) or absolute_day(phrase) or _MARKER.fullmatch(phrase))


def anchored_time(frame: EventFrame, reported: str, evidence: str, quote: str = "") -> str:
    """Resolve an explicitly selected, literal deictic expression, if unambiguous.

    Never scan all numbers in a turn for dates. An interval such as 'two days
    after delivery' must keep its own anchor, not silently attach to today.
    """
    day = parse_day(reported)
    if not day or not frame.when:
        return ""
    phrase = unicodedata.normalize("NFKC", frame.when).casefold()
    relative = _relative(phrase)
    absolute = absolute_day(phrase)
    shift = weekday_shift(phrase, day)
    if not absolute and not relative and shift is None:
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
                 r"|\d[.,/\-]|(?:half|quarter) (?:of )?"
                 r"|大约|大概|约|近|不是|不到|超过|并非|绝非|不会在)$", prefix):
        return ""
    if re.match(r"(?:[以之]?[前后]|左右|上下)", text[hits[0].end():]):
        return ""
    # An unqualified Chinese offset can also be an interval from a named
    # event (e.g. 交货三天后). Only resolve it at a boundary or clear deictic.
    if (not en and _OFFSET.fullmatch(phrase)
            and re.search(r"[\u3400-\u9fff]$", prefix)
            and not re.search(r"(?:我|我们|在|于|今天起|现在起|今天算起|现在算起)$", prefix)):
        return ""
    anchor = unicodedata.normalize("NFKC", quote).casefold()
    clause = _at_quote(text, anchor)
    if not re.search(pattern, clause):
        return ""
    # 'Finished in two weeks' states a duration. Only resolve a forward
    # offset when it is itself the whole phrase or future intent is explicit.
    if (quote and phrase.startswith("in ") and phrase != clause.strip()
            and not re.search(r"\b(?:will|shall|going to)\b|['’]ll\b", clause)):
        return ""
    if absolute:
        return absolute
    unit, delta = relative or ("day", shift)
    if unit == "month":
        year, month = divmod(day.year * 12 + day.month - 1 + delta, 12)
        return f"{year:04d}-{month+1:02d}" if 1 <= year <= 9999 else ""
    if unit == "year":
        year = day.year + delta
        return f"{year:04d}" if 1 <= year <= 9999 else ""
    try:
        return (day + timedelta(days=delta)).isoformat()
    except OverflowError:
        return ""


def _related(clause: str, quote: str, m: re.Match) -> bool:
    if not quote or quote not in clause:
        return False
    # Without an explicit binding from the extractor, abstain for ranges,
    # negation, competing actions and dates describing a nested object.
    gap = re.sub(r"^\s*and\s+", "", clause[:m.start()] + " " + clause[m.end():])
    between = clause[clause.index(quote) + len(quote):m.start()]
    if (_INDIRECT.search(gap)
            or re.search(r"\b(?:between|and|or|not)\b|n['’]t\b|或者|并非|不|没", gap)
            or re.search(r"\b(?:from|to|by|until|for)\s*$", clause[:m.start()])
            or re.search(r"\bfor\s+(?![£€$¥]?\s*\d)|\b(?:that|which|scheduled|due)\b|计划于|的|至", between)
            or re.match(r"(?:'s|’s|那|这)", clause[m.end():])):
        return False
    return True


def _local_time(clause: str, quote: str, reported: str) -> str:
    """Use a single clear date near the action when no occurrence was extracted."""
    markers = list(_MARKER.finditer(clause))
    # In '从今天起三天后', '今天' introduces the offset, not a second event.
    if len(markers) == 2 and clause[markers[0].start():markers[1].start()] in {"今天起", "今天算起"}:
        markers = markers[1:]
    if len(markers) != 1 or not _related(clause, quote, markers[0]):
        return ""
    m, = markers
    return anchored_time(EventFrame.from_fields("event", [], m[0]), reported, clause, quote)


def retain_relative_week(frame: EventFrame, evidence: str, quote: str) -> EventFrame:
    """Keep an otherwise missing relative week, without inventing a day.

    Only the closed calendar vocabulary can become an argument. Do not copy
    any adjacent words, and never rewrite a model-supplied time qualifier.
    """
    if frame.items or any(a.role.casefold() in _WHEN for a in frame.arguments):
        return frame
    clause = unicodedata.normalize("NFKC", _at_quote(evidence, quote)).casefold()
    candidates = list(WEEK_PHRASE.finditer(clause))
    if len(candidates) != 1 or _MARKER.search(clause):
        return frame
    m, = candidates
    value = m[0]
    original = frame.render().casefold()
    if (value in original or WEEK_PHRASE.search(original) or _MARKER.search(original)
            or not _related(clause, unicodedata.normalize("NFKC", quote).casefold(), m)
            or re.search(r"\b(?:about|around|early|late|by|before|after|since|until|during)\s+$|大约|临近", clause[:m.start()])
            or re.match(r"初|中|底|末|的|[一二三四五六日天]|\s+(?:on |of |in )?[a-z]+day\b", clause[m.end():])):
        return frame
    role = "when" if value.isascii() else "时间"
    return EventFrame(frame.focus, (*frame.arguments, Argument(role, value)))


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
    # invented one. Fully specified days are handled by absolute_day.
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
