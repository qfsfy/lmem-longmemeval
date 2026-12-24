"""Structured event arguments and ordered replies, independent of source text.

Actor, predicate, assertion, observation day and calendar date already belong
to MemoryCard. This is the structured part of its value. Every stored field
must also be present in the plain projection used for indexing and recall.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import timedelta
import json
import re
import unicodedata

from . import chinese_choice, chinese_time
from .event_dates import (CLOCK, DAY_PATTERNS, JOINED_DAY, MONTH_END, MONTH_PATTERNS, PARTIAL_DAY,
                          PERIOD, PERIOD_RANGE, WEEK_PHRASE, absolute_day, absolute_month, calendar_number,
                          date_in_period, english_partial_day, numeric_stamp, paired_weekday, qualified_clock,
                          weekday_commas, weekday_shift)
from .fact_relations import DATE_PREFIX, MONTH_NAMES
from .timebase import parse_day


@dataclass(frozen=True)
class Argument:
    role: str
    value: str

    def render(self) -> str:
        return f"{self.role}={self.value}" if self.role else self.value


REPLY_FIELDS = frozenset({
    "price", "time", "date", "duration", "location", "size", "quantity",
    "limit", "condition", "reason", "contact", "feature",
})


@dataclass(frozen=True)
class ReplyOption:
    """One entity and its own measurements, terms and exceptions."""

    name: str
    fields: tuple[Argument, ...] = ()

    def render(self) -> str:
        return " / ".join((self.name, *(a.render() for a in self.fields)))

    @classmethod
    def parse(cls, value: str) -> ReplyOption:
        name, *parts = value.split(" / ")
        if not name.strip() or " | " in value or "\n" in value or "\r" in value:
            raise ValueError("Invalid option name or separator")
        fields = []
        for part in parts:
            key, _, val = part.partition("=")
            if key not in REPLY_FIELDS or not val.strip():
                raise ValueError("Invalid option field")
            fields.append(Argument(key, val))
        return cls(name, tuple(fields))

    def as_dict(self) -> dict:
        return {"name": self.name, "fields": [{"role": a.role, "value": a.value} for a in self.fields]}


@dataclass(frozen=True)
class EventFrame:
    """Arguments are ordered and repeatable. Reply items retain list boundaries."""

    focus: str
    arguments: tuple[Argument, ...] = ()
    # An explicit gap preserves the order of a list when a copied item must
    # be withheld. It is never filled with a snippet or a shortened sentence.
    items: tuple[str | None, ...] = ()
    # Only indexed replies have a (one-based position, group count). Their
    # items use the canonical field projection. Never reparse legacy prose.
    group: tuple[int, int] | tuple[()] = ()

    # One row per group. Each position points into a generated item using
    # (item index, start, end); a gap cannot be replaced by a later entry.
    layout: tuple[tuple[tuple[int, int, int] | None, ...], ...] = ()

    @property
    def section_labels(self) -> tuple[tuple[str | None, ...], ...]:
        """Return verified titles only. No words from the original list are stored here."""
        def label(ref):
            if ref is None:
                return None
            index, start, end = ref
            return self.items[index][start:end]
        return tuple(tuple(label(ref) for ref in group) for group in self.layout)

    def with_items(self, items) -> EventFrame:
        """Redact items and references together without changing any source position."""
        items = tuple(items)
        if len(items) != len(self.items) or any(
                value is not None and value != old for value, old in zip(items, self.items)):
            raise ValueError("Only whole reply items may be removed")
        layout = tuple(tuple(ref if ref and items[ref[0]] else None for ref in row)
                       for row in self.layout)
        return replace(self, items=items, layout=layout)

    def _check_layout(self) -> None:
        if not isinstance(self.layout, tuple):
            raise ValueError("Expected numbered sections")
        if not self.layout:
            return
        if (not self.items or self.group or len(self.layout) > 12
                or any(not isinstance(row, tuple) or len(row) < 2 for row in self.layout)
                or sum(map(len, self.layout)) > 24):
            raise ValueError("Invalid list shape")
        seen = set()
        for row in self.layout:
            for ref in row:
                if ref is None:
                    continue
                if (not isinstance(ref, tuple) or len(ref) != 3 or any(type(n) is not int for n in ref)):
                    raise ValueError("Invalid item reference")
                i, start, end = ref
                if (not 0 <= i < len(self.items) or not self.items[i] or not 0 <= start < end <= len(self.items[i])
                        or not 2 <= end - start <= 60 or not self.items[i][start:end].strip()):
                    raise ValueError("Unresolvable item title")
                indices = {(i, j) for j in range(start, end)}
                if seen.intersection(indices):
                    raise ValueError("Overlapping item references")
                seen.update(indices)
        if len(self.layout) == 1:
            # A single numbered list must account for all retained items.
            # Unrelated, unnumbered suggestions could imply a different order.
            if {i for i, _ in seen} != {i for i, item in enumerate(self.items) if item}:
                raise ValueError("Unverified single-list item")

    @property
    def options(self) -> tuple[ReplyOption | None, ...]:
        if not self.group:
            return ()
        return tuple(ReplyOption.parse(v) if v is not None else None for v in self.items)

    @property
    def display_focus(self) -> str:
        if not self.group or self.group[1] == 1:
            return self.focus
        number, count = self.group
        if re.search(r"[\u3400-\u9fff]", self.focus):
            return f"{self.focus}（第{number}组，共{count}组）"
        return f"{self.focus} (group {number} of {count})"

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
        return cls(focus.strip(), tuple(args)).with_occurrence(when)

    def with_occurrence(self, when: str) -> EventFrame:
        """Preserve inline roles and any competing time evidence for validation."""
        when = when.strip()
        if not when or any(a.role.casefold() in _WHEN and a.value == when for a in self.arguments):
            return self
        role = "时间" if re.search(r"[\u3400-\u9fff]", when) else "when"
        return replace(self, arguments=(Argument(role, when), *self.arguments))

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
        return " | ".join((self.display_focus, *(a.render() for a in self.arguments),
                           *(v or missing for v in self.items)))

    def as_dict(self) -> dict:
        result = {"focus": self.focus,
                  "arguments": [{"role": a.role, "value": a.value} for a in self.arguments],
                  "items": list(self.items)}
        if self.group:
            result["group"] = list(self.group)
        if self.layout:
            result["layout"] = [[list(v) if v else None for v in row] for row in self.layout]
        return result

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
        if not isinstance(self.group, tuple):
            raise ValueError("Invalid reply group")
        if self.group:
            if (len(self.group) != 2 or any(type(n) is not int for n in self.group)
                    or not 1 <= self.group[0] <= self.group[1] <= 24 or not 1 <= len(self.items) <= 24):
                raise ValueError("Invalid reply group")
            if tuple(option.render() if option else None for option in self.options) != self.items:
                raise ValueError("Invalid reply projection")
        self._check_layout()
        if self.render() != projection:
            raise ValueError("Event no longer matches its projected value")

    @classmethod
    def restore(cls, data: dict | str, projection: str) -> EventFrame:
        if isinstance(data, str):
            data = json.loads(data)
        if (not isinstance(data, dict) or not {"focus", "arguments", "items"} <= data.keys()
                or not isinstance(data["items"], (list, tuple))
                or not isinstance(data.get("group", ()), (list, tuple))
                or not isinstance(data["arguments"], (list, tuple))
                or any(not isinstance(a, dict) or set(a) != {"role", "value"} for a in data["arguments"])):
            raise ValueError("Invalid event shape")
        args = tuple(Argument(**entry) for entry in data["arguments"])
        sections = data.get("layout", ())
        if not isinstance(sections, (list, tuple)) or any(not isinstance(r, (list, tuple)) for r in sections):
            raise ValueError("Invalid section list")
        layout = tuple(tuple(tuple(ref) if isinstance(ref, (list, tuple)) else ref for ref in row)
                       for row in sections)
        result = cls(data["focus"], args, tuple(data["items"]), tuple(data.get("group", ())), layout)
        result._validate(projection)
        return result


_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh",
             "eighth", "ninth", "tenth")
_POSITION = re.compile(
    r"\b(" + "|".join(_ORDINALS) + r"|last|\d{1,3}(?:st|nd|rd|th))\s+"
    r"(?:option|item|entry|one|choice|suggestion|recommendation|alternative)\b"
    r"|" + chinese_choice.POSITION, re.I)


def valid_ordinal(ordinal: str | None) -> bool:
    # Case-insensitive regex matches may include lookalikes not in the vocabulary.
    if not ordinal or ordinal in _ORDINALS or ordinal == "last":
        return True
    if not re.fullmatch(r"\d{1,3}(?:st|nd|rd|th)", ordinal):
        return False
    n = int(ordinal[:-2])
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return n > 0 and ordinal.endswith(suffix)


def requested_items(question: str, count: int, *,
                    topic: tuple[str, tuple[str | None, ...]] | None = None) -> set[int]:
    """Only use ordinals that explicitly refer to a list entry."""
    wanted = set()
    english = incompatible = False
    for match in _POSITION.finditer(question.casefold()):
        en, zh = match.groups()
        if en:
            english = True
        elif topic and not chinese_choice.compatible(match[0], *topic):
            # An incidental noun such as "my 第一部手机" cannot cancel
            # the explicit "first option" or select a second position.
            incompatible = True
            continue
        if not valid_ordinal(en):
            wanted.add(0)  # Invalid position. Withhold the ordered view.
        elif en in _ORDINALS:
            wanted.add(1 + _ORDINALS.index(en))
        elif zh and not zh.isdecimal():
            wanted.add(1 + "一二三四五六七八九十".index(zh))
        elif zh or (en and en[0].isdigit()):
            wanted.add(int(zh or en[:-2]))
        elif en == "last" or match[0].startswith("最后一"):
            wanted.add(count)
    # A mixed set of classifiers alone still cannot identify one list.
    return wanted if english or not incompatible else set()


def option_label(item: str, position: int) -> str:
    """Strip an explicit matching ordinal, without treating a price or year as one."""
    match = re.fullmatch(r"(\d{1,3})(?:[.、)]\s*|\s+)([^\s\d$€£¥￥].*)", item)
    return match[2].strip() if match and int(match[1]) == position else ""


_WHEN = {"when", "event_date", "date", "日期", "发生时间", "时间"}
_BOUNDARY = re.compile(r"[.!?;](?=\s|$)|[。！？；\n]")
_DAYS = {"today": 0, "yesterday": -1, "tomorrow": 1, "day before yesterday": -2,
         "the day before yesterday": -2, "the day after tomorrow": 2,
         "day after tomorrow": 2, **chinese_time.DAYS,
         "later today": 0, "earlier today": 0, "this morning": 0,
         "this afternoon": 0, "this evening": 0, "tonight": 0, "last night": -1,
         "昨晚": -1, "今早": 0, "今晚": 0, "今天上午": 0, "今天下午": 0, "明早": 1, "明晚": 1,
         "just now": 0, "今晨": 0, "刚才": 0}
_MONTHS = {"last month": -1, "this month": 0, "next month": 1,
           **chinese_time.MONTHS}
_YEARS = {"last year": -1, "this year": 0, "next year": 1,
          "去年": -1, "今年": 0, "明年": 1}
_COUNT = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
          "seven": 7, "eight": 8, "nine": 9, "ten": 10}

# Fold calendar vocabulary for comparison only. Stored names, attributes
# and source offsets are never transliterated.
_DATE_VARIANTS = str.maketrans("個後週這禮兩號約遲於農曆陰兒", "个后周这礼两号约迟于农历阴儿")


def _calendar_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().translate(_DATE_VARIANTS)


def _options(values):
    return "|".join(map(re.escape, sorted(values, key=len, reverse=True)))


# This small grammar enumerates calendar expressions, not event topics. A
# duration, clock, week number or bare integer is not an occurrence date.
_DEICTIC = _options((*_DAYS, *_MONTHS, *_YEARS))
_NUMBER = rf"(?:[0-9]{{1,4}}|{_options(_COUNT)})"
_COUNT_ZH = r"(?:[0-9]{1,4}|[一二三四五六七八九]?十[一二三四五六七八九]?|[一二两三四五六七八九])"
_CALENDAR = "|".join(p.pattern for p in (*DAY_PATTERNS, *MONTH_PATTERNS))
_OFFSET = re.compile(
    rf"(?:(in) )?({_NUMBER}) (days?|weeks?|months?|years?)( ago| from now)?"
    rf"|({_COUNT_ZH})(天|周|个月|年)(前|后)")
_MARKER = re.compile(
    rf"(?<![a-z0-9]){JOINED_DAY}|(?<![a-z0-9])(?:{_CALENDAR}|{chinese_time.DETAIL.pattern}|{_DEICTIC}|{DATE_PREFIX.pattern}"
    rf"|in {_NUMBER} (?:days?|weeks?|months?|years?)"
    rf"|{_NUMBER} (?:days?|weeks?|months?|years?) (?:ago|from now)"
    rf"|{_COUNT_ZH}(?:天|周|个月|年)(?:前|后))(?![a-z0-9])", re.I)
_ESTIMATE = re.compile(
    rf"\b(?:about|roughly|around|approximately|nearly|almost|(?:just )?(?:over|under)|"
    rf"at least|at most|(?:no )?(?:more|less) than) ({_NUMBER} (?:days?|weeks?|months?|years?) ago)\b"
    rf"|(?:大约|大概|约|至少|至多|最多|超过|不到)({_COUNT_ZH}(?:天|周|个月|年)前)")
_CLAUSE = re.compile(
    r"[,，]|\b(?:but|whereas|while|(?:and )?then)\b|但是|不过|然后|而我"
    r"|(?P<coord>\band\b(?=\s+(?:I|you|we|she|he|it|they|will|shall)\b)|(?:并且|而且|同时)(?=[我你他她它]))", re.I)
_NOT_OCCURRENCE = re.compile(
    r"\b(?:by|until|after|before|for|from|to|through|since|between|due|not|about|around|roughly|"
    r"almost|nearly|over|under|than|approximately|at least|at most|or)\s+(?:on\s+)?$|(?:改到|改为|改至|推迟到|推迟至|延至|定在|定为|截至|截止到|"
    r"(?:大?[约約]|大概|大致|最[迟遲]|最早|最晚|至少|至多|最多)在?|近|直到|[从從自]|"
    r"[早晚迟遲][于於]|不是|不到|超过|并非|绝非|不会在|(?:农历|阴历)(?:的)?)\s*$")
_CLOSING = {'"': '"', "'": "'", "“": "”", "‘": "’", "「": "」", "『": "』"}
_RANGE_PREFIX = re.compile(
    rf"(?:[≈~<>≥≤《]|(?:\d|[一二两三四五六七八九十]|\b{_NUMBER})\s*[-–—至到])\s*$")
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
    if period := chinese_time.DAY_PART.fullmatch(value):
        return "day", _DAYS[period[1]]
    if period := chinese_time.MONTH_PART.fullmatch(value):
        return "month", _MONTHS[period[1]]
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
    n = _COUNT[count] if count in _COUNT else calendar_number(count.replace("两", "二"))
    if unit == "year" and m[5] and n >= 1000:
        return None  # 2023年后 is after a calendar year.
    return ("day", direction * n * 7) if unit == "week" else (unit, direction * n)


_INITIAL_SUBJECT = re.compile(
    r"[ \t]*(?:(?:i|we|you|she|he|they)[ \t]+(?:(?:will|shall)[ \t]+)?"
    r"|[我你他她](?:们|們)?[ \t]*(?:会|會|将|將)?[ \t]*)", re.I)


def _clock_prefix(prefix: str) -> bool:
    """Only a clock and, optionally, a calendar expression. No surrounding prose."""
    if len(prefix) > 96:
        return False
    phrase = _calendar_text(_clock_notation(prefix))
    if phrase.endswith((" am.", " pm.")):
        phrase = phrase[:-1]
    clocks = list(CLOCK.finditer(phrase))
    if len(clocks) != 1:
        return False
    clock, = clocks
    end = _CLOCK_SUFFIX.match(phrase, clock.end()).end() if clock["zh"] else clock.end()
    before = phrase[:clock.start()].rstrip()
    after = phrase[end:].strip()
    if after.startswith(". ") and not clock["zh"] and clock[0].endswith(("am", "pm")):
        after = after[1:].strip()
    if not before and not after:
        return True
    if (before and after) or clock[0][:2] in _DAYS:
        return False
    day = before.removesuffix(",").strip() if before else after
    return bool(_MARKER.fullmatch(day) or WEEK_PHRASE.fullmatch(day))


def _at_quote(text: str, quote: str) -> str:
    """Limit calendar evidence to the unique clause containing the primary quote."""
    if not quote:
        return text
    if text.count(quote) != 1:
        return ""
    start = text.index(quote)
    end = start + len(quote)
    left = 0
    for boundary in _BOUNDARY.finditer(text):
        if (boundary[0] == "." and MONTH_END.search(text, 0, boundary.start())
                and re.match(r"\s*\d", text[boundary.end():])):
            continue
        # "At 9 a.m. yesterday, ..." is one introductory phrase. A clock at
        # the end of a previous statement must never pass that boundary.
        if (boundary[0] == "." and 4 <= boundary.start() - left <= 40
                and text[boundary.start() - 1].lower() == "m"
                and CLOCK.fullmatch(_clock_notation(text[left:boundary.start()].strip()))):
            rest = text[boundary.end():boundary.end() + 96].lstrip(" \t")
            if (day := _MARKER.match(rest)) and rest[day.end():].startswith(","):
                continue
        if boundary.end() <= start:
            left = boundary.end()
        elif boundary.end() >= end:
            text = text[:boundary.end()]
            break
        else:
            return ""  # The anchor itself crosses a sentence boundary.
    # A fronted date and a comma inside a calendar date belong to the
    # following event. Other clauses must not lend their dates to this one.
    sentence = left
    example = text[max(0, left - 4):left].lower() in {"e.g.", "i.e."}
    date_commas = weekday_commas(text, left)
    for boundary in _CLAUSE.finditer(text, left):
        if boundary["coord"] and not (_MARKER.search(text, left, boundary.start())
                                      and _MARKER.search(text, boundary.end())):
            continue  # A coordinated subject can share a single occurrence.
        if boundary[0] in {",", "，"}:
            if boundary.start() in date_commas:
                continue
            prefix = text[left:boundary.start()].strip()
            # A leading clock can date the first predicate, not a second
            # action or the owner of a relative clause further in the text.
            if (not example and left == sentence and boundary.end() <= start
                    and (subject := _INITIAL_SUBJECT.match(text, boundary.end()))
                    and start <= subject.end() < end and _clock_prefix(prefix)):
                continue
            if (_MARKER.fullmatch(prefix) or WEEK_PHRASE.fullmatch(prefix) or
                    ((MONTH_END.search(prefix) or re.search(r"\d(?:st|nd|rd|th)?$", prefix, re.I))
                     and re.match(r"\s*\d{4}\b", text[boundary.end():]))):
                continue
        if boundary.end() <= start:
            left = boundary.end()
        elif boundary.start() >= end:
            return text[left:boundary.start()]
    return text[left:]


def _direct_time(phrase: str) -> bool:
    return bool(_relative(phrase) or absolute_day(phrase) or _MARKER.fullmatch(phrase))


def _qualified(text: str, start: int, end: int) -> bool:
    """Dates used as bounds or noun modifiers are not by themselves event dates."""
    prefix = text[:start]
    # A quoted title can be a date word. A full quoted clause can also
    # contain a perfectly valid date, so require matching delimiters.
    if _CLOSING.get(prefix.rstrip()[-1:]) == text[end:].lstrip()[:1]:
        return True
    if text[start:end].endswith(("儿", "兒")) and text[end:end + 1] in {"子", "童", "时", "時", "媳", "女"}:
        return True
    if text[start:end].startswith(("上", "下")) and prefix.endswith(text[start]):
        return True
    if prefix.endswith(("到", "至")) and not text[start:end].isascii():
        return True
    return bool(_NOT_OCCURRENCE.search(prefix) or _RANGE_PREFIX.search(prefix)
                or re.match(r"(?:'s|’s|\s+(?:morning|afternoon|evening|night)['’]s|"
                            r"[以之]?[前后]|左右|上下|的|那[笔场天次份个张件批])", text[end:]))


def _blocked_weekday(clause: str, anchor: str) -> bool:
    """Check the complete pair even if the model selected only the date."""
    pair, conflict = paired_weekday(clause)
    if not pair:
        return False
    before = clause[:pair.start()]
    if (conflict or _qualified(clause, *pair.span()) or PERIOD_RANGE.match(clause, pair.end())
            or re.search(r"\bof\s+$|\b(?:by|until)\s+", before)
            or (before.strip() and _INITIAL_SUBJECT.match(clause, pair.end()))):
        return True
    # Joining a weekday to a date across a comma can join two predicates.
    # After an action accept a direct date, or an explicit date preposition
    # after its object. Only a clock may extend this terminal timestamp.
    pos = clause.find(anchor)
    if anchor and before.strip() and 0 <= pos < pair.start():
        # A whole-clause quote may start with the subject of a pre-verbal date.
        if pos + len(anchor) > pair.start() and (
                before.rstrip().endswith(("于", "在")) or _INITIAL_SUBJECT.fullmatch(before)):
            return False
        gap = before[pos + len(anchor):].strip()
        if gap and not (pair[0].startswith("on ") or gap.endswith(("于", "在"))):
            return True
        tail = clause[pair.end():].strip(" \t.。!?！？;；")
        return bool(tail and not CLOCK.fullmatch(_clock_notation(tail)))
    return False


def anchored_time(frame: EventFrame, reported: str, evidence: str, quote: str = "") -> str:
    """Resolve an explicitly selected, literal deictic expression, if unambiguous.

    Never scan all numbers in a turn for dates. An interval such as 'two days
    after delivery' must keep its own anchor, not silently attach to today.
    """
    day = parse_day(reported)
    if not day or not frame.when:
        return ""
    phrase = _calendar_text(frame.when)
    relative = _relative(phrase)
    explicit_period = PERIOD.fullmatch(phrase)
    absolute = date_in_period(phrase, day) if explicit_period else absolute_day(phrase) or absolute_month(phrase)
    shift = weekday_shift(phrase, day)
    if not absolute and not relative and shift is None:
        return ""
    text = _calendar_text(evidence)
    anchor = _calendar_text(quote)
    clause = _at_quote(text, anchor)
    if not clause or (anchor and len(_markers(clause)) > 1) or _blocked_weekday(clause, anchor):
        return ""
    # A bare 'yesterday' inside 'the day before yesterday' or a clipped
    # '2 days ago' inside '12 days ago' is not the same reference.
    en = phrase.isascii()
    pattern = (r"(?<!\w)" + re.escape(phrase) + r"(?!\w)" if en
               else r"(?<![\d一二两三四五六七八九十百千万大])" + re.escape(phrase))
    hits = list(re.finditer(pattern, clause))
    if (not hits and anchor and absolute and absolute == phrase and len(phrase) == 10
            and clause.count(phrase) == 1 and re.search(r"[\u3400-\u9fff]", clause)):
        # ISO days in Mandarin often touch the verb. Limit this relaxation
        # of the word boundary to a complete, pre-verbal date. A product
        # code or date-shaped book title must not date another action.
        before, _, after = clause.partition(phrase)
        if (re.fullmatch(r"\s*(?:[我你他她]们?)?\s*[于在]?\s*", before)
                and re.sub(r"^\s*(?:[我你他她]们?)?\s*", "", after).startswith(anchor)):
            hits = list(re.finditer(re.escape(phrase), clause))
            en = False
    if len(hits) != 1:
        return ""
    if explicit_period and PERIOD_RANGE.match(clause, hits[0].end()):
        return ""
    prefix = clause[:hits[0].start()]
    if (_qualified(clause, hits[0].start(), hits[0].end())
            or re.search(r"(?:\d[.,/\-]|(?:half|quarter) (?:of )?)$", prefix)):
        return ""
    if (not en and anchor and anchor in clause and phrase not in anchor
            and _nested_action(clause, anchor, hits[0], strict=False)):
        return ""
    # An unqualified Chinese offset can also be an interval from a named
    # event (e.g. 交货三天后). Only resolve it at a boundary or clear deictic.
    if (not en and _OFFSET.fullmatch(phrase)
            and re.search(r"[\u3400-\u9fff]$", prefix)
            and not re.search(r"(?:我|我们|在|于|今天起|现在起|今天算起|现在算起)$", prefix)):
        return ""
    # 'Finished in two weeks' states a duration. Only resolve a forward
    # offset when it is itself the whole phrase or future intent is explicit.
    if (quote and phrase.startswith("in ") and _OFFSET.fullmatch(phrase) and phrase != clause.strip()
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
    if m.re is CLOCK and _INDIRECT.search(gap):
        # 前天 and 上周五 have their own occurrence. The directional
        # words inside a complete timestamp do not qualify the clock.
        comma = re.search(r"[,，]", clause[m.end():])
        if comma and _clock_prefix(clause[:m.end() + comma.start()].strip()):
            gap = clause[m.end() + comma.end():]
    # Two coordinated subject pronouns don't introduce a second predicate.
    gap = re.sub(r"^\s*(?:she|he|they|you|we) and (?:i|you|we|they)\s+", "", gap)
    between = clause[clause.index(quote) + len(quote):m.start()]
    if (_nested_action(clause, quote, m, strict=False) or _INDIRECT.search(gap)
            or re.search(r"\b(?:between|and|or|not)\b|n['’]t\b|或者|并非|不|没", gap)
            or re.search(r"\b(?:from|to|by|until|for)\s*$", clause[:m.start()])
            or re.search(r"\bfor\s+(?![£€$¥]?\s*\d)|\b(?:that|which|scheduled|due)\b|计划于|的|至", between)
            or re.match(r"(?:'s|’s|那|这)", clause[m.end():])):
        return False
    return True


def _markers(clause: str) -> list[re.Match]:
    markers = list(_MARKER.finditer(clause))
    # In '从今天起三天后', '今天' introduces the offset, not a second event.
    if len(markers) == 2 and clause[markers[0].start():markers[1].start()] in {"今天起", "今天算起"}:
        return markers[1:]
    return markers


def _nested_action(clause: str, quote: str, m: re.Match, *, strict: bool = True) -> bool:
    """The date may describe an embedded action rather than the main one."""
    before, after = clause.index(quote), m.start()
    if before >= after:
        # 把昨天借的伞还给朋友 dates borrowing. The borrowing verb itself is
        # inside the modifier, before 的. The return is outside it.
        clock = CLOCK.match(clause, after) or CLOCK.match(clause, m.end())
        if clock and clock["zh"]:
            # A time can start a relative clause, with or without 把.
            # A prepositional or possessive complement can share the time.
            inner = clause[_CLOCK_SUFFIX.match(clause, clock.end()).end():before]
            return bool(re.match(r"(?![把将將给給])[\u3400-\u9fff]{1,10}的", inner))
        inner = clause[m.end():before]
        if re.search(r"(?:说|提到|得知|听说|告诉|通知|提醒|发现)[我你他她]", inner):
            return True
        # 昨天租的球拍我已归还 introduces a new subject after the modifier,
        # even without 把. Do not date 归还 with the rental's time.
        return bool((clause[:after].endswith(("把", "将", "將"))
                     and re.match(r"[\u3400-\u9fff0-9: \t]{1,16}的", inner))
                    or re.match(r"[\u3400-\u9fff]{1,10}的[\u3400-\u9fff]{1,12}[我你他她]", inner))
    between = clause[before + len(quote):after]
    if (re.search(r"\b(?:i|you|we|they|she|he|who|whom|whose)\s+[a-z]", between)
            or re.match(r"[\u3400-\u9fff0-9: \t]{1,16}的", clause[m.end():])):
        return True
    if strict:
        return bool(re.search(r"\b[a-z]{3,}(?:ed|ing)\s+(?:on\s+)?$", between))
    # A reduced relative clause ("a permit issued yesterday") is stronger
    # evidence than a suffix alone. Avoid ambiguous -ing and -eed nouns.
    pair = re.search(
        r"\b([a-z]+)\s+(?:[a-z]{3,}(?<!e)ed|sent|made|kept|held|left|bought|sold|given|"
        r"built|taken|put|paid|found|lost|written|shown|drawn|chosen|broken)\s+(?:on\s+)?$", between)
    return bool(pair and pair[1] not in {"the", "a", "an", "my", "our", "your", "his", "her", "its", "their"})


def _local_time(clause: str, quote: str, reported: str, *, correcting: bool = False) -> str:
    """Use a single clear date near the action when no occurrence was extracted."""
    markers = _markers(clause)
    if len(markers) != 1 or not _related(clause, quote, markers[0]):
        return ""
    m, = markers
    if correcting and _nested_action(clause, quote, m):
        return ""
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
            or (not value.isascii() and _qualified(clause, *m.span()))
            or not _related(clause, unicodedata.normalize("NFKC", quote).casefold(), m)
            or re.search(r"\b(?:about|around|early|late|by|before|after|since|until|during)\s+$|大约|临近", clause[:m.start()])
            or re.match(r"初|中|底|末|的|[一二三四五六日天]|\s+(?:on |of |in )?[a-z]+day\b", clause[m.end():])):
        return frame
    role = "when" if value.isascii() else "时间"
    return EventFrame(frame.focus, (*frame.arguments, Argument(role, value)))


# Dots inside a.m. and p.m. are not sentence breaks. Preserve the final
# dot so the next sentence can never lend a date to the current action.
_MERIDIEM_DOTS = re.compile(r"(?<=\d)[ \t]*([ap])\.[ \t]*m\b", re.I)
_CLOCK_ROLES = {"clock", "time", "时刻", "钟点", "時刻", "鐘點"}
_BOUND_ROLES = _CLOCK_ROLES | {"when", "时间", "時間"}
_CLOCK_VALUE = re.compile(r"\d:\d|\d\s*(?:am|pm)\b|[\d零一二两兩三四五六七八九十][点點时時]")
_CLOCK_SUFFIX = re.compile(r"[钟鐘]?整?")
_CLOCK_MODIFIER = re.compile(
    r"[ \t]*(?:[过過差多余餘约約後]|(?:[刚剛]{1,2}|已[经經]?)[过過]|不到|[之以][前后後]"
    r"|和[ \t]*(?=[0-9零一二两兩三四五六七八九十]))")
_LOCAL_ZONE = r"(?:北京|当地|當地|本地|标准|標準|格林尼治)(?:时间|時間)"
# "last week" ends the clock with a calendar date. The word "last"
# must not itself count as an abbreviation ending in "ST".
_CLOCK_ZONE = (r"(?!last\s+(?:week|month|year|night|[a-z]+day)\b)"
               r"(?:[a-z]{1,3}[sd]t|[ecmp]t|utc|gmt|cet|eet|wet|"
               r"eastern|pacific|central|mountain|local)\b|" + _LOCAL_ZONE)
_CLOCK_TAIL = re.compile(
    r"\.?[ \t]*(?:[-–—~至到前后±+或及]|(?:sharp\s+)?(?:and|or|to|through|until|instead|rather|"
    r"plus or minus|every|each|on weekdays|on weekends)\b|(?:[,(][ \t]*)?(?:" + _CLOCK_ZONE + r"))", re.I)


def _clock_notation(text: str) -> str:
    return _MERIDIEM_DOTS.sub(r" \1m", unicodedata.normalize("NFKC", text))


def retain_time_labels(frame: EventFrame, evidence: str, quote: str, occurrence: str) -> EventFrame:
    """Recover only a single scoped date label or clock missing from a user event.

    Calendar precision is stored separately. A local clock is never a date.
    Keep a slash date literally when the ordering convention is unknown.
    """
    if frame.items:
        return frame
    if not occurrence:
        frame = retain_relative_week(frame, evidence, quote)
    source, needle = _clock_notation(evidence), _clock_notation(quote)
    local = _at_quote(source, needle)
    clause, anchor = local.casefold(), needle.casefold()
    markers = _markers(clause)
    if (not anchor or not clause or len(markers) > 1
            or any(_qualified(clause, m.start(), m.end()) for m in markers)):
        return frame

    def label(pattern: re.Pattern) -> str:
        candidates = list(pattern.finditer(clause))
        if len(candidates) != 1:
            return ""
        m, = candidates
        end = m.end()
        if pattern is CLOCK and m["zh"]:
            # Check past 点钟 / 点整 for bounds, ranges and zones. Never
            # read "两点差一刻" or "两点过十分" as exactly two.
            end = _CLOCK_SUFFIX.match(clause, end).end()
            if _CLOCK_MODIFIER.match(clause, end):
                return ""
        if (not _related(clause, anchor, m) or _qualified(clause, m.start(), end)
                or re.match(r"\s*(?:[-–—~至到前后]|to\b|until\b|" + _CLOCK_ZONE + r")", clause[end:])):
            return ""
        if pattern is CLOCK:
            # The final period can also precede a zone or range. Look past
            # that boundary only to veto a partial clock, never to add text.
            tail = clause[end:] + source[source.index(local) + len(local):].casefold()
            if _CLOCK_TAIL.match(tail) or re.search(_LOCAL_ZONE + r"\s*$", clause[:m.start()]):
                return ""
        return m[0].removeprefix("on ").removeprefix("at ")

    text = _clock_notation(frame.render()).casefold()
    args = list(frame.arguments)
    if (not occurrence and not any(a.role.casefold() in _WHEN for a in args)
            and not _MARKER.search(clause) and not WEEK_PHRASE.search(clause)):
        day = label(PARTIAL_DAY)
        if day and day not in text:
            args.append(Argument("when" if day.isascii() else "时间", day))
    clocks = [i for i, arg in enumerate(args) if arg.role.casefold() in _CLOCK_ROLES]
    if not clocks and not _CLOCK_VALUE.search(text):
        clock = label(CLOCK)
        if clock and clock not in text:
            args.append(Argument("clock" if clock.isascii() else "时刻", clock))
    elif len(clocks) == 1 and len(_CLOCK_VALUE.findall(text)) == 1:
        # A bare time can lose half a day. Only complete an exact matching
        # clock argument, never a duration, a second clock or a different time.
        i, = clocks
        bare = _clock_notation(args[i].value)
        if re.fullmatch(r"\d{1,2}:\d{2}", bare):
            clock = label(CLOCK)
            if re.fullmatch(re.escape(bare) + r"\s*[ap]m", clock):
                args[i] = Argument(args[i].role, clock)
    return EventFrame(frame.focus, tuple(args))


def _supports_precision(clause: str, proposed: str, quote: str = "") -> bool:
    """Allow a contextual year on a matching month/day, never on a bare count."""
    if not re.fullmatch(r"[0-9]{4}(?:-[0-9]{2}){0,2}", proposed):
        return False

    def valid(pattern: str) -> bool:
        matches = list(re.finditer(pattern, clause))
        return (len(matches) == 1 and not _qualified(clause, matches[0].start(), matches[0].end())
                and not (quote and _nested_action(clause, quote, matches[0], strict=False)))

    if len(proposed) == 4:
        return valid(rf"(?:\b(?:in|during) {proposed}\b|(?<!\d){proposed}年)")
    year, month = proposed.split("-")[:2]
    if not 1 <= int(month) <= 12:
        return False
    word = MONTH_NAMES[int(month) - 1]
    if len(proposed) == 7:
        # An English modal "may" on its own does not identify a calendar month.
        name = rf"\b{word}\b"
        if word == "may":
            name = rf"(?:(?<=in ){name}|{name}(?=,?\s+{year}\b))"
        return valid(rf"(?<!\d){year}[-/]0?{int(month)}(?!\d|[-/]\d)"
                     rf"|(?<![\d年])(?:{year}年)?0?{int(month)}月(?!\d)"
                     rf"|{name}(?:,?\s+{year}\b|(?!,?\s+\d))")
    if not parse_day(proposed):
        return False
    day = int(proposed[8:])
    # A stated year, including an invalid date, cannot be replaced by an
    # invented one. Fully specified days are handled by absolute_day.
    ordinal = rf"0?{day}(?:st|nd|rd|th)?"
    if valid(rf"(?<![\d/年-])(?:\b{word} (?:the )?{ordinal}\b"
             rf"|\b{ordinal} (?:of )?{word}\b|0?{int(month)}月0?{day}[日号])(?!,?\s*\d{{4}})"):
        return True
    # Require both a date cue and unambiguous order for slash notation.
    # Fractions and model identifiers should not date a purchase or a payment.
    if day <= 12 and int(month) != day:
        return False
    return valid(rf"\bon (?:0?{int(month)}/0?{day}|0?{day}/0?{int(month)})(?![\d/]|\s+of\b)")


def _combined_stamp(phrase: str, clause: str, quote: str) -> bool:
    """The occurrence slot may contain a day and its clock together.

    Only accept the complete, literal pair at the same location. The caller
    already verified a unique, scoped date against this action.
    """
    text = _clock_notation(clause)
    clocks = list(CLOCK.finditer(text))
    days = _markers(text)
    if len(clocks) != 1 or len(days) != 1:
        return False
    first, last = sorted((clocks[0], days[0]), key=lambda m: m.start())
    start, finish = first.start(), max(first.end(), last.end())
    end = _CLOCK_SUFFIX.match(text, finish).end() if clocks[0]["zh"] else finish
    if (text[first.end():last.start()].strip() or _qualified(text, start, end)
            or not _related(text, _clock_notation(quote), first)
            or _CLOCK_TAIL.match(text, end) or _CLOCK_MODIFIER.match(text, end)
            or re.search(_LOCAL_ZONE + r"\s*$", text[:start])):
        return False
    return _clock_notation(phrase).rstrip(".") in (text[start:finish], text[start:end])


def event_time(frame: EventFrame, reported: str, evidence: str, quote: str, proposed: str) -> str:
    """Calendar precision for one event. Observation is already stored separately."""
    when = anchored_time(frame, reported, evidence, quote)
    if when:
        return when
    if not frame.when and any(a.role.casefold() in _WHEN for a in frame.arguments):
        return ""  # Conflicting occurrence arguments.
    anchor = _calendar_text(quote)
    clause = _at_quote(_calendar_text(evidence), anchor)
    if not clause or _blocked_weekday(clause, anchor):
        return ""
    phrase = _calendar_text(frame.when)
    if phrase:
        # An explicitly selected expression that failed its evidence check
        # cannot be rescued by a guessed date or a different, nearby anchor.
        if _direct_time(phrase) and phrase in _calendar_text(evidence):
            return ""
        if _INDIRECT.search(phrase):
            return ""
    local = _local_time(clause, anchor, reported)
    if local and (not phrase or local == proposed or (
            not proposed and len(local) == 10 and _combined_stamp(phrase, clause, anchor))):
        return local
    if proposed and any(PERIOD.fullmatch(m[0]) for m in _markers(clause)):
        return ""  # Do not rescue an impossible day using another year.
    if proposed and _supports_precision(clause, proposed, anchor if not phrase else "") and (
            not _INDIRECT.search(clause) or phrase and phrase in clause and _supports_precision(phrase, proposed)):
        return proposed
    return ""


def _estimated_offset(frame, reported, evidence, quote):
    """Return a closed temporal expression. Never add prose or pick an exact day."""
    raw = unicodedata.normalize("NFKC", _at_quote(evidence, quote)).casefold()
    clause, anchor = _calendar_text(raw), _calendar_text(quote)
    m = _ESTIMATE.search(clause)
    if not m or _qualified(clause, m.start(), m.end()):
        return None
    offset = m[1] or m[2]
    hits = _markers(clause)
    if (len(hits) != 1 or hits[0][0] != offset or m.end() != hits[0].end()
            or not _related(clause, anchor, m) or _nested_action(clause, anchor, m)
            or not _relative(offset)):
        return None
    # The bound belongs to this number and action, never to an unrelated field.
    label = raw[m.start():m.end()]
    current = [a for a in frame.arguments if a.role.casefold() in _WHEN]
    if current:
        bare = EventFrame.from_fields(frame.focus, [], offset)
        exact = anchored_time(bare, reported, offset)
        if not frame.when or _calendar_text(frame.when) not in (offset, exact, m[0]):
            return None
        return EventFrame(frame.focus, tuple(Argument(a.role, label) if a in current else a
                                             for a in frame.arguments))
    if _MARKER.search(_calendar_text(frame.render())):
        return None
    role = "when" if label.isascii() else "时间"
    return EventFrame(frame.focus, (Argument(role, label), *frame.arguments))


def _restore_clock_bound(frame: EventFrame, evidence: str, quote: str) -> EventFrame:
    """The extractor sometimes keeps the clock but loses 'by' or 'approximately'."""
    indices = [i for i, arg in enumerate(frame.arguments)
               if arg.role.casefold() in _BOUND_ROLES
               and _CLOCK_VALUE.search(_clock_notation(arg.value).casefold())]
    if len(indices) != 1:
        return frame
    i, = indices
    if (_CLOCK_VALUE.search(_clock_notation(frame.focus).casefold())
            or any(k != i and _CLOCK_VALUE.search(_clock_notation(a.value).casefold())
                   for k, a in enumerate(frame.arguments))):
        return frame
    field = frame.arguments[i]
    anchor = _clock_notation(quote).casefold()
    source = _clock_notation(evidence).casefold()
    clause = _at_quote(source, anchor)
    if field.role.casefold() not in _CLOCK_ROLES and _markers(clause):
        return frame
    value = qualified_clock(_clock_notation(field.value).casefold(), clause, anchor)
    if not value or len(value) > 64 or _CLOCK_TAIL.match(source[source.index(clause) + len(clause):]):
        return frame
    args = list(frame.arguments)
    args[i] = Argument(field.role, value)
    return replace(frame, arguments=tuple(args))


def _local_stamp(frame: EventFrame, reported: str, evidence: str, quote: str,
                 proposed: str) -> tuple[EventFrame, str] | None:
    """Resolve 昨天15:30 without treating arbitrary adjacent digits as dates."""
    if frame.items or not re.search(r"\d[:：时時]\d", evidence):
        return None
    stamp = numeric_stamp(_calendar_text(evidence), _calendar_text(quote))
    if not stamp:
        return None
    day, clock = stamp
    occurrence = anchored_time(EventFrame.from_fields(frame.focus, [], day), reported, day) if day else ""
    if ((day and len(occurrence) != 10) or (proposed and proposed != occurrence)
            or any(_calendar_text(a.value) not in (day, occurrence)
                   for a in frame.arguments if a.role.casefold() in _WHEN)):
        return None
    field = Argument("时刻", clock)
    present = [a for a in frame.arguments if a.role.casefold() in _CLOCK_ROLES]
    if present or _CLOCK_VALUE.search(_clock_notation(frame.render()).casefold()):
        if (len(present) == 1 and _clock_notation(present[0].value) == clock
                and len(_CLOCK_VALUE.findall(_clock_notation(frame.render()).casefold())) == 1):
            return frame, occurrence
        return None
    return replace(frame, arguments=(*frame.arguments, field)), occurrence


def _spoken_time(frame: EventFrame, evidence: str, quote: str) -> EventFrame | None:
    """Keep a qualifier or spoken form only on its own unambiguous action.

    Use the same clause and quote checks as a missing date. In particular a
    reference to a previous object supplies neither a day nor a month.
    """
    if frame.items or not re.search(r"[\u3400-\u9fff]", evidence):
        return None
    anchor = _calendar_text(quote)
    clause = _at_quote(_calendar_text(evidence), anchor)
    matches = _markers(clause)
    if len(matches) != 1:
        return None
    m, = matches
    label = m[0]
    if not (chinese_time.DETAIL.fullmatch(label) or "儿" in label
            or abs(chinese_time.MONTHS.get(label, 0)) == 2):
        return None
    if chinese_time.VAGUE.fullmatch(label):
        # 开学前几天 is anchored to another event. Dropping 开学 would
        # turn it into an unsupported deictic relative to the report.
        prefix = clause[:m.start()].strip().removesuffix("在")
        if prefix and not _INITIAL_SUBJECT.fullmatch(prefix):
            return None
    if (CLOCK.search(clause) or not _related(clause, anchor, m) or _qualified(clause, *m.span())
            or _blocked_weekday(clause, anchor)
            or re.match(r"[至到或和、~—-]", clause[m.end():])):
        return None
    fields = [a for a in frame.arguments if a.role.casefold() in _WHEN]
    if not fields:
        return frame.with_occurrence(label)
    if len(fields) != 1:
        return None
    old = _calendar_text(fields[0].value)
    if old == label:
        return frame
    # A broader label such as 上月 may be missing its original qualifier.
    # Never discard a second reference, an interval or any other modifier.
    if old in _DAYS or old in _MONTHS:
        if _relative(old) == _relative(label):
            return replace(frame, arguments=tuple(
                Argument(a.role, label) if a is fields[0] else a for a in frame.arguments))
    return None


def check_report_day(frame: EventFrame, reported: str, evidence: str, quote: str,
                     proposed: str) -> tuple[EventFrame, str]:
    """Remove ungrounded reporting defaults, including the copy in the projection."""
    if (not reported or (proposed != reported and not any(a.role.casefold() in _WHEN for a in frame.arguments))
            or not re.search(r"[\u3400-\u9fff]", evidence)):
        return frame, proposed
    anchor = _calendar_text(quote)
    clause = _at_quote(_calendar_text(evidence), anchor)
    if not clause:
        return frame, proposed
    local = _local_time(clause, anchor, reported, correcting=True)
    if not local and not WEEK_PHRASE.search(clause):
        # A name in Han script must not erase an English month/day with
        # a supported contextual year. Require one local, unqualified date.
        if (proposed == reported and not _markers(clause)
                and (partial := english_partial_day(clause)) and _related(clause, anchor, partial)
                and _supports_precision(clause, proposed, anchor)):
            local = reported
        # Directly stated time on a negation ("今天没去") is still evidence
        # of when it did not happen. Check the full anchored expression.
        for label in ("今天", "今日", reported):
            if label in anchor or (frame.when and label == _calendar_text(frame.when)):
                selected = EventFrame.from_fields("event", [], label)
                if anchored_time(selected, reported, evidence, quote) == reported:
                    local = reported
                    break
    explicit = local == reported or (not local and chinese_time.REFERENCE.search(clause))
    fields = []
    for arg in frame.arguments:
        if arg.role.casefold() in _WHEN:
            value = _calendar_text(arg.value)
            if chinese_time.report_label(value, reported) and not explicit:
                continue
            # A fully checkable calendar gloss is redundant. Recover the
            # actual wording from this clause rather than storing the gloss.
            gloss = chinese_time.GLOSS.fullmatch(value)
            if (gloss and gloss[2] == reported and local and (not gloss[3] or gloss[3] == local)
                    and len(hits := _markers(clause)) == 1
                    and _relative(hits[0][0]) == _relative(gloss[1])):
                arg = Argument(arg.role, hits[0][0])
        fields.append(arg)
    if proposed == reported and not explicit:
        proposed = ""
    return replace(frame, arguments=tuple(fields)), proposed


def reconcile_event(frame: EventFrame, reported: str, evidence: str, quote: str,
                    proposed: str, *, max_chars: int, linked: bool = False) -> tuple[EventFrame, str]:
    """Validate the occurrence and its displayed attributes together.

    A rejected calendar field can otherwise survive in the search text. Only
    drop a conflicting standalone occurrence day when a unique independent
    local anchor identifies a different day. Durations, reference dates in
    offsets, start/end fields and ambiguous evidence are left alone.
    """
    frame, proposed = check_report_day(frame, reported, evidence, quote, proposed)
    if not linked and (stamp := _local_stamp(frame, reported, evidence, quote, proposed)):
        enriched, day = stamp
        return (enriched if len(enriched.render()) <= max_chars else frame), day
    if not linked and (match := _estimated_offset(frame, reported, evidence, quote)):
        return (match if len(match.render()) <= max_chars else frame), ""
    spoken = _spoken_time(frame, evidence, quote)
    if spoken:
        occurrence = anchored_time(spoken, reported, evidence, quote)
        enriched = retain_time_labels(spoken, evidence, quote, occurrence)
        return (enriched if len(enriched.render()) <= max_chars else frame), occurrence
    label = _calendar_text(frame.when)
    claimed = anchored_time(frame, reported, label) if label else ""
    if linked or len(claimed) == 10:
        anchor = _calendar_text(quote)
        clause = _at_quote(_calendar_text(evidence), anchor)
        if _blocked_weekday(clause, anchor):
            return frame, ""
        actual = _local_time(clause, anchor, reported, correcting=True)
        # A link can identify an object while the NEW turn dates the action.
        # Override contextual time only on an independently supported day,
        # never an interval or a reference like "on that same day".
        if linked and (len(actual) != 10 or (len(claimed) != 10 and
                any(a.role.casefold() in _WHEN for a in frame.arguments))):
            return frame, proposed
        if len(actual) == len(claimed) == 10 and actual != claimed:
            frame = EventFrame(frame.focus, tuple(a for a in frame.arguments if a.role.casefold() not in _WHEN))
    occurrence = actual if linked else event_time(frame, reported, evidence, quote, proposed)
    enriched = retain_time_labels(frame, evidence, quote, occurrence)
    if not linked:
        enriched = _restore_clock_bound(enriched, evidence, quote)
    return (enriched if len(enriched.render()) <= max_chars else frame), occurrence
