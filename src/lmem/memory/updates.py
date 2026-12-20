"""Recognize explicit user evidence for changes to single-value memory."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from .timebase import normalize_day


_CORRECTION = re.compile(
    r"\b(?:i misspoke|(?:i )?(?:said|typed|wrote) (?:it )?wrong|"
    r"that (?:was|is) a typo|(?:sorry[, ]+)?i meant)\b|\bcorrection\s*[:：]"
    r"|口误|笔误|(?:说|写|打)错了|更正(?:一下)?", re.I)
_CONFIRM = re.compile(r"\bi (?:can )?confirm\b|^(?:确认|我确认|是的)[：:,，]", re.I)
_UNCERTAIN = re.compile(
    r"\b(?:if|might|maybe|perhaps|probably|would|will|may\s+(?:have|be|live|move|work)|"
    r"i think|i guess|i suspect|not sure|planning to|plan to|used to|assuming)\b"
    r"|如果|假如|可能|也许|大概|好像|不确定|打算|计划|准备|曾经", re.I)
_CHANGE = re.compile(
    r"\b(?:(?:i\s+)?(?:moved|relocated|switched|changed)\s+(?:in|to|from|jobs?)\b|"
    r"(?:i\s+)?(?:now|currently)\s+(?:live|work|weigh|earn|have)\b|"
    r"my new job is\b|(?:is|are) now\b|(?:live|work|weigh|earn)\b[^.!?;]{0,80}\bnow)\b"
    r"|(?:已经|刚|已|从[^。！？!?，,\n]{1,24})(?:搬[到去]|迁[到至]|移居|定居)"
    r"|(?:搬[到去]|迁[到至]|移居|定居)[^。！？!?，,\n]*了|(?:现在|目前|如今)(?:我)?(?:住|在|是|做|有|重)|现居|换了工作|入职了|涨到|降到", re.I)
_DAY = r"(\d{4}(?:[-/]\d{1,2}[-/]\d{1,2}|年\d{1,2}月\d{1,2}日))(?![\d/-])"
_MOVED = r"(?:搬[到去]|迁[至到]|移居[到在]?|定居[于在]?)"
_RESIDENCE = re.compile(
    r"\bi(?:['’]ve|\s+have)?\s+(?:(?:now|currently|already|just|recently)\s+)?"
    r"(?:(?:live|am living|reside)\s+in|(?:moved|relocated)\s+(?:from\s+(?P<old_en>[^.,!?;\n]{1,64}?)\s+)?to)"
    r"\s+(?P<en>[a-z][^.,!?;\n，。！？；]{0,79})(?=$|[.,!?;\n，。！？；])"
    r"|(?:我(?:确认|确定)?(?:[于在]?" + _DAY + r")?(?:现在|目前|已经|刚刚|刚|已|也许|可能|大概|好像)?"
    r"|(?:^|(?<=[。；！？，,;\n]))[ \t]*(?:现在|目前|(?=现居|移居|定居|搬[去到]|已搬|已经搬)(?:已经|已)?))"
    r"(?:住在?|现居|(?:从(?P<old_zh>[^。！？；，,\n]{1,24}?))?" + _MOVED + r"了?)"
    r"\s*(?P<zh>[^.,!?;\n，。！？；]{1,48})(?=$|[.,!?;\n，。！？；])", re.I)
# A comma can introduce a geographic qualifier or a new clause/correction.
# Keep bounded place-like phrases before a boundary, without consuming a new claim.
_PLACE_QUALIFIER = re.compile(
    r",[ \t]*(?!(?:and|but|or|not|i|we|my|it|which|where|since|because|now|sorry|actually)\b)"
    r"([a-z][\w'’-]*(?:[ \t]+(?!and\b|but\b)[a-z][\w'’-]*){0,3})"
    r"(?=[ \t]*(?:$|[.,;!?\n])|[ \t]+(?:and|but)\b|[ \t]+(?:on|in)\s+\d{4}\b)", re.I)
_DATE_AFTER_PLACE = re.compile(r"\s+(?:on|in|since)\s+" + _DAY + r"(?!\w)", re.I)
_DATE_BEFORE_CLAIM = re.compile(
    r"(?:^|(?<=[.!?;。！？；\n]))[ \t]*(?:(?:on|in|since)\s+|于|从|自)?" + _DAY
    + r"(?:起)?[ \t]*[,，]?[ \t]*$", re.I)
_REFERENT = re.compile(r"(?:[,，]\s*not\s+|而不是|不是)\s*([^.,!?;\n，。！？；]+)", re.I)
_MEANT = re.compile(r"\bi meant\s+([^.,!?;\n，。！？；]+)", re.I)
_EXAMPLE = re.compile(r"\b(?:for example|suppose|hypothetically|i quoted)\b|举例|例如|比如|假设", re.I)
_QUOTED = re.compile(r"\"[^\"\n]+\"|‘[^’\n]+’|“[^”\n]+”|「[^」\n]+」|(?<!\w)'[^'\n]+'")
_NEXT_PLAN = re.compile(
    r"(?:,?\s+(?:but|and)\s+(?=i (?:plan|will|intend|am planning)\b)"
    r"|，?(?:但是|但|不过)(?=我(?:计划|打算|准备)))", re.I)


@dataclass(frozen=True)
class Residence:
    value: str
    quote: str
    start: int
    ambiguous: bool = False
    effective_on: str = ""
    origin: str = ""


def _calendar_day(raw):
    year, month, day = map(int, re.findall(r"\d+", raw))
    return normalize_day(f"{year:04d}-{month:02d}-{day:02d}")


def _location(text: str) -> str:
    text = re.split(
        r"\s+(?:and|but|or|not|since|last|yesterday|because|now)\b|"
        r"\s+(?:in|on)\s+(?=\d{4}\b)|而不是|不是|但是|并且|或者|了(?:但|和|并|然后)",
        text.strip(), maxsplit=1, flags=re.I)[0]
    return text.strip(" \"'“”‘’").removeprefix("了").removesuffix("了").strip()


def residence_claims(text: str) -> tuple[list[Residence], str]:
    """Retain each dated change. Competing undated statements are not a timeline."""
    correction = _CORRECTION.search(text)
    claims: list[Residence] = []
    for match in _RESIDENCE.finditer(text):
        captured = match.group("en") or match.group("zh")
        value = _location(captured)
        start, end = match.span()
        after = None
        if match.group("en"):
            place_end = match.start("en") + len(value)
            if value == captured.strip():
                suffix = _PLACE_QUALIFIER.match(text, end)
                if suffix:
                    value += ", " + suffix.group(1)
                    place_end = end = suffix.end()
            after = _DATE_AFTER_PLACE.match(text, place_end)
        before = _DATE_BEFORE_CLAIM.search(text[:start])
        inline = re.match(r"我(?:确认|确定)?[于在]?" + _DAY, text[start:end])
        if split := _NEXT_PLAN.search(text, start, end):
            end = split.start()
        if after:
            end = after.end()
        if before:
            start = before.start()
        dates = {_calendar_day(m.group(1)) for m in (before, after, inline) if m}
        origin = (match.group("old_en") or match.group("old_zh") or "").strip()
        if value:
            start += len(text[start:end]) - len(text[start:end].lstrip())
            claims.append(Residence(value, text[start:end].rstrip(), start,
                                    ambiguous=len(dates) > 1 or "" in dates,
                                    effective_on=next(iter(dates)) if len(dates) == 1 else "", origin=origin))
    if not correction:
        if not claims:
            return [], ""
        if len(claims) == 1:
            return claims, ""
        definite = [c for c in claims if update_intent(text, c.quote) != "uncertain"
                    and not non_residence(text, c.quote)]
        claims = definite or claims
        if len(claims) > 1 and all(c.effective_on for c in claims):
            if len({c.effective_on for c in claims}) == len(claims):
                return sorted(claims, key=lambda c: c.effective_on), ""
            if len({c.value.casefold() for c in claims}) > 1:
                return [replace(claims[-1], ambiguous=True)], ""
        final = claims[-1]
        ambiguous = (len({claim.value.casefold() for claim in claims}) > 1
                     and not _CHANGE.search(final.quote))
        return [replace(final, ambiguous=final.ambiguous or ambiguous)], ""

    before = [claim for claim in claims if claim.start < correction.start()]
    after = [claim for claim in claims if claim.start >= correction.start()]
    target = after[-1] if after else None
    if target is None and before:
        meant = _MEANT.search(text, correction.start())
        if meant and (value := _location(meant.group(1))):
            target = Residence(value, meant.group().strip(), meant.start())
    referent = _REFERENT.search(text, correction.start())
    old = _location(referent.group(1)) if referent else (before[-1].value if before else "")
    return ([target] if target else []), old


def residence_in(text: str, quote: str = "") -> tuple[Residence | None, str]:
    claims, old = residence_claims(text)
    return next((c for c in claims if c.quote == quote), claims[-1] if claims else None), old


_MOVE_PLAN = re.compile(
    r"i (?:plan to|am planning to|will|intend to) (?P<en>(?:move|relocate) to .+)"
    r"|我(?:计划|打算|准备)(?P<zh>.{0,12}?" + _MOVED + r".+)"
    r"|i(?: am|['’]m) ((?:moving|relocating) to .+)", re.I)
_CANCEL_MOVE = re.compile(
    r"i(?:['’]ve| have| just)? (?:(?:cancelled|canceled|called off) (?:my |the )?"
    r"(?:move|relocation|plans? to move)|decided not to move) to (.+)"
    r"|我(?:已经|已|决定)?取消了?(?:原定)?(?:搬到|搬去|迁至|移居)(.+?)的?(?:计划|打算|安排)"
    r"|我(?:已经|已)?决定不(?:搬到|搬去|迁至|移居)(.+?)了?", re.I)
_DESTINATION = re.compile(
    r"(?:move|relocate|moving|relocating) to (.+?)(?: (?:next (?:\w+)|(?:in|on) \d[\d/-]*))?"
    r"|.{0,12}?" + _MOVED + r"(.+)", re.I)


def plan_destination(value: str) -> str:
    match = _DESTINATION.fullmatch(value)
    return (match[1] or match[2]).strip() if match else ""


def move_commitments(text: str):
    """Only explicit first-person plans and cancellations with a named destination."""
    for part in re.finditer(r"[^.!?。！？;；\n]+[?？]?", text):
        quote = part[0].strip()
        start = part.start() + len(part[0]) - len(part[0].lstrip())
        if (split := _NEXT_PLAN.search(quote)) and not _UNCERTAIN.search(quote[:split.start()]):
            start += split.end()
            quote = quote[split.end():]
        cancel = _CANCEL_MOVE.fullmatch(quote)
        plan = _MOVE_PLAN.fullmatch(quote)
        match = cancel or plan
        if not match:
            continue
        value = next(v for v in match.groups() if v).strip()
        if (value and len(value) <= 80 and not re.search(
                r"\b(?:if|unless|or|but|and|because)\b|[，,？?]|如果|可能|或者|或是|的话|但是|才会|取消", value, re.I)):
            yield "cancelled_move" if cancel else "plan", value, quote, start


_NON_RESIDENCE = re.compile(
    r"\b(?:cancel(?:l?ed|ling)?|called off|if|unless|maybe|will|might|would|may (?:move|relocate|live)|could|should|"
    r"plan(?:s|ning|ned)? to|intend to|thinking (?:of|about)|suggest(?:ed|s)?|"
    r"recommend(?:ed|s)?|(?:am|are|i['’]m) (?:moving|relocating)|never moved|did(?:n't| not) move|not to move|"
    r"temporar(?:y|ily)|for (?:a|one|two) (?:night|week)s?|(?:my [\w'-]+|s?he|they) (?:lives?|moved|said))\b"
    r"|取消|没(?:有)?搬|不(?:会|打算|再)?搬|建议|推荐|短暂|暂住|临时|准备|打算|计划|可能|假如|如果|将要|下(?:周|月|个月)搬|明年搬"
    r"|(?:他|她|我(?:的)?(?:朋友|妹妹|弟弟|姐姐|哥哥|同事|父母))(?:已|已经|刚|现在|目前)?(?:搬|住|移居|定居)", re.I)


def _clause(text, quote):
    """Consider nearby qualifiers, even when an extractor only cited the place."""
    offset = text.find(quote) if quote else -1
    if offset >= 0:
        prefix = text[:offset]
        start = max(prefix.rfind(mark) for mark in ".!?;。！？；\n") + 1
        # A completed move after “used to ... but ...” is a separate assertion.
        contrast = re.search(r"(?:used to|以前|原来).*(?:\bbut\b|但是|但)", text[start:offset], re.I)
        if contrast:
            start += contrast.end()
        end = offset + len(quote)
        if any(match.start() < offset < match.end() - 1 for match in _QUOTED.finditer(text)):
            return "?"
        terminal = re.search(r"[.!?;。！？；\n]", text[end:])
        stop = end if quote[-1] in ".!?;。！？；\n" else end + terminal.end() if terminal else len(text)
        split = _NEXT_PLAN.search(text, end, stop)
        clause = text[start:split.start() if split else stop]
    else:
        clause = text
    return clause


def non_residence(text: str, quote: str):
    """Veto a model's positive residence label on explicitly non-factual evidence."""
    clause = _clause(text, quote)
    return bool(_NON_RESIDENCE.search(clause) or _EXAMPLE.search(clause) or re.search(r"[?？]", clause))


def completed_move(quote: str, effective_on: str = "") -> bool:
    return bool(re.search(r"\b(?:moved|relocated)\b", quote, re.I)
                or (re.search(_MOVED, quote) and (effective_on or _CHANGE.search(quote))))


def update_intent(text: str, quote: str = "") -> str:
    """Use the clause around a grounded quote so short quotes do not lose qualifiers."""
    clause = _clause(text, quote)
    if _UNCERTAIN.search(clause) or _EXAMPLE.search(clause) or re.search(r"[?？]", clause):
        return "uncertain"
    if _CORRECTION.search(text):
        return "correction"
    if _CONFIRM.search(text):
        return "confirmation"
    if _CHANGE.search(clause):
        return "change"
    return "plain"


def correction_reference(text: str) -> str:
    reference = _REFERENT.search(text)
    return _location(reference.group(1)) if reference else ""
