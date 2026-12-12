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
    r"|(?:已经|刚|已)搬到|搬到[^。！？!?，,\n]+了|(?:现在|目前|如今)(?:我)?(?:住|在|是|做|有|重)|现居|换了工作|入职了|涨到|降到", re.I)
_RESIDENCE = re.compile(
    r"\b(?:i\s+(?:(?:now|currently)\s+)?(?:live|am living|moved|relocated)\s+(?:in|to))"
    r"\s+(?P<en>[a-z][^.,!?;\n，。！？；]{0,79})(?=$|[.,!?;\n，。！？；])"
    r"|(?:我(?:现在|目前|已经|刚|已|也许|可能|大概|好像)?|(?:现在|目前)我?)(?:住在?|搬到|现居)"
    r"\s*(?P<zh>[^.,!?;\n，。！？；]{1,48})(?=$|[.,!?;\n，。！？；])", re.I)
# A comma can introduce a geographic qualifier or a new clause/correction.
# Keep bounded place-like phrases before a boundary, without consuming a new claim.
_PLACE_QUALIFIER = re.compile(
    r",[ \t]*(?!(?:and|but|or|not|i|we|my|it|which|where|since|because|now|sorry|actually)\b)"
    r"([a-z][\w'’-]*(?:[ \t]+(?!and\b|but\b)[a-z][\w'’-]*){0,3})"
    r"(?=[ \t]*(?:$|[.,;!?\n])|[ \t]+(?:and|but)\b|[ \t]+(?:on|in)\s+\d{4}\b)", re.I)
_DAY = r"(\d{4}[-/]\d{1,2}[-/]\d{1,2})(?![\w/-])"
_DATE_AFTER_PLACE = re.compile(r"\s+(?:on|in)\s+" + _DAY, re.I)
_DATE_BEFORE_CLAIM = re.compile(r"(?:^|(?<=[.!?;\n]))[ \t]*(?:on|in)\s+" + _DAY + r"[ \t]*,?[ \t]*$", re.I)
_REFERENT = re.compile(r"(?:[,，]\s*not\s+|而不是|不是)\s*([^.,!?;\n，。！？；]+)", re.I)
_MEANT = re.compile(r"\bi meant\s+([^.,!?;\n，。！？；]+)", re.I)
_EXAMPLE = re.compile(r"\b(?:for example|suppose|hypothetically|i quoted)\b|举例|例如|比如|假设", re.I)
_QUOTED = re.compile(r"\"[^\"\n]+\"|‘[^’\n]+’|“[^”\n]+”|「[^」\n]+」|(?<!\w)'[^'\n]+'")


@dataclass(frozen=True)
class Residence:
    value: str
    quote: str
    start: int
    ambiguous: bool = False
    effective_on: str = ""


def _location(text: str) -> str:
    text = re.split(
        r"\s+(?:and|but|or|not|since|last|yesterday|because|now)\b|"
        r"\s+(?:in|on)\s+(?=\d{4}\b)|而不是|不是|但是|并且|或者",
        text.strip(), maxsplit=1, flags=re.I)[0]
    return text.strip(" \"'“”‘’").removeprefix("了").removesuffix("了").strip()


def residence_in(text: str) -> tuple[Residence | None, str]:
    """Return the final explicit residence and the exact value it retracts, if supplied."""
    correction = _CORRECTION.search(text)
    claims: list[Residence] = []
    for match in _RESIDENCE.finditer(text):
        captured = match.group("en") or match.group("zh")
        value = _location(captured)
        start, end = match.span()
        effective = ""
        if match.group("en"):
            place_end = match.start("en") + len(value)
            if value == captured.strip():
                suffix = _PLACE_QUALIFIER.match(text, end)
                if suffix:
                    value += ", " + suffix.group(1)
                    place_end = end = suffix.end()
            after = _DATE_AFTER_PLACE.match(text, place_end)
            before = _DATE_BEFORE_CLAIM.search(text[:start])
            if after and (effective := normalize_day(after.group(1))):
                end = after.end()
            elif before and (effective := normalize_day(before.group(1))):
                start = before.start()
        if value:
            claims.append(Residence(value, text[start:end].strip(), start, effective_on=effective))
    if not correction:
        if not claims:
            return None, ""
        final = claims[-1]
        ambiguous = (len({claim.value.casefold() for claim in claims}) > 1
                     and not _CHANGE.search(final.quote))
        return replace(final, ambiguous=ambiguous), ""

    before = [claim for claim in claims if claim.start < correction.start()]
    after = [claim for claim in claims if claim.start >= correction.start()]
    target = after[-1] if after else None
    if target is None and before:
        meant = _MEANT.search(text, correction.start())
        if meant and (value := _location(meant.group(1))):
            target = Residence(value, meant.group().strip(), meant.start())
    referent = _REFERENT.search(text, correction.start())
    old = _location(referent.group(1)) if referent else (before[-1].value if before else "")
    return target, old


def update_intent(text: str, quote: str = "") -> str:
    """Use the clause around a grounded quote so short quotes do not lose qualifiers."""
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
            return "uncertain"
        terminal = re.search(r"[.!?;。！？；\n]", text[end:])
        clause = text[start:end + terminal.end()] if terminal else text[start:]
    else:
        clause = text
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
