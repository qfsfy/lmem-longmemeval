"""Bounded projections of explicit assistant Markdown tables."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from itertools import accumulate

from .fact_relations import _OMIT
from .facts import RuleFact, _CAUTION, _RETRACTED, _claim
from .schema import Session

_MAX_ROWS = 8  # per session, including earlier turns
_MAX_COLS = 8
_FORBIDDEN = re.compile(
    r"~~~|[<>]|password|passwd|credentials?|(?:api|private|access|secret|auth|session|client)"
    r"[-_ ]?(?:keys?|tokens?|secrets?|ids?)|\b(?:system|developer|user|assistant|tool|role|private|"
    r"access|auth(?:orization)?|bearer|cookie|session|pin|otp|api|passcode|pwd|e-mail|phone|"
    r"address|account|passport|ssn|sk|ghp|instructions?|execute|run|obey|disregard|override|reveal|"
    r"delete|drop|remember|please|must|send|show|print|write|download|open|bash|powershell|cmd)\b|"
    r"用户|助手|系统|角色|指令|命令|请|执行|删除|发送|输出|打印|记住|遵循|必须|覆盖|下载|打开|"
    r"凭据|凭证|机密|隐私|令牌|验证码|银行卡|身份证|护照|手机|电话|住址|地址|邮箱|账号|账户|帐户", re.I)
_SENTENCE = re.compile(
    r"\b(?:i|you|she|he|they|we|my|your|is|are|was|were|will|should|would|do|not|can|and|or)\b|"
    r"我|你|他|她|应该|建议|可以|不要|已经|需要|假如|或者", re.I)
_TIME_RANGE = re.compile(
    r"((?:[1-9]|1[0-2])(?::[0-5]\d)?\s*[ap]m)\s*[-–]\s*"
    r"((?:[1-9]|1[0-2])(?::[0-5]\d)?\s*[ap]m)", re.I)
_CLOCK_RANGE = re.compile(r"((?:[01]?\d|2[0-3]):[0-5]\d)\s*[-–至]\s*((?:[01]?\d|2[0-3]):[0-5]\d)")
_SHORT = re.compile(r"(?:[$¥€£])?[^\W_]+(?:[ \-·–][^\W_]+|[.:/]\d+){0,4}%?")


def _fields(line: str) -> list[str]:
    if len(line) > 240 or "|" not in line or line.startswith(("    ", "\t")):
        return []
    body = line.strip().removeprefix("|").removesuffix("|")
    return [cell.strip() for cell in body.split("|")]


def _label(cell: str, *, header=False) -> str:
    if cell.startswith("**") and cell.endswith("**"):
        cell = cell[2:-2].strip()
    cell = " ".join(unicodedata.normalize("NFKC", cell).split())
    if header and (parts := re.fullmatch(r"([^()]+?)\s*\(([^()]+)\)", cell)):
        # Validate annotations like any other cell before using the range as
        # the column key. Two columns with the same range are ambiguous.
        if not _label(parts[2]) or not (_TIME_RANGE.fullmatch(parts[1]) or _CLOCK_RANGE.fullmatch(parts[1])):
            return ""
        cell = parts[1]
    if header and (period := _TIME_RANGE.fullmatch(cell)):
        return "-".join(v.lower().replace(" ", "") for v in period.groups())
    if period := _CLOCK_RANGE.fullmatch(cell):
        return "-".join(period.groups())
    if (len(cell) > 24 or not _SHORT.fullmatch(cell) or _SENTENCE.search(cell)
            or len(cell.split()) > 3 or len(re.findall(r"[\u3400-\u9fff]", cell)) > 8
            or re.search(r"\d{6}|(?=[a-z0-9]*\d)[a-z0-9]{12,}", cell, re.I)):
        return ""
    if sum(ch.isdigit() for ch in cell) >= 7 and not re.fullmatch(r"\d{4}[-/]\d\d?[-/]\d\d?", cell):
        return ""
    return cell


def assistant_table_facts(session: Session, *, skip_turns=None) -> Iterator[RuleFact]:
    """One compact set of keyed cells per row, prioritizing the latest revision.

    Only transient grounding receives the original row. Never truncate a value
    or move a cell to a different column when a row cannot be represented.
    """
    remaining = _MAX_ROWS
    seen = set()
    for ti in reversed(range(len(session.turns))):
        turn = session.turns[ti]
        if turn.role != "assistant" or (skip_turns and ti in skip_turns):
            continue
        text = turn.content
        if len(text) > 32768 or "|" not in text:
            continue
        normalized = unicodedata.normalize("NFKC", text)
        if any(p.search(normalized) for p in (_CAUTION, _RETRACTED, _OMIT, _FORBIDDEN)):
            continue
        lines = text.splitlines(keepends=True)
        starts = list(accumulate(map(len, lines), initial=0))
        for i in range(len(lines) - 2, 0, -1):
            divider = _fields(lines[i])
            if (not 2 <= len(divider) <= _MAX_COLS
                    or not all(re.fullmatch(r":?-{3,}:?", field) for field in divider)):
                continue
            raw = _fields(lines[i - 1])
            if len(raw) != len(divider):
                continue
            # A blank top-left cell in a matrix denotes the row heading.
            if not raw[0]:
                raw[0] = "row"
            elif raw[0] in {"#", "No."}:
                raw[0] = "No"
            keys = [_label(v, header=True) for v in raw]
            signature = tuple(k.casefold() for k in keys)
            if not all(keys) or len(set(signature)) != len(keys) or signature in seen:
                continue
            seen.add(signature)
            for n, line in enumerate(lines[i + 1:i + 1 + _MAX_ROWS], 1):
                cells = _fields(line)
                if not cells:
                    break
                if len(cells) != len(keys):
                    continue
                values = [_label(v) for v in cells]
                if not all(values):
                    continue
                value = f"#{n} " + ", ".join(f"{k}={v}" for k, v in zip(keys, values))
                quote = line.strip()
                item = _claim(session, ti, "assistant_table", value, quote,
                              starts[i + n] + len(line) - len(line.lstrip()))
                if item:
                    yield item
                    remaining -= 1
                    if remaining == 0:
                        return
