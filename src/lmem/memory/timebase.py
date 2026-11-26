"""唯一时间入口：日期规范化与解析（design.md §2.1「唯一日期契约」）。

所有写入（Session/cards/supersede/touch/forget）与读取（as_of/question_date）
的日期都必须经 normalize_day；比较一律 parse 成 date 后进行，禁止字符串字典序。

支持格式（其余非空格式返回 None）：
- YYYY-MM-DD、YYYY/MM/DD；
- LongMemEval 的 "YYYY/MM/DD (Www) HH:MM"（取前 10 字符、斜杠转连字符）；
- 随后用真实日历日校验并输出 ISO YYYY-MM-DD。

可选空日期：normalize_day("") / None 返回 ""（存空字符串，不伪造成 1970/today）。
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import date as _date

# 模块级 invalid 计数（诊断/审计用：谁在喂非法定义日期）
invalid_counts: Counter = Counter()

_DAY_RE = re.compile(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})$")


def count_invalid(source: str) -> None:
    invalid_counts[source] += 1


def normalize_day(value) -> str:
    """任意输入 → ISO YYYY-MM-DD；空输入 → ""；非空非法 → "" 并计数（返回 "" 便于落库）。

    注意与 None 的区分：调用方需要区分"空"与"非法"时用 normalize_day_strict。
    """
    if value is None:
        return ""
    s = str(value).strip()
    if not s:
        return ""
    # LongMemEval 格式 "YYYY/MM/DD (Mon) HH:MM"：取前 10 字符
    if len(s) > 10:
        head = s[:10]
        if _DAY_RE.match(head):
            s = head
    s = s.replace("/", "-")
    out = _validate_iso(s)
    if out is None:
        count_invalid(f"normalize_day:{str(value)[:24]!r}")
        return ""
    return out


def normalize_day_strict(value) -> str | None:
    """同 normalize_day，但非法非空返回 None（供读取路径直接判参数错误）。"""
    if value is None:
        return ""
    s = str(value).strip()
    if not s:
        return ""
    if len(s) > 10:
        head = s[:10]
        if _DAY_RE.match(head):
            s = head
    out = _validate_iso(s.replace("/", "-"))
    if out is None:
        count_invalid(f"normalize_day_strict:{str(value)[:24]!r}")
        return None
    return out


def _validate_iso(s: str) -> str | None:
    m = _DAY_RE.match(s)
    if not m:
        return None
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    try:
        return _date(y, mo, d).isoformat()
    except ValueError:
        return None


def query_dates(as_of=None, valid_at=None, known_at=None):
    """Normalize optional query axes and reject ambiguous legacy combinations."""
    normalized = []
    for name, value in (("as_of/question_date", as_of), ("valid_at", valid_at), ("known_at", known_at)):
        day = normalize_day_strict(value)
        if day is None:
            raise ValueError(f"非法 {name}: {value!r}（需 YYYY-MM-DD）")
        normalized.append(day or None)
    legacy, valid, known = normalized
    if legacy and (valid or known):
        raise ValueError("as_of cannot be combined with valid_at or known_at")
    return legacy, valid, known


def parse_day(value) -> _date | None:
    """ISO 字符串 → datetime.date；空/非法返回 None（比较方自行 fail-open/closed）。"""
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    try:
        return _date.fromisoformat(s[:10].replace("/", "-"))
    except ValueError:
        return None


def today_iso() -> str:
    return _date.today().isoformat()


def days_between(from_day, to_day) -> int | None:
    """to_day - from_day 的天数；任一无法解析返回 None（调用方必须处理 None）。"""
    a, b = parse_day(from_day), parse_day(to_day)
    if a is None or b is None:
        return None
    return (b - a).days
