"""确定性时间线层 —— 把时序算术从 LLM 移交给 Python（V8+）。

动机（V7 全量归因）：temporal-reasoning 0.890 的主要错误不是检索，而是
模型对日期的减法/排序出错（如 "3/22 与 3/15 差几天" 算错、先后顺序颠倒）。

做法：解析证据卡与问题日期 → 生成「相对天数注记 + 时间顺序」块注入提示词，
LLM 只需读数（"X 比 Y 早 7 天"）而不需做算术。
"""

from __future__ import annotations

import re
from datetime import date

_DATE_RE = re.compile(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})")


def parse_date(text: str) -> date | None:
    """从任意文本解析首个日期（支持 YYYY-MM-DD / YYYY/MM/DD）。"""
    m = _DATE_RE.search(text or "")
    if not m:
        return None
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    try:
        return date(y, mo, d)
    except ValueError:
        return None


def build_timeline(cards, question_date: str | None, max_items: int = 24) -> str:
    """证据卡 → 确定性时间线块（无日期时返回空串）。

    输出形如：
        Computed timeline (deterministic, sorted oldest → newest; question date 2023-05-30):
        - 2023-05-15  (15 days before question date)  ← [3][7]
        - 2023-05-21  (9 days before question date)   ← [2]
    相邻条目间的间隔一并在尾部给出，"which came first" 类问题直接读序即可。
    """
    qd = parse_date(question_date) if question_date else None
    by_date: dict[date, list[int]] = {}
    for i, c in enumerate(cards, 1):
        if getattr(c, "assertion_type", "fact") != "fact":
            continue  # Plans/conditions are not a timeline of completed events.
        if getattr(c, "event_time", ""):
            if getattr(c, "time_precision", "unknown") != "day":
                continue
            d = parse_date(c.event_time)
        elif "time=unknown" in c.content:
            continue
        else:
            d = parse_date(c.valid_from or "")
        if d is None:
            d = parse_date(c.content)   # 卡正文里显式日期兜底
        if d is not None:
            by_date.setdefault(d, []).append(i)
    if not by_date:
        return ""

    items = sorted(by_date.items())[:max_items]
    lines = []
    head = qd.isoformat() if qd else "unknown"
    lines.append(f"Computed timeline (deterministic, oldest → newest; question date {head}):")
    prev: date | None = None
    for d, cites in items:
        rel = f"({(qd - d).days} days before question date)" if qd else ""
        gap = f"  +{(d - prev).days}d since previous" if prev else ""
        cite = ",".join(f"[{c}]" for c in cites[:6])
        lines.append(f"- {d.isoformat()}  {rel}{gap}  ← {cite}")
        prev = d
    return "\n".join(lines)
