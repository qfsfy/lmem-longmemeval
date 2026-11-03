"""LongMemEval 适配器：加载数据 → 驱动 harness → 输出官方格式 JSONL。

官方评测协议（GPT-4o judge）见：
https://github.com/xiaowu0162/LongMemEval  （evaluate_qa.py / print_qa_metrics.py）

本模块产出的 {question_id, hypothesis} JSONL 可直接交给官方脚本评分；
evals/judge.py 提供开发期快速判分（非官方口径）。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

from ..memory.schema import Session, Turn
from ..memory.timebase import normalize_day
if TYPE_CHECKING:
    from ..pipeline.harness import MemoryHarness


def load_questions(path: str | Path) -> list[dict]:
    """Read JSON arrays or one question object per nonempty JSONL line."""
    p = Path(path)
    if p.is_dir():
        files = sorted(p.glob("*.json")) + sorted(p.glob("*.jsonl"))
        if not files:
            raise FileNotFoundError(f"No .json/.jsonl data files in {p}")
        return [q for f in files for q in load_questions(f)]
    text = p.read_text(encoding="utf-8-sig")
    items = ([json.loads(line) for line in text.splitlines() if line.strip()]
             if p.suffix.lower() == ".jsonl" else json.loads(text))
    if not isinstance(items, list) or any(not isinstance(q, dict) for q in items):
        raise ValueError(f"{p}: expected a list of question objects")
    return items


def _to_sessions(q: dict) -> list[Session]:
    """haystack → Session 列表；日期入库前先经唯一 timebase 规范化（design §2.1）。

    LongMemEval 原始日期形如 "2023/04/10 (Mon) 23:07"：normalize_day 取前 10 字符、
    斜杠转连字符、真实日历校验 → ISO。非空不可解析保留原值（审计侧计数），
    保证 500 题/948 会话入库后全 ISO、无混合字典序。
    """
    histories = q["haystack_sessions"]
    if not isinstance(histories, list):
        raise ValueError("haystack_sessions must be a list")
    ids = q.get("haystack_session_ids")
    dates = q.get("haystack_dates")
    ids = [str(i) for i in range(len(histories))] if ids is None else ids
    dates = [""] * len(histories) if dates is None else dates
    if (not isinstance(ids, list) or not isinstance(dates, list)
            or len(ids) != len(histories) or len(dates) != len(histories)):
        raise ValueError("haystack session IDs, dates and histories must have equal lengths")
    sessions = []
    for sid, d, turns in zip(ids, dates, q["haystack_sessions"]):
        raw = str(d)
        day = normalize_day(raw)
        sessions.append(
            Session(
                session_id=str(sid),
                date=day if day else raw[:10],
                turns=[Turn(role=t.get("role", "user"), content=t.get("content", ""))
                       for t in turns],
            )
        )
    return sessions


def group_by_haystack(questions: list[dict]) -> list[dict]:
    """Only identical dated source histories may share a memory store.

    Oracle reuses some session IDs for different history variants. Including
    roles, content and normalized dates prevents cross-question contamination;
    question text and gold answers deliberately do not participate in the key.
    """
    groups: dict[str, dict] = {}
    for q in questions:
        sessions = _to_sessions(q)
        source = [[s.session_id, s.date, [[t.role, t.content] for t in s.turns]]
                  for s in sessions]
        key = hashlib.sha256(json.dumps(source, ensure_ascii=False,
                                       separators=(",", ":")).encode()).hexdigest()
        g = groups.setdefault(key, {"sessions": sessions, "questions": []})
        g["questions"].append(q)
    return list(groups.values())


def run_eval(
    harness: MemoryHarness,
    questions: list[dict],
    out_path: str | Path,
    limit: int | None = None,
    verbose: bool = True,
) -> list[dict]:
    """跑批：返回内部记录列表（供 judge/metrics），并写出官方格式 JSONL。"""
    if limit:
        questions = questions[:limit]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    groups = group_by_haystack(questions)
    records: list[dict] = []
    with out_path.open("w", encoding="utf-8") as f:
        for gi, g in enumerate(groups, start=1):
            harness.reset()
            write_stats = [harness.add_session(s) for s in g["sessions"]]
            if verbose:
                cards = sum(w["cards_added"] for w in write_stats)
                print(f"[组 {gi}/{len(groups)}] "
                      f"{len(g['sessions'])} 会话 → {cards} 张记忆卡")
            for q in g["questions"]:
                ans = harness.answer(q["question"], as_of=q.get("question_date"))
                f.write(json.dumps(
                    {"question_id": q["question_id"], "hypothesis": ans.answer},
                    ensure_ascii=False,
                ) + "\n")
                records.append({
                    "question_id": q["question_id"],
                    "question_type": q.get("question_type", "unknown"),
                    "answer": q.get("answer", ""),
                    "hypothesis": ans.answer,
                    "abstained": ans.abstained,
                })
    return records
