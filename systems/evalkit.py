"""评测抽样工具（中立模块）。"""

from __future__ import annotations

import random


def stratified_subset(questions: list[dict], n: int, seed: int = 42) -> list[dict]:
    """按 question_type 分层等比抽样（固定 seed 可复现）。"""
    rng = random.Random(seed)
    by_type: dict[str, list[dict]] = {}
    for q in questions:
        by_type.setdefault(q["question_type"], []).append(q)
    picked: list[dict] = []
    total = len(questions)
    for t, qs in sorted(by_type.items()):
        k = round(n * len(qs) / total)
        picked.extend(rng.sample(qs, min(k, len(qs))))
    return picked[:n]
