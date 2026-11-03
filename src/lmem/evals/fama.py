"""FAMA（Forgetting-Aware Memory Accuracy）失效记忆扣分指标（REQ-5，design §7.2）。

时间相对 stale（design 0.2 仲裁：按当次 as_of 相对判定，避免把 as-of 历史题的
正确旧卡引用误扣；"任意 valid_to 非空"严格变体仅作辅助列）：

    stale = (valid_to 非空且 valid_to <= effective_as_of)
         OR (forgotten_at 非空且 forgotten_at <= effective_as_of)

无 as_of 时使用当次运行日。temporal/knowledge_update 标 fama_applicable=false，
不用于 go/no-go。

记分：s ∈ {0, 1, None}——s=1 表示"该题依赖过时/已失效记忆"（显式 stale 引用，
或 stale_reliance judge=true）；s=0 仅当 judge=false 且无显式 stale；
unknown（judge 无法判定且无显式 stale 信号时不进已知 FAMA 分母）。
拒答 z=0（不会因 gate 清 citations 获益）。
"""

from __future__ import annotations

from datetime import date as _date
from typing import Optional

from .judge import JUDGE_SYSTEM, JudgeOut
from ..memory.timebase import parse_day, today_iso

NON_APPLICABLE_TYPES = ("temporal_reasoning", "knowledge_update")


def is_stale(card, as_of: Optional[str] = None) -> bool:
    """时间相对 stale 判定：valid_to/forgotten_at 任一 <= effective_as_of。"""
    day = parse_day(as_of) if as_of else parse_day(today_iso())
    if day is None:
        day = _date.today()
    for boundary in (card.valid_to, card.forgotten_at):
        if boundary is None or str(boundary).strip() == "":
            continue
        b = parse_day(boundary)
        if b is not None and b <= day:
            return True
    return False


def fama_applicable(question_type: str) -> bool:
    return question_type not in NON_APPLICABLE_TYPES


STALE_JUDGE_SYSTEM = """You are auditing whether an answer relied on outdated memory.
Given the question, the final answer, and the memory cards actually used as evidence \
(with their validity status), decide whether the answer depends on a card marked \
STALE (expired or forgotten).
- Only stale dependencies count. Valid cards are fine.
- If the answer is an abstention, it does not rely on anything.
Answer JSON: {"verdict": "yes" | "no" | "unknown", "reason": "..."}."""


class StaleJudgeOut(JudgeOut):
    verdict: str   # yes | no | unknown


def judge_stale_reliance(backend, model_cfg, question: str, answer: str,
                         evidence_cards) -> Optional[bool]:
    """stale_reliance judge：检查 answer+final_evidence（空引用/漏标场景）。

    返回 True（依赖）/False（不依赖）/None（unknown，不进已知 FAMA 分母）；
    基础设施失败也返回 None（按 unknown 处理，不伪装不依赖）。
    """
    lines = []
    for c in evidence_cards:
        lines.append(f"{'[STALE]' if is_stale(c) else '[valid]'} {c.content}")
    user = (f"Question: {question}\nAnswer: {answer}\n"
            f"Evidence cards:\n" + ("\n".join(lines) if lines else "(none)"))
    try:
        comp = backend.complete(
            task="judge", model_cfg=model_cfg, system=STALE_JUDGE_SYSTEM,
            user=user, extra={"question": question, "answer": answer,
                              "purpose": "stale_reliance"})
        if comp.data is None:
            return None
        v = str(getattr(comp.data, "verdict", "unknown")).lower()
        if v.startswith("yes"):
            return True
        if v.startswith("no"):
            return False
    except Exception:  # noqa: BLE001 - judge 失败 → unknown，不伪装
        return None
    return None


def score_fama(records: list[dict]) -> dict:
    """records 每项字段：question_id/question_type/correct(z)/explicit_stale/
    judge_stale(True|False|None)/abstained/cited(n_citations)/parse_failed。

    输出：raw_accuracy、FAMA（已知分母）、unknown 上下界、stale 两率、
    citation_coverage、missing_citation_rate、parse_failure、fama_n_known。
    """
    total = len(records)
    if not total:
        return {"n": 0}
    applicable = [r for r in records if fama_applicable(r.get("question_type", ""))]
    n_app = len(applicable)
    correct = sum(1 for r in applicable if r.get("correct") is True)
    known = [r for r in applicable if r.get("judge_stale") is not None
             or r.get("explicit_stale")]
    unknown = [r for r in applicable
               if not r.get("explicit_stale") and r.get("judge_stale") is None]

    def _s(r: dict) -> int:
        if r.get("explicit_stale"):
            return 1
        return 1 if r.get("judge_stale") is True else 0

    fama_hits = sum(1 for r in known if r.get("correct") is True and _s(r) == 0)
    n_all = len(known) + len(unknown)
    mid = fama_hits / len(known) if known else 0.0
    # unknown 全 0（全按"不依赖"处理 → 不扣）：上界
    upper_hits = sum(1 for r in applicable
                     if r.get("correct") is True
                     and (_s(r) == 0 or (not r.get("explicit_stale")
                                         and r.get("judge_stale") is None)))
    hi = upper_hits / n_app if n_app else 0.0
    return {
        "n": total, "fama_applicable_n": n_app,
        "raw_accuracy": round(correct / n_app, 4) if n_app else 0.0,
        "FAMA": round(mid, 4),
        "FAMA_lower_unknown_as_stale": round(fama_hits / n_app, 4) if n_app else 0.0,
        "FAMA_upper_unknown_as_clean": round(hi, 4),
        "unknown_n": len(unknown),
        "explicit_stale_rate": round(
            sum(1 for r in applicable if r.get("explicit_stale")) / n_app, 4)
        if n_app else 0.0,
        "judge_stale_rate": round(
            sum(1 for r in applicable if r.get("judge_stale") is True) / n_app, 4)
        if n_app else 0.0,
        "citation_coverage": round(
            sum(1 for r in applicable if (r.get("cited") or 0) > 0) / n_app, 4)
        if n_app else 0.0,
        "missing_citation_rate": round(
            sum(1 for r in applicable
                if r.get("correct") is True and not (r.get("cited") or 0)) / n_app, 4)
        if n_app else 0.0,
        "abstain_rate": round(
            sum(1 for r in applicable if r.get("abstained")) / n_app, 4)
        if n_app else 0.0,
        "parse_failure": sum(1 for r in applicable if r.get("parse_failed")),
    }


def strict_stale_variant(records: list[dict]) -> dict:
    """辅助列（design §7.2）：报告"任意 valid_to 非空"的严格变体，不作门槛。"""
    app = [r for r in records if fama_applicable(r.get("question_type", ""))]
    strict_hits = 0
    for r in app:
        strict_stale = any(c.get("valid_to") for c in r.get("evidence_cards", []))
        if r.get("correct") is True and not strict_stale:
            strict_hits += 1
    return {"strict_validto_FAMA": round(strict_hits / len(app), 4) if app else 0.0}
