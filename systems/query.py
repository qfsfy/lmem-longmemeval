"""查询分析（全部版本共用的中立模块）：题型判定 + 时间语义 + 路由集合。"""

from __future__ import annotations

import re

_UPDATE_RE = re.compile(r"\b(used to|use to|no longer|switch\w*|changed?|now|these days|currently)\b", re.I)
_TEMPORAL_RE = re.compile(
    r"\bhow (long|much time|many (days|weeks|months|years))\b|\bhow many days\b|"
    r"\b(when (was|did)|what date|ago|how old)\b", re.I)
_MULTI_RE = re.compile(
    r"\b(list|all (of )?the|every|how many|what (are|were)|which (books|movies|dishes|places|"
    r"people|things|activities))\b", re.I)
_PAST_STATE_RE = re.compile(r"\b(before|used to|at that time|back then|previously|first|at the time)\b", re.I)


def analyze_query_rules(question: str) -> dict:
    """规则查询分析 → {"qtype": str, "include_past": bool}。

    qtype ∈ {single_session_user, single_session_preference, temporal_reasoning,
             multi_session, knowledge_update}
    include_past=True 时检索放开 as-of 过滤（追问历史状态）。
    """
    ql = question.lower()
    if _UPDATE_RE.search(ql):
        qtype = "knowledge_update"
    elif _TEMPORAL_RE.search(ql):
        qtype = "temporal_reasoning"
    elif _MULTI_RE.search(ql):
        qtype = "multi_session"
    elif re.search(r"\b(favorite|prefer|like best|love most)\b", ql):
        qtype = "single_session_preference"
    else:
        qtype = "single_session_user"
    return {"qtype": qtype, "include_past": bool(_PAST_STATE_RE.search(ql))}


# 题型 → 需要旗舰/推理模型路由的集合（V4+ 使用）
REASON_TYPES = {"temporal_reasoning", "multi_session", "knowledge_update"}
