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
# 未来事件信号（F2 修复）：命中时检索放开 as-of 对未来计划卡的剪枝
_FUTURE_RE = re.compile(
    r"(打算|计划|要(去|来|出)|将会|即将|什么时候(去|到)|几号|哪天|下次|行程|安排了?"
    r"|going to|will \w+|plan(ning)? to|when (is|will|does)|scheduled|upcoming|next "
    r"(week|month|trip|visit))", re.I)


def analyze_query_rules(question: str) -> dict:
    """规则查询分析 → {"qtype": str, "include_past": bool, "include_future": bool}。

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
    return {"qtype": qtype,
            "include_past": bool(_PAST_STATE_RE.search(ql)),
            "include_future": bool(_FUTURE_RE.search(ql))}


# 题型 → 需要旗舰/推理模型路由的集合（V4+ 使用）
REASON_TYPES = {"temporal_reasoning", "multi_session", "knowledge_update"}
