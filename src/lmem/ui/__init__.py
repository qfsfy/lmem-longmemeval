"""Shared fact-only views for the desktop service and Gradio."""

from lmem.memory.facts import FACT_LABELS
from lmem.memory.memory_types import memory_type
from lmem.memory.schema import MemoryCard, canonical_predicate

_TYPES = {"semantic": "语义记忆", "episodic": "情景记忆", "working": "工作记忆",
          "unclassified": "未分类"}
_ASSERTIONS = {"fact": "", "plan": "计划", "opinion": "观点", "conditional": "有条件",
               "negated": "否定", "unresolved": "待确认", "assistant_statement": "助手陈述",
               "user_statement": "用户陈述"}


def _display_fact(card: MemoryCard) -> str:
    # Manual notes already contain one or more locally formatted, compact facts.
    if not card.predicate or not card.value:
        return card.content
    field = FACT_LABELS.get(canonical_predicate(card.predicate), card.predicate)
    subject = {"user": "用户", "assistant": "助手"}.get(card.subject, card.subject)
    assertion = _ASSERTIONS.get(card.assertion_type, card.assertion_type)
    tags = [subject] if subject and assertion != f"{subject}陈述" else []
    if assertion and assertion != field:
        tags.append(assertion)
    tags.append(f"{field}：{card.value}")
    qualifiers = []
    if card.scope and card.scope != "personal":
        qualifiers.append(card.scope.replace("project:", "项目：", 1))
    if card.condition:
        qualifiers.append(f"条件：{card.condition}")
    if card.event_time:
        qualifiers.append(f"时间：{card.event_time}")
    elif card.content.endswith("time=unknown]"):
        qualifiers.append("时间未明")
    return " · ".join(tags) + ("（" + "，".join(qualifiers) + "）" if qualifiers else "")


def fact_display(card: MemoryCard) -> dict:
    """Classify for display without enabling typed retrieval or changing rank."""
    category = memory_type(card)
    return {"content": _display_fact(card), "memory_type": category,
            "memory_type_label": _TYPES.get(category, category)}


def fact_overview(memory, limit=30):
    from lmem.memory.overview import overview

    def item(card):
        date = card.valid_from if card.event_time != card.valid_from else ""
        return {"id": card.id, "date": date, "status": card.card_status, **fact_display(card)}

    profile, changes, groups = overview(memory.store)
    return {"counts": {"profile": len(profile), "changes": len(changes), "related": len(groups)},
            "profile": [dict(**item(c), cards=n, sources=s) for c, n, s in profile[:limit]],
            "changes": [[item(old), item(new)] for old, new in changes[:limit]],
            "related": [[item(c) for c in group[:8]] for group in groups[:limit]]}


def fact_rows(memory, query: str = "", kind: str = "", *, limit: int = 50) -> list[dict]:
    """Project only management fields. Archive excerpts are never UI records.

    Include historical and forgotten facts for management, using the same
    derived status in both views. The store owns the text of each compact fact.
    """
    if query.strip():
        hits = memory.search(query, limit, include_invalid=True, use_source_excerpts=False)
        # Search rows omit the structured fields used for localised labels.
        scores = {r["id"]: r["score"] for r in hits
                  if r["kind"] != "source_excerpt" and (not kind or r["kind"] == kind)}
        cards = (memory.store.get(cid) for cid in scores)
    else:
        scores = {}
        # Filter first so an older category is still accessible from the overview.
        cards = reversed([c for c in memory.store.all_cards()
                          if c.kind != "source_excerpt" and (not kind or c.kind == kind)][-limit:])
    return [
        {"id": c.id, "kind": c.kind, "date": c.valid_from,
         "session_id": c.session_id, "expired": bool(c.valid_to), "status": c.card_status,
         "access_count": c.access_count, "score": scores.get(c.id, ""), **fact_display(c)}
        for c in cards if c is not None and c.kind != "source_excerpt"
    ]


def answer_from_facts(memory, question: str, as_of=None, **axes) -> dict:
    """Never search the archive or display quotations as cards in the UI."""
    axes.setdefault("use_source_recall", getattr(memory, "source_recall", False))
    out = memory.answer(question, as_of, **{**axes, "use_source_excerpts": False})
    out["evidence"] = [e for e in out.get("evidence", []) if e.get("kind") != "source_excerpt"]
    for evidence in out["evidence"]:
        card = memory.store.get(evidence["id"])
        if not card or card.kind == "source_excerpt" or card.content != evidence["content"]:
            continue
        display = fact_display(card)
        if evidence.get("memory_type") == "working":
            display.update(memory_type="working", memory_type_label=_TYPES["working"])
        evidence.update(display)
        # The offline demo quotes a single fact. Keep real model output untouched.
        if memory.llm_choice.protocol == "mock" and out["answer"] == "（Mock 演示）" + card.content:
            for row in out.get("claim_citations", []):
                if row["claim"] == out["answer"]:
                    row["claim"] = "（离线演示）" + evidence["content"]
            out["answer"] = "（离线演示）" + evidence["content"]
    return out
