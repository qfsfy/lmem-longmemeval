"""统一写入层（中立模块）：规则情景写入 + LLM 原子层 + 抽取缓存 + 遗忘。

三层写入职责：
- extract_cards_rules / ingest_rules   规则情景层（零 LLM，V1 路线，也是 V3+ 的保底层）
- extract_atoms / AtomStore            语义原子层（谓词/宾语/引文/日期/重要度，冲突失效+容量遗忘）
- extract_group_cached                 原子抽取的磁盘缓存（按组哈希，V3/V5/V6 共享，重跑零成本）
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, replace, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from lmem.config import ModelConfig
from lmem.listener.paths import data_root
from lmem.memory.schema import (UPDATE_PREDICATES, MemoryCard, Session, canonical_predicate,
                               fact_tokens, fact_value_identity, same_fact)
from lmem.memory.store import MemoryStore
from lmem.memory.input_pipeline import (PIPELINE_VERSION, InputConfig, build_episodes,
                                        format_episode, estimate_tokens)
from lmem.memory.grounding import contextual_episodes, ground_atom
from lmem.memory import grounding as grounding_protocol
from lmem.memory.sources import SourceRepository
from lmem.memory.source_copy import SourceCopyGuard
from lmem.memory.timebase import normalize_day
from lmem.memory.updates import correction_reference, residence_in, update_intent
from lmem.llm.client import OperationBudgetExceeded, remaining_request_budget

from systems.prompts import EXTRACT_SYSTEM
from systems.update_review import literal_value as _literal_value, review_updates

_DEFAULT_CAPACITY = object()

# ==========================================================================
# 一、规则情景层（V1 路线；V3+ 作为保底层复用）
# ==========================================================================

FILLER_RE = re.compile(
    r"^(hi+|hello+|hey|thanks|thank you( so much| very much)?|ok(ay)?|sure|yes|yeah|yep|"
    r"no|nope|got it|sounds good|awesome|great|cool|nice|wow|oh+|i see|alright|please|"
    r"sorry|excuse me|good (morning|afternoon|evening)|of course|you'?re welcome|bye+|"
    r"goodbye|that'?s (great|good|nice|cool|awesome)|haha+|lol)[\s!,.?]*$",
    re.I,
)
FIRST_PERSON_RE = re.compile(r"\b(i|i'm|i've|i'll|i'd|my|me|mine|myself|we|our|us)\b", re.I)
ASSISTEE_RE = re.compile(r"\b(you|your|you're|you're)\b", re.I)
PREF_RE = re.compile(
    r"\b(love[sd]?|like[sd]?|enjoy[sd]?|prefer[sd]?|favorit\w*|hate[sd]?|dislike[sd]?|"
    r"fond of|interested in|fan of)\b", re.I)
IDENTITY_RE = re.compile(r"\b(my name is|i am called|call me|my name's)\s+([a-z][\w'-]{1,30})", re.I)
RESIDENCE_RE = re.compile(
    r"\bi (?:live|lived|am living|used to live|moved|am moving|relocat\w+|settled|am based)\s*"
    r"(?:down )?(?:in|to|near|at)\s+([a-z][\w .'-]{1,40})", re.I)
OCCUPATION_RE = re.compile(
    r"\bi (?:am|'m|was|work(?:ed)? as|work(?:ed)? (?:at|for|in)|currently work)|"
    r"\bmy job(?: is)?|i (?:study|studied|teach(?:es)?)|my major(?: is)?", re.I)
BIRTHDAY_RE = re.compile(r"\b(my birthday|i was born)\b", re.I)
EVENT_RE = re.compile(
    r"\b(went|visit\w+|moved|started|finish\w+|graduat\w+|travel\w*|trip|planned|booked|"
    r"attended|won|met|joined|bought|sold|adopted|retired|celebrat\w+|anniversary|"
    r"had (?:dinner|lunch|breakfast)|cooked|baked|watched|read|finished)\b", re.I)
NUM_RE = re.compile(r"\d")

MAX_UNIT_WORDS = 60


def _sentences(text: str) -> list[str]:
    # 同时按行切（markdown 列表项），短碎片合并进前一块，避免结构性枚举被切碎
    raw = re.split(r"(?<=[.!?])\s+|(?<=[。！？；])|\n+", text.strip())
    parts: list[str] = []
    for p in (x.strip() for x in raw):
        if not p:
            continue
        if len(p.split()) < 3 and parts and not re.search(r"\d", p):
            parts[-1] += " " + p
        else:
            parts.append(p)
    return parts


def _classify(sentence: str) -> tuple[str, str, str]:
    """返回 (predicate, value, kind)。value 仅对身份类有效（用于冲突检测）。"""
    if re.search(r"\b(not|never|if|plan|planning|will|would|might|moving)\b|不|没|如果|计划|打算|准备", sentence, re.I):
        return "other", "", "fact"
    m = IDENTITY_RE.search(sentence)
    if m:
        return "name", m.group(2).strip(), "profile"
    m = RESIDENCE_RE.search(sentence)
    if m:
        residence, _ = residence_in(sentence)
        return "lives_in", residence.value if residence else m.group(1).split(".")[0].strip(), "profile"
    if OCCUPATION_RE.search(sentence):
        return "job", "", "profile"
    if BIRTHDAY_RE.search(sentence):
        return "birthday", "", "profile"
    if PREF_RE.search(sentence):
        return "likes", "", "profile"
    return "other", "", "fact"


def _informative(sentence: str, role: str) -> bool:
    if FILLER_RE.match(sentence):
        return False
    if re.search(r"[\u3400-\u9fff]", sentence):
        return bool(re.search(r"我|我们|喜欢|讨厌|计划|打算|不是|改成|取消|下个|她|他|项目", sentence))
    n_words = len(sentence.split())
    if n_words < 3 and not NUM_RE.search(sentence):
        return False
    if NUM_RE.search(sentence) or PREF_RE.search(sentence) or EVENT_RE.search(sentence):
        return True
    if role == "user":
        return bool(FIRST_PERSON_RE.search(sentence)) and n_words >= 4
    return bool(ASSISTEE_RE.search(sentence)) and n_words >= 5


def extract_cards_rules(session: Session, *, skip_turns: set[int] | None = None) -> list[MemoryCard]:
    """会话 → 记忆卡：按轮次聚合信息句，一轮最多一张卡（保留共现上下文）。"""
    cards: list[MemoryCard] = []
    for ti, turn in enumerate(session.turns):
        if turn.role not in ("user", "assistant") or (skip_turns and ti in skip_turns):
            continue
        # Code and block quotations remain in durable sources; never reinterpret
        # their first-person examples as the user's profile through the fallback.
        lines, fence = [], ""
        for line in turn.content.splitlines():
            marker = re.match(r"^\s*(`{3,}|~{3,})", line)
            if marker:
                if not fence:
                    fence = marker.group(1)[0]
                elif marker.group(1)[0] == fence:
                    fence = ""
                continue
            if fence or line.lstrip().startswith(">"):
                continue
            lines.append(line)
        narrative = "\n".join(lines)
        sents = [s for s in _sentences(narrative) if _informative(s, turn.role)]
        if not sents:
            continue
        units: list[list[str]] = [[]]
        for s in sents:
            if sum(len(x.split()) for x in units[-1]) + len(s.split()) > MAX_UNIT_WORDS:
                units.append([])
            units[-1].append(s)
        for chunk in units:
            if not chunk:
                continue
            content = " ".join(chunk)
            pred, value, kind = _classify(content)
            residence, _ = residence_in(content) if pred == "lives_in" else (None, "")
            effective_on = residence.effective_on if residence else ""
            cards.append(MemoryCard(
                kind="note" if turn.role == "assistant" else kind,
                content=content,
                subject=turn.role,
                assertion_type="assistant_statement" if turn.role == "assistant" else "fact",
                predicate=pred,
                value=value,
                valid_from=effective_on or session.date,
                observed_at=session.date,
                session_id=session.session_id,
                turn_start=ti,
                turn_end=ti,
                confidence=0.9,
            ))
    return cards


def ingest_rules(store: MemoryStore, session: Session) -> dict:
    """规则写入 + 身份类冲突失效（保留历史版本，支持 as-of 查询）。

    design §2.3：先 add_card（三态消费），成功落库者才参与 supersede；
    skipped_tombstone 不计 cards_added——被墓碑拒绝的卡不得 supersede
    相邻有效卡（否则遗忘泄漏到旧值之外的事实）。
    """
    sources = SourceRepository(store)

    def write():
        sources.capture(session, contextual_episodes(session))
        out = {"cards_added": 0, "cards_deduped": 0, "superseded": 0, "skipped_tombstone": 0}
        for card in extract_cards_rules(session):
            duplicate = _active_rule_content_dup(store, card, session.date)
            if duplicate is None:
                duplicate = _active_rule_fact_dup(store, card, session.date)
                if duplicate is not None:
                    _merge_rule_content(store, duplicate, card.content)
            if duplicate is not None:
                out["cards_deduped"] += 1
                continue
            if store.add_card(card) == "skipped_tombstone":
                out["skipped_tombstone"] += 1
                continue
            out["cards_added"] += 1
            if card.predicate in ("name", "lives_in") and card.value and card.assertion_type == "fact":
                for old in store.active_at(session.date):
                    if (old.id != card.id and old.subject == card.subject and old.scope == card.scope
                            and old.assertion_type == "fact" and not old.condition and old.value
                            and canonical_predicate(old.predicate) == card.predicate
                            and not same_fact(old.predicate, old.value, card.predicate, card.value)):
                        store.supersede(old.id, card.id, session.date)
                        out["superseded"] += 1
        store.add_session(session.session_id, session.date, len(session.turns))
        return out

    return store.write_txn(write)


# ==========================================================================
# 二、语义原子层（V3+）
# ==========================================================================

class SupportingQuote(BaseModel):
    source_id: str
    quote: str = Field(max_length=1000)


class Atom(BaseModel):
    predicate: str = Field(description="normalized predicate, e.g. lives_in / traveled_to / bought / job / likes")
    object: str = Field(max_length=2000, description="object or value of the fact, e.g. Japan / Austin / software engineer")
    kind: str = Field(description="profile | event | preference | opinion | other")
    date: str = Field(description="YYYY-MM-DD, YYYY-MM or YYYY according to evidence precision; empty if unknown")
    quote: str = Field(max_length=1000, description="short verbatim quote from a NEW active span supporting this fact")
    importance: float = Field(description="0-1: how important to remember long-term")
    subject: str = Field(default="user", description="user, assistant, or a specific named related entity")
    scope: str = Field(default="personal", description="personal or project:<name>")
    assertion_type: str = Field(default="fact", description="fact|plan|conditional|negated|opinion|assistant_statement|unresolved")
    time_precision: str = Field(default="unknown", description="day|month|year|unknown")
    condition: str = Field(default="", description="Unfulfilled condition; never omit if conditional")
    source_ids: list[str] = Field(default_factory=list, description="IDs of all source spans needed to support the atom")
    supporting_quotes: list[SupportingQuote] = Field(default_factory=list, max_length=8,
        description="Additional literal context quotes for references; never a substitute for the active quote")
    action: str = Field(default="record", description="record|retrieve|defer; unresolved references must not be guessed")
    update_intent: Literal["statement", "change", "correction", "confirmation", "uncertain"] | None = None
    intent_quote: str = Field(default="", max_length=1000,
                              description="Exact words of the same new user turn expressing update intent")
    previous_value: str = Field(default="", max_length=1000,
                                description="Value explicitly retracted, as quoted in new or supporting evidence")
    previous_source_id: str = Field(default="", max_length=128,
                                   description="Source ID of the old statement, also cited in supporting_quotes")


class AtomOut(BaseModel):
    atoms: list[Atom]


def _lenient_atoms(text: str) -> list[dict] | None:
    """宽松解析：pydantic 严格校验失败时手工容错（类型强转、缺字段补默认）。"""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    raw = data.get("atoms")
    if not isinstance(raw, list):
        return None
    out = []
    for a in raw:
        if not isinstance(a, dict):
            continue
        try:
            imp = float(a.get("importance", 0.5))
        except (TypeError, ValueError):
            imp = 0.5
        # 字段别名容错：模型常见把 object 写成 value（EXTRACT_SYSTEM 语义引导所致）
        obj = a.get("object") or a.get("value") or ""
        out.append({
            "predicate": re.sub(r"\s+", "_", str(a.get("predicate", "")).strip().lower())[:40],
            "object": str(obj).strip(),
            "kind": a.get("kind", "other"),
            "date": str(a.get("date", "")).strip(),
            "quote": str(a.get("quote", "")).strip(),
            "subject": str(a.get("subject") or "user"),
            "scope": str(a.get("scope") or "personal"),
            "assertion_type": str(a.get("assertion_type") or "fact"),
            "time_precision": str(a.get("time_precision") or "unknown"),
            "condition": str(a.get("condition") or ""),
            "source_ids": a.get("source_ids", []) if isinstance(a.get("source_ids", []), list) else [],
            "supporting_quotes": a.get("supporting_quotes", []),
            "action": str(a.get("action") or "record"),
            "update_intent": a.get("update_intent"),
            "intent_quote": a.get("intent_quote", ""),
            "previous_value": a.get("previous_value", ""),
            "previous_source_id": a.get("previous_source_id", ""),
            "importance": max(0.0, min(1.0, imp)),
        })
    return out


def extract_atoms(backend, model_cfg: ModelConfig, session: Session,
                  fast_fail: bool = False) -> list[dict]:
    """旧 API 薄包装（评测路径）：→ 原子 dict 列表。行为/成本不变。"""
    return extract_atoms_with_status(backend, model_cfg, session,
                                     fast_fail=fast_fail).atoms


# 抽取原因码（design §3.2）：区分「合法空」与「异常空」——P2 的核心修复。
_EXTRACT_REASON_CN = {
    "empty_completion": "供应商返回空完成文本",
    "parse_failed": "严格/宽松结构化解析均失败",
    "filtered_empty": "原始原子 object 全空，保留 0 条",
    "truncated": "输出达到 token 上限，疑似截断",
    "ungrounded": "抽取内容缺少可定位的原文证据，已拒绝写入语义原子",
    "partial": "部分窗口抽取失败，原文已保存，可重试",
    "deferred": "指代或条件尚不明确，已暂存等待后续上下文",
}


@dataclass
class ExtractionResult:
    """带原因码的抽取结果（design §3.2）。

    reason: ok | empty_input | empty_completion | parse_failed | valid_empty |
            filtered_empty | truncated（后端异常由 interactive 记 extract_exception）
    detail: 只含计数/布尔/长度（schema/raw_count/kept_count/finish_reason/
            retried/text_len/data_none），禁止放 completion 原文/对话/路径/密钥。
    """

    atoms: list[dict]
    reason: str
    detail: dict
    retried: bool = False
    pending: list[dict] = field(default_factory=list)
    retained_slots: set[tuple] = field(default_factory=set)


def _extract_call_once(backend, model_cfg: ModelConfig, session: Session,
                       dialogue: str, turns_extra: list[dict],
                       fast_fail: bool, max_tokens: int | None):
    """单次抽取调用 → (stage, raw_atoms, finish_reason, latency_ms, text_len,
    data_none)。stage ∈ {"schema", "empty_completion", "parse_failed", "truncated"}。"""
    if fast_fail:
        remaining_request_budget(float("inf"))
    comp = backend.complete(
        task="extract", model_cfg=model_cfg, system=EXTRACT_SYSTEM,
        user=f"Session date: {session.date}\n\nConversation:\n{dialogue}",
        schema=AtomOut,
        extra={"date": session.date, "turns": turns_extra},
        fast_fail=fast_fail, max_tokens=max_tokens,
    )
    # 旧 FakeComp 只有 data/text：一律 getattr（design §3.2 评审第 14 条）
    finish = getattr(comp, "finish_reason", "") or ""
    latency = getattr(comp, "latency_ms", 0) or 0
    text = comp.text or ""
    if finish == "length":
        return "truncated", [], finish, latency, len(text), comp.data is None
    if comp.data is not None:
        return "schema", [a.model_dump() for a in comp.data.atoms], \
            finish, latency, len(text), False
    if not text:
        return ("truncated" if finish == "length" else "empty_completion"), \
            [], finish, latency, 0, True
    lenient = _lenient_atoms(text)
    if lenient is None:
        return ("truncated" if finish == "length" else "parse_failed"), \
            [], finish, latency, len(text), True
    return "schema", lenient, finish, latency, len(text), True


def extract_atoms_with_status(backend, model_cfg: ModelConfig, session: Session,
                              *, fast_fail: bool = False,
                              retry_empty: bool = False,
                              context_lookup=None, update_slot_lookup=None, prior_states=None,
                              on_episode=None, episodes=None) -> ExtractionResult:
    """Shared, complete-coverage extraction for product interfaces and Oracle.

    One call per bounded episode; source roles and offsets survive extraction.
    At most one history lookup retry per session. Diagnostics never contain text.
    """
    if not any((t.content or "").strip() for t in session.turns):
        return ExtractionResult([], "empty_input", {"schema": "", "raw_count": 0,
            "kept_count": 0, "finish_reason": "", "retried": False,
            "text_len": 0, "data_none": True, "episodes": 0})
    episodes = episodes if episodes is not None else contextual_episodes(session)
    atoms, pending, failures = [], [], []
    rejected, raw_count, text_len, calls = 0, 0, 0, 0
    retried, data_none, finish, schema_used = False, True, "", ""
    history_used = False
    review_calls = 0
    repeated_candidates = context_only = replaced_candidates = review_replacements = review_additions = 0
    retained_slots = set()
    seen = set()
    for ep in episodes:
        if on_episode is not None:
            on_episode(session, ep)
        dialogue = format_episode(ep)
        spans = [*ep.context_spans, *ep.spans]
        turns_extra = [{"role": span.role, "content": span.text} for span in spans]
        budget = max(getattr(model_cfg, "max_tokens", 800),
                     min(4096, max(800, estimate_tokens(dialogue))))
        cfg = replace(model_cfg, max_tokens=budget) if model_cfg is not None else model_cfg
        try:
            stage, raw, finish, latency, length, none = _extract_call_once(
                backend, cfg, session, dialogue, turns_extra, fast_fail, None)
        except OperationBudgetExceeded:
            failures.append("operation_budget_exhausted")
            break
        calls += 1
        text_len += length
        data_none = none
        if retry_empty and stage in ("empty_completion", "truncated") and latency < 10000:
            stage, raw, finish, latency, length, none = _extract_call_once(
                backend, cfg, session, dialogue, turns_extra, fast_fail,
                min(8192, budget * 2) if stage == "truncated" else None)
            calls += 1
            text_len += length
            retried, data_none = True, none
        if stage != "schema" and not (prior_states and stage in ("parse_failed", "truncated")):
            failures.append(stage)
            continue
        atom_start = len(atoms)
        schema_used = "lenient" if none else "strict"
        raw_count += len(raw)
        # A model can explicitly request earlier context instead of fabricating it.
        requests = [a for a in raw if a.get("action") == "retrieve"]
        correction = None
        if update_slot_lookup is not None and not history_used:
            for item in raw:
                if (item.get("update_intent") != "correction"
                        or canonical_predicate(item.get("predicate", "")) not in UPDATE_PREDICATES):
                    continue
                grounded, _ = ground_atom(item, ep)
                if grounded is None or not grounded.get("intent_grounded"):
                    continue
                # A current-message ID is not a citation of the earlier report.
                cited = grounded.get("previous_source_id")
                named_in = (session.turns[grounded["turn_start"]].content if prior_states
                            else grounded["intent_quote"])
                if (not _literal_value(grounded["previous_value"], named_in)
                        and not any(ref["role"] == "user" and ref["evidence_kind"] == "supporting"
                                    and ref["session_id"] != session.session_id and (not cited or ref["source_id"] == cited)
                                    for ref in grounded["source_refs"])):
                    correction = grounded
                    break
        if ((requests and context_lookup is not None) or correction is not None) and not history_used and not review_calls:
            history_used = True
            if correction is not None:
                history = update_slot_lookup(correction, session)
            else:
                query = " ".join(str(a.get("object") or a.get("quote") or "") for a in requests)
                history = context_lookup(query, session)
            if history:
                # A visible card can cite an older revision than the recent
                # conversation head. Replace the whole snapshot, never mix turns.
                from lmem.memory.input_pipeline import SourceSpan
                history = [h for h in history if h.session_id != session.session_id]
                history_ids = {h.session_id for h in history}
                augmented = replace(session, context=[
                    *(c for c in session.context if c.session_id not in history_ids),
                    *(h for h in history if isinstance(h, Session))],
                    context_spans=[*(s for s in getattr(session, "context_spans", [])
                                     if s.session_id not in history_ids),
                                   *(h for h in history if isinstance(h, SourceSpan))])
                candidates = contextual_episodes(augmented)
                newer = next((e for e in candidates if e.episode_id == ep.episode_id), ep)
                if {s.source_id for s in newer.context_spans} != {s.source_id for s in ep.context_spans}:
                    session.context = augmented.context
                    session.context_spans = augmented.context_spans
                    ep = newer
                    spans = [*ep.context_spans, *ep.spans]
                    if on_episode is not None:
                        on_episode(session, ep)
                    try:
                        stage2, raw2, finish, latency, length, none = _extract_call_once(
                            backend, cfg, session, format_episode(ep),
                            [{"role": z.role, "content": z.text} for z in spans], fast_fail, None)
                    except OperationBudgetExceeded:
                        failures.append("operation_budget_exhausted")
                    else:
                        calls += 1
                        text_len += length
                        if stage2 == "schema":
                            replaced_candidates += len(raw)
                            raw, data_none = raw2, none
                            raw_count += len(raw2)
        for item in raw:
            grounded, why = ground_atom(item, ep)
            if grounded is None:
                if why == "context_only":
                    context_only += 1
                else:
                    rejected += 1
                continue
            if item.get("action", "record") != "record" or grounded["assertion_type"] == "unresolved":
                held = {"quote": grounded["quote"], "reason": item.get("action", "defer"),
                        "session_id": session.session_id}
                if grounded.get("update_intent") is not None:
                    held["semantic_turn"] = grounded["turn_start"]
                pending.append(held)
                continue
            # Statements from distinct turns can support the same fact or
            # describe separate events. Collapse only repeated evidence here.
            anchors = tuple(sorted((r["source_id"], r["start"], r["end"], r["evidence_kind"])
                                   for r in grounded["source_refs"]))
            key = (grounded["subject"], grounded["scope"], grounded["predicate"],
                   grounded["object"], grounded["kind"], grounded["assertion_type"], grounded["date"], anchors,
                   grounded["condition"], grounded.get("update_intent"),
                   grounded.get("previous_value"), grounded.get("previous_source_id"))
            if key in seen:
                repeated_candidates += 1
                continue
            seen.add(key)
            atoms.append(grounded)
        if prior_states and not history_used and not review_calls:
            reviewed, retained, extra_calls = review_updates(backend, cfg, session, ep, atoms[atom_start:],
                                                             prior_states, on_episode, fast_fail)
            calls += extra_calls
            review_calls += extra_calls
            retained_slots.update(retained)
            if reviewed:
                # Replace only overlapping positive profile facts. Preserve independent
                # events, other speakers, and conditional/negative facts from extraction.
                slots = {(a["turn_start"], a["subject"], a["scope"], a["predicate"]) for a in reviewed}
                before = len(atoms)
                atoms[atom_start:] = [a for a in atoms[atom_start:]
                                     if a["assertion_type"] != "fact" or a["condition"] or
                                     (a["turn_start"], a["subject"], a["scope"],
                                      canonical_predicate(a["predicate"])) not in slots]
                review_replacements += before - len(atoms)
                review_additions += len(reviewed)
                atoms.extend(reviewed)
        if stage != "schema":
            failures.append(stage)
    if failures:
        reason = "partial" if atoms or pending else failures[0]
    elif atoms:
        reason = "ok"
    elif pending:
        reason = "deferred"
    elif raw_count and rejected:
        reason = "filtered_empty" if all(not a.get("object") for a in raw) else "ungrounded"
    else:
        reason = "valid_empty"
    detail = {"schema": schema_used, "raw_count": raw_count, "kept_count": len(atoms),
              "finish_reason": finish, "retried": retried, "text_len": text_len,
              "data_none": data_none, "episodes": len(episodes), "model_calls": calls,
              "rejected_atoms": rejected, "pending": len(pending),
              "context_only_atoms": context_only, "repeated_candidates": repeated_candidates,
              "replaced_on_lookup": replaced_candidates, "replaced_on_review": review_replacements,
              "added_on_review": review_additions,
              "failed_episodes": len(failures), "history_lookup": history_used,
              "update_review_calls": review_calls,
              "budget_exhausted": "operation_budget_exhausted" in failures,
              "source_chars": sum(len(t.content) for t in session.turns),
              "pipeline_version": PIPELINE_VERSION}
    return ExtractionResult(atoms, reason, detail, retried, pending, retained_slots)


_META_DDL = "CREATE TABLE IF NOT EXISTS atom_meta(id TEXT PRIMARY KEY, importance REAL, access_count INTEGER DEFAULT 0)"


def _order_semantic_atoms(atoms: list[dict]) -> list[dict]:
    """One unresolved conflict in a turn cannot establish an arbitrary first current value."""
    ordered = sorted(atoms, key=lambda atom: atom.get("turn_start", 0))
    groups: dict[tuple, list[int]] = {}
    for i, atom in enumerate(ordered):
        predicate = canonical_predicate(atom["predicate"])
        if (atom.get("update_intent") is None or atom.get("assertion_type", "fact") != "fact"
                or atom.get("condition") or predicate not in UPDATE_PREDICATES):
            continue
        key = (atom.get("turn_start", 0), atom.get("subject", "user"),
               atom.get("scope", "personal"), predicate, atom.get("date", ""))
        groups.setdefault(key, []).append(i)
    ignored = set()
    for positions in groups.values():
        def identity(i):
            atom = ordered[i]
            return fact_value_identity(atom["predicate"], atom["object"])

        values = {identity(i) for i in positions}
        if len(values) < 2:
            continue
        decided_values = {identity(i) for i in positions
                          if ordered[i].get("intent_grounded")
                          and ordered[i]["update_intent"] in ("change", "correction", "confirmation")}
        for i in positions:
            if len(decided_values) != 1:
                ordered[i] = {**ordered[i], "update_intent": "uncertain"}
            elif identity(i) not in decided_values:
                ignored.add(i)
    return [atom for i, atom in enumerate(ordered) if i not in ignored]

# Bug3②：同义谓词归一与同事实判定下沉到 lmem.memory.schema（墓碑/冲突失效
# 共用同一口径）；此处保留旧名别名，避免既有调用方/探针漂移。
_same_fact = same_fact


def atom_text(a: dict) -> str:
    q = f' — "{a["quote"]}"' if a["quote"] else ""
    qualifiers = []
    if a.get("subject", "user") != "user":
        qualifiers.append("subject=" + a["subject"])
    if a.get("scope", "personal") != "personal":
        qualifiers.append("scope=" + a["scope"])
    if a.get("assertion_type", "fact") != "fact":
        qualifiers.append("status=" + a["assertion_type"])
    if a.get("condition"):
        qualifiers.append("condition=" + a["condition"])
    if a.get("date"):
        qualifiers.append("time=" + a["date"])
    elif "time_precision" in a:
        qualifiers.append("time=unknown")
    qualifier = " [" + "; ".join(qualifiers) + "]" if qualifiers else ""
    return f"{a['predicate']}: {a['object']}{qualifier}{q}"


def _fact_start(atom: dict, session: Session) -> str:
    value = atom.get("date") or ""
    if len(value) == 10 and atom.get("assertion_type", "fact") == "fact":
        return normalize_day(value) or session.date
    return session.date


def atom_to_card(a: dict, session: Session) -> MemoryCard:
    """Map a grounded atom to the one persistent card representation."""
    return MemoryCard(
        kind="profile" if a["kind"] == "profile" else "atom",
        content=atom_text(a), subject=a.get("subject", "user"),
        predicate=a["predicate"], value=a["object"],
        # Knowledge availability uses observation time when event time is
        # coarse/unknown. The exact event precision remains separate.
        valid_from=_fact_start(a, session),
        observed_at=session.date, scope=a.get("scope", "personal"),
        assertion_type=a.get("assertion_type", "fact"),
        time_precision=a.get("time_precision", "unknown"), event_time=a.get("date", ""),
        condition=a.get("condition", ""),
        turn_start=a.get("turn_start", 0), turn_end=a.get("turn_end", 0),
        session_id=session.session_id, confidence=0.9,
    )


def supersede_conflicts(store: MemoryStore, new_cards: list[MemoryCard],
                        date: str, *, enabled: bool = True, indexed: bool = False) -> list[str]:
    """Invalidate conflicting single-value facts already landed in the store.

    Subject, scope, assertion and condition are part of the identity. Plural
    preferences/events and unresolved claims do not replace facts.
    """
    if not enabled:
        return []
    new_ids = {card.id for card in new_cards}
    superseded: list[str] = []
    for card in new_cards:
        canon = canonical_predicate(card.predicate)
        if (card.assertion_type != "fact" or card.condition or not card.value
                or canon not in UPDATE_PREDICATES):
            continue
        landed = store.get(card.id)
        if landed is None or landed.forget_request_id is not None:
            continue
        effective_on = normalize_day(card.valid_from) or date
        later = []
        options = store.fact_slot(card.subject, card.scope, canon) if indexed else store.all_cards()
        for old in options:
            if (old.id in new_ids or old.subject != card.subject
                    or old.scope != card.scope or old.assertion_type != "fact"
                    or old.condition or not old.value
                    or canonical_predicate(old.predicate) != canon):
                continue
            if old.forget_request_id is not None:
                continue
            if old.valid_from and old.valid_from > effective_on and old.active_at(old.valid_from):
                later.append(old)
                continue
            if same_fact(old.predicate, old.value, card.predicate, card.value):
                continue
            if old.active_at(effective_on):
                store.supersede(old.id, card.id, effective_on)
                superseded.append(old.id)
        if later:
            successor = min(later, key=lambda old: (old.valid_from, old.id))
            store.supersede(card.id, successor.id, successor.valid_from)
            superseded.append(card.id)
    return superseded


@dataclass
class AtomApplyStats:
    """一次 apply_atoms_with_stats 的落库计量（design §3.7）。

    不设 rule/note_cards_updated：add_card 的 upsert 主键是 id，新建卡的 id
    是 uuid4，"同 fact_key upsert" 不成立；updated 只可能是同 id 重写。
    """
    atoms_added: int = 0
    atoms_deduped: int = 0
    atoms_skipped_tombstone: int = 0
    atoms_skipped_source_copy: int = 0
    atoms_held_for_review: int = 0
    atoms_withdrawn: int = 0
    rule_cards_added: int = 0
    rule_cards_deduped: int = 0
    rule_cards_skipped_tombstone: int = 0
    note_cards_added: int = 0
    note_cards_deduped: int = 0
    note_cards_skipped_tombstone: int = 0
    superseded: int = 0
    superseded_ids: list[str] = field(default_factory=list)
    corrected_ids: list[str] = field(default_factory=list)
    updates_pending: int = 0
    cards_evicted: int = 0

    @property
    def atoms_accounted(self) -> int:
        return (self.atoms_added + self.atoms_deduped + self.atoms_skipped_tombstone +
                self.atoms_skipped_source_copy + self.atoms_held_for_review + self.atoms_withdrawn)

    def as_dict(self) -> dict:
        return {**asdict(self), "atoms_accounted": self.atoms_accounted}


class AtomStore:
    """MemoryStore 之上的原子语义层：去重、冲突失效、遗忘、双层应用。"""

    CAPACITY = 400  # 单用户原子容量上限（遗忘策略触发条件）

    def __init__(self, store: MemoryStore, *, supersede_on_conflict: bool = True,
                 capacity: int | None | object = _DEFAULT_CAPACITY,
                 guard_updates: bool = False, derived_only: bool = False) -> None:
        self.store = store
        self.supersede_on_conflict = supersede_on_conflict
        self.guard_updates = guard_updates
        if capacity is not _DEFAULT_CAPACITY and capacity is not None:
            if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 1:
                raise ValueError("capacity must be a positive integer or None")
        self._capacity_override = capacity
        def initialize_meta():
            store.conn.execute(_META_DDL)
            store.conn.commit()
        store.run_write(initialize_meta)
        self.sources = SourceRepository(store, derived_only=derived_only)
        self.derived_only = derived_only

    def _find_duplicate(self, a: dict, session: Session, *, indexed: bool = False) -> MemoryCard | None:
        """在同一作用域的有效卡中匹配规范谓词及完整事实值。"""
        day = session.date
        if canonical_predicate(a["predicate"]) in UPDATE_PREDICATES:
            day = _fact_start(a, session)
        options = (self.store.active_slot(a.get("subject", "user"), a.get("scope", "personal"),
                                          canonical_predicate(a["predicate"]), day)
                   if indexed and a.get("assertion_type", "fact") == "fact" and not a.get("condition")
                   and canonical_predicate(a["predicate"]) in UPDATE_PREDICATES
                   else self.store.active_at(day))
        for old in options:
            if (old.forgotten or old.subject != a.get("subject", "user") or old.scope != a.get("scope", "personal")
                    or old.assertion_type != a.get("assertion_type", "fact")
                    or old.condition != a.get("condition", "")):
                continue
            if a.get("kind") == "event" and old.event_time != a.get("date", ""):
                continue
            if a.get("kind") == "event" and len(old.event_time) != 10:
                if (old.session_id != session.session_id or old.turn_start != a.get("turn_start", 0)
                        or old.turn_end != a.get("turn_end", 0)):
                    continue
            if old.predicate and _same_fact(old.predicate, old.value,
                                            a["predicate"], a["object"]):
                return old
        return None

    def add_atom_with_status(self, a: dict, session: Session, *,
                             corrections: tuple[MemoryCard, ...] = (),
                             indexed: bool = False) -> dict:
        if self.derived_only and SourceCopyGuard(session).matches(a):
            return {"status": "skipped_source_copy", "card_id": None}
        return self._add_checked_atom(a, session, corrections=corrections, indexed=indexed)

    def _add_checked_atom(self, a: dict, session: Session, *,
                          corrections: tuple[MemoryCard, ...], indexed: bool) -> dict:
        """写入单个原子并返回三态（design §3.7）：
        {"status": "landed|deduped|skipped_tombstone", "card_id": ...}。

        去重命中 → deduped（抬重要度，不新增卡）；墓碑拒绝 → skipped_tombstone
        （不写 atom_meta、不 supersede）；否则 landed。

        Bug3① 修复：check-then-insert 不再跨进程裸奔——快路径未命中后，
        在 store.write_txn（BEGIN IMMEDIATE 持写锁）内**复查**；并发写入方
        已落同一事实时保留其来源和有效期，抬重要度并返回 deduped。
        """
        hit = self._find_duplicate(a, session, indexed=indexed)
        if hit is not None:
            self.store.adjust_atom_importance(hit.id, 0.05)
            self.sources.record_evidence(hit.id, a.get("source_refs", []))
            return {"status": "deduped", "card_id": hit.id}
        card = atom_to_card(a, session)
        if self.derived_only:
            card.content = atom_text({**a, "quote": ""})
        if corrections:
            self._inherit_corrected_interval(card, corrections)

        def _land() -> dict:
            dup = self._find_duplicate(a, session, indexed=indexed)
            if dup is not None:
                self.store.adjust_atom_importance(dup.id, 0.05)
                return {"status": "deduped", "card_id": dup.id}
            status = self.store.add_card(card)
            if status == "skipped_tombstone":
                return {"status": "skipped_tombstone", "card_id": None}
            self.store.upsert_atom_meta(card.id, a["importance"])
            # 冲突失效（评审）：按规范谓词比较——lives_in/Beijing 之后
            # located_in/Shanghai 必须让旧住址失效（此前精确比较漏判，
            # CURRENT 视图同时存在两张有效居住地卡）。
            superseded = supersede_conflicts(self.store, [card], session.date,
                                             enabled=self.supersede_on_conflict and not corrections,
                                             indexed=indexed)
            return {"status": "landed", "card_id": card.id,
                    "superseded": len(superseded), "superseded_ids": superseded}

        out = self.store.write_txn(_land)
        if out.get("card_id"):
            self.sources.record_evidence(out["card_id"], a.get("source_refs", []))
        out["cards_evicted"] = self._enforce_capacity(session.date)
        return out

    @staticmethod
    def _inherit_corrected_interval(card: MemoryCard, originals: tuple[MemoryCard, ...]) -> None:
        source = min(originals, key=lambda old: (old.valid_from, old.id))
        card.valid_from = source.valid_from
        card.valid_to = source.valid_to

    def _semantic_previous_value(self, atom: dict, session: Session,
                                 known: tuple[MemoryCard, ...]) -> str:
        previous = atom.get("previous_value", "")
        named_in_update = bool(previous and _literal_value(previous, atom["intent_quote"]))
        if named_in_update and any(fact_tokens(old.value) == fact_tokens(previous) for old in known):
            return previous
        earlier = [ref for ref in atom.get("source_refs", ())
                   if ref["role"] == "user" and ref["evidence_kind"] == "supporting"
                   and ref["session_id"] != session.session_id
                   and (not atom.get("previous_source_id") or ref["source_id"] == atom["previous_source_id"])]
        if not earlier:
            return previous if named_in_update else ""
        linked = set()
        for ref in earlier:
            if previous and not _literal_value(previous, ref["quote"]):
                continue
            rows = self.store.conn.execute(
                "SELECT e.card_id FROM memory_evidence e JOIN source_spans s ON s.source_id=e.source_id"
                " JOIN source_spans cited ON cited.message_id=s.message_id"
                " WHERE cited.source_id=? AND e.quote_start<? AND e.quote_end>?",
                (ref["source_id"], ref["end"], ref["start"]))
            linked.update(row[0] for row in rows)
        values = {fact_tokens(old.value): old.value for old in known if old.id in linked
                  and (atom.get("previous_source_id") or not previous
                       or fact_tokens(old.value) == fact_tokens(previous))}
        return next(iter(values.values())) if len(values) == 1 else (previous if named_in_update else "")

    def _review_update(self, card: MemoryCard, session: Session, quote: str, *,
                       atom: dict | None = None, indexed: bool = False, retain_current: bool = False):
        """Return the write decision, intended corrections and confirmations for one claim."""
        canon = canonical_predicate(card.predicate)
        if (card.assertion_type != "fact" or card.condition or not card.value
                or canon not in UPDATE_PREDICATES
                or not 0 <= card.turn_start < len(session.turns)
                or session.turns[card.turn_start].role != "user"):
            return "record", (), [], ""
        previous = ""
        if atom is not None:
            intent = atom["update_intent"]
            if intent in ("change", "correction", "confirmation") and not atom.get("intent_grounded"):
                intent = "uncertain"
        else:
            turn = session.turns[card.turn_start].content
            intent = update_intent(turn, quote)
            target, previous = residence_in(turn) if canon == "lives_in" else (None, correction_reference(turn))
            if target and target.ambiguous:
                intent = "uncertain"
            if target and intent != "uncertain" and not same_fact(canon, target.value, canon, card.value):
                return "withdrawn", (), [], ""
        known = (tuple(self.store.active_slot(card.subject, card.scope, canon, session.date)) if indexed else
                 tuple(old for old in self.store.active_at(session.date)
                       if old.subject == card.subject and old.scope == card.scope
                       and old.assertion_type == "fact" and not old.condition and old.value
                       and canonical_predicate(old.predicate) == canon))
        if atom is not None and intent == "correction":
            previous = self._semantic_previous_value(atom, session, known)

        def conflicts(value: str) -> tuple[MemoryCard, ...]:
            return tuple(old for old in known if not same_fact(canon, old.value, canon, value))

        def pending_key(value: str, incumbents: tuple[MemoryCard, ...]) -> str:
            return json.dumps([card.subject, card.scope, canon, fact_tokens(value),
                               sorted({fact_tokens(old.value) for old in incumbents})], ensure_ascii=False)

        prior = conflicts(card.value)
        key = pending_key(card.value, prior)
        if (atom is not None and intent == "correction"
                and not _literal_value(card.value, session.turns[card.turn_start].content)):
            return "pending", (), [], key
        if retain_current and (prior or not known):
            return "pending", (), [], key
        if atom is not None and atom.get("reviewed_incumbent"):
            expected = tuple(atom["reviewed_incumbent"])
            if (expected not in {(old.id, old.value) for old in known}
                    or any(fact_tokens(old.value) != fact_tokens(expected[1]) for old in known)):
                return "pending", (), [], key
            visible = self.sources.lookup("", session, card_ids=[expected[0]])
            if tuple(atom["reviewed_source"]) not in {
                    (span.message_id, span.focus_start, span.focus_end) for span in visible}:
                return "pending", (), [], key
        if intent == "uncertain":
            return "pending", (), [], key
        if intent == "correction" and previous:
            originals = tuple(old for old in prior if fact_tokens(old.value) == fact_tokens(previous))
            if len(originals) == len(prior):
                withdrawn = self.sources.pending_update_ids(
                    session, pending_key(previous, conflicts(previous)))
                return "record", originals, [(item, "rejected") for item in withdrawn], ""
        if intent == "confirmation":
            confirmations = self.sources.pending_update_ids(session, key)
            if confirmations:
                return "record", (), [(item, "resolved") for item in confirmations], ""
        if not prior or (intent == "change" and (atom is None or len({fact_tokens(o.value) for o in prior}) == 1)):
            return "record", (), [], ""
        return "pending", (), [], key

    def _finish_update(self, result: dict, stats: AtomApplyStats,
                       corrections: tuple[MemoryCard, ...], pending_decisions: list[tuple[str, str]]) -> None:
        card_id = result.get("card_id")
        if not card_id:
            return
        for old in corrections:
            if self.store.correct(old.id, card_id):
                stats.corrected_ids.append(old.id)
        self.sources.finish_updates(pending_decisions)

    def add_atom(self, a: dict, session: Session) -> str | None:
        """旧 API 薄包装：写入单个原子 → 落库返回 card id，否则 None。

        design §2.3 add_card 三态消费：skipped_tombstone 不写 atom_meta、
        不执行 supersede、不计 added（无幽灵 atom_meta）。
        """
        r = self.add_atom_with_status(a, session)
        return r["card_id"] if r["status"] == "landed" else None

    # -------- Forget：容量 × (重要度主导 + 时效/访问加性修正) --------
    def _enforce_capacity(self, today: str) -> int:
        """容量淘汰（既有物理删除兜底路径，非 forget 链路）。

        design §3.2/§6.6：访问项直接读 cards.access_count（REQ-1 管道），
        排除 forgotten（可恢复的遗忘卡永不参与容量 DELETE）。
        """
        from lmem.memory.timebase import days_between
        cards = [c for c in self.store.all_cards()
                 if c.forget_request_id is None]
        limit = self.CAPACITY if self._capacity_override is _DEFAULT_CAPACITY else self._capacity_override
        if limit is None:
            return 0
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("capacity must be a positive integer or None")
        if len(cards) <= limit:
            return 0
        meta = {r[0]: r[1] for r in
                self.store.conn.execute("SELECT id, importance FROM atom_meta")}

        def evict_score(c: MemoryCard) -> float:
            imp = meta.get(c.id, 0.5)
            acc = c.access_count
            days = days_between(c.observed_at, today)
            days = 0 if days is None else max(0, days)
            recency = math.exp(-days / 180.0)
            access = min(1.0, math.log1p(acc) / math.log1p(10))
            # 加性混合：重要度始终占主导（乘法形式在 acc=0 时会坍缩为 0）
            return imp * (0.7 * recency + 0.3 * access)

        ranked = sorted(cards, key=evict_score)
        doomed = ranked[: len(cards) - limit]

        def _purge() -> int:
            removed = 0
            for c in doomed:
                removed += self.store.conn.execute("DELETE FROM cards WHERE id=?", (c.id,)).rowcount
                self.store.conn.execute("DELETE FROM atom_meta WHERE id=?", (c.id,))
                self.store.conn.execute("DELETE FROM memory_evidence WHERE card_id=?", (c.id,))
            self.store.commit_write()
            return removed
        evicted = self.store.run_write(_purge)   # Bug1：串行 + 锁竞争有界重试
        self.store._dirty = True
        return evicted

    def ingest_session(self, backend, model_cfg: ModelConfig, session: Session,
                       use_llm: bool = True) -> dict:
        """单会话抽取与应用；先保存原文，失败保留已有记忆，重试依赖去重。"""
        if session.conversation_id:
            session = replace(session, context_spans=self.sources.context_for(session))
        episodes = contextual_episodes(session)
        self.sources.capture(session, episodes)
        self.store.add_session(session.session_id, session.date, len(session.turns))
        result = extract_atoms_with_status(backend, model_cfg, session,
                    context_lookup=self.sources.lookup,
                    on_episode=self.sources.capture_episode, episodes=episodes) if use_llm else None
        added = self.apply_atoms_with_stats(session, result.atoms if result else [],
                                            sources_captured=True).atoms_added
        if result:
            self.sources.defer(session, result.pending)
            self.sources.finish(session, result.reason)
        return {"atoms": added}

    def apply_atoms_with_stats(self, session: Session,
                               atom_dicts: list[dict], *, sources_captured: bool = False,
                               deferred_inputs: list[dict] | None = None,
                               retained_slots: set[tuple] | None = None,
                               semantic_updates: bool = False) -> "AtomApplyStats":
        """按会话时序应用抽取结果并返回精确计量（design §3.7，唯一写入口）。

        语义原子 → 情景保底句 → 助手笔记 → 容量淘汰。
        计数只来自本方法：atoms_added 只计 landed；rule/note_cards_added 只计
        add_card 返回 "inserted"（upsert 主键是 id，新建卡 id 为 uuid4，
        「同 fact_key updated」不成立——不设 updated 伪计数）；
        skipped_tombstone 单独计数。规则层全程只写这一次。
        """
        if self.guard_updates:
            return self.store.write_txn(lambda: self._apply_atoms(
                session, atom_dicts, sources_captured=sources_captured, deferred_inputs=deferred_inputs,
                semantic_updates=semantic_updates, retained_slots=retained_slots))
        return self._apply_atoms(
            session, atom_dicts, sources_captured=sources_captured, deferred_inputs=deferred_inputs,
            semantic_updates=False)

    def _apply_atoms(self, session: Session, atom_dicts: list[dict], *,
                     sources_captured: bool, deferred_inputs: list[dict] | None,
                     semantic_updates: bool, retained_slots: set[tuple] | None = None) -> AtomApplyStats:
        if not sources_captured:
            self.sources.capture(session, contextual_episodes(session), record_attempts=False)
        stats = AtomApplyStats()
        held: dict[str, dict] = {}
        blocked_turns: set[int] = set()
        semantic_turns: set[int] = set()
        if semantic_updates:
            semantic_turns.update(item["semantic_turn"] for item in deferred_inputs or ()
                                  if item.get("semantic_turn") is not None)

        def review(card: MemoryCard, quote: str, atom: dict | None = None):
            slot = (card.turn_start, card.subject, card.scope, canonical_predicate(card.predicate))
            decision, corrections, confirmations, key = self._review_update(
                card, session, quote, atom=atom, indexed=semantic_updates,
                retain_current=bool(retained_slots and slot in retained_slots))
            if decision != "record":
                blocked_turns.add(card.turn_start)
            if decision == "pending" and key not in held:
                held[key] = {"quote": quote or session.turns[card.turn_start].content,
                             "reason": "unconfirmed_update", "update_key": key}
            return decision, corrections, confirmations

        if self.derived_only and atom_dicts:
            guard = SourceCopyGuard(session)
            admissible = [a for a in atom_dicts if not guard.matches(a)]
            stats.atoms_skipped_source_copy = len(atom_dicts) - len(admissible)
            atom_dicts = admissible
        ordered = _order_semantic_atoms(atom_dicts) if semantic_updates else atom_dicts
        stats.atoms_withdrawn = len(atom_dicts) - len(ordered)
        for a in ordered:
            corrections, confirmations = (), []
            if self.guard_updates:
                candidate = atom_to_card(a, session)
                typed = None
                if (semantic_updates and a.get("update_intent") is not None
                        and canonical_predicate(a["predicate"]) in UPDATE_PREDICATES
                        and 0 <= candidate.turn_start < len(session.turns)
                        and session.turns[candidate.turn_start].role == "user"
                        and candidate.assertion_type != "assistant_statement"):
                    typed = a
                    semantic_turns.add(candidate.turn_start)
                decision, corrections, confirmations = review(candidate, a.get("quote", ""), typed)
                if decision != "record":
                    if decision == "pending":
                        stats.atoms_held_for_review += 1
                    else:
                        stats.atoms_withdrawn += 1
                    continue
            r = self._add_checked_atom(a, session, corrections=corrections, indexed=semantic_updates)
            self._finish_update(r, stats, corrections, confirmations)
            stats.superseded += r.get("superseded", 0)
            stats.superseded_ids.extend(r.get("superseded_ids", []))
            stats.cards_evicted += r.get("cards_evicted", 0)
            if r["status"] == "landed":
                stats.atoms_added += 1
            elif r["status"] == "deduped":
                stats.atoms_deduped += 1
            else:
                stats.atoms_skipped_tombstone += 1
        # 情景层：V1 规则信息句 + 助手笔记。
        # 修复：情景层 profile 卡同样参与冲突失效（此前仅原子层有——旧住址等
        # 情景卡永远 active 干扰当前态问答，mock/降级路径尤甚）
        for card in (() if self.derived_only else extract_cards_rules(session, skip_turns=semantic_turns)):
            if card.kind == "note":
                continue  # 助手内容统一走 _assistant_notes 切块
            corrections, confirmations = (), []
            if self.guard_updates:
                turn = session.turns[card.turn_start].content
                residence, _ = residence_in(card.content)
                intent = update_intent(turn, residence.quote if residence else card.content)
                if residence and (card.predicate in ("lives_in", "other") or intent == "correction"):
                    card.predicate = "lives_in"
                    card.kind = "profile"
                    card.value = residence.value
                    card.valid_from = residence.effective_on or card.valid_from
                    if intent in ("correction", "confirmation"):
                        card.content = f"lives_in: {residence.value} — {residence.quote}"
                    decision, corrections, confirmations = review(card, residence.quote)
                    if decision != "record":
                        continue
                    if corrections:
                        self._inherit_corrected_interval(card, corrections)
                else:
                    if card.turn_start in blocked_turns or intent == "correction":
                        continue
                    if any(item.get("quote") and item["quote"] in turn for item in deferred_inputs or ()):
                        continue
                    decision, corrections, confirmations = review(card, card.content)
                    if decision != "record":
                        continue
            rule_superseded: list[str] = []
            rule_card_id: list[str] = []

            def _rule_once(card=card) -> str:
                """事务内复查→插入（评审：规则卡同样不得跨进程 check-then-insert）。"""
                rule_superseded.clear()  # Count only the successful transaction attempt.
                duplicate = _active_rule_content_dup(self.store, card, session.date)
                if duplicate is not None:
                    rule_card_id[:] = [duplicate.id]
                    return "deduped"      # 同内容规则卡（不同 batch/通道）只落一张
                fact_dup = _active_rule_fact_dup(self.store, card, session.date)
                if fact_dup is not None:
                    # 评审②：同事实换句表述不新增卡，但必须合并未覆盖的句子——
                    # 整句丢弃会连带丢掉同一 turn 的其它事实（如 "Mochi"）。
                    _merge_rule_content(self.store, fact_dup, card.content)
                    rule_card_id[:] = [fact_dup.id]
                    return "deduped"
                status = self.store.add_card(card)
                if status == "skipped_tombstone":
                    return "skipped_tombstone"
                rule_card_id[:] = [card.id]
                self.store.upsert_atom_meta(card.id, 0.5)
                # 冲突失效（评审）：与原子层同口径——规范谓词 + same_fact。
                # 同一事实已被 _active_rule_dup 拦下；此处只失效"同谓词不同值"
                # （换句表述的 name/lives_in 不再各留一张）。
                superseded = supersede_conflicts(self.store, [card], session.date,
                                                 enabled=self.supersede_on_conflict and not corrections,
                                                 indexed=semantic_updates)
                rule_superseded.extend(superseded)
                return status

            status = self.store.write_txn(_rule_once)
            stats.superseded += len(rule_superseded)
            stats.superseded_ids.extend(rule_superseded)
            if status == "skipped_tombstone":
                stats.rule_cards_skipped_tombstone += 1
                continue
            if status == "inserted":
                stats.rule_cards_added += 1
            elif status == "deduped":
                stats.rule_cards_deduped += 1
            if rule_card_id:
                self._finish_update({"card_id": rule_card_id[0]}, stats, corrections, confirmations)
        for ti, turn in enumerate(() if self.derived_only else session.turns):
            if turn.role != "assistant":
                continue
            for chunk in _assistant_notes(turn.content):
                card = MemoryCard(kind="note", content=chunk, subject="assistant",
                                  assertion_type="assistant_statement",
                                  predicate="", value="", valid_from=session.date,
                                  observed_at=session.date, session_id=session.session_id,
                                  turn_start=ti, turn_end=ti, confidence=0.8)

                def _note_once(card=card) -> str:
                    """事务内复查→插入（评审：note 去重同样受 BEGIN IMMEDIATE 保护）。"""
                    if _active_note_dup(self.store, card.content,
                                        session.date) is not None:
                        return "deduped"
                    status = self.store.add_card(card)
                    if status == "skipped_tombstone":
                        return "skipped_tombstone"
                    self.store.upsert_atom_meta(card.id, 0.3)
                    return status

                status = self.store.write_txn(_note_once)
                if status == "skipped_tombstone":
                    stats.note_cards_skipped_tombstone += 1
                    continue
                if status == "inserted":
                    stats.note_cards_added += 1
                elif status == "deduped":
                    stats.note_cards_deduped += 1
        # D16：容量遗忘统一出口——规则情景层/助手笔记也参与淘汰（原先仅原子层）
        stats.cards_evicted += self._enforce_capacity(session.date)
        if held:
            self.sources.defer(session, list(held.values()))
        stats.updates_pending = len(held)
        return stats

    def apply_atoms(self, session: Session, atom_dicts: list[dict]) -> int:
        """旧 API 薄包装：→ atoms_added（兼容 AtomStore.ingest_session 等调用）。"""
        return self.apply_atoms_with_stats(session, atom_dicts).atoms_added


_NOTE_MAX_WORDS = 45


def _active_note_dup(store: MemoryStore, content: str, date: str) -> MemoryCard | None:
    """当前有效卡中是否已有同内容助手笔记（token 归一比较，Bug3③）。

    note 卡的 upsert 主键是 uuid4 id，同 fact_key upsert 不成立——去重必须
    显式查内容（规则层 profile 卡有冲突失效兜底，笔记此前完全无内容去重）。
    """
    key = fact_value_identity("", content)
    if not key:
        return None
    for old in store.active_at(date):
        if not old.forgotten and old.kind == "note" and fact_value_identity("", old.content) == key:
            return old
    return None


# 原子卡 content 固定为 "predicate: object — \"quote\""（atom_text 生成）；
# 规则情景卡是自然语句。据此区分层源：同事实去重只在规则卡之间做，
# 不吞掉内容更丰富的原子卡（否则 "corgi" 等原句词会从库里消失）。
_ATOM_CONTENT_RE = re.compile(r"^[a-z][a-z0-9_]{0,39}: ")


def _is_atom_card(c: MemoryCard) -> bool:
    return bool(c.predicate) and bool(_ATOM_CONTENT_RE.match((c.content or "").lstrip()))


def _active_rule_content_dup(store: MemoryStore, card: MemoryCard,
                             date: str) -> MemoryCard | None:
    """同 kind 且内容 token 完全相同的有效卡（同一对话换 batch/通道重复入库）。"""
    key = fact_value_identity("", card.content)
    if not key:
        return None
    for old in store.active_at(date):
        if (not old.forgotten and old.kind == card.kind and old.subject == card.subject and old.scope == card.scope
                and old.assertion_type == card.assertion_type and old.condition == card.condition
                and fact_value_identity("", old.content) == key):
            return old
    return None


def _active_rule_fact_dup(store: MemoryStore, card: MemoryCard,
                          date: str) -> MemoryCard | None:
    """同事实的规则 profile 卡（规范谓词 + same_fact，Bug3③ 评审修复）。

    只在规则卡之间比较：不吞原子卡（其 content 为 "pred: value — quote"，
    不代表整句，合并会丢失原句词汇）。
    """
    if not (card.kind == "profile" and card.value):
        return None
    canon = canonical_predicate(card.predicate)
    for old in store.active_at(date):
        if (old.forgotten or old.kind != card.kind or not old.value or _is_atom_card(old)
                or old.subject != card.subject or old.scope != card.scope
                or old.assertion_type != card.assertion_type or old.condition != card.condition):
            continue
        if canonical_predicate(old.predicate) == canon \
                and same_fact(old.predicate, old.value,
                              card.predicate, card.value):
            return old
    return None


def _merge_unique_sentences(existing: str, incoming: str) -> str:
    """把 incoming 中「尚未被现有内容覆盖」的句子并入 existing（评审②）。

    同事实换句表述只落一张卡是正确的，但整句丢弃会连带丢掉同一 turn 的
    其它事实（"… I like tea and my cat is called Mochi." 的 Mochi）。
    """
    base = (existing or "").strip()
    incoming = (incoming or "").strip()
    if not base:
        return incoming
    if not incoming:
        return base
    seen = {fact_value_identity("", sentence) for sentence in _sentences(base)}
    kept: list[str] = []
    for sentence in _sentences(incoming):
        identity = fact_value_identity("", sentence)
        if not identity or identity in seen:
            continue
        kept.append(sentence.strip())
        seen.add(identity)
    return (base + " " + " ".join(kept)).strip() if kept else base


def _merge_rule_content(store: MemoryStore, old: MemoryCard, incoming: str) -> None:
    """同事实规则卡合并内容：保留旧卡 id（upsert），只补未覆盖的句子。"""
    merged = _merge_unique_sentences(old.content, incoming)
    if merged == (old.content or ""):
        return
    store.add_card(replace(old, content=merged))


def _assistant_notes(content: str) -> list[str]:
    """Bound English and CJK notes without discarding accepted source content."""
    from systems.evidence import split_note
    return [chunk for chunk in split_note(content, max_words=_NOTE_MAX_WORDS) if chunk.strip()]


def dedupe_atoms(cards: list[MemoryCard], keep_atoms: bool) -> list[MemoryCard]:
    """原子引文去重：原文句已逐字覆盖的原子不再单独入提示词（防计数双算）。

    keep_atoms=True（时序/知识更新题）时保留全部原子——它们的日期/谓词结构是关键。
    """
    if keep_atoms:
        return cards
    facts = [c for c in cards if c.kind != "atom"]
    fact_text = " \n ".join(c.content.lower() for c in facts)
    out = list(facts)
    for c in cards:
        if c.kind != "atom":
            continue
        if (c.subject != "user" or c.scope != "personal" or c.assertion_type != "fact"
                or c.condition or c.event_time or c.turn_start != c.turn_end
                or "time=unknown" in c.content):
            out.append(c)
            continue
        m = re.search(r'—\s*"(.*)"\s*$', c.content, re.S)
        quote = (m.group(1) if m else c.value).lower().strip()
        if len(quote) >= 15 and quote in fact_text:
            continue  # 原子只是原文的复述 → 跳过
        out.append(c)
    return out


# ==========================================================================
# 三、抽取磁盘缓存（V3/V5/V6 共享，重跑零 LLM 成本）
# ==========================================================================

_ATOM_CACHE_DIR = data_root() / "atom_cache"
GROUP_EXTRACTION_VERSION = "source-context-sequential-v2"


def _group_cache_key(g: dict, model_cfg=None) -> str:
    config = {k: getattr(model_cfg, k, None) for k in
              ("name", "base_url", "temperature", "max_tokens", "thinking", "extra_body")}
    raw = json.dumps({"pipeline": PIPELINE_VERSION, "group_extraction": GROUP_EXTRACTION_VERSION,
        "grounding": grounding_protocol.GROUNDING_VERSION, "input": asdict(InputConfig()),
        "prompt": EXTRACT_SYSTEM, "schema": AtomOut.model_json_schema(), "model": config,
        "sessions": [[s.session_id, s.date, s.conversation_id,
                      [[t.role, t.content] for t in s.turns],
                      [[c.session_id, c.date, [[t.role, t.content] for t in c.turns]]
                       for c in s.context],
                      [asdict(span) for span in getattr(s, "context_spans", [])]]
                     for s in g["sessions"]]}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _load_cached_atoms(g: dict, model_cfg=None) -> list | None:
    path = _ATOM_CACHE_DIR / (_group_cache_key(g, model_cfg) + ".json")
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (isinstance(data, dict) and data.get("version") == GROUP_EXTRACTION_VERSION
                and isinstance(data.get("atoms"), list) and len(data["atoms"]) == len(g["sessions"])
                and all(isinstance(items, list) for items in data["atoms"])
                and len(data.get("contexts", [])) == len(g["sessions"])):
            from lmem.memory.input_pipeline import SourceSpan
            contexts = [[SourceSpan(**span) for span in spans] for spans in data["contexts"]]
            for session, spans in zip(g["sessions"], contexts):
                session.context_spans = spans
            return data["atoms"]
    except (json.JSONDecodeError, OSError, TypeError, ValueError):
        pass
    return None


def extract_group_with_sources(backend, extract_cfg, g: dict, *, atom_store=None,
                               fast_fail=False, retry_empty=False, on_result=None) -> list[ExtractionResult]:
    """Use the shared source/lookup/pending protocol in chronological order.

    Returned results retain caller ordering. The caller may supply a store for
    subsequent answering; otherwise the group's temporary index is closed here.
    Question wording and reference answers never enter extraction.
    """
    owned = atom_store is None
    db = MemoryStore(":memory:") if owned else atom_store.store
    writer = AtomStore(db, capacity=None) if owned else atom_store
    sessions = g["sessions"]
    results = [None] * len(sessions)
    try:
        for index, original in sorted(enumerate(sessions), key=lambda pair: (pair[1].date, pair[0])):
            session = replace(original, context=list(original.context), context_spans=list(original.context_spans))
            if session.conversation_id:
                session.context_spans = [*session.context_spans, *writer.sources.context_for(session)]
            episodes = contextual_episodes(session)
            writer.sources.capture(session, episodes, record_attempts=False)
            db.add_session(session.session_id, session.date, len(session.turns))
            try:
                result = extract_atoms_with_status(backend, extract_cfg, session,
                    fast_fail=fast_fail, retry_empty=retry_empty,
                    context_lookup=writer.sources.lookup,
                    on_episode=writer.sources.capture_episode, episodes=episodes)
            except BaseException:
                writer.sources.finish(session, "extract_exception")
                raise
            applied = writer.apply_atoms_with_stats(session, result.atoms, sources_captured=True)
            writer.sources.defer(session, result.pending)
            writer.sources.finish(session, result.reason)
            original.context_spans = list(session.context_spans)
            results[index] = result
            if on_result is not None:
                on_result(session, result, applied)
        return results
    finally:
        if owned:
            db.close()


def extract_group_cached(backend, extract_cfg, g: dict) -> list:
    """Only complete successful extractions are cached; old cache keys are isolated."""
    import os
    import tempfile
    # Explicit evaluation fallback: write no semantic atoms and let
    # AtomStore.apply_atoms_with_stats() create its rule/profile/note cards.
    # This makes pure local lexical benchmarks possible without an extraction
    # model while keeping the normal product path unchanged.
    if os.environ.get("LMEM_EVAL_SKIP_ATOM_EXTRACTION") == "1":
        return [[] for _ in g["sessions"]]
    extract_fast = replace(extract_cfg, thinking=False)
    # The key is fixed before internal retrieval augments the caller's contexts.
    key = _group_cache_key(g, extract_fast)
    cached = _load_cached_atoms(g, extract_fast)
    if cached is not None:
        return cached
    results = extract_group_with_sources(backend, extract_fast, g)
    extracted = [r.atoms for r in results]
    if all(r.reason in ("ok", "valid_empty", "empty_input") and not r.pending
           and not r.detail.get("failed_episodes") for r in results):
        _ATOM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = _ATOM_CACHE_DIR / (key + ".json")
        fd, tmp = tempfile.mkstemp(dir=_ATOM_CACHE_DIR, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump({"version": GROUP_EXTRACTION_VERSION, "atoms": extracted,
                    "session_ids": [session.session_id for session in g["sessions"]],
                    "contexts": [[asdict(span) for span in session.context_spans]
                                 for session in g["sessions"]]}, stream, ensure_ascii=False)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    return extracted


def invalidate_session_cache(session_id: str) -> int:
    """Remove matching readable managed eval caches; external copies are unaffected.

    Unreadable or malformed files cannot be attributed and are skipped. Once a
    matching file is identified, deletion errors propagate to the caller.
    """
    removed = 0
    if not _ATOM_CACHE_DIR.exists():
        return removed
    for path in _ATOM_CACHE_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            groups = data.get("atoms", []) if isinstance(data, dict) else data
            ids = data.get("session_ids", []) if isinstance(data, dict) else []
            matches = session_id in ids or any(
                ref.get("session_id") == session_id for group in groups if isinstance(group, list)
                for atom in group if isinstance(atom, dict) for ref in atom.get("source_refs", [])
                if isinstance(ref, dict))
        except (OSError, ValueError, TypeError):
            continue
        if matches:
            path.unlink()
            removed += 1
    return removed
