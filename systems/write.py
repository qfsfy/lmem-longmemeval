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
from pathlib import Path

from pydantic import BaseModel, Field

from lmem.config import ModelConfig
from lmem.memory.schema import MemoryCard, Session
from lmem.memory.store import MemoryStore

from systems.prompts import EXTRACT_SYSTEM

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
_PROFILE_PREDS = ("name", "lives_in", "job", "birthday", "likes")


def _sentences(text: str) -> list[str]:
    # 同时按行切（markdown 列表项），短碎片合并进前一块，避免结构性枚举被切碎
    raw = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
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
    m = IDENTITY_RE.search(sentence)
    if m:
        return "name", m.group(2).strip(), "profile"
    m = RESIDENCE_RE.search(sentence)
    if m:
        return "lives_in", m.group(1).strip(), "profile"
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
    n_words = len(sentence.split())
    if n_words < 3 and not NUM_RE.search(sentence):
        return False
    if NUM_RE.search(sentence) or PREF_RE.search(sentence) or EVENT_RE.search(sentence):
        return True
    if role == "user":
        return bool(FIRST_PERSON_RE.search(sentence)) and n_words >= 4
    return bool(ASSISTEE_RE.search(sentence)) and n_words >= 5


def extract_cards_rules(session: Session) -> list[MemoryCard]:
    """会话 → 记忆卡：按轮次聚合信息句，一轮最多一张卡（保留共现上下文）。"""
    cards: list[MemoryCard] = []
    for ti, turn in enumerate(session.turns):
        sents = [s for s in _sentences(turn.content) if _informative(s, turn.role)]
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
            cards.append(MemoryCard(
                kind="note" if turn.role == "assistant" else kind,
                content=content,
                subject="user",
                predicate=pred,
                value=value,
                valid_from=session.date,
                observed_at=session.date,
                session_id=session.session_id,
                turn_start=ti,
                turn_end=ti,
                confidence=0.9,
            ))
    return cards


def ingest_rules(store: MemoryStore, session: Session) -> dict:
    """规则写入 + 身份类冲突失效（保留历史版本，支持 as-of 查询）。"""
    cards = extract_cards_rules(session)
    superseded = 0
    for new in cards:
        if new.predicate in _PROFILE_PREDS:
            for old in store.active_at(session.date):
                if old.predicate == new.predicate and old.id != new.id:
                    if new.predicate in ("name", "lives_in") and old.value and new.value \
                            and old.value.lower() != new.value.lower():
                        store.supersede(old.id, new.id, session.date)
                        superseded += 1
    for c in cards:
        store.add_card(c)
    store.add_session(session.session_id, session.date, len(session.turns))
    return {"cards_added": len(cards), "superseded": superseded}


# ==========================================================================
# 二、语义原子层（V3+）
# ==========================================================================

class Atom(BaseModel):
    predicate: str = Field(description="normalized predicate, e.g. lives_in / traveled_to / bought / job / likes")
    object: str = Field(description="object or value of the fact, e.g. Japan / Austin / software engineer")
    kind: str = Field(description="profile | event | preference | opinion | other")
    date: str = Field(description="YYYY-MM-DD when the fact became/becomes true; empty if unknown")
    quote: str = Field(description="verbatim quote (<= 30 words) from the conversation supporting this fact")
    importance: float = Field(description="0-1: how important to remember long-term")


class AtomOut(BaseModel):
    atoms: list[Atom] = Field(default_factory=list)


def _lenient_atoms(text: str) -> list[dict] | None:
    """宽松解析：pydantic 严格校验失败时手工容错（类型强转、缺字段补默认）。"""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    raw = data.get("atoms", [])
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
            "object": str(obj).strip()[:120],
            "kind": a.get("kind", "other"),
            "date": str(a.get("date", "")).strip(),
            "quote": str(a.get("quote", "")).strip()[:300],
            "importance": max(0.0, min(1.0, imp)),
        })
    return out


def extract_atoms(backend, model_cfg: ModelConfig, session: Session) -> list[dict]:
    """单会话 → 原子 dict 列表（严格 Schema 优先，宽松解析兜底）。"""
    dialogue = "\n".join(f"[{t.role}] {t.content[:1500]}" for t in session.turns)
    comp = backend.complete(
        task="extract", model_cfg=model_cfg, system=EXTRACT_SYSTEM,
        user=f"Session date: {session.date}\n\nConversation:\n{dialogue}",
        schema=AtomOut, extra={"date": session.date},
    )
    atoms: list[dict] | None = None
    if comp.data is not None:
        atoms = [a.model_dump() for a in comp.data.atoms]
    else:
        atoms = _lenient_atoms(comp.text)  # 严格校验失败 → 宽松解析兜底
    if not atoms:
        return []
    out = []
    for a in atoms:
        date = a["date"].strip()
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", date):
            date = session.date if a.get("kind") == "event" else ""
        out.append({
            "predicate": a["predicate"],
            "object": a["object"],
            "kind": a["kind"] if a["kind"] in ("profile", "event", "preference", "opinion") else "other",
            "date": date,
            "quote": a["quote"],
            "importance": a["importance"],
        })
    return [a for a in out if a["object"]]


_META_DDL = "CREATE TABLE IF NOT EXISTS atom_meta(id TEXT PRIMARY KEY, importance REAL, access_count INTEGER DEFAULT 0)"
_CONFLICT_PREDS_RE = re.compile(r"^(lives_in|job|has_|follower|subscriber|weight|salary)", re.I)


def atom_text(a: dict) -> str:
    q = f' — "{a["quote"]}"' if a["quote"] else ""
    return f"{a['predicate']}: {a['object']}{q}"


class AtomStore:
    """MemoryStore 之上的原子语义层：去重、冲突失效、遗忘、双层应用。"""

    CAPACITY = 400  # 单用户原子容量上限（遗忘策略触发条件）

    def __init__(self, store: MemoryStore) -> None:
        self.store = store
        store.conn.execute(_META_DDL)

    def add_atom(self, a: dict, session: Session) -> str | None:
        """写入单个原子：去重（同谓词同值→抬重要度）→ 落库 → 状态类谓词冲突失效。"""
        for old in self.store.active_at(session.date):
            if old.predicate == a["predicate"] and old.value.lower() == a["object"].lower():
                self.store.conn.execute(
                    "UPDATE atom_meta SET importance=MIN(1.0, importance+0.05) WHERE id=?",
                    (old.id,))
                self.store.conn.commit()
                return None
        card = MemoryCard(
            kind="profile" if a["kind"] == "profile" else "atom",
            content=atom_text(a), subject="user",
            predicate=a["predicate"], value=a["object"],
            valid_from=a["date"] or session.date,
            observed_at=session.date,
            session_id=session.session_id, confidence=0.9,
        )
        self.store.add_card(card)
        self.store.conn.execute(
            "INSERT OR REPLACE INTO atom_meta VALUES (?,?,0)", (card.id, a["importance"]))
        self.store.conn.commit()
        if _CONFLICT_PREDS_RE.match(a["predicate"]) or a["predicate"] in ("lives_in", "job"):
            for old in self.store.active_at(session.date):
                if old.id == card.id or old.predicate != a["predicate"]:
                    continue
                if old.value.lower() != a["object"].lower():
                    self.store.supersede(old.id, card.id, session.date)
        self._enforce_capacity(session.date)
        return card.id

    # -------- Forget：容量 × (重要度主导 + 时效/访问加性修正) --------
    def _enforce_capacity(self, today: str) -> int:
        cards = self.store.all_cards()
        if len(cards) <= self.CAPACITY:
            return 0
        meta = {r[0]: (r[1], r[2]) for r in
                self.store.conn.execute("SELECT id, importance, access_count FROM atom_meta")}

        def evict_score(c: MemoryCard) -> float:
            imp, acc = meta.get(c.id, (0.5, 0))
            try:
                from datetime import date as _d
                days = max(0, (_d.fromisoformat(today) - _d.fromisoformat(c.observed_at)).days)
            except ValueError:
                days = 0
            recency = math.exp(-days / 180.0)
            access = min(1.0, math.log1p(acc) / math.log1p(10))
            # 加性混合：重要度始终占主导（乘法形式在 acc=0 时会坍缩为 0）
            return imp * (0.7 * recency + 0.3 * access)

        ranked = sorted(cards, key=evict_score)
        evicted = 0
        for c in ranked[: len(cards) - self.CAPACITY]:
            self.store.conn.execute("DELETE FROM cards WHERE id=?", (c.id,))
            self.store.conn.execute("DELETE FROM atom_meta WHERE id=?", (c.id,))
            evicted += 1
        self.store.conn.commit()
        self.store._dirty = True
        return evicted

    def ingest_session(self, backend, model_cfg: ModelConfig, session: Session,
                       use_llm: bool = True) -> dict:
        """单会话全流程入库（抽取+应用）；幂等：同 session 重复入库先清空旧卡。"""
        for old in self.store.all_cards():
            if old.session_id == session.session_id:
                self.store.conn.execute("DELETE FROM cards WHERE id=?", (old.id,))
        self.store.add_session(session.session_id, session.date, len(session.turns))
        atom_dicts = extract_atoms(backend, model_cfg, session) if use_llm else []
        added = self.apply_atoms(session, atom_dicts)
        return {"atoms": added}

    def apply_atoms(self, session: Session, atom_dicts: list[dict]) -> int:
        """按会话时序应用抽取结果：语义原子 → 情景保底句 → 助手笔记 → 容量淘汰。

        双层设计（手册 B.1 分层记忆）：原子层提供谓词/日期结构（时序/聚合题），
        情景层保留原文信息句保证召回下限不低于 V1。
        """
        added = 0
        for a in atom_dicts:
            if self.add_atom(a, session):
                added += 1
        # 情景层：V1 规则信息句 + 助手笔记。
        # 修复：情景层 profile 卡同样参与冲突失效（此前仅原子层有——旧住址等
        # 情景卡永远 active 干扰当前态问答，mock/降级路径尤甚）
        for card in extract_cards_rules(session):
            if card.kind == "note":
                continue  # 助手内容统一走 _assistant_notes 切块
            if (card.kind == "profile" and card.value
                    and card.predicate in ("name", "lives_in")):
                for old in self.store.active_at(session.date):
                    if (old.predicate == card.predicate and old.kind == "profile"
                            and old.value and old.value.lower() != card.value.lower()):
                        self.store.supersede(old.id, card.id, session.date)
            self.store.add_card(card)
            self.store.conn.execute(
                "INSERT OR REPLACE INTO atom_meta VALUES (?,?,0)", (card.id, 0.5))
        for ti, turn in enumerate(session.turns):
            if turn.role != "assistant":
                continue
            for chunk in _assistant_notes(turn.content):
                card = MemoryCard(kind="note", content=chunk, subject="assistant",
                                  predicate="", value="", valid_from=session.date,
                                  observed_at=session.date, session_id=session.session_id,
                                  turn_start=ti, turn_end=ti, confidence=0.8)
                self.store.add_card(card)
                self.store.conn.execute(
                    "INSERT OR REPLACE INTO atom_meta VALUES (?,?,0)", (card.id, 0.3))
        self.store.conn.commit()
        # D16：容量遗忘统一出口——规则情景层/助手笔记也参与淘汰（原先仅原子层）
        self._enforce_capacity(session.date)
        return added


_NOTE_MAX_WORDS = 45


def _assistant_notes(content: str) -> list[str]:
    """助手长回复切成 ≤45 词的笔记块（markdown 列表项按行聚合）。"""
    lines = [l.strip() for l in content.splitlines() if l.strip()]
    chunks: list[str] = []
    cur = ""
    for l in lines:
        cand = (cur + " " + l).strip()
        if len(cand.split()) > _NOTE_MAX_WORDS and cur:
            chunks.append(cur)
            cur = l
        else:
            cur = cand
    if cur:
        chunks.append(cur)
    return chunks[:40]  # 单会话笔记上限，控制噪声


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
        m = re.search(r'—\s*"(.*)"\s*$', c.content, re.S)
        quote = (m.group(1) if m else c.value).lower().strip()
        if len(quote) >= 15 and quote in fact_text:
            continue  # 原子只是原文的复述 → 跳过
        out.append(c)
    return out


# ==========================================================================
# 三、抽取磁盘缓存（V3/V5/V6 共享，重跑零 LLM 成本）
# ==========================================================================

_ATOM_CACHE_DIR = Path("runs/atom_cache")


def _group_cache_key(g: dict) -> str:
    raw = json.dumps([[s.session_id, s.date] for s in g["sessions"]], sort_keys=True)
    return hashlib.md5(raw.encode()).hexdigest()[:16]


def _load_cached_atoms(g: dict) -> list | None:
    p = _ATOM_CACHE_DIR / (_group_cache_key(g) + ".json")
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if len(data) == len(g["sessions"]):
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return None


def extract_group_cached(backend, extract_cfg, g: dict) -> list:
    """组内多会话抽取（带磁盘缓存）：并发抽取 + 按原时序返回。"""
    cached = _load_cached_atoms(g)
    if cached is not None:
        return cached
    import dataclasses
    from concurrent.futures import ThreadPoolExecutor
    extract_fast = dataclasses.replace(extract_cfg, thinking=False)
    with ThreadPoolExecutor(max_workers=2) as ex:
        extracted = list(ex.map(lambda s: extract_atoms(backend, extract_fast, s),
                                g["sessions"]))
    _ATOM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = _ATOM_CACHE_DIR / (_group_cache_key(g) + ".json")
    p.write_text(json.dumps(extracted, ensure_ascii=False), encoding="utf-8")
    return extracted
