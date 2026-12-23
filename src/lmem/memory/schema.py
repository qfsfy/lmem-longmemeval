"""记忆数据模式。

核心约定（对应 research/06 设计 + dev-pipeline/design.md v2 §2.2）：
- 每张记忆卡带双时间轴：valid_from/valid_to（事实有效期）+ observed_at（系统得知时间）；
- 状态变化以新值的生效日关闭旧卡的 valid_to，并记录 superseded_by，
  从而支持"时间旅行"查询（as-of）与时间推理题型；
- 口误更正记录 corrected_by，保留原卡供管理查看，所有事实时间视图均排除它；
- forget 是独立的可及性轴：只写 forget_request_id/forgotten_at，永不改 valid_to/
  superseded_by；forgotten ≡ forget_request_id is not None；
- 使用驱动字段（REQ-1）：last_accessed/access_count/utility，由 store.touch 维护；
- 来源可溯：session_id + turn 区间，引用即评测。
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .events import EventFrame

if TYPE_CHECKING:
    from .input_pipeline import SourceSpan

from .timebase import normalize_day, parse_day, today_iso

# cards 表显式列（store 的 to_row/from_row/SELECT/INSERT 唯一顺序来源，design §2.3）
CARD_COLUMNS = (
    "id", "kind", "content", "subject", "predicate", "value",
    "valid_from", "valid_to", "observed_at", "session_id",
    "turn_start", "turn_end", "confidence", "version", "superseded_by",
    "last_accessed", "access_count", "utility", "forget_request_id", "forgotten_at",
    "scope", "assertion_type", "time_precision", "event_time", "condition", "corrected_by",
    "retrieval_count", "use_count", "atom_kind", "event_data",
)


@dataclass
class Turn:
    role: str
    content: str


@dataclass
class Session:
    session_id: str
    date: str  # YYYY-MM-DD
    turns: list[Turn] = field(default_factory=list)
    conversation_id: str = ""
    context: list["Session"] = field(default_factory=list, repr=False)
    context_spans: list["SourceSpan"] = field(default_factory=list, repr=False)


# ---------------------------------------------------------------- 墓碑规范化
_PUNCT_RE = re.compile(r"[，。！？；：、“”‘’（）【】《》,.!?;:()\[\]<>\"'\s]+")


def _norm_fact_part(s: str, fold_ws: bool = False) -> str:
    """NFKC → casefold → 连续空白折一格（或折 _）→ 去首尾空白与中英文句读。"""
    s = unicodedata.normalize("NFKC", s or "").casefold().strip()
    if fold_ws:
        return re.sub(r"\s+", "_", s)
    s = re.sub(r"\s+", " ", s)
    return _PUNCT_RE.sub("", s).strip()


def fact_tokens(value: str) -> tuple[str, ...]:
    """事实值 → 归一 token 序列：NFKC/casefold、标点折成空白后切分。

    用于词序敏感的文本匹配。词集合的包含关系不能证明事实相同。
    注意不复用 _norm_fact_part（其标点类含 \\s 会把 "Beijing, China" 粘成
    "beijingchina"，且改动它会变更既有墓碑 fact_key）。
    """
    s = unicodedata.normalize("NFKC", value or "").casefold()
    return tuple(_PUNCT_RE.sub(" ", s).split())


# 同义谓词归一（Bug3②/评审）：两条提取流对同一事实的措辞漂移不得绕过
# 去重、冲突失效与墓碑防复活。放在 memory 层（store/schema 可直接使用，
# 不反向依赖 systems）。
PREDICATE_ALIASES = {
    "located_in": "lives_in", "resides_in": "lives_in", "living_in": "lives_in",
    "based_in": "lives_in", "settled_in": "lives_in",
    "works_as": "job", "occupation": "job", "profession": "job",
    "follower": "followers_count", "followers": "followers_count", "follower_count": "followers_count",
    "subscriber": "subscribers_count", "subscribers": "subscribers_count", "subscriber_count": "subscribers_count",
    "enjoys": "likes", "loves": "likes", "fond_of": "likes",
    "favorite": "likes", "favourite": "likes", "prefers": "likes",
}

# Retain established qualified city spellings without treating arbitrary
# country, region or job modifiers as decoration. Unverified forms stay distinct.
_RESIDENCE_ALIASES = {
    ("beijing", "china"): "beijing",
    ("shanghai", "china"): "shanghai",
}
# Kept for existing callers and pre-v2 tombstone replay. Single-valued does
# not imply that a new, more specific assertion is identical.
SINGLE_VALUED_PREDICATES = frozenset({"lives_in", "job", "birthday"})


UPDATE_PREDICATES = {
    "lives_in": "What place is the speaker's usual home?",
    "job": "What occupation does the speaker personally work in?",
    "salary": "What salary does the speaker personally earn?",
    "weight": "What is the speaker's own weight?",
    "followers_count": "How many followers does the speaker have?",
    "subscribers_count": "How many subscribers does the speaker have?",
}


def canonical_predicate(predicate: str) -> str:
    """谓词归一：别名折叠到规范名（小写）。"""
    p = (predicate or "").strip().lower()
    return PREDICATE_ALIASES.get(p, p)


def fact_value_identity(predicate: str, value: str) -> str:
    """Keep word order, qualifiers and internal punctuation (e.g. version numbers)."""
    text = " ".join(unicodedata.normalize("NFKC", value or "").casefold().split())
    text = text.rstrip(".!?,。！？").strip()
    canon = canonical_predicate(predicate)
    if canon == "job":
        return re.sub(r"^(?:a|an)\s+", "", text)
    if canon == "lives_in" and "," in text:
        parts = tuple(part.strip() for part in text.split(","))
        return _RESIDENCE_ALIASES.get(parts, ", ".join(parts))
    return text


def same_fact(pred_a: str, val_a: str, pred_b: str, val_b: str) -> bool:
    """Match a canonical slot and complete value for deduplication, updates and tombstones."""
    pa, pb = canonical_predicate(pred_a), canonical_predicate(pred_b)
    if not pa or not pb or pa != pb:
        return False
    value = fact_value_identity(pa, val_a)
    return bool(value) and value == fact_value_identity(pb, val_b)


def legacy_tombstone_match(predicate: str, old: str, incoming: str) -> bool:
    """Reproduce the value comparison used when a version-one tombstone was issued."""
    a, b = fact_tokens(old), fact_tokens(incoming)
    if not a or not b:
        return False
    return a == b or (canonical_predicate(predicate) in SINGLE_VALUED_PREDICATES
                      and (set(a) <= set(b) or set(b) <= set(a)))


def fact_key(subject: str, predicate: str, value: str, content: str = "") -> str:
    """全局墓碑键（design §6.5）：SHA256(norm(subject)+norm(predicate)+norm(value))。

    subject/predicate/value 任一缺失 → 回退 SHA256(norm(content))；
    不含 session_id，不存规范化明文（哈希不可逆，防跨会话重放绕过遗忘）。
    """
    n_sub = _norm_fact_part(subject)
    n_pred = _norm_fact_part(predicate, fold_ws=True)
    n_val = _norm_fact_part(value)
    if n_sub and n_pred and n_val:
        raw = n_sub + "\x00" + n_pred + "\x00" + n_val
    else:
        raw = _norm_fact_part(content)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def current_interval_status(valid_from, valid_to, superseded_by, assertion_type, today):
    """Manual invalidation is immediate. A scheduled fact changes state on its effective day."""
    if valid_to is not None and not superseded_by:
        return "manual_invalid"
    if superseded_by:
        end = parse_day(valid_to)
        if end is None or end.isoformat() <= today:
            return "superseded"
    if (assertion_type or "fact") == "fact":
        start = parse_day(valid_from)
        if start is not None and start.isoformat() > today:
            return "scheduled"
    return "active"


@dataclass
class MemoryCard:
    kind: str  # fact | profile | summary | atom | note
    content: str
    subject: str = "user"
    predicate: str = ""
    value: str = ""
    valid_from: str = ""
    valid_to: str | None = None
    observed_at: str = ""
    session_id: str = ""
    turn_start: int = 0
    turn_end: int = 0
    confidence: float = 1.0
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    version: int = 1
    superseded_by: str | None = None
    # ---- REQ-1 使用驱动字段（design §2.2；不再有 usage_turn/last_accessed_turn）
    last_accessed: str = ""
    access_count: int = 0
    utility: float | None = None
    # ---- REQ-4 forget 软失效字段（只写可及性，不动事实时间轴）
    forget_request_id: str | None = None
    forgotten_at: str | None = None
    scope: str = "personal"
    assertion_type: str = "fact"
    time_precision: str = "unknown"
    event_time: str = ""
    condition: str = ""
    corrected_by: str = ""
    retrieval_count: int = 0
    use_count: int = 0
    # Extractor subtype. Keep kind stable for storage, deduplication and visibility.
    atom_kind: str = ""
    event: EventFrame | None = None

    def __post_init__(self):
        # JSON exports (including asdict snapshots) contain ordinary mappings.
        if isinstance(self.event, dict):
            self.event = EventFrame.restore(self.event, self.value)

    @property
    def is_assistant_statement(self) -> bool:
        """A user may be the speaker of a fact about the assistant.

        Grounded atoms derive assertion_type from the primary turn. Older
        assistant notes and dialogue excerpts identify the speaker by role.
        """
        return self.assertion_type == "assistant_statement" or (
            self.kind in {"note", "source_excerpt"} and self.subject == "assistant")

    @property
    def is_reply_detail(self) -> bool:
        """Supplementary write-time facts do not participate in later extraction."""
        return self.atom_kind == "reply_detail" and self.is_assistant_statement

    # ------------------------------------------------------------ 状态派生
    @property
    def forgotten(self) -> bool:
        return self.forget_request_id is not None

    @property
    def card_status(self) -> str:
        return self.current_status(today_iso())

    def current_status(self, today: str) -> str:
        if self.forget_request_id is not None:
            return "forgotten"
        if self.corrected_by:
            return "corrected"
        return current_interval_status(self.valid_from, self.valid_to, self.superseded_by,
                                       self.assertion_type, today)

    def forgotten_as_of(self, day) -> bool:
        """as_of 当日或之后视为已遗忘（同日已遗忘，design §6.4）。"""
        if self.forget_request_id is None:
            return False
        f = parse_day(self.forgotten_at)
        d = parse_day(day)
        if d is None:
            return True          # 遗忘中的卡，无 as_of 视角一律已遗忘
        if f is None:
            return True          # forgotten_at 异常：fail-closed（屏蔽优先）
        return d >= f

    def active_at(self, date: str | None) -> bool:
        """事实有效期 + forgotten 感知（design §6.1：不能只看 valid_to）。

        已更正的卡不进入任何事实视图。date 为 None 时使用 CURRENT 语义。
        date 非空：parsed 比较 valid_from<=date<valid_to（valid_to 当日起旧卡
        不再生效），且 forgotten_at 为空或 date<forgotten_at（同日已遗忘）。
        无法解析的边界字段视为不设限（fail-open 可见），遗忘字段 fail-closed。
        """
        if self.corrected_by:
            return False
        if date is None:
            return self.card_status == "active"
        if self.forgotten_as_of(date):
            return False
        d = parse_day(date)
        if d is None:
            # date 本身非法：退化为 CURRENT 判定（调用方应先 normalize）
            return self.card_status == "active"
        vf = parse_day(self.valid_from)
        if vf is not None and d < vf:
            return False
        vt = parse_day(self.valid_to)
        if vt is not None and d >= vt:
            return False
        # valid_to 非空但无法解析：保守视为已失效（不复活失效卡）
        if self.valid_to is not None and vt is None:
            return False
        return True

    # ------------------------------------------------------------ 序列化
    def to_row(self) -> tuple:
        return (
            self.id, self.kind, self.content, self.subject, self.predicate, self.value,
            self.valid_from, self.valid_to, self.observed_at, self.session_id,
            self.turn_start, self.turn_end, self.confidence, self.version,
            self.superseded_by, self.last_accessed, self.access_count,
            self.utility, self.forget_request_id, self.forgotten_at,
            self.scope, self.assertion_type, self.time_precision, self.event_time, self.condition,
            self.corrected_by, self.retrieval_count, self.use_count, self.atom_kind,
            self.event.serialize(self.value) if self.event else "",
        )

    @classmethod
    def from_row(cls, r) -> "MemoryCard":
        return cls(
            id=r[0], kind=r[1], content=r[2], subject=r[3], predicate=r[4], value=r[5],
            valid_from=r[6] or "", valid_to=r[7], observed_at=r[8] or "",
            session_id=r[9] or "", turn_start=r[10] or 0, turn_end=r[11] or 0,
            confidence=r[12] if r[12] is not None else 1.0,
            version=r[13] or 1, superseded_by=r[14],
            last_accessed=r[15] or "", access_count=r[16] or 0,
            utility=r[17], forget_request_id=r[18], forgotten_at=r[19],
            scope=(r[20] or "personal") if len(r) > 20 else "personal",
            assertion_type=(r[21] or "fact") if len(r) > 21 else "fact",
            time_precision=(r[22] or "unknown") if len(r) > 22 else "unknown",
            event_time=(r[23] or "") if len(r) > 23 else "",
            condition=(r[24] or "") if len(r) > 24 else "",
            corrected_by=(r[25] or "") if len(r) > 25 else "",
            retrieval_count=(r[26] or 0) if len(r) > 26 else 0,
            use_count=(r[27] or 0) if len(r) > 27 else 0,
            atom_kind=(r[28] or "") if len(r) > 28 else "",
            event=EventFrame.restore(r[29], r[5]) if len(r) > 29 and r[29] else None,
        )

    def brief(self, cite: int | None = None) -> dict:
        d = {
            "id": self.id, "kind": self.kind, "content": self.content,
            "predicate": self.predicate,
            "valid_from": self.valid_from, "valid_to": self.valid_to,
            "session_id": self.session_id, "turn_start": self.turn_start,
            "turn_end": self.turn_end, "confidence": round(self.confidence, 2),
            "subject": self.subject, "scope": self.scope, "assertion_type": self.assertion_type,
            "time_precision": self.time_precision, "event_time": self.event_time,
            "condition": self.condition,
        }
        if self.event:
            d["event"] = self.event.as_dict()
            if self.event.group:
                d["event"]["options"] = [opt.as_dict() if opt else None for opt in self.event.options]
            d["value"] = self.value
        if cite is not None:
            d["cite"] = cite
        return d

    def management_brief(self) -> dict:
        """管理视图专用（design §2.2）：状态 + 遗忘信息 + 强度字段。

        desktop/records/Gradio 一律从 card_status 派生状态，
        禁止用 bool(valid_to) 推断 forgotten。
        """
        d = self.brief()
        d.update({
            "status": self.card_status,
            "forgotten": self.forgotten,
            "observed_at": self.observed_at,
            "superseded_by": self.superseded_by or "",
            "corrected_by": self.corrected_by,
            "last_accessed": self.last_accessed,
            "access_count": self.access_count,
            "retrieval_count": self.retrieval_count, "use_count": self.use_count,
            "utility": round(self.utility, 3) if self.utility is not None else None,
        })
        if self.forgotten:
            d["request_id"] = self.forget_request_id
            d["forgotten_at"] = self.forgotten_at
        return d


def card_fact_key(card: MemoryCard, *, legacy: bool = False) -> str:
    """A strict fingerprint for new tombstones; legacy keys remain available for replay."""
    if not legacy:
        if card.subject and card.predicate and card.value:
            fields = ("fact", card.subject, card.scope, card.assertion_type, card.condition,
                      canonical_predicate(card.predicate), fact_value_identity(card.predicate, card.value))
        else:
            fields = ("content", card.subject, card.scope, card.assertion_type, card.condition,
                      fact_value_identity("", card.content))
        return hashlib.sha256(json.dumps(fields, ensure_ascii=False).encode()).hexdigest()
    subject = card.subject
    if (card.scope, card.assertion_type, card.condition) != ("personal", "fact", ""):
        subject += "\0" + "\0".join((card.scope, card.assertion_type, card.condition))
    return fact_key(subject, card.predicate, card.value, card.content)


def normalize_card_dates(card: MemoryCard) -> MemoryCard:
    """入库防御规范化（design §2.1 第 1 层）：可解析的斜杠格式一次性转 ISO。

    解析失败的非空日期保留原值（不静默篡改语义）并计数——由迁移/审计统一处置。
    """
    card.valid_from = normalize_day(card.valid_from) or card.valid_from
    card.valid_to = (normalize_day(card.valid_to) or card.valid_to) \
        if card.valid_to else card.valid_to
    card.observed_at = normalize_day(card.observed_at) or card.observed_at
    card.last_accessed = normalize_day(card.last_accessed) or card.last_accessed
    return card
