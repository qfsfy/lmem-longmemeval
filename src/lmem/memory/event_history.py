"""Optional field-level history over existing event facts, never over archived text.

The index contains pointers, not another copy of the fact. It only indexes
newly landed, independently grounded claims. Disabling the projection leaves
the original cards and the personal-profile update protocol untouched.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import date, timedelta
import hashlib
import re

from .events import EventFrame
from .facts import fact_text
from .schema import MemoryCard, UPDATE_PREDICATES, canonical_predicate
from .sources import capture_horizon
from .timebase import parse_day, query_dates, today_iso
from .zh_spans import unsafe_boundaries


_TABLE = """
CREATE TABLE IF NOT EXISTS event_reports_v1(
 card_id TEXT NOT NULL, position INTEGER NOT NULL,
 revision_id TEXT NOT NULL, source_id TEXT NOT NULL, instance TEXT NOT NULL,
 relation TEXT NOT NULL, parent_id TEXT NOT NULL, parent_position INTEGER NOT NULL,
 PRIMARY KEY(card_id,position))
"""
_DELETE = """
CREATE TRIGGER IF NOT EXISTS drop_event_reports_v1 AFTER DELETE ON cards BEGIN
 DELETE FROM event_reports_v1 WHERE card_id=OLD.id;
 UPDATE event_reports_v1 SET parent_id='',parent_position=-1,
 relation=CASE WHEN relation='exception' THEN 'exception' ELSE 'report' END
 WHERE parent_id=OLD.id;
END
"""
_CONFLICTS = """
CREATE TABLE IF NOT EXISTS event_conflicts_v1(
 parent_id TEXT NOT NULL, parent_position INTEGER NOT NULL,
 child_id TEXT NOT NULL, retrospective INTEGER NOT NULL,
 PRIMARY KEY(parent_id,parent_position,child_id))
"""
_CLEAR_CONFLICTS = """
CREATE TRIGGER IF NOT EXISTS drop_event_conflicts_v1 AFTER DELETE ON cards BEGIN
 DELETE FROM event_conflicts_v1 WHERE parent_id=OLD.id OR child_id=OLD.id;
END
"""
_CHANGE = re.compile(r"改[到成至为由在]|换[为成到作]|转[为到交]|变[成为]|调(?:整)?[至到为]|涨到|降到|改由|接替")
_ERROR = re.compile(r"笔误|口误|(?:说|报|写|打|记|念|填|弄)错|纠正|更正|(?:说|写|报)成.{1,30}(?:其实|实际|应[该为])")
_HELD = re.compile(
    r"[?？“”「」]|如果|假如|可能|打算|准备|提议|建议|暂定|考虑|计划[将改换把]|将要|"
    r"不确定|没定|还没|待定|未定|不要|不[改换变从由]|没[有改换从由]|别[把改换]|未[改换从由]|"
    r"取消|否决|作废|撤回|反对|拒绝|提案|拟[定将把]|下个?[周月季度]|明[天年]|以后再|"
    r"据说|听说|说[：:]|尚未|并未|没能|不曾|尚不|不是从|没有从|不打算|未能|未经|"
    r"想要|预计|将于|是否|以为|能否|要不要|本来要|算了|被驳回|否认|不属实|不对|"
    r"要是|假设|没法|不能|传言|谣言|误传|并不|其实没|还未|未必|未经|等到|本想|传闻")
_EXCEPTION = re.compile(r"仅(?:在|限|今天|当天)|只(?:在|有今天|限)|临时|破例|这一天|当天例外")
_GENERIC = {"用户", "自己", "我", "事项", "事件", "计划", "项目", "活动", "状态", "安排", "变更", "信息"}


def _held(text):
    # A separate clause can explicitly preserve *other* properties.
    prefix = re.sub(r"[，,；;]\s*(?:其余|其他|别的)\w{0,10}不变[。！!\s]*$", "", text)
    return _HELD.search(prefix)


@dataclass(frozen=True)
class _Field:
    position: int
    focus: str
    role: str
    value: str
    slot: tuple[str, ...]


def _frame(card):
    # Some compact reports put the first field on the title, e.g.
    # "对象 属性=值 | 属性=值". Only split at an explicit separator.
    head, _, tail = card.value.partition(" | ")
    joined = re.fullmatch(r"([\w ·-]{2,36}) ([\w-]{2,24})=([^|=]+)", head)
    if joined:
        return EventFrame.from_fields(joined[1], [joined[2] + "=" + joined[3], *tail.split(" | ")])
    frame = card.event or EventFrame.from_compact(card.value)
    return frame if frame and frame.arguments else None


def _fields(card):
    """Keep the exact event instance and field. A shared predicate alone is never a key."""
    pred = canonical_predicate(card.predicate)
    if (card.subject != "user" or card.assertion_type != "fact" or card.condition
            or not pred or pred in UPDATE_PREDICATES or pred in {"name", "birthday"}
            or card.kind not in {"atom", "profile"}
            or card.scope != "personal" and not card.scope.startswith("project:")):
        return
    project = card.scope.removeprefix("project:") if card.scope.startswith("project:") else ""
    frame = _frame(card)
    focus = frame.focus if frame else project
    if (not 2 <= len(focus) <= 36 or focus in _GENERIC or project and project not in focus
            or not re.fullmatch(r"[\w ·-]+", focus)):
        return
    # Personal facts and a namesake project are separate even when the
    # event title is identical to the project's name.
    slot = card.subject, pred, card.scope, focus
    if frame is None:
        if project and "|" not in card.value:
            yield _Field(-1, focus, pred, card.value, (*slot, ""))
        return
    counts = Counter(a.role for a in frame.arguments)
    for i, arg in enumerate(frame.arguments):
        if (counts[arg.role] == 1 and re.fullmatch(r"[\w -]{2,24}", arg.role)
                and arg.role not in {"发生时间", "发生日期", "时间范围", "条件", "备注", "说明"}):
            yield _Field(i, focus, arg.role, arg.value, (*slot, arg.role))


def _literal(value, text):
    if not value or len(value) > 48 or text.count(value) != 1:
        return False
    start = text.index(value)
    cuts = unsafe_boundaries(text)
    return start not in cuts and start + len(value) not in cuts


_BREAKS = "，,。；;！？\n"
_TIME_PREFIX = re.compile(
    r"(?:从|自)?[\d零〇一二两三四五六七八九十年月日号周星期]{2,14}(?:起|开始)?\s*[,，]?\s*")


def _names_focus(field, text, role_at):
    """Match the subject of the field, rejecting embedded names and other clauses."""
    if field.focus not in text:
        # An antecedent can be inferred automatically from carried entities.
        # It cannot overrule another explicit subject in the current utterance.
        if role_at < 0:
            return False
        before = _TIME_PREFIX.sub("", text[:role_at].strip(), count=1)
        return bool(re.fullmatch(
            r"(?:这里|那里|这个|那个|它|这件事|那件事|其|的|上次|刚才|本来|之前|今天|现在|这次|"
            r"目前|已经|正式|暂时|临时|纠正|更正|哎呀|抱歉|糟了|[，,：:\s])*", before))
    if text.count(field.focus) != 1:
        return False
    focus_at = text.index(field.focus)
    start = max(text.rfind(p, 0, focus_at) for p in _BREAKS) + 1
    if not re.fullmatch(
            r"\s*(?:我(?:们)?(?:的|这|那)?[个台位架辆件本张家场次项部]?|今天|现在|上次|刚才|这次|"
            r"已经|正式|确定|已|把|将|关于|至于|更正|纠正|之前|原来|目前|[：:\s])*", text[start:focus_at]):
        return False
    if field.position < 0:
        return True  # _instance separately checks the event between the project and its value.
    if focus_at + len(field.focus) > role_at:
        return False
    between = text[focus_at + len(field.focus):role_at]
    # A second property may follow a comma, but not an intervening subject.
    return bool(re.fullmatch(r"\s*的?\s*", between)
                or re.fullmatch(r"[^。；;！？\n]+[，,]\s*(?:还有|另外)?\s*", between))


def _grounded(field, atom, text):
    """Resolve a single value in its own clause, not a neighbour's field."""
    if not _literal(field.value, text) or field.value not in atom["quote"]:
        return False
    if atom.get("update_intent") not in {"change", "correction"}:
        suffix = text.partition(field.value)[2]
        if not re.match(r"\s*(?:了|负责|担任)?(?:[，,。；;！!\n]|$)", suffix):
            return False
    if field.position < 0:
        return _names_focus(field, text, -1)
    if text.count(field.role) != 1:
        return False
    if not _names_focus(field, text, text.index(field.role)):
        return False
    i = text.index(field.value)
    start = max(text.rfind(p, 0, i) for p in _BREAKS) + 1
    if field.role in text[start:i]:
        if atom.get("update_intent") not in {"change", "correction"}:
            gap = text[text.index(field.role) + len(field.role):i]
            return bool(re.fullmatch(r"\s*(?:目前|现在|固定|通常|已经|已)?(?:设|定|改)?(?:是|为|在|由|叫|[：:＝=])?\s*", gap))
        return True
    # An explicit correction may name the field in the retracted clause.
    # Only take an adjacent, subjectless replacement, never a new field.
    prior = max(text.rfind(p, 0, i) for p in "。；;！？\n") + 1
    if atom.get("update_intent") != "correction":
        return False
    if field.role in text[prior:start]:
        return bool(re.fullmatch(r"\s*(?:实际|其实|正确的|而|应该|一直|原本|本来)?(?:是|为)", text[start:i]))
    return (field.role in atom.get("intent_quote", "") and bool(atom.get("_fact_dependencies"))
            and bool(re.search(r"(?:一直|始终|其实|实际|原本)(?:是|为)$", text[start:i])))


def _instance(field, text):
    """Scalar project slots also need the same local event, not merely the project name."""
    if field.position >= 0:
        return ""
    if text.count(field.focus) != 1:
        return None
    tail = text.partition(field.focus)[2]
    anchor = re.match(r"([\w ·-]{0,30}?)(?:定在|定于|定为|安排在|从|由|是|为|说成|报成|写成)", tail)
    if not anchor:
        return None
    # Do not save the surrounding wording, even in a separate index.
    return hashlib.sha256(anchor[1].strip().encode()).hexdigest()


def _movement(atom, text, previous, field, same_parent):
    """Require two witnesses: a grounded model intent and a directional statement."""
    intent = atom.get("update_intent")
    old = previous.field
    named = atom.get("previous_value", "")
    if same_parent and named == previous.card.value:
        named = old.value
    if (intent not in ("change", "correction") or not atom.get("intent_grounded")
            or named not in ("", old.value)
            or old.value == field.value or _held(text)):
        return ""
    quote = atom.get("intent_quote", "")
    if not quote or text.count(quote) != 1:
        return ""
    present = _literal(old.value, text)
    if present and old.value not in quote and old.value not in atom["quote"]:
        return ""
    if not present and not (same_parent and named == old.value):
        return ""
    new_at = text.index(field.value)
    old_at = text.index(old.value) if present else -1
    # A substring of a longer name, a joint appointment, or a retracted
    # statement is not an unambiguous assignment of this single value.
    tail = text[new_at + len(field.value):]
    if not re.fullmatch(r"\s*(?:了|啦)?[。！!\s]*", tail):
        # A second clause may explicitly keep another field unchanged. No
        # open-ended suffix: the speaker could be retracting the whole change.
        other = re.fullmatch(r"\s*了?\s*[,，;；]\s*(\w{1,12}?)(?:还是|仍是|照旧|没变|不变|没说错|保持不变)"
                             r"[\w ·-]{0,24}[。！!\s]*", tail)
        if not other or field.role in other[1]:
            return ""
    if intent == "change":
        cue = list(_CHANGE.finditer(text))
        if (len(cue) != 1 or cue[0][0] not in quote or _ERROR.search(text)
                or not old_at < cue[0].start() < new_at
                or present and re.search(r"[，,。；;？！\n]", text[old_at:cue[0].start()])
                or re.search(r"[，,。；;？！\n]", text[cue[0].end():new_at])):
            return ""
        if present and (not re.search(r"(?:从|由)(?:原来|之前|原先)?的?\s*$", text[:old_at])
                        or not re.fullmatch(r"\s*(?:正式|已|临时)?\s*", text[old_at + len(old.value):cue[0].start()])):
            return ""
        if not re.fullmatch(r"\s*(?:了)?\s*", text[cue[0].end():new_at]):
            return ""
        return "exception" if _EXCEPTION.search(text) else "change"
    if not _ERROR.search(text) or _CHANGE.search(text) or _EXCEPTION.search(text):
        return ""
    if not (_ERROR.search(quote) or re.search(r"说成|写成|报成", quote)) or re.search(
            r"(?:没|未|并非|不是)(?:有)?(?:说|写|报|记|弄|填|打|念)错", quote):
        return ""
    # The corrected value must be positively identified, even if both values
    # and a correction word are present in a single quotation.
    if not re.search(r"[是为]$", text[:new_at]) or re.search(r"(?:不|没|并非)[是为]$", text[:new_at]):
        return ""
    if present and not (re.search(r"(?:说成|写成|报成|不是|误写为|误报为)$", text[:old_at])
                        or re.search(r"^(?:是错的|有误|说错|写错)", text[old_at + len(old.value):])):
        return ""
    if present and not re.match(r"\s*(?:是错的|有误|说错|写错|[，,。！；;])", text[old_at + len(old.value):]):
        return ""
    return "correction"


def _unresolved(field, previous, atom, text, bound):
    """A direct contradiction can disqualify a value without proving its successor."""
    intent = atom.get("update_intent")
    proof = atom.get("intent_quote", "")
    if (field.position < 0 or intent not in {"change", "correction"} or not atom.get("intent_grounded")
            or atom.get("previous_value") not in {previous.field.value, previous.card.value}
            or field.value == previous.field.value or not proof or text.count(proof) != 1
            or (not bound and field.focus not in text) or _EXCEPTION.search(text)
            or re.search(r"传言|不实|暂时|稍后|明日|将来|今后|拟议", text)):
        return False
    prefix, _, tail = text.partition(field.value)
    suffix = tail.strip().rstrip("。！!")
    # A retained context can supply message spans instead of a fact handle.
    # In that case both endpoints must be attested in this user statement.
    old = previous.field.value
    negative = "不再是" if intent == "change" else "不是"
    direct = (_literal(old, text) and (old in atom["quote"] or old in proof)
              and re.fullmatch(rf"了?[，,]而?{negative}{re.escape(old)}", suffix))
    if not direct:
        # A linked antecedent may also be repudiated before, rather than
        # after, the positive assignment. Reject clipped or unbound names.
        if not bound or suffix not in ("", "了"):
            return False
        if old in text and not (_literal(old, text) and old in prefix and old in atom["quote"]
                                and re.search(rf"(?:不是|并非){re.escape(old)}[，,。]", prefix)):
            return False
    if intent == "change":
        cues = list(_CHANGE.finditer(text))
        return bool(len(cues) == 1 and cues[0][0] in proof and not _ERROR.search(text)
                    and cues[0].end() <= len(prefix) and text.index(field.role) < cues[0].start()
                    and re.fullmatch(r"\s*了?\s*", prefix[cues[0].end():]))
    return bool(_ERROR.search(proof) and not _CHANGE.search(text)
                and re.search(r"[是为]$", prefix) and not re.search(r"(?:不|没|并非)[是为]$", prefix))


@dataclass
class _Report:
    card: MemoryCard
    field: _Field
    kind: str
    start: str
    visible: bool
    parent: tuple[str, int]
    instance: str
    order: int
    end: str = ""
    wrong: bool = False

    @property
    def key(self):
        return self.card.id, self.field.position

    def active(self, day):
        if not self.visible or self.wrong:
            return False
        start, until, at = parse_day(self.start), parse_day(self.end), parse_day(day)
        return bool(start and at and start <= at and (not self.end or until and at < until))


def _observe(reports, report):
    """Apply one observation identically in publication and in snapshot reads."""
    if report.kind == "exception":
        report.end = (date.fromisoformat(report.start) + timedelta(days=1)).isoformat()
    prior = reports.get(report.parent)
    if prior and prior.field.slot == report.field.slot and prior.instance == report.instance:
        if report.kind == "change":
            prior.end = report.start
        elif report.kind == "correction":
            prior.wrong = True
            if prior.visible:
                report.start = prior.start
    reports[report.key] = report


def _withheld_dates(reports):
    return {r.parent for r in reports.values() if r.kind == "change" and not r.visible}


def _predecessor(current, atom, text):
    """Multiple live values require an explicitly named, unique predecessor."""
    if len(current) <= 1:
        return current[0] if current else None
    old = atom.get("previous_value", "")
    if (atom.get("update_intent") not in ("change", "correction") or not atom.get("intent_grounded")
            or not old or not _literal(old, text)):
        return None
    cited = [r for r in current if r.field.value in text]
    return cited[0] if len(cited) == 1 and cited[0].field.value == old else None


def _overrides(reports, day):
    """A corrected ordinary assignment still yields to a dated exception."""
    hidden = {r.parent for r in reports.values() if r.kind == "exception" and r.active(day)}
    # Reports are rebuilt in observation order. A correction always follows
    # its parent, including any earlier corrections in a chain.
    for r in reports.values():
        if r.kind == "correction" and r.parent in hidden:
            hidden.add(r.key)
    return hidden


def _reports(store, *, conversation="", known_at=""):
    """Rebuild intervals in observation order. Read only facts and source coordinates."""
    # The original revision supplies observation order. A newer head may
    # append turns but must preserve every original (position, message ID).
    # IDs bind the session, date, position, speaker and text, not the thread.
    sql = """
        SELECT e.card_id,e.position,e.relation,e.parent_id,e.parent_position,e.instance,r.rowid,r.conversation_id,
               (head.conversation_id=r.conversation_id AND head.date=r.date
                AND s.message_id=json_extract(r.message_ids,'$['||c.turn_start||']')
                AND CASE WHEN head.revision_id=e.revision_id THEN 1 ELSE
                    json_array_length(head.message_ids)>json_array_length(r.message_ids)
                    AND NOT EXISTS (SELECT key,value FROM json_each(r.message_ids)
                                    EXCEPT SELECT key,value FROM json_each(head.message_ids))
                END
                AND EXISTS (
                   SELECT 1 FROM memory_evidence v WHERE v.card_id=e.card_id AND v.source_id=e.source_id)
                AND NOT EXISTS (
                   SELECT 1 FROM source_forget_barriers b WHERE b.message_id=s.message_id))
        FROM event_reports_v1 e JOIN cards c ON c.id=e.card_id
        JOIN source_revisions r ON r.revision_id=e.revision_id AND c.session_id=r.session_id
        LEFT JOIN source_spans s ON s.source_id=e.source_id
        LEFT JOIN source_heads h ON h.session_id=c.session_id
        LEFT JOIN source_revisions head ON head.session_id=h.session_id AND head.revision_id=h.revision_id
        WHERE (?='' OR r.conversation_id=?) AND (?='' OR c.observed_at<=?)
        ORDER BY c.observed_at,r.rowid,c.turn_start,e.rowid"""
    selected = store.conn.execute(sql, (conversation, conversation, known_at, known_at)).fetchall()
    if not selected:
        return {}
    cards = {}
    reports = {}
    conversations = {}
    for cid, pos, kind, parent, parent_pos, instance, order, thread, live in selected:
        if cid not in cards:
            cards[cid] = store.get(cid)
        card = cards[cid]
        field = next((f for f in _fields(card) if f.position == pos), None)
        if not field:
            continue
        if parent:
            # An earlier experimental database may contain a relation
            # across scopes. It must not override or backfill either side.
            prior = reports.get((parent, parent_pos))
            if (not prior or prior.field.slot != field.slot or prior.instance != instance
                    or conversations[parent] != thread):
                continue
        conversations[cid] = thread
        visible = bool(live and not card.forgotten and not card.corrected_by and not card.valid_to)
        _observe(reports, _Report(card, field, kind, card.valid_from, visible, (parent, parent_pos),
                                 instance, order))
    return reports


class EventHistory:
    """Transaction-local field reports. The ordinary card remains the unit of erasure."""

    def __init__(self, sources):
        self.sources = sources
        self.store = sources.store
        def install():
            self.store.conn.execute(_TABLE)
            self.store.conn.execute(_DELETE)
            self.store.conn.execute(_CONFLICTS)
            self.store.conn.execute(_CLEAR_CONFLICTS)
        self.store.write_txn(install)

    def record(self, session, landed):
        """Called only under the publication lock, after regular checks and deduplication."""
        if not session.conversation_id or not landed:
            return
        conn = self.store.conn
        rows = []
        for atom, cid in landed:
            refs = [r for r in atom.get("source_refs", ()) if r["evidence_kind"] == "primary"]
            if (len(refs) != 1 or refs[0]["role"] != "user" or refs[0]["session_id"] != session.session_id
                    or atom.get("subject") != "user" or atom.get("condition")
                    or atom["assertion_type"] != "fact" or not re.search(r"[\u3400-\u9fff]", atom["quote"])):
                continue
            text = session.turns[refs[0]["turn_index"]].content
            if len(text) > 512 or _held(text) or not self.sources.supports_available(session, refs):
                continue
            card = self.store.get(cid)
            if (not card or card.forgotten or card.valid_to or card.corrected_by
                    or not parse_day(card.valid_from) or not parse_day(card.observed_at)
                    or parse_day(card.valid_from) > parse_day(card.observed_at)):
                continue
            for field in _fields(card):
                if _grounded(field, atom, text):
                    rows.append((card, field, atom, text, refs[0]["source_id"]))
        if not rows:
            return
        revision, order = conn.execute(
            "SELECT revision_id,rowid FROM source_revisions WHERE revision_id="
            "(SELECT revision_id FROM source_heads WHERE session_id=?)", (session.session_id,)).fetchone()
        horizon = capture_horizon(conn, session)
        if horizon is None:
            return
        counts = Counter((card.turn_start, f.slot) for card, f, *_ in rows)
        prior = _reports(self.store, conversation=session.conversation_id)
        for card, field, atom, text, sid in sorted(rows, key=lambda r: r[0].turn_start):
            if counts[card.turn_start, field.slot] > 1:
                continue
            instance = _instance(field, text)
            if instance is None:
                continue
            related = [r for r in prior.values() if r.field.slot == field.slot and r.instance == instance]
            # Do not fork an existing timeline on a late delivery, retry, or edit.
            if any(parse_day(r.card.observed_at) > parse_day(session.date)
                   or r.card.observed_at == session.date and r.order >= horizon
                   and (r.card.session_id != card.session_id or r.card.turn_start >= card.turn_start)
                   for r in related):
                continue
            current = [r for r in related if r.active(session.date) and r.kind != "exception"
                       and parse_day(r.start) <= parse_day(card.valid_from)]
            previous = _predecessor(current, atom, text)
            deps = {cid for cid, _ in atom.get("_fact_dependencies", ())}
            bound = bool(previous and deps == {previous.card.id})
            if (deps and not bound) or (field.focus not in text and not bound):
                continue
            kind = _movement(atom, text, previous, field, bound) if previous else ""
            if len(current) > 1 and not kind and previous:
                # A weak link must not remove a member of a parallel set.
                continue
            # This is a visibility barrier only for explicit resolved-state
            # queries. Never rewrite a report, invent a link, or hide evidence
            # from the normal reader when direction or timing remains unclear.
            if (not kind and previous and card.valid_from == session.date
                    and card.event_time in ("", session.date) and _unresolved(field, previous, atom, text, bound)):
                conn.execute("INSERT OR IGNORE INTO event_conflicts_v1 VALUES (?,?,?,?)",
                             (*previous.key, card.id, int(atom["update_intent"] == "correction")))
                continue
            if kind == "exception" and (
                    card.time_precision != "day" or card.event_time != card.observed_at
                    or card.event_time == date.max.isoformat() or "今天" not in text
                    or re.search(r"今天(?:起|开始)|本周|这周|本月|这月|期间|直到", text)):
                continue
            if not kind and (atom.get("update_intent") in {"change", "correction", "uncertain"}
                             or _EXCEPTION.search(text) or _ERROR.search(text) or _CHANGE.search(text)):
                continue
            parent = previous.key if kind else ("", -1)
            conn.execute("INSERT INTO event_reports_v1 VALUES (?,?,?,?,?,?,?,?)",
                         (card.id, field.position, revision, sid, instance, kind or "report", *parent))
            _observe(prior, _Report(card, field, kind or "report", card.valid_from,
                                    True, parent, instance, order))

    def at(self, conversation_id, valid_at, known_at=None):
        """Read verified reports at two day cutoffs. Multiple reports need not be exclusive."""
        _, day, known = query_dates(None, valid_at, known_at)
        if not conversation_id or not day or known_at is not None and not known:
            raise ValueError("A conversation id and valid day cutoffs are required")
        with self.store.read_snapshot():
            reports = _reports(self.store, conversation=conversation_id, known_at=known or "")
            active = [r for r in reports.values() if r.active(day)]
            overrides = _overrides(reports, day)
            # Read only identifiers and the date. A soft-forgotten conflict
            # cannot reveal a new value or silently reinstate the old one.
            conflicts = set(self.store.conn.execute(
                "SELECT d.parent_id,d.parent_position FROM event_conflicts_v1 d"
                " JOIN cards c ON c.id=d.child_id"
                " JOIN cards p ON p.id=d.parent_id AND p.scope=c.scope"
                " JOIN event_reports_v1 e ON e.card_id=d.parent_id AND e.position=d.parent_position"
                " JOIN source_revisions r ON r.revision_id=e.revision_id"
                " WHERE r.conversation_id=? AND (?='' OR c.observed_at<=?)"
                " AND (d.retrospective=1 OR c.observed_at<=?)",
                (conversation_id, known or "", known or "", day)))
            withheld = _withheld_dates(reports)
            selected = [r for r in active if r.key not in conflicts
                        and (r.kind == "exception" or r.key not in overrides)]
            # Count visible alternatives only. A hidden value cannot leak
            # through the multiplicity flag on a surviving report.
            values = defaultdict(set)
            for r in selected:
                values[r.field.slot, r.instance].add(r.field.value)
            return [dict(card_id=r.card.id, turn=r.card.turn_start, focus=r.field.focus, scope=r.card.scope,
                         role=r.field.role, value=r.field.value, relation=r.kind, valid_from=r.start,
                         multiple_values=len(values[r.field.slot, r.instance]) > 1,
                         valid_to=None if r.key in withheld else r.end or None, observed_at=r.card.observed_at)
                    for r in selected]

    def project(self, cards, *, valid_at=None, known_at=None, history=False):
        """Return copies for ranking and budgeting, preserving the ids of the supporting facts."""
        _, valid_at, known_at = query_dates(None, valid_at, known_at)
        with self.store.read_snapshot():
            reports = _reports(self.store, known_at=known_at or "")
        if known_at:
            cards = [c for c in cards if not parse_day(c.observed_at)
                     or parse_day(c.observed_at) <= parse_day(known_at)]
        return _project_reports(cards, reports, valid_at=valid_at, history=history)


def _project_reports(cards, reports, *, valid_at=None, history=False):
    """Apply field visibility to a card pool after enforcing the observation cutoff."""
    if not reports or not cards:
        return cards
    day = valid_at or today_iso()
    grouped = defaultdict(dict)
    overrides = _overrides(reports, day)
    withheld = _withheld_dates(reports)
    for r in reports.values():
        grouped[r.card.id][r.field.position] = r
    result = []
    for card in cards:
        if card.id not in grouped:
            result.append(card)
        elif view := _project(card, grouped[card.id], day, history, overrides, withheld):
            result.append(view)
    if valid_at and not history:
        # A later correction can be known about an earlier day. Never
        # carry back other fields that happened to be reported with it.
        ids = {c.id for c in cards if not c.forgotten}

        def reachable(r):
            # Backfill only from an intact chain rooted in the caller's pool.
            seen = set()
            while r.kind == "correction" and r.parent not in seen:
                seen.add(r.parent)
                r = reports.get(r.parent)
                if not r or not r.visible:
                    return False
                if r.card.id in ids:
                    return True
            return False

        for cid, fields in grouped.items():
            if cid in ids:
                continue
            eligible = {i: r for i, r in fields.items() if r.kind == "correction"
                        and r.active(day) and parse_day(day) < parse_day(r.card.valid_from)
                        and reachable(r)}
            if eligible:
                card = next(iter(eligible.values())).card
                if view := _project(card, eligible, day, False, overrides, withheld, retroactive=True):
                    result.append(view)
    return result


def _project(card, fields, day, history, overrides, withheld, *, retroactive=False):
    def keep(r):
        return (r.visible and not r.wrong and
                (history or r.active(day) and (r.kind == "exception" or r.key not in overrides)))

    def marker(r):
        labels = []
        if r.kind == "exception":
            labels.append("仅" + r.start)
        if r.kind == "correction":
            labels.append("更正后")
        if history and r.end and r.kind != "exception":
            labels.append("历史值" if r.key in withheld else "自" + r.end + "起已变更")
        return "（" + "，".join(labels) + "）" if labels else ""

    if card.forgotten or not any(r.visible for r in fields.values()):
        return None
    if -1 in fields:
        r = fields[-1]
        if not keep(r):
            return None
        return replace(card, valid_from=r.start, content=card.content + marker(r))

    frame = _frame(card)
    args = []
    starts = []
    for i, arg in enumerate(frame.arguments):
        if i not in fields:
            if not retroactive:
                args.append(arg)
        elif keep(r := fields[i]):
            args.append(replace(arg, role=arg.role + marker(r)))
            starts.append(r.start)
    if not args or not starts and all(a.role in {"时间", "发生时间"} for a in args):
        return None
    start = min(starts) if starts and len(starts) == len(args) else card.valid_from
    if tuple(args) == frame.arguments and start == card.valid_from:
        return card
    view = replace(frame, arguments=tuple(args))
    value = view.render()
    content = fact_text(dict(predicate=card.predicate, object=value, subject=card.subject, scope=card.scope,
                             assertion_type=card.assertion_type, condition=card.condition,
                             date=card.event_time, time_precision=card.time_precision))
    return replace(card, value=value, event=view, content=content, valid_from=start)
