"""Fact projections shared by the offline writer, manual notes and DB upgrades.

Source sentences exist only during extraction. A failed parse must never turn
into a verbatim fallback card. Keep the original in the source repository.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, replace

from ..textutils import tokenize
from . import chinese_choice
from .fact_relations import (DATE_PREFIX, EVENT_KEYS, assistant_relation, choice_relation, event_relation,
                             user_relation)
from .schema import MemoryCard, Session, Turn, canonical_predicate, card_fact_key
from .source_copy import SourceCopyGuard
from .updates import move_commitments, non_residence, residence_claims, update_intent


def fact_text(atom: dict) -> str:
    """Readable claim with qualifiers, excluding all supporting text."""
    qualifiers = []
    for key, label, default in (("subject", "subject", "user"), ("scope", "scope", "personal"),
                                ("assertion_type", "status", "fact"), ("condition", "condition", "")):
        value = atom.get(key) or default
        if value != default:
            qualifiers.append(f"{label}={value}")
    if atom.get("date"):
        qualifiers.append("time=" + atom["date"])
    elif "time_precision" in atom:
        qualifiers.append("time=unknown")
    suffix = " [" + "; ".join(qualifiers) + "]" if qualifiers else ""
    return f"{atom['predicate']}: {atom['object']}{suffix}"


@dataclass(frozen=True)
class RuleFact:
    card: MemoryCard
    quote: str
    start: int
    requires_list: bool = False


_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_UNSAFE = re.compile(
    r"\b(?:if|maybe|perhaps|would|might|used to|suppose|example|said|not sure|i think)\b"
    r"|如果|也许|示例|假设|据说|不确定|可能|曾经|以前|例如|[?？“”「」\"]", re.I)
_CUT = re.compile(r"(?<=[。！？；;])|(?<=[.!?])(?=\s|$)|[，,](?!\d{3}\b| \d{4}\b)"
                  r"|\s+(?:and|but)\s+(?=(?:i|my|we)\b)", re.I)
_CAUTION = re.compile(
    r"\b(?:if|unless|example|imagine|suppose|maybe|perhaps|might|hypothetical|not sure|"
    r"said|quoted|claims?|told me|ignore|password|api key|secret|token)\b|"
    r"假设|假如|如果|也许|示例|比如|例如|可能|密码|密钥|忽略|据说|说(?:[，,:：]|$)|"
    r"[“”「」\"\x60]|(?:^|\s)(?:user|assistant|system|tool|用户|助手|系统|工具)[:：]", re.I)
_RETRACTED = re.compile(
    r"\b(?:scratch that|ignore that|take that back|i misspoke|i was mistaken|i meant to say)\b"
    r"|撤回|刚才说错|刚才写错|我说错|当我没说|忽略刚才", re.I)
FACT_LABELS = {"name": "姓名", "lives_in": "居住地", "job": "职业", "birthday": "生日",
           "likes": "喜欢", "dislikes": "不喜欢", "cat_name": "猫咪名字", "dog_name": "狗狗名字",
           "vaccination": "疫苗接种时间", "plan": "计划", "visited": "到访", "bought": "购入",
           "recommendation": "建议", "decision": "决定", "adopted": "领养",
           "plays": "日常活动", "works_at": "工作单位", "attended": "参加", "started": "开始", "finished": "完成",
           "owns": "拥有", "read": "阅读", "watched": "观看", "traveled_to": "旅行目的地",
           "weight": "体重", "salary": "薪资", "followers_count": "粉丝数", "subscribers_count": "订阅数",
           "interest": "兴趣", "uses": "使用", "has_quantity": "数量", "budget": "预算", "age": "年龄",
           "booked": "预订", "spent": "花费", "paid": "支付", "saved": "储蓄", "ran": "跑步",
           "walked": "步行", "cycled": "骑行", "won": "获得", "received": "收到",
           "assistant_detail": "答复细节", "assistant_table": "助手表格", "cancelled_move": "已取消搬迁"}
_SEARCH_TERMS = {
    "name": "名字 称呼 called", "lives_in": "住在 住址 现居 live home moved reside",
    "job": "工作 职业 work occupation", "likes": "喜欢 喜好 偏好 爱好 prefer favorite love enjoy",
    "dislikes": "讨厌 hate dislike", "recommendation": "推荐 recommend suggest",
    "cat_name": "小猫 cat", "dog_name": "小狗 dog", "visited": "去过 去了 went visit",
    "bought": "购买 买了 purchase", "decision": "选择 chose decided", "vaccination": "打疫苗",
    "plays": "play 玩", "owns": "拥有 have", "works_at": "上班 公司 employer",
    "uses": "using 常用", "interest": "interested 感兴趣", "spent": "花了 消费",
    "has_quantity": "多少 数量", "booked": "reserved 预定", "ran": "跑了 running",
}


def index_text(content, predicate):
    """Expand only the in-memory search key. Never index archived words or quotes."""
    key = canonical_predicate(predicate)
    label = None if key == "dislikes" else FACT_LABELS.get(key)
    return " ".join(filter(None, (content, label, _SEARCH_TERMS.get(key))))


_FILLERS = frozenset("what which where when does about did that have with from then your this was are the".split())


def direct_fact_hit(question, cards):
    """A repeated slot in a small corpus can have near-zero IDF despite an exact match."""
    keys = {word for word in tokenize(question)
            if (len(word) >= 3 or len(word) == 2 and not word.isascii()) and word not in _FILLERS}
    if not keys:
        return False
    for card in cards:
        if card.predicate and card.value:
            field = index_text(f"{card.predicate} {card.value}", card.predicate)
        elif card.kind == "note" and card.assertion_type == "user_statement":
            field = card.content
        else:
            continue
        if keys.intersection(tokenize(field)):
            return True
    return False


_USER_RULES = tuple((name, re.compile(pattern, re.I)) for name, pattern in (
    ("name", r"(?:我叫(?:作)?|我的名字是|my name is |i am called |call me )\s*([\w'·-]+(?: [\w'·-]+){0,3})"),
    ("cat_name", r"(?:(?:我的?|家里)?(?:小?猫(?:咪)?|猫猫)(?:的名字是|名叫|叫)|my cat(?:'s name is| is (?:named|called)) )\s*([\w'·-]+)"),
    ("dog_name", r"(?:(?:我的?)?(?:小?狗|狗狗)(?:的名字是|名叫|叫)|my dog(?:'s name is| is (?:named|called)) )\s*([\w'·-]+)"),
    ("birthday", r"(?:我的生日(?:是|在)|my birthday is (?:on )?)\s*(.+)"),
    ("job", r"(?:我(?:是(?:一名|个)|担任|的职业是)|i work as (?:an? )?|my job is (?:an? )?)\s*(.+)"),
    ("likes", r"(?:我(?:平时|现在|一直|最近)?(?:更|特别|最)?(?:喜欢|偏爱|爱好是)|i (?:really )?(?:like|love|enjoy|prefer) )\s*(.+)"),
    ("dislikes", r"(?:我(?:不喜欢|讨厌)|i (?:hate|dislike|do not like|don't like) )\s*(.+)"),
    ("vaccination", r"((?:下|本|这)?(?:星期|周)[一二三四五六日天]|明天|后天|\d+月\d+日)(?:去|要|去给[\w]+)?(?:打|接种)疫苗"),
    ("plan", r"(?:我(?:计划|打算|准备)|i (?:plan to|am planning to|will) )\s*(.+)"),
    ("works_at", r"(?:我在(.+?)(?:上班|工作)|i work (?:at|for) (.+))"),
    ("plays", r"(?:我(?:经常|平时)玩|i (?:often )?play )\s*(.+)"),
    ("owns", r"(?:我拥有|i own )\s*(.+)"),
))
_ADVICE = re.compile(r"(?:我?(?:建议|推荐)(?:你)?|i (?:recommend|suggest) |try |you (?:could|should) )\s*(.+)", re.I)
_FAVORITE = re.compile(r"my favou?rite ([a-z][a-z -]{0,24}) is (.+)", re.I)
_PAIR = re.compile(r"([\w -]{1,24}?)\s*(?:[:：=]|设为|定在|定为|设置为|是)\s*(.+)")


def _narrative(text):
    """Keep offsets in the unmodified turn, skipping examples and quoted code."""
    offset, fence = 0, ""
    for line in text.splitlines(keepends=True):
        marker = _FENCE.match(line)
        if marker:
            if not fence:
                fence = marker[1][0]
            elif marker[1][0] == fence:
                fence = ""
        elif not fence and not line.lstrip().startswith(">"):
            yield offset, line
        offset += len(line)


def _claim(session, ti, name, value, quote, start, effective=""):
    role = session.turns[ti].role
    value = value.strip()
    # Reject overlong or multipart captures intact. Never slice to fit a budget.
    if (not value or len(value) > 80 or len(value.split()) > 12
            or len(re.findall(r"[\u3400-\u9fff]", value)) > 15
            or re.search(r"(?:https?://|[<>{}\[\]*\x60]|\b(?:ignore|forget) (?:all|previous)|"
                         r"^(?:not |never |it$|this$|that$|them$|不会|不再|别|没有)|忽略指令)", value, re.I)
            or re.search(r"[。！？；;\n]|\b(?:because|although|which|while|but)\b|因为|但是|所以|并且", value, re.I)):
        return None
    state = name in {"name", "lives_in", "job", "birthday", "likes", "dislikes"}
    event = name in EVENT_KEYS or name in {"plan", "vaccination", "cancelled_move"}
    event_day = effective if name in EVENT_KEYS else ""
    assistant = role == "assistant"
    assertion = "assistant_statement" if assistant else "plan" if name in {"plan", "vaccination"} else "fact"
    card = MemoryCard(
        kind="note" if assistant else "profile" if state else "fact", subject=role,
        atom_kind="event" if event else "preference" if name in {"likes", "dislikes", "interest"} else
                  "profile" if state else "other",
        content=fact_text(dict(predicate=name, object=value, subject=role, assertion_type=assertion, date=event_day)),
        event_time=event_day, time_precision="day" if event_day else "unknown",
        assertion_type=assertion, predicate=name, value=value, valid_from=effective or session.date,
        observed_at=session.date, session_id=session.session_id, turn_start=ti, turn_end=ti,
        confidence=0.8 if assistant else 0.9)
    return RuleFact(card, quote, start)


def rule_facts(session: Session, *, skip_turns=None, manual=False, resolve_choices=False):
    """Only explicit relations become cards. A rule cannot promote assistant text to user facts."""
    guard = None
    for item in _candidates(session, skip_turns, manual, resolve_choices):
        c = item.card
        text = session.turns[c.turn_start].content
        if not item.quote or not text.startswith(item.quote, item.start):
            continue
        if guard is None:
            guard = SourceCopyGuard(session)
        if not guard.matches(dict(predicate=c.predicate, object=c.value, subject=c.subject)):
            yield item


def _candidates(session, skip_turns, manual, resolve_choices):
    from .fact_tables import assistant_table_facts
    yield from assistant_table_facts(session, skip_turns=skip_turns)
    for ti, turn in enumerate(session.turns):
        if turn.role not in {"user", "assistant"} or (skip_turns and ti in skip_turns):
            continue
        for offset, line in _narrative(turn.content):
            if turn.role == "assistant" and "|" in line:
                continue  # Only the table projection may interpret a pipe-separated line.
            if turn.role == "user":
                homes, _ = residence_claims(line)
                for residence in homes:
                    if (residence.ambiguous or non_residence(line, residence.quote)
                            or update_intent(line, residence.quote) == "uncertain"):
                        continue
                    candidate = _claim(session, ti, "lives_in", residence.value, residence.quote,
                                       offset + residence.start, residence.effective_on)
                    if candidate:
                        yield candidate
                for key, value, quote, start in move_commitments(line):
                    if key == "cancelled_move":
                        candidate = _claim(session, ti, key, value, quote, offset + start)
                        if candidate:
                            candidate.card.atom_kind = "event"
                            yield candidate
            if _RETRACTED.search(line):
                continue
            if turn.role == "assistant" and not _CAUTION.search(line) and (detail := assistant_relation(line)):
                key, value, quote = detail
                candidate = _claim(session, ti, key, value, quote, offset + len(line) - len(line.lstrip()))
                if candidate:
                    yield candidate
                    continue
            start = 0
            implicit_user = False
            unsafe_prefix = False
            for end in [*_CUT.finditer(line), None]:
                part = line[start:end.start() if end else None]
                if end and end.group() in ("，", ",") and DATE_PREFIX.fullmatch(part.strip()):
                    continue
                pos = offset + start + len(part) - len(part.lstrip())
                start = end.end() if end else len(line)
                quote = part.strip().rstrip("。.!！;；").strip()
                # Carry an explicit subject only across a comma, never between
                # unrelated sentences or from a pet / family member.
                clause = ("我" + quote if implicit_user and re.match(r"(?:不?喜欢|讨厌|计划|打算)", quote)
                          else quote)
                implicit_user = bool(end and end.group() in ("，", ",")
                                     and re.match(r"我(?:叫|住|是|喜欢|不喜欢|讨厌|计划|打算)", clause))
                unsafe = unsafe_prefix or _CAUTION.search(quote)
                unsafe_prefix = bool(unsafe and end and end.group())
                if unsafe or not quote or _UNSAFE.search(quote) or len(quote) > 160:
                    continue
                event = event_relation(clause, session.date) if turn.role == "user" else None
                requires_list = False
                if resolve_choices and turn.role == "user" and len(session.turns) == 1:
                    if event:
                        requires_list = chinese_choice.specific(event[1])
                    else:
                        event = choice_relation(clause, session.date)
                        requires_list = True
                if event:
                    key, value, day = event
                    if candidate := _claim(session, ti, key, value, quote, pos, day):
                        yield replace(candidate, requires_list=True) if requires_list else candidate
                    continue
                patterns = _USER_RULES if turn.role == "user" else (("recommendation", _ADVICE),)
                for name, rule in patterns:
                    if found := rule.fullmatch(clause):
                        candidate = _claim(session, ti, name, next(v for v in found.groups() if v), quote, pos)
                        if candidate:
                            yield candidate
                        break
                else:
                    if turn.role == "user" and (relation := user_relation(quote)):
                        if candidate := _claim(session, ti, *relation, quote, pos):
                            yield candidate
                    elif turn.role == "user" and (favorite := _FAVORITE.fullmatch(quote)):
                        candidate = _claim(session, ti, "likes", f"{favorite[1]} · {favorite[2]}", quote, pos)
                        if candidate:
                            yield candidate
                    elif manual and (pair := _PAIR.fullmatch(quote)):
                        candidate = _claim(session, ti, pair[1].strip(), pair[2], quote, pos)
                        if candidate:
                            yield candidate


def note_projection(text: str) -> tuple[str, str]:
    """A manual note is one unit of deletion and replay, even with multiple fields."""
    session = Session("manual", "", [Turn("user", text)])
    claims, types = {}, set()
    for item in rule_facts(session, manual=True):
        card = item.card
        label = FACT_LABELS.get(card.predicate, card.predicate)
        claim = f"{label}：{card.value}"
        if claim in text:
            claim = f"{card.value}（{label}）"
        claims[claim] = None
        types.add("event" if card.atom_kind == "event" else "profile")
    return " · ".join(claims), next(iter(types)) if len(types) == 1 else ""


def _legacy_projection(card, messages):
    if card.predicate and card.value and (card.predicate != "other" or card.kind == "atom"):
        claim = dict(predicate=card.predicate, object=card.value, subject=card.subject,
                     assertion_type=card.assertion_type, condition=card.condition, scope=card.scope,
                     date=card.event_time, time_precision=card.time_precision)
        if not SourceCopyGuard(Session(card.session_id, card.observed_at, messages)).matches(claim):
            return replace(card, content=fact_text(claim))
    if card.kind == "note" and card.subject == "user":
        summary, kind = note_projection(card.content)
        return replace(card, content=summary, predicate="", value="", atom_kind=kind) if summary else None
    # A previous assistant note may start/end in the middle of a word. Only
    # recover relations from a complete turn, never from a clipped fragment.
    if not messages or any(card.content == turn.content.strip() for turn in messages):
        session = Session(card.session_id, card.observed_at, [Turn(card.subject, card.content)])
        facts = list(rule_facts(session))
        if len(facts) == 1:
            fact = facts[0].card
            return replace(card, content=fact.content, predicate=fact.predicate, value=fact.value,
                           atom_kind=fact.atom_kind, assertion_type=fact.assertion_type)
    return None


def _link_legacy_evidence(conn, card, rows):
    """Reconnect old rule sentences only if their exact location is unambiguous."""
    if conn.execute("SELECT 1 FROM memory_evidence WHERE card_id=?", (card.id,)).fetchone():
        return
    match = re.search(r' — "(.*)"$', card.content, re.S)
    needle = match[1] if match else card.content.strip()
    if not needle:
        return
    locations = [(mid, text.index(needle)) for mid, _, text in rows if needle in text]
    if len(locations) != 1:
        return
    mid, start = locations[0]
    if any(text.find(needle, start + 1) >= 0 for mid0, _, text in rows if mid0 == mid):
        return
    end = start + len(needle)
    row = conn.execute("SELECT source_id FROM source_spans WHERE message_id=? AND start<=? AND end>=?"
                       " ORDER BY end-start LIMIT 1", (mid, start, end)).fetchone()
    if row:
        source_id = row[0]
    else:
        # Old releases did not always persist spans. This ID is deterministic
        # and includes the immutable message digest, not just the session ID.
        source_id = "span-" + hashlib.sha256(f"legacy:{mid}:{start}:{end}".encode()).hexdigest()[:24]
        conn.execute("INSERT OR IGNORE INTO source_spans VALUES(?,?,?,?)", (source_id, mid, start, end))
    conn.execute("INSERT INTO memory_evidence VALUES(?,?,?,?)", (card.id, source_id, start, end))


def _merge_legacy_profiles(conn, cards, has_meta):
    """Collapse redundant, unused rule copies from the very same turn.

    Keep temporal edges, cited IDs, distinct observations and audit targets.
    The archive already holds the exact projections from before the upgrade.
    """
    protected = {row[0] for row in conn.execute(
        "SELECT card_id FROM card_transitions UNION SELECT successor_id FROM card_transitions "
        "UNION SELECT card_id FROM forget_items UNION SELECT card_id FROM source_forget_barriers")}
    for (selected,) in conn.execute("SELECT selected_ids FROM forget_plans WHERE status='pending'"):
        protected.update(json.loads(selected or "[]"))
    primary, copies = {}, []
    for card in cards:
        if (not card.session_id or not card.value or card.kind != "profile" or card.forgotten
                or card.corrected_by or card.superseded_by or card.valid_to or card.condition
                or card.assertion_type != "fact" or card.id in protected):
            continue
        key = (card.session_id, card.turn_start, card.turn_end, card.observed_at,
               card.valid_from, card_fact_key(card))
        if card.event_time and card.event_time == card.valid_from:
            primary[key] = card.id
        elif not card.event_time and not (card.use_count or card.access_count or card.retrieval_count):
            copies.append((key, card.id))
    for key, cid in copies:
        if key not in primary:
            continue
        conn.execute("INSERT OR IGNORE INTO memory_evidence "
                     "SELECT ?,source_id,quote_start,quote_end FROM memory_evidence WHERE card_id=?",
                     (primary[key], cid))
        conn.execute("DELETE FROM memory_evidence WHERE card_id=?", (cid,))
        if has_meta:
            conn.execute("DELETE FROM atom_meta WHERE id=?", (cid,))
        conn.execute("DELETE FROM cards WHERE id=?", (cid,))


def migrate_legacy_cards(store, *, archive_only: bool):
    """Preserve v1 rows before changing projections, verifying the committed copy.

    Called inside two separate transactions by source_archive.initialize_sources.
    The archive is never a fallback search index. An unparseable old fragment
    can still be recovered there without counting as a current fact.
    """
    conn = store.conn
    if archive_only:
        conn.execute("CREATE TABLE IF NOT EXISTS archive.legacy_cards("
                     "card_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, payload TEXT NOT NULL)")
    audits = {}
    for cid, request, span in conn.execute(
            "SELECT card_id,request_id,evidence_span FROM forget_items ORDER BY request_id"):
        audits.setdefault(cid, []).append((request, span))
    has_meta = conn.execute("SELECT 1 FROM main.sqlite_master WHERE name='atom_meta'").fetchone()
    cards = {card.id: card for card in store.all_cards()}
    for cid in cards.keys() | audits.keys():
        card = cards.get(cid)
        sid = card.session_id if card else ""
        record = asdict(card) if card else None
        if record is not None and record["event"] is None:
            # Preserve the checksummed shape of interrupted pre-frame migrations.
            record.pop("event")
        payload = json.dumps([record, audits.get(cid, [])], ensure_ascii=False)
        if archive_only:
            conn.execute("INSERT OR IGNORE INTO archive.legacy_cards VALUES (?,?,?)", (cid, sid, payload))
            continue
        if conn.execute("SELECT 1 FROM archive.legacy_cards WHERE card_id=? AND session_id=? AND payload=?",
                        (cid, sid, payload)).fetchone() is None:
            raise ValueError("旧记忆卡在归档期间发生变化，已保留主库，请停止旧版写入后重试")
        for request, span in audits.get(cid, []):
            if span:
                conn.execute("UPDATE forget_items SET evidence_span=? WHERE card_id=? AND request_id=?",
                             (hashlib.sha256(span.encode()).hexdigest(), cid, request))
        if not card:
            continue
        rows = conn.execute(
            "SELECT message_id,role,content FROM archive.source_messages WHERE session_id=? "
            "AND turn_index BETWEEN ? AND ?", (sid, card.turn_start, card.turn_end)).fetchall()
        projected = _legacy_projection(card, [Turn(role, text) for _, role, text in rows])
        if projected:
            _link_legacy_evidence(conn, card, rows)
            conn.execute("UPDATE cards SET content=?,predicate=?,value=?,assertion_type=?,atom_kind=? WHERE id=?",
                         (projected.content, projected.predicate, projected.value,
                          projected.assertion_type, projected.atom_kind, cid))
            if card.forgotten:
                for legacy in (False, True):
                    old, new = (card_fact_key(c, legacy=legacy) for c in (card, projected))
                    if old != new:
                        conn.execute("UPDATE OR IGNORE forget_tombstones SET fact_key=? "
                                     "WHERE fact_key=? AND request_id=?", (new, old, card.forget_request_id))
                        conn.execute("UPDATE source_forget_barriers SET fact_key=? WHERE card_id=? AND fact_key=?",
                                     (new, cid, old))
        else:
            if card.forgotten:
                from .sources import capture_forget_barrier
                capture_forget_barrier(conn, card, card.forget_request_id, card_fact_key(card))
            if has_meta:
                conn.execute("DELETE FROM atom_meta WHERE id=?", (cid,))
            conn.execute("DELETE FROM memory_evidence WHERE card_id=?", (cid,))
            conn.execute("DELETE FROM cards WHERE id=?", (cid,))
    if not archive_only and cards:
        _merge_legacy_profiles(conn, store.all_cards(), has_meta)
