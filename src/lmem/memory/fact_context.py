"""Recent derived facts for resolving references while writing a conversation.

These are hints, never quotations or evidence for a new statement. Only the
caller sees card IDs. A selected hint must be revalidated before publication.
"""
from __future__ import annotations

import json
import re
import unicodedata

from .events import _ORDINALS, option_label, requested_items, valid_ordinal
from .grounding import validated_time
from .input_pipeline import estimate_tokens
from .sources import capture_horizon
from .schema import (CARD_COLUMNS, MemoryCard, Session, canonical_predicate,
                     card_fact_key, legacy_tombstone_match)
from .timebase import parse_day


# Exclude display text, which may contain an old excerpt in a migrated space.
_FIELDS = ",".join("''" if name == "content" else "c." + name for name in CARD_COLUMNS)

# An argument can become the actor of a later statement. Only unambiguous
# participant roles are eligible. A month, price, colour or place could
# accidentally share a spelling with a name.
_PARTICIPANTS = frozenset((
    "person", "participant", "agent", "operator", "owner", "host", "organizer",
    "sender", "recipient", "giver", "receiver", "buyer", "seller", "borrower",
    "lender", "renter", "tenant", "landlord", "driver", "author", "speaker",
    "当事人", "参与人", "参与者", "经办人", "负责人", "所有人", "主人", "组织者",
    "寄件人", "发件人", "收件人", "赠与人", "接收人", "买家", "卖家", "借款人",
    "借用人", "出借人", "承租人", "出租人", "房东", "司机", "作者", "发言人",
    "付款人", "收款人", "签收人", "收货人", "退还人", "归还人", "领用人", "接收方",
    "联系人", "委托人", "受托人", "人物", "操作人", "报名人", "保管人", "交付人",
))

_NON_NAMES = frozenset({
    "", "user", "assistant", "i", "you", "we", "they", "me", "us", "them", "he", "she", "it",
    "her", "him", "myself", "someone", "somebody", "unknown", "用户", "助手", "我们", "你们", "他们",
    "她们", "它们", "大家", "对方", "某人", "未知",
})


def _identity(value):
    """Case and whitespace may vary. Hyphens, initials and accents are significant."""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


_GROUP = re.compile(
    r"\b(" + "|".join(_ORDINALS) + r"|\d{1,2}(?:st|nd|rd|th))\s+(?:group|section)\b"
    r"|\b(?:group|section)\s*#?(\d{1,2})\b|第\s*([一二三四五六七八九十]|\d{1,2})\s*[组組]", re.I)
# A group reference outside the supported grammar must not select a flat list.
_GROUP_CUE = re.compile(r"\b(?:groups?|sections?)\b|第\s*\w+\s*[组組]", re.I)
# Questions can mention a party size or a group activity. Require a selector
# next to the section noun before rejecting a read for an unknown group.
_READ_GROUP_CUE = re.compile(
    r"\b(?:groups?|sections?)\b\s*(?:#|\d|[a-z]\b)"
    r"|\b(?:last|eleventh|twelfth|\w+(?:teenth|tieth)|\d+(?:st|nd|rd|th))\s+(?:groups?|sections?)\b"
    r"|(?:第\s*[\d一二三四五六七八九十百零〇两a-z]+|最后\s*一)\s*[组組]", re.I)


def _referenced_group(session: Session) -> int | None:
    if len(session.turns) != 1 or session.turns[0].role != "user":
        return None
    return referenced_group(session.turns[0].content)


def referenced_group(text: str, *, reject_unknown: bool = False) -> int | None:
    """Return a unique section number, None for no selection and 0 for invalid input."""
    text = unicodedata.normalize("NFKC", text).casefold()
    hits = list(_GROUP.finditer(text))
    if len(hits) != 1:
        return 0 if reject_unknown and (hits or _READ_GROUP_CUE.search(text)) else None
    match = hits[0]
    if reject_unknown:
        # One valid match must not hide a second, unresolved section.
        tail = text[match.end():]
        if (_READ_GROUP_CUE.search(text[:match.start()]) or _READ_GROUP_CUE.search(tail)
                or re.match(r"\s*(?:and|or|[,/&–-])\s*#?\d+\b", tail)):
            return 0
    english, number, chinese = match.groups()
    if not valid_ordinal(english):
        return 0
    if english in _ORDINALS:
        return 1 + _ORDINALS.index(english)
    if chinese and not chinese.isdecimal():
        return 1 + "一二三四五六七八九十".index(chinese)
    return int(number or chinese or english[:-2])


def direct_list_choice(value: str, dated: bool) -> bool:
    """A complete object reference, without a role change or a modifier.

    A named group is optional in a single numbered list. Resolution of the
    requested position still needs a verified pointer in followup_facts.
    """
    from .events import _POSITION, _relative

    value = " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    position, group = _POSITION.search(value), _GROUP.search(value)
    if not position or not valid_ordinal(position[1]) or (group and not valid_ordinal(group[1])):
        return False
    if group and group.start() < position.start():
        return (not group.start() and value[group.end():position.start()].strip() in {"", "的"}
                and position.end() == len(value))
    if value[:position.start()].strip() not in {"the", ""}:
        return False
    if group:
        prep = value[position.end():group.start()].strip().removesuffix(" the")
        if prep not in {"in", "of", "from"}:
            return False
    suffix = value[(group or position).end():].strip()
    if not suffix:
        return True
    offset = _relative(suffix)
    return bool(not dated and offset and offset[0] == "day" and offset[1] < 0)


def carried_entities(atom, episode, context):
    """Identify complete entity labels imported from old facts without a handle.

    This only recovers provenance. Never copy a missing value into the claim.
    A shared word, a numeric coincidence or an entity named anew is insufficient.
    """
    def tokens(value):
        value = unicodedata.normalize("NFKC", value).casefold()
        value = re.sub(r"([\u3400-\u9fff])", r" \1 ", value)
        return " " + " ".join(re.findall(r"\w+", value)) + " "

    claim = "\n".join(tokens(atom.get(k) or "") for k in ("subject", "object", "condition"))
    actor = _identity(atom.get("subject") or "")
    source = "\n".join(tokens(s.text) for s in [*episode.context_spans, *episode.spans])
    for pair in context:
        fact = json.loads(pair[1])
        labels = [fact["value"].partition("|")[0], fact["subject"]]
        if actor not in _NON_NAMES:
            for argument in fact.get("fields", ()):
                role, sep, value = argument.partition("=")
                if sep and role.strip().casefold() in _PARTICIPANTS and _identity(value) == actor:
                    labels.append(value)
        # A reply's topic is not its only entity. Keep list entries distinct
        # when the next turn refers to one of the alternatives by position.
        for position, item in enumerate(fact.get("items", ()), 1):
            if item:
                if "group" in fact:
                    labels.append(item.partition(" / ")[0])
                    continue
                entry = option_label(item, position) or item
                labels.append(re.split(r"\s+\|\s+|\s+[—–=]\s+|[:：]\s*", entry, maxsplit=1)[0])
        for label in labels:
            name = tokens(label)
            if (name.strip() in {"user", "assistant"} or sum(c.isalpha() for c in name) < 2
                    or name in source or name not in claim):
                continue
            yield name, pair


def _tombstoned(conn, card, observed):
    """Mirror the write barrier without mutating its replay counters."""
    predicate = canonical_predicate(card.predicate)
    keys = (card_fact_key(card), card_fact_key(card, legacy=True))
    rows = conn.execute(
        "SELECT fact_key,forgotten_date,value FROM forget_tombstones WHERE fact_key IN (?,?)"
        " OR (match_version=1 AND predicate=? AND subject=? AND scope=? AND assertion_type=? AND condition=?)",
        (*keys, predicate, card.subject, card.scope, card.assertion_type, card.condition))
    for key, day, value in rows:
        if key in keys or legacy_tombstone_match(predicate, value, card.value):
            cutoff = parse_day(day)
            if cutoff is None or observed <= cutoff:
                return True
    return False


def _speaker(conn, card, conversation, horizon, cutoff):
    # Check every dependency, including supporting turns. A surviving primary
    # offset cannot make a forgotten or amended antecedent safe to reuse.
    refs = conn.execute(
        "SELECT m.session_id,m.turn_index,m.role,r.rowid,r.conversation_id,r.date,"
        " json_extract(r.message_ids,'$['||m.turn_index||']')=m.message_id"
        " AND m.conversation_id=r.conversation_id AND m.date=r.date,"
        " EXISTS (SELECT 1 FROM source_forget_barriers b WHERE b.message_id=s.message_id),"
        " e.quote_start>=s.start AND e.quote_end<=s.end AND e.quote_start<e.quote_end"
        " FROM memory_evidence e LEFT JOIN source_spans s USING(source_id)"
        " LEFT JOIN source_messages m USING(message_id)"
        " LEFT JOIN source_heads h ON h.session_id=m.session_id"
        " LEFT JOIN source_revisions r ON r.revision_id=h.revision_id AND r.session_id=h.session_id"
        " WHERE e.card_id=?", (card.id,))
    speaker = None
    for sid, turn, role, row, conv, day, current, blocked, valid in refs:
        # Repetitions can add offsets to an existing card. They are valid
        # only when those repetitions also precede the target write.
        if (not current or not valid or blocked or conv != conversation
                or (horizon is not None and row >= horizon)
                or day > cutoff or role not in {"user", "assistant"}):
            return None
        if sid == card.session_id and turn == card.turn_start:
            speaker = role
    return speaker


def select_reply_cards(store, candidates, conversation_id, cutoff, visible_ids, *, compare=False, recent=True):
    """Bind visible list cards to their reply turns before testing individual slots.

    Rank by capture order within a day, never by retrieval score. A failed
    provenance check on a selected turn must not promote an older reply.
    """
    count = 2 if compare else 1
    with store.read_snapshot():
        conn = store.conn
        # Inspect only topic and turn metadata from the same visibility pool
        # used for ranking. A newer reply might be outside the lexical top k.
        topics = {c.event.focus.casefold() for c in candidates}
        rows = conn.execute(
            "SELECT c.session_id,c.turn_start,json_extract(c.event_data,'$.focus'),"
            " r.date,r.rowid,r.conversation_id FROM json_each(?) v JOIN cards c ON c.id=v.value"
            " LEFT JOIN source_heads h ON h.session_id=c.session_id"
            " LEFT JOIN source_revisions r ON r.session_id=h.session_id AND r.revision_id=h.revision_id"
            " WHERE c.assertion_type='assistant_statement' AND c.forget_request_id IS NULL"
            " AND json_valid(c.event_data) AND json_array_length(c.event_data,'$.items')>0",
            (json.dumps(list(visible_ids or ())),))
        turns = {}
        for sid, turn, topic, day, row, conv in rows:
            if not topic or topic.casefold() not in topics:
                continue
            if row is None:
                # Standalone cards in legacy stores can still answer an
                # unqualified host lookup, never a recent-turn reference.
                if not conversation_id:
                    turns[sid, turn] = ("", -1, None)
            elif day <= cutoff and (not conversation_id or conv == conversation_id):
                turns[sid, turn] = (day, row, conv)
        # A host without a conversation cannot choose between possible referents.
        if len(turns) < count or (not conversation_id and len(turns) != count):
            return []
        chosen = sorted(turns, key=lambda k: (*turns[k][:2], k[1]), reverse=True)[:count]
        conversation = turns[chosen[0]][2]
        if any(turns[k][2] != conversation for k in chosen):
            return []
        selected = [c for c in candidates if (c.session_id, c.turn_start) in chosen]
        if len({(c.session_id, c.turn_start) for c in selected}) != count:
            return []
        if conversation is None:
            return selected if not recent and not compare else []
        # A hidden reply is absent from retrieval. Check only its metadata:
        # never let a missing side of a comparison promote an earlier list.
        oldest = chosen[-1]
        if (recent or compare) and conn.execute(
                "SELECT 1 FROM source_forget_barriers b JOIN source_messages m USING(message_id)"
                " JOIN source_heads h ON h.session_id=m.session_id"
                " JOIN source_revisions r ON r.session_id=h.session_id AND r.revision_id=h.revision_id"
                " WHERE r.conversation_id=? AND m.role='assistant' AND r.date<=?"
                " AND (r.date,r.rowid,m.turn_index)>(?,?,?)"
                " AND json_extract(r.message_ids,'$['||m.turn_index||']')=m.message_id LIMIT 1",
                (conversation, cutoff, *turns[oldest][:2], oldest[1])).fetchone():
            return []
        if any(c.forgotten or _speaker(conn, c, conversation, None, cutoff) != "assistant"
               for c in selected):
            return []
        return selected


def _render(card, speaker, cutoff, *, section=None, followup=""):
    from .chinese_choice import compatible

    data = dict(day=card.observed_at, speaker=speaker, subject=card.subject,
                predicate=card.predicate, value=card.value)
    if card.event:
        data["value"] = card.event.focus
        if card.event.items:
            data["items"] = card.event.items
        if card.event.group:
            position, total = card.event.group
            data["group"] = {"position": position, "total": total}
        if section is not None:
            position, total = section
            names = card.event.section_labels[position - 1]
            if not any(names) or not compatible(followup, card.event.focus, names):
                return ""
            data.update(group={"position": position, "total": total}, items=names)
            mentioned = requested_items(followup, len(names))
            if any(not 1 <= i <= len(names) or not names[i - 1] for i in mentioned):
                return ""
            if len(mentioned) == 1:
                i, = mentioned
                data["mentioned_item"] = dict(position=i, label=names[i - 1])
        if card.event.arguments:
            data["fields"] = [arg.render() for arg in card.event.arguments]
    if card.scope != "personal":
        data["scope"] = card.scope
    if card.assertion_type != "fact":
        data["assertion"] = card.assertion_type
    if card.condition:
        data["condition"] = card.condition
    if card.event_time:
        time, precision = validated_time(card.event_time, card.time_precision)
        if not time or (time > cutoff[:len(time)] and card.assertion_type not in ("plan", "conditional")):
            return ""
        data.update(time=time, precision=precision)
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def _latest_assistant_turn(conn, params):
    """Use revision order and speaker metadata, even for expired or forgotten turns."""
    return conn.execute(
        "SELECT r.rowid, (SELECT MAX(t.key) FROM json_each(r.message_ids) t"
        " JOIN source_messages m ON m.message_id=t.value AND m.session_id=r.session_id"
        " WHERE m.role='assistant' AND m.turn_index=t.key) AS last_reply"
        " FROM source_revisions r JOIN source_heads h USING(revision_id,session_id)"
        " WHERE r.conversation_id=? AND r.session_id<>? AND r.date<=? AND (? IS NULL OR r.rowid<?)"
        " AND last_reply IS NOT NULL"
        " ORDER BY r.date DESC,r.rowid DESC LIMIT 1", params).fetchone()


def latest_reply_key(store, session: Session) -> tuple[str, str, int] | None:
    """Identify the actual last reply before filtering. Never skip a hidden reply."""
    with store.read_snapshot():
        conn = store.conn
        horizon = capture_horizon(conn, session)
        last = _latest_assistant_turn(conn, (session.conversation_id, session.session_id,
                                             session.date, horizon, horizon))
        if not last:
            return None
        row, turn = last
        return conn.execute(
            "SELECT session_id,revision_id,? FROM source_revisions r WHERE rowid=?"
            " AND NOT EXISTS (SELECT 1 FROM source_forget_barriers b"
            " WHERE b.message_id=json_extract(r.message_ids,?))", (turn, row, f"$[{turn}]")).fetchone()


def short_user_followup(session: Session, *, numbered: bool = False) -> bool:
    from .events import _POSITION

    if len(session.turns) != 1 or session.turns[0].role != "user":
        return False
    text = session.turns[0].content
    return (not numbered or _POSITION.search(text) is not None) and estimate_tokens(text) <= 120


def followup_facts(store, session: Session) -> list[tuple[str, str]]:
    """Give a short user follow-up room for the *whole* immediately preceding reply."""
    if short_user_followup(session):
        return recent_facts(store, session, max_tokens=640, reply_reserve=280)
    return recent_facts(store, session)


def recent_facts(store, session: Session, *, max_tokens: int = 360,
                 reply_reserve: int = 0) -> list[tuple[str, str]]:
    """Return bounded (card ID, JSON line) pairs, oldest first, with no raw text.

    A date alone cannot order retries on the same day. Once the target exists,
    freeze the horizon at its first capture, even if it has since been edited.
    The optional reserve is inside max_tokens. Older hints cannot spend it.
    """
    cutoff = parse_day(session.date)
    if not (session.conversation_id or "").strip() or not cutoff or max_tokens <= 0:
        return []
    with store.read_snapshot():
        conn = store.conn
        horizon = capture_horizon(conn, session)
        # Separate bounded pools keep a long series of suggestions from
        # pushing the user's most recent subject out of the candidate set.
        query = (
            f"SELECT r.date,r.rowid,c.turn_start,c.rowid,{_FIELDS} FROM source_revisions r"
            " JOIN source_heads h USING(revision_id,session_id) JOIN cards c ON c.session_id=h.session_id"
            " WHERE r.conversation_id=? AND r.session_id<>? AND r.date<=? AND (? IS NULL OR r.rowid<?)"
            " AND c.kind IN ('atom','profile','fact','note') AND c.forget_request_id IS NULL"
            " AND c.subject<>'' AND c.predicate<>'' AND c.value<>'' AND c.assertion_type<>'unresolved'"
            " AND (c.assertion_type='assistant_statement')=?"
            " ORDER BY r.date DESC,r.rowid DESC,c.turn_start DESC,c.rowid DESC LIMIT 16")
        params = (session.conversation_id, session.session_id, cutoff.isoformat(), horizon, horizon)
        candidates = [row for assistant in (False, True) for row in conn.execute(query, (*params, assistant))]
        reserve = min(max_tokens, max(0, reply_reserve))
        group = _referenced_group(session) if reserve else None
        ordinary = max_tokens - reserve
        previous = None
        if reserve:
            # Find the actual previous turn, even if the last write produced
            # no cards. Revision metadata has no conversation body.
            previous = conn.execute(
                "SELECT r.rowid,json_array_length(r.message_ids)-1 FROM source_revisions r"
                " JOIN source_heads h USING(revision_id,session_id)"
                " WHERE r.conversation_id=? AND r.session_id<>? AND r.date<=? AND (? IS NULL OR r.rowid<?)"
                " ORDER BY r.date DESC,r.rowid DESC LIMIT 1", params).fetchone()
        # Positions belong to the latest assistant turn, including an empty
        # or forgotten extraction. An older short list might otherwise fit
        # the ordinary allowance and silently replace the missing reply.
        latest_reply = None
        positional = set()
        grouped = {}
        options = []
        seen = set()
        for day, revision, turn, _, *fields in sorted(candidates, reverse=True):
            card = MemoryCard.from_row(fields)
            observed = parse_day(card.observed_at)
            if (not observed or observed > cutoff or observed != parse_day(day)
                    or (card.valid_from and not parse_day(card.valid_from))
                    or not card.active_at(cutoff) or card.current_status(cutoff.isoformat()) != "active"
                    or _tombstoned(conn, card, observed)):
                continue
            speaker = _speaker(conn, card, session.conversation_id, horizon, cutoff.isoformat())
            if not speaker:
                continue
            section = None
            if reserve and speaker == "assistant" and card.event and card.event.layout:
                total = len(card.event.layout)
                if total == 1:
                    if (group is not None or len(session.turns) != 1
                            or session.turns[0].role != "user"):
                        continue
                    followup = session.turns[0].content
                    if requested_items(followup, len(card.event.layout[0])):
                        if (previous != (revision, turn)
                                or _GROUP_CUE.search(unicodedata.normalize("NFKC", followup))):
                            continue
                        section = (1, 1)
                elif not group or not 1 <= group <= total:
                    continue
                else:
                    section = (group, total)
            if section:
                line = _render(card, speaker, cutoff.isoformat(), section=section,
                               followup=session.turns[0].content)
            else:
                line = _render(card, speaker, cutoff.isoformat())
            if not line or line in seen:
                continue
            cost = estimate_tokens(line + "\n")
            if reserve and speaker == "assistant" and card.event and card.event.items:
                if latest_reply is None:
                    latest_reply = (previous if previous == (revision, turn)
                                    else _latest_assistant_turn(conn, params))
                if latest_reply != (revision, turn):
                    continue
                positional.add(card.id)
                if section or card.event.group:
                    grouped[card.id] = section or card.event.group
            elif cost > ordinary:
                continue  # Never split an attribute or its qualifier.
            seen.add(line)
            options.append((card.id, line, speaker, cost))
    # Preserve one user fact. An oversized reply must not cause an older
    # list to occupy its place when the user refers to a choice by position.
    first = next(((cid, cost) for cid, _, role, cost in options if role == "user"), None)
    chosen = {first[0]} if first else set()
    remaining = ordinary - (first[1] if first else 0)
    target = positional
    if positional:
        if group is not None:
            target = {cid for cid, (pos, _) in grouped.items() if pos == group}
        elif any(total > 1 for _, total in grouped.values()):
            target = set()  # The other group may already have expired or been forgotten.
    reply_cost = sum(cost for cid, _, _, cost in options if cid in target)
    # Two separately extracted lists cannot be combined into one ordinal
    # sequence. The model cannot reliably reconstruct which one came first.
    allowance = remaining + (reserve if latest_reply == previous else 0)
    withheld = len(target) > 1 or reply_cost > allowance
    if not withheld:
        chosen.update(target)
        remaining = max(0, remaining - reply_cost)
    for cid, _, role, cost in options:
        if cid in chosen or (positional and role == "assistant"):
            continue
        if cost <= remaining:
            chosen.add(cid)
            remaining -= cost
    return [(cid, line) for cid, line, _, _ in reversed(options) if cid in chosen]
