"""A single, linked sentence for a failed detail question. Never search source text."""
from __future__ import annotations

import re

from lmem.textutils import tokenize
from .excerpts import SourceExcerpt
from .input_pipeline import estimate_tokens
from .timebase import parse_day, today_iso

_DETAIL = re.compile(
    r"多少|几[点号月天年次个张元万块公里份倍]|哪[天家位年月个款种]|何时|什么时候|具体|原话|原句|原文|"
    r"编号|单号|型号|金额|地址|价格|全名|叫什么|怎么说|提到的|说过的|"
    r"\b(?:how (?:many|much|long|far)|when|which|who|exact(?:ly)?|number|date|price|cost|"
    r"amount|model|name|address|handle|quote|wording|what did (?:I|you) (?:say|recommend|suggest))\b", re.I)
_GENERIC = set(tokenize("when which what how many much often could would should name model tell more "
                        "first last time times days weeks month years total previous current mentioned "
                        "start started took work recommend suggest ever other recently conversation "
                        "have that with from about just said mention please exact this before they there "
                        "your you our was are did can give remind number detail specific recall remember"))
_ZH_GENERIC = re.compile(r"具体|之前|当时|刚才|上次|那个|这个|多少|什么|哪个|几月|哪天|时候|原文|原话|"
                         r"原句|提到|告诉|记得|帮我|请问|可以|一下|我们|我的|说过|怎么|推荐")
_END = re.compile(r"[。！？!?]+[”’」』]*|\.(?=\s|$)|[\r\n]+")
_QUANTITY = re.compile(r"多少|几[万次个张元块公里份倍]|价格|金额|\b(?:how (?:many|much|long|far)|price|cost|amount)\b", re.I)
_NUMBER = re.compile(r"\d|[零一二三四五六七八九十百千万两半]|"
                     r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twice|triple|half|dozen)\b", re.I)
_MAX_TOKENS = 160


def _terms(text):
    pieces = _ZH_GENERIC.split(text)
    return {t for p in pieces for t in tokenize(p) if not t.isnumeric() and t not in _GENERIC
            and (len(t) >= 4 or not t.isascii() and len(t) == 2)}


def _sentence(text, start, end, overlap, question):
    """Use the cited sentence, or a directly adjacent detail about the same object."""
    if not 0 <= start < end <= len(text):
        return None
    left = 0
    matches = []
    numeric = _QUANTITY.search(question)
    previous_anchored = False
    for right in [m.end() for m in _END.finditer(text)] + [len(text)]:
        anchored = left < end and right > start
        # Evidence offsets often end before the closing punctuation. Track
        # adjacent sentences by their boundaries, not by exact offset equality.
        if left >= end and not (numeric and previous_anchored):
            break
        sentence = text[left:right].strip()
        if (anchored or numeric and previous_anchored) and sentence and len(sentence) <= 480:
            if (estimate_tokens(sentence) <= _MAX_TOKENS and overlap & _terms(sentence)
                    and (not numeric or _NUMBER.search(sentence))):
                begin = text.index(sentence, left, right)
                matches.append((sentence, begin, begin + len(sentence)))
        previous_anchored = anchored
        left = right
    return max(matches, key=lambda m: len(_terms(question) & _terms(m[0])), default=None)


def _eligible(conn, mid, sid, turn, visible):
    # A quotation can support several different facts. A hidden neighbour can
    # invalidate its entire message, including old cards with no explicit links.
    ids = conn.execute(
        "SELECT e.card_id FROM memory_evidence e JOIN source_spans s USING(source_id)"
        " WHERE s.message_id=? UNION SELECT c.id FROM cards c WHERE c.session_id=?"
        " AND c.turn_start<=? AND c.turn_end>=?", (mid, sid, turn, turn))
    return all(cid in visible for cid, in ids)


def still_visible(repository, card_id, ref):
    """Revalidate after each network boundary without consulting a different message."""
    store = repository.store
    with store.read_snapshot():
        current = store.conn.execute(
            "SELECT 1 FROM source_heads WHERE session_id=? AND revision_id=?",
            (ref["session_id"], ref["revision_id"])).fetchone()
        if not current or not repository.recallable(ref["message_id"]):
            return False
        visible = {card.id for card in store.candidate_cards("CURRENT")}
        return card_id in visible and _eligible(
            store.conn, ref["message_id"], ref["session_id"], ref["turn_index"], visible)


def linked_sentence(repository, question, cards, *, as_of, conversation_id=""):
    """Find a precise fact match BEFORE reading a body. Never fall back to a global scan."""
    if repository.derived_only or not _DETAIL.search(question):
        return None
    terms = _terms(question)
    choices = []
    for i, card in enumerate(cards[:5]):
        overlap = terms & _terms(card.value or card.content)
        if overlap and card.kind != "source_excerpt":
            choices.append((i, card, overlap))
    if not choices:
        return None
    store = repository.store
    cutoff = parse_day(as_of or today_iso())
    if cutoff is None:
        return None
    with store.read_snapshot():
        # Recheck after the reader's first answer. Even historical questions may
        # not resurrect quotations linked to invalid, corrected or forgotten facts.
        visible = {c.id: c for c in store.candidate_cards("CURRENT")}
        for i, card, overlap in sorted(choices, key=lambda item: -len(item[2])):
            current = visible.get(card.id)
            if not current or current.version != card.version or not current.active_at(cutoff.isoformat()):
                continue
            refs = store.conn.execute(
                "SELECT m.message_id,m.session_id,m.turn_index,m.role,m.date,r.revision_id,"
                "e.quote_start,e.quote_end FROM memory_evidence e JOIN source_spans s USING(source_id)"
                " JOIN source_messages m ON m.message_id=s.message_id JOIN source_heads h USING(session_id)"
                " JOIN source_revisions r ON r.revision_id=h.revision_id"
                " WHERE e.card_id=? AND m.session_id=? AND m.role IN ('user','assistant')"
                " AND (?='' OR r.conversation_id=?) AND json_extract(r.message_ids,'$['||m.turn_index||']')=m.message_id"
                " ORDER BY m.date DESC,m.turn_index DESC,e.quote_start LIMIT 4",
                (card.id, card.session_id, conversation_id, conversation_id))
            for mid, sid, turn, role, day, revision, start, end in refs:
                if (role != ('assistant' if card.is_assistant_statement else 'user')
                        or not parse_day(day) or parse_day(day) > cutoff
                        or not _eligible(store.conn, mid, sid, turn, visible)):
                    continue
                text = repository.recallable_content(mid)
                if not text:
                    continue
                hit = _sentence(text, start, end, overlap, question)
                if hit is None:
                    return None  # Do not walk progressively less relevant messages.
                sentence, begin, finish = hit
                if sentence in card.content:
                    return None
                ref = dict(message_id=mid, revision_id=revision, session_id=sid, date=day,
                           role=role, turn_index=turn, start=begin, end=finish)
                return i, SourceExcerpt(id=card.id, kind="source_excerpt", content=sentence,
                    session_id=sid, subject=role, assertion_type=role + "_statement", valid_from=day,
                    observed_at=day, turn_start=turn, turn_end=turn, source_ref=ref, retrieval_mode="on_demand")
    return None
