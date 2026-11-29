"""Bounded, query-ranked quotations from an explicitly readable source archive."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import re
from typing import NamedTuple

from .input_pipeline import estimate_tokens
from .schema import MemoryCard
from .store import _BM25
from .timebase import normalize_day_strict, parse_day


MAX_EXCERPTS = 6
MAX_CONFIGURED_EXCERPTS = 14
MAX_FUSED_EXCERPTS = 16
MAX_CHARS = 480
MAX_TOKENS = 200
_WORKING_TURNS = 6
_WORKING_EXCERPTS = 2
_STOP = set("a an and are as at be been by can could did do does for from had has have "
            "how i in is it me my of on or our should that the their them then there they "
            "this to was we were what when where which who why will with would you your".split())
_ZH_STOP = re.compile(r"什么时候|是多少|是什么|有哪些|什么|哪些|哪个|如何|怎么|请问|我的|我|的|了|吗|呢")


@dataclass
class SourceExcerpt(MemoryCard):
    source_ref: dict = field(default_factory=dict)
    retrieval_mode: str = "bm25"
    working: bool = False

    def brief(self, cite=None):
        return {**super().brief(cite), "source_refs": [dict(self.source_ref)],
                "retrieval_mode": self.retrieval_mode}


class _Document(NamedTuple):
    id: str
    content: str


def _ranges(content):
    """Overlapping contiguous windows with exact offsets, including unspaced CJK."""
    start = 0
    while start < len(content):
        end = min(len(content), start + MAX_CHARS)
        if estimate_tokens(content[start:end]) > MAX_TOKENS:
            lo, hi = start + 1, end
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if estimate_tokens(content[start:mid]) <= MAX_TOKENS:
                    lo = mid
                else:
                    hi = mid - 1
            end = lo
        if end < len(content):
            tail = start + 2 * (end - start) // 3
            boundaries = list(re.finditer(r"[.!?。！？](?=\s|[^\x00-\x7f])|\n|\s", content[tail:end]))
            if boundaries:
                end = tail + boundaries[-1].end()
        if content[start:end].strip():
            yield start, end
        if end == len(content):
            break
        start = max(start + 1, end - min(64, (end - start) // 5))


def _partial_message(text, query):
    """Choose a real subspan of a one-message history, omitting at least one word."""
    units = list(re.finditer(r"[a-zA-Z0-9]+|[^\W_]", text))
    if len(units) < 2:
        return None
    omit = max(1, len(units) // 5)
    ranges = [(units[omit].start(), len(text)), (0, units[-omit - 1].end())]
    terms = set(re.findall(r"[a-zA-Z0-9]+|[^\W_]", query.casefold())) - _STOP
    return max(ranges, key=lambda r: len(terms & set(
        re.findall(r"[a-zA-Z0-9]+|[^\W_]", text[r[0]:r[1]].casefold()))))


def retrieve_excerpts(repository, query, visible_ids, cutoff, *, limit=MAX_EXCERPTS,
                      embedder=None, dense_requested=False, avoid_full_sessions=False,
                      ranking="passage", working_conversation_id=""):
    """Rank eligible windows with the space's configured embedding model and BM25."""
    if repository.derived_only:
        raise ValueError("Source excerpts require archive storage")
    if ranking not in {"passage", "dialogue", "dialogue_fused"}:
        raise ValueError(f"Unknown excerpt ranking: {ranking}")
    fused = ranking == "dialogue_fused"
    limit = min(limit, MAX_FUSED_EXCERPTS if fused else MAX_CONFIGURED_EXCERPTS)
    avoid_full_sessions = avoid_full_sessions or fused or limit > MAX_EXCERPTS
    words = re.sub(r"[a-zA-Z]+", lambda m: " " if m[0].lower() in _STOP else m[0], query)
    words = _ZH_STOP.sub(" ", words).strip()
    trace = dict(mode="empty", candidates=0, lexical_hits=0, dense_hits=0, bm25_top=0.0,
                 cos_top=0.0, dense_error="", embedder=getattr(embedder, "name", ""))
    if not re.search(r"\w", words) or limit <= 0:
        return [], trace
    cutoff = parse_day(normalize_day_strict(cutoff))
    windows, docs = {}, []
    working_messages = {}
    message_counts = defaultdict(int)
    store = repository.store
    with repository._message_filter(include_archived_replays=True) as blocked:
        # Evaluate every card linked to a quotation, including contextual evidence
        # for a card written in a different session. Older/imported cards can lack
        # evidence links, in which case the declared turn range is authoritative.
        hidden_messages, hidden_ranges = set(), defaultdict(list)
        linked = set()
        for cid, mid in store.conn.execute(
                "SELECT e.card_id,s.message_id FROM memory_evidence e JOIN source_spans s USING(source_id)"
                " JOIN cards c ON c.id=e.card_id"):
            linked.add(cid)
            if cid not in visible_ids:
                hidden_messages.add(mid)
        for cid, sid, begin, finish in store.conn.execute(
                "SELECT id,session_id,turn_start,turn_end FROM cards"):
            if cid not in visible_ids and cid not in linked:
                hidden_ranges[sid].append((begin, finish))
        rows = store.conn.execute(
            "SELECT m.message_id,m.session_id,m.date,m.turn_index,m.role,m.content,r.revision_id,"
            "r.conversation_id,r.rowid "
            "FROM source_heads h JOIN source_revisions r ON r.revision_id=h.revision_id "
            "JOIN json_each(r.message_ids) j JOIN source_messages m ON m.message_id=j.value "
            "WHERE m.session_id=h.session_id AND m.role IN ('user','assistant') "
            "ORDER BY m.date,m.session_id,m.turn_index")
        for mid, sid, day, turn, role, content, revision, conversation, revision_order in rows:
            if not content or not content.strip():
                continue
            message_counts[sid] += 1
            observed = parse_day(normalize_day_strict(day))
            if (not cutoff or not observed or observed > cutoff or mid in hidden_messages
                    or any(a <= turn <= b for a, b in hidden_ranges[sid])
                    or blocked(mid, sid, day, turn, content)):
                continue
            if working_conversation_id and conversation == working_conversation_id:
                working_messages[mid] = (observed, revision_order, turn)
            for start, end in _ranges(content):
                key = f"excerpt-{mid}-{start}-{end}"
                quote = content[start:end]
                windows[key] = (mid, sid, day, turn, role, revision, start, end, quote)
                docs.append(_Document(key, quote))
    if not docs:
        return [], trace
    trace.update(candidates=len(docs), mode="bm25")
    index = _BM25()
    index.rebuild(docs)
    lexical = index.search(words, len(docs))
    trace.update(lexical_hits=len(lexical), bm25_top=lexical[0][1] if lexical else 0.0)
    ranked = [key for key, _ in lexical]
    semantic = []
    if embedder is not None:
        from systems.index import DenseIndex
        # This transient matrix contains only visible source windows. Backends
        # that cache vectors reuse their model/side-specific content hashes.
        # Discarding this matrix also releases its plaintext on every exit.
        with DenseIndex(embedder) as dense:
            try:
                dense.add(docs)
                semantic = dense.search(query, set(windows), len(docs))
                if not semantic:
                    raise ValueError(dense.last_error or "MissingQueryVector")
                scores = {key: 1 / (61 + rank) for rank, key in enumerate(ranked)}
                trace.update(mode="hybrid", cos_top=semantic[0][1])
                for rank, (key, cosine) in enumerate(semantic):
                    if cosine < 0.35:
                        break
                    trace["dense_hits"] += 1
                    scores[key] = scores.get(key, 0.0) + 1 / (61 + rank)
                ranked = sorted(scores, key=scores.get, reverse=True)
            except Exception as exc:
                trace.update(mode="bm25_fallback", dense_error=dense.last_error or type(exc).__name__)
    elif dense_requested:
        trace.update(mode="bm25_fallback", dense_error="EmbedderUnavailable")
    if ranking != "passage":
        from .dialogue_ranking import rank_dialogue
        ranked = rank_dialogue(query, windows, lexical, ranked, hybrid=trace["mode"] == "hybrid")
    trace["ranking"] = ranking
    working_keys = []
    if working_messages:
        recent = set(sorted(working_messages, key=working_messages.__getitem__, reverse=True)[:_WORKING_TURNS])
        working_keys = [key for key in ranked if windows[key][0] in recent]
        ranked_keys = set(working_keys)
        # An explicit local reference may have no terms in common with its antecedent.
        first_windows = (key for key, window in windows.items()
                         if window[0] in recent and window[6] == 0 and key not in ranked_keys)
        working_keys.extend(sorted(first_windows, key=lambda key: working_messages[windows[key][0]],
                                   reverse=True))
    hits, seen = [], set()
    whole_messages = defaultdict(int)

    def ordered_quotes():
        for key in working_keys:
            if len(hits) >= _WORKING_EXCERPTS:
                break
            yield key, False, True
        for key in ranked:
            if fused and len(hits) >= min(limit, 12):
                break
            yield key, False, False
        if fused and len(hits) < limit:
            from .context_slices import supplemental_quotes
            keys = supplemental_quotes(query, windows, lexical, semantic, [h.id for h in hits],
                                       limit - len(hits), MAX_CHARS, MAX_TOKENS)
            for key in keys:
                yield key, True, False

    # Ranking can run concurrently with a purge, forget or source replacement.
    # Recheck the selected revisions and barriers in a fresh snapshot.
    with repository._message_filter(include_archived_replays=True) as blocked:
        for key, supplemental, working in ordered_quotes():
            mid, sid, day, turn, role, revision, start, end, quote = windows[key]
            if mid in seen and not supplemental:
                continue
            current = store.conn.execute(
                "SELECT m.content FROM source_heads h JOIN source_messages m ON m.session_id=h.session_id"
                " WHERE h.revision_id=? AND m.message_id=?", (revision, mid)).fetchone()
            if not current or current[0][start:end] != quote or blocked(mid, sid, day, turn, current[0]):
                seen.add(mid)
                continue
            seen.add(mid)
            if avoid_full_sessions and start == 0 and end == len(current[0]):
                if whole_messages[sid] + 1 == message_counts[sid]:
                    # All preceding quotations ranked higher. Keep them and leave a
                    # gap in this source session, even when it has only one message.
                    if message_counts[sid] > 1:
                        continue
                    span = _partial_message(quote, words)
                    if span is None:
                        continue
                    start, end = span
                    quote = quote[start:end]
                    key = f"excerpt-{mid}-{start}-{end}"
                    if fused:
                        windows[key] = (mid, sid, day, turn, role, revision, start, end, quote)
                else:
                    whole_messages[sid] += 1
            ref = dict(source_id=mid, source_type="source_message", message_id=mid,
                       revision_id=revision, session_id=sid, date=day, turn_index=turn,
                       role=role, start=start, end=end)
            hits.append(SourceExcerpt(kind="source_excerpt", content=quote, id=key,
                        subject=role, assertion_type=role + "_statement", valid_from=day,
                        observed_at=day, session_id=sid, turn_start=turn, turn_end=turn,
                        source_ref=ref, retrieval_mode=trace["mode"], working=working))
            if len(hits) == limit:
                break
    return hits, trace


def interleave_excerpts(derived, excerpts):
    """Keep each channel's own order and leave both visible in short recovery prompts."""
    merged = []
    for index in range(max(len(derived), len(excerpts))):
        if index < len(derived):
            merged.append(derived[index])
        if index < len(excerpts):
            merged.append(excerpts[index])
    return merged
