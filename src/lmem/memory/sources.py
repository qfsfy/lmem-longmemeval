"""Durable source text, episode provenance and unresolved input for the shared kernel.

Context reads use the same conversation or visible card evidence. The optional
archive excerpt reader also enforces source revisions and forgetting barriers.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import date
from functools import wraps
from uuid import uuid4
from .schema import Session, Turn, fact_tokens, card_fact_key
from .timebase import parse_day, today_iso
from .input_pipeline import SourceSpan, source_span, slice_span
from .source_archive import (PAYLOAD_DDL, SourceRetentionConflict, initialize_sources,
                             is_attached)
from . import source_retention as retention

SOURCE_TABLES = ("source_messages", "source_spans", "source_episodes",
                 "memory_evidence", "pending_inputs", "source_revisions", "source_heads",
                 "source_episode_attempts", "source_forget_barriers")
_HISTORY_LOOKUP_K = 4
_RRF_K = 60
_CJK = re.compile(r"[\u3400-\u9fff]")
FORGET_BARRIER_DDL = """CREATE TABLE IF NOT EXISTS source_forget_barriers(
 request_id TEXT NOT NULL, card_id TEXT NOT NULL, fact_key TEXT NOT NULL,
 message_id TEXT NOT NULL, PRIMARY KEY(request_id,card_id,message_id)
)"""
_METADATA_DDL = f"""
{FORGET_BARRIER_DDL};
CREATE INDEX IF NOT EXISTS idx_source_barrier_message ON source_forget_barriers(message_id);
CREATE INDEX IF NOT EXISTS idx_source_barrier_card ON source_forget_barriers(card_id);
CREATE INDEX IF NOT EXISTS idx_source_barrier_fact ON source_forget_barriers(fact_key);
CREATE TABLE IF NOT EXISTS source_revisions(
 revision_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, conversation_id TEXT,
 date TEXT NOT NULL, message_ids TEXT NOT NULL,
 captured_at TEXT DEFAULT CURRENT_TIMESTAMP, choice_digest TEXT
);
CREATE TABLE IF NOT EXISTS source_heads(
 session_id TEXT PRIMARY KEY, revision_id TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_source_revision_conversation ON source_revisions(conversation_id,date);
CREATE INDEX IF NOT EXISTS idx_source_revision_session ON source_revisions(session_id);
CREATE TABLE IF NOT EXISTS source_spans(
 source_id TEXT PRIMARY KEY, message_id TEXT NOT NULL, start INTEGER, end INTEGER
);
CREATE INDEX IF NOT EXISTS idx_source_span_message ON source_spans(message_id);
CREATE TABLE IF NOT EXISTS source_episodes(
 episode_id TEXT PRIMARY KEY, session_id TEXT, boundary_reason TEXT,
 span_ids TEXT, context_ids TEXT, status TEXT DEFAULT 'captured',
 revision_id TEXT, current_attempt_id TEXT
);
CREATE TABLE IF NOT EXISTS source_episode_attempts(
 attempt_id TEXT PRIMARY KEY, episode_id TEXT NOT NULL, revision_id TEXT NOT NULL,
 context_ids TEXT NOT NULL, status TEXT DEFAULT 'captured',
 captured_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS memory_evidence(
 card_id TEXT, source_id TEXT, quote_start INTEGER, quote_end INTEGER,
 PRIMARY KEY(card_id, source_id, quote_start, quote_end)
);
CREATE INDEX IF NOT EXISTS idx_evidence_source ON memory_evidence(source_id);
CREATE TABLE IF NOT EXISTS source_retries(
 session_id TEXT PRIMARY KEY, revision_id TEXT NOT NULL, ready_at REAL NOT NULL,
 claim TEXT NOT NULL DEFAULT '', episode_offset INTEGER NOT NULL DEFAULT 0
);
"""
# Single-file DDL for legacy imports and migration fixtures.
SOURCE_DDL = _METADATA_DDL + PAYLOAD_DDL.format(schema="main")


class SourceRevisionChanged(RuntimeError):
    """The session was replaced or removed while work was in flight."""


# Only offsets inherited through explicit fact links are one-way. Ordinary
# supporting quotations, even from another session, retain their protection.
_NOT_INHERITED = (
    " AND NOT EXISTS (SELECT 1 FROM fact_dependencies d JOIN memory_evidence p"
    " ON p.card_id=d.parent_id WHERE d.child_id=e.card_id AND p.source_id=e.source_id"
    " AND p.quote_start=e.quote_start AND p.quote_end=e.quote_end)"
)


def capture_horizon(conn, session: Session) -> int | None:
    """Same-day retries and edited sessions must not see later writes."""
    if not session.conversation_id:
        return None
    return conn.execute(
        "SELECT min(rowid) FROM source_revisions WHERE conversation_id=? AND session_id=?",
        (session.conversation_id, session.session_id)).fetchone()[0]


def capture_forget_barrier(conn, card, request_id: str, fact_key: str) -> None:
    """Called inside the store forget transaction; no nested transaction or commit.

    Block each whole source message containing forgotten evidence. This prevents
    a different slice of the same turn from disclosing the forgotten statement.
    Card/message links survive later physical card removal; restores can remove
    barriers using (request_id, card_id), without releasing sibling forgotten cards.
    """
    conn.execute(FORGET_BARRIER_DDL)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "source_messages" not in tables and not is_attached(conn):
        return
    mids = set()
    if {"memory_evidence", "source_spans"} <= tables:
        direct = _NOT_INHERITED if "fact_dependencies" in tables else ""
        mids.update(r[0] for r in conn.execute(
            "SELECT s.message_id FROM memory_evidence e JOIN source_spans s"
            " ON s.source_id=e.source_id WHERE e.card_id=?" + direct, (card.id,)))
    if not mids:
        mids.update(r[0] for r in conn.execute(
            "SELECT message_id FROM source_messages WHERE session_id=?"
            " AND turn_index BETWEEN ? AND ?",
            (card.session_id, card.turn_start, card.turn_end)))
    for mid in mids:
        conn.execute("INSERT OR IGNORE INTO source_forget_barriers VALUES(?,?,?,?)",
                     (request_id, card.id, fact_key, mid))


def _source_write(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        return self.store.run_write(lambda: method(self, *args, **kwargs))
    return wrapped


def _purge_id(session_id: str) -> str:
    return "purge-" + hashlib.sha256(session_id.encode()).hexdigest()[:24]


def message_id(session: Session, index: int) -> str:
    turn = session.turns[index]
    raw = json.dumps([session.session_id, session.date, index, turn.role, turn.content],
                     ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


@dataclass(slots=True)
class _TombstonePrefix:
    children: dict[str, _TombstonePrefix] = field(default_factory=dict)
    cutoff: int = 0


class _SourceMessageFilter:
    """Batch-local filter bound to the read or write transaction that created it."""

    def __init__(self, conn, *, include_archived_replays: bool = False):
        self.conn = conn
        self.archived = is_attached(conn)
        self.include_archived_replays = include_archived_replays
        self._prefixes: _TombstonePrefix | None = None

    def _load_prefixes(self) -> _TombstonePrefix:
        # Old databases can have tombstones without explicit source barriers.
        # Match contiguous normalized text, preserving word boundaries except
        # for CJK values in archive excerpts. Build once per snapshot.
        sql = "SELECT value,forgotten_date FROM forget_tombstones t WHERE value IS NOT NULL"
        if not self.include_archived_replays:
            sql += " AND NOT EXISTS (SELECT 1 FROM source_forget_barriers b WHERE b.fact_key=t.fact_key)"
        root = _TombstonePrefix()
        for value, forgotten in self.conn.execute(sql):
            needle = " ".join(fact_tokens(value))
            if not needle:
                continue
            cutoff = (parse_day(forgotten) or date.max).toordinal()
            self._insert(root, " " + needle + " ", cutoff)
            if self.include_archived_replays and _CJK.search(needle):
                self._insert(root, needle, cutoff)
        return root

    @staticmethod
    def _insert(root: _TombstonePrefix, pattern: str, cutoff: int) -> None:
        node = root
        for char in pattern:
            if char not in node.children:
                node.children[char] = _TombstonePrefix()
            node = node.children[char]
        node.cutoff = max(node.cutoff, cutoff)

    def blocked(self, mid: str, sid: str, day: str, index: int, text: str) -> bool:
        if self.archived and retention.expired(self.conn, mid, time.time()):
            return True
        if self.conn.execute(
            "SELECT 1 FROM source_forget_barriers WHERE message_id=? LIMIT 1", (mid,)).fetchone():
            return True
        if self.conn.execute(
            "SELECT 1 FROM cards c WHERE session_id=? AND forget_request_id IS NOT NULL"
            " AND turn_start<=? AND turn_end>=? AND NOT EXISTS"
            " (SELECT 1 FROM source_forget_barriers b WHERE b.card_id=c.id) LIMIT 1",
            (sid, index, index)).fetchone():
            return True
        if self.conn.execute(
            "SELECT 1 FROM memory_evidence e JOIN source_spans s ON e.source_id=s.source_id"
            " JOIN cards c ON c.id=e.card_id WHERE s.message_id=?"
            " AND c.forget_request_id IS NOT NULL" + _NOT_INHERITED + " LIMIT 1", (mid,)).fetchone():
            return True
        if self._prefixes is None:
            self._prefixes = self._load_prefixes()
        if not self._prefixes.children:
            return False
        observed = (parse_day(day) or date.min).toordinal()
        normalized = " " + " ".join(fact_tokens(text)) + " "
        # Follow only prefixes present in this message instead of comparing
        # each message to every tombstone.
        for start, char in enumerate(normalized):
            node = self._prefixes.children.get(char)
            end = start + 1
            while node is not None:
                if node.cutoff >= observed:
                    return True
                if end == len(normalized):
                    break
                node = node.children.get(normalized[end])
                end += 1
        return False


class SourceRepository:
    def __init__(self, store, *, derived_only: bool = False):
        self.store = store
        self.derived_only = derived_only
        self.retention_minutes: int | None = 30
        store.run_write(self._initialize)

    def configure_retention(self, minutes: int | None) -> None:
        """Select the policy for future writes only. None enables permanent archival."""
        if minutes is not None and (type(minutes) is not int or not 0 <= minutes <= 10080):
            raise ValueError("原文保留分钟数必须是 0 到 10080 的整数或 null")
        self.retention_minutes = minutes

    def expire_due(self) -> dict:
        """Avoid reserving a write lock on ordinary reads when no text is due."""
        if self.derived_only:
            return retention.empty_counts()
        with self.store._lock:
            if not retention.has_due(self.store.conn, time.time()):
                return retention.empty_counts()
        return self.store.write_txn(lambda: retention.erase_due(self.store.conn, time.time()))

    def finalize_retention(self, session: Session) -> dict:
        """Start the requested lifetime once, after the last retry has completed."""
        if self.derived_only:
            return retention.empty_counts()

        def finish():
            now = time.time()
            conn = self.store.conn
            for source in [*session.context, session]:
                ids = [message_id(source, i) for i in range(len(source.turns))]
                revision = self._revision_id(source, ids)
                if not conn.execute("SELECT 1 FROM source_retries WHERE session_id=? AND revision_id=?",
                                    (source.session_id, revision)).fetchone():
                    retention.finalize(conn, revision, ids, now)
            return retention.erase_due(conn, now)

        return self.store.write_txn(finish)

    def recallable(self, message_id: str) -> bool:
        """Whether this body's retention policy permits use in the temporary reader."""
        return bool(self.recallable_content(message_id))

    def recallable_content(self, message_id: str) -> str:
        """Read one linked body, filtering expired and unapproved rows inside SQLite."""
        if self.derived_only or self.retention_minutes == 0:
            return ""
        with self.store.read_snapshot():
            row = self.store.conn.execute(
                "SELECT m.session_id,m.date,m.turn_index,m.content FROM archive.source_messages m"
                " LEFT JOIN archive.source_retention t ON t.kind='message' AND t.item_id=m.message_id"
                " WHERE m.message_id=? AND m.content<>''"
                " AND ((t.finalized=1 AND t.erased=0 AND t.expires_at>?) OR (t.item_id IS NULL AND ?))"
                " AND NOT EXISTS"
                " (SELECT 1 FROM source_retries q JOIN source_revisions r USING(revision_id)"
                " WHERE q.session_id=m.session_id AND json_extract(r.message_ids,"
                " '$['||m.turn_index||']')=m.message_id)",
                (message_id, time.time(), self.retention_minutes is None)).fetchone()
            if not row or _SourceMessageFilter(self.store.conn, include_archived_replays=True).blocked(
                    message_id, *row):
                return ""
            return row[3]

    def _bind_storage_mode(self):
        # Keep the mode across reset and guard concurrent opens of an empty space.
        conn = self.store.conn
        mode = conn.execute("SELECT derived_only FROM source_storage_mode WHERE singleton=1").fetchone()
        if mode is None:
            legacy_tables = (*SOURCE_TABLES, "cards", "sessions", "source_retries", "forget_requests",
                             "forget_items", "forget_plans", "forget_tombstones", "card_transitions")
            existing = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if self.derived_only and any(conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()
                                         for table in legacy_tables if table in existing):
                raise SourceRetentionConflict("已有记忆库含旧版记录，请为只存派生事实选择独立的新空间")
            conn.execute("INSERT INTO source_storage_mode VALUES(1,?)", (int(self.derived_only),))
        elif bool(mode[0]) != self.derived_only:
            raise SourceRetentionConflict("此记忆空间的原文保留策略不同，请选择独立的记忆空间")

    def _initialize(self):
        store = self.store

        def prepare_metadata():
            self._bind_storage_mode()
            if not any(r[1] == "choice_digest" for r in store.conn.execute("PRAGMA table_info(source_revisions)")):
                store.conn.execute("ALTER TABLE source_revisions ADD COLUMN choice_digest TEXT")

        with store._lock:
            store.conn.executescript(_METADATA_DDL)
            store.write_txn(prepare_metadata)
            initialize_sources(store, derived_only=self.derived_only)
            columns = {r[1] for r in store.conn.execute("PRAGMA table_info(source_episodes)")}
            for column in ("revision_id", "current_attempt_id"):
                if column not in columns:
                    store.conn.execute(f"ALTER TABLE source_episodes ADD COLUMN {column} TEXT")
            self._migrate_unambiguous_sources()
            with store.conn:
                for card in store.all_cards():
                    if card.forget_request_id:
                        capture_forget_barrier(store.conn, card, card.forget_request_id, card_fact_key(card))

    @staticmethod
    def _revision_id(session: Session, ids: list[str]) -> str:
        identity = json.dumps([session.session_id, session.conversation_id,
                               session.date, ids], ensure_ascii=False)
        return hashlib.sha256(identity.encode()).hexdigest()

    def choice_digest(self, session: Session) -> str | None:
        """A replay of this exact user turn must not pick a different antecedent."""
        if not session.conversation_id or len(session.turns) != 1 or session.turns[0].role != "user":
            return None
        revision = self._revision_id(session, [message_id(session, 0)])
        with self.store._lock:
            row = self.store.conn.execute(
                "SELECT choice_digest FROM source_revisions WHERE revision_id=?", (revision,)).fetchone()
        return row[0] if row else None

    def _set_revision(self, session: Session, ids: list[str], *, replace_head: bool) -> str:
        revision = self._revision_id(session, ids)
        self.store.conn.execute(
            "INSERT OR IGNORE INTO source_revisions"
            "(revision_id,session_id,conversation_id,date,message_ids) VALUES(?,?,?,?,?)",
            (revision, session.session_id, session.conversation_id, session.date,
             json.dumps(ids)))
        action = "REPLACE" if replace_head else "IGNORE"
        self.store.conn.execute(
            f"INSERT OR {action} INTO source_heads(session_id,revision_id) VALUES(?,?)",
            (session.session_id, revision))
        return revision

    def _migrate_unambiguous_sources(self) -> None:
        """Old source tables lack session boundaries for amended revisions.

        Migrate only a contiguous snapshot with one message per turn. Ambiguous
        histories remain stored for evidence/audit but cannot become context until
        their complete session is captured again; never synthesize a mixed revision.
        """
        with self.store.conn:
            ids = self.store.conn.execute(
                "SELECT DISTINCT m.session_id FROM source_messages m LEFT JOIN source_heads h"
                " ON h.session_id=m.session_id WHERE h.session_id IS NULL").fetchall()
            for (sid,) in ids:
                rows = self.store.conn.execute(
                    "SELECT message_id,date,conversation_id,turn_index FROM source_messages"
                    " WHERE session_id=? ORDER BY turn_index", (sid,)).fetchall()
                if ([row[3] for row in rows] != list(range(len(rows)))
                        or len({(row[1], row[2]) for row in rows}) != 1):
                    continue
                self._set_revision(Session(sid, rows[0][1], conversation_id=rows[0][2] or ""),
                                   [row[0] for row in rows], replace_head=False)

    @_source_write
    def capture(self, session: Session, episodes, *, record_attempts: bool = True,
                choice_digest: str | None = None) -> None:
        """Capture the content-addressed revision under this space's retention policy."""
        if choice_digest is not None and not re.fullmatch("[a-f0-9]{64}", choice_digest):
            raise ValueError("Invalid choice digest")
        sessions = {s.session_id: s for s in [*session.context, session]}
        with self.store.write_connection():
            now = time.time()
            for s in sessions.values():
                ids = [message_id(s, i) for i in range(len(s.turns))]
                revision = self._revision_id(s, ids)
                for i, turn in enumerate(s.turns):
                    inserted = self.store.conn.execute(
                        "INSERT OR IGNORE INTO source_messages"
                        "(message_id,session_id,conversation_id,date,turn_index,role,content)"
                        " VALUES(?,?,?,?,?,?,CASE WHEN EXISTS (SELECT 1 FROM source_forget_barriers"
                        " WHERE message_id=? AND request_id LIKE 'purge-%') THEN '' ELSE ? END)",
                        (ids[i], s.session_id, s.conversation_id, s.date, i, turn.role,
                         ids[i], "" if self.derived_only else turn.content)).rowcount
                    if inserted and not self.derived_only and self.retention_minutes is not None:
                        retention.remember(self.store.conn, "message", ids[i], revision, ids[i],
                                           self.retention_minutes, now + retention.RETRY_WINDOW)
                # Historical evidence may be an earlier revision. Capturing it
                # must not roll back another session's current revision.
                is_current_session = s.session_id == session.session_id
                previous = None
                if is_current_session:
                    previous = self.store.conn.execute(
                        "SELECT revision_id FROM source_heads WHERE session_id=?", (s.session_id,)).fetchone()
                revision = self._set_revision(s, ids, replace_head=is_current_session)
                if is_current_session and choice_digest:
                    self.store.conn.execute(
                        "UPDATE source_revisions SET choice_digest=? WHERE revision_id=? AND choice_digest IS NULL",
                        (choice_digest, revision))
                if previous and previous[0] != revision:
                    self.store.conn.execute(
                        "DELETE FROM source_retries WHERE session_id=? AND revision_id<>?",
                        (s.session_id, revision))
                    # Only digests are available here. A changed revision must
                    # re-establish pending claims from the supplied text.
                    self.store.conn.execute(
                        "UPDATE pending_inputs SET status='superseded' WHERE session_id=? AND status='pending'"
                        " AND (? OR quote='')", (s.session_id, self.derived_only))
                if is_current_session and not self.derived_only:
                    stale = self.store.conn.execute(
                        "SELECT pending_id,quote FROM pending_inputs WHERE session_id=?"
                        " AND status='pending'", (s.session_id,)).fetchall()
                    for pending_id, quote in stale:
                        if not any(quote in turn.content for turn in s.turns):
                            self.store.conn.execute(
                                "UPDATE pending_inputs SET status='superseded' WHERE pending_id=?",
                                (pending_id,))
            for ep in episodes:
                for span in [*ep.context_spans, *ep.spans]:
                    if span.message_id:
                        # A bounded historical fragment never becomes a whole
                        # message or changes the head of a stored source revision.
                        row = self.store.conn.execute(
                            "SELECT session_id,turn_index,role,content FROM source_messages WHERE message_id=?",
                            (span.message_id,)).fetchone()
                        if (row is None or row[:3] != (span.session_id, span.turn_index, span.role)
                                or (not self.derived_only and
                                    retention.expired(self.store.conn, span.message_id, time.time()))
                                or row[3][span.start:span.end] != span.text):
                            raise ValueError("historical source span does not match durable source")
                        self.store.conn.execute("INSERT OR IGNORE INTO source_spans VALUES(?,?,?,?)",
                            (span.source_id, span.message_id, span.start, span.end))
                        continue
                    s = sessions.get(span.session_id)
                    if s is None:
                        continue
                    self.store.conn.execute(
                        "INSERT OR IGNORE INTO source_spans VALUES(?,?,?,?)",
                        (span.source_id, message_id(s, span.turn_index), span.start, span.end))
                if not record_attempts:
                    continue  # Provenance persistence is not evidence of a model call.
                revision = self._revision_id(session,
                    [message_id(session, i) for i in range(len(session.turns))])
                context_ids = json.dumps([s.source_id for s in ep.context_spans])
                identity = json.dumps([revision, ep.episode_id, context_ids])
                attempt_id = hashlib.sha256(identity.encode()).hexdigest()
                self.store.conn.execute(
                    "INSERT OR IGNORE INTO source_episode_attempts"
                    "(attempt_id,episode_id,revision_id,context_ids) VALUES(?,?,?,?)",
                    (attempt_id, ep.episode_id, revision, context_ids))
                self.store.conn.execute(
                    "INSERT INTO source_episodes"
                    "(episode_id,session_id,boundary_reason,span_ids,context_ids,revision_id,current_attempt_id)"
                    " VALUES(?,?,?,?,?,?,?) ON CONFLICT(episode_id) DO UPDATE SET"
                    " context_ids=excluded.context_ids,revision_id=excluded.revision_id,"
                    " current_attempt_id=excluded.current_attempt_id,"
                    " status=(SELECT status FROM source_episode_attempts WHERE attempt_id=excluded.current_attempt_id)",
                    (ep.episode_id, session.session_id, ep.boundary_reason,
                     json.dumps([s.source_id for s in ep.spans]), context_ids,
                     revision, attempt_id))

    def contains_purged_input(self, session: Session) -> bool:
        """Reject replay of an explicitly purged message, not a new revision by ID alone."""
        with self.store._lock:
            for source in [*session.context, session]:
                # Only a direct purge writes barriers without a card ID.
                # Do not treat a shared citation or ordinary expiry as a purge.
                rows = self.store.conn.execute(
                    "SELECT message_id FROM source_forget_barriers WHERE request_id=? AND card_id=''",
                    (_purge_id(source.session_id),))
                erased = {mid for mid, in rows}
                if erased and any(message_id(source, i) in erased for i in range(len(source.turns))):
                    return True
        return False

    def capture_episode(self, session: Session, episode) -> None:
        """Record the exact context selected for a model call, including read retries."""
        self.capture(session, [episode])

    def require_current(self, session: Session) -> None:
        revision = self._revision_id(session, [message_id(session, i) for i in range(len(session.turns))])
        if self.store.conn.execute(
            "SELECT 1 FROM source_heads WHERE session_id=? AND revision_id=?",
            (session.session_id, revision)
        ).fetchone() is None:
            raise SourceRevisionChanged(session.session_id)

    def capture_current_episode(self, session: Session, episode) -> None:
        def record():
            self.require_current(session)
            self.capture_episode(session, episode)
        self.store.write_txn(record)

    def supports_available(self, session: Session, refs: list[dict]) -> bool:
        """Recheck historical quotations under the same write lock as publication."""
        with self._message_filter() as blocked:
            for ref in refs:
                row = self.store.conn.execute(
                    "SELECT m.message_id,m.session_id,m.date,m.turn_index,m.content,"
                    " json_extract(r.message_ids,'$['||m.turn_index||']')=m.message_id"
                    " FROM source_spans s JOIN source_messages m USING(message_id)"
                    " JOIN source_heads h USING(session_id) JOIN source_revisions r USING(revision_id,session_id)"
                    " WHERE s.source_id=? AND m.session_id=? AND m.turn_index=? AND m.role=?"
                    " AND s.start<=? AND s.end>=?",
                    (ref["source_id"], ref["session_id"], ref["turn_index"], ref["role"],
                     ref["start"], ref["end"])).fetchone()
                if not row or blocked(*row[:5]):
                    return False
                mid, _, _, _, text, current = row
                if not self.derived_only and text[ref["start"]:ref["end"]] != ref["quote"]:
                    return False
                # Only an explicit evidence lookup can select an older revision
                # after a failed amendment. Recent conversation context cannot.
                if not current and not any(span.message_id == mid and span.focus_start >= 0
                                           for span in session.context_spans):
                    return False
        return True

    @_source_write
    def record_evidence(self, card_id: str, refs: list[dict]) -> None:
        with self.store.write_connection():
            for ref in refs:
                if self.store.conn.execute("SELECT 1 FROM source_spans WHERE source_id=?",
                                           (ref["source_id"],)).fetchone():
                    self.store.conn.execute(
                        "INSERT OR IGNORE INTO memory_evidence VALUES(?,?,?,?)",
                        (card_id, ref["source_id"], ref["start"], ref["end"]))
                    if ref.get("evidence_kind") == "antecedent":
                        continue
                    # Only a grounded record covering the pending quote resolves it.
                    self.store.conn.execute(
                        "UPDATE pending_inputs SET status='resolved' WHERE session_id=?"
                        " AND quote=? AND status='pending' AND update_key=''",
                        (ref["session_id"], self._pending_quote(ref.get("quote", ""))))

    def _pending_quote(self, quote):
        return hashlib.sha256(quote.encode()).hexdigest() if self.derived_only else quote

    @staticmethod
    def _pending_update_key(key):
        # A correction may still be confirmed after its original quote expires.
        # Only the stable candidate digest is needed to match that confirmation.
        return hashlib.sha256(key.encode()).hexdigest() if key else ""

    def _pending_policy(self, session, sid, quote, now):
        """Bind a new pending copy to its actual source, including earlier context."""
        source = next((s for s in [session, *session.context] if s.session_id == sid), None)
        conn = self.store.conn
        if source is not None:
            ids = [message_id(source, i) for i in range(len(source.turns))]
            revision = self._revision_id(source, ids)
            cited = [mid for mid, turn in zip(ids, source.turns) if quote in turn.content]
        else:
            head = conn.execute(
                "SELECT revision_id,message_ids FROM source_heads JOIN source_revisions"
                " USING(session_id,revision_id) WHERE session_id=?", (sid,)).fetchone()
            revision, ids = (head[0], json.loads(head[1])) if head else ("", [])
            cited = [row[0] for row in conn.execute(
                "SELECT message_id FROM source_messages WHERE message_id IN"
                " (SELECT value FROM json_each(?)) AND instr(content,?)", (json.dumps(ids), quote))]
        candidates = cited or ids
        if conn.execute(
            "SELECT 1 FROM source_forget_barriers WHERE message_id IN (SELECT value FROM json_each(?))"
            " AND request_id LIKE 'purge-%' LIMIT 1", (json.dumps(candidates),)).fetchone():
            return None
        policy = retention.pending_policy(conn, candidates, self.retention_minutes, now)
        return (revision, *policy) if policy else None

    @_source_write
    def defer(self, session: Session, items: list[dict]) -> None:
        with self.store.write_connection():
            now = time.time()
            for item in items:
                quote = item.get("quote", "")
                if not quote:
                    continue
                sid = item.get("session_id", session.session_id)
                update_key = item.get("update_key", "")
                identity = sid + "\0" + quote + ("\0" + update_key if update_key else "")
                key = hashlib.sha256(identity.encode()).hexdigest()
                conn = self.store.conn
                if conn.execute("SELECT 1 FROM pending_inputs WHERE pending_id=?", (key,)).fetchone():
                    if not self.derived_only and conn.execute(
                            "SELECT 1 FROM archive.source_retention WHERE kind='pending' AND item_id=?"
                            " AND (erased=1 OR expires_at<=?)", (key, now)).fetchone():
                        continue
                    conn.execute(
                        "UPDATE pending_inputs SET reason=?,conversation_id=?,status=CASE"
                        " WHEN update_key<>'' AND status IN ('resolved','rejected')"
                        " THEN status ELSE 'pending' END WHERE pending_id=?",
                        ("unresolved" if self.derived_only else item.get("reason", "unresolved"),
                         session.conversation_id, key))
                    continue
                policy = None if self.derived_only else self._pending_policy(session, sid, quote, now)
                if not self.derived_only and not policy:
                    continue
                conn.execute(
                    "INSERT INTO pending_inputs(pending_id,session_id,conversation_id,quote,reason,update_key)"
                    " VALUES(?,?,?,?,?,?)",
                    (key, sid, session.conversation_id, self._pending_quote(quote),
                     "unresolved" if self.derived_only else item.get("reason", "unresolved"),
                     self._pending_update_key(update_key)))
                if policy and policy[2] is not None:
                    retention.remember(conn, "pending", key, *policy)

    def pending_update_ids(self, session: Session, update_key: str) -> list[str]:
        """Confirmation applies to a matching candidate in this conversation and time range."""
        with self.store._lock:
            rows = self.store.conn.execute(
                "SELECT p.pending_id FROM pending_inputs p JOIN source_heads h USING(session_id)"
                " JOIN source_revisions r ON h.revision_id=r.revision_id"
                " WHERE p.conversation_id=? AND p.update_key IN (?,?) AND p.status='pending'"
                " AND p.session_id<>? AND r.date<=?",
                (session.conversation_id or "", self._pending_update_key(update_key),
                 update_key if not self.derived_only else self._pending_update_key(update_key),
                 session.session_id, session.date))
            return [row[0] for row in rows]

    def finish_updates(self, decisions: list[tuple[str, str]]) -> None:
        if decisions:
            with self.store.write_connection():
                self.store.conn.executemany(
                    "UPDATE pending_inputs SET status=? WHERE pending_id=? AND status='pending'",
                    [(status, pending_id) for pending_id, status in decisions])

    @_source_write
    def finish(self, session: Session, status: str) -> None:
        """Finish current context snapshots for this revision, never older revisions.

        Attempts identify source/context variants, not individual HTTP retries.
        Previous context variants retain their status and their exact context IDs.
        """
        revision = self._revision_id(session,
            [message_id(session, i) for i in range(len(session.turns))])
        with self.store.write_connection():
            self.store.conn.execute(
                "UPDATE source_episode_attempts SET status=? WHERE attempt_id IN"
                " (SELECT current_attempt_id FROM source_episodes WHERE session_id=? AND revision_id=?)",
                (status, session.session_id, revision))
            self.store.conn.execute(
                "UPDATE source_episodes SET status=? WHERE session_id=? AND revision_id=?",
                (status, session.session_id, revision))

    def schedule_retry(self, session: Session, ready_at: float) -> str:
        ids = [message_id(session, i) for i in range(len(session.turns))]
        revision = self._revision_id(session, ids)
        if self.derived_only or any(retention.expired(self.store.conn, mid, time.time()) for mid in ids):
            self.store.conn.execute("DELETE FROM source_retries WHERE session_id=? AND revision_id=?",
                                    (session.session_id, revision))
            return ""
        self.store.conn.execute(
            "INSERT INTO source_retries(session_id,revision_id,ready_at) VALUES(?,?,?)"
            " ON CONFLICT(session_id) DO UPDATE SET revision_id=excluded.revision_id,"
            " ready_at=excluded.ready_at,claim='',episode_offset=0",
            (session.session_id, revision, ready_at))
        return revision

    def finish_retry(self, session_id: str, revision: str, claim: str = "",
                     ready_at: float | None = None, *, advance: bool = False) -> None:
        if ready_at is None:
            self.store.conn.execute(
                "DELETE FROM source_retries WHERE session_id=? AND revision_id=? AND claim=?",
                (session_id, revision, claim))
        else:
            self.store.conn.execute(
                "UPDATE source_retries SET ready_at=?,claim='',episode_offset=episode_offset+?"
                " WHERE session_id=? AND revision_id=? AND claim=?",
                (ready_at, int(advance), session_id, revision, claim))

    def claim_retry(self, now: float, lease_until: float) -> tuple[Session, str, str, int] | None:
        """Reserve an eligible revision under the same database write lock as publication."""
        if self.derived_only:
            return None

        def claim_job():
            conn = self.store.conn
            retention.erase_due(conn, now)
            if conn.execute("SELECT 1 FROM source_retries WHERE claim<>'' AND ready_at>? LIMIT 1",
                            (now,)).fetchone():
                return None
            row = conn.execute(
                "SELECT q.session_id,q.revision_id,r.date,r.conversation_id,r.message_ids,q.episode_offset"
                " FROM source_retries q JOIN source_heads h USING(session_id,revision_id)"
                " JOIN source_revisions r USING(revision_id)"
                " WHERE q.ready_at<=? ORDER BY q.ready_at,q.session_id LIMIT 1", (now,)).fetchone()
            if row is None:
                return None
            session_id, revision, day, conversation_id, ids_json, offset = row
            turns = []
            blocked = _SourceMessageFilter(conn).blocked
            for mid in json.loads(ids_json):
                msg = conn.execute(
                    "SELECT date,turn_index,role,content FROM source_messages WHERE message_id=?", (mid,)
                ).fetchone()
                if msg is None or blocked(mid, session_id, msg[0], msg[1], msg[3]):
                    conn.execute("DELETE FROM source_retries WHERE session_id=?", (session_id,))
                    return None
                turns.append(Turn(msg[2], msg[3]))
            claim = uuid4().hex
            conn.execute("UPDATE source_retries SET ready_at=?,claim=? WHERE session_id=?",
                         (lease_until, claim, session_id))
            return Session(session_id, day, turns, conversation_id or ""), revision, claim, offset

        return self.store.write_txn(claim_job)

    def retry_is_current(self, session: Session, revision: str, claim: str) -> bool:
        with self._message_filter() as blocked:
            row = self.store.conn.execute(
                "SELECT 1 FROM source_retries JOIN source_heads USING(session_id,revision_id)"
                " WHERE session_id=? AND revision_id=? AND claim=?",
                (session.session_id, revision, claim)).fetchone()
            return row is not None and not any(
                blocked(message_id(session, i), session.session_id, session.date, i, turn.content)
                for i, turn in enumerate(session.turns))

    @contextmanager
    def _message_filter(self, *, include_archived_replays: bool = False):
        with self.store.read_snapshot():
            if include_archived_replays and self.retention_minutes == 0:
                yield lambda *_: True
                return
            yield _SourceMessageFilter(
                self.store.conn, include_archived_replays=include_archived_replays).blocked

    @contextmanager
    def _extraction_filter(self, session: Session):
        """Keep unmarked historic bodies inside their original conversation."""
        with self._message_filter() as blocked:
            def unavailable(mid, sid, day, index, text):
                if blocked(mid, sid, day, index, text):
                    return True
                if self.retention_minutes is None:
                    return False
                return self.store.conn.execute(
                    "SELECT 1 FROM archive.source_messages m LEFT JOIN archive.source_retention t"
                    " ON t.kind='message' AND t.item_id=m.message_id WHERE m.message_id=?"
                    " AND (t.item_id IS NOT NULL OR (m.conversation_id<>'' AND m.conversation_id=?))",
                    (mid, session.conversation_id or "")).fetchone() is None

            yield unavailable

    def _allowed(self, session_id: str, blocked) -> bool:
        # Kept for complete-snapshot callers: a snapshot is safe only when every
        # message is readable. Bounded context readers filter individual messages.
        rows = self.store.conn.execute(
            "SELECT message_id,content,date,turn_index FROM source_messages WHERE session_id=?",
            (session_id,)).fetchall()
        return not any(blocked(mid, session_id, day, index, content)
                       for mid, content, day, index in rows)

    def _revision_spans(self, sid: str, *, revision_id: str = "", as_of: str = "",
                        max_chars: int = 12000,
                        required: dict[str, list[tuple[int, int]]] | None = None) -> list[SourceSpan]:
        with self._message_filter() as blocked:
            return self._read_revision_spans(sid, blocked, revision_id=revision_id, as_of=as_of,
                                             max_chars=max_chars, required=required)

    def _read_revision_spans(self, sid: str, blocked, *, revision_id: str = "", as_of: str = "",
                             max_chars: int = 12000,
                             required: dict[str, list[tuple[int, int]]] | None = None) -> list[SourceSpan]:
        """Select bounded original offsets from one immutable complete revision.

        Recent-context calls select tails; evidence calls center on cited offsets.
        Long messages remain reachable without treating fragments as new sessions.
        """
        if max_chars <= 0 or self.retention_minutes == 0:
            return []
        if revision_id:
            revision = self.store.conn.execute(
                "SELECT revision_id,date,conversation_id,message_ids FROM source_revisions"
                " WHERE session_id=? AND revision_id=?", (sid, revision_id)).fetchone()
        else:
            revision = self.store.conn.execute(
                "SELECT r.revision_id,r.date,r.conversation_id,r.message_ids FROM source_heads h"
                " JOIN source_revisions r ON r.revision_id=h.revision_id WHERE h.session_id=?", (sid,)).fetchone()
        if revision is None:
            return []
        rid, day, conv, encoded = revision
        cutoff, observed = parse_day(as_of), parse_day(day)
        if as_of and (cutoff is None or observed is None or observed > cutoff):
            return []
        mids = json.loads(encoded)
        rows = []
        for index, mid in enumerate(mids):
            row = self.store.conn.execute(
                "SELECT turn_index,role,content FROM source_messages WHERE message_id=? AND session_id=?",
                (mid, sid)).fetchone()
            if row is None or row[0] != index:
                return []
            rows.append((mid, *row))
        if required and not set(required) <= set(mids):
            return []
        selected, used = [], 0
        ordered = sorted(rows, key=lambda r: r[1], reverse=True)
        windows = []
        for mid, index, role, content in ordered:
            if required and mid not in required:
                continue
            if not content or blocked(mid, sid, day, index, content):
                continue
            ranges = sorted(set(required[mid])) if required else [(-1, -1)]
            merged = []
            for begin, finish in ranges:
                if required and not 0 <= begin < finish <= len(content):
                    continue
                if merged and begin <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], finish))
                else:
                    merged.append((begin, finish))
            windows.extend((mid, index, role, content, begin, finish) for begin, finish in merged)
        hashes = {}
        for wi, (mid, index, role, content, anchor_start, anchor_end) in enumerate(windows):
            if used >= max_chars:
                break
            room = max_chars - used
            if required:
                width = anchor_end - anchor_start
                if width > room:
                    continue
                # Distant evidence in the same message needs separate windows;
                # an aggregate min/max range would silently lose later quotes.
                reserve = sum(max(0, b - a) for *_, a, b in windows[wi + 1:])
                share = min(room, max(width, room // (len(windows) - wi)))
                share = min(share, max(width, room - reserve))
                start = max(0, anchor_start - min(160, (share - width) // 2))
                end = min(len(content), start + share)
            else:
                end, start = len(content), max(0, len(content) - room)
            digest = hashes.get(mid)
            if digest is None:
                digest = hashes[mid] = hashlib.sha256(content.encode()).hexdigest()
            identity = "\0".join((sid, day, str(index), role, digest, str(start), str(end)))
            selected.append(SourceSpan("span-" + hashlib.sha256(identity.encode()).hexdigest()[:24],
                sid, index, start, end, content[start:end], role, day,
                message_id=mid, source_hash=digest, revision_id=rid,
                focus_start=anchor_start, focus_end=anchor_end))
            used += end - start
        return sorted(selected, key=lambda span: (span.turn_index, span.start))

    def _load(self, ids: list[str], max_chars: int = 12000, as_of: str = "",
              revisions: dict[str, str] | None = None) -> list[Session]:
        if self.retention_minutes == 0:
            return []
        out, used = [], 0
        with self._message_filter() as blocked:
            for sid in ids:
                if revisions and sid in revisions:
                    revision = self.store.conn.execute(
                        "SELECT date,conversation_id,message_ids FROM source_revisions"
                        " WHERE session_id=? AND revision_id=?", (sid, revisions[sid])).fetchone()
                else:
                    revision = self.store.conn.execute(
                        "SELECT r.date,r.conversation_id,r.message_ids FROM source_heads h"
                        " JOIN source_revisions r ON r.revision_id=h.revision_id"
                        " WHERE h.session_id=?", (sid,)).fetchone()
                if revision is None:
                    continue
                day, conv, encoded_ids = revision
                observed, cutoff = parse_day(day), parse_day(as_of)
                if ((as_of and (cutoff is None or observed is None or observed > cutoff))
                        or not self._allowed(sid, blocked)):
                    continue
                message_ids = json.loads(encoded_ids)
                turns = []
                for mid in message_ids:
                    row = self.store.conn.execute(
                        "SELECT role,content FROM source_messages WHERE message_id=? AND session_id=?",
                        (mid, sid)).fetchone()
                    if row is None:
                        break
                    turns.append(Turn(*row))
                if len(turns) != len(message_ids):
                    continue  # Incomplete/corrupt snapshots are never partial context.
                size = sum(len(turn.content) for turn in turns)
                if used + size > max_chars:
                    continue  # Never silently clip a prior utterance.
                out.append(Session(sid, day, turns, conversation_id=conv or ""))
                used += size
        return out

    def reply_retained(self, session: Session, reply: tuple[str, str, int]) -> bool:
        """Check the selected turn's deadline without reading its body again."""
        with self.store._lock:
            return bool(session.context_spans) and all(
                (span.session_id, span.revision_id, span.turn_index) == reply
                and not retention.expired(self.store.conn, span.message_id, time.time())
                for span in session.context_spans)

    def refresh_context(self, session: Session) -> list[SourceSpan] | None:
        """Reopen precisely the original context before a backup model request."""
        refreshed = []
        with self._extraction_filter(session) as blocked:
            for span in session.context_spans:
                row = self.store.conn.execute(
                    "SELECT m.message_id,m.session_id,m.date,m.turn_index,m.content"
                    " FROM source_messages m JOIN source_heads h USING(session_id)"
                    " JOIN source_revisions r USING(session_id,revision_id)"
                    " WHERE h.revision_id=? AND m.message_id=? AND m.session_id=? AND m.turn_index=?"
                    " AND json_extract(r.message_ids,'$['||m.turn_index||']')=m.message_id",
                    (span.revision_id, span.message_id, span.session_id, span.turn_index)).fetchone()
                if not row or blocked(*row) or row[4][span.start:span.end] != span.text:
                    return None
                refreshed.append(replace(span, text=row[4][span.start:span.end]))
        return refreshed

    def context_for(self, session: Session, *, reply: tuple[str, str, int] | None = None) -> list[SourceSpan]:
        if self.derived_only or self.retention_minutes == 0 or not session.conversation_id:
            return []
        with self._extraction_filter(session) as blocked:
            if reply:
                sid, revision, turn = reply
                found = self._read_revision_spans(sid, blocked, revision_id=revision,
                                                  as_of=session.date, max_chars=4000)
                return [span for span in found if span.turn_index == turn]
            # Retrying an older write must not see a later same-day reply,
            # including one that was marked pending or subsequently backdated.
            horizon = capture_horizon(self.store.conn, session)
            params = (session.conversation_id, session.session_id, session.date, horizon, horizon)
            rows = self.store.conn.execute(
                "SELECT h.session_id,r.rowid FROM source_heads h JOIN source_revisions r"
                " ON r.revision_id=h.revision_id"
                " WHERE r.conversation_id=? AND h.session_id<>? AND r.date<=?"
                " AND (? IS NULL OR r.rowid<?)"
                " ORDER BY r.date DESC,r.rowid DESC", params).fetchall()
            pending = self.store.conn.execute(
                "SELECT DISTINCT p.session_id FROM pending_inputs p JOIN source_heads h"
                " ON h.session_id=p.session_id JOIN source_revisions r ON r.revision_id=h.revision_id"
                " WHERE r.conversation_id=? AND p.status='pending' AND p.session_id<>? AND r.date<=?"
                " AND (? IS NULL OR r.rowid<?)"
                " ORDER BY r.date DESC,p.rowid DESC LIMIT 2", params).fetchall()
            ids = list(dict.fromkeys([r[0] for r in pending] + [r[0] for r in rows]))
            spans, used, count = [], 0, 0
            for sid in ids:
                found = self._read_revision_spans(
                    sid, blocked, as_of=session.date, max_chars=min(4000, 12000 - used))
                if not found:
                    continue  # Fill from older eligible sessions when newer ones are blocked.
                spans.extend(found)
                used += sum(len(s.text) for s in found)
                count += 1
                if count >= 3 or used >= 12000:
                    break
            order = dict(rows)
            return sorted(spans, key=lambda s: (s.date, order[s.session_id], s.turn_index, s.start))

    @staticmethod
    def _lookup_visible(card, day: str, cutoff) -> bool:
        observed = parse_day(card.observed_at)
        return (not card.is_reply_detail and card.forget_request_id is None and card.active_at(day)
                and (cutoff is None or observed is None or observed <= cutoff))

    def _lookup_card_ids(self, query: str, session: Session, cutoff, *, index=None,
                         index_revision: int | None = None) -> list[str]:
        with self.store._lock:
            revision = None
            allowed = None
            if index is not None and cutoff is not None and query.strip():
                revision = self.store.index_signature()
                if index_revision is None or revision == index_revision:
                    pool = self.store.candidate_cards("AS_OF", as_of=session.date)
                    allowed = {card.id for card in pool
                               if self._lookup_visible(card, session.date, cutoff)}
                    if not allowed:
                        return []
            # Supplemental facts must never authorize reopening archived text,
            # even after this database is reopened with recovery disabled.
            lexical = [card.id for card, _ in self.store.search(
                query, k=_HISTORY_LOOKUP_K, as_of=session.date, allowed_ids=allowed,
                exclude_reply_details=True)]
        if allowed is None:
            return lexical

        # An optional embedding request must not hold the database lock.
        try:
            dense = index.search(query, allowed, _HISTORY_LOOKUP_K)
        except Exception:
            return lexical
        if not dense or self.store.index_signature() != revision:
            return lexical
        scores: dict[str, float] = {}
        for ranked in (lexical, [cid for cid, _ in dense if cid in allowed]):
            for rank, cid in enumerate(ranked, start=1):
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (_RRF_K + rank)
        return sorted(scores, key=scores.__getitem__, reverse=True)[:_HISTORY_LOOKUP_K]

    def lookup(self, query: str, session: Session, *, index=None,
               index_revision: int | None = None,
               card_ids: list[str] | None = None) -> list[SourceSpan]:
        """Read bounded supporting spans of visible cards, never mixed revisions.

        Explicit cards skip ranking. Otherwise an already-synced dense index can
        add candidates to lexical lookup.
        Evidence can refer to an earlier source revision retained after a failed
        amendment. Legacy/rule cards without span references may use the current
        revision only if their verbatim content still exists in that snapshot.
        """
        if self.derived_only or self.retention_minutes == 0:
            return []
        cutoff = parse_day(session.date)
        ids = (list(dict.fromkeys(card_ids))[:_HISTORY_LOOKUP_K] if card_ids is not None else
               self._lookup_card_ids(query, session, cutoff, index=index,
                                     index_revision=index_revision))
        out, used, selected = [], 0, set()
        with self._extraction_filter(session) as blocked:
            horizon = capture_horizon(self.store.conn, session)
            for cid in ids:
                card = self.store.get(cid)
                if card is None or not self._lookup_visible(card, session.date, cutoff):
                    continue
                evidence = self.store.conn.execute(
                    "SELECT m.session_id,s.message_id,e.quote_start,e.quote_end FROM memory_evidence e"
                    " JOIN source_spans s ON s.source_id=e.source_id"
                    " JOIN source_messages m ON m.message_id=s.message_id"
                    " WHERE e.card_id=?", (card.id,)).fetchall()
                candidates: list[SourceSpan] = []
                if evidence:
                    required: dict[str, dict[str, list[tuple[int, int]]]] = {}
                    for sid, mid, start, end in evidence:
                        if sid != session.session_id and sid not in selected:
                            required.setdefault(sid, {}).setdefault(mid, []).append((start, end))
                    for sid, message_ranges in required.items():
                        revisions = self.store.conn.execute(
                            "SELECT revision_id,message_ids FROM source_revisions"
                            " WHERE session_id=? AND (? IS NULL OR rowid<?)"
                            " ORDER BY rowid DESC", (sid, horizon, horizon)).fetchall()
                        for revision_id, encoded_ids in revisions:
                            if not set(message_ranges).issubset(set(json.loads(encoded_ids))):
                                continue
                            loaded = self._read_revision_spans(sid, blocked, revision_id=revision_id,
                                as_of=session.date, max_chars=6000 - used, required=message_ranges)
                            if loaded:
                                candidates.extend(loaded)
                                break
                elif card.session_id != session.session_id and card.session_id not in selected:
                    needle = card.content.strip()
                    rows = self.store.conn.execute(
                        "SELECT r.revision_id,r.message_ids FROM source_heads h JOIN source_revisions r"
                        " ON r.revision_id=h.revision_id WHERE h.session_id=?"
                        " AND (? IS NULL OR r.rowid<?)", (card.session_id, horizon, horizon)).fetchone()
                    if rows and needle:
                        ranges = {}
                        for mid in json.loads(rows[1]):
                            text = self.store.conn.execute("SELECT content FROM source_messages WHERE message_id=?", (mid,)).fetchone()
                            if text and needle in text[0]:
                                start = text[0].index(needle)
                                ranges[mid] = [(start, start + len(needle))]
                        if ranges:
                            candidates = self._read_revision_spans(card.session_id, blocked, revision_id=rows[0],
                                as_of=session.date, max_chars=6000 - used, required=ranges)
                for candidate in candidates:
                    size = len(candidate.text)
                    if used + size > 6000:
                        continue
                    out.append(candidate)
                    used += size
                selected.update(candidate.session_id for candidate in candidates)
        return out

    def purge_session(self, session_id: str, *, preview: bool = True) -> dict:
        """Remove persisted source text and derived cards in one transaction.

        Cross-session cards citing this source are removed conservatively, along
        with episode audit rows that contain its spans. Hash-only source barriers
        and fact tombstones remain to prevent exact old replay. Tombstone text is
        scrubbed, so fuzzy value matching no longer applies to purged facts.
        This is database deletion, not a promise of
        forensic erasure from storage devices, backups, or external model caches.
        """
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be non-empty")

        def operation(cur):
            mids = {r[0] for r in cur.execute(
                "SELECT message_id FROM source_messages WHERE session_id=?", (session_id,))}
            span_ids = {r[0] for r in cur.execute(
                "SELECT s.source_id FROM source_spans s JOIN source_messages m"
                " ON m.message_id=s.message_id WHERE m.session_id=?", (session_id,))}
            cards = {card.id: card for card in self.store.all_cards()
                     if card.session_id == session_id}
            evidence = cur.execute("SELECT card_id,source_id,quote_start,quote_end FROM memory_evidence").fetchall()
            for cid, sid, *_ in evidence:
                if sid in span_ids and cid not in cards:
                    card = self.store.get(cid)
                    if card is not None:
                        cards[cid] = card
            barriers = cur.execute(
                "SELECT request_id,card_id,fact_key,message_id FROM source_forget_barriers").fetchall()
            linked_barriers = [row for row in barriers if row[3] in mids]
            audit_card_ids = set(cards) | {cid for _, cid, _, _ in linked_barriers if cid}
            fact_keys = {card_fact_key(card, legacy=legacy) for card in cards.values() for legacy in (False, True)} | {
                key for _, _, key, _ in linked_barriers if key}
            linked_requests = {rid for rid, _, _, _ in linked_barriers}
            episodes = cur.execute(
                "SELECT episode_id,session_id,span_ids,context_ids FROM source_episodes").fetchall()
            affected_episodes = {eid for eid, sid, spans, contexts in episodes
                                 if sid == session_id or span_ids.intersection(
                                     json.loads(spans or "[]") + json.loads(contexts or "[]"))}
            attempts = cur.execute(
                "SELECT attempt_id,episode_id,context_ids FROM source_episode_attempts").fetchall()
            affected_episodes.update(eid for _, eid, contexts in attempts
                                     if span_ids.intersection(json.loads(contexts or "[]")))
            affected_attempts = {aid for aid, eid, _ in attempts if eid in affected_episodes}
            tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            counts = dict(cards=len(cards), source_messages=len(mids), source_spans=len(span_ids),
                source_episodes=len(affected_episodes), source_episode_attempts=len(affected_attempts),
                memory_evidence=sum(cid in cards or sid in span_ids for cid, sid, *_ in evidence))
            if not self.derived_only:
                counts["legacy_cards"] = sum(
                    sid == session_id or cid in audit_card_ids
                    for cid, sid in cur.execute("SELECT card_id,session_id FROM archive.legacy_cards"))
            for table in ("source_heads", "source_revisions", "pending_inputs", "sessions"):
                counts[table] = cur.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE session_id=?", (session_id,)).fetchone()[0]
            counts["atom_meta"] = (sum(cid in cards for (cid,) in cur.execute("SELECT id FROM atom_meta"))
                                   if "atom_meta" in tables else 0)
            counts["forget_items"] = sum(cid in audit_card_ids for (cid,) in cur.execute("SELECT card_id FROM forget_items"))
            requests = cur.execute("SELECT request_id,candidate_ids,selected_ids,request_text FROM forget_requests").fetchall()
            affected_requests = {rid for rid, candidates, selected, text in requests
                                 if text and (rid in linked_requests or audit_card_ids.intersection(
                                     json.loads(candidates or "[]") + json.loads(selected or "[]")))}
            counts["forget_request_texts"] = len(affected_requests)
            counts["forget_tombstone_texts"] = sum(key in fact_keys and any(parts)
                for key, *parts in cur.execute("SELECT fact_key,predicate,value,subject,scope,assertion_type,condition FROM forget_tombstones"))
            result = {"session_id": session_id, "preview": preview, "count": len(cards),
                      "counts": counts, "affected_card_ids": sorted(cards)}
            if preview:
                return result
            request_id = _purge_id(session_id)
            day = today_iso()
            for mid in mids:
                cur.execute("INSERT OR IGNORE INTO source_forget_barriers VALUES(?,?,?,?)",
                            (request_id, "", "", mid))
            for card in cards.values():
                # Keep the fingerprints needed by add_card's replay protection;
                # a purge does not create a new copy of the sensitive text.
                capture_forget_barrier(self.store.conn, card, request_id, card_fact_key(card))
                cur.execute("INSERT OR IGNORE INTO forget_tombstones"
                    "(fact_key,forgotten_date,request_id,created_at,revive_attempts,match_version)"
                    " VALUES(?,?,?,CURRENT_TIMESTAMP,0,2)",
                    (card_fact_key(card), max(day, card.observed_at or ""), request_id))
                cur.execute("DELETE FROM memory_evidence WHERE card_id=?", (card.id,))
                if "atom_meta" in tables:
                    cur.execute("DELETE FROM atom_meta WHERE id=?", (card.id,))
                cur.execute("UPDATE cards SET superseded_by=NULL WHERE superseded_by=?", (card.id,))
                cur.execute("DELETE FROM cards WHERE id=?", (card.id,))
            for key in fact_keys:
                cur.execute("UPDATE forget_tombstones SET predicate=NULL,value=NULL,subject=NULL,"
                            "scope=NULL,assertion_type=NULL,condition=NULL WHERE fact_key=?", (key,))
            for cid in audit_card_ids:
                cur.execute("DELETE FROM forget_items WHERE card_id=?", (cid,))
            if not self.derived_only:
                cur.execute("DELETE FROM archive.legacy_cards WHERE session_id=?", (session_id,))
                cur.executemany("DELETE FROM archive.legacy_cards WHERE card_id=?",
                                ((cid,) for cid in audit_card_ids))
            for sid in span_ids:
                cur.execute("DELETE FROM memory_evidence WHERE source_id=?", (sid,))
                cur.execute("DELETE FROM source_spans WHERE source_id=?", (sid,))
            for eid in affected_episodes:
                cur.execute("DELETE FROM source_episode_attempts WHERE episode_id=?", (eid,))
                cur.execute("DELETE FROM source_episodes WHERE episode_id=?", (eid,))
            for rid in affected_requests:
                cur.execute("UPDATE forget_requests SET request_text=NULL WHERE request_id=?", (rid,))
            for table in ("source_heads", "source_revisions", "source_messages", "pending_inputs",
                          "source_retries", "sessions"):
                cur.execute(f"DELETE FROM {table} WHERE session_id=?", (session_id,))
            return result

        if preview:
            with self.store._lock:
                return operation(self.store.conn.cursor())
        result = self.store._txn_immediate(operation)
        return result

    def reference_locations(self, card_id: str, known_at=None) -> list[dict]:
        """Expose citation coordinates without reading the source text."""
        with self.store._lock:
            rows = self.store.conn.execute(
                "SELECT e.source_id,m.session_id,m.turn_index,m.role,e.quote_start,e.quote_end,m.date "
                "FROM memory_evidence e JOIN source_spans s ON s.source_id=e.source_id "
                "JOIN source_messages m ON m.message_id=s.message_id JOIN cards c ON c.id=e.card_id "
                "WHERE c.id=? AND c.forget_request_id IS NULL "
                "AND NOT EXISTS (SELECT 1 FROM source_forget_barriers b WHERE b.message_id=m.message_id) "
                "ORDER BY m.session_id,m.turn_index,e.quote_start,e.quote_end", (card_id,)).fetchall()
        cutoff = parse_day(known_at) if known_at else None
        return [dict(source_id=r[0], session_id=r[1], turn_index=r[2], role=r[3],
                     start=r[4], end=r[5]) for r in rows
                if not known_at or (cutoff and (observed := parse_day(r[6])) and observed <= cutoff)]

    def evidence_for(self, card_id: str) -> list[dict]:
        if self.retention_minutes == 0:
            return []
        with self._message_filter() as blocked:
            rows = self.store.conn.execute(
                "SELECT e.source_id,m.session_id,m.turn_index,m.role,e.quote_start,"
                "e.quote_end,m.content,m.message_id,m.date FROM memory_evidence e JOIN source_spans s"
                " ON s.source_id=e.source_id JOIN source_messages m ON m.message_id=s.message_id"
                " JOIN cards c ON c.id=e.card_id WHERE e.card_id=? AND c.forget_request_id IS NULL",
                (card_id,)).fetchall()
            return [dict(source_id=r[0], session_id=r[1], turn_index=r[2], role=r[3],
                         start=r[4], end=r[5], quote=r[6][r[4]:r[5]]) for r in rows
                    if not blocked(r[7], r[1], r[8], r[2], r[6])]
