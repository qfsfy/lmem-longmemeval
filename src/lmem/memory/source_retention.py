"""Per-payload deadlines. All mutations run within the source repository's write transaction."""
from __future__ import annotations

import json


RETRY_WINDOW = 24 * 60 * 60


def empty_counts():
    return {"messages": 0, "pending": 0, "retries": 0}


def has_due(conn, now):
    return conn.execute(
        "SELECT 1 FROM archive.source_retention WHERE erased=0 AND expires_at<=? LIMIT 1",
        (now,)).fetchone() is not None


def expired(conn, mid, now):
    return conn.execute(
        "SELECT 1 FROM archive.source_retention WHERE kind='message' AND item_id=?"
        " AND (erased=1 OR expires_at<=?)", (mid, now)).fetchone() is not None


def remember(conn, kind, item_id, revision, owner_id, minutes, deadline, finalized=False):
    # Called exclusively after inserting a new payload. Never refresh a replay,
    # even if it arrives through another connection with a different policy.
    conn.execute(
        "INSERT INTO archive.source_retention"
        " (kind,item_id,revision_id,owner_id,minutes,expires_at,finalized) VALUES(?,?,?,?,?,?,?)",
        (kind, item_id, revision, owner_id, minutes, deadline, int(finalized)))


def pending_policy(conn, message_ids, minutes, now):
    """A quote can never outlive the source message from which it was copied."""
    row = conn.execute(
        "SELECT item_id,minutes,expires_at,finalized,erased FROM archive.source_retention"
        " WHERE kind='message' AND item_id IN (SELECT value FROM json_each(?))"
        " ORDER BY erased DESC,expires_at LIMIT 1", (json.dumps(message_ids),)).fetchone()
    if row is None:
        return "", minutes, now + RETRY_WINDOW, False
    owner, original_minutes, deadline, finalized, erased = row
    if erased or deadline <= now:
        return None
    if minutes is None:
        minutes = original_minutes
    else:
        minutes = min(minutes, original_minutes)
    if finalized:
        deadline = min(deadline, now + minutes * 60)
    return owner, minutes, deadline, bool(finalized)


def finalize(conn, revision, ids, now):
    # Shared unchanged turns may first have been captured in a previous revision.
    # Expired provisional rows never qualify, even before the next sweep.
    conn.execute(
        "UPDATE archive.source_retention SET finalized=1,expires_at=?+minutes*60"
        " WHERE finalized=0 AND erased=0 AND expires_at>?"
        " AND (revision_id=? OR owner_id IN (SELECT value FROM json_each(?)))",
        (now, now, revision, json.dumps(ids)))


def erase_due(conn, now):
    """Scrub only explicitly timed text, retaining IDs, offsets, and decision hashes."""
    if not has_due(conn, now):
        return empty_counts()
    messages = conn.execute(
        "UPDATE archive.source_messages SET content='' WHERE message_id IN"
        " (SELECT item_id FROM archive.source_retention WHERE erased=0 AND expires_at<=?"
        " AND kind='message')", (now,)).rowcount
    pending = conn.execute(
        "UPDATE archive.pending_inputs SET quote='',reason='',"
        " status=CASE WHEN status='pending' AND update_key='' THEN 'expired' ELSE status END"
        " WHERE pending_id IN (SELECT item_id FROM archive.source_retention"
        " WHERE erased=0 AND expires_at<=? AND kind='pending')", (now,)).rowcount
    # Check the actual message list of the queued revision, not merely the
    # session ID. An edited session can have a different, still-valid retry.
    retries = conn.execute(
        "DELETE FROM source_retries WHERE EXISTS ("
        " SELECT 1 FROM source_revisions r JOIN json_each(r.message_ids) j"
        " JOIN archive.source_retention t ON t.kind='message' AND t.item_id=j.value"
        " WHERE r.revision_id=source_retries.revision_id AND (t.erased=1 OR t.expires_at<=?))",
        (now,)).rowcount
    conn.execute("UPDATE archive.source_retention SET erased=1 WHERE erased=0 AND expires_at<=?", (now,))
    return {"messages": messages, "pending": pending, "retries": retries}
