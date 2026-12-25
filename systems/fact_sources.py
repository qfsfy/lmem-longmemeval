"""Revalidate projected facts using source metadata, never message bodies."""


def _current_fact(conn, card, conversation):
    """Check surviving message identifiers only. Never load an archived message."""
    if not isinstance(card.turn_start, int) or card.turn_start < 0:
        return False
    row = conn.execute(
        "SELECT r.conversation_id, EXISTS ("
        " SELECT 1 FROM memory_evidence e JOIN source_spans s USING(source_id)"
        " WHERE e.card_id=? AND s.message_id=json_extract(r.message_ids,'$['||?||']')"
        " AND NOT EXISTS (SELECT 1 FROM source_forget_barriers b WHERE b.message_id=s.message_id))"
        " FROM source_heads h JOIN source_revisions r USING(session_id,revision_id)"
        " WHERE h.session_id=?", (card.id, card.turn_start, card.session_id)).fetchone()
    return bool(row and row[1] and (not conversation or row[0] == conversation))


def _one_message(conn, card):
    """An extra citation in another turn needs its own dependency check.

    The optional link reader only expands self-contained facts. A real
    fact-only export has no message links to check.
    """
    count, resolved, messages = conn.execute(
        "SELECT count(*),count(s.message_id),count(DISTINCT s.message_id)"
        " FROM memory_evidence e LEFT JOIN source_spans s USING(source_id) WHERE e.card_id=?",
        (card.id,)).fetchone()
    return count == resolved and messages <= 1


def _verified_ids(conn, cards, conversation, single_message):
    """A standalone MemoryStore has no source tables. A partial repository is not an export."""
    found = conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN"
        " ('source_revisions','source_heads','source_spans','memory_evidence','source_forget_barriers')"
    ).fetchone()[0]
    if found == 5:
        # A fact-only export has neither message identifiers nor conversation labels.
        if not conn.execute(
                "SELECT 1 FROM source_revisions UNION ALL SELECT 1 FROM source_heads UNION ALL SELECT 1 FROM source_spans"
                " UNION ALL SELECT 1 FROM memory_evidence UNION ALL SELECT 1 FROM source_forget_barriers LIMIT 1"
        ).fetchone():
            return set() if conversation else {c.id for c in cards}
        return {c.id for c in cards if _current_fact(conn, c, conversation)
                and (not single_message or _one_message(conn, c))}
    if found or conversation or conn.execute(
            "SELECT 1 FROM source_storage_mode UNION ALL SELECT 1 FROM source_archive_binding LIMIT 1"
    ).fetchone():
        return set()
    return {c.id for c in cards}


def current_fact_ids(store, cards, conversation="", *, single_message=False):
    """Check the row and its source in one snapshot, including after reset or replacement."""
    with store.read_snapshot():
        same = [c for c in cards if not c.forgotten and not c.forgotten_at and store.get(c.id) == c]
        return _verified_ids(store.conn, same, conversation, single_message)
