"""Project fact intervals using only state transitions known on a given day."""

from collections import defaultdict
from dataclasses import replace

from .schema import CARD_COLUMNS, MemoryCard
from .timebase import normalize_day


SCHEMA = """
CREATE TABLE IF NOT EXISTS card_transitions(
  card_id TEXT NOT NULL, successor_id TEXT NOT NULL, kind TEXT NOT NULL,
  effective_on TEXT NOT NULL, reported_on TEXT NOT NULL,
  PRIMARY KEY(card_id, successor_id, kind, effective_on, reported_on)
);
CREATE TRIGGER IF NOT EXISTS drop_card_transitions AFTER DELETE ON cards BEGIN
  DELETE FROM card_transitions WHERE card_id=OLD.id;
END;
"""


def record_transition(cur, card_id, successor_id, kind, effective_on):
    # An edge between two assertions cannot be known before both observations.
    cur.execute(
        "INSERT OR IGNORE INTO card_transitions "
        "SELECT a.id,b.id,?,?,max(coalesce(a.observed_at,''),coalesce(b.observed_at,'')) "
        "FROM cards a JOIN cards b ON b.id=? WHERE a.id=?",
        (kind, effective_on or "", successor_id, card_id))


def migrate(conn):
    """Backfill only surviving, unambiguous version links in older stores."""
    if conn.execute("SELECT 1 FROM meta WHERE k='card_transitions_v1'").fetchone():
        return
    linked = conn.execute(
        "SELECT a.id,b.id,a.valid_from,a.valid_to,b.valid_from,b.observed_at,b.event_time "
        "FROM cards a JOIN cards b ON b.id=a.superseded_by").fetchall()
    for old, new, start, end, next_start, report, event in linked:
        # The previous writer closed an exact, late-reported event on its report day.
        if (normalize_day(event) and normalize_day(report) and event == next_start and end == report
                and (not start or start <= next_start) and next_start < end):
            end = next_start
            conn.execute("UPDATE cards SET valid_to=? WHERE id=?", (end, old))
        record_transition(conn, old, new, "supersede", end)
    for old, new in conn.execute("SELECT id,corrected_by FROM cards WHERE corrected_by<>''").fetchall():
        record_transition(conn, old, new, "correct", "")
    conn.execute("INSERT OR IGNORE INTO meta VALUES ('card_transitions_v1','1')")


def snapshot(conn, valid_at, known_at, *, legacy_as_of=False):
    """The selected card and its displayed end date must use the same knowledge snapshot."""
    transitions = defaultdict(list)
    cols = ",".join("c." + name for name in CARD_COLUMNS)
    rows = conn.execute(
        f"SELECT {cols},t.kind,t.effective_on,t.reported_on,t.successor_id FROM cards c "
        "LEFT JOIN card_transitions t ON t.card_id=c.id ORDER BY c.rowid")
    cards = {}
    for row in rows:
        cid = row[0]
        if cid not in cards:
            cards[cid] = MemoryCard.from_row(row[:len(CARD_COLUMNS)])
        if row[-4]:
            transitions[cid].append(row[-4:])
    visible = []
    for card in cards.values():
        if card.forget_request_id is not None and (
                not legacy_as_of or card.forgotten_as_of(valid_at)):
            continue
        if known_at:
            observed = normalize_day(card.observed_at)
            if observed > known_at or (not observed and not legacy_as_of):
                continue
            edges = transitions[card.id]
            if card.corrected_by:
                reports = [at for kind, _, at, successor in edges
                           if kind == "correct" and successor == card.corrected_by]
                if legacy_as_of or not reports or any(not at or at <= known_at for at in reports):
                    continue
                card = replace(card, corrected_by="")
            if card.superseded_by:
                closures = [(day, successor) for kind, day, at, successor in edges
                            if kind == "supersede" and day and (not at or at <= known_at)]
                if any(kind == "supersede" for kind, *_ in edges):
                    end, successor = min(closures) if closures else (None, None)
                    card = replace(card, valid_to=end, superseded_by=successor)
        if card.active_at(valid_at):
            visible.append(card)
    return visible
