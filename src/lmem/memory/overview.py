"""Rebuild a reversible profile and relationship view from retained facts."""

from collections import defaultdict

from .memory_types import memory_type
from .schema import canonical_predicate, fact_value_identity
from .timebase import today_iso


def overview(store):
    """Return linked cards, never archived text. A view cannot outlive a forget
    operation or become evidence for another fact through a write-back.
    """
    day = today_iso()
    with store.read_snapshot():
        cards = store.all_cards()
        refs = store.conn.execute(
            "SELECT DISTINCT e.card_id,s.message_id FROM memory_evidence e "
            "JOIN source_spans s USING(source_id) WHERE NOT EXISTS "
            "(SELECT 1 FROM source_forget_barriers b WHERE b.message_id=s.message_id)"
        ).fetchall()
    sources = defaultdict(set)
    for cid, mid in refs:
        sources[cid].add(mid)
    # Never stitch across a forgotten, retracted or manually invalidated transition.
    retained = {c.id: c for c in cards if c.predicate and c.value and c.kind != "source_excerpt"
                and c.current_status(day) in {"active", "superseded"}}
    profile, turns, changes = defaultdict(list), defaultdict(list), []
    for card in retained.values():
        current = card.current_status(day) == "active"
        if not current:
            new = retained.get(card.superseded_by)
            if new and new.id != card.id and (new.subject, new.scope) == (card.subject, card.scope):
                changes.append((card, new))
            continue
        if (card.subject == "user" and card.scope == "personal" and not card.condition
                and card.assertion_type in {"fact", "opinion"} and memory_type(card) == "semantic"):
            slot = canonical_predicate(card.predicate)
            # Only coalesce matching semantic claims for display. Distinct events,
            # time-qualified values, speakers and conditions remain independent.
            key = (slot, fact_value_identity(slot, card.value), card.assertion_type, card.event_time)
            profile[key].append(card)
        for mid in sources[card.id]:
            if mid:
                turns[card.scope, mid].append(card)

    def recency(c):
        return (c.observed_at or c.valid_from, c.turn_start, c.id)

    items = []
    for group in profile.values():
        head = max(group, key=recency)
        support = set().union(*(sources[c.id] for c in group))
        items.append((head, len(group), len(support)))
    items.sort(key=lambda x: recency(x[0]), reverse=True)
    changes.sort(key=lambda pair: recency(pair[1]), reverse=True)
    related = [group for group in turns.values() if len(group) > 1]
    related.sort(key=lambda group: max(map(recency, group)), reverse=True)
    return items, changes, related
