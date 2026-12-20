"""A message erased by an explicit purge must never acquire a new interpretation."""

from dataclasses import replace

import pytest

from lmem.memory.schema import Turn
from systems.interactive import InteractiveMemory, LLMChoice
from test_event_flat_choice import Digest, ITEMS, LIST, PRIOR, follow


@pytest.mark.parametrize("minutes", [0, 30, None])
def test_erased_choice_never_rebinds_on_replay(tmp_path, minutes):
    options = dict(store_path=str(tmp_path / "replay.db"), llm=LLMChoice("mock"),
                   source_retention_minutes=minutes)
    earlier = replace(PRIOR, session_id="older", date="2028-02-24",
                      turns=[Turn("assistant", LIST.replace("Lakewood", "Riverside"))])
    turn = follow("I booked the second option.")
    with InteractiveMemory(backend=Digest((ITEMS[0], "Riverside, Pine Cove")), **options) as m:
        m.ingest_session(earlier)
        m.backend = Digest()
        m.ingest_session(PRIOR)
        m.ingest_session(turn)
        m.sources.purge_session("order", preview=False)
        m.sources.purge_session("places", preview=False)

    with InteractiveMemory(backend=Digest(), **options) as m:
        m.backend.prompts.append(None)
        result = m.ingest_session(turn)
        assert m.backend.prompts == [None]
        assert result["cards_added"] == result["pending_inputs"] == 0
        assert result["warning"] and not result["requires_resubmission"]
        assert not m.store.conn.execute("SELECT 1 FROM source_heads WHERE session_id='order'").fetchone()
        assert [c.session_id for c in m.store.all_cards()] == ["older"]
        # A fresh statement with the same ID is independent. A stale replay
        # must not displace the replacement as the current source revision.
        m.ingest_session(follow("I booked Oak Hill yesterday."))
        assert any("Oak Hill" in c.content for c in m.store.all_cards())
        head = m.store.conn.execute("SELECT revision_id FROM source_heads WHERE session_id='order'").fetchone()
        assert head
        m.ingest_session(turn)
        assert m.store.conn.execute("SELECT revision_id FROM source_heads WHERE session_id='order'").fetchone() == head
        assert len(m.backend.prompts) == 2


def test_purged_input_cannot_be_published_by_the_rule_writer():
    turn = follow("I booked the second option.")
    with InteractiveMemory(llm=LLMChoice("mock"), backend=Digest(), source_retention_minutes=0) as m:
        m.ingest_session(PRIOR)
        m.capture_source_session(turn)
        m.sources.purge_session("order", preview=False)
        stats = m.atoms.apply_atoms_with_stats(turn, [], sources_captured=True)
        assert not stats.rule_cards_added
        assert [c.session_id for c in m.store.all_cards()] == ["places"]
