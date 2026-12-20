"""A near-term ordinal refers to the source reply, even when its target cannot fit."""

from dataclasses import replace

import pytest

from lmem.llm.client import MockBackend
from lmem.memory.schema import Turn
from test_event_flat_choice import Digest, PRIOR, LIST, ITEMS, memory

NOW = "What was the second option for venues you just mentioned?"
COMPARE = "Compare the second option for venues you just mentioned with the previous list."


def add_list(m, sid, date, name, *, conversation="plan", gap=False):
    m.backend = Digest((ITEMS[0], "Pine Cove" if gap else f"{name}, Pine Cove"))
    source = replace(PRIOR, session_id=sid, date=date, conversation_id=conversation,
                     turns=[Turn("assistant", LIST.replace("Lakewood", name))])
    m.ingest_session(source)
    m.backend = MockBackend()
    card, = [c for c in m.store.all_cards() if c.session_id == sid]
    assert card.event.section_labels[0][1] == (None if gap else name)
    return source


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("old_conversation", ["plan", "other"])
def test_recent_gap_never_borrows_an_older_option(typed, old_conversation):
    with memory(typed_memory=typed, verify=False) as m:
        add_list(m, "old", "2026-01-01", "Riverside", conversation=old_conversation)
        add_list(m, "new", "2026-01-02", "Lakewood", gap=True)
        answer = m.answer(NOW, conversation_id="plan")
        assert not answer["evidence"] and not answer["generated"]


@pytest.mark.parametrize("typed", [False, True])
def test_recent_same_day_uses_capture_order_within_the_requested_conversation(typed):
    with memory(typed_memory=typed, verify=False) as m:
        add_list(m, "old", "2026-01-01", "Riverside")
        add_list(m, "new", "2026-01-01", "Lakewood")
        add_list(m, "elsewhere", "2026-01-01", "Juniper", conversation="other")
        answer = m.answer(NOW, conversation_id="plan")
        assert [c["session_id"] for c in answer["evidence"]] == ["new"]


def test_current_option_too_large_does_not_promote_smaller_old_reply():
    with memory(evidence_tokens=100, verify=False) as m:
        add_list(m, "old", "2026-01-01", "Riverside")
        assert m.answer(NOW, conversation_id="plan")["evidence"]
        add_list(m, "new", "2026-01-02", "西埠星河露天剧场")
        assert not m.answer(NOW, conversation_id="plan")["evidence"]


def test_replaced_turn_cannot_reuse_the_previous_revision_at_the_same_position():
    with memory(typed_memory=True, verify=False) as m:
        original = add_list(m, "new", "2026-01-02", "Lakewood")
        m.capture_source_session(replace(original, turns=[Turn("assistant", LIST.replace("Lakewood", "Quartz"))]))
        assert not m.answer(NOW, conversation_id="plan")["evidence"]


@pytest.mark.parametrize("gap", [False, True])
def test_host_has_no_conversation_binding_and_needs_a_unique_reply(gap):
    with memory(verify=False) as m:
        add_list(m, "old", "2026-01-01", "Riverside")
        fact, = m.recall_for_host(NOW)
        assert 'original option 2="Riverside"' in fact
        add_list(m, "new", "2026-01-02", "Lakewood", gap=gap)
        assert not m.recall_for_host(NOW)


def test_explicit_historical_cutoff_still_resolves_the_earlier_reply():
    with memory(typed_memory=True, verify=False) as m:
        add_list(m, "old", "2026-01-01", "Riverside")
        add_list(m, "other", "2026-01-01", "Juniper", conversation="other")
        add_list(m, "new", "2026-01-02", "Lakewood", gap=True)
        answer = m.answer("What was the second option for venues?", as_of="2026-01-01", conversation_id="plan")
        assert [c["session_id"] for c in answer["evidence"]] == ["old"]


@pytest.mark.parametrize("gap", [False, True])
def test_comparison_needs_the_position_from_both_replies(gap):
    with memory(typed_memory=True, verify=False) as m:
        add_list(m, "old", "2026-01-01", "Riverside")
        add_list(m, "new", "2026-01-02", "Lakewood", gap=gap)
        answer = m.answer(COMPARE, conversation_id="plan")
        assert {c["session_id"] for c in answer["evidence"]} == (set() if gap else {"old", "new"})
        assert len(m.recall_for_host(COMPARE)) == (0 if gap else 2)


@pytest.mark.parametrize("verb", ["mentioned", "recommended", "suggested"])
def test_hidden_latest_turn_cannot_expose_earlier_option(verb):
    question = NOW.replace("mentioned", verb)
    with memory(verify=False) as m:
        add_list(m, "old", "2026-01-01", "Riverside")
        add_list(m, "new", "2026-01-01", "Lakewood")
        assert [c["session_id"] for c in m.answer(question, conversation_id="plan")["evidence"]] == ["new"]
        card = next(c for c in m.store.all_cards() if c.session_id == "new")
        m.store.apply_forget("hide", [card.id], [], "2026-01-02")
        assert not m.answer(question, conversation_id="plan")["evidence"]
        assert not m.recall_for_host(question)
        # A later, visible answer may be used. The hidden turn still cannot
        # be skipped over to invent a comparison against the oldest list.
        add_list(m, "next", "2026-01-03", "Juniper")
        assert [c["session_id"] for c in m.answer(question, conversation_id="plan")["evidence"]] == ["next"]
        assert not m.answer(COMPARE, conversation_id="plan")["evidence"]


def test_purge_removes_turn_metadata_but_does_not_lift_conversation_scope():
    with memory(verify=False) as m:
        add_list(m, "old", "2026-01-01", "Riverside", conversation="other")
        add_list(m, "new", "2026-01-02", "Lakewood")
        m.sources.purge_session("new", preview=False)
        assert not m.answer(NOW, conversation_id="plan")["evidence"]
        assert [c["session_id"] for c in m.answer(NOW, conversation_id="other")["evidence"]] == ["old"]


def test_lexical_top_k_cannot_choose_the_latest_turn():
    from systems.retrieval import hybrid_retrieve

    with memory(typed_memory=True, verify=False) as m:
        for i in range(24):
            add_list(m, f"old{i}", f"2026-01-{i+1:02}", "Oak" + chr(65 + i),
                     conversation=f"other{i}" if i else "plan")
        add_list(m, "new", "2026-02-02", "Moss Lake Botanical Gardens")
        hits = hybrid_retrieve(m.store, None, NOW, None).cards
        assert len(hits) == 24 and all(c.session_id != "new" for c in hits)
        assert not m.answer(NOW, conversation_id="plan")["evidence"]
        assert not m.recall_for_host(NOW)
        assert m.search("venues")
        before = m.answer(NOW, as_of="2026-01-01", conversation_id="plan")
        assert [c["session_id"] for c in before["evidence"]] == ["old0"]
