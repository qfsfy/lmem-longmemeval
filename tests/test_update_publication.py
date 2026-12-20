"""Check a concurrent change between model review and publication."""

import pytest

from lmem.llm.client import Completion, MockBackend
from lmem.memory.grounding import contextual_episodes, ground_atom
from lmem.memory.schema import Session, Turn
from lmem.runtime import FallbackConfig
from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice


OLD = Session("earlier", "2030-01-01", [Turn("user", "I live in Bristol.")], "first")
NEW = Session("later", "2030-01-07", [Turn("user", "I changed homes and live in Exeter.")], "second")


class Review(MockBackend):
    def __init__(self):
        self.tasks = []

    def complete(self, *, task, schema, **kwargs):
        self.tasks.append(task)
        if task == "extract":
            return Completion(data=schema(atoms=[]))
        if task == "read_update_timeline":
            return Completion(data=None)
        assert task == "adjudicate_update"
        self.during_review()
        decision = dict(field=1, turn=1, value_now="Exeter", event="life_change", evidence="changed homes")
        return Completion(data=schema.model_validate({"decisions": [decision]}))


def seed(memory):
    old, _ = ground_atom(dict(kind="profile", predicate="lives_in", object="Bristol", importance=0.8,
                              quote=OLD.turns[0].content, date=""), contextual_episodes(OLD)[0])
    memory.atoms.apply_atoms_with_stats(OLD, [old])
    card, = memory.store.all_cards()
    return card


@pytest.mark.parametrize("change", ["visible", "blocked", "expired", "purged"])
def test_reviewed_update_keeps_only_the_new_claim_pending_if_its_support_disappears(change):
    backend = Review()
    choice = LLMChoice("openai", "test", "http://127.0.0.1:1/v1", "dummy")
    with InteractiveMemory(choice, EmbedChoice("none"), ":memory:", backend=backend,
                           fallback=FallbackConfig(enabled=False)) as memory:
        seed(memory)
        conn = memory.store.conn

        def change_support():
            if change == "purged":
                memory.sources.purge_session(OLD.session_id, preview=False)
            elif change == "blocked":
                with memory.store.write_connection():
                    conn.execute("INSERT INTO source_forget_barriers "
                                 "SELECT 'request','related','key',message_id FROM source_messages "
                                 "WHERE session_id=?", (OLD.session_id,))
            elif change == "expired":
                with memory.store.write_connection():
                    conn.execute("UPDATE archive.source_retention SET expires_at=0 WHERE item_id IN "
                                 "(SELECT message_id FROM source_messages WHERE session_id=?)", (OLD.session_id,))

        backend.during_review = change_support
        result = memory.ingest_session(NEW)
        assert "adjudicate_update" in backend.tasks
        active = memory.store.active_slot("user", "personal", "lives_in", NEW.date)
        pending = conn.execute("SELECT session_id,quote,reason,length(update_key) FROM pending_inputs "
                               "WHERE status='pending'").fetchall()
        if change == "visible":
            assert [c.value for c in active] == ["Exeter"]
            assert not result["updates_pending"] and not pending
        else:
            assert [c.value for c in active] == ([] if change == "purged" else ["Bristol"])
            assert not result["atoms_added"] and not result["rule_cards_added"]
            assert result["updates_pending"] == result["atoms_held_for_review"] == 1
            assert pending == [(NEW.session_id, NEW.turns[0].content, "unconfirmed_update", 64)]
            assert not any(c.session_id == NEW.session_id for c in memory.store.all_cards())
            # A later explicit confirmation needs only the new user's claim.
            text = "I confirm that I live in Exeter."
            later = Session("confirmed", "2030-01-10", [Turn("user", text)], NEW.conversation_id)
            confirmed, _ = ground_atom(dict(kind="profile", predicate="lives_in", object="Exeter",
                                            importance=0.8, quote=text, date="", intent_quote=text,
                                            update_intent="confirmation"), contextual_episodes(later)[0])
            memory.atoms.apply_atoms_with_stats(later, [confirmed], semantic_updates=True)
            assert conn.execute("SELECT status FROM pending_inputs").fetchall() == [("resolved",)]
            home, = memory.store.active_slot("user", "personal", "lives_in", later.date)
            assert home.value == "Exeter"
            assert {r["session_id"] for r in memory.sources.reference_locations(home.id)} == {later.session_id}


@pytest.mark.parametrize("semantic_updates", [False, True])
def test_withdrawn_support_cannot_be_bypassed_by_a_rule_for_the_same_slot(semantic_updates):
    with InteractiveMemory(LLMChoice("mock"), EmbedChoice("none"), ":memory:") as memory:
        seed(memory)
        session = Session("new", NEW.date, [Turn("user", "I live in Exeter.")], "second")
        earlier, = contextual_episodes(OLD)[0].spans
        atom, _ = ground_atom(dict(kind="profile", predicate="lives_in", object="Exeter", importance=0.8,
                                   quote=session.turns[0].content, date=""), contextual_episodes(session)[0])
        atom["source_refs"].append(dict(source_id=earlier.source_id, role="user", turn_index=0,
                                        session_id=OLD.session_id, start=earlier.start, end=earlier.end,
                                        quote=earlier.text, evidence_kind="supporting"))
        memory.sources.purge_session(OLD.session_id, preview=False)
        result = memory.atoms.apply_atoms_with_stats(session, [atom], semantic_updates=semantic_updates)
        assert result.atoms_withdrawn == 1
        assert not result.updates_pending and not result.rule_cards_added
        assert not memory.store.all_cards()
