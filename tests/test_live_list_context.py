"""A verified choice cannot depend on how long a transcript is kept."""

from dataclasses import replace
import sqlite3

import pytest

from lmem.config import ModelConfig
from lmem.llm.client import Completion
from lmem.memory.schema import Turn
from lmem.runtime import FallbackConfig
from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice
from test_event_flat_choice import Digest, ITEMS, LIST, PRIOR, follow


class Interrupted(Digest):
    def __init__(self):
        super().__init__()
        self.interrupt = None

    def complete(self, **kwargs):
        self.prompts.append(kwargs["user"])
        if self.interrupt:
            self.interrupt()
        raise TimeoutError("local test")


def worker(db, backend):
    return InteractiveMemory(LLMChoice("openai", "local", "http://127.0.0.1:1/v1", "dummy"),
                             EmbedChoice("none"), str(db), backend=backend, fallback=FallbackConfig(enabled=False))


def open_memory(path, minutes, items=ITEMS):
    return InteractiveMemory(LLMChoice("mock"), backend=Digest(items), store_path=str(path),
                             source_retention_minutes=minutes)


@pytest.mark.parametrize("minutes", [0, 30, None])
@pytest.mark.parametrize("text", ["我昨天预订了第二个。", "I booked the second option yesterday."])
def test_complete_choice_never_opens_the_previous_transcript(tmp_path, monkeypatch, text, minutes):
    db = tmp_path / "facts.db"
    with open_memory(db, minutes) as m:
        m.ingest_session(PRIOR)
        parent, = m.store.all_cards()
    with open_memory(db, minutes) as m:
        m.backend.prompts.append(None)
        calls = []
        original = m.sources.context_for

        def trace(session):
            calls.append(session.session_id)
            return original(session)

        monkeypatch.setattr(m.sources, "context_for", trace)
        m.ingest_session(follow(text))
        assert "by the station" not in m.backend.prompts[-1]
        assert "mentioned_item" in m.backend.prompts[-1] and "Lakewood" in m.backend.prompts[-1]
        child, = [c for c in m.store.all_cards() if c.session_id == "order"]
        assert (child.value, child.event_time) == ("Lakewood", "2028-02-29")
        assert m.store.fact_dependents([parent.id]) == {child.id: [parent.id]}
        assert {r["session_id"] for r in m.sources.reference_locations(child.id)} == {"order", "places"}
        if minutes != 0:
            assert not calls
            assert original(follow(text))  # The archive itself is still available.
        m.sources.purge_session("places", preview=False)
        assert not m.store.all_cards()


@pytest.mark.parametrize("text", ["I booked the second option.", "I considered the fourth one.",
                                  "How much was the first option?", "She chose the first one."])
def test_unverified_or_incomplete_choice_still_gets_normal_context(tmp_path, text):
    with open_memory(tmp_path / "full.db", 30, (ITEMS[0], "Pine Cove")) as m:
        m.ingest_session(PRIOR)
        m.ingest_session(follow(text))
        assert "by the station" in m.backend.prompts[-1]
        assert "mentioned_item" not in m.backend.prompts[-1]
        assert not [c for c in m.store.all_cards() if c.session_id == "order" and c.value == "Lakewood"]


def seed_lists(m, *, missing=False):
    older = replace(PRIOR, session_id="older", date="2028-02-24",
                    turns=[Turn("assistant", LIST.replace("Lakewood", "Riverside"))])
    m.ingest_session(older)
    m.backend = Digest((ITEMS[0], "Pine Cove") if missing else ITEMS)
    m.ingest_session(PRIOR)
    assert {c.event.section_labels[0][1] for c in m.store.all_cards()} == {
        None if missing else "Lakewood", "Riverside"
    }


@pytest.mark.parametrize("minutes", [0, 30, None])
@pytest.mark.parametrize("missing", [False, True])
def test_purge_during_extraction_never_redirects_a_choice_to_an_older_reply(tmp_path, minutes, missing):
    db = tmp_path / "lists.db"
    turn = follow("我昨天预订了第二个。")
    with open_memory(db, minutes, (ITEMS[0], "Riverside, Pine Cove")) as m:
        seed_lists(m, missing=missing)

        class Withdraw(Digest):
            def complete(self, **kwargs):
                self.prompts.append(None)
                m.sources.purge_session("places", preview=False)
                return super().complete(**kwargs)

        m.backend = Withdraw()
        report = m.ingest_session(turn)
        assert len(m.backend.prompts) == 2
        if not missing:
            assert "Lakewood" in m.backend.prompts[-1]
        assert [c.session_id for c in m.store.all_cards()] == ["older"]
        assert "清单" in report["warning"]
    with open_memory(db, minutes) as m:
        m.backend.prompts.append(None)
        m.ingest_session(turn)
        assert m.backend.prompts == [None]
        assert [c.session_id for c in m.store.all_cards()] == ["older"]
        # A genuinely new statement with the same session ID is independent.
        m.ingest_session(follow("I booked Oak Hill yesterday."))
        assert any("Oak Hill" in c.content for c in m.store.all_cards() if c.session_id == "order")


@pytest.mark.parametrize("change", ["expire", "forget", "replace", "purge"])
def test_model_claim_is_published_only_with_the_original_visible_choice(tmp_path, change):
    with open_memory(tmp_path / "claim.db", 30) as m:
        m.ingest_session(PRIOR)
        parent, = m.store.all_cards()

        class Review(Digest):
            def complete(self, **kwargs):
                self.prompts.append(kwargs["user"])
                if change == "expire":
                    with m.store.write_connection():
                        m.store.conn.execute("UPDATE archive.source_retention SET expires_at=0 WHERE item_id IN "
                                             "(SELECT message_id FROM source_messages WHERE session_id='places')")
                    m.sources.expire_due()
                elif change == "forget":
                    m.store.apply_forget("forget-place", [parent.id], [], "2028-03-01")
                elif change == "replace":
                    m.capture_source_session(replace(PRIOR, turns=[Turn("assistant", "That list changed.")]))
                else:
                    m.sources.purge_session("places", preview=False)
                data = kwargs["schema"](atoms=[dict(kind="event", predicate="booked", object="Lakewood",
                                                    date="", importance=0.7, quote="I booked the second option",
                                                    antecedents=["F0"])])
                return Completion(data=data, text=data.model_dump_json())

        m.backend = Review()
        report = m.ingest_session(follow("I booked the second option."))
        assert "mentioned_item" in m.backend.prompts[0] and "by the station" not in m.backend.prompts[0]
        assert report["atoms_extracted"] == report["atoms_accounted"] == 1
        later = [c for c in m.store.all_cards() if c.session_id == "order"]
        if change == "expire":
            assert len(later) == report["atoms_added"] == 1
            assert m.store.fact_dependents([parent.id]) == {later[0].id: [parent.id]}
        else:
            assert not later and report["atoms_withdrawn"] == 1 and not report["pending_inputs"]


@pytest.mark.parametrize("withdraw", [True, False])
def test_backup_model_cannot_receive_a_different_list(tmp_path, monkeypatch, withdraw):
    db = tmp_path / "backup.db"
    with open_memory(db, 30, (ITEMS[0], "Riverside, Pine Cove")) as m:
        seed_lists(m)

    backup = Digest()
    backup.prompts.append(None)
    with worker(db, Interrupted()) as m:
        if withdraw:
            m.backend.interrupt = lambda: m.sources.purge_session("places", preview=False)
        monkeypatch.setattr(m, "_fallback_cfg", lambda: ModelConfig(name="local-backup"))
        monkeypatch.setattr(m, "_fallback_backend", lambda cfg: backup)
        report = m.ingest_session(follow("我昨天预订了第二个。"))
        assert len(m.backend.prompts) == 1 and "mentioned_item" in m.backend.prompts[0]
        assert report["degraded_to"] == "fallback"
        if withdraw:
            assert backup.prompts == [None] and not report["cards_added"]
        else:
            assert backup.prompts == [None, m.backend.prompts[0]]
            assert report["cards_added"] == 1


@pytest.mark.parametrize("withdraw", [True, False])
def test_recovery_after_reopening_uses_the_same_position_or_abstains(tmp_path, withdraw):
    db = tmp_path / "retry.db"
    with open_memory(db, 30, (ITEMS[0], "Riverside, Pine Cove")) as m:
        seed_lists(m)

    with worker(db, Interrupted()) as m:
        if withdraw:
            m.backend.interrupt = lambda: m.sources.purge_session("places", preview=False)
        m.ingest_session(follow("我昨天预订了第二个。"))
        assert len(m.backend.prompts) == 1 and "mentioned_item" in m.backend.prompts[0]
        with m.store.write_connection():
            assert m.store.conn.execute("UPDATE source_retries SET ready_at=0").rowcount == 1
    with worker(db, Digest()) as m:
        m.backend.prompts.append(None)
        assert m._recover_one()
        assert not m.store.conn.execute("SELECT 1 FROM source_retries").fetchone()
        children = [c for c in m.store.all_cards() if c.session_id == "order"]
        if withdraw:
            assert not children and len(m.backend.prompts) == 1
        else:
            assert len(children) == 1 and children[0].value == "Lakewood"
            assert "mentioned_item" in m.backend.prompts[-1] and "by the station" not in m.backend.prompts[-1]


def test_migrating_old_revision_metadata_and_purging_choice(tmp_path):
    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(db)
    try:
        conn.execute("CREATE TABLE source_revisions (revision_id TEXT PRIMARY KEY, session_id TEXT NOT NULL,"
                     " conversation_id TEXT, date TEXT NOT NULL, message_ids TEXT NOT NULL,"
                     " captured_at TEXT DEFAULT CURRENT_TIMESTAMP)")
    finally:
        conn.close()
    turn = follow("I picked the second option.")
    with open_memory(db, 30) as m:
        m.ingest_session(PRIOR)
        m.ingest_session(turn)
        pin = m.sources.choice_digest(turn)
        assert pin and len(pin) == 64 and int(pin, 16)
        assert m.sources.choice_digest(PRIOR) is None
    with open_memory(db, 30) as m:
        assert m.sources.choice_digest(turn) == pin
        m.sources.purge_session("order", preview=False)
        assert m.sources.choice_digest(turn) is None
