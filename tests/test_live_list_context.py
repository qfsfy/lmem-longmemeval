"""A verified choice cannot depend on how long a transcript is kept."""

from dataclasses import replace
import re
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


class Selection(Digest):
    def __init__(self, text, value, *, refs=False, change=None, extra=()):
        super().__init__()
        self.atom = dict(kind="event", predicate="booked", object=value, quote=text[:-1],
                         date="", importance=.83, antecedents=["F0"] if refs else [])
        self.atom.update(change or {})
        self.extra = extra

    def complete(self, **kw):
        self.prompts.append(kw["user"])
        data = kw["schema"](atoms=[self.atom, *self.extra])
        return Completion(data=data, text=data.model_dump_json())


@pytest.mark.parametrize("refs", [False, True])
@pytest.mark.parametrize("minutes", [0, 30])
@pytest.mark.parametrize(("text", "reported", "expected"), [
    ("I booked the second option yesterday.", "Pine Cove", "Lakewood"),
    ("I booked the second option yesterday.", "the second option", "Lakewood"),
    ("我昨天预订了第二个。", "雾林", "Lakewood"),
    ("我昨天预订了最后一项。", "枫湾", "枫湾"),
    ("我昨天预订了最后一项。", "最后一项", "枫湾"),
])
def test_single_selected_name_agrees_with_its_verified_position(minutes, text, reported, expected, refs):
    with open_memory(":memory:", minutes) as m:
        m.ingest_session(PRIOR)
        parent, = m.store.all_cards()
        m.backend = Selection(text, reported, refs=refs)
        report = m.ingest_session(follow(text))
        assert len(m.backend.prompts) == 1 and "by the station" not in m.backend.prompts[0]
        assert report["atoms_extracted"] == report["atoms_accounted"] == report["atoms_added"] == 1
        child, = [c for c in m.store.all_cards() if c.session_id == "order"]
        assert (child.kind, child.predicate, child.value, child.event.focus) == ("atom", "booked", expected, expected)
        assert m.store.conn.execute("SELECT importance FROM atom_meta WHERE id=?", (child.id,)).fetchone()[0] == .83
        assert (child.event_time, child.time_precision) == ("2028-02-29", "day")
        assert m.store.fact_dependents([parent.id]) == {child.id: [parent.id]}
        assert {r["session_id"] for r in m.sources.reference_locations(child.id)} == {"order", "places"}
        m.sources.purge_session("places", preview=False)
        assert not m.store.all_cards()


@pytest.mark.parametrize(("value", "change"), [
    ("Travel voucher", {}),
    ("Pine Cove | room=small", {}),
    ("Pine Cove", {"predicate": "visited"}),
    ("Pine Cove", {"quote": "I booked"}),
    ("Pine Cove", {"assertion_type": "plan"}),
    ("Pine Cove", {"assertion_type": "negated"}),
    ("Pine Cove", {"update_intent": "uncertain"}),
    ("Pine Cove", {"scope": "work"}),
    ("Pine Cove", {"condition": "pending confirmation"}),
    ("Pine Cove", {"subject": "Alex"}),
])
def test_resolving_the_position_does_not_replace_a_distinct_model_claim(value, change):
    text = "I booked the second option yesterday."
    with open_memory(":memory:", 30) as m:
        m.ingest_session(PRIOR)
        m.backend = Selection(text, value, refs=True, change=change)
        report = m.ingest_session(follow(text))
        assert report["atoms_extracted"] == report["atoms_accounted"] == 1
        assert value in [c.value for c in m.store.all_cards() if c.session_id == "order"]


def test_choice_keeps_model_fields_even_if_the_base_name_is_a_sibling():
    text = "I booked the second option yesterday."
    with open_memory(":memory:", 0) as m:
        m.ingest_session(PRIOR)
        m.backend = Selection(text, "Pine Cove", change={"fields": ["room=small"]})
        m.ingest_session(follow(text))
        child, = [c for c in m.store.all_cards() if c.session_id == "order"]
        assert child.value == "Pine Cove | room=small"


@pytest.mark.parametrize("date", ["2028-02", "2028-02-26"])
@pytest.mark.parametrize("text,expected", [
    ("我昨天预订了最后一项。", "2028-02-29"),
    ("I booked the last option two days ago.", "2028-02-28"),
    ("I booked the last option.", ""),
])
def test_the_list_date_cannot_date_a_choice(text, date, expected):
    with open_memory(":memory:", 30) as m:
        m.ingest_session(PRIOR)
        m.backend = Selection(text, "Pine Cove", refs=True, change={"date": date})
        m.ingest_session(follow(text))
        child, = [c for c in m.store.all_cards() if c.session_id == "order"]
        assert (child.value, child.event_time) == ("枫湾", expected)
        assert child.time_precision == ("day" if expected else "unknown")


def test_no_choice_rewrite_with_multiple_claims():
    text = "I booked the second option yesterday."
    extra = [dict(kind="event", predicate="visited", object="Pine Cove", quote=text[:-1], date="", importance=.65)]
    with open_memory(":memory:", 0) as m:
        m.ingest_session(PRIOR)
        m.backend = Selection(text, "Pine Cove", refs=True, extra=extra)
        report = m.ingest_session(follow(text))
        assert report["atoms_extracted"] == report["atoms_accounted"] == 2
        assert sorted((c.predicate, c.value) for c in m.store.all_cards() if c.session_id == "order") == [
            ("booked", "Pine Cove"), ("visited", "Pine Cove")]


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


def seed_incomplete_lists(m):
    for sid, day, name in (("older", "2028-02-24", "Riverside"), ("places", PRIOR.date, "Lakewood")):
        m.backend = Digest((ITEMS[0], "Pine Cove"))
        m.ingest_session(replace(PRIOR, session_id=sid, date=day,
                                 turns=[Turn("assistant", LIST.replace("Lakewood", name))]))


class QuoteList(Digest):
    """Cite the actual second name from the last available source, without inventing a handle."""

    def complete(self, **kwargs):
        self.prompts.append(kwargs["user"])
        matches = re.findall(r"context=(span-\w+)[^\n]*\n[^\[]*?2\. \*\*(\w+)\*\*", kwargs["user"])
        atoms = []
        if matches:
            sid, name = matches[-1]
            atoms.append(dict(kind="event", predicate="booked", object=name, date="", importance=.8,
                              quote="I booked the second option",
                              supporting_quotes=[dict(source_id=sid, quote=name)]))
        data = kwargs["schema"](atoms=atoms)
        return Completion(data=data, text=data.model_dump_json())


@pytest.mark.parametrize("change", ["unchanged", "purge", "forget", "replace", "expire"])
def test_incomplete_lists_never_redirect_on_replay(tmp_path, change):
    db = tmp_path / "incomplete.db"
    turn = follow("I booked the second option.")
    with open_memory(db, 30) as m:
        seed_incomplete_lists(m)
        m.ingest_session(turn)
        parent, = [c for c in m.store.all_cards() if c.session_id == "places"]
        if change == "purge":
            m.sources.purge_session("places", preview=False)
        elif change == "forget":
            m.store.apply_forget("hide", [parent.id], [], turn.date)
        elif change == "replace":
            m.capture_source_session(replace(PRIOR, turns=[Turn("assistant", LIST.replace("Lakewood", "Bayview"))]))
        elif change == "expire":
            with m.store.write_connection():
                m.store.conn.execute("UPDATE archive.source_retention SET expires_at=0 WHERE item_id IN "
                                     "(SELECT message_id FROM source_messages WHERE session_id='places')")
    with open_memory(db, 30) as m:
        m.backend = QuoteList()
        m.ingest_session(turn)
        names = {c.value for c in m.store.all_cards() if c.session_id == "order"}
        assert not names.intersection({"Riverside", "Bayview"})
        assert ("Lakewood" in names) == (change == "unchanged")
        assert all("Riverside" not in prompt and "Bayview" not in prompt for prompt in m.backend.prompts)


def test_no_old_list_when_latest_reply_already_forgotten():
    with open_memory(":memory:", 30, (ITEMS[0], "Riverside, Pine Cove")) as m:
        seed_lists(m)
        parent, = [c for c in m.store.all_cards() if c.session_id == "places"]
        m.store.apply_forget("hide", [parent.id], [], "2028-03-01")
        m.backend = QuoteList()
        m.ingest_session(follow("I booked the second option."))
        assert not [c for c in m.store.all_cards() if c.session_id == "order"]
        assert not m.backend.prompts


def test_expired_incomplete_reply_cannot_publish_an_uncited_name():
    with open_memory(":memory:", 30) as m:
        seed_incomplete_lists(m)
        text = "I booked the second option."

        class Expire(Selection):
            def complete(self, **kwargs):
                with m.store.write_connection():
                    m.store.conn.execute("UPDATE archive.source_retention SET expires_at=0 WHERE item_id IN "
                                         "(SELECT message_id FROM source_messages WHERE session_id='places')")
                return super().complete(**kwargs)

        m.backend = Expire(text, "Lakewood")
        report = m.ingest_session(follow(text))
        assert "Lakewood" in m.backend.prompts[0]
        assert report["atoms_withdrawn"] == 1 and not report["cards_added"]


@pytest.mark.parametrize("text", ["I booked the second option.", "What was near the station?"])
@pytest.mark.parametrize("forget", [False, True])
def test_backup_refreshes_original_context_after_timeout(tmp_path, monkeypatch, text, forget):
    db = tmp_path / "timeout.db"
    with open_memory(db, 30) as m:
        seed_incomplete_lists(m)
        parent, = [c for c in m.store.all_cards() if c.session_id == "places"]
    with worker(db, Interrupted()) as m:
        if forget:
            m.backend.interrupt = lambda: m.store.apply_forget("hide", [parent.id], [], "2028-03-01")
        backup = QuoteList()
        monkeypatch.setattr(m, "_fallback_cfg", lambda: ModelConfig(name="local-backup"))
        monkeypatch.setattr(m, "_fallback_backend", lambda cfg: backup)
        m.ingest_session(follow(text))
        assert "Lakewood" in m.backend.prompts[0]
        if forget:
            assert all("Lakewood" not in prompt and "Riverside" not in prompt for prompt in backup.prompts)
        else:
            assert backup.prompts == m.backend.prompts


def test_retry_cannot_lift_an_older_incomplete_list(tmp_path):
    db = tmp_path / "recovery.db"
    with open_memory(db, 30) as m:
        seed_incomplete_lists(m)
    with worker(db, Interrupted()) as m:
        m.ingest_session(follow("I booked the second option."))
        m.sources.purge_session("places", preview=False)
        with m.store.write_connection():
            assert m.store.conn.execute("UPDATE source_retries SET ready_at=0").rowcount == 1
    with worker(db, QuoteList()) as m:
        assert m._recover_one()
        assert not m.backend.prompts
        assert not any(c.value == "Riverside" for c in m.store.all_cards())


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
