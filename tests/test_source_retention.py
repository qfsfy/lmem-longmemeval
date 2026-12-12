"""Temporary source bodies and durable provenance use independent lifetimes."""
import hashlib
import sqlite3
from types import SimpleNamespace

import pytest

from lmem.memory import sources
from lmem.memory.input_pipeline import build_episodes
from lmem.memory.schema import MemoryCard, Session, Turn
from lmem.memory.sources import SourceRepository, message_id
from lmem.memory.store import MemoryStore


TEXT = "Raw transcript sentinel 097. My new office is in Shenzhen."
SOURCE = Session("s", "2026-12-09", [Turn("user", TEXT)], conversation_id="chat")
NEXT = Session("next", "2026-12-10", [Turn("user", "Where is the office?")], conversation_id="chat")
MID = message_id(SOURCE, 0)
EMPTY = {"messages": 0, "pending": 0, "retries": 0}


@pytest.fixture
def clock(monkeypatch):
    now = SimpleNamespace(value=1_800_000_000.0)
    monkeypatch.setattr(sources, "time", SimpleNamespace(time=lambda: now.value))
    return now


@pytest.fixture
def db():
    with MemoryStore(":memory:") as store:
        yield store


def capture(repo, session=SOURCE):
    repo.capture(session, build_episodes(session))


def text_in(db, mid=MID):
    return db.conn.execute("SELECT content FROM source_messages WHERE message_id=?", (mid,)).fetchone()[0]


def queue(repo, now):
    return repo.store.write_txn(lambda: repo.schedule_retry(SOURCE, now))


def test_expiry_survives_reopen_and_keeps_facts_offsets_and_dedup(tmp_path, clock):
    path = tmp_path / "retention.sqlite3"
    with MemoryStore(path) as db:
        repo = SourceRepository(db)
        capture(repo)
        repo.defer(SOURCE, [dict(quote=TEXT, reason="unclear")])
        assert not repo.recallable(MID)
        card = MemoryCard(id="one", kind="fact", session_id="s", content="Office in Shenzhen",
                          observed_at=SOURCE.date)
        db.add_card(card)
        span = build_episodes(SOURCE)[0].spans[0]
        repo.record_evidence("one", [dict(source_id=span.source_id, session_id="s", quote=TEXT,
                                         start=0, end=len(TEXT))])
        locations = repo.reference_locations("one")
        assert locations and repo.evidence_for("one")[0]["quote"] == TEXT
        clock.value += 50
        assert repo.finalize_retention(SOURCE) == EMPTY
        assert repo.recallable(MID) and repo.context_for(NEXT)
        clock.value += 1799
        assert repo.expire_due() == EMPTY
        assert repo.recallable(MID)
        capture(repo)
        repo.finalize_retention(SOURCE)
    with MemoryStore(path) as db:
        repo = SourceRepository(db)
        repo.configure_retention(None)
        clock.value += 1
        # Read paths deny already-expired bodies even before a scheduled sweep.
        assert not repo.recallable(MID)
        assert repo.context_for(NEXT) == repo._load(["s"]) == repo.evidence_for("one") == []
        assert repo.lookup("", NEXT, card_ids=["one"]) == []
        assert repo.expire_due() == dict(messages=1, pending=1, retries=0)
        assert repo.expire_due() == EMPTY
        assert repo.reference_locations("one") == locations
        assert db.get("one").content == "Office in Shenzhen"
        capture(repo)
        repo.defer(SOURCE, [dict(quote=TEXT), dict(quote="Raw transcript")])
        repo.finalize_retention(SOURCE)
        assert text_in(db) == ""
        assert db.conn.execute("SELECT quote,reason,status FROM pending_inputs").fetchall() == [
            ("", "", "resolved")]
        assert db.conn.execute("SELECT count(*) FROM source_messages").fetchone() == (1,)
        assert not queue(repo, clock.value)
        assert repo.claim_retry(clock.value, clock.value + 60) is None


def test_zero_cleans_at_publication_and_retains_only_update_digest(db, clock):
    repo = SourceRepository(db)
    repo.configure_retention(0)
    capture(repo)
    repo.defer(SOURCE, [dict(quote=TEXT), dict(quote=TEXT, update_key="office:Shenzhen", reason=TEXT)])
    assert text_in(db) == TEXT and not repo.recallable(MID)
    assert db.write_txn(lambda: repo.finalize_retention(SOURCE)) == dict(messages=1, pending=2, retries=0)
    assert text_in(db) == ""
    assert not repo.context_for(NEXT) and not repo.recallable(MID)
    token = hashlib.sha256(b"office:Shenzhen").hexdigest()
    assert db.conn.execute("SELECT quote,reason,status,update_key FROM pending_inputs ORDER BY update_key"
                           ).fetchall() == [("", "", "expired", ""), ("", "", "pending", token)]
    ids = repo.pending_update_ids(NEXT, "office:Shenzhen")
    assert len(ids) == 1
    repo.finish_updates([(ids[0], "resolved")])
    repo.defer(SOURCE, [dict(quote=TEXT, update_key="office:Shenzhen", reason=TEXT)])
    assert not repo.pending_update_ids(NEXT, "office:Shenzhen")
    assert all(not row[0] and not row[1] for row in db.conn.execute("SELECT quote,reason FROM pending_inputs"))


def test_retry_hard_limit_survives_replay_lease_and_policy_changes(db, clock):
    repo = SourceRepository(db)
    repo.configure_retention(0)
    capture(repo)
    repo.defer(SOURCE, [dict(quote=TEXT)])
    revision = queue(repo, clock.value)
    assert repo.finalize_retention(SOURCE) == EMPTY  # Still pending.
    clock.value += 86399
    capture(repo)
    repo.defer(SOURCE, [dict(quote=TEXT)])
    job = repo.claim_retry(clock.value, clock.value + 500)
    assert job and job[0].turns == SOURCE.turns and job[1] == revision
    repo.configure_retention(None)
    assert not repo.recallable(MID)
    clock.value += 1
    assert not repo.retry_is_current(job[0], job[1], job[2])
    assert repo.finalize_retention(SOURCE) == dict(messages=1, pending=1, retries=1)
    assert not text_in(db)
    assert not db.conn.execute("SELECT 1 FROM source_retries").fetchall()
    assert not queue(repo, clock.value)


def test_expired_claim_without_sweeper_and_successful_retry(db, clock):
    repo = SourceRepository(db)
    capture(repo)
    queue(repo, clock.value)
    job = repo.claim_retry(clock.value, clock.value + 60)
    assert job
    clock.value += 20

    def publish():
        repo.finish_retry("s", job[1], job[2])
        repo.finalize_retention(job[0])
    db.write_txn(publish)
    assert repo.recallable(MID)
    clock.value += 30 * 60
    assert repo.claim_retry(clock.value, clock.value + 60) is None
    assert text_in(db) == ""


def test_timed_revision_does_not_delete_new_retry_or_extend_shared_text(db, clock):
    repo = SourceRepository(db)
    repo.configure_retention(1)
    capture(repo)
    repo.finalize_retention(SOURCE)
    clock.value += 40
    edited = Session("s", SOURCE.date, [*SOURCE.turns, Turn("user", "A second message")], "chat")
    capture(repo, edited)
    repo.finalize_retention(edited)
    amended = Session("s", SOURCE.date, [Turn("user", "Replacement text.")], "chat")
    capture(repo, amended)
    db.write_txn(lambda: repo.schedule_retry(amended, clock.value))
    clock.value += 20
    assert repo.expire_due() == dict(messages=1, pending=0, retries=0)
    assert not text_in(db)
    assert text_in(db, message_id(edited, 1)) == "A second message"
    assert repo.claim_retry(clock.value, clock.value + 10)[0].turns == amended.turns


def test_permanent_legacy_payload_and_unmarked_pending_survive_new_policy(db, clock):
    repo = SourceRepository(db)
    repo.configure_retention(None)
    capture(repo)
    repo.defer(SOURCE, [dict(quote=TEXT)])
    assert repo.recallable(MID)
    assert not db.conn.execute("SELECT 1 FROM archive.source_retention").fetchall()
    repo = SourceRepository(db)
    assert not repo.recallable(MID)
    repo.configure_retention(0)
    capture(repo)
    repo.defer(SOURCE, [dict(quote=TEXT)])
    repo.finalize_retention(SOURCE)
    clock.value += 31 * 86400
    assert repo.expire_due() == EMPTY
    assert text_in(db) == TEXT
    assert db.conn.execute("SELECT quote FROM pending_inputs").fetchall() == [(TEXT,)]


def test_legacy_archive_context_cannot_cross_conversations_under_temporary_policy(db):
    repo = SourceRepository(db)
    repo.configure_retention(None)
    capture(repo)
    db.add_card(MemoryCard(id="one", kind="fact", session_id="s", content=TEXT,
                           observed_at=SOURCE.date))
    unrelated = Session("elsewhere", NEXT.date, conversation_id="another")
    assert repo.lookup("", unrelated, card_ids=["one"])
    repo.configure_retention(30)
    assert not repo.recallable(MID)
    assert not repo.lookup("", unrelated, card_ids=["one"])
    assert not repo.lookup("", Session("unscoped", NEXT.date), card_ids=["one"])
    assert repo.lookup("", NEXT, card_ids=["one"]) and repo.context_for(NEXT)
    repo.configure_retention(0)
    assert not repo.context_for(NEXT) and not repo.lookup("", NEXT, card_ids=["one"])
    assert not repo._load(["s"]) and not repo._revision_spans("s")
    assert text_in(db) == TEXT


def test_cross_session_pending_cannot_outlive_its_finalized_source(db, clock):
    repo = SourceRepository(db)
    repo.configure_retention(1)
    capture(repo)
    repo.finalize_retention(SOURCE)
    clock.value += 55
    repo.configure_retention(None)
    capture(repo, NEXT)
    repo.defer(NEXT, [dict(session_id="s", quote=TEXT)])
    clock.value += 5
    assert repo.expire_due() == dict(messages=1, pending=1, retries=0)
    repo.defer(NEXT, [dict(session_id="s", quote="Raw transcript")])
    assert db.conn.execute("SELECT quote FROM pending_inputs").fetchall() == [("",)]


def test_no_due_is_read_only_and_expiry_rolls_back_together(db, clock):
    repo = SourceRepository(db)
    capture(repo)
    repo.defer(SOURCE, [dict(quote=TEXT)])
    repo.finalize_retention(SOURCE)
    statements = []
    db.conn.set_trace_callback(statements.append)
    assert repo.expire_due() == EMPTY
    db.conn.set_trace_callback(None)
    assert statements and all(s.strip().startswith("SELECT") for s in statements)
    clock.value += 1800
    db.conn.execute("CREATE TRIGGER archive.reject_scrub BEFORE UPDATE ON pending_inputs"
                    " BEGIN SELECT RAISE(ABORT, 'failed scrub'); END")
    with pytest.raises(sqlite3.IntegrityError, match="failed scrub"):
        repo.expire_due()
    assert text_in(db) == TEXT
    assert not repo.recallable(MID)
    db.conn.execute("DROP TRIGGER archive.reject_scrub")
    assert repo.expire_due() == dict(messages=1, pending=1, retries=0)


def test_purge_and_reset_cleanup_metadata_and_replay_remains_blocked(db, clock):
    repo = SourceRepository(db)
    capture(repo)
    repo.defer(SOURCE, [dict(quote=TEXT)])
    repo.finalize_retention(SOURCE)
    repo.purge_session("s", preview=False)
    assert not db.conn.execute("SELECT 1 FROM archive.source_retention").fetchall()
    capture(repo)
    repo.defer(SOURCE, [dict(quote=TEXT)])
    repo.finalize_retention(SOURCE)
    assert text_in(db) == "" and not repo.recallable(MID)
    assert not db.conn.execute("SELECT 1 FROM pending_inputs").fetchall()
    assert db.conn.execute("SELECT 1 FROM source_forget_barriers").fetchall()
    db.reset()
    assert not db.conn.execute("SELECT 1 FROM archive.source_retention").fetchall()


def test_derived_only_keeps_digests_and_never_creates_archive(db, clock):
    repo = SourceRepository(db, derived_only=True)
    capture(repo)
    repo.defer(SOURCE, [dict(quote=TEXT, update_key=TEXT, reason=TEXT)])
    assert repo.finalize_retention(SOURCE) == repo.expire_due() == EMPTY
    assert not repo.recallable(MID)
    assert not queue(repo, clock.value)
    assert TEXT not in "\n".join(db.conn.iterdump())
    assert "archive" not in {row[1] for row in db.conn.execute("PRAGMA database_list")}


@pytest.mark.parametrize("invalid", [-1, True, "30", 1.5, 10081])
def test_invalid_retention_rejected(db, invalid):
    with pytest.raises(ValueError):
        SourceRepository(db).configure_retention(invalid)
