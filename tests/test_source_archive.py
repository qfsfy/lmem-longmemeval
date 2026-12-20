"""Physical separation, crash-safe upgrades and pairing of source archives."""
import hashlib
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

from lmem.memory import facts
from lmem.memory.input_pipeline import build_episodes
from lmem.memory.schema import MemoryCard, Session, Turn
from lmem.memory.sources import SOURCE_DDL, SourceRepository, SourceRetentionConflict, message_id
from lmem.memory.store import MemoryStore


TEXT = "I live in Austin. Source-only sentinel 17422."
SOURCE = Session("old", "2026-11-01", [Turn("user", TEXT)], conversation_id="chat")


def legacy_store(path):
    with MemoryStore(path) as db:
        db.conn.executescript(SOURCE_DDL.replace(", update_key TEXT NOT NULL DEFAULT ''", ""))
        db.conn.execute(
            "INSERT INTO source_messages VALUES (?,?,?,?,?,?,?,?)",
            (message_id(SOURCE, 0), "old", "chat", SOURCE.date, 0, "user", TEXT, "2026-11-02"))
        db.conn.execute("INSERT INTO pending_inputs VALUES ('p','old','chat',?,'unclear','pending')", (TEXT,))
        db.conn.commit()
        db.add_card(MemoryCard(id="one", session_id="old", observed_at=SOURCE.date, content=TEXT,
                               kind="profile", predicate="lives_in", value="Austin"))
        return Path(db.archive_path)


def test_archived_messages_pending_quotes_and_forget_spans_never_enter_main(tmp_path):
    path = tmp_path / "memory.sqlite3"
    with MemoryStore(path) as db:
        repo = SourceRepository(db)
        repo.capture(SOURCE, build_episodes(SOURCE))
        repo.defer(SOURCE, [{"quote": TEXT}])
        db.add_card(MemoryCard(id="one", session_id="old", content="lives_in: Austin",
                               kind="profile", predicate="lives_in", value="Austin"))
        db.apply_forget("request", ["one"], [("one", TEXT)], SOURCE.date)
        archive = Path(db.archive_path)
    with closing(sqlite3.connect(path)) as main, closing(sqlite3.connect(archive)) as raw:
        assert not main.execute("SELECT 1 FROM sqlite_master WHERE name IN ('source_messages','pending_inputs')").fetchone()
        assert TEXT not in "\n".join(main.iterdump())
        assert main.execute("SELECT evidence_span FROM forget_items").fetchone() == (
            hashlib.sha256(TEXT.encode()).hexdigest(),)
        assert raw.execute("SELECT content FROM source_messages").fetchone() == (TEXT,)
        assert raw.execute("SELECT quote FROM pending_inputs").fetchone() == (TEXT,)
    with MemoryStore(path) as db:
        repo = SourceRepository(db)
        assert repo._load(["old"]) == []
        db.restore_forget_cards("request")
        assert repo._load(["old"])[0].turns == SOURCE.turns


def test_interrupted_upgrade_preserves_both_copies_and_resumes_once(tmp_path, monkeypatch):
    path = tmp_path / "memory.sqlite3"
    archive = legacy_store(path)
    migrate = facts.migrate_legacy_cards

    def interrupted(store, *, archive_only):
        migrate(store, archive_only=archive_only)
        if not archive_only:
            raise RuntimeError("interrupted finalization")

    with monkeypatch.context() as patch:
        patch.setattr(facts, "migrate_legacy_cards", interrupted)
        with MemoryStore(path) as db, pytest.raises(RuntimeError, match="interrupted"):
            SourceRepository(db)
    for file in (path, archive):
        with closing(sqlite3.connect(file)) as conn:
            assert conn.execute("SELECT content FROM source_messages").fetchall() == [(TEXT,)]
            assert conn.execute("SELECT quote FROM pending_inputs").fetchall() == [(TEXT,)]
    for _ in range(2):
        with MemoryStore(path) as db:
            repo = SourceRepository(db)
            assert repo._load(["old"])[0].turns == SOURCE.turns
            assert db.conn.execute("SELECT captured_at FROM source_messages").fetchall() == [("2026-11-02",)]
            assert db.conn.execute("SELECT quote,update_key FROM pending_inputs").fetchall() == [(TEXT, "")]
            assert db.conn.execute("SELECT card_id FROM archive.legacy_cards").fetchall() == [("one",)]
            assert "Austin" in db.get("one").content and TEXT not in db.get("one").content
            assert repo.evidence_for("one")[0]["quote"] == TEXT
            assert TEXT.encode() not in path.read_bytes()
    with closing(sqlite3.connect(path)) as main:
        assert TEXT not in "\n".join(main.iterdump())
    with MemoryStore(path) as db:
        repo = SourceRepository(db)
        assert repo.purge_session("old")["counts"]["legacy_cards"] == 1
        repo.purge_session("old", preview=False)
        for table in ("source_messages", "pending_inputs", "legacy_cards"):
            assert not db.conn.execute(f"SELECT 1 FROM archive.{table}").fetchone()


def test_modified_archive_copy_blocks_source_removal(tmp_path, monkeypatch):
    path = tmp_path / "memory.sqlite3"
    legacy_store(path)
    migrate = facts.migrate_legacy_cards

    def changed(store, *, archive_only):
        migrate(store, archive_only=archive_only)
        if archive_only:
            store.conn.execute("UPDATE archive.source_messages SET content='bad copy'")

    monkeypatch.setattr(facts, "migrate_legacy_cards", changed)
    with MemoryStore(path) as db:
        with pytest.raises(SourceRetentionConflict, match="核对失败"):
            SourceRepository(db)
        assert db.conn.execute("SELECT content FROM main.source_messages").fetchone() == (TEXT,)
        assert db.conn.execute("SELECT ready FROM source_archive_binding").fetchone() == (0,)
        assert db.get("one").content == TEXT


def test_purge_failure_in_archive_rolls_back_changes_in_both_files(tmp_path):
    path = tmp_path / "memory.sqlite3"
    legacy_store(path)
    with MemoryStore(path) as db:
        repo = SourceRepository(db)
        db.conn.execute(
            "CREATE TRIGGER archive.reject_delete BEFORE DELETE ON source_messages "
            "BEGIN SELECT RAISE(ABORT, 'blocked'); END")
        with pytest.raises(sqlite3.IntegrityError, match="blocked"):
            repo.purge_session("old", preview=False)
    with MemoryStore(path) as db:
        SourceRepository(db)
        assert db.get("one") is not None
        assert not db.conn.execute("SELECT 1 FROM source_forget_barriers").fetchone()
        assert db.conn.execute("SELECT content FROM archive.source_messages").fetchall() == [(TEXT,)]
        assert db.conn.execute("SELECT card_id FROM archive.legacy_cards").fetchall() == [("one",)]


def test_missing_or_wrong_archive_never_recreated_or_read(tmp_path):
    path = tmp_path / "memory.sqlite3"
    with MemoryStore(path) as db, MemoryStore(path, space="work") as work:
        for store in (db, work):
            repo = SourceRepository(store)
            repo.capture(SOURCE, build_episodes(SOURCE))
        archive, other = Path(db.archive_path), Path(work.archive_path)
    assert archive != other and archive.is_file() and other.is_file()
    saved = archive.rename(tmp_path / "backup.sqlite3")
    with pytest.raises(SourceRetentionConflict, match="缺少"):
        MemoryStore(path)
    assert not archive.exists()
    other.rename(archive)
    with pytest.raises(SourceRetentionConflict, match="不匹配"):
        MemoryStore(path)
    archive.rename(other)
    saved.rename(archive)
    with pytest.raises(SourceRetentionConflict, match="原文归档"):
        MemoryStore(archive)
    with MemoryStore(path) as db:
        assert SourceRepository(db)._load(["old"])[0].turns == SOURCE.turns


def test_parallel_upgrade_and_direct_maintenance_reset(tmp_path):
    path = tmp_path / "memory.sqlite3"
    legacy_store(path)

    def upgrade(_):
        with MemoryStore(path) as db:
            assert SourceRepository(db)._load(["old"])[0].turns == SOURCE.turns
            return db.conn.execute("SELECT archive_id FROM archive.archive_identity").fetchone()

    with ThreadPoolExecutor(max_workers=3) as pool:
        assert len(set(pool.map(upgrade, range(3)))) == 1
    with MemoryStore(path) as maintenance:
        maintenance.reset()
    with MemoryStore(path) as db:
        SourceRepository(db)
        assert not db.all_cards()
        for table in ("source_messages", "pending_inputs", "legacy_cards"):
            assert not db.conn.execute(f"SELECT 1 FROM archive.{table}").fetchone()
