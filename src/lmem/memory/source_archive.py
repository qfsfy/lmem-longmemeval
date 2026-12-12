"""Pair each archive-enabled space with its own SQLite source file.

Only the two text-bearing source tables move. Their names remain unchanged on
the shared connection, so provenance joins, read snapshots and write batches
still use the same connection and lock as the cards.
"""
from __future__ import annotations

from pathlib import Path
from uuid import uuid4


class SourceRetentionConflict(ValueError):
    """A retention policy or archive identity does not match this space."""


PAYLOAD_TABLES = ("source_messages", "pending_inputs")
PAYLOAD_DDL = """
CREATE TABLE IF NOT EXISTS {schema}.source_messages(
 message_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, conversation_id TEXT,
 date TEXT NOT NULL, turn_index INTEGER NOT NULL, role TEXT NOT NULL,
 content TEXT NOT NULL, captured_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS {schema}.idx_source_conversation ON source_messages(conversation_id, date);
CREATE INDEX IF NOT EXISTS {schema}.idx_source_session_turn ON source_messages(session_id, turn_index);
CREATE TABLE IF NOT EXISTS {schema}.pending_inputs(
 pending_id TEXT PRIMARY KEY, session_id TEXT, conversation_id TEXT,
 quote TEXT, reason TEXT, status TEXT DEFAULT 'pending', update_key TEXT NOT NULL DEFAULT ''
);
"""


def archive_path(path: str) -> str:
    return ":memory:" if path == ":memory:" else path + ".archive.sqlite3"


def _tables(conn, schema):
    return {row[0] for row in conn.execute(
        f"SELECT name FROM {schema}.sqlite_master WHERE type='table'")}


def is_attached(conn):
    return any(row[1] == "archive" for row in conn.execute("PRAGMA database_list"))


def _binding(conn):
    return conn.execute("SELECT archive_id,ready FROM main.source_archive_binding WHERE singleton=1").fetchone()


def _attach(store, *, required):
    conn = store.conn
    if is_attached(conn):
        return
    path = store.archive_path
    if path != ":memory:":
        target = Path(path)
        if target.is_symlink() or (target.is_file() and target.stat().st_nlink != 1):
            raise SourceRetentionConflict("原文归档不能是符号链接或硬链接")
        if required and not target.is_file():
            raise SourceRetentionConflict("缺少配对的原文归档，请从同一份备份恢复主库与 .archive.sqlite3")
    conn.execute("ATTACH DATABASE ? AS archive", (path,))
    conn.execute("PRAGMA archive.secure_delete=ON")


def _validate(conn, identity):
    tables = _tables(conn, "archive")
    if not {*PAYLOAD_TABLES, "legacy_cards", "archive_identity"} <= tables:
        raise SourceRetentionConflict("原文归档不完整，请恢复同一份备份中的数据库")
    if conn.execute("SELECT archive_id FROM archive.archive_identity").fetchall() != [(identity,)]:
        raise SourceRetentionConflict("原文归档与当前记忆库不匹配，请检查是否恢复了同一份备份")
    # An old client could have recreated the old tables, shadowing the archive.
    if set(PAYLOAD_TABLES).intersection(_tables(conn, "main")):
        raise SourceRetentionConflict("主库中又出现旧版原文表，请停止旧版客户端并核对备份")


def reopen_archive(store):
    """Direct MemoryStore users such as maintenance paths must see the pair too."""
    binding = _binding(store.conn)
    if binding and binding[1]:
        _attach(store, required=True)
        _validate(store.conn, binding[0])


def _create_payload_tables(conn, schema):
    # executescript would implicitly commit an enclosing BEGIN IMMEDIATE.
    for statement in PAYLOAD_DDL.format(schema=schema).split(";"):
        if statement.strip():
            conn.execute(statement)
    columns = {r[1] for r in conn.execute(f"PRAGMA {schema}.table_info(pending_inputs)")}
    if "update_key" not in columns:
        conn.execute(f"ALTER TABLE {schema}.pending_inputs ADD COLUMN update_key TEXT NOT NULL DEFAULT ''")


def _retention_schema(conn):
    """Keep deadlines and their payloads in the same SQLite file, even in WAL mode.

    Never backfill the table from existing messages. Legacy and explicitly permanent
    archives have no deadlines. A reset/purge deletes the corresponding metadata;
    normal expiry keeps the hashes so a replay cannot restore erased text.
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS archive.source_retention(
          kind TEXT NOT NULL, item_id TEXT NOT NULL, revision_id TEXT NOT NULL,
          owner_id TEXT NOT NULL, expires_at REAL NOT NULL, minutes INTEGER NOT NULL,
          finalized INTEGER NOT NULL DEFAULT 0, erased INTEGER NOT NULL DEFAULT 0,
          PRIMARY KEY(kind,item_id))
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS archive.idx_source_due "
                 "ON source_retention(expires_at) WHERE erased=0")
    conn.execute("CREATE INDEX IF NOT EXISTS archive.idx_source_retention_revision "
                 "ON source_retention(revision_id) WHERE finalized=0 AND erased=0")
    conn.execute("CREATE INDEX IF NOT EXISTS archive.idx_source_retention_owner "
                 "ON source_retention(owner_id) WHERE finalized=0 AND erased=0")
    for kind, table in (("message", "source_messages"), ("pending", "pending_inputs")):
        conn.execute(f"""
            CREATE TRIGGER IF NOT EXISTS archive.clear_{kind}_retention
            AFTER DELETE ON {table} BEGIN
              DELETE FROM source_retention WHERE kind='{kind}' AND item_id=OLD.{kind}_id;
            END
        """)


def _legacy_payloads(conn):
    existing = _tables(conn, "main")
    for name in PAYLOAD_TABLES:
        if name in existing:
            original = {r[1] for r in conn.execute(f"PRAGMA main.table_info({name})")}
            columns = [r[1] for r in conn.execute(f"PRAGMA archive.table_info({name})") if r[1] in original]
            if len(columns) != len(original):
                raise SourceRetentionConflict("旧版原文表包含未知字段，已保留原表，请先检查数据库版本")
            yield name, columns


def initialize_sources(store, *, derived_only):
    """Commit the archive before removing any source text from a legacy main DB.

    SQLite in WAL mode cannot promise crash-atomic commits across files. Store a
    stable pairing id in main first, then commit only archive copies, then verify
    and finalize main. Each phase rechecks the marker inside its write lock so a
    restart or another process can safely finish an interrupted upgrade.
    """
    conn = store.conn
    if derived_only:
        store.write_txn(lambda: _create_payload_tables(conn, "main"))
        return

    from .facts import migrate_legacy_cards

    if not _binding(conn):
        store.write_txn(lambda: conn.execute(
            "INSERT OR IGNORE INTO main.source_archive_binding VALUES (1,?,0)", (uuid4().hex,)))
    identity, ready = _binding(conn)
    _attach(store, required=ready)
    if ready:
        _validate(conn, identity)
        store.write_txn(lambda: _retention_schema(conn))
        return

    def preserve():
        if _binding(conn)[1]:
            return
        tables = _tables(conn, "archive")
        if not tables:
            conn.execute("CREATE TABLE archive.archive_identity(archive_id TEXT PRIMARY KEY)")
            conn.execute("INSERT INTO archive.archive_identity VALUES (?)", (identity,))
        elif ("archive_identity" not in tables or
              conn.execute("SELECT archive_id FROM archive.archive_identity").fetchall() != [(identity,)]):
            raise SourceRetentionConflict("原文归档已被其他数据库使用，未覆盖原文件")
        _create_payload_tables(conn, "archive")
        _retention_schema(conn)
        for name, fields in _legacy_payloads(conn):
            columns = ",".join(fields)
            conn.execute(f"INSERT OR IGNORE INTO archive.{name} ({columns}) SELECT {columns} FROM main.{name}")
        migrate_legacy_cards(store, archive_only=True)

    def finalize():
        if _binding(conn)[1]:
            return
        legacy = list(_legacy_payloads(conn))
        for name, fields in legacy:
            # Probe the destination by primary key. An EXCEPT over two large
            # transcripts could spill a third plaintext copy to a temp file.
            same = " AND ".join(f"copy.{field} IS old.{field}" for field in fields)
            changed = conn.execute(
                f"SELECT 1 FROM main.{name} old WHERE NOT EXISTS "
                f"(SELECT 1 FROM archive.{name} copy WHERE {same}) LIMIT 1"
            ).fetchone()
            if changed or conn.execute(
                f"SELECT (SELECT COUNT(*) FROM main.{name}) != (SELECT COUNT(*) FROM archive.{name})"
            ).fetchone()[0]:
                raise SourceRetentionConflict("原文归档核对失败，已保留主库原表，请停止旧版写入后检查备份")
        migrate_legacy_cards(store, archive_only=False)
        for name, _ in legacy:
            conn.execute(f"DROP TABLE main.{name}")
        conn.execute("UPDATE main.source_archive_binding SET ready=1 WHERE singleton=1")
        return bool(legacy or conn.execute("SELECT 1 FROM archive.legacy_cards LIMIT 1").fetchone())

    conn.execute("PRAGMA main.secure_delete=ON")
    store.write_txn(preserve)
    migrated = store.write_txn(finalize)
    _validate(conn, identity)
    if migrated and store.path != ":memory:":
        # Publish the scrubbed pages to the main file as soon as readers allow.
        # An older pinned reader may still defer the checkpoint until close.
        conn.execute("PRAGMA main.wal_checkpoint(TRUNCATE)").fetchone()
