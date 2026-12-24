"""SQLite 持久化 + 进程内 BM25 索引（v2：遗忘与强度衰减改造，design.md §2/§3/§6）。

规模假设：单用户记忆库为 10^3~10^5 张卡片，BM25 全量内存索引足够。

本轮关键契约：
- 共享 CARD_COLUMNS 作为 to_row/from_row/SELECT/INSERT 的唯一顺序来源，禁止 SELECT *；
- add_card 三态返回 inserted|updated|skipped_tombstone（全局墓碑是唯一防复活漏斗）；
- touch：单事务批量去重，forgotten 三字段不变（skipped_forgotten）、
  valid_to 非空只计 historical_touch，不写 atom_meta；
- search：单一 visibility 五视图候选池（同一 allowed ids 同时供 BM25 与 dense），
  decay 开启时仅在固定 k 集合内乘 R 重排（不新增淘汰）；
- forget/restore 只写 forget_request_id/forgotten_at 与独立审计/墓碑表，
  forget/restore 链无 DELETE FROM cards（物理删除仅保留既有显式入口）。
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import threading
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from . import bitemporal
from .schema import (CARD_COLUMNS, PREDICATE_ALIASES, MemoryCard, canonical_predicate, current_interval_status,
                     normalize_card_dates, legacy_tombstone_match, card_fact_key)
from .strength import DecayConfig, rerank_in_place, utility_ema
from .source_archive import SourceRetentionConflict, archive_path, is_attached, reopen_archive
from .timebase import normalize_day, query_dates, today_iso
from ..textutils import tokenize

_DDL = """
CREATE TABLE IF NOT EXISTS cards(
  id TEXT PRIMARY KEY, kind TEXT, content TEXT, subject TEXT, predicate TEXT, value TEXT,
  valid_from TEXT, valid_to TEXT, observed_at TEXT, session_id TEXT,
  turn_start INTEGER, turn_end INTEGER, confidence REAL, version INTEGER, superseded_by TEXT,
  last_accessed TEXT DEFAULT '', access_count INTEGER DEFAULT 0, utility REAL,
  forget_request_id TEXT, forgotten_at TEXT, corrected_by TEXT NOT NULL DEFAULT '',
  atom_kind TEXT NOT NULL DEFAULT '', event_data TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS sessions(
  session_id TEXT PRIMARY KEY, date TEXT, n_turns INTEGER
);
CREATE TABLE IF NOT EXISTS fact_dependencies(
  child_id TEXT NOT NULL, parent_id TEXT NOT NULL,
  PRIMARY KEY(child_id, parent_id), CHECK(child_id<>parent_id)
);
CREATE INDEX IF NOT EXISTS idx_fact_dependents ON fact_dependencies(parent_id);
CREATE TRIGGER IF NOT EXISTS unlink_fact_dependencies AFTER DELETE ON cards BEGIN
  DELETE FROM fact_dependencies WHERE child_id=OLD.id OR parent_id=OLD.id;
END;
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS source_storage_mode(
  singleton INTEGER PRIMARY KEY CHECK(singleton=1), derived_only INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS source_archive_binding(
  singleton INTEGER PRIMARY KEY CHECK(singleton=1), archive_id TEXT NOT NULL, ready INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS forget_requests(
  request_id TEXT PRIMARY KEY, request_sha256 TEXT, request_len INTEGER,
  request_type TEXT, status TEXT, created_at TEXT, decided_at TEXT,
  candidate_ids TEXT, selected_ids TEXT, scope_model TEXT, error_class TEXT,
  request_text TEXT
);
CREATE TABLE IF NOT EXISTS forget_items(
  request_id TEXT, card_id TEXT, evidence_span TEXT,
  PRIMARY KEY(request_id, card_id)
);
CREATE TABLE IF NOT EXISTS forget_plans(
  plan_hash TEXT PRIMARY KEY, request_id TEXT, created_at TEXT, expires_at TEXT,
  selected_ids TEXT, status TEXT, approval_hash TEXT
);
CREATE TABLE IF NOT EXISTS forget_tombstones(
  fact_key TEXT PRIMARY KEY, forgotten_date TEXT, request_id TEXT,
  created_at TEXT, revive_attempts INTEGER DEFAULT 0, relearned_at TEXT,
  predicate TEXT, value TEXT, match_version INTEGER NOT NULL DEFAULT 1
);
""" + bitemporal.SCHEMA

# Match the defaults used by MemoryCard.from_row for older rows.
_SLOT_SCOPE = "COALESCE(NULLIF(scope, ''), 'personal')"
_SLOT_FACT = (
    "COALESCE(NULLIF(assertion_type, ''), 'fact')='fact' AND COALESCE(condition, '')='' "
    "AND COALESCE(corrected_by, '')='' AND value<>''"
)
# Mirror Python's whitespace trimming and the Kelvin sign's lowercase ASCII
# equivalent so older spellings can match the indexed ASCII labels.
_SLOT_PREDICATE = (
    "lower(trim(replace(predicate, 'K', 'k'), char(9,10,11,12,13,28,29,30,31,32,133,160,5760,"
    "8192,8193,8194,8195,8196,8197,8198,8199,8200,8201,8202,8232,8233,8239,8287,12288)))"
)

# 索引在 _migrate（旧库加列）之后建——旧表尚无 forget_request_id 列时先建索引会失败
_INDEX_DDL = f"""
CREATE INDEX IF NOT EXISTS idx_cards_forget ON cards(forget_request_id);
CREATE INDEX IF NOT EXISTS idx_cards_session ON cards(session_id);
CREATE INDEX IF NOT EXISTS idx_legacy_tombstones_slot ON forget_tombstones(predicate, subject, scope)
  WHERE match_version=1;
CREATE INDEX IF NOT EXISTS idx_cards_fact_slot ON cards(subject, {_SLOT_SCOPE}, {_SLOT_PREDICATE})
  WHERE {_SLOT_FACT};
CREATE TABLE IF NOT EXISTS card_index_revision(id INTEGER PRIMARY KEY, revision INTEGER NOT NULL);
INSERT OR IGNORE INTO card_index_revision VALUES (1, 0);
CREATE TRIGGER IF NOT EXISTS cards_index_insert AFTER INSERT ON cards BEGIN
  UPDATE card_index_revision SET revision=revision+1 WHERE id=1;
END;
CREATE TRIGGER IF NOT EXISTS cards_index_delete AFTER DELETE ON cards BEGIN
  UPDATE card_index_revision SET revision=revision+1 WHERE id=1;
END;
CREATE TRIGGER IF NOT EXISTS cards_index_content AFTER UPDATE OF content ON cards
WHEN OLD.content IS NOT NEW.content BEGIN
  UPDATE card_index_revision SET revision=revision+1 WHERE id=1;
END;
"""

# 旧库（15 列）→ 新库（20 列）的加列迁移：列名 → DDL 片段
_ADDED_COLUMNS = {
    "retrieval_count": "INTEGER NOT NULL DEFAULT 0",
    "use_count": "INTEGER NOT NULL DEFAULT 0",
    "last_accessed": "TEXT DEFAULT ''",
    "access_count": "INTEGER DEFAULT 0",
    "utility": "REAL",
    "forget_request_id": "TEXT",
    "forgotten_at": "TEXT",
    "scope": "TEXT DEFAULT 'personal'",
    "assertion_type": "TEXT DEFAULT 'fact'",
    "time_precision": "TEXT DEFAULT 'unknown'",
    "event_time": "TEXT DEFAULT ''",
    "condition": "TEXT DEFAULT ''",
    "corrected_by": "TEXT NOT NULL DEFAULT ''",
    "atom_kind": "TEXT NOT NULL DEFAULT ''",
    "event_data": "TEXT NOT NULL DEFAULT ''",
}

_SELECT_COLS = ", ".join(CARD_COLUMNS)


class _BM25:
    """标准 BM25（k1=1.2, b=0.75），支持 allowed id 过滤。"""

    def __init__(self) -> None:
        self._docs: dict[str, Counter] = {}
        self._len: dict[str, int] = {}
        self._df: Counter = Counter()
        self._avgdl = 0.0

    def rebuild(self, docs: list[tuple[str, str]]) -> None:
        self._docs, self._len, self._df = {}, {}, Counter()
        for cid, text in docs:
            toks = tokenize(text)
            cnt = Counter(toks)
            self._docs[cid] = cnt
            self._len[cid] = len(toks)
            for t in set(toks):
                self._df[t] += 1
        self._avgdl = (sum(self._len.values()) / len(self._len)) if self._len else 0.0

    def search(self, query: str, k: int, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        if not self._docs:
            return []
        q = Counter(tokenize(query))
        n = len(self._docs)
        scores: list[tuple[str, float]] = []
        for cid, cnt in self._docs.items():
            if allowed is not None and cid not in allowed:
                continue
            dl = self._len[cid] or 1
            s = 0.0
            for t, qtf in q.items():
                if qtf == 0 or t not in cnt:
                    continue
                df = self._df.get(t, 0)
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                tf = cnt[t]
                s += idf * (tf * 2.2) / (tf + 1.2 * (0.75 * (dl / (self._avgdl or 1)) + 0.25))
            if s > 0:
                scores.append((cid, s))
        scores.sort(key=lambda x: -x[1])
        return scores[:k]


# 五视图（design §6.1）
VISIBILITIES = ("CURRENT", "AS_OF", "HISTORY", "MANAGE", "FORGET_CANDIDATE")


def _now_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# 跨进程写锁竞争（桌面/监听/MCP 共库，Bug1）的有界重试预算：busy_timeout=5s
# 只覆盖单次尝试；写入风暴持锁略超窗口时，在预算内退避重试至锁释放，
# 而不是把 OperationalError("database is locked") 裸抛给调用方丢写入。
_WRITE_RETRY_BUDGET_S = 15.0


class DatabaseBusy(RuntimeError):
    """写锁竞争超出重试预算的显式可重试错误（不掩盖为"未知错误"）。

    类型名与消息都带 busy/retry 标记：上层（MCP）据此给出"稍后重试"的
    处置建议，而不是把它归入未知错误；调用方也可安全重试同一操作。
    """


def _retry_on_locked(fn, budget_s: float = _WRITE_RETRY_BUDGET_S):
    """SQLite 写锁竞争下的有界重试：仅对 locked/busy 类 OperationalError 重试。

    预算耗尽 → 抛 DatabaseBusy（显式可重试错误，绝不裸抛 sqlite3.
    OperationalError——后者会被 MCP 归为"未知错误"，也无法据此重试）。
    """
    deadline = time.monotonic() + budget_s
    delay = 0.05
    while True:
        try:
            return fn()
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if "lock" not in msg and "busy" not in msg:
                raise
            if time.monotonic() >= deadline:
                raise DatabaseBusy(
                    f"database is locked（写锁竞争超出 {budget_s:.0f}s 重试预算，"
                    f"可稍后重试）：{exc}") from exc
            time.sleep(delay)
            delay = min(delay * 2, 0.5)


class MemoryStore:
    def __init__(self, path: str | Path = ":memory:", *, space: str = "default") -> None:
        from lmem.spaces import validate_space, resolve_space_store
        self.space = validate_space(space)
        self.base_path = str(path) if str(path) == ":memory:" else str(Path(path).expanduser().resolve())
        self.path = path = resolve_space_store(self.base_path, self.space)
        self.archive_path = archive_path(path)
        if path != ":memory:":
            if not Path(path).exists() and Path(self.archive_path).exists():
                raise SourceRetentionConflict("缺少原文归档对应的记忆主库，请恢复同一份备份")
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False：并行评测时建库在主线程、答题在工作线程。
        # Bug1③ 修复：sqlite3 连接不允许语句级并发（隐式事务与手工
        # BEGIN/COMMIT 交错产生 cannot commit/start/rollback 类错误），
        # 同一 store 的全部连接访问经此 RLock 串行（可重入，嵌套读安全）。
        self._lock = threading.RLock()
        self._closed = False
        self._in_write_batch = False
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.create_function("current_interval_status", 5, current_interval_status, deterministic=True)
        self.conn.execute("PRAGMA busy_timeout=5000")
        if path != ":memory:":
            # 文件库允许多进程共享（桌面版与 agent 的 MCP 服务用同一记忆库）。
            # Bug1② 修复：首启/迁移窗口的建表要写锁，外部进程（监听写入风暴）
            # 持锁时不再裸抛 OperationalError 杀死 MCP main()，有界重试至锁释放。
            def _init_schema() -> None:
                if self.conn.execute("SELECT 1 FROM sqlite_master WHERE name='archive_identity'").fetchone():
                    raise SourceRetentionConflict("当前路径是原文归档，请选择对应的记忆主库")
                self.conn.execute("PRAGMA journal_mode=WAL")
                self.conn.executescript(_DDL)
                self._migrate()
                self.conn.executescript(_INDEX_DDL)
                reopen_archive(self)
            try:
                _retry_on_locked(_init_schema)
            except BaseException:
                self.conn.close()
                raise
        else:
            self.conn.executescript(_DDL)
            self._migrate()
            self.conn.executescript(_INDEX_DDL)
        self._index = _BM25()
        self._ordinary_index = self._index
        self._lexical_revision = None
        # 唯一 DecayConfig 挂载点（design §4.1：默认关闭；InteractiveMemory/V8 注入）
        self.decay_cfg = DecayConfig()

    # ---------------------------------------------------------- 迁移

    def _migrate(self) -> dict:
        """幂等迁移：旧库加列（保留数据）+ 斜杠日期一次性回写 ISO + 审计计数。"""
        existing = {r[1] for r in self.conn.execute("PRAGMA table_info(cards)")}
        for col, ddl in _ADDED_COLUMNS.items():
            if col not in existing:
                self.conn.execute(f"ALTER TABLE cards ADD COLUMN {col} {ddl}")
        # 墓碑的谓词/值明文列（评审 Bug3：别名措辞重放须撞同一墓碑）。旧库补列，
        # 存量墓碑为 NULL——精确 fact_key 路径仍生效，不回溯重写历史。
        tomb_cols = {r[1] for r in self.conn.execute(
            "PRAGMA table_info(forget_tombstones)")}
        if "match_version" not in tomb_cols:
            self.conn.execute("ALTER TABLE forget_tombstones ADD COLUMN match_version INTEGER NOT NULL DEFAULT 1")
        for col in ("predicate", "value"):
            if col not in tomb_cols:
                self.conn.execute(
                    f"ALTER TABLE forget_tombstones ADD COLUMN {col} TEXT")
        for col, default in (("subject", "user"), ("scope", "personal"),
                             ("assertion_type", "fact"), ("condition", "")):
            if col not in tomb_cols:
                self.conn.execute(f"ALTER TABLE forget_tombstones ADD COLUMN {col} TEXT DEFAULT '{default}'")
        # 第 6 步（design §2.1）：可解析斜杠一次性回写 ISO；非空不可解析项计数可见
        report = {"added_columns": [c for c in _ADDED_COLUMNS if c not in existing],
                  "normalized_dates": 0, "invalid_date_cards": []}
        rows = self.conn.execute(
            "SELECT id, valid_from, valid_to, observed_at, last_accessed FROM cards"
        ).fetchall()
        for rid, vf, vt, obs, la in rows:
            updates, invalid = {}, False
            for col, raw in (("valid_from", vf), ("valid_to", vt),
                             ("observed_at", obs), ("last_accessed", la)):
                if raw is None or str(raw) == "":
                    continue
                iso = normalize_day(raw)
                if iso == "" and str(raw).strip() != "":
                    invalid = True      # 非空不可解析
                elif iso and iso != raw:
                    updates[col] = iso
                    report["normalized_dates"] += 1
            if updates:
                sets = ", ".join(f"{c}=?" for c in updates)
                self.conn.execute(f"UPDATE cards SET {sets} WHERE id=?",
                                  (*updates.values(), rid))
            if invalid:
                report["invalid_date_cards"].append(rid)
        bitemporal.migrate(self.conn)
        self.conn.commit()
        return report

    def date_audit_counts(self) -> dict:
        """当前库非空不可解析日期卡计数（A2 闸门要求 invalid_date_cards=0）。"""
        bad: list[str] = []
        for c in self.all_cards():
            from .timebase import normalize_day_strict
            for v in (c.valid_from, c.observed_at, c.last_accessed):
                if v and normalize_day_strict(v) is None:
                    bad.append(c.id)
                    break
            if c.valid_to and normalize_day_strict(c.valid_to) is None:
                if c.id not in bad:
                    bad.append(c.id)
        return {"invalid_date_cards": sorted(set(bad))}

    # ---------------------------------------------------------- 写入

    def add_card(self, card: MemoryCard) -> str:
        """三态写入：inserted | updated | skipped_tombstone（design §2.3/§6.5）。

        - 全局墓碑是唯一防复活漏斗：同 fact_key 且 observed_at<=forgotten_date
          （空日期 fail-closed 视为旧）→ skipped_tombstone，不改 cards；
          observed_at>forgotten_date → 允许插入并记 relearn（RLA）。
        - upsert 保留强度与 forget 字段（access_count/last_accessed/utility/
          forget_request_id/forgotten_at）。
        - 新卡：utility 缺省填 confidence，last_accessed 缺省填 observed_at。
        """
        return self.write_txn(lambda: self._add_card_locked(card))

    def record_fact_dependencies(self, new_id: str, parent_ids: list[str]) -> None:
        """Link a newly published fact to earlier facts explicitly used to resolve it.

        Keep ancestor IDs as well so evicting an intermediate card cannot
        disconnect surviving descendants. Reusing an independent card on a
        deduplication hit must never make it depend on a later claim.
        """
        if not parent_ids:
            return

        def record():
            self.conn.execute(
                "WITH parents AS (SELECT p.id FROM cards p JOIN cards c ON c.id=?"
                " WHERE p.id IN (SELECT value FROM json_each(?)) AND p.rowid<c.rowid"
                " AND p.forget_request_id IS NULL AND c.forget_request_id IS NULL)"
                " INSERT OR IGNORE INTO fact_dependencies(child_id,parent_id)"
                " SELECT ?,id FROM parents UNION SELECT ?,d.parent_id FROM fact_dependencies d"
                " JOIN parents p ON p.id=d.child_id",
                (new_id, json.dumps(parent_ids), new_id, new_id))

        self.write_txn(record)

    def fact_dependents(self, parent_ids: list[str]) -> dict[str, list[str]]:
        """Map each additional affected card to its matching active antecedents."""
        with self._lock:
            links = {}
            for child, parent in self.conn.execute(
                "SELECT d.child_id,d.parent_id FROM fact_dependencies d"
                " JOIN cards c ON c.id=d.child_id JOIN cards p ON p.id=d.parent_id"
                " WHERE c.forget_request_id IS NULL AND p.forget_request_id IS NULL"
                " AND d.parent_id IN (SELECT value FROM json_each(?)) ORDER BY d.child_id,d.parent_id",
                (json.dumps(parent_ids),)):
                links.setdefault(child, []).append(parent)
            return links

    def _add_card_locked(self, card: MemoryCard) -> str:
        card = normalize_card_dates(card)
        key = card_fact_key(card)
        # Old requests keep the equivalence boundary in force at the time of
        # forgetting. New requests use the strict, canonical fingerprint even
        # after a purge scrubs their plaintext. Check all matching cutoffs.
        matches = dict(self.conn.execute(
            "SELECT fact_key,forgotten_date FROM forget_tombstones WHERE "
            "(match_version=2 AND fact_key=?) OR (match_version=1 AND fact_key=?)",
            (key, card_fact_key(card, legacy=True))))
        if card.predicate and card.value:
            canon = canonical_predicate(card.predicate)
            for old_key, forgotten, value in self.conn.execute(
                    "SELECT fact_key,forgotten_date,value FROM forget_tombstones WHERE match_version=1 "
                    "AND predicate=? AND subject=? AND scope=? AND assertion_type=? AND condition=?",
                    (canon, card.subject, card.scope, card.assertion_type, card.condition)):
                if legacy_tombstone_match(canon, value, card.value):
                    matches[old_key] = forgotten
        if matches:
            from .timebase import parse_day
            obs = parse_day(card.observed_at)
            blocked = []
            for matched, raw in matches.items():
                cutoff = parse_day(raw)
                if obs is None or (str(raw or "").strip() and cutoff is None) or (cutoff and obs <= cutoff):
                    blocked.append((matched,))
            if blocked:
                self.conn.executemany("UPDATE forget_tombstones SET revive_attempts=revive_attempts+1 "
                                      "WHERE fact_key=?", blocked)
                return "skipped_tombstone"
            self.conn.executemany("UPDATE forget_tombstones SET relearned_at=? WHERE fact_key=?",
                                  [(_now_ts(), matched) for matched in matches])

        if card.utility is None:
            card.utility = card.confidence
        if not card.last_accessed:
            card.last_accessed = card.observed_at
        existed = self.conn.execute(
            "SELECT 1 FROM cards WHERE id=?", (card.id,)).fetchone() is not None
        placeholders = ",".join("?" * len(CARD_COLUMNS))
        # upsert：业务列更新；强度、遗忘和更正记录保留库内现值。
        preserved = ("last_accessed", "access_count", "retrieval_count", "use_count", "utility",
                     "forget_request_id", "forgotten_at", "corrected_by")
        update_cols = [c for c in CARD_COLUMNS if c not in preserved and c != "id"]
        assignments = ", ".join(f"{c}=excluded.{c}" for c in update_cols)
        self.conn.execute(
            f"INSERT INTO cards({_SELECT_COLS}) VALUES({placeholders}) "
            f"ON CONFLICT(id) DO UPDATE SET {assignments}",
            card.to_row(),
        )
        return "updated" if existed else "inserted"

    def _txn_immediate(self, fn):
        """BEGIN IMMEDIATE 单事务执行 fn(cur)，锁竞争有界重试（Bug1）。

        评审修复（touch/forget 链）：BEGIN 必须在 try **之外**——锁冲突时
        ROLLBACK 会抛 "cannot rollback - no transaction is active"，既掩盖
        真实 locked 错误（消息不含 lock/busy 导致不重试），又把误导错误
        抛给上层。提交/回滚一律按 in_transaction 守卫。
        """
        def _run():
            with self._lock:
                cur = self.conn.cursor()
                if self._in_write_batch:
                    return fn(cur)
                cur.execute("BEGIN IMMEDIATE")       # 锁错误原样上抛 → 触发重试
                self._in_write_batch = True
                try:
                    out = fn(cur)
                    cur.execute("COMMIT")
                    return out
                except BaseException:
                    if self.conn.in_transaction:
                        try:
                            cur.execute("ROLLBACK")
                        except sqlite3.Error:
                            pass
                    raise
                finally:
                    self._in_write_batch = False
        return _retry_on_locked(_run)

    def commit_write(self) -> None:
        if not self._in_write_batch:
            self.conn.commit()

    @contextmanager
    def read_snapshot(self):
        """Share a SQLite snapshot across related reads, including inside a write."""
        with self._lock:
            if self.conn.in_transaction:
                yield
                return
            self.conn.execute("BEGIN")
            try:
                yield
            finally:
                self.conn.rollback()

    @contextmanager
    def write_connection(self):
        """Group these statements with the enclosing store write, if present."""
        with self._lock:
            if self._in_write_batch:
                yield
            else:
                with self.conn:
                    # Reserve main and the attached archive in the same order,
                    # including for writes that only affect pending_inputs.
                    if not self.conn.in_transaction:
                        self.conn.execute("BEGIN IMMEDIATE")
                    yield

    def write_txn(self, fn):
        """Run a database-only batch in a shared transaction across nested writes."""
        return self._txn_immediate(lambda cur: fn())

    def upsert_atom_meta(self, card_id: str, importance: float) -> None:
        """原子层元数据写入的串行+重试入口（替代外部直写 store.conn，Bug1）。"""
        def _op() -> None:
            with self._lock:
                self.conn.execute(
                    "INSERT OR REPLACE INTO atom_meta VALUES (?,?,0)",
                    (card_id, importance))
                self.commit_write()
        _retry_on_locked(_op)

    def adjust_atom_importance(self, card_id: str, delta: float) -> None:
        """去重命中时抬重要度（串行+重试入口，Bug1）。"""
        def _op() -> None:
            with self._lock:
                self.conn.execute(
                    "UPDATE atom_meta SET importance=MIN(1.0, importance+?) "
                    "WHERE id=?", (delta, card_id))
                self.commit_write()
        _retry_on_locked(_op)

    def run_write(self, fn):
        """任意写操作的统一入口（Bug1）：进程内串行 + 跨进程锁竞争有界重试。

        fn 在持有 self._lock 下执行、可使用 self.conn（如 writer 层的会话级
        清理——其 SQL 留在写入管线层，store/forget 链路按测试契约不得出现
        物理删卡语句）。
        """
        def _run():
            with self._lock:
                return fn()
        return _retry_on_locked(_run)

    def add_session(self, session_id: str, date: str, n_turns: int) -> None:
        def _op() -> None:
            with self._lock:
                date_n = normalize_day(date) or str(date or "")
                self.conn.execute(
                    "INSERT OR REPLACE INTO sessions VALUES(?,?,?)",
                    (session_id, date_n, n_turns)
                )
                self.commit_write()
        _retry_on_locked(_op)

    def supersede(self, old_id: str, new_id: str, date: str) -> None:
        """Close a factual interval and retain the day this transition was known."""
        def _op(cur):
            date_n = normalize_day(date) or str(date or "")
            cur.execute("UPDATE cards SET valid_to=?, superseded_by=?, version=version+1 "
                        "WHERE id=?", (date_n, new_id, old_id))
            bitemporal.record_transition(cur, old_id, new_id, "supersede", date_n)
        self._txn_immediate(_op)

    def correct(self, old_id: str, new_id: str) -> bool:
        """Mark an earlier claim as corrected while keeping its recorded dates."""
        if not new_id or old_id == new_id:
            return False

        def _op(cur) -> bool:
            changed = cur.execute(
                "UPDATE cards SET corrected_by=?, version=COALESCE(version,1)+1 "
                "WHERE id=? AND corrected_by='' AND forget_request_id IS NULL "
                "AND EXISTS(SELECT 1 FROM cards replacement WHERE replacement.id=? "
                "AND replacement.corrected_by='' AND replacement.forget_request_id IS NULL)",
                (new_id, old_id, new_id),
            ).rowcount == 1
            if changed:
                bitemporal.record_transition(cur, old_id, new_id, "correct", "")
            return changed

        return self._txn_immediate(_op)

    # ---------------------------------------------------------- touch（REQ-1）

    def touch(self, card_ids, now_day: str | None = None,
              quality=0.5, utility_alpha: float | None = None, *, retrieved_ids=()) -> dict:
        """引用即强化：单事务批量去重更新（design §3.2）。

        - active 且未 forgotten：access_count+1、last_accessed=now、utility EMA
        - forget_request_id 非空：三字段不变 → skipped_forgotten
        - 已更正或 valid_to 非空：只计 historical_touch
        - 未知 id 分项回报。恢复后不补记遗忘期间历史引用（由状态判定天然满足）。
        quality 可为标量或 {card_id: q}（q ∈ {1, 0, 0.5}：核验通过/不通过/无信号）。
        """
        now = normalize_day(now_day) or today_iso()
        alpha = self.decay_cfg.utility_alpha if utility_alpha is None else utility_alpha
        ids = list(dict.fromkeys(card_ids))     # 去重保持顺序
        exposed = tuple(dict.fromkeys(retrieved_ids))
        qmap = quality if isinstance(quality, dict) else {}
        holder: dict = {}

        def _op(cur) -> None:
            # 每次重试从零计数（失败尝试的增量不得累加进最终回报）
            cur.executemany("UPDATE cards SET retrieval_count=retrieval_count+1 "
                            "WHERE id=? AND forget_request_id IS NULL", ((cid,) for cid in exposed))
            out = {"touched": 0, "skipped_forgotten": 0, "historical_touch": 0,
                   "unknown": 0, "effective_now": now}
            for cid in ids:
                row = cur.execute(
                    f"SELECT valid_to, forget_request_id, access_count, "
                    f"last_accessed, utility, corrected_by FROM cards WHERE id=?",
                    (cid,)).fetchone()
                if row is None:
                    out["unknown"] += 1
                    continue
                valid_to, frid, acc, last_acc, util, corrected_by = row
                if frid is not None:
                    out["skipped_forgotten"] += 1
                    continue
                if valid_to is not None or corrected_by:
                    cur.execute("UPDATE cards SET use_count=use_count+1 WHERE id=?", (cid,))
                    out["historical_touch"] += 1
                    continue
                q = float(qmap.get(cid, quality
                                   if not isinstance(quality, dict) else 0.5))
                new_util = utility_ema(util, q, alpha)
                cur.execute(
                    "UPDATE cards SET access_count=access_count+1, use_count=use_count+1, "
                    "last_accessed=?, utility=? WHERE id=?",
                    (now, new_util, cid))
                out["touched"] += 1
            holder["out"] = out

        self._txn_immediate(_op)                # Bug1：锁竞争有界重试 + 事务安全回滚
        return holder["out"]

    # ---------------------------------------------------------- 读取/五视图

    def get(self, card_id: str) -> MemoryCard | None:
        with self._lock:
            r = self.conn.execute(
                f"SELECT {_SELECT_COLS} FROM cards WHERE id=?", (card_id,)).fetchone()
            return MemoryCard.from_row(r) if r else None

    def all_cards(self) -> list[MemoryCard]:
        """全卡（MANAGE 语义；含 forgotten）。"""
        with self._lock:
            rows = self.conn.execute(f"SELECT {_SELECT_COLS} FROM cards").fetchall()
            return [MemoryCard.from_row(r) for r in rows]

    def index_signature(self) -> int:
        """Revision of searchable card content, shared by all connections."""
        with self._lock:
            return self.conn.execute("SELECT revision FROM card_index_revision WHERE id=1").fetchone()[0]

    def reset(self) -> None:
        """全清（design §2.4）：按 sqlite_master 实际存在的表清空
        （atom_meta 由原子层建可能缺失），单事务、失败向上抛。"""
        def clear():
            if self.conn.execute("SELECT 1 FROM source_archive_binding WHERE ready=0").fetchone():
                raise SourceRetentionConflict("原文归档升级尚未完成，请先启动记忆系统")
            if not is_attached(self.conn):
                reopen_archive(self)
            if is_attached(self.conn):
                for t in ("source_messages", "pending_inputs", "legacy_cards"):
                    self.conn.execute(f"DELETE FROM archive.{t}")
            tables = {r[0] for r in self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            for t in ("cards", "sessions", "meta", "atom_meta", "fact_dependencies",
                      "forget_requests", "forget_items", "forget_plans",
                      "forget_tombstones", "source_messages", "source_spans",
                      "source_episodes", "memory_evidence", "pending_inputs",
                      "source_revisions", "source_heads", "source_episode_attempts",
                      "source_forget_barriers", "source_retries"):
                if t in tables:
                    self.conn.execute(f"DELETE FROM {t}")
        self.write_txn(clear)

    def temporal_cards(self, valid_at, known_at=None, *, legacy_as_of=False):
        """Return a fact-date snapshot from currently retained cards."""
        _, valid_at, known_at = query_dates(None, valid_at, known_at)
        if not (valid_at or known_at):
            raise ValueError("valid_at or known_at is required")
        valid_at = valid_at or known_at
        if known_at is None:
            return [c for c in self.candidate_cards("AS_OF", as_of=valid_at)
                    if c.forget_request_id is None]
        with self._lock:
            return bitemporal.snapshot(self.conn, valid_at, known_at, legacy_as_of=legacy_as_of)

    def candidate_cards(self, visibility: str = "CURRENT", as_of=None,
                        kinds: list[str] | None = None) -> list[MemoryCard]:
        """统一可见性候选池（design §6.1）——同一 allowed ids 供 BM25 与 dense。

        | 视图 | 规则 |
        | CURRENT | 当日已生效，排除已遗忘、已更正和手动作废的卡（默认） |
        | AS_OF | parsed 事实有效期满足 as_of 且 forgotten_at 空或 as_of<forgotten_at |
        | HISTORY | current+superseded+manual_invalid；遗忘后排除，遗忘前 as_of 可见 |
        | MANAGE | 全卡（管理/恢复/审计） |
        | FORGET_CANDIDATE | 非 forgotten 全部（不作答） |

        已更正的卡仅在 MANAGE 可见。
        """
        if visibility not in VISIBILITIES:
            raise ValueError(f"未知 visibility: {visibility}")
        cards = self.all_cards()
        if visibility != "MANAGE":
            cards = [c for c in cards if not c.corrected_by]
        if visibility == "MANAGE":
            pool = cards
        elif visibility == "FORGET_CANDIDATE":
            pool = [c for c in cards if c.forget_request_id is None]
        elif visibility == "CURRENT":
            today = today_iso()
            pool = [c for c in cards if c.current_status(today) == "active"]
        elif visibility == "AS_OF":
            if as_of is None:
                raise ValueError("AS_OF 视图需要 as_of 日期")
            pool = [c for c in cards if c.active_at(as_of)]
        else:  # HISTORY
            if as_of is None:
                pool = [c for c in cards if c.forget_request_id is None]
            else:
                pool = [c for c in cards if not c.forgotten_as_of(as_of)]
        if kinds:
            pool = [c for c in pool if c.kind in kinds]
        return pool

    def active_at(self, date: str | None) -> list[MemoryCard]:
        """兼容入口：date=None → CURRENT 池（不再是全卡，design §6.1）。"""
        if date is None:
            return self.candidate_cards("CURRENT")
        date = normalize_day(date) or str(date)
        return [c for c in self.all_cards() if c.active_at(date)]

    def fact_slot(self, subject: str, scope: str, predicate: str) -> list[MemoryCard]:
        """Find positive, uncorrected facts in one slot, including superseded and forgotten rows."""
        canon = canonical_predicate(predicate)
        if not canon:
            return []
        query = (
            f"SELECT {_SELECT_COLS} FROM cards WHERE subject=? AND {_SLOT_SCOPE}=? "
            f"AND {_SLOT_FACT}"
        )
        params = [subject, scope]
        if canon.isascii():
            labels = [canon, *(alias for alias, target in PREDICATE_ALIASES.items() if target == canon)]
            placeholders = ",".join("?" for _ in labels)
            query += f" AND {_SLOT_PREDICATE} IN ({placeholders})"
            params.extend(labels)
        with self._lock:
            rows = self.conn.execute(query + " ORDER BY rowid", params).fetchall()
        # Non-ASCII labels can require case conversion beyond SQLite lower().
        return [MemoryCard.from_row(row) for row in rows if canonical_predicate(row[4]) == canon]

    def active_slot(self, subject: str, scope: str, predicate: str, date: str | None) -> list[MemoryCard]:
        """Find active facts in one slot with the same date semantics as active_at."""
        if date is not None:
            date = normalize_day(date) or str(date)
        return [card for card in self.fact_slot(subject, scope, predicate) if card.active_at(date)]

    def sessions(self) -> list[tuple[str, str, int]]:
        with self._lock:
            return self.conn.execute(
                "SELECT session_id, date, n_turns FROM sessions").fetchall()

    def stats(self) -> dict:
        return self._aggregate_counts(group_by_kind=True)

    def counts(self) -> dict:
        """Count cards by availability and count stored sessions."""
        return self._aggregate_counts(group_by_kind=False)

    def _aggregate_counts(self, *, group_by_kind: bool) -> dict:
        kind = "kind" if group_by_kind else "NULL"
        grouping = "GROUP BY kind" if group_by_kind else ""
        # One statement keeps session and card counts on the same SQLite snapshot.
        with self._lock:
            rows = self.conn.execute(f"""
                SELECT card_kind, cards, active, forgotten, sessions
                FROM (SELECT COUNT(*) AS sessions FROM sessions)
                LEFT JOIN (
                    SELECT {kind} AS card_kind, COUNT(*) AS cards,
                           COUNT(CASE WHEN forget_request_id IS NULL AND COALESCE(corrected_by, '')=''
                                AND current_interval_status(valid_from,valid_to,superseded_by,assertion_type,?)='active'
                                THEN 1 END) AS active,
                           COUNT(forget_request_id) AS forgotten
                    FROM cards
                    {grouping}
                ) ON 1
                """, (today_iso(),)).fetchall()
        counts = {"sessions": rows[0][4], "cards": 0, "active": 0, "forgotten": 0}
        by_kind = {}
        for card_kind, cards, active, forgotten, _ in rows:
            if cards:
                counts["cards"] += cards
                counts["active"] += active
                counts["forgotten"] += forgotten
                if group_by_kind:
                    by_kind[card_kind] = cards
        if group_by_kind:
            counts["by_kind"] = by_kind
        return counts

    # ---------------------------------------------------------- 检索

    def _ensure_index(self) -> None:
        revision = self.index_signature()
        if revision == self._lexical_revision:
            return
        from .facts import index_text
        rows = self.conn.execute("SELECT id,content,predicate,atom_kind FROM cards").fetchall()
        docs = [(cid, index_text(text, predicate)) for cid, text, predicate, _ in rows]
        self._index.rebuild(docs)
        # Even a filtered-out document changes IDF and average length. Preserve
        # ordinary ranking when only the supplementary claims have changed.
        self._ordinary_index = self._index
        extras = {cid for cid, _, _, kind in rows if kind == "reply_detail"}
        if extras:
            self._ordinary_index = _BM25()
            self._ordinary_index.rebuild([d for d in docs if d[0] not in extras])
        self._lexical_revision = revision

    def rank_lexical(self, query, k, by_id):
        """Rank caller-selected cards without replacing their historical projections."""
        with self._lock:
            self._ensure_index()
            index = self._ordinary_index
            if index is not self._index and any(c.is_reply_detail for c in by_id.values()):
                index = self._index
            hits = index.search(query, k, by_id.keys())
        return [(by_id[cid], score) for cid, score in hits]

    def search(
        self, query: str, k: int, date: str | None = None, kinds: list[str] | None = None,
        visibility: str | None = None, as_of: str | None = None,
        apply_decay: bool = True,
        allowed_ids: set[str] | None = None, *, exclude_reply_details: bool = False,
    ) -> list[tuple[MemoryCard, float]]:
        """BM25 检索（五视图 + decay 集合内重排）。

        - date 仅作未显式 visibility 时的 AS_OF 别名；date 与 visibility 同时给出
          且不一致（visibility != AS_OF）→ ValueError；date=None 永远不是 ALL。
        - decay 开启时：先由 BM25 固定 k，再在 k 项内乘 R（design §4.3）。
        """
        if date is not None and visibility is not None and visibility != "AS_OF":
            raise ValueError(f"date 与 visibility={visibility} 不一致（date 仅为 AS_OF 别名）")
        if visibility is None:
            visibility = "AS_OF" if (date is not None or as_of is not None) else "CURRENT"
        if as_of is None and date is not None:
            as_of = date
        if visibility == "AS_OF" and as_of is None:
            raise ValueError("AS_OF 视图需要 date/as_of")
        pool = self.candidate_cards(visibility, as_of=as_of, kinds=kinds)
        if allowed_ids is not None:
            pool = [c for c in pool if c.id in allowed_ids]
        if exclude_reply_details:
            pool = [c for c in pool if not c.is_reply_detail]
        by_id = {c.id: c for c in pool}
        out = self.rank_lexical(query, k, by_id)
        if apply_decay and self.decay_cfg.enabled:
            # design §4.3.4：只重排顺序，返回分数保持原始 BM25 分
            # （拒答门控/RRF 只依赖排名与原始信号，不被 R 污染）
            now = as_of if (as_of is not None and str(as_of).strip() != "") else today_iso()
            reranked = rerank_in_place(
                [(c.id, s) for c, s in out], by_id, now, self.decay_cfg)
            order = {cid: i for i, (cid, _) in enumerate(reranked)}
            out.sort(key=lambda cs: order.get(cs[0].id, len(order)))
        return out

    # ---------------------------------------------------------- forget 存储（REQ-4）

    def _derived_only(self):
        row = self.conn.execute("SELECT derived_only FROM source_storage_mode WHERE singleton=1").fetchone()
        return bool(row and row[0])

    def insert_forget_request(self, request_id: str, request_text: str,
                              request_type: str, status: str,
                              candidate_ids: list[str], selected_ids: list[str],
                              scope_model: str = "", error_class: str = "",
                              store_text: bool = False) -> None:
        """审计落库（design §6.6 隐私默认：不存原文，只存哈希/长度/元数据）。"""
        import os

        def _op() -> None:
            with self._lock:
                strict = self._derived_only()
                audit_type = request_type if not strict or request_type in ("factual", "temporal", "replacement") else "other"
                audit_error = error_class.split(":", 1)[0] if strict else error_class
                self.conn.execute(
                    "INSERT OR REPLACE INTO forget_requests "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (request_id,
                     hashlib.sha256(request_text.encode("utf-8")).hexdigest(),
                     len(request_text), audit_type, status, _now_ts(), "",
                     json.dumps(candidate_ids, ensure_ascii=False),
                     json.dumps(selected_ids, ensure_ascii=False),
                     scope_model, audit_error,
                     # 仅显式 opt-in 才保留敏感原文（管理员导出需提示含被遗忘内容）
                     request_text if not strict and (store_text or os.environ.get(
                         "LMEM_FORGET_AUDIT_REQUEST_TEXT") == "1") else None),
                )
                self.commit_write()
        _retry_on_locked(_op)   # 评审：forget 链在写入风暴下同样不得裸抛丢写入

    def insert_forget_request_status(self, request_text: str, request_type: str,
                                     status: str, candidate_ids: list[str],
                                     selected_ids: list[str], scope_model: str = "",
                                     error_class: str = "", store_text: bool = False,
                                     request_id: str | None = None) -> str:
        """便捷入口：生成 request_id 并落审计行，返回 request_id。"""
        import secrets as _secrets
        rid = request_id or ("fr-" + _secrets.token_hex(8))
        self.insert_forget_request(rid, request_text, request_type, status,
                                   candidate_ids, selected_ids, scope_model,
                                   error_class, store_text)
        return rid

    def update_forget_request(self, request_id: str, status: str,
                              error_class: str = "") -> None:
        def _op() -> None:
            with self._lock:
                self.conn.execute(
                    "UPDATE forget_requests SET status=?, decided_at=?, error_class=? "
                    "WHERE request_id=?",
                    (status, _now_ts(), error_class, request_id))
                self.commit_write()
        _retry_on_locked(_op)

    def insert_forget_plan(self, plan_hash: str, request_id: str,
                           selected_ids: list[str], expires_at: str) -> None:
        def _op() -> None:
            with self._lock:
                self.conn.execute(
                    "INSERT OR REPLACE INTO forget_plans VALUES(?,?,?,?,?,?,?)",
                    (plan_hash, request_id, _now_ts(), expires_at,
                     json.dumps(selected_ids, ensure_ascii=False), "pending", ""))
                self.commit_write()
        _retry_on_locked(_op)

    def mark_plan(self, plan_hash: str, status: str, approval_hash: str = "") -> None:
        def _op() -> None:
            with self._lock:
                self.conn.execute(
                    "UPDATE forget_plans SET status=?, approval_hash=? "
                    "WHERE plan_hash=?", (status, approval_hash, plan_hash))
                self.commit_write()
        _retry_on_locked(_op)

    def apply_forget(self, request_id: str, card_ids: list[str],
                     items: list[tuple[str, str]], forgotten_date: str) -> dict:
        """执行软失效（单事务）：只写 forget_request_id/forgotten_at + 墓碑 + items。

        已 forgotten 的目标自动排除；全部已 forgotten 由调用方给出 already_forgotten。
        忘记：fact_key 入墓碑（forgotten_date=遗忘日）。永不 DELETE FROM cards。
        """
        fd = normalize_day(forgotten_date) or today_iso()
        holder: dict = {}

        def _op(cur) -> None:
            applied: list[str] = []
            # Reach only facts that explicitly depend on an approved target.
            # Sharing a session, a turn or even a quotation creates no edge.
            children = self.fact_dependents(card_ids)
            for cid in dict.fromkeys([*card_ids, *children]):
                row = cur.execute(
                    "SELECT forget_request_id FROM cards WHERE id=?", (cid,)).fetchone()
                if row is None or row[0] is not None:
                    continue
                cur.execute(
                    "UPDATE cards SET forget_request_id=?, forgotten_at=? WHERE id=?",
                    (request_id, fd, cid))
                applied.append(cid)
            holder["inherited"] = [cid for cid in applied if cid not in card_ids]
            for cid, span in items:
                if cid in applied:
                    cur.execute(
                        "INSERT OR REPLACE INTO forget_items VALUES(?,?,?)",
                        (request_id, cid, hashlib.sha256(span.encode()).hexdigest()))
            for cid in applied:
                card = self.get(cid)
                if card is None:
                    continue
                key = card_fact_key(card)
                from .sources import capture_forget_barrier
                capture_forget_barrier(self.conn, card, request_id, key)
                # design §6.5 按当次遗忘日判定：再遗忘（遗忘→再学习→再遗忘）时
                # 墓碑必须前滚到最新 forgotten_date/request_id——否则观察日落在
                # (D1,D2] 的旧重放会绕过防复活漏斗，审计也指向旧请求。
                # predicate/value 明文列供 add_card 做同事实（别名措辞）匹配。
                cur.execute(
                    "INSERT INTO forget_tombstones"
                    "(fact_key, forgotten_date, request_id, created_at, revive_attempts,"
                    " predicate, value, subject, scope, assertion_type, condition, match_version)"
                    " VALUES(?,?,?,?,0,?,?,?,?,?,?,2) "
                    "ON CONFLICT(fact_key) DO UPDATE SET "
                    "forgotten_date=excluded.forgotten_date, "
                    "request_id=excluded.request_id, "
                    "created_at=excluded.created_at, relearned_at=NULL, "
                    "predicate=excluded.predicate, value=excluded.value, subject=excluded.subject, "
                    "scope=excluded.scope, assertion_type=excluded.assertion_type, condition=excluded.condition",
                    (key, fd, request_id, _now_ts(),
                     canonical_predicate(card.predicate), card.value, card.subject,
                     card.scope, card.assertion_type, card.condition))
            holder["applied"] = applied

        self._txn_immediate(_op)    # 评审：BEGIN 移出 try（锁错误不被 ROLLBACK 掩盖）+ 有界重试
        applied = holder["applied"]
        result = {"request_id": request_id, "forgotten": applied,
                  "forgotten_at": fd, "count": len(applied)}
        if holder["inherited"]:
            result["dependent_ids"] = holder["inherited"]
        return result

    def restore_forget_cards(self, request_id: str) -> list[str]:
        """清除指定请求的全部 forget 字段与对应墓碑（restore 不动 valid_to/superseded_by）。"""
        holder: dict = {}

        def _op(cur) -> None:
            restored: list[str] = []
            rows = cur.execute("SELECT id FROM cards WHERE forget_request_id=?", (request_id,)).fetchall()
            for (rid,) in rows:
                # A child may still be private under a second parent. Transfer
                # its existing barriers before lifting this request's hold.
                other = cur.execute(
                    "SELECT p.forget_request_id,p.forgotten_at FROM fact_dependencies d"
                    " JOIN cards p ON p.id=d.parent_id WHERE d.child_id=? AND p.forget_request_id<>?"
                    " ORDER BY p.forgotten_at,p.rowid LIMIT 1", (rid, request_id)).fetchone()
                if other:
                    card = self.get(rid)
                    cur.execute("UPDATE cards SET forget_request_id=?,forgotten_at=? WHERE id=?",
                                (*other, rid))
                    cur.execute("UPDATE forget_tombstones SET request_id=?,forgotten_date=?"
                                " WHERE request_id=? AND fact_key=?",
                                (*other, request_id, card_fact_key(card)))
                    cur.execute("UPDATE source_forget_barriers SET request_id=?"
                                " WHERE request_id=? AND card_id=?", (other[0], request_id, rid))
                    continue
                cur.execute(
                    "UPDATE cards SET forget_request_id=NULL, forgotten_at=NULL "
                    "WHERE id=?", (rid,))
                restored.append(rid)
                card = self.get(rid)
                cur.execute("DELETE FROM forget_tombstones WHERE request_id=? "
                            "AND fact_key IN (?,?)", (request_id, card_fact_key(card),
                                                      card_fact_key(card, legacy=True)))
                if self.conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                                     "AND name='source_forget_barriers'").fetchone():
                    cur.execute("DELETE FROM source_forget_barriers WHERE request_id=? AND card_id=?",
                                (request_id, rid))
            holder["restored"] = restored

        self._txn_immediate(_op)    # 评审：同型事务安全修复
        return holder["restored"]

    def forget_audit_rows(self, limit: int = 100) -> list[dict]:
        """审计视图：#hash8 · 类型 · 状态 · N（默认不含 request_text 原文）。"""
        with self._lock:
            rows = self.conn.execute(
                "SELECT request_id, request_sha256, request_len, request_type, status, "
                "created_at, decided_at, selected_ids, scope_model, error_class "
                "FROM forget_requests ORDER BY created_at DESC LIMIT ?",
                (limit,)).fetchall()
            return [{
                "request_id": r[0], "request_sha8": (r[1] or "")[:8],
                "request_len": r[2], "request_type": r[3], "status": r[4],
                "created_at": r[5], "decided_at": r[6],
                "n_selected": len(json.loads(r[7] or "[]")),
                "scope_model": r[8], "error_class": r[9] or "",
            } for r in rows]

    def get_forget_request(self, request_id: str) -> dict | None:
        with self._lock:
            r = self.conn.execute(
                "SELECT request_id, request_type, status, created_at, selected_ids "
                "FROM forget_requests WHERE request_id=?", (request_id,)).fetchone()
            if r is None:
                return None
            return {"request_id": r[0], "request_type": r[1], "status": r[2],
                    "created_at": r[3], "selected_ids": json.loads(r[4] or "[]")}

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self.conn.close()
            self._closed = True
            self._index = _BM25()
            self._ordinary_index = self._index

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Memory store is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
