# -*- coding: utf-8 -*-
"""ListenerService —— 主动监听的消费者（v2）：spool 事件 → 轮次 → 每 N 轮入库。

架构（设计 §2.1/§3.3/§3.4）：
- 只依赖 lmem.listener.* 与注入的 ingest_fn(callable)，不 import
  InteractiveMemory —— 桌面版与无头守护（lmem listen）各注入自己的；
- 所有 state.json 写入走 fileops.state_transaction（poll.lock 短临界区：
  读最新 → 内存 merge → 按_dirty 类型写回），绝不整体覆盖旧 state；
- 调度：ingest.lock 只在规划/预约期间持有；预约落盘后释放规划锁、启动
  心跳、等待并取得 ingest-side-effect.lock 后执行整个 ingest_fn；
- 结果按 attempt_id/owner/batch_id/fingerprint 条件提交：预约消失/被接管
  时一律 stale_ignored（只读检查后释放，不写任何共享状态）；
- seq 以 max 合并（归档后不回卷）；state.history 是唯一权威入库历史
  （batch_id 去重、截 200），运行期不再读写 history.jsonl；
- 活性：每轮成功折叠更新本地活性；共享落盘按 15 秒节流；
  stall_after_s = max(45, 2×effective_poll_interval_s)。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import threading
import time
from datetime import date as _date
from pathlib import Path
from typing import Callable, Optional

from lmem.listener import alive, fileops, spool
from lmem.listener.config import ListenConfig, normalize_agent
from lmem.memory.schema import Session, Turn

STORE_FAIL_COOLDOWN_S = 60.0     # 入库失败后的重试冷却
_MAX_BUFFERED_ROUNDS = 200       # 单会话轮次缓冲上限（超出丢最旧）
_MAX_EVENTS_PER_POLL = 256
HISTORY_KEEP = 200               # state.history 保留条数
STALE_HEARTBEAT_S = 30.0         # 心跳超过该秒数 → 预约可被接管
HEARTBEAT_INTERVAL_S = 5.0       # 入库期间心跳写盘间隔
SIDE_EFFECT_WAIT_S = 5.0         # ingest-side-effect.lock 等待上限


class SideEffectLockTimeout(RuntimeError):
    """副作用锁等待超时：此时 ingest_fn 尚未被调用。"""


def _parse_ts(s: str) -> float:
    """ISO 时间串 → epoch 秒；失败返回 0。"""
    from datetime import datetime
    try:
        return datetime.fromisoformat(s).timestamp()
    except (ValueError, TypeError):
        return 0.0


def _round_date(r: dict) -> str:
    return str(r.get("ts") or "")[:10] or _date.today().isoformat()


def _fingerprint(stream_key: str, chunk: int, rounds: list[dict]) -> str:
    payload = json.dumps({"k": stream_key, "c": chunk,
                          "r": [[r.get("user", ""), r.get("assistant", ""),
                                 r.get("ts", "")] for r in rounds]},
                         ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _new_file_state(fname: str) -> dict:
    agent, _, sess = fname[:-len(".jsonl")].partition("__")
    return {"agent": agent, "session_id": sess, "consumed": 0,
            "rounds": [], "pending_user": None, "pending_ts": "",
            "stored_rounds": 0,
            "last_event_ts": "", "last_channel": "", "last_error": "",
            "last_error_at": 0.0, "fail_ts": 0.0, "dropped_rounds": 0}


def _delivered_prefix(st: dict) -> int:
    """Never equate folded lines with committed rounds while work is pending."""
    consumed = int(st.get("consumed") or 0)
    if st.get("dropped_rounds"):
        return 0  # Ambiguous legacy progress cannot authorize removal.
    if st.get("stored_rounds") and not st.get("rounds") and st.get("pending_user") is None:
        # On older versions only a successful, fully drained queue is unambiguous.
        return consumed
    return min(consumed, int(st.get("delivered_through") or 0))


def _round_key(r: dict) -> tuple:
    """轮次内容指纹（忽略空白/大小写，不含 ts）——跨流同轮去重用（Bug3）。"""
    return (" ".join(str(r.get("user") or "").split()).lower(),
            " ".join(str(r.get("assistant") or "").split()).lower())


# 账本只存**摘要**（评审：不得把对话正文长期留在 state.json——该文件在每次
# 心跳/折叠/提交都整文件原子写，正文还会与「state 不含正文」的既有约定相悖）。
_VALID_DIGEST_RE = re.compile(r"^[0-9a-f]{32}$")


def _round_key_str(r: dict) -> str:
    """轮次指纹的定长摘要（stored_round_keys 账本）——32 hex，不含正文。"""
    u, a = _round_key(r)
    return hashlib.sha256((u + "\x1f" + a).encode("utf-8")).hexdigest()[:32]


def _is_valid_digest(key) -> bool:
    return isinstance(key, str) and bool(_VALID_DIGEST_RE.match(key))


# 每 (agent, channel) 记住最近入库的轮次摘要条数：源轮次被入库清出缓冲
# 之后，另一通道的同一对话迟到时仍能判重（评审 Bug3：仅靠缓冲窗口去重
# 在「MCP 先消费、hook 后到」时不生效）。
_STORED_KEY_CAP = 500
_STORED_LEDGER_KEY = "stored_round_keys"


def _remember_stored_rounds(state: dict, agent: str, channel: str,
                            rounds: list[dict]) -> None:
    """把已成功入库的轮次摘要记入 state 账本（按 agent × channel 分桶）。"""
    if not agent or not channel or not rounds:
        return
    ledger = state.get(_STORED_LEDGER_KEY)
    if not isinstance(ledger, dict):
        ledger = {}
    per_agent = ledger.get(agent)
    if not isinstance(per_agent, dict):
        per_agent = {}
    keys = per_agent.get(channel)
    if not isinstance(keys, list):
        keys = []
    # 清理旧版本遗留的正文键（非 32 hex 摘要）：既恢复 state.json 体积，
    # 也兑现「state 不保留对话正文」的隐私约定。
    keys = [k for k in keys if _is_valid_digest(k)]
    keys.extend(_round_key_str(r) for r in rounds)
    per_agent[channel] = keys[-_STORED_KEY_CAP:]
    ledger[agent] = per_agent
    state[_STORED_LEDGER_KEY] = ledger


def _stored_keys_for_other_channels(state: dict, agent: str,
                                    channel: str) -> set:
    """账本中**其他通道**已入库的轮次摘要（同通道合法重复不参与判重）。"""
    ledger = state.get(_STORED_LEDGER_KEY)
    if not isinstance(ledger, dict):
        return set()
    per_agent = ledger.get(agent)
    if not isinstance(per_agent, dict):
        return set()
    out: set = set()
    for ch2, keys in per_agent.items():
        if ch2 and ch2 != channel and isinstance(keys, list):
            out.update(k for k in keys if _is_valid_digest(k))
    return out


class ListenerService:
    """单实例消费 <listen_root>/ 下的 spool 事件。跨进程安全（文件锁）。"""

    def __init__(self, root: Path, ingest_fn: Callable[[Session], dict],
                 clock: Callable[[], float] = time.time,
                 memory_ready: Optional[Callable[[], bool]] = None) -> None:
        self.root = Path(root)
        self.ingest_fn = ingest_fn
        self.clock = clock
        self.memory_ready_cb = memory_ready
        self.owner = f"{socket.gethostname()}:{os.getpid()}:{id(self):x}"
        self.config = ListenConfig.load(self.root / "config.json")
        self._poll_interval_override: Optional[float] = None
        self._lock = threading.RLock()          # 仅串行本实例的规划/折叠
        self._thread: Optional[threading.Thread] = None
        self._heartbeat: Optional[alive.ConsumerHeartbeat] = None
        self._lifecycle_lock = threading.Lock()
        self._stop_flag = threading.Event()
        # 本进程 runtime（不落盘；共享部分在 state.activity）
        self._local_last_poll = 0.0
        self._local_last_ok_poll = 0.0
        self._contended = False
        self._contended_since = 0.0
        self._runtime_last_error = ""
        self._backfill_cache = (False, 0)
        self._drop_counts_cache: dict = {}

    # ================================================================ 配置
    def set_poll_interval(self, seconds: float | None) -> None:
        """CLI 覆盖轮询间隔（不影响盘上配置）。"""
        self._poll_interval_override = (float(seconds) if seconds else None)

    def effective_poll_interval(self) -> float:
        v = self._poll_interval_override or self.config.poll_interval_s
        return max(1.0, min(60.0, float(v or 3.0)))

    def stall_after_s(self) -> float:
        return max(45.0, 2.0 * self.effective_poll_interval())

    def _config_tx(self, mutate: Callable[[ListenConfig], None]) -> dict:
        """配置修改：policy.lock 内读盘→改→原子写回；写失败让 API 失败。"""
        with fileops.file_lock(self.root / "policy.lock", timeout_s=5.0):
            self.config = ListenConfig.mutate(self.root / "config.json", mutate)
            return self.config_brief()

    def set_config(self, enabled: bool | None = None,
                   rounds: int | None = None,
                   require_consumer_alive: bool | None = None) -> dict:
        return self._config_tx(lambda cfg: cfg.update(
            enabled=enabled, rounds=rounds, require_consumer_alive=require_consumer_alive))

    def set_source(self, agent: str, enabled: bool) -> dict:
        """只改一个来源：先在 policy.lock 提交 config（不嵌套 poll.lock）。"""
        out = self._config_tx(lambda cfg: cfg.set_source(agent, enabled))
        out["source"] = normalize_agent(agent)
        return out

    def configure_assistant(self, agent: str, automatic: bool) -> dict:
        """Enable only the chosen source when resuming a paused listener."""
        def change(cfg: ListenConfig) -> None:
            if automatic and not cfg.enabled:
                for source in cfg.sources:
                    cfg.set_source(source, False)
                cfg.update(enabled=True)
            cfg.set_source(agent, automatic)
        return self._config_tx(change)

    def config_brief(self) -> dict:
        return {"enabled": self.config.enabled,
                "require_consumer_alive": self.config.require_consumer_alive,
                "sources": dict(self.config.sources),
                "rounds_per_store": self.config.rounds_per_store,
                "session_idle_minutes": self.config.session_idle_minutes,
                "poll_interval_s": self.config.poll_interval_s,
                "backfill_interval_s": self.config.backfill_interval_s}

    # ================================================================ 折叠
    def _classify(self, ev: dict) -> tuple[str, str]:
        name = str(ev.get("event") or ev.get("hook_event_name") or "").lower()
        if name in ("user_prompt", "userpromptsubmit"):
            return "user", str(ev.get("prompt") or ev.get("text") or "")
        if name == "stop":
            return "stop", ""
        if name == "turn":
            role = str(ev.get("role") or "").lower()
            content = str(ev.get("content") or "")
            if role.startswith("asst") or role.startswith("assist"):
                return "turn_asst", content
            return "turn_user", content
        return "ignore", ""

    def _fold_events(self, st: dict, events: list[dict]) -> list[dict]:
        """把事件折进会话状态（st 为本实例工作副本；轮次带事件时间）。

        返回本次折叠实际新增的轮次列表（供增量合并，见 _fold_all）。
        """
        appended: list[dict] = []
        for ev in events:
            kind, text = self._classify(ev)
            if kind in ("user", "turn_user"):
                if st.get("pending_user") is not None:
                    r = self._push_round(st, st["pending_user"], "",
                                         st.get("pending_ts", ""))
                    if r:
                        # The interrupting prompt belongs to the next round.
                        if "_spool_line" in ev:
                            r["spool_end"] = ev["_spool_line"] - 1
                        appended.append(r)
                st["pending_user"] = text
                st["pending_ts"] = str(ev.get("ts") or spool.now_ts())
            elif kind in ("stop", "turn_asst"):
                user = st.get("pending_user") or ""
                uts = st.get("pending_ts") or str(ev.get("ts") or "")
                assistant = text
                if kind == "stop":
                    # P1（design §2.4）：内联 assistant 优先；仅当缺任一侧时才
                    # 后备读 transcript（快照通常已被删除，读取只是兜底）。
                    inline = str(ev.get("assistant") or "")
                    if inline.strip():
                        assistant = inline
                    if (not assistant.strip()) or (not user.strip()):
                        from lmem.listener.transcripts import \
                            last_exchange_with_status
                        r = last_exchange_with_status(ev.get("transcript_path"))
                        if not user:
                            user = r.user
                        if not assistant:
                            assistant = r.assistant
                r = self._push_round(st, user, assistant, uts or str(ev.get("ts") or ""))
                if r:
                    if "_spool_line" in ev:
                        r["spool_end"] = ev["_spool_line"]
                    if (kind == "stop" and ev.get("channel") == "hook"
                            and ev.get("auto_memory") is True
                            and normalize_agent(str(ev.get("agent") or "")) in ("codex", "claude-code")):
                        r["auto_memory"] = True
                    appended.append(r)
                st["pending_user"] = None
                st["pending_ts"] = ""
            if ev.get("ts"):
                st["last_event_ts"] = ev["ts"]
            ch = str(ev.get("channel") or "")
            if ch:
                st["last_channel"] = ch
            agent = str(ev.get("agent") or "").strip()
            if agent:
                st["agent"] = agent
            sid = str(ev.get("session_id") or "").strip()
            if sid:
                st["session_id"] = sid
        return appended

    @staticmethod
    def _push_round(st: dict, user: str, assistant: str, ts: str = "") -> dict | None:
        """计入一轮；返回该轮 dict（双空轮不计，返回 None）。"""
        if not user.strip() and not assistant.strip():
            return None   # 双空轮没有记忆价值，不计轮次
        r = {"user": user, "assistant": assistant, "ts": ts or spool.now_ts()}
        st["rounds"].append(r)
        if len(st["rounds"]) > _MAX_BUFFERED_ROUNDS:
            drop = len(st["rounds"]) - _MAX_BUFFERED_ROUNDS
            del st["rounds"][:drop]
            st["dropped_rounds"] = st.get("dropped_rounds", 0) + drop
        return r

    def _fold_all(self, now: float) -> bool:
        """锁-free 扫描 inbox + 读事件（重活），poll.lock 短事务合并结果。

        返回本实例视角是否成功完成本轮折叠（活性口径）。
        """
        inbox = self.root / "inbox"
        files = sorted(inbox.glob("*.jsonl")) if inbox.exists() else []
        if not files:
            return True
        snap = fileops.load_state(self.root / "state.json")
        snap_files = snap.get("files") if isinstance(snap.get("files"), dict) else {}
        plan: list[tuple[Path, os.stat_result, dict, dict, list]] = []
        remaining = _MAX_EVENTS_PER_POLL
        for f in files:
            if remaining <= 0:
                break
            try:
                identity = f.stat()
            except OSError:
                continue
            base = dict(snap_files.get(f.name) or _new_file_state(f.name))
            consumed = int(base.get("consumed") or 0)
            if consumed and spool.count_complete_lines(f) < consumed:
                # 文件在归档后被同名重建（行数回卷）：按新文件从 0 消费
                base = _new_file_state(f.name)
                consumed = 0
            room = _MAX_BUFFERED_ROUNDS - len(base.get("rounds") or [])
            if room <= 0:
                continue
            events, n = spool.read_events(f, consumed, limit=min(remaining, room), track_lines=True)
            if not n:
                continue
            remaining -= n
            work = json.loads(json.dumps(base))   # 深拷贝工作副本
            if not isinstance(work.get("rounds"), list):
                work["rounds"] = []
            new_rounds = self._fold_events(work, events)
            work["consumed"] = consumed + n
            plan.append((f, identity, base, work, new_rounds))
        if not plan:
            return True

        def mut(state: dict) -> str:
            state.setdefault("files", {})
            merged = False
            for path, identity, base, work, new_rounds in plan:
                # Another consumer can retire and recreate a file while we
                # fold it outside the lock. Never publish the old generation.
                try:
                    if not os.path.samestat(identity, path.stat()):
                        continue
                except OSError:
                    continue
                fname = path.name
                cur = state["files"].get(fname)
                cur_consumed = int((cur or {}).get("consumed") or 0)
                base_consumed = int(base.get("consumed") or 0)
                # Bug3（双通道重复注入）：hook 与 MCP listen_turn 把**同一对话**
                # 各写一份 spool（两个 inbox 文件）→ 两条入库流。折叠合并时，
                # 同 agent 且**通道不同**的相同轮次（内容指纹命中）视为同一
                # 对话的双报，只保留一份。判重有两个来源（评审修复：仅看缓冲
                # 会漏掉「对方已入库、轮次已出缓冲」的迟到重复）：
                #   ① 其他通道仍在缓冲的轮次；
                #   ② state.stored_round_keys 账本——其他通道最近已入库的轮次。
                # 同通道的不同会话是合法的独立对话（文本恰好相同也不去重）。
                agent = normalize_agent(
                    str((cur or work).get("agent") or base.get("agent") or ""))
                channel = str((cur or work).get("last_channel") or "")
                others: set = ({
                    _round_key_str(r2)
                    for fn2, st2 in state["files"].items()
                    if fn2 != fname and isinstance(st2, dict)
                    and normalize_agent(str(st2.get("agent") or "")) == agent
                    and str(st2.get("last_channel") or "")
                    and str(st2.get("last_channel") or "") != channel
                    for r2 in (st2.get("rounds") or [])
                } if channel else set())
                if channel:
                    others |= _stored_keys_for_other_channels(state, agent, channel)
                fresh = ([r for r in new_rounds if _round_key_str(r) not in others]
                         if channel else list(new_rounds))
                if (new_rounds and not fresh and not base.get("rounds")
                        and work.get("pending_user") is None and _delivered_prefix(base) == base_consumed):
                    # A duplicate-only stream has no batch of its own. The
                    # original was delivered or is durable in the other queue.
                    work["delivered_through"] = work["consumed"]
                if cur is None:
                    if base_consumed:
                        continue  # Another consumer archived this generation.
                    work = dict(work)
                    work["rounds"] = list(base.get("rounds") or []) + fresh
                    state["files"][fname] = work
                    merged = True
                    continue
                if cur_consumed != base_consumed:
                    # 其他消费者已推进同一文件 → 跳过（幂等）
                    continue
                # 增量合并：以事务内最新 cur 为基，只应用本实例折叠产生的
                # 变化。绝不整体回写快照 work——否则会把其他消费者已入库
                # 清掉的轮次复活、把 stored_rounds/fail_ts 等回退到旧值。
                merged_entry = dict(cur)
                if (cur_consumed and not cur.get("rounds") and cur.get("pending_user") is None
                        and _delivered_prefix(cur) < cur_consumed):
                    # A later successful append cannot by itself authorize
                    # deletion of an older prefix with no delivery record.
                    merged_entry.setdefault("preserve_through", cur_consumed)
                merged_entry["consumed"] = int(work.get("consumed") or cur_consumed)
                if work.get("delivered_through") == work["consumed"]:
                    merged_entry["delivered_through"] = work["consumed"]
                rounds = list(cur.get("rounds") or []) + list(fresh)
                if len(rounds) > _MAX_BUFFERED_ROUNDS:
                    drop = len(rounds) - _MAX_BUFFERED_ROUNDS
                    del rounds[:drop]
                    merged_entry["dropped_rounds"] = \
                        int(cur.get("dropped_rounds") or 0) + drop
                merged_entry["rounds"] = rounds
                # 折叠推导的字段（来自本次新事件）安全覆盖
                for k in ("last_event_ts", "last_channel", "agent", "session_id"):
                    if work.get(k) not in (None, ""):
                        merged_entry[k] = work[k]
                merged_entry["pending_user"] = work.get("pending_user")
                merged_entry["pending_ts"] = work.get("pending_ts", "")
                state["files"][fname] = merged_entry
                merged = True
            if not merged:
                return "none"
            self._merge_source_meta(state)
            return "structural"

        try:
            fileops.state_transaction(self.root, mut, clock=self.clock)
        except fileops.LockTimeout:
            self._runtime_last_error = "state_fold: lock timeout"
            return False
        return True

    @staticmethod
    def _merge_source_meta(state: dict, files: dict | None = None) -> None:
        """source_meta：不含正文的 {last_event,last_channel,hook_installed_at}。"""
        meta = state.get("source_meta")
        if not isinstance(meta, dict):
            meta = {}
        for fname, st in (files if files is not None
                          else state.get("files", {})).items():
            if not isinstance(st, dict):
                continue
            agent = normalize_agent(str(st.get("agent") or ""))
            if agent:
                m = meta.get(agent) if isinstance(meta.get(agent), dict) else {}
                if st.get("last_event_ts"):
                    m["last_event"] = st["last_event_ts"]
                if st.get("last_channel"):
                    m["last_channel"] = st["last_channel"]
                meta[agent] = m
        state["source_meta"] = meta

    # ================================================================ 规划
    def _select_batch(self, st: dict, n_cfg: int) -> tuple[list[dict], bool] | None:
        """按日期边界选一批轮次：返回 (rounds, final) 或 None（暂不够）。

        - 同日期连续 ≥ N → 整 N 轮一批（final=False）
        - 存在更晚日期 → 当前最早日期整组冲尾批（final=True，日期边界）
        """
        rounds = st.get("rounds") or []
        if not rounds:
            return None
        by_date: dict[str, list[dict]] = {}
        for r in rounds:
            by_date.setdefault(_round_date(r), []).append(r)
        dates = sorted(by_date)
        oldest = by_date[dates[0]]
        if len(oldest) >= n_cfg:
            return oldest[:n_cfg], False
        if len(dates) > 1:
            return oldest, True      # 日期边界：先冲当前日期尾批
        for position in range(len(oldest) - 1, -1, -1):
            if oldest[position].get("auto_memory"):
                return oldest[:position + 1], False
        return None

    @staticmethod
    def _select_idle_batch(st: dict) -> list[dict]:
        """闲置冲账批次：最早日期的整组轮次（同批不混日期；final=True）。"""
        rounds = st.get("rounds") or []
        if not rounds:
            return []
        oldest = min(_round_date(r) for r in rounds)
        return [r for r in rounds if _round_date(r) == oldest]

    def _plan_attempt(self, now: float) -> Optional[dict]:
        """在 ingest.lock（规划锁）内完成候选选择与预约落盘（poll.lock 事务）。

        返回预约计划（含轮次内容，仅内存）；无可行候选返回 None。
        """
        state = fileops.load_state(self.root / "state.json")
        files = state.get("files") if isinstance(state.get("files"), dict) else {}
        seq = state.get("seq") if isinstance(state.get("seq"), dict) else {}
        prog = state.get("ingest_in_progress")
        n_cfg = self.config.rounds_per_store

        # 预约新鲜 → 本轮不另起尝试（stale 接管在下方处理）
        if isinstance(prog, dict) and prog.get("attempt_id"):
            hb = float(prog.get("heartbeat_at") or 0)
            if now - hb <= STALE_HEARTBEAT_S:
                return None

        # 候选：(last_event_at, agent, session_id) 最旧优先
        candidates = []
        for fname, st in files.items():
            if not isinstance(st, dict):
                continue
            rounds = st.get("rounds") or []
            if not rounds:
                continue
            agent = str(st.get("agent") or "")
            if not self.config.capture_allowed(agent):
                continue                       # 来源/全局关闭：跳过不消费
            if self._in_cooldown(st, now):
                continue
            batch = self._select_batch(st, n_cfg)
            if batch:
                candidates.append((_parse_ts(st.get("last_event_ts") or ""),
                                   agent, str(st.get("session_id") or fname),
                                   fname, batch))
        self._refresh_backfill_cache(candidates)
        if not candidates:
            return None
        candidates.sort(key=lambda c: (c[0], c[1], c[2]))
        _, agent, sess, fname, (batch, final) = candidates[0]
        stream_key = f"{agent}/{sess}"
        chunk = int(seq.get(stream_key) or 0) + 1
        batch_id = (f"listen-{spool.safe_name(agent)}-"
                    f"{spool.safe_name(sess)}-c{chunk:04d}")
        fp = _fingerprint(stream_key, chunk, batch)

        stale_takeover = None
        if isinstance(prog, dict) and prog.get("attempt_id"):
            hb = float(prog.get("heartbeat_at") or 0)
            if now - hb > STALE_HEARTBEAT_S and prog.get("batch_id"):
                stale_takeover = prog           # 复用原 batch_id/chunk/fingerprint

        applied: list[dict] = []

        def mut(cur: dict) -> str:
            cur_prog = cur.get("ingest_in_progress")
            if isinstance(cur_prog, dict) and cur_prog.get("attempt_id"):
                hb2 = float(cur_prog.get("heartbeat_at") or 0)
                if self.clock() - hb2 <= STALE_HEARTBEAT_S:
                    return "none"               # 已被他人接管/仍在途：不预约
            sched = cur.get("scheduler") if isinstance(cur.get("scheduler"), dict) else {}
            if self.clock() < float(sched.get("next_ingest_at") or 0):
                return "none"                   # 全局限速：换消费者也遵守
            reservation = {
                "attempt_id": f"{self.owner}-{int(self.clock() * 1000)}",
                "owner": self.owner, "batch_id": batch_id,
                "stream_key": stream_key, "chunk": chunk, "fingerprint": fp,
                "started_at": self.clock(), "heartbeat_at": self.clock(),
                "file": fname, "final": final,
            }
            if stale_takeover is not None:
                # stale 接管：复用原 batch/chunk/fingerprint，仅换 attempt/owner
                reservation.update({
                    "batch_id": stale_takeover.get("batch_id", batch_id),
                    "stream_key": stale_takeover.get("stream_key", stream_key),
                    "chunk": int(stale_takeover.get("chunk") or chunk),
                    "fingerprint": stale_takeover.get("fingerprint", fp),
                    "reused_from": stale_takeover.get("attempt_id"),
                })
            cur["ingest_in_progress"] = reservation
            cur["scheduler"] = {
                "next_ingest_at": self.clock() + self.config.backfill_interval_s,
                "last_attempt_at": max(float(sched.get("last_attempt_at") or 0),
                                       self.clock()),
            }
            applied.append(reservation)
            return "structural"

        try:
            latest = fileops.state_transaction(self.root, mut, clock=self.clock)
        except fileops.LockTimeout:
            self._runtime_last_error = "plan: state lock timeout"
            return None
        if not applied:
            self._refresh_backfill_cache_from_state(latest, n_cfg)
            return None
        res = dict(applied[0])
        # 批次内容以事务内预约时的 chunk/fingerprint 为准重新取（防规划期间变化）
        st_now = (latest.get("files") or {}).get(fname) or {}
        batch_now, final_now = self._select_batch(st_now, n_cfg) or (batch, final)
        if _fingerprint(res["stream_key"], res["chunk"], batch_now) != res["fingerprint"]:
            # 组成已漂移（罕见）：放弃本次预约，预约将在心跳超时后由 stale 路径恢复
            self._clear_reservation(res, reason="fingerprint_drift")
            return None
        res["rounds"] = batch_now
        res["final"] = final_now
        return res

    def _refresh_backfill_cache(self, candidates: list) -> None:
        self._backfill_cache = (len(candidates) > 1, len(candidates))

    def _refresh_backfill_cache_from_state(self, state: dict, n_cfg: int) -> None:
        files = state.get("files") if isinstance(state.get("files"), dict) else {}
        count = 0
        for st in files.values():
            if isinstance(st, dict) and (st.get("rounds") or []):
                if self.config.capture_allowed(str(st.get("agent") or "")) \
                        and self._select_batch(st, n_cfg):
                    count += 1
        self._backfill_cache = (count > 1, count)

    # ================================================================ 执行
    def _build_session(self, plan: dict) -> Session:
        turns: list[Turn] = []
        for r in plan["rounds"]:
            if r["user"].strip():
                turns.append(Turn("user", r["user"]))
            if r["assistant"].strip():
                turns.append(Turn("assistant", r["assistant"]))
        batch_date = _round_date(plan["rounds"][0]) if plan["rounds"] \
            else _date.today().isoformat()
        return Session(plan["batch_id"], batch_date, turns,
                       conversation_id=plan.get("stream_key", ""))

    def run_ingest_with_side_effect_lock(self, session: Session,
                                         wait_s: float = SIDE_EFFECT_WAIT_S) -> dict:
        """持 ingest-side-effect.lock 执行整个 ingest_fn；超时抛
        SideEffectLockTimeout（保证未调用 ingest_fn）。结束/异常均释放。"""
        try:
            with fileops.file_lock(self.root / "ingest-side-effect.lock",
                                   timeout_s=wait_s):
                return self.ingest_fn(session)
        except fileops.LockTimeout as exc:
            raise SideEffectLockTimeout(
                f"ingest-side-effect.lock 等待超时（{wait_s}s），ingest_fn 未调用"
            ) from exc

    class _Heartbeat:
        """预约成功落盘后才启动；覆盖副作用锁等待与整个 ingest_fn。"""

        def __init__(self, service: "ListenerService", attempt_id: str) -> None:
            self.service = service
            self.attempt_id = attempt_id
            self.stop_flag = threading.Event()
            self.thread = threading.Thread(target=self._run, daemon=True,
                                           name="lmem-listener-hb")

        def _run(self) -> None:
            while not self.stop_flag.wait(HEARTBEAT_INTERVAL_S):
                try:
                    def mut(state: dict) -> str:
                        prog = state.get("ingest_in_progress")
                        if (isinstance(prog, dict)
                                and prog.get("attempt_id") == self.attempt_id):
                            prog["heartbeat_at"] = self.service.clock()
                            return "structural"
                        return "none"
                    fileops.state_transaction(self.service.root, mut,
                                              clock=self.service.clock)
                except fileops.LockTimeout:
                    pass   # 心跳失败可容忍：下一拍重试

        def start(self) -> None:
            self.thread.start()

        def stop(self) -> None:
            self.stop_flag.set()
            self.thread.join(timeout=HEARTBEAT_INTERVAL_S + 2.0)

    def _clear_reservation(self, plan: dict, reason: str = "") -> None:
        def mut(state: dict) -> str:
            prog = state.get("ingest_in_progress")
            if (isinstance(prog, dict)
                    and prog.get("attempt_id") == plan.get("attempt_id")):
                state["ingest_in_progress"] = None
                return "structural"
            return "none"
        try:
            fileops.state_transaction(self.root, mut, clock=self.clock)
        except fileops.LockTimeout:
            self._runtime_last_error = f"clear_reservation({reason}): lock timeout"

    # ================================================================ 结果
    def _commit_result(self, plan: dict, outcome: tuple) -> str:
        """条件结果事务。outcome = ("success", out) | ("failure", exc) |
        ("side_effect_lock_timeout", None)。返回 committed|stale_ignored。"""
        now = self.clock()
        verdict = ["stale_ignored"]

        def mut(state: dict) -> str:
            prog = state.get("ingest_in_progress")
            if not (isinstance(prog, dict)
                    and prog.get("attempt_id") == plan["attempt_id"]
                    and prog.get("owner") == plan["owner"]
                    and prog.get("batch_id") == plan["batch_id"]
                    and prog.get("fingerprint") == plan["fingerprint"]):
                return "none"                    # stale_ignored：不写任何状态
            files = state.setdefault("files", {})
            st = files.get(plan["file"])
            kind, payload = outcome
            sched = state.get("scheduler") if isinstance(state.get("scheduler"), dict) else {}
            if kind == "success":
                if isinstance(st, dict):
                    rounds = st.get("rounds") or []
                    n = len(plan["rounds"])
                    head_fp = _fingerprint(plan["stream_key"], plan["chunk"],
                                           rounds[:n])
                    if head_fp != plan["fingerprint"]:
                        return "none"            # 前缀已漂移：按 stale 忽略
                    if n and rounds[n - 1].get("spool_end"):
                        st["delivered_through"] = rounds[n - 1]["spool_end"]
                    del rounds[:n]
                    st["stored_rounds"] = int(st.get("stored_rounds") or 0) + n
                    st["last_error"] = ""
                    st["fail_ts"] = 0.0
                    # 评审 Bug3：记入已入库轮次账本——另一通道的同一对话
                    # 稍后（源轮次已出缓冲）到达时据此判重，而非依赖窄窗口。
                    _remember_stored_rounds(
                        state,
                        normalize_agent(str(st.get("agent") or "")),
                        str(st.get("last_channel") or ""),
                        plan["rounds"])
                seq = state.get("seq") if isinstance(state.get("seq"), dict) else {}
                seq[plan["stream_key"]] = max(int(seq.get(plan["stream_key"]) or 0),
                                              int(plan["chunk"]))
                state["seq"] = seq
                out = payload or {}
                hist = state.get("history") if isinstance(state.get("history"), list) else []
                hist = [h for h in hist if isinstance(h, dict)
                        and h.get("batch_id") != plan["batch_id"]]
                # P2/P3（design §3.8）：history 透传 ingest 的计量与诊断字段；
                # 不新增原文、异常 payload、API Key、transcript_path。
                missing_asst = sum(
                    1 for r in plan["rounds"]
                    if not str(r.get("assistant") or "").strip())
                entry = {
                    "ts": spool.now_ts(), "agent": plan["stream_key"].split("/")[0],
                    "session_id": plan["batch_id"], "batch_id": plan["batch_id"],
                    "rounds": len(plan["rounds"]), "final": bool(plan.get("final")),
                    "atoms": out.get("atoms", 0),
                    "cards_after": out.get("cards_after", 0),
                    "warning": out.get("warning", ""),
                    "atoms_extracted": out.get("atoms_extracted",
                                               out.get("atoms", 0)),
                    "atoms_added": out.get("atoms_added", 0),
                    "atoms_accounted": out.get("atoms_accounted", 0),
                    "atoms_deduped": out.get("atoms_deduped", 0),
                    "atoms_skipped_tombstone": out.get("atoms_skipped_tombstone", 0),
                    "atoms_skipped_source_copy": out.get("atoms_skipped_source_copy", 0),
                    "atoms_held_for_review": out.get("atoms_held_for_review", 0),
                    "atoms_withdrawn": out.get("atoms_withdrawn", 0),
                    "rule_cards_added": out.get("rule_cards_added", 0),
                    "rule_cards_deduped": out.get("rule_cards_deduped", 0),
                    "rule_cards_skipped_tombstone":
                        out.get("rule_cards_skipped_tombstone", 0),
                    "note_cards_added": out.get("note_cards_added", 0),
                    "note_cards_deduped": out.get("note_cards_deduped", 0),
                    "note_cards_skipped_tombstone":
                        out.get("note_cards_skipped_tombstone", 0),
                    "deduped": out.get("atoms_deduped", 0),
                    "skipped_tombstone": out.get("atoms_skipped_tombstone", 0),
                    "llm": out.get("llm", ""),
                    "llm_status": out.get("llm_status", ""),
                    "degraded_to": out.get("degraded_to", ""),
                    "primary_extract_status": out.get("primary_extract_status", ""),
                    "fallback_extract_status": out.get("fallback_extract_status", ""),
                    "extract_status": out.get("extract_status", ""),
                    "missing_assistant_rounds": missing_asst,
                    "notice_level": out.get("notice_level", ""),
                    "info": out.get("info", ""),
                }
                if missing_asst:
                    base = entry["info"]
                    entry["info"] = (
                        (base + "；" if base else "")
                        + f"本批含 {missing_asst} 条 assistant 为空轮次"
                          "（可能是修复前存量或闲置结算）")
                    if entry["notice_level"] in ("", "none"):
                        entry["notice_level"] = "info"
                hist.append(entry)
                state["history"] = hist[-HISTORY_KEEP:]
            else:
                err = (f"{type(payload).__name__}: {str(payload)[:120]}"
                       if payload is not None else "side_effect_lock_timeout")
                if isinstance(st, dict):
                    st["last_error"] = err
                    st["last_error_at"] = now
                    st["fail_ts"] = now          # 60s 冷却；轮次原地保留
            state["scheduler"] = {
                "next_ingest_at": max(
                    float(sched.get("next_ingest_at") or 0),
                    now + (self.config.backfill_interval_s if kind == "success"
                           else max(STORE_FAIL_COOLDOWN_S,
                                    self.config.backfill_interval_s))),
                "last_attempt_at": max(float(sched.get("last_attempt_at") or 0), now),
            }
            state["ingest_in_progress"] = None
            verdict[0] = "committed"
            return "structural"

        try:
            latest = fileops.state_transaction(self.root, mut, clock=self.clock)
        except fileops.LockTimeout:
            self._runtime_last_error = "commit: state lock timeout"
            return "stale_ignored"
        if verdict[0] == "committed" and outcome[0] == "success":
            fname = plan["file"]
            self._redact_delivered(self.root / "inbox" / fname, latest["files"].get(fname, {}))
        return verdict[0]

    def _redact_delivered(self, path: Path, entry: dict) -> None:
        """Best-effort cleanup after durable commit, retried during polling."""
        through = _delivered_prefix(entry)
        keep = int(entry.get("preserve_through") or 0)
        if through <= keep or path.parent != self.root / "inbox" or path.is_symlink():
            return
        try:
            # Fast path for already compacted files without blocking producers.
            with path.open("rb") as stream:
                for _ in range(keep):
                    if not stream.readline():
                        return
                if stream.read(through - keep) == b"\n" * (through - keep):
                    return
            with fileops.file_lock(self.root / "policy.lock", timeout_s=0.5):
                # Idle finalization and producers take the same lock. A new file
                # with this name might already belong to a new generation.
                current = fileops.read_json_with_retry(self.root / "state.json", attempts=1)
                if not isinstance(current, dict):
                    return
                st = (current.get("files") or {}).get(path.name) or {}
                spool.redact_prefix(path, min(through, _delivered_prefix(st)),
                                    int(st.get("preserve_through") or 0))
        except (OSError, fileops.LockTimeout):
            # Success is already durable. Never requeue it on cleanup failure.
            self._runtime_last_error = "spool cleanup deferred"

    # ================================================================ 主循环
    def poll(self) -> None:
        """消费一轮 inbox（后台线程 / UI / CLI 显式调用）。"""
        if self._stop_flag.is_set():
            return
        ready = self.memory_ready_cb is None or self.memory_ready_cb()
        now = self.clock()
        self._local_last_poll = now
        # 消费者存活心跳（hook 捕获门控）：先刷心跳再读配置——总开关关闭时也
        # 保持在线，用户一开启监听即可立即捕获，无需等待首个成功消费。
        # 已请求停止则不再刷新，避免关闭后又把心跳写回来。
        if ready and self._heartbeat is None and not self._stop_flag.is_set():
            alive.touch(self.root)
        cfg, _status = ListenConfig.load_with_status(self.root / "config.json")
        self.config = cfg
        if not cfg.enabled:
            return                               # 总开关关闭：消费者完全暂停

        with self._lock:                         # 折叠与规划（不覆盖副作用阶段）
            ok = self._fold_all(now)
            if ok:
                self._local_last_ok_poll = self.clock()
                self._maybe_persist_activity()
            if not ready:
                return
            plan = None
            try:
                with fileops.file_lock(self.root / "ingest.lock", timeout_s=1.0):
                    plan = self._plan_attempt(self.clock())
                self._contended = False
            except fileops.LockTimeout:
                self._contended = True
                self._contended_since = self.clock()
                return                           # 其他消费者持锁：只标记不等待
        if not plan:
            # 无常规批次：仍要做闲置收尾（尾批/归档；至多一次新尝试）
            self._idle_finalize(self.clock(), attempted=False)
            return

        hb = self._Heartbeat(self, plan["attempt_id"])
        hb.start()
        try:
            try:
                session = self._build_session(plan)
                if not session.turns:
                    out = {"atoms": 0, "cards_after": 0, "warning": ""}
                else:
                    out = self.run_ingest_with_side_effect_lock(session)
                outcome = ("success", out)
            except SideEffectLockTimeout:
                outcome = ("side_effect_lock_timeout", None)
            except Exception as exc:  # noqa: BLE001 - 失败保留轮次待重试
                outcome = ("failure", exc)
        finally:
            hb.stop()                             # 先停心跳，再条件提交
        self._commit_result(plan, outcome)
        # 闲置尾批与归档：本 poll 已发起过一次新入库尝试 → 只做归档类收尾
        self._idle_finalize(self.clock(), attempted=True)

    def _maybe_persist_activity(self) -> None:
        """共享活性按 15 秒节流落盘（携带本进程最新成功折叠时间）。"""
        local_ok = self._local_last_ok_poll

        def mut(state: dict) -> str:
            act = state.get("activity") if isinstance(state.get("activity"), dict) else {}
            last = max(float(act.get("last_successful_poll_at") or 0.0), local_ok)
            state["activity"] = {"last_successful_poll_at": last,
                                 "activity_persisted_at": float(act.get("activity_persisted_at") or 0.0)}
            return "activity"
        try:
            fileops.state_transaction(self.root, mut, clock=self.clock)
        except fileops.LockTimeout:
            pass

    def _idle_finalize(self, now: float, attempted: bool) -> None:
        """闲置收尾：冲 pending/尾批（至多一次新尝试）+ 归档空会话。"""
        idle_limit = self.config.session_idle_minutes * 60
        inbox = self.root / "inbox"
        if not inbox.exists():
            return
        for f in sorted(inbox.glob("*.jsonl")):
            state = fileops.load_state(self.root / "state.json")
            files = state.get("files") if isinstance(state.get("files"), dict) else {}
            st = files.get(f.name)
            if not isinstance(st, dict):
                continue
            self._redact_delivered(f, st)
            if self._in_cooldown(st, now):
                continue
            idle_s = now - (_parse_ts(st.get("last_event_ts") or "") or now)
            if idle_s < idle_limit:
                continue
            if spool.count_complete_lines(f) > int(st.get("consumed") or 0):
                continue
            rounds = st.get("rounds") or []
            pending = st.get("pending_user")
            has_pending = bool(pending and str(pending).strip())
            if rounds or has_pending:
                if attempted:
                    return            # 每 poll 至多 1 次新入库尝试：下轮再来
                if has_pending:
                    # 闲置结算：pending_user 形成空助手轮（§3.3）
                    self._settle_pending(f.name)
                    state = fileops.load_state(self.root / "state.json")
                    st = (state.get("files") or {}).get(f.name) or {}
                batch = self._select_idle_batch(st)
                if batch:
                    plan = self._plan_idle_batch(state, f.name, batch)
                    if plan:
                        hb = self._Heartbeat(self, plan["attempt_id"])
                        hb.start()
                        try:
                            try:
                                session = self._build_session(plan)
                                out = (self.run_ingest_with_side_effect_lock(session)
                                       if session.turns else
                                       {"atoms": 0, "cards_after": 0, "warning": ""})
                                outcome = ("success", out)
                            except SideEffectLockTimeout:
                                outcome = ("side_effect_lock_timeout", None)
                            except Exception as exc:  # noqa: BLE001
                                outcome = ("failure", exc)
                        finally:
                            hb.stop()
                        self._commit_result(plan, outcome)
                return
            # 先写无正文回执，再提交 state，最后去掉占位行。若中途退出，
            # 同名会话的新追加仍在原偏移之后，不会被旧进度当成已消费。
            try:
                archived = False

                def drop(state2: dict) -> str:
                    nonlocal archived
                    files2 = state2.get("files") or {}
                    current = files2.get(f.name) or {}
                    if (not current or current.get("rounds") or current.get("pending_user")
                            or current.get("preserve_through")
                            or _delivered_prefix(current) != int(current.get("consumed") or 0)
                            or spool.count_complete_lines(f) != int(current.get("consumed") or 0)
                            or not spool.archive_file(self.root, f)):
                        return "none"
                    del files2[f.name]
                    archived = True
                    return "structural"
                with fileops.file_lock(self.root / "policy.lock", timeout_s=0.5):
                    fileops.state_transaction(self.root, drop, clock=self.clock)
                    if archived:
                        f.unlink(missing_ok=True)
            except (OSError, fileops.LockTimeout):
                pass

    def _settle_pending(self, fname: str) -> None:
        """闲置时把 pending_user 结算为空助手轮（独立短事务）。"""
        def mut(state: dict) -> str:
            files = state.get("files") if isinstance(state.get("files"), dict) else {}
            st = files.get(fname)
            if not isinstance(st, dict):
                return "none"
            pending = st.get("pending_user")
            if not (pending and str(pending).strip()):
                return "none"
            self._push_round(st, str(pending), "",
                             str(st.get("pending_ts") or spool.now_ts()))
            st["pending_user"] = None
            st["pending_ts"] = ""
            self._merge_source_meta(state, {fname: st})
            return "structural"
        try:
            fileops.state_transaction(self.root, mut, clock=self.clock)
        except fileops.LockTimeout:
            pass

    def _plan_idle_batch(self, state: dict, fname: str, batch: list[dict]) -> Optional[dict]:
        """把选定的尾批升级为预约（与常规路径共用结果事务）。"""
        files = state.get("files") if isinstance(state.get("files"), dict) else {}
        st = files.get(fname) or {}
        agent = str(st.get("agent") or "")
        sess = str(st.get("session_id") or fname)
        if not self.config.capture_allowed(agent):
            return None
        seq = state.get("seq") if isinstance(state.get("seq"), dict) else {}
        stream_key = f"{agent}/{sess}"
        chunk = int(seq.get(stream_key) or 0) + 1
        batch_id = (f"listen-{spool.safe_name(agent)}-"
                    f"{spool.safe_name(sess)}-c{chunk:04d}")
        rounds = batch
        final = True
        plan = {
            "attempt_id": f"{self.owner}-idle-{int(self.clock() * 1000)}",
            "owner": self.owner, "batch_id": batch_id, "stream_key": stream_key,
            "chunk": chunk, "fingerprint": _fingerprint(stream_key, chunk, rounds),
            "file": fname, "final": final, "rounds": rounds,
        }
        applied: list[dict] = []

        def mut(cur: dict) -> str:
            prog = cur.get("ingest_in_progress")
            if isinstance(prog, dict) and prog.get("attempt_id"):
                hb = float(prog.get("heartbeat_at") or 0)
                if self.clock() - hb <= STALE_HEARTBEAT_S:
                    return "none"           # 新鲜预约：不另起尝试
                # 心跳超时的死预约：允许接管（旧 attempt 迟到提交会因
                # attempt_id 不匹配走 stale_ignored，不会双写）
            sched = cur.get("scheduler") if isinstance(cur.get("scheduler"), dict) else {}
            if self.clock() < float(sched.get("next_ingest_at") or 0):
                return "none"                   # 全局限速同样约束尾批
            cur["ingest_in_progress"] = {
                "attempt_id": plan["attempt_id"], "owner": self.owner,
                "batch_id": plan["batch_id"], "stream_key": stream_key,
                "chunk": chunk, "fingerprint": plan["fingerprint"],
                "started_at": self.clock(), "heartbeat_at": self.clock(),
                "file": fname, "final": final,
            }
            cur["scheduler"] = {
                "next_ingest_at": self.clock() + self.config.backfill_interval_s,
                "last_attempt_at": max(float(sched.get("last_attempt_at") or 0),
                                       self.clock()),
            }
            applied.append(plan)
            return "structural"

        try:
            fileops.state_transaction(self.root, mut, clock=self.clock)
        except fileops.LockTimeout:
            return None
        return applied[0] if applied else None

    @staticmethod
    def _in_cooldown(st: dict, now: float) -> bool:
        return bool(st.get("fail_ts")) and now - st["fail_ts"] < STORE_FAIL_COOLDOWN_S

    # ================================================================ 后台线程
    def start_background(self) -> None:
        def _run() -> None:
            while not self._stop_flag.wait(self.effective_poll_interval()):
                try:
                    self.poll()
                except Exception as exc:  # noqa: BLE001 - 守护线程永不死
                    spool.log_hook_error(self.root,
                                         f"poll: {type(exc).__name__}: {exc}"[:300])

        with self._lifecycle_lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop_flag.clear()
            self._heartbeat = alive.ConsumerHeartbeat(self.root, self.memory_ready_cb)
            self._heartbeat.start()
            self._thread = threading.Thread(target=_run, name="lmem-listener", daemon=True)
            self._thread.start()

    def stop_background(self, timeout: float = 5.0) -> bool:
        with self._lifecycle_lock:
            self._stop_flag.set()
            if self._heartbeat is not None:
                self._heartbeat.stop()
                self._heartbeat = None
            thread = self._thread
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout)
            return thread is None or not thread.is_alive()

    # ================================================================ hook 元数据
    def mark_hook_installed(self, agent: str, installed_at: float) -> None:
        """安装/更新成功且健康检查通过后合并 source_meta（不改开关）。"""
        key = normalize_agent(agent)

        def mut(state: dict) -> str:
            meta = state.get("source_meta")
            if not isinstance(meta, dict):
                meta = {}
            m = meta.get(key) if isinstance(meta.get(key), dict) else {}
            m["hook_installed_at"] = float(installed_at)
            meta[key] = m
            state["source_meta"] = meta
            return "structural"

        try:
            fileops.state_transaction(self.root, mut, clock=self.clock)
        except fileops.LockTimeout as exc:
            raise RuntimeError(f"metadata_synced=false: {exc}") from exc

    def clear_hook_installed(self, agent: str) -> None:
        """卸载成功或确认已不存在后清为 null；保留 last_event/last_channel。"""
        key = normalize_agent(agent)

        def mut(state: dict) -> str:
            meta = state.get("source_meta")
            if not isinstance(meta, dict):
                return "none"
            m = meta.get(key)
            if not isinstance(m, dict) or m.get("hook_installed_at") is None:
                return "none"
            m["hook_installed_at"] = None
            return "structural"

        try:
            fileops.state_transaction(self.root, mut, clock=self.clock)
        except fileops.LockTimeout as exc:
            raise RuntimeError(f"metadata_synced=false: {exc}") from exc

    # ================================================================ UI 视图
    def _drop_counts(self) -> dict:
        try:
            from lmem.listener import hook_metrics
            self._drop_counts_cache = hook_metrics.read_drop_metrics(self.root)
        except Exception:  # noqa: BLE001
            pass
        return self._drop_counts_cache

    def status(self, history_limit: int = 20) -> dict:
        cfg, schema = ListenConfig.load_with_status(self.root / "config.json")
        self.config = cfg
        state = fileops.load_state(self.root / "state.json")
        files = state.get("files") if isinstance(state.get("files"), dict) else {}
        meta = state.get("source_meta") if isinstance(state.get("source_meta"), dict) else {}
        sessions = []
        for fname, st in files.items():
            if not isinstance(st, dict):
                continue
            agent = str(st.get("agent") or "")
            sessions.append({
                "file": fname, "agent": agent,
                "source": normalize_agent(agent),
                "session_id": st.get("session_id", ""),
                "buffered_rounds": len(st.get("rounds") or []),
                "pending_user": st.get("pending_user") is not None,
                "stored_rounds": int(st.get("stored_rounds") or 0),
                "last_event": st.get("last_event_ts", ""),
                "last_channel": st.get("last_channel", ""),
                "last_error": st.get("last_error", ""),
                "last_error_at": float(st.get("last_error_at") or 0.0),
                "fail_ts": float(st.get("fail_ts") or 0.0),
                "source_enabled": cfg.capture_allowed(agent),
            })
        sessions.sort(key=lambda s: s["last_event"], reverse=True)
        hist = [h for h in (state.get("history") or []) if isinstance(h, dict)]
        # batch_id 去重后倒序（state.history 本身已权威，这里只做视图过滤）
        seen: dict = {}
        for h in hist:
            seen[h.get("batch_id") or h.get("session_id")] = h
        history = list(seen.values())[-history_limit:][::-1]

        activity = state.get("activity") if isinstance(state.get("activity"), dict) else {}
        sched = state.get("scheduler") if isinstance(state.get("scheduler"), dict) else {}
        prog = state.get("ingest_in_progress")
        if isinstance(prog, dict) and not prog.get("attempt_id"):
            prog = None
        last_ok = max(self._local_last_ok_poll,
                      float(activity.get("last_successful_poll_at") or 0.0))
        actionable = sum(s["buffered_rounds"] for s in sessions
                         if s["source_enabled"])
        total_buffered = sum(s["buffered_rounds"] for s in sessions)
        # per-agent 聚合（§4.2：agents 行可独立显示"入库待重试"）
        per_agent: dict[str, dict] = {}
        for s in sessions:
            a = s["source"]
            agg = per_agent.setdefault(a, {"buffered_rounds": 0, "error_sessions": 0,
                                           "last_error": "", "last_error_at": 0.0,
                                           "last_event": "", "last_channel": ""})
            agg["buffered_rounds"] += s["buffered_rounds"]
            if s["last_error"]:
                agg["error_sessions"] += 1
                if s["last_error_at"] >= agg["last_error_at"]:
                    agg["last_error"] = s["last_error"]
                    agg["last_error_at"] = s["last_error_at"]
            if s["last_event"] > agg["last_event"]:
                agg["last_event"] = s["last_event"]
                agg["last_channel"] = s["last_channel"]
        for a, m in (meta or {}).items():
            agg = per_agent.setdefault(a, {"buffered_rounds": 0, "error_sessions": 0,
                                           "last_error": "", "last_error_at": 0.0,
                                           "last_event": "", "last_channel": ""})
            agg["last_event"] = agg["last_event"] or str(m.get("last_event") or "")
            agg["last_channel"] = agg["last_channel"] or str(m.get("last_channel") or "")

        backfill_active, pending_batches = self._backfill_cache
        runtime = {
            "consumer_alive": alive.is_fresh(self.root),
            # 存活门控可观测性：hook 是否在等消费者、心跳多旧（None=从未写过）
            "require_consumer_alive": bool(self.config.require_consumer_alive),
            "heartbeat_age_s": alive.age_s(self.root),
            "heartbeat_ttl_s": alive.HEARTBEAT_TTL_S,
            "memory_ready": (self.memory_ready_cb() if self.memory_ready_cb
                             else True),
            "actionable_buffered": actionable,
            "schema_status": schema,
            "last_poll_at": self._local_last_poll,
            "last_successful_poll_at": last_ok,
            "effective_poll_interval_s": self.effective_poll_interval(),
            "stall_after_s": self.stall_after_s(),
            "activity_persisted_at": float(activity.get("activity_persisted_at") or 0.0),
            "ingest_in_progress": prog,
            "last_error": self._runtime_last_error,
            "contended": self._contended,
            "contended_since": self._contended_since,
            "backfill_active": backfill_active,
            "pending_batches": pending_batches,
            "next_ingest_at": float(sched.get("next_ingest_at") or 0.0),
            "drop_counts": self._drop_counts(),
        }
        return {
            "config": self.config_brief(),
            "runtime": runtime,
            "total_buffered": total_buffered,
            "actionable_buffered": actionable,
            "sessions": sessions[:50],
            "history": history,
            "per_agent": per_agent,
            "source_meta": meta,
        }

    def history(self, limit: int = 20) -> list[dict]:
        return self.status(history_limit=limit)["history"]
