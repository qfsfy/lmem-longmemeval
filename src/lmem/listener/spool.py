# -*- coding: utf-8 -*-
"""事件 spool —— 主动监听的生产者/消费者唯一契约（v2）。

目录布局（<listen_root>/）：
    inbox/<agent>__<session>.jsonl   每个被监听的 agent 会话一个文件，逐行 JSON
    archive/<filename>.<timestamp>   收尾回执（行数，无事件正文）
    hook.log                          生产者侧错误日志（追加，自旋截断）
    hook_metrics.json                 丢弃计数（见 hook_metrics.py，跨进程持久）
    policy.lock                       配置写入与事件追加共用的线性化锁

事件行格式（一行一个 JSON 对象；v2 新增 channel 字段用于审计）：
    {"ts": "...", "agent": "zcode", "channel": "hook", "session_id": "abc",
     "event": "user_prompt" | "stop" | "turn",
     "prompt"?: "...", "role"?: "user|assistant", "content"?: "...",
     "transcript_path"?: "..."}

v2 关键语义：
- append_event_result 在 policy.lock 内重新读盘上配置、复查 capture_allowed
  后才检查容量并追加——「关闭写入返回后，后续追加不得成功」可线性化；
- 关闭/未选来源时拒绝且不创建 inbox 文件；
- read_events 只把「以换行结束的完整行」计为 consumed，半行停在原偏移。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from lmem.listener import fileops

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")

# 追加结果原因（§4.1 append_event_result 契约）
R_ACCEPTED = "accepted"
R_DISABLED = "disabled"
R_SOURCE_DISABLED = "source_disabled"
R_CONFIG_UNSUPPORTED = "config_unsupported"
R_LOCK_TIMEOUT = "lock_timeout"
R_SESSION_CAPACITY = "session_capacity"
R_INBOX_CAPACITY = "inbox_capacity"
R_IO_ERROR = "io_error"

HOOK_BUDGET_S = 0.25       # hook 生产者的 policy.lock 等待预算
CHANNEL_BUDGET_S = 2.0     # MCP / REST 生产者


@dataclass
class AppendResult:
    accepted: bool
    reason: str
    bytes: int = 0   # 实际写入 JSONL（含换行）的 UTF-8 字节数；拒绝为 0（§5.1）

    def __bool__(self) -> bool:   # 便于 `if result:`
        return self.accepted


def safe_name(s: str, fallback: str = "unknown") -> str:
    """会话/agent 名 → 文件名安全片段。"""
    s = _SAFE_NAME.sub("-", (s or "").strip()).strip("-.")
    return (s[:64] or fallback)


def now_ts() -> str:
    return datetime.now().isoformat(timespec="seconds")


def session_file(inbox: Path, agent: str, session_id: str) -> Path:
    return inbox / f"{safe_name(agent)}__{safe_name(session_id)}.jsonl"


def _dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.glob("*.jsonl") if f.is_file())


def infer_channel(event: dict) -> str:
    ch = str(event.get("channel") or "").strip().lower()
    return ch or "hook"


def append_event_result(root: Path, event: dict,
                        wait_budget_s: float = CHANNEL_BUDGET_S, *,
                        from_hook: bool = False) -> AppendResult:
    """生产者唯一追加入口：policy.lock 内重读配置、复查授权、容量检查、追加。

    任何失败都不抛出（生产者绝不能因监听阻塞/报错 Agent 侧）；
    锁等待有界（hook 250ms / MCP+REST 2s），超时返回 lock_timeout。

    §5.2 契约：锁内只计算 result（含精确 bytes），任何分支都不在锁内写
    hook.log、不在锁内 return；成功 info 日志在锁释放之后 best-effort 写出，
    日志失败不改变 accepted/bytes。
    """
    from lmem.listener.config import ListenConfig, SCHEMA_OK, shared_document_lock
    from lmem.listener import alive
    root = Path(root)
    agent = str(event.get("agent") or "")
    result = AppendResult(False, R_IO_ERROR)
    log_meta: dict = {}   # 锁内采集、锁外写日志所需的最小元数据
    lock_started = time.monotonic()
    try:
        try:
            with fileops.file_lock(root / "policy.lock", timeout_s=wait_budget_s), \
                    shared_document_lock(root / "config.json", timeout_s=max(
                        0.0, wait_budget_s - (time.monotonic() - lock_started))):
                # 锁内重读盘上配置（关闭与追加的线性化语义）
                cfg, status = ListenConfig.load_with_status(root / "config.json")
                if status != SCHEMA_OK:
                    # v1 / 未知版本 / 损坏 / 暂不可读：一律按"配置不可用"拒绝
                    # （§4.2：v1 与未知版本同样返回 config_unsupported→REST 409），
                    # 不细分为 source_disabled 误导调用方去开来源开关。
                    result = AppendResult(False, R_CONFIG_UNSUPPORTED)
                elif not cfg.enabled:
                    result = AppendResult(False, R_DISABLED)
                elif not cfg.capture_allowed(agent):
                    result = AppendResult(False, R_SOURCE_DISABLED)
                elif from_hook and cfg.require_consumer_alive and not alive.is_fresh(root):
                    result = AppendResult(False, "service_down")
                else:
                    inbox = root / "inbox"
                    f = session_file(inbox, agent,
                                     str(event.get("session_id") or ""))
                    ev = dict(event)
                    ev.setdefault("ts", now_ts())
                    ev.setdefault("transcript_read", "not_applicable")
                    ev["channel"] = infer_channel(ev)
                    line = json.dumps(ev, ensure_ascii=False)
                    n_bytes = len((line + "\n").encode("utf-8"))
                    current_bytes = f.stat().st_size if f.exists() else 0
                    if current_bytes + n_bytes > cfg.max_session_bytes:
                        result = AppendResult(False, R_SESSION_CAPACITY)
                    elif _dir_bytes(inbox) + n_bytes > cfg.max_inbox_bytes:
                        result = AppendResult(False, R_INBOX_CAPACITY)
                    else:
                        inbox.mkdir(parents=True, exist_ok=True)
                        # newline="\n"：禁用 Windows 文本模式的 CRLF 转换——
                        # 写入字节必须与 result.bytes 精确一致（§5.1）
                        with open(f, "a", encoding="utf-8", newline="\n") as fh:
                            fh.write(line + "\n")
                        n_bytes = len((line + "\n").encode("utf-8"))
                        result = AppendResult(True, R_ACCEPTED, bytes=n_bytes)
                        log_meta = {"agent": agent,
                                    "event": str(ev.get("event") or ""),
                                    "transcript_read":
                                        str(ev.get("transcript_read") or "")}
        except fileops.LockTimeout:
            result = AppendResult(False, R_LOCK_TIMEOUT)
    except Exception as exc:  # noqa: BLE001 - 生产侧绝不抛错
        log_hook_error(root, f"append_event: {type(exc).__name__}: {exc}"[:300])
        result = AppendResult(False, R_IO_ERROR)

    # 锁外成功日志（§5.2/§5.3）：状态串只用规范值；不含 detail/路径/正文；
    # best-effort——日志失败绝不改变 result（也不抛给生产者）
    if result.accepted:
        try:
            log_hook_info(root, (
                f"agent={log_meta.get('agent', agent)} "
                f"event={log_meta.get('event', '')} bytes={result.bytes} "
                f"transcript={log_meta.get('transcript_read', 'not_applicable')}"))
        except Exception:  # noqa: BLE001
            pass
    return result


def read_events(path: Path, offset: int, *, limit: int | None = None,
                track_lines: bool = False) -> tuple[list[dict], int]:
    """从第 offset 行（0 起）读事件，返回 (事件列表, 新完整行数)。

    只有以换行结束的完整行才计入 consumed；生产者尚未写完的半行尾部停在
    原偏移，下轮重读。带换行但 JSON 损坏的记录跳过（不反复卡死队列）。
    """
    if not path.exists():
        return [], 0
    events: list[dict] = []
    n = 0
    try:
        with open(path, encoding="utf-8", errors="replace", newline="\n") as fh:
            for i, line in enumerate(fh):
                if i < offset:
                    continue
                if (limit is not None and n >= limit) or not line.endswith("\n"):
                    break           # 半行：本行及之后都不消费
                n += 1
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(ev, dict):
                    if track_lines:
                        # Physical, one-based positions include blank and malformed
                        # lines. Never trust a position supplied by the producer.
                        ev["_spool_line"] = i + 1
                    events.append(ev)
    except OSError:
        return events, n
    return events, n


def count_complete_lines(path: Path) -> int:
    """文件中完整（以换行结尾）行的总数——用于检测归档后重建的文件。"""
    if not path.exists():
        return 0
    n = 0
    try:
        with open(path, encoding="utf-8", errors="replace", newline="\n") as fh:
            for line in fh:
                if line.endswith("\n"):
                    n += 1
    except OSError:
        pass
    return n


def redact_prefix(path: Path, through: int, keep: int = 0) -> None:
    """Replace delivered records by empty lines while holding policy.lock.

    Keep consumed offsets valid for other consumers (including older versions).
    Copy the tail byte-for-byte, even if the final UTF-8 character is incomplete.
    Windows readers may briefly prevent a replace. Retry on the next poll rather
    than hold the producer lock through a long backoff.
    """
    if not 0 <= keep < through or path.is_symlink():
        return
    with path.open("rb") as stream:
        legacy = b"".join(stream.readline() for _ in range(keep))
        for _ in range(through - keep):
            if not stream.readline().endswith(b"\n"):
                return
        tail = stream.read()
    fileops.atomic_write_bytes(path, legacy + b"\n" * (through - keep) + tail, retry=False)


def _append_log(root: Path, level: str, message: str) -> None:
    """hook.log 追加：超过 256KB 截断重来（自旋，不无限增长）。
    自旋不清零 hook_metrics.json 的持久计数。调用方负责捕获异常。
    level 为空时保持旧格式 `[ts] message`；非空时 `[ts] <level> message`。"""
    log = root / "hook.log"
    if log.exists() and log.stat().st_size > 256 * 1024:
        log.unlink()
    log.parent.mkdir(parents=True, exist_ok=True)
    prefix = f"{level} " if level else ""
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(f"[{now_ts()}] {prefix}{message}\n")


def log_hook_error(root: Path, message: str) -> None:
    """错误日志（保持原格式：`[ts] message`，兼容既有解析/测试）。"""
    try:
        _append_log(Path(root), "", message)
    except Exception:  # noqa: BLE001
        pass


def log_hook_info(root: Path, message: str) -> None:
    """成功路径 info 日志（§5.3）：ts/agent/event/bytes/transcript 规范状态串。
    best-effort：失败不影响 append 结果。"""
    try:
        _append_log(Path(root), "info", message)
    except Exception:  # noqa: BLE001
        pass


def archive_file(root: Path, path: Path) -> bool:
    """会话完结后仅保留一张元数据回执。旧归档不读不改。

    调用者持有 policy.lock 且已核对全部行均完成。进度提交前始终保留原行数，
    由调用者在提交后移除占位文件。半行必须留给下次折叠。
    """
    import shutil
    import tempfile
    try:
        if path.parent != Path(root) / "inbox" or path.is_symlink():
            return False
        data = path.read_bytes()
        if data and not data.endswith(b"\n"):
            return False
        lines = data.count(b"\n")
        dst = Path(root) / "archive"
        dst.mkdir(parents=True, exist_ok=True)
        stem = f"{path.name}.{time.strftime('%Y%m%d-%H%M%S')}"
        target = dst / stem
        n = 0
        while target.exists() and n < 99:   # 同秒多次归档：追加序号防覆盖
            n += 1
            target = dst / f"{stem}-{n}"
        if target.exists():
            return False
        if data != b"\n" * lines:
            fileops.atomic_write_bytes(path, b"\n" * lines, retry=False)
        receipt = tempfile.NamedTemporaryFile(dir=dst, mode="w", encoding="ascii", delete=False)
        try:
            with receipt:
                json.dump({"version": 1, "events": lines}, receipt)
            shutil.move(receipt.name, str(target))
        finally:
            Path(receipt.name).unlink(missing_ok=True)
        return True
    except OSError:
        return False
