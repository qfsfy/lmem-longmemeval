# -*- coding: utf-8 -*-
"""跨进程锁与 JSON 原子读写（listener 全部持久化的唯一出入口）。

- 原子写：同目录临时文件 + os.replace；Windows 上目标被不共享删除的读者
  短暂占用时按 25/50/100/200/400ms 退避重试（仅 PermissionError /
  winerror 5/32/33），其他错误立即失败（§3.4 第 11 点）。
- 跨进程文件锁：lock 文件首字节 msvcrt/fcntl 独占；「非阻塞尝试 + 单调时钟
  deadline 内短退避」，超时抛 LockTimeout，绝不无限等待或绕锁写入。
- state_transaction：所有 state.json 写入的唯一事务入口（§3.4 第 1 点）。
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path
from typing import Callable

_MS = 0.001
_WIN_RETRY_DELAYS = (0.025, 0.05, 0.1, 0.2, 0.4)   # Windows 共享冲突退避


def _is_share_violation(exc: OSError) -> bool:
    if isinstance(exc, PermissionError):
        return True
    return getattr(exc, "winerror", None) in (5, 32, 33)


def _sleep_backoff() -> Callable[[], float]:
    it = iter(_WIN_RETRY_DELAYS)

    def next_delay() -> float:
        try:
            return next(it)
        except StopIteration:
            return -1.0
    return next_delay


def atomic_write_json(path: Path, data: dict, indent: int | None = None) -> None:
    """JSON 原子替换写：临时文件 + os.replace + Windows 共享冲突短退避。

    项目内所有 JSON 配置/状态落盘的唯一原子写实现（indent 供用户可读配置）。
    """
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=indent))


def atomic_write_text(path: Path, payload: str) -> None:
    """Replace a complete configuration, retaining file permissions across edits."""
    atomic_write_bytes(path, payload.replace("\n", os.linesep).encode("utf-8"))


def atomic_write_bytes(path: Path, payload: bytes, *, retry: bool = True) -> None:
    """Atomically preserve raw byte ranges, including an unfinished spool line."""
    import stat
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}-{time.monotonic_ns()}")
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        mode = 0o600
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
        with os.fdopen(fd, "wb") as fh:
            if os.name != "nt":
                os.fchmod(fh.fileno(), mode)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        delay = _sleep_backoff()
        while True:
            try:
                os.replace(tmp, path)
                return
            except OSError as exc:
                if not retry or not _is_share_violation(exc):
                    raise
                d = delay()
                if d < 0:
                    raise
                time.sleep(d)
    finally:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()


def read_json_with_retry(path: Path, attempts: int = 6) -> dict | None:
    """锁-free 读取（hook 预检 / GET status）：共享冲突短退避。

    返回值语义：None = 文件不存在 / 确定损坏（调用方按缺失或关闭处理）；
    LockTimeout = 共享冲突重试耗尽（文件暂时不可读，≠不存在≠损坏——
    调用方按"暂不可读"失败关闭或稍后重试，不得据此做破坏性重置）。
    """
    path = Path(path)
    delay = _sleep_backoff()
    err: OSError | None = None
    for _ in range(attempts):
        try:
            text = path.read_text(encoding="utf-8")
            return json.loads(text)
        except FileNotFoundError:
            return None
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None
        except OSError as exc:
            if not _is_share_violation(exc):
                return None
            err = exc
            d = delay()
            if d < 0:
                break
            time.sleep(d)
    if err is not None:
        raise LockTimeout(
            f"read retry exhausted: {path.name} (share violation)") from err
    return None


# ---------------------------------------------------------------- 文件锁
class LockTimeout(RuntimeError):
    """锁等待超时：调用方按可重试/丢弃处理，绝不绕锁写入。"""


if os.name == "nt":                                   # Windows: LockFileEx
    # 不用 msvcrt.locking：Python 3.14/新 CRT 下解锁报 EDEADLK 且锁跨 close
    # 泄漏（本机实测），LockFileEx 是 portalocker 等成熟实现采用的原语。
    import ctypes
    import msvcrt as _msvcrt
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _LOCKFILE_FAIL_IMMEDIATELY = 0x00000001
    _LOCKFILE_EXCLUSIVE_LOCK = 0x00000002

    class _OVERLAPPED(ctypes.Structure):
        _fields_ = [("Internal", ctypes.c_size_t),
                    ("InternalHigh", ctypes.c_size_t),
                    ("Offset", wintypes.DWORD),
                    ("OffsetHigh", wintypes.DWORD),
                    ("hEvent", wintypes.HANDLE)]

    def _lock_range(fh) -> bool:
        h = _msvcrt.get_osfhandle(fh.fileno())
        ol = _OVERLAPPED()
        res = _kernel32.LockFileEx(
            h, _LOCKFILE_EXCLUSIVE_LOCK | _LOCKFILE_FAIL_IMMEDIATELY,
            0, 1, 0, ctypes.byref(ol))
        return bool(res)

    def _try_lock(fh) -> bool:
        try:
            return _lock_range(fh)
        except OSError:
            return False

    def _unlock(fh) -> None:
        try:
            h = _msvcrt.get_osfhandle(fh.fileno())
            ol = _OVERLAPPED()
            _kernel32.UnlockFileEx(h, 0, 1, 0, ctypes.byref(ol))
        except OSError:
            pass
else:                                                 # POSIX: fcntl
    import fcntl

    def _try_lock(fh) -> bool:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False

    def _unlock(fh) -> None:
        with contextlib.suppress(OSError):
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


@contextlib.contextmanager
def file_lock(path: Path, timeout_s: float,
              backoff_schedule=(0.01, 0.02, 0.04, 0.08, 0.1, 0.15, 0.2, 0.3)):
    """跨进程独占锁：非阻塞尝试 + deadline 内短退避；超时抛 LockTimeout。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+b")
    deadline = time.monotonic() + max(0.0, timeout_s)
    it = iter(backoff_schedule)

    def next_delay() -> float:
        try:
            return next(it)
        except StopIteration:
            return 0.1
    while True:
        if _try_lock(fh):
            break
        if time.monotonic() >= deadline:
            fh.close()
            raise LockTimeout(f"lock timeout: {path.name} ({timeout_s}s)")
        time.sleep(next_delay())
    try:
        yield fh
    finally:
        _unlock(fh)
        fh.close()


# ---------------------------------------------------------------- state 事务
class StateUnavailable(LockTimeout):
    """state.json 存在但不可读/损坏（读重试耗尽或 JSON 非法）。

    继承 LockTimeout：所有 `except LockTimeout` 的调用方自动把它当作
    "事务未执行、不得覆盖旧 state"处理——绝不允许从空骨架覆写掉
    seq/history/预约（seq 回卷 → 同 sid 重复入库并触发删旧卡）。"""


def load_state(path: Path) -> dict:
    """读 state.json（重试退避）；仅用于**只读**视图（status/快照/候选扫描）：
    损坏/缺失/暂不可读返回空骨架。写路径必须走 state_transaction（严格读）。"""
    try:
        data = read_json_with_retry(path)
    except LockTimeout:
        return {}
    if not isinstance(data, dict):
        data = {}
    return data


def _load_state_strict(path: Path) -> dict:
    """事务内严格读：只有"文件不存在"才允许空骨架；存在但损坏/不可读/
    非 dict 一律抛 StateUnavailable（拒绝以空骨架覆写真实进度）。"""
    try:
        data = read_json_with_retry(path)
    except LockTimeout as exc:
        raise StateUnavailable(f"state.json 暂不可读: {Path(path).name}") from exc
    if data is None:
        if Path(path).exists():
            raise StateUnavailable(f"state.json 损坏或不可解析: {Path(path).name}")
        return {}                      # 全新 root：空骨架合法
    if not isinstance(data, dict):
        raise StateUnavailable(f"state.json 顶层不是对象: {Path(path).name}")
    return data


def state_transaction(root: Path, mutator: Callable[[dict], str],
                      timeout_s: float = 5.0,
                      activity_throttle_s: float = 15.0,
                      clock: Callable[[], float] = time.time) -> dict:
    """state.json 唯一写入口（§3.4 第 1 点）。

    在 poll.lock 短临界区内：严格重读最新 state（缺失=空骨架；损坏/不可读
    抛 StateUnavailable——宁可事务失败也不从空骨架覆写 seq/history/预约）
    → 内存合并 mutator → 按 dirty 类型写回并释放。mutator(state) 返回：
      "structural" —— 立即落盘
      "activity"   —— 仅距上次实际落盘 ≥ activity_throttle_s 时落盘
      "none"       —— 不写
    返回事务内最新 state 快照。锁/读失败抛 LockTimeout（含 StateUnavailable），
    调用方不得覆盖旧 state。
    """
    root = Path(root)
    with file_lock(root / "poll.lock", timeout_s=timeout_s):
        state = _load_state_strict(root / "state.json")
        dirty = mutator(state)
        if dirty == "none":
            return state
        now = clock()
        act = state.get("activity") if isinstance(state.get("activity"), dict) else {}
        if dirty == "activity":
            if now - float(act.get("activity_persisted_at") or 0.0) < activity_throttle_s:
                return state
        state["version"] = 2
        # 活性字段保持 mutator 留下的值；只补持久化时刻
        act.setdefault("last_successful_poll_at", 0.0)
        act["activity_persisted_at"] = now
        state["activity"] = act
        atomic_write_json(root / "state.json", state)
        return state
