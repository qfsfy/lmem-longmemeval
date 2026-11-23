# -*- coding: utf-8 -*-
"""Independent consumer heartbeats for the optional online-only capture policy."""

from __future__ import annotations

import os
import atexit
import threading
import time
from uuid import uuid4
from pathlib import Path

HEARTBEAT_NAME = "consumer.alive"
# 消费者轮询 3s；TTL 容忍约 6 个周期——覆盖慢盘/GC 抖动，又把崩溃残余限制在 20s。
HEARTBEAT_TTL_S = 20.0


def heartbeat_path(root: Path | str) -> Path:
    return Path(root) / HEARTBEAT_NAME


def touch(root: Path | str, now: float | None = None) -> bool:
    """刷新心跳；失败静默返回 False（消费者绝不能因心跳失败而中断）。

    用 mtime 作时间源：无内容、无解析、无锁——hook 侧同样只 stat。
    """
    try:
        p = heartbeat_path(root)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch(exist_ok=True)
        return True
    except Exception:  # noqa: BLE001 - 心跳失败不影响消费主链路
        return False


def clear(root: Path | str) -> bool:
    """优雅退出：删除心跳，捕获立即停止。失败静默（TTL 会兜底）。"""
    try:
        heartbeat_path(root).unlink(missing_ok=True)
        return True
    except Exception:  # noqa: BLE001
        return False


def is_fresh(root: Path | str, now: float | None = None,
             ttl: float = HEARTBEAT_TTL_S) -> bool:
    """消费者是否在线：心跳存在且 mtime 在 TTL 内。任何异常 → False。"""
    age = age_s(root, now=now)
    return age is not None and 0 <= age <= ttl


def age_s(root: Path | str, now: float | None = None) -> float | None:
    """心跳年龄（秒），供状态页/诊断展示；缺失返回 None。"""
    cur = time.time() if now is None else float(now)
    ages = []
    for path in (heartbeat_path(root), *(Path(root) / "consumers").glob("*.alive")):
        try:
            age = cur - path.stat().st_mtime
        except OSError:
            continue
        if age >= 0:
            ages.append(age)
    return min(ages, default=None)


class ConsumerHeartbeat:
    """Each running consumer owns its marker and refreshes it during slow ingests."""

    def __init__(self, root: Path, ready=None):
        self.path = root / "consumers" / f"{os.getpid()}-{uuid4().hex}.alive"
        self.ready = ready
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="lmem-listener-heartbeat", daemon=True)

    def _refresh(self) -> None:
        try:
            if self.ready is not None and not self.ready():
                self.path.unlink(missing_ok=True)
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.touch()
        except OSError:
            pass

    def _run(self) -> None:
        while not self._stop.wait(HEARTBEAT_TTL_S / 4):
            self._refresh()

    def start(self) -> None:
        self._refresh()
        self._thread.start()
        atexit.register(self._remove)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()
        atexit.unregister(self._remove)
        self._remove()

    def _remove(self) -> None:
        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            pass
