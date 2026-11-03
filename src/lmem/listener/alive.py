# -*- coding: utf-8 -*-
"""消费者存活心跳 —— hook 捕获门控（唯一判据）。

语义：只有当监听消费者确实在运行时（桌面版后台线程 / `lmem listen` 守护），
hook 才把事件落进 inbox。消费者不在，捕获没有意义（无人消费），且会在下次
启动时形成积压与"写入风暴"——本模块把这段语义收敛成一次 stat。

实现约定：
- `poll()` 每轮 touch（3s 间隔，一次 stat 级开销）；`start_background()` 启动
  即 touch，捕获无需等待首个轮询周期；
- 优雅退出删除心跳文件（桌面 stop_background / CLI Ctrl+C）→ 立即停止捕获；
- 崩溃、断电、被强杀残留的心跳靠 TTL 兜底（HEARTBEAT_TTL_S）→ 最多 20 秒残余；
- 任何异常（文件缺失、mtime 不可读、时钟回拨）一律按"不新鲜"处理
  （fail-closed）：宁可不捕获，也不制造积压与启动风暴。
"""

from __future__ import annotations

import os
import time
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
    try:
        st = os.stat(heartbeat_path(root))
    except (FileNotFoundError, OSError):
        return False
    cur = time.time() if now is None else float(now)
    age = cur - st.st_mtime
    if age < 0:                      # 时钟回拨/文件被设到未来：按不可信处理
        return False
    return age <= float(ttl)


def age_s(root: Path | str, now: float | None = None) -> float | None:
    """心跳年龄（秒），供状态页/诊断展示；缺失返回 None。"""
    try:
        st = os.stat(heartbeat_path(root))
    except (FileNotFoundError, OSError):
        return None
    cur = time.time() if now is None else float(now)
    return cur - st.st_mtime
