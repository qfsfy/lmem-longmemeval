# -*- coding: utf-8 -*-
"""Hook 丢弃计数与限频日志（§3.5）。

短命 hook 进程的 suppressed 计数持久化在 <listen_root>/hook_metrics.json，
使用独立 hook-metrics.lock（非阻塞短重试，最多约 100ms）串行多进程写入。
桌面通过 read_drop_metrics() 直接读取 JSON——不解析 hook.log 反推计数。
"""

from __future__ import annotations

import time
from pathlib import Path

from lmem.listener import fileops
from lmem.listener.spool import log_hook_error, now_ts

LOG_WINDOW_S = 60.0            # 同一 bucket 两条日志的最小间隔
_METRICS_LOCK_BUDGET = 0.1     # 独立短锁：非阻塞尝试 + 100ms 预算


def _metrics_path(root: Path) -> Path:
    return Path(root) / "hook_metrics.json"


def _bucket_key(agent: str, reason: str) -> str:
    from lmem.listener.config import normalize_agent
    return f"{normalize_agent(agent)}|{reason}"


def read_drop_metrics(root: Path) -> dict:
    """读取持久化计数（桌面 runtime.drop_counts 数据源）。失败返回空 dict。"""
    data = fileops.read_json_with_retry(_metrics_path(root))
    if not isinstance(data, dict) or not isinstance(data.get("buckets"), dict):
        return {}
    out = {}
    for k, v in data["buckets"].items():
        if isinstance(v, dict):
            out[k] = {"total": int(v.get("total") or 0),
                      "since_log": int(v.get("since_log") or 0),
                      "last_log_at": float(v.get("last_log_at") or 0.0)}
    return out


def record_drop(root: Path, agent: str, reason: str,
                clock=time.time) -> None:
    """记一次丢弃：锁内 total+1 / since_log+1；到日志窗口先写日志、后存计数。

    metrics 获取锁/写盘失败只 best-effort 写无正文错误，绝不影响 hook exit 0。
    """
    root = Path(root)
    key = _bucket_key(agent, reason)
    now = clock()
    try:
        with fileops.file_lock(root / "hook-metrics.lock",
                               timeout_s=_METRICS_LOCK_BUDGET,
                               backoff_schedule=(0.005, 0.01, 0.02, 0.03, 0.05)):
            data = fileops.read_json_with_retry(_metrics_path(root)) or {}
            buckets = data.get("buckets") if isinstance(data.get("buckets"), dict) else {}
            b = buckets.get(key) if isinstance(buckets.get(key), dict) else {}
            total = int(b.get("total") or 0) + 1
            since_log = int(b.get("since_log") or 0) + 1
            last_log_at = float(b.get("last_log_at") or 0.0)
            do_log = last_log_at == 0.0 or (now - last_log_at) >= LOG_WINDOW_S
            if do_log:
                # 先日志（at-least-once：日志后崩溃允许重复一条，绝不静默漏记）
                log_hook_error(root, (
                    f"suppressed agent={key.split('|')[0]} reason={reason} "
                    f"count={since_log - 1} total={total} at={now_ts()}")[:300])
                since_log = 0
                last_log_at = now
            buckets[key] = {"total": total, "since_log": since_log,
                            "last_log_at": last_log_at, "updated_at": now}
            fileops.atomic_write_json(_metrics_path(root),
                                      {"version": 1, "buckets": buckets})
    except fileops.LockTimeout:
        try:
            log_hook_error(root, f"hook_metrics lock_timeout agent={agent} "
                                 f"reason={reason} (count not persisted)")
        except Exception:  # noqa: BLE001
            pass
    except Exception as exc:  # noqa: BLE001 - best-effort，不影响生产者
        try:
            log_hook_error(root, f"hook_metrics error: {type(exc).__name__}")
        except Exception:  # noqa: BLE001
            pass
