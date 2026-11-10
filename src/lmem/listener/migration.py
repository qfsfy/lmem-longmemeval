# -*- coding: utf-8 -*-
"""v1 → v2 配置迁移的唯一入口（§3.1 迁移所有权）。

只有桌面 State 初始化与 CLI cmd_listen 在启动消费者前调用；
hook / MCP 等轻量生产者只读且绝不迁移、绝不读取 Agent 外部配置。

同时完成 history.jsonl → state.history 的一次性兼容迁移（§3.4 第 10 点）：
以 batch_id（缺省回退 session_id）去重、最多保留最新 200 条，运行期不再
读取或追加该文件，绝不双写。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from lmem.listener import fileops
from lmem.listener.config import (BUILTIN_SOURCES, CONFIG_VERSION, SCHEMA_OK,
                                  SCHEMA_UNSUPPORTED, SCHEMA_V1, ListenConfig,
                                  CONFIG_SOURCE_NAME)


@dataclass
class MigrationResult:
    schema_status: str = SCHEMA_OK          # 迁移后的状态
    migrated: bool = False                  # 本次是否写了 v2
    notices: list[str] = field(default_factory=list)


def _history_from_jsonl(root: Path) -> list[dict]:
    p = root / "history.jsonl"
    if not p.exists():
        return []
    try:
        lines = p.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


def _merge_history(state: dict, entries: list[dict]) -> None:
    """以 batch_id 去重追加并截 200（batch_id 缺省回退 session_id）。"""
    hist = state.get("history") if isinstance(state.get("history"), list) else []
    seen = {}
    for e in hist:
        if isinstance(e, dict):
            seen[e.get("batch_id") or e.get("session_id") or id(e)] = e
    for e in entries:
        seen[e.get("batch_id") or e.get("session_id") or id(e)] = e
    # 保持插入序（dict 保序）：旧 state.history 优先，追加 jsonl 里的新条目
    state["history"] = list(seen.values())[-200:]


def migrate_listen_config(root: Path,
                          hook_status=None) -> MigrationResult:
    """迁移入口。hook_status: 可注入的 {agent: installed_bool}（测试用）；
    缺省读取 hooks_install.status()（仅桌面/CLI 允许读 Agent 配置）。
    """
    root = Path(root)
    cfg, status = ListenConfig.load_with_status(root / "config.json")
    res = MigrationResult(schema_status=status)

    if (root / CONFIG_SOURCE_NAME).exists():
        # Shared JSON owns policy migration. Do not reset a damaged document
        # or re-enable sources inferred from installed hooks.
        if status != SCHEMA_OK:
            res.notices.append("共享配置不可用：监听保持关闭，请修复共享 JSON 配置。")
        _migrate_history_only(root)
        return res

    if status == SCHEMA_OK:
        _migrate_history_only(root)
        return res

    if status == SCHEMA_UNSUPPORTED:
        res.notices.append(
            "监听配置为未知的新版本（>2）：已保持捕获关闭，请升级 LMem 后再使用；"
            "未修改该文件。")
        _migrate_history_only(root)
        return res

    # v1 / corrupt / 缺失 → 生成 v2
    if status == "corrupt":
        # 疑似损坏先留备份再重置（含"暂时不可读被误判损坏"的情形——绝不丢用户配置）
        try:
            import shutil
            src = root / "config.json"
            if src.exists():
                shutil.copy2(src, str(src) + ".corrupt-" +
                             time.strftime("%Y%m%d-%H%M%S"))
                res.notices.append("已把疑似损坏的旧配置备份为 *.corrupt-<时间戳> 后重置。")
            else:
                res.notices.append("监听配置不可读（可能被占用）：本次按损坏处理并重置。")
        except OSError:
            pass
        cfg = ListenConfig()
    # v1：保留全局 enabled 与数值设置；来源全新初始化
    if cfg.enabled:
        res.notices.append("已保留旧版总开关（开启），请在监听页确认允许的 Agent 来源。")
    installed: dict[str, bool] = {}
    if hook_status is not None:
        installed = {a: bool(v) for a, v in hook_status.items()}
    else:
        try:
            from lmem.listener import hooks_install
            for a in hooks_install.supported_agents():
                st = hooks_install.status(a, root)
                installed[a] = bool(st.get("present"))
        except Exception:  # noqa: BLE001 - 探测失败不阻塞迁移
            installed = {}
    for a, present in installed.items():
        if present and a in BUILTIN_SOURCES:
            cfg.set_source(a, True)
    cfg.schema_status = SCHEMA_OK
    # policy.lock 内原子提交（迁移者持有 policy.lock 是唯一写者窗口）
    latest_status = None
    with fileops.file_lock(root / "policy.lock", timeout_s=5.0):
        latest, latest_status = ListenConfig.load_with_status(root / "config.json")
        if latest_status == SCHEMA_OK:
            cfg = latest          # 并发迁移：以已完成的 v2 为准（幂等）
            res.migrated = False
        elif latest_status == SCHEMA_UNSUPPORTED:
            res.schema_status = SCHEMA_UNSUPPORTED
            res.notices.append("检测到未知新版本配置，放弃迁移。")
            _migrate_history_only(root)
            return res
        else:
            cfg.save(root / "config.json")
            res.migrated = True
            res.schema_status = SCHEMA_OK
    if res.schema_status != SCHEMA_OK and latest_status == SCHEMA_OK:
        res.schema_status = SCHEMA_OK
    if installed:
        picked = [a for a in BUILTIN_SOURCES if installed.get(a)]
        if picked:
            res.notices.append(
                "检测到已安装 hook 的来源并已选中：" + "、".join(picked) +
                "；其余来源（含 MCP/REST 的 custom）默认未选中。")
    _migrate_history_only(root)
    return res


def _migrate_history_only(root: Path) -> None:
    """history.jsonl → state.history 一次性迁移（去重截 200，运行期不双写）。"""
    entries = _history_from_jsonl(root)
    if not entries:
        return

    def mut(state: dict) -> str:
        hist = state.get("history") if isinstance(state.get("history"), list) else []
        known = {e.get("batch_id") or e.get("session_id")
                 for e in hist if isinstance(e, dict)}
        has_fresh = any((e.get("batch_id") or e.get("session_id")) not in known
                        for e in entries)
        if not has_fresh:
            return "none"
        _merge_history(state, entries)
        return "structural"

    try:
        fileops.state_transaction(root, mut)
    except fileops.LockTimeout:
        return   # 下次启动再迁
