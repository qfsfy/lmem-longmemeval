# -*- coding: utf-8 -*-
"""监听根目录的唯一解析器（纯函数，全入口共用）。

优先级（§4.1 resolve_listen_root 契约）：
    explicit root → env.LMEM_LISTEN_DIR →（显式 store_path / env.LMEM_STORE /
    default_store / 内置默认库）同级的 listener/ → 内置默认 root

调用方只传原始 store_path / env / default_store，不得先执行
`env.get(...) or default_store` 之类的预选——store 的选择完全由本函数决定。
本模块不创建目录、不读 Agent 配置、不 import 调用方。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_CANDIDATE_ROOT = Path(__file__).resolve().parents[3]
_REPO_ROOT = (_CANDIDATE_ROOT if (_CANDIDATE_ROOT / "pyproject.toml").is_file()
              and (_CANDIDATE_ROOT / "src" / "lmem").is_dir() else None)


def data_root(env: dict | None = None) -> Path:
    """Writable data root: explicit override, source runs/, or user application data."""
    values = os.environ if env is None else env
    configured = values.get("LMEM_DATA_DIR", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    if _REPO_ROOT is not None:
        return _REPO_ROOT / "runs"
    if os.name == "nt":
        base = Path(values.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(values.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return (base / "lmem").expanduser().resolve()


def asset_root(env: dict | None = None) -> Path:
    """Read-only local model/tool location, independent of writable runtime state."""
    values = os.environ if env is None else env
    configured = values.get("LMEM_ASSET_ROOT", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return _REPO_ROOT if _REPO_ROOT is not None else data_root(values) / "assets"


def default_store_path(env: dict | None = None) -> Path:
    """内置默认记忆库（与 mcp_server / desktop 的缺省一致）。"""
    return data_root(env) / "interactive.sqlite3"


# Import compatibility; new callers should use the functions for environment changes.
DEFAULT_STORE = default_store_path()
DEFAULT_ROOT = DEFAULT_STORE.parent / "listener"


def resolve_listen_root(store_path: str | os.PathLike | None = None,
                        explicit: str | os.PathLike | None = None,
                        env: dict | None = None,
                        default_store: str | os.PathLike | None = None) -> Path:
    """解析监听根目录；返回绝对规范化路径，不创建任何目录。"""
    env = os.environ if env is None else (env or {})

    def _get(key: str) -> str:
        v = env.get(key)
        return v.strip() if isinstance(v, str) else ""

    # ① 显式 root（hook 安装时烘焙的 --listen-root / 调用方显式指定）
    if explicit is not None and str(explicit).strip():
        return Path(str(explicit)).expanduser().resolve()
    # ② 环境变量 root
    env_root = _get("LMEM_LISTEN_DIR")
    if env_root:
        return Path(env_root).expanduser().resolve()
    # ③ store 同级：显式 store_path → env.LMEM_STORE → default_store → 内置默认
    store = None
    if store_path is not None and str(store_path).strip():
        store = str(store_path)
    else:
        env_store = _get("LMEM_STORE")
        if env_store:
            store = env_store
        elif default_store is not None and str(default_store).strip():
            store = str(default_store)
    if store:
        return (Path(store).expanduser().resolve().parent / "listener").resolve()
    # ④ 内置默认
    return (default_store_path(env).parent / "listener").resolve()
