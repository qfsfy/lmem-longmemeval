"""AGENT 一键接入（autoconfig）—— 自动把记忆系统的 MCP 服务注册到常见 AGENT 客户端。

支持检测/接入：
- Claude Desktop   （Windows: %APPDATA%/Claude/claude_desktop_config.json）
- Cursor           （~/.cursor/mcp.json）
- 通用 mcp.json    （任意自定义路径，高级用法）

设计原则：
- 合并写入：保留 AGENT 配置文件里已有的其他 MCP 服务器，只增/删 lmem-memory 键；
- 写前备份：原文件复制为 *.bak-<时间戳>；
- 无所畏惧：AGENT 未安装时也能写入配置（装好即生效），并如实标注状态。
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

SERVER_KEY = "lmem-memory"


def _python_exe() -> str:
    return sys.executable.replace("\\", "/")


def _repo_dir() -> str:
    return str(Path(__file__).resolve().parents[1]).replace("\\", "/")


def server_block(llm: str | None = None, embed: str | None = None) -> dict:
    """写入 AGENT 配置的 MCP 服务器块（子进程命令 + 环境变量）。"""
    env = {}
    if llm:
        env["LMEM_LLM"] = llm
    if embed:
        env["LMEM_EMBED"] = embed
    block = {
        "command": _python_exe(),
        "args": ["-m", "lmem.mcp_server"],
        "cwd": _repo_dir(),
    }
    if env:
        block["env"] = env
    return block


# ---------------------------------------------------------------- 路径探测

def _candidate_paths(rel_windows: str, rel_posix: str) -> list[Path]:
    out = []
    appdata = os.environ.get("APPDATA")
    if appdata:
        out.append(Path(appdata) / rel_windows)
    out.append(Path.home() / "AppData" / "Roaming" / rel_windows)
    out.append(Path.home() / rel_posix)
    seen, uniq = set(), []
    for p in out:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def agent_config_candidates(agent: str) -> list[Path]:
    if agent == "claude-desktop":
        return _candidate_paths(
            os.path.join("Claude", "claude_desktop_config.json"),
            os.path.join(".config", "Claude", "claude_desktop_config.json"))
    if agent == "cursor":
        return _candidate_paths(os.path.join(".cursor", "mcp.json"),
                                os.path.join(".cursor", "mcp.json"))
    raise ValueError(f"未知 AGENT: {agent}")


AGENT_NAMES = {"claude-desktop": "Claude Desktop", "cursor": "Cursor"}


def agent_config_path(agent: str) -> Path:
    """已存在的配置文件优先；否则取第一个候选路径（即写入位置）。"""
    cands = agent_config_candidates(agent)
    for p in cands:
        if p.exists():
            return p
    return cands[0]


# ---------------------------------------------------------------- 状态/读写

def status(agent: str) -> dict:
    path = agent_config_path(agent)
    exists = path.exists()
    configured = False
    if exists:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            configured = SERVER_KEY in (data.get("mcpServers") or {})
        except (json.JSONDecodeError, OSError):
            configured = False
    return {
        "agent": agent,
        "name": AGENT_NAMES.get(agent, agent),
        "config_path": str(path),
        "config_exists": exists,
        "configured": configured,
    }


def detect_all() -> list[dict]:
    return [status(a) for a in AGENT_NAMES]


def connect(agent: str, llm: str | None = None, embed: str | None = None) -> dict:
    path = agent_config_path(agent)
    data: dict = {}
    backup = None
    if path.exists():
        backup = str(path) + ".bak-" + time.strftime("%Y%m%d-%H%M%S")
        try:
            shutil.copy2(path, backup)
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except (json.JSONDecodeError, OSError):
            data = {}
    servers = data.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}
    servers[SERVER_KEY] = server_block(llm, embed)
    data["mcpServers"] = servers
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "agent": agent, "name": AGENT_NAMES.get(agent, agent),
        "config_path": str(path), "backup": backup,
        "configured": True,
        "note": "配置已写入。请完全退出并重新打开该 AGENT 应用后生效。",
    }


def disconnect(agent: str) -> dict:
    path = agent_config_path(agent)
    if not path.exists():
        return {"agent": agent, "configured": False, "note": "配置文件不存在，无需移除。"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"agent": agent, "note": "配置文件无法解析，未做改动。"}
    removed = (data.get("mcpServers") or {}).pop(SERVER_KEY, None)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"agent": agent,
            "removed": bool(removed),
            "note": "已移除。重启该 AGENT 应用后生效。" if removed else "原本就未接入。"}


def selfcheck_text(llm: str = "mock", embed: str = "none") -> str:
    """以子进程运行 MCP 服务的自检（构造记忆系统 + 列出工具），返回可读报告。"""
    import subprocess
    env = dict(os.environ)
    env["LMEM_LLM"] = llm
    env["LMEM_EMBED"] = embed
    repo = Path(__file__).resolve().parents[1]
    try:
        r = subprocess.run(
            [sys.executable, "-m", "lmem.mcp_server", "--selfcheck"],
            capture_output=True, text=True, encoding="utf-8", timeout=120,
            cwd=str(repo), env=env)
        out = (r.stdout or "").strip()
        err = (r.stderr or "").strip()
        return (out or err or f"exit={r.returncode}") + f"\n[exit={r.returncode}]"
    except Exception as e:  # noqa: BLE001
        return f"自检失败: {e}"
