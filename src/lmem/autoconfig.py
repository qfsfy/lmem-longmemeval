# -*- coding: utf-8 -*-
"""AGENT 一键接入（autoconfig）—— 自动把记忆系统的 MCP 服务注册到常见 AGENT 客户端。

支持检测和接入以下客户端。表中列出 Windows 路径；macOS 上 Claude Desktop 使用
`~/Library/Application Support/Claude`，Linux 使用 XDG 配置目录。

| Agent          | 配置文件（Windows）                       | 结构                          |
|----------------|-------------------------------------------|-------------------------------|
| Claude Desktop | %APPDATA%\\Claude\\claude_desktop_config.json | 顶层 mcpServers            |
| Claude Code    | %USERPROFILE%\\.claude.json               | 顶层 mcpServers（混有运行状态，读-合并-写） |
| Cursor         | %USERPROFILE%\\.cursor\\mcp.json          | 顶层 mcpServers               |
| Trae           | %USERPROFILE%\\.trae\\mcp.json（国际版）    | 顶层 mcpServers               |
|                | %USERPROFILE%\\.trae-cn\\mcp.json（国内版） |                              |
| Codex CLI      | %USERPROFILE%\\.codex\\config.toml        | TOML [mcp_servers.<name>]    |
| OpenCode       | %USERPROFILE%\\.config\\opencode\\opencode.json | "mcp" + type:local + command 数组 + environment |
| ZCode          | %USERPROFILE%\\.zcode\\cli\\config.json   | mcp.servers.<name>（两层嵌套）|
| 任意自定义路径  | 用户指定的任意 mcp.json                    | 顶层 mcpServers               |

设计原则：
- 合并写入：只增/删 lmem-memory 一个键，保留配置文件里的其他内容（含注释以外的 TOML 段）；
- 写前备份：原文件复制为 *.bak-<时间戳>；
- 拒绝破坏：目标文件存在但无法解析时报错退出，绝不整体覆盖；
- 未安装也能写：AGENT 未安装时照样写入（装好即生效），状态如实标注。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

SERVER_KEY = "lmem-memory"

# 桌面版和命令行共用的展示顺序。
AGENT_ORDER = ["claude-code", "claude-desktop", "codex", "cursor", "opencode", "trae", "zcode"]

AGENT_NAMES = {  # 向后兼容：agent -> 英文名
    "claude-desktop": "Claude Desktop",
    "claude-code": "Claude Code",
    "cursor": "Cursor",
    "trae": "Trae",
    "codex": "Codex CLI",
    "opencode": "OpenCode",
    "zcode": "ZCode",
}

AGENT_CN = {
    "claude-desktop": "Claude 桌面版",
    "claude-code": "Claude Code",
    "cursor": "Cursor",
    "trae": "Trae（国际版/国内版自动探测）",
    "codex": "Codex CLI",
    "opencode": "OpenCode",
    "zcode": "ZCode（智谱）",
}

# 每个 agent 的 MCP 块结构差异
KIND_MCP = "mcp"          # 标准 mcpServers（claude-desktop / claude-code / cursor / trae）
KIND_CODEX = "codex"      # TOML [mcp_servers.<name>]
KIND_OPENCODE = "opencode"# "mcp" + type:local + command 数组 + environment
KIND_ZCODE = "zcode"      # mcp.servers.<name> 两层嵌套

_KINDS = {
    "claude-desktop": KIND_MCP,
    "claude-code": KIND_MCP,
    "cursor": KIND_MCP,
    "trae": KIND_MCP,
    "codex": KIND_CODEX,
    "opencode": KIND_OPENCODE,
    "zcode": KIND_ZCODE,
}


def _python_exe() -> str:
    return Path(sys.executable).as_posix()


def _home() -> Path:
    return Path.home()


def _appdata() -> Path | None:
    ad = os.environ.get("APPDATA")
    return Path(ad) if ad else None


# ---------------------------------------------------------------- 服务器块
def _listen_env(agent: str, runtime_env: dict | None = None) -> dict[str, str]:
    """MCP 环境里的监听身份与根目录：LMEM_AGENT（归组标签）+
    解析后的绝对 LMEM_LISTEN_DIR（防 Agent 启动 cwd 不同分库）。"""
    from lmem.listener.paths import resolve_listen_root
    values = dict(os.environ)
    values.update(runtime_env or {})
    config = None
    if values.get("LMEM_CONFIG") or values.get("LMEM_SPACE"):
        from lmem.runtime import RuntimeConfig
        config = (RuntimeConfig.load(config_path=values["LMEM_CONFIG"], env=values)
                  if values.get("LMEM_CONFIG") else RuntimeConfig.from_env(env=values))
    root = config.listen_root(env=values) if config else resolve_listen_root(env=values)
    result = {"LMEM_AGENT": agent, "LMEM_LISTEN_DIR": str(root)}
    if config is not None:
        # A connection retains its chosen space after the desktop selects another.
        result["LMEM_SPACE"] = config.space
    return result


def server_block(llm: str | None = None, embed: str | None = None,
                 agent: str = "custom", *, env: dict | None = None) -> dict:
    """写入 AGENT 配置的 MCP 服务器块——与生产写入路径（_std_block+_listen_env）
    同构的别名，避免第二份手拼实现漂移。"""
    return _std_block(_env_block(llm, embed, env, agent=agent))


_RUNTIME_ENV_KEYS = (
    "LMEM_CONFIG", "LMEM_SPACE", "LMEM_ASSISTANT_AUTOMATIC",
    "LMEM_LLM", "LMEM_LLM_URL", "LMEM_LLM_MODEL", "LMEM_API_KEY",
    "LMEM_EMBED", "LMEM_EMBED_URL", "LMEM_EMBED_MODEL", "LMEM_EMBED_API_KEY",
    "LMEM_FALLBACK_PROTOCOL", "LMEM_FALLBACK_URL", "LMEM_FALLBACK_MODEL", "LMEM_FALLBACK_API_KEY",
    "LMEM_STORE",
)


def choices_to_env(llm, embed, store_path=None) -> dict[str, str]:
    """Export requested settings, including blank fields, without resolving keys.

    Runtime status strings describe the effective backend and cannot be used as
    configuration: an unavailable vector service may currently report BM25.
    Explicit blanks prevent an inherited LMEM_* setting from selecting a
    different service in the receiving process.
    """
    result = {
        "LMEM_LLM": str(llm.protocol),
        "LMEM_LLM_URL": str(llm.base_url or ""),
        "LMEM_LLM_MODEL": str(llm.model or ""),
        "LMEM_API_KEY": str(llm.api_key or ""),
        "LMEM_EMBED": str(embed.tier),
        "LMEM_EMBED_URL": str(embed.url or ""),
        "LMEM_EMBED_MODEL": str(getattr(embed, "model", None) or ""),
        "LMEM_EMBED_API_KEY": str(getattr(embed, "api_key", None) or ""),
    }
    if store_path:
        result["LMEM_STORE"] = str(store_path)
    return result


def _std_block(env_block: dict) -> dict:
    """标准 mcpServers 条目（command/args/env）。"""
    return {"command": _python_exe(), "args": ["-m", "lmem.mcp_server"],
            "env": dict(env_block)}


# ---------------------------------------------------------------- 路径探测
def agent_config_candidates(agent: str) -> list[Path]:
    """一个 agent 的候选配置路径（已存在的优先级自然靠前由调用方判断）。"""
    home = _home()
    if agent == "claude-desktop":
        if sys.platform == "darwin":
            config = home / "Library/Application Support"
        elif sys.platform == "win32":
            config = _appdata() or home / "AppData/Roaming"
        else:
            config = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config")
        # Keep recognizing files created by earlier source launchers.
        out = [base / "Claude/claude_desktop_config.json" for base in
               (config, home / ".config", home / "AppData/Roaming")]
    elif agent == "claude-code":
        profile = os.environ.get("CLAUDE_CONFIG_DIR")
        out = [(Path(profile) if profile else home) / ".claude.json"]
    elif agent == "cursor":
        out = [home / ".cursor" / "mcp.json"]
    elif agent == "trae":
        out = [home / ".trae" / "mcp.json", home / ".trae-cn" / "mcp.json"]
    elif agent == "codex":
        cj = os.environ.get("CODEX_HOME")
        out = [Path(cj) / "config.toml" if cj else home / ".codex" / "config.toml"]
    elif agent == "opencode":
        out = []
        cd = os.environ.get("OPENCODE_CONFIG_DIR") or os.environ.get("XDG_CONFIG_HOME")
        base = Path(cd) / "opencode" if cd else home / ".config" / "opencode"
        out.append(base / "opencode.json")
        out.append(base / "opencode.jsonc")   # OpenCode 同样接受 jsonc
        out.append(home / ".opencode" / "opencode.json")
        out.append(home / ".opencode" / "opencode.jsonc")
    elif agent == "zcode":
        out = [home / ".zcode" / "cli" / "config.json"]
    else:
        raise ValueError(f"未知 AGENT: {agent}")
    seen, uniq = set(), []
    for p in out:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def agent_config_path(agent: str) -> Path:
    """已存在的配置文件优先；否则取第一个候选路径（即写入位置）。

    .jsonc 只作探测候选：注释文件无法安全合并，写入目标选 .json。
    """
    cands = agent_config_candidates(agent)
    for p in cands:                     # 已存在的 .json 最优先
        if p.exists() and p.suffix.lower() != ".jsonc":
            return p
    for p in cands:                     # 已存在的 .jsonc（只读探测）
        if p.exists():
            return p
    for p in cands:                     # 都不存在 → 第一个非 jsonc 候选
        if p.suffix.lower() != ".jsonc":
            return p
    return cands[0]


class AssistantConfigError(ValueError, RuntimeError):
    """A repairable assistant config error with a message safe to show to users."""


# ---------------------------------------------------------------- JSON 读写
def _read_json(path: Path) -> dict:
    """读取 JSON 配置；文件损坏/编码错误时抛错（绝不吞掉用户的其他配置）。"""
    try:
        text = path.read_text(encoding="utf-8")
        data = json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        raise AssistantConfigError("助手配置文件不是有效 JSON，请先修复该文件") from None
    except UnicodeDecodeError:
        raise AssistantConfigError("助手配置文件不是 UTF-8 编码，请先修复该文件") from None
    if not isinstance(data, dict):
        raise AssistantConfigError("助手配置文件的 JSON 顶层必须为对象，请先修复该文件")
    return data


def _write_json(path: Path, data: dict) -> None:
    """用户 Agent 配置落盘：统一走原子写（写中途被杀不留半截 JSON）。"""
    from lmem.listener.fileops import atomic_write_json
    atomic_write_json(path, data, indent=2)


def _backup(path: Path) -> str | None:
    if not path.exists():
        return None
    stem = str(path) + ".bak-" + time.strftime("%Y%m%d-%H%M%S")
    bak, n = stem, 0
    while os.path.exists(bak) and n < 99:   # 同秒多次写：追加序号避免撞名
        n += 1
        bak = f"{stem}-{n}"
    shutil.copy2(path, bak)
    return bak


def _env_block(llm, embed, env, agent: str = "custom") -> dict[str, str]:
    """llm/embed 显式参数优先；其余 LMEM_* 键从 env 字典透传（含 LMEM_LLM）。
    v2：恒写入 LMEM_AGENT 与解析后的 LMEM_LISTEN_DIR（agent 侧不写死回退链）。"""
    e: dict[str, str] = _listen_env(agent, env)
    if llm:
        e["LMEM_LLM"] = llm
    if embed:
        e["LMEM_EMBED"] = embed
    if env:
        for k in _RUNTIME_ENV_KEYS:
            if k in env and env[k] is not None and k not in e:
                e[k] = str(env[k])
    return e


# ---------------------------------------------------------------- TOML（Codex）
_TOML_HEADER = re.compile(
    r"^\s*\[\s*mcp_?servers?\s*\.\s*[\"']?" + re.escape(SERVER_KEY) +
    r"[\"']?\s*\]\s*$", re.IGNORECASE)
# lmem-memory 的子表（如 [mcp_servers.lmem-memory.env]）——段合并时必须一并处理
_TOML_SUB = re.compile(
    r"^\s*\[\s*mcp_?servers?\s*\.\s*[\"']?" + re.escape(SERVER_KEY) +
    r"[\"']?\s*\.", re.IGNORECASE)
_ANY_HEADER = re.compile(r"^\s*\[")


def _toml_block_lines(env_block: dict) -> list[str]:
    def q(s: str) -> str:  # JSON 字符串是合法 TOML 基本字符串
        return json.dumps(s, ensure_ascii=False)
    lines = [f"[mcp_servers.{SERVER_KEY}]",
             f"command = {q(_python_exe())}",
             'args = ["-m", "lmem.mcp_server"]']
    if env_block:
        inner = ", ".join(f"{k} = {q(v)}" for k, v in env_block.items())
        lines.append(f"env = {{ {inner} }}")
    return lines


def _toml_section_span(lines: list[str]) -> tuple[int, int] | None:
    """找到 lmem-memory 段（含其子表）的 [起, 止) 行号（兼容旧 camelCase）。

    结束边界 = 下一个不属于 lmem-memory（及其子表）的表头。
    """
    start = None
    for i, ln in enumerate(lines):
        if _TOML_HEADER.match(ln) or _TOML_SUB.match(ln):
            start = i
            break
    if start is None:
        return None
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if _ANY_HEADER.match(lines[j]) and not (_TOML_HEADER.match(lines[j])
                                                or _TOML_SUB.match(lines[j])):
            end = j
            break
    return start, end


def _read_text_or_empty(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise AssistantConfigError("助手配置文件不是 UTF-8 编码，请先修复该文件") from None


def _validate_toml(text: str) -> None:
    """标准库 tomllib（3.11+）校验；解析失败即抛错，不写盘。"""
    try:
        import tomllib
    except ImportError:  # Python 3.10
        import tomli as tomllib
    try:
        tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        raise AssistantConfigError("助手配置无法合并为有效 TOML，请先检查 config.toml") from None


def _toml_configured(path: Path) -> bool:
    if not path.exists():
        return False
    return any(_TOML_HEADER.match(ln)
               for ln in path.read_text(encoding="utf-8-sig").splitlines())


# ---------------------------------------------------------------- 各家结构
def _mcp_servers(data: dict) -> dict:
    servers = data.get("mcpServers", {})
    if not isinstance(servers, dict):
        raise AssistantConfigError("mcpServers 字段必须为对象，请修复助手配置后重试")
    return servers


def _apply_block(kind: str, data: dict, env_block: dict) -> None:
    """把服务器块按 agent 的结构合并进已解析的 JSON 数据。"""
    if kind == KIND_MCP:
        servers = _mcp_servers(data)
        servers[SERVER_KEY] = _std_block(env_block)
        data["mcpServers"] = servers
    elif kind == KIND_OPENCODE:
        mcp = data.get("mcp")
        if not isinstance(mcp, dict):
            mcp = {}
        mcp[SERVER_KEY] = {
            "type": "local",
            "command": [_python_exe(), "-m", "lmem.mcp_server"],
            "environment": dict(env_block),
        }
        data["mcp"] = mcp
    elif kind == KIND_ZCODE:
        mcp = data.get("mcp")
        if not isinstance(mcp, dict):
            mcp = {}
        servers = mcp.get("servers")
        if not isinstance(servers, dict):
            servers = {}
        servers[SERVER_KEY] = _std_block(env_block)
        mcp["servers"] = servers
        data["mcp"] = mcp
    else:  # pragma: no cover
        raise ValueError(kind)


def _remove_block(kind: str, data: dict) -> bool:
    if kind == KIND_MCP:
        removed = _mcp_servers(data).pop(SERVER_KEY, None) is not None
    elif kind == KIND_OPENCODE:
        mcp = data.get("mcp")
        removed = isinstance(mcp, dict) and mcp.pop(SERVER_KEY, None) is not None
    elif kind == KIND_ZCODE:
        mcp = data.get("mcp") or {}
        servers = mcp.get("servers") if isinstance(mcp, dict) else None
        removed = isinstance(servers, dict) and \
            servers.pop(SERVER_KEY, None) is not None
    else:  # pragma: no cover
        raise ValueError(kind)
    return bool(removed)


def _configured(kind: str, data: dict) -> bool:
    if kind == KIND_MCP:
        return SERVER_KEY in _mcp_servers(data)
    if kind == KIND_OPENCODE:
        return SERVER_KEY in (data.get("mcp") or {})
    if kind == KIND_ZCODE:
        mcp = data.get("mcp") or {}
        return SERVER_KEY in ((mcp.get("servers") if isinstance(mcp, dict)
                               else None) or {})
    return False


# ---------------------------------------------------------------- 应用本体探测
_COMMANDS = {"claude-code": "claude", "claude-desktop": "claude-desktop", "codex": "codex",
             "cursor": "cursor", "opencode": "opencode", "trae": "trae", "zcode": "zcode"}
_WINDOWS_MARKERS = {
    "claude-desktop": (r"AnthropicClaude\claude.exe",),
    "cursor": (r"Programs\cursor\Cursor.exe",),
    "trae": (r"Programs\Trae\Trae.exe", r"Programs\Trae CN\Trae.exe"),
    "zcode": (r"Programs\Zcode\Zcode.exe",),
}
_MAC_BUNDLES = {"claude-desktop": ("Claude.app",), "cursor": ("Cursor.app",),
                "codex": ("Codex.app",), "trae": ("Trae.app", "Trae CN.app"),
                "opencode": ("OpenCode.app",), "zcode": ("ZCode.app",)}


def detect_install(agent: str) -> bool | None:
    """阳性探测 AGENT 应用本体是否在本机（PATH 命令或常见安装标记）。

    只在真正找到时返回 True；找不到返回 None（不臆断"未安装"——
    CLI 工具可能不在 PATH、GUI 应用可能装在非标准位置）。
    """
    command = _COMMANDS.get(agent)
    if not command:
        return None
    if shutil.which(command):
        return True
    home = _home()
    if sys.platform == "win32":
        local = Path(os.environ.get("LOCALAPPDATA") or home / "AppData/Local")
        return True if any((local / rel).is_file() for rel in _WINDOWS_MARKERS.get(agent, ())) else None
    elif sys.platform == "darwin":
        for directory in (home / "Applications", Path("/Applications")):
            if any((directory / name).is_dir() for name in _MAC_BUNDLES.get(agent, ())):
                return True
        # Finder-launched applications may not inherit a login shell's PATH.
        executables = [directory / command for directory in
                       (home / ".local/bin", Path("/opt/homebrew/bin"), Path("/usr/local/bin"))]
    else:
        data = os.environ.get("XDG_DATA_HOME") or home / ".local/share"
        data_dirs = (os.environ.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share").split(os.pathsep)
        if any((Path(base) / "applications" / f"{command}.desktop").is_file()
               for base in (data, *data_dirs) if base):
            return True
        executables = [home / ".local/bin" / command, Path("/opt") / command / command]
    if any(path.is_file() and os.access(path, os.X_OK) for path in executables):
        return True
    return None


# ---------------------------------------------------------------- 状态/接入
def status(agent: str) -> dict:
    path = agent_config_path(agent)
    kind = _KINDS[agent]
    exists = path.exists()
    configured = False
    if exists:
        if kind == KIND_CODEX:
            configured = _toml_configured(path)
        else:
            try:
                configured = _configured(kind, _read_json(path))
            except (RuntimeError, OSError):
                configured = False   # 文件损坏/编码错误：如实标注未接入
    return {
        "agent": agent,
        "name": AGENT_NAMES.get(agent, agent),
        "cn": AGENT_CN.get(agent, agent),
        "config_path": str(path),
        "config_exists": exists,
        "configured": configured,
        "installed": detect_install(agent),
    }


def detect_all() -> list[dict]:
    return [status(a) for a in AGENT_ORDER]


def connect(agent: str, llm: str | None = None, embed: str | None = None,
            env: dict | None = None) -> dict:
    """写入/更新 lmem-memory 服务器块。返回接入结果说明。"""
    path = agent_config_path(agent)
    kind = _KINDS[agent]
    env_block = _env_block(llm, embed, env, agent=agent)
    if kind == KIND_CODEX:
        # 先校验合并结果、成功后才备份+写盘（避免失败时留下多余备份）
        lines = (_read_text_or_empty(path)).splitlines()
        new = _toml_block_lines(env_block)
        span = _toml_section_span(lines)
        if span is None:
            if lines and lines[-1].strip():
                lines.append("")
            lines += new
        else:
            lines[span[0]:span[1]] = new
        out = "\n".join(lines).rstrip("\n") + "\n"
        _validate_toml(out)
        backup = _backup(path)
        from lmem.listener.fileops import atomic_write_text
        atomic_write_text(path, out)
    else:
        if path.suffix.lower() == ".jsonc":
            # jsonc 含注释无法安全合并 → 改写同目录 .json（OpenCode 两者都读）
            path = path.with_suffix(".json")
        data = _read_json(path) if path.exists() else {}   # 损坏即抛错，不动文件
        _apply_block(kind, data, env_block)
        backup = _backup(path)
        _write_json(path, data)
    return {
        "agent": agent, "name": AGENT_NAMES.get(agent, agent),
        "cn": AGENT_CN.get(agent, agent),
        "config_path": str(path), "backup": backup, "configured": True,
        "note": "配置已写入。请完全退出并重新打开该 AGENT 应用后生效。",
    }


def disconnect(agent: str) -> dict:
    path = agent_config_path(agent)
    kind = _KINDS[agent]
    if not path.exists():
        return {"agent": agent, "configured": False,
                "note": "配置文件不存在，无需移除。"}
    if kind == KIND_CODEX:
        backup = _backup(path)
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        span = _toml_section_span(lines)
        if span is None:
            return {"agent": agent, "removed": False, "backup": backup,
                    "note": "原本就未接入。"}
        del lines[span[0]:span[1]]
        while lines and not lines[-1].strip() and span[0] < len(lines):
            lines.pop()
        from lmem.listener.fileops import atomic_write_text
        atomic_write_text(path, "\n".join(lines).rstrip("\n") + "\n")
        return {"agent": agent, "removed": True, "backup": backup,
                "note": "已移除。重启该 AGENT 后生效。"}
    data = _read_json(path)
    removed = _remove_block(kind, data)
    backup = _backup(path)
    _write_json(path, data)
    return {"agent": agent, "removed": removed, "backup": backup,
            "note": "已移除。重启该 AGENT 后生效。" if removed else "原本就未接入。"}


# ---------------------------------------------------------------- 自定义路径
def connect_custom(path: str | Path, llm: str | None = None,
                   embed: str | None = None, env: dict | None = None) -> dict:
    """把标准 mcpServers 结构写入任意 JSON 路径（通用 mcp.json）。"""
    p = Path(path).expanduser()
    if p.suffix.lower() != ".json":
        raise ValueError("自定义接入仅支持 .json（标准 mcpServers 结构）")
    env_block = _env_block(llm, embed, env, agent="custom")
    data = _read_json(p) if p.exists() else {}
    _apply_block(KIND_MCP, data, env_block)
    backup = _backup(p)
    _write_json(p, data)
    return {"agent": "custom", "name": p.name, "cn": "自定义",
            "config_path": str(p), "backup": backup, "configured": True,
            "note": "配置已写入。"}


# ---------------------------------------------------------------- MCP 监听健康
def _mcp_entry(agent: str) -> tuple[dict | None, Path]:
    """读取该 Agent 配置里的 lmem-memory MCP 条目 → (entry, path)。"""
    path = agent_config_path(agent)
    kind = _KINDS[agent]
    if not path.exists():
        return None, path
    try:
        if kind == KIND_CODEX:
            try:
                import tomllib
            except ImportError:  # Python 3.10
                import tomli as tomllib
            data = tomllib.loads(_read_text_or_empty(path))
            servers = data.get("mcp_servers")
            entry = servers.get(SERVER_KEY) if isinstance(servers, dict) else None
            return (entry if isinstance(entry, dict) else None), path
        data = _read_json(path)
        if kind == KIND_MCP:
            servers = data.get("mcpServers")
            entry = servers.get(SERVER_KEY) if isinstance(servers, dict) else None
        elif kind == KIND_OPENCODE:
            entry = (data.get("mcp") or {}).get(SERVER_KEY)
        else:   # KIND_ZCODE
            mcp = data.get("mcp") or {}
            entry = ((mcp.get("servers") or {}).get(SERVER_KEY)
                     if isinstance(mcp, dict) else None)
        return (entry if isinstance(entry, dict) else None), path
    except (RuntimeError, OSError, ValueError):
        return None, path


def mcp_listen_status(agent: str, listen_root) -> dict:
    """MCP env / effective root 漂移诊断（§4.1）。

    把条目 env 与 default_store 原样交给唯一 resolver 得 effective root——
    与 mcp_server 生产路径同一函数，诊断与生产一致；绝不在本函数预选 store。
    """
    from lmem.listener.paths import default_store_path, resolve_listen_root
    entry, path = _mcp_entry(agent)
    out = {"agent": agent, "mcp_present": False, "mcp_root_status": "not_configured",
           "mcp_needs_reconnect": False, "diagnostics": [], "config_path": str(path)}
    if entry is None:
        return out
    out["mcp_present"] = True
    env = entry.get("env") if isinstance(entry.get("env"), dict) else {}
    if not env and isinstance(entry.get("environment"), dict):   # opencode
        env = entry.get("environment")
    try:
        if env.get("LMEM_CONFIG") or env.get("LMEM_SPACE"):
            from lmem.runtime import RuntimeConfig
            config = (RuntimeConfig.load(config_path=env["LMEM_CONFIG"], env=env)
                      if env.get("LMEM_CONFIG") else RuntimeConfig.from_env(env=env))
            effective = config.listen_root(env=env)
        else:
            effective = resolve_listen_root(env=env, default_store=str(default_store_path()))
    except Exception:  # noqa: BLE001
        out["mcp_root_status"] = "malformed"
        out["mcp_needs_reconnect"] = True
        out["diagnostics"].append({"channel": "mcp", "kind": "malformed",
                                   "actual_root": "", "expected_root": str(listen_root)})
        return out
    out["effective_root"] = str(effective)
    expected = str(resolve_listen_root(explicit=listen_root))
    if os.path.normcase(str(effective)) != os.path.normcase(expected):
        out["mcp_root_status"] = "root_mismatch"
        out["mcp_needs_reconnect"] = True
        out["diagnostics"].append({"channel": "mcp", "kind": "root_mismatch",
                                   "actual_root": str(effective),
                                   "expected_root": expected})
    else:
        out["mcp_root_status"] = "ok"
    baked_agent = str(env.get("LMEM_AGENT") or "").strip().lower()
    if baked_agent and baked_agent != agent:
        out["mcp_needs_reconnect"] = True
        out["diagnostics"].append({"channel": "mcp", "kind": "agent_mismatch",
                                   "actual_root": baked_agent,
                                   "expected_root": agent})
    return out


# ---------------------------------------------------------------- 自检
def selfcheck_text(llm: str | None = None, embed: str | None = None,
                   *, env: dict | None = None) -> str:
    """以子进程运行 MCP 服务的自检（构造记忆系统 + 列出工具），返回可读报告。"""
    e = dict(os.environ)
    if env is not None:
        # Keep blanks present so .env loading in the child cannot reintroduce
        # a previous connection while testing the configuration on screen.
        e.update({key: "" for key in _RUNTIME_ENV_KEYS})
        # Unlike credentials, an empty space is invalid. Explicitly clear an
        # inherited selection to the legacy space before applying the export.
        e["LMEM_SPACE"] = "default"
        e.update(_env_block(llm, embed, env))
    e["LMEM_LLM"] = llm or (env or {}).get("LMEM_LLM") or "mock"
    e["LMEM_EMBED"] = embed or (env or {}).get("LMEM_EMBED") or "none"
    # The parent explicitly decodes UTF-8. Windows redirected stdout otherwise
    # uses the active legacy code page, so Chinese diagnostics can break decoding.
    e["PYTHONIOENCODING"] = "utf-8"
    repo = Path(__file__).resolve().parents[2]
    try:
        r = subprocess.run(
            [sys.executable, "-m", "lmem.mcp_server", "--selfcheck"],
            capture_output=True, text=True, encoding="utf-8", timeout=120,
            cwd=str(repo), env=e)
        out = (r.stdout or "").strip()
        err = (r.stderr or "").strip()
        return (out or err or f"exit={r.returncode}") + f"\n[exit={r.returncode}]"
    except Exception as e:  # noqa: BLE001
        return f"自检失败: {e}"
