# -*- coding: utf-8 -*-
"""主动监听的 hook 安装/卸载/探测（v2）。

与 MCP 接入（autoconfig）彻底分家：hook 安装器拥有自己的配置路径
`hook_config_path(agent)`：
    zcode        ~/.zcode/cli/config.json     hooks.events.<Event>（process 型）
    claude-code  ~/.claude/settings.json      hooks.<Event>[].hooks[]（command 型）
                 （不再写 ~/.claude.json——那是 MCP 状态文件）

安装/卸载只动自己的两个事件（UserPromptSubmit + Stop），不改变任何监听
开关；写入命令烘焙 `--listen-root <解析后的绝对路径>`，Agent cwd 漂移不分库。

status(agent, listen_root) 健康诊断（§4.1）：
    present            任一目标事件里存在本项
    complete           两个事件都存在
    path_status        ok | not_installed | incomplete | missing_python |
                       missing_script | root_mismatch | malformed
    installed          complete && path_status=="ok"
    needs_reinstall    (present && !installed) || path_status∈需修复集合
    update_available   python/script 与当前不同但仍存在且 root 正确（中性提示）
    diagnostics[]      {channel:"hook", kind, actual, expected}
"""

from __future__ import annotations

import base64
import os
import re
import shlex
import sys
from pathlib import Path

from lmem import autoconfig

# 被动监听依赖的两个事件：用户提交提问（拿用户文本）/ 助手回合结束（结算轮次）
_EVENTS = ("UserPromptSubmit", "Stop")

KIND_CLAUDE = "claude"     # hooks.<Event> = [{matcher?, hooks:[{type:command,...}]}]
KIND_ZCODE = "zcode"       # hooks.events.<Event>（需 hooks.enabled=true）

HOOK_KINDS = {
    "claude-code": KIND_CLAUDE,
    "codex": KIND_CLAUDE,
    "zcode": KIND_ZCODE,
}

HOOK_CN = {"zcode": "ZCode（智谱）", "claude-code": "Claude Code", "codex": "Codex"}

PATH_OK = "ok"
PATH_NOT_INSTALLED = "not_installed"
PATH_INCOMPLETE = "incomplete"
PATH_MISSING_PYTHON = "missing_python"
PATH_MISSING_SCRIPT = "missing_script"
PATH_ROOT_MISMATCH = "root_mismatch"
PATH_MALFORMED = "malformed"

_REINSTALL_PATHS = {PATH_INCOMPLETE, PATH_MISSING_PYTHON,
                    PATH_MISSING_SCRIPT, PATH_ROOT_MISMATCH, PATH_MALFORMED}


def _hook_script() -> Path:
    return Path(__file__).resolve().with_name("hook_main.py")


def hook_config_path(agent: str) -> Path:
    """hook 专用配置路径（与 MCP 的 autoconfig.agent_config_path 分离）。"""
    if agent == "claude-code":
        return Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude") / "settings.json"
    if agent == "codex":
        return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "hooks.json"
    if agent == "zcode":
        return Path.home() / ".zcode" / "cli" / "config.json"
    return autoconfig.agent_config_path(agent)


_PS_LAUNCH = 'cmd.exe /D /C powershell.exe -NoLogo -NoProfile -NonInteractive -Command "& '
_PS_DECODE = "([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('"
_PS_END = "')))"
_EXPANDS = re.compile(r'[$%`!"\r\n]')
_PS_ARG = re.compile(re.escape(_PS_DECODE) + r"([A-Za-z0-9+/=]+)" + re.escape(_PS_END)
                     + r"|'((?:[^']|'')*)'")


def _ps_command(parts: list[str]) -> str:
    literals = []
    for arg in parts:
        if _EXPANDS.search(arg):
            data = base64.b64encode(arg.encode("utf-8")).decode("ascii")
            literals.append(_PS_DECODE + data + _PS_END)
        else:
            literals.append("'" + arg.replace("'", "''") + "'")
    return _PS_LAUNCH + " ".join(literals) + '"'


def _windows_codex_command(parts: list[str]) -> str:
    # Quoting the *whole* executable makes it a PowerShell string literal.
    # Leave the drive prefix bare so both PowerShell and cmd invoke the path.
    exe = parts[0]
    if re.match(r"^[A-Za-z]:/", exe) and not any(_EXPANDS.search(arg) for arg in parts):
        return exe[:2] + '"' + exe[2:] + '" ' + " ".join(f'"{arg}"' for arg in parts[1:])
    # These path characters expand differently between shells. Encode only
    # individual affected paths, leaving the executable action and flags visible.
    return _ps_command(parts)


def _command_parts(command: str) -> list[str]:
    if command.startswith(_PS_LAUNCH):
        args = [base64.b64decode(data, validate=True).decode("utf-8") if data
                else part.replace("''", "'")
                for data, part in _PS_ARG.findall(command[len(_PS_LAUNCH):])]
        if not args or _ps_command(args) != command:
            raise ValueError("invalid hook command")
        return args
    return shlex.split(command)


def _ours(hook_obj) -> bool:
    if not isinstance(hook_obj, dict):
        return False
    command = str(hook_obj.get("command") or "")
    args = hook_obj.get("args")
    if not isinstance(args, list):
        try:
            args = _command_parts(command)[1:]
        except ValueError:
            return False
    if not args or "--agent" not in args:
        return False
    script = str(args[0]).replace("\\", "/")
    return (script.endswith("/lmem/listener/hook_main.py")
            or ("--lmem-hook" in args and script.rsplit("/", 1)[-1] == "hook_main.py"))


def _hook_block(agent: str, listen_root: Path, recall: bool = False) -> dict:
    """单条 hook 定义（按 agent 结构差异生成 command / process 型）。"""
    py = sys.executable.replace("\\", "/")
    script = str(_hook_script()).replace("\\", "/")
    root = str(Path(listen_root).resolve()).replace("\\", "/")
    args = [script, "--agent", agent, "--listen-root", root, "--lmem-hook"]
    if recall:
        args.append("--recall")
    if HOOK_KINDS[agent] == KIND_ZCODE:
        return {"type": "process", "command": py,
                "args": args,
                "timeoutMs": 10000}
    if agent == "claude-code" and recall:
        return {"type": "command", "command": py, "args": args, "timeout": 10}
    if agent == "codex":
        command = _windows_codex_command([py, *args]) if os.name == "nt" else shlex.join([py, *args])
    else:
        command = f'"{py}" "{script}" --agent {agent} --listen-root "{root}" --lmem-hook'
        if recall:
            command += " --recall"
    return {"type": "command",
            "command": command,
            "timeout": 10}


def _event_lists(kind: str, data: dict) -> dict[str, list] | None:
    """定位 {事件名: 组列表} 容器；结构不对时抛错（调用方报错不动文件）。"""
    if kind == KIND_CLAUDE:
        hooks = data.get("hooks")
        if hooks is not None and not isinstance(hooks, dict):
            raise RuntimeError("hooks 配置应为对象，已保留原文件")
        return hooks or {}
    hooks = data.get("hooks")
    if not isinstance(hooks, dict):
        return {}
    events = hooks.get("events")
    if events is None:
        return {}
    if not isinstance(events, dict):
        raise RuntimeError("hooks.events 结构异常（应为对象），已放弃修改")
    return events


def _write_back(kind: str, data: dict, events: dict[str, list]) -> dict:
    if kind == KIND_CLAUDE:
        data["hooks"] = events
    else:
        data.setdefault("hooks", {})
        data["hooks"]["events"] = events
        data["hooks"]["enabled"] = True   # 配置文件 hooks 默认关闭，必须显式开
    return data


def _strip_ours(events: dict[str, list]) -> dict[str, list]:
    """删掉我们历史写入的条目与清空后的空组（其他内容原样保留）。"""
    out = {}
    for ev, groups in events.items():
        if ev not in _EVENTS or not isinstance(groups, list):
            out[ev] = groups   # 结构异常的键不碰
            continue
        kept = []
        for g in groups:
            if isinstance(g, dict) and isinstance(g.get("hooks"), list) and any(_ours(h) for h in g["hooks"]):
                inner = [h for h in g["hooks"] if not _ours(h)]
                if inner:
                    g = dict(g, hooks=inner)
                    kept.append(g)
                # hooks 清空 → 丢弃该组（组里 matcher 已无意义）
            else:
                kept.append(g)
        if kept or not groups:
            out[ev] = kept
    return out


def _iter_our_blocks(kind: str, events: dict):
    """遍历 (事件名, 我们的 hook 块)。"""
    for ev, groups in (events or {}).items():
        if not isinstance(groups, list):
            continue
        for g in groups:
            if isinstance(g, dict) and isinstance(g.get("hooks"), list):
                for h in g["hooks"]:
                    if _ours(h):
                        yield ev, h


# ---------------------------------------------------------------- 命令解析
def _parse_block(agent: str, block: dict) -> dict | None:
    """从 hook 块解析 {python, script, listen_root}；不可解析返回 None。"""
    try:
        if HOOK_KINDS[agent] == KIND_ZCODE or isinstance(block.get("args"), list):
            cmd = str(block.get("command") or "")
            args = [str(a) for a in (block.get("args") or [])]
            if not cmd or not args:
                return None
            root = ""
            if "--listen-root" in args:
                i = args.index("--listen-root")
                if i + 1 < len(args):
                    root = args[i + 1]
            return {"python": cmd, "script": args[0], "listen_root": root,
                    "recall": "--recall" in args}
        cmd = str(block.get("command") or "")
        if not cmd:
            return None
        try:
            parts = _command_parts(cmd)
        except ValueError:
            parts = cmd.split()
        if len(parts) < 2:
            return None
        root = ""
        if "--listen-root" in parts:
            i = parts.index("--listen-root")
            if i + 1 < len(parts):
                root = parts[i + 1].strip('"')
        return {"python": parts[0].strip('"'), "script": parts[1].strip('"'),
                "listen_root": root, "recall": "--recall" in parts,
                "shell_mismatch": agent == "codex" and os.name == "nt" and cmd.startswith('"')}
    except Exception:  # noqa: BLE001
        return None


def _norm(p: str | Path) -> str:
    try:
        return os.path.normcase(str(Path(str(p)).resolve()))
    except Exception:  # noqa: BLE001
        return os.path.normcase(str(p))


# ---------------------------------------------------------------- 公共接口
def supported_agents() -> list[str]:
    return list(HOOK_KINDS)


def install(agent: str, listen_root: Path | None = None, *, recall: bool = False) -> dict:
    """写入/更新我们的 hook 条目（UserPromptSubmit + Stop）；不改任何开关。"""
    if agent not in HOOK_KINDS:
        return {"agent": agent, "installed": False, "supported": False,
                "note": f"{agent} 暂不支持被动监听（无 hook 机制）；"
                        "可用 MCP listen_turn 工具或 REST /api/listen/turn 上报。"}
    from lmem.listener.paths import resolve_listen_root
    if recall and agent not in {"claude-code", "codex"}:
        raise ValueError(f"{agent} 不支持答前回忆")
    root = resolve_listen_root(explicit=listen_root)
    kind = HOOK_KINDS[agent]
    path = hook_config_path(agent)
    data = autoconfig._read_json(path) if path.exists() else {}
    events = _event_lists(kind, data)
    events = _strip_ours(events)
    block = _hook_block(agent, root, recall=recall)
    for ev in _EVENTS:
        events.setdefault(ev, [])
        events[ev].append({"hooks": [block]})
    data = _write_back(kind, data, events)
    backup = autoconfig._backup(path)
    autoconfig._write_json(path, data)
    st = status(agent, root)
    return {"agent": agent, "supported": True,
            "name": autoconfig.AGENT_NAMES.get(agent, agent),
            "cn": HOOK_CN.get(agent, agent), "config_path": str(path),
            "backup": backup, "installed": st["installed"],
            "path_status": st["path_status"],
            "auto_recall": st["auto_recall"], "review_hint": st["review_hint"],
            "events": st["events"],
            "note": "监听 hook 已写入。请完全退出并重新打开该 Agent 后生效；"
                    "开关不因安装而改变。"}


def uninstall(agent: str) -> dict:
    """只移除自己的 hook；不改开关，保留其他 hook 与配置。"""
    if agent not in HOOK_KINDS:
        return {"agent": agent, "installed": False, "supported": False,
                "note": "该 Agent 无需安装 hook。"}
    kind = HOOK_KINDS[agent]
    path = hook_config_path(agent)
    if not path.exists():
        return {"agent": agent, "removed": False, "absent": True,
                "note": "配置文件不存在，无需移除。"}
    data = autoconfig._read_json(path)
    events = _event_lists(kind, data)
    if not events:
        return {"agent": agent, "removed": False, "absent": True,
                "note": "原本就未安装。"}
    cleaned = _strip_ours(events)
    removed = cleaned != events
    if not removed:
        return {"agent": agent, "removed": False, "absent": True,
                "config_path": str(path), "note": "原本就未安装。"}
    # 事件全空 → 摘掉空容器（enabled 留给用户自己的其他 hooks）
    if not cleaned:
        if kind == KIND_CLAUDE:
            data.pop("hooks", None)
        else:
            hooks = data.get("hooks")
            if isinstance(hooks, dict):
                hooks.pop("events", None)
                if set(hooks) <= {"enabled"}:
                    data.pop("hooks", None)
    else:
        data = _write_back(kind, data, cleaned)
    backup = autoconfig._backup(path)
    autoconfig._write_json(path, data)
    return {"agent": agent, "removed": removed, "absent": not removed,
            "config_path": str(path), "backup": backup,
            "note": "已移除监听 hook。重启该 Agent 后生效。" if removed
            else "原本就未安装。"}


def status(agent: str, listen_root: Path | None = None) -> dict:
    """探测 hook 健康状态（只读，不写任何文件）。"""
    if agent not in HOOK_KINDS:
        return {"agent": agent, "supported": False, "present": False,
                "complete": False, "installed": False, "path_status": "",
                "needs_reinstall": False, "update_available": False,
                "config_path": "", "events": {},
                "diagnostics": [], "note": "无 hook 机制，走 MCP listen_turn / REST 上报"}
    from lmem.listener.paths import resolve_listen_root
    root = resolve_listen_root(explicit=listen_root)
    kind = HOOK_KINDS[agent]
    path = hook_config_path(agent)
    base = {"agent": agent, "supported": True, "config_path": str(path),
            "update_available": False, "diagnostics": [],
            "review_hint": ("请在 Codex 的 /hooks 或桌面设置的 Hooks 中审阅并信任新配置。"
                            if agent == "codex" else ""),
            "note": ""}
    found_events: dict[str, dict] = {}
    error = ""
    if path.exists():
        try:
            data = autoconfig._read_json(path)
            events = _event_lists(kind, data)
            for ev, block in _iter_our_blocks(kind, events):
                prev = found_events.get(ev)
                parsed = _parse_block(agent, block)
                # 同一事件多条时保留最后一条（重装语义）
                if prev is None or parsed is not None:
                    found_events[ev] = parsed if parsed else {"_malformed": True}
        except (RuntimeError, OSError) as e:
            error = str(e)[:120]
    present = any(ev in found_events for ev in _EVENTS)
    complete = all(ev in found_events for ev in _EVENTS)
    events_flag = {ev: (ev in found_events) for ev in _EVENTS}
    path_status = PATH_NOT_INSTALLED
    if present and not complete:
        path_status = PATH_INCOMPLETE
    elif complete:
        blks = [found_events[ev] for ev in _EVENTS]
        if any(b.get("_malformed") or b.get("shell_mismatch") for b in blks):
            path_status = PATH_MALFORMED
            base["diagnostics"].append({"channel": "hook", "kind": "malformed",
                                        "actual": "", "expected": ""})
        else:
            py_list = [b.get("python", "") for b in blks]
            sc_list = [b.get("script", "") for b in blks]
            rt_list = [b.get("listen_root", "") for b in blks]
            py_ok = all(p and Path(p).exists() for p in py_list)
            sc_ok = all(s and Path(s).exists() for s in sc_list)
            root_ok = all(r and _norm(r) == _norm(root) for r in rt_list)
            if not py_ok:
                path_status = PATH_MISSING_PYTHON
                base["diagnostics"].append(
                    {"channel": "hook", "kind": "missing_python",
                     "actual": py_list[0], "expected": sys.executable})
            elif not sc_ok:
                path_status = PATH_MISSING_SCRIPT
                base["diagnostics"].append(
                    {"channel": "hook", "kind": "missing_script",
                     "actual": sc_list[0], "expected": str(_hook_script())})
            elif not root_ok:
                path_status = PATH_ROOT_MISMATCH
                base["diagnostics"].append(
                    {"channel": "hook", "kind": "root_mismatch",
                     "actual": rt_list[0], "expected": str(root)})
            else:
                path_status = PATH_OK
                cur_py = sys.executable.replace("\\", "/")
                cur_sc = str(_hook_script()).replace("\\", "/")
                if any(_norm(p) != _norm(cur_py) or _norm(s) != _norm(cur_sc)
                       for p, s in zip(py_list, sc_list)):
                    base["update_available"] = True
    installed = complete and path_status == PATH_OK
    base.update({
        "present": present, "complete": complete, "events": events_flag,
        "installed": installed, "path_status": path_status,
        "auto_recall": bool(installed and all(found_events[ev].get("recall") for ev in _EVENTS)),
        "needs_reinstall": (present and not installed)
        or path_status in _REINSTALL_PATHS,
        "note": error,
    })
    return base
