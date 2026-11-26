"""Desktop assistant setup and a read-only check of the configured MCP transport."""
from __future__ import annotations

import asyncio
import os
import tempfile
import time
from pathlib import Path

from lmem import autoconfig
from lmem.listener import hooks_install


LOCAL_ASSISTANTS = ("claude-code", "codex")


def validate(agent: str, mode: str | None = None) -> None:
    if agent not in LOCAL_ASSISTANTS:
        raise ValueError("本机自动接入支持 Claude Code 和 Codex。ChatGPT 需要通过其应用设置连接远程 MCP。")
    if mode is not None and mode not in ("on-demand", "automatic"):
        raise ValueError("请选择按需记忆或自动记忆")


def _same_command(entry: dict) -> bool:
    command = entry.get("command")
    return (isinstance(command, str) and Path(command).is_absolute()
            and Path(command) == Path(autoconfig._python_exe())
            and entry.get("args") == ["-m", "lmem.mcp_server"])


def _disabled_hooks(agent: str) -> str:
    """Surface an explicit host setting before attempting to enable capture."""
    if agent == "claude-code":
        path = hooks_install.hook_config_path(agent)
        if path.is_file() and autoconfig._read_json(path).get("disableAllHooks") is True:
            return "Claude Code 已设置 disableAllHooks。请在助手中允许 hooks，或选择按需记忆。"
    else:
        path = autoconfig.agent_config_path(agent)
        if path.is_file():
            try:
                import tomllib
            except ImportError:  # Python 3.10
                import tomli as tomllib
            features = tomllib.loads(autoconfig._read_text_or_empty(path)).get("features", {})
            if isinstance(features, dict) and features.get("hooks", features.get("codex_hooks")) is False:
                return "Codex 已关闭 hooks。请在助手中启用 hooks，或选择按需记忆。"
    return ""


async def _stdio_check(block: dict, space: str) -> int:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    with tempfile.TemporaryDirectory(prefix="lmem-probe-") as neutral_cwd, open(os.devnull, "w") as errlog:
        params = StdioServerParameters(command=block["command"], args=block["args"], cwd=neutral_cwd,
                                       env={**os.environ, **block["env"], "LMEM_ONBOARD_PROBE": "1"})
        async with stdio_client(params, errlog=errlog) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                names = {t.name for t in (await session.list_tools()).tools}
                if not {"add_memory", "search_memory", "memory_stats"} <= names:
                    raise ValueError("记忆服务未提供所需工具")
                result = await session.call_tool("memory_stats", {})
                if result.isError or not any(
                    getattr(part, "text", "").startswith(f"空间 {space} · ")
                    for part in result.content
                ):
                    raise ValueError("记忆空间校验未通过")
                return len(names)


def probe(agent: str, env: dict, space: str) -> dict:
    """Run our own known command, only after checking the saved host definition."""
    validate(agent)
    entry, _ = autoconfig._mcp_entry(agent)
    saved_env = (entry or {}).get("env")
    if isinstance(saved_env, dict) and saved_env.get("LMEM_ASSISTANT_AUTOMATIC") == "1":
        env = {**env, "LMEM_ASSISTANT_AUTOMATIC": "1"}
    expected = autoconfig.server_block(agent=agent, env=env)
    if (not entry or not _same_command(entry) or entry.get("env") != expected["env"]
            or entry.get("enabled") is False or entry.get("disabled") is True
            or set(entry) - {"command", "args", "env", "type", "enabled", "disabled"}
            or entry.get("type", "stdio") != "stdio"):
        return {"ok": False, "message": "助手配置与当前空间的启动设置不一致，请重新应用设置。"}
    try:
        count = asyncio.run(asyncio.wait_for(_stdio_check(expected, space), timeout=15))
    except ImportError:
        return {"ok": False, "message": '当前 Python 缺少 MCP 组件，请安装 lmem[mcp] 后重试。'}
    except (asyncio.TimeoutError, TimeoutError):
        return {"ok": False, "message": "本机记忆服务在 15 秒内未完成握手，请检查运行环境。"}
    except Exception:
        return {"ok": False, "message": "本机记忆服务握手、工具列表或空间校验失败，请在高级接入中运行自检。"}
    return {"ok": True, "tool_count": count, "space": space,
            "message": f"本机 MCP 握手成功，已核对空间 {space} 和 {count} 个工具。"}


def configure(state, agent: str, mode: str, env: dict) -> dict:
    """Apply sequentially and report exactly which modifications were made."""
    validate(agent, mode)
    automatic = mode == "automatic"
    if automatic:
        env = {**env, "LMEM_ASSISTANT_AUTOMATIC": "1"}
    steps = []
    stage = "配置记忆工具"
    try:
        if not automatic:
            stage = "关闭所选助手的自动记录"
            state.listener.configure_assistant(agent, False)
            steps.append({"step": stage, "mode": mode})
            stage = "配置记忆工具"
        if automatic:
            try:
                disabled = _disabled_hooks(agent)
            except (ValueError, RuntimeError):
                # Report malformed files at the step which owns their repair.
                disabled = ""
            if disabled:
                return {"ok": False, "steps": [], "failed_step": "检查助手权限", "message": disabled}
        wanted = autoconfig.server_block(agent=agent, env=env)
        entry, path = autoconfig._mcp_entry(agent)
        if entry == wanted:
            steps.append({"step": stage, "path": str(path), "unchanged": True})
        else:
            out = autoconfig.connect(agent, env=env)
            steps.append({"step": stage, "path": out["config_path"], "backup": out["backup"]})
        if automatic:
            stage = "安装自动记忆"
            st = hooks_install.status(agent, state.listen_root)
            if not (st.get("installed") and st.get("auto_recall")) or st.get("update_available"):
                st = hooks_install.install(agent, state.listen_root, recall=True)
                if not st.get("installed") or not st.get("auto_recall"):
                    raise RuntimeError(st.get("note") or "自动记忆配置未通过检查")
                steps.append({"step": stage, "path": st["config_path"], "backup": st.get("backup")})
                state.listener.mark_hook_installed(agent, time.time())
            else:
                steps.append({"step": stage, "path": st["config_path"], "unchanged": True})
            stage = "保存所选助手的记录权限"
            state.listener.configure_assistant(agent, True)
            steps.append({"step": stage, "mode": mode})
            stage = "启动对话监听"
            state.listener.start_background()
        elif hooks_install.status(agent, state.listen_root).get("present"):
            stage = "移除该助手的自动监听"
            out = hooks_install.uninstall(agent)
            if not (out.get("removed") or out.get("absent")):
                raise RuntimeError(out.get("note") or "请检查助手配置文件")
            steps.append({"step": stage, "path": out.get("config_path"), "backup": out.get("backup")})
            state.listener.clear_hook_installed(agent)
        return {"ok": True, "steps": steps}
    except (OSError, ValueError, RuntimeError) as err:
        return {"ok": False, "steps": steps, "failed_step": stage, "message": str(err)}


def status(state, agent: str, space: str) -> dict:
    validate(agent)
    from lmem.listener.recall import recall_status
    entry, path = autoconfig._mcp_entry(agent)
    env = (entry or {}).get("env") or {}
    bound = (entry is not None and _same_command(entry) and isinstance(env, dict)
             and env.get("LMEM_AGENT") == agent and env.get("LMEM_SPACE", "default") == space
             and Path(str(env.get("LMEM_LISTEN_DIR", ""))) == state.listen_root
             and entry.get("enabled") is not False and entry.get("disabled") is not True)
    if bound and not state._legacy_state and state._store_override is None:
        bound = Path(str(env.get("LMEM_CONFIG", ""))) == Path(state._config_path)
    listener = state.listener.status(history_limit=200)
    cfg = listener["config"]
    captured = bool(cfg["enabled"] and cfg["sources"].get(agent))
    hook = hooks_install.status(agent, state.listen_root)
    try:
        disabled = _disabled_hooks(agent)
    except (OSError, ValueError, RuntimeError):
        disabled = ""
    host = listener["per_agent"].get(agent, {})
    last_write = next((b["ts"] for b in listener["history"] if b.get("agent") == agent
                       and any(b.get(k, 0) for k in ("atoms_added", "note_cards_added",
                                                      "rule_cards_added"))), None)
    return {"agent": agent, "space": space, "configured": bool(bound),
            "config_path": str(path), "capture": captured,
            "automatic": bool(bound and captured and env.get("LMEM_ASSISTANT_AUTOMATIC") == "1"
                              and hook.get("installed") and hook.get("auto_recall")
                              and not hook.get("update_available") and not disabled),
            "review_hint": disabled or hook.get("review_hint") or "", "disabled_hint": disabled,
            "last_event": host.get("last_event"),
            "last_channel": host.get("last_channel"), "last_hook_write_at": last_write,
            "buffered_rounds": host.get("buffered_rounds", 0), "last_error": host.get("last_error"),
            **recall_status(state.listen_root, agent)}
