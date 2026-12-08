"""Read-only source-launch diagnostics, also usable before installing LMem."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.dont_write_bytecode = True
_interpreter_paths = sys.path.copy()
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from lmem import autoconfig
from lmem.envfile import read_env_file
from lmem.listener.paths import environment_data_root
from scripts import bootstrap_env
from scripts.launch import resolve_mode
# A checkout can contain lmem.egg-info from an earlier build. Only the
# interpreter's original paths may supply distribution metadata in a probe.
sys.path[:] = _interpreter_paths


def inspect_target(root: Path, mode: str, prefix: Path) -> dict:
    """Inspect metadata using exclusively the selected venv's interpreter."""
    if Path(sys.prefix).resolve() != prefix.resolve() or sys.prefix == sys.base_prefix:
        raise ValueError("解释器未绑定目标虚拟环境")
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    groups = {"base": project["dependencies"], **project["optional-dependencies"]}
    info = {"version": sys.version.split()[0], "ready": False, "groups": {}}
    try:
        info["groups"] = {name: bootstrap_env.requirements_met(reqs) for name, reqs in groups.items()}
    except (ImportError, ValueError):
        return info
    # Mirror the launcher's adoption of older editable development installs.
    stamp_file = prefix / ".lmem-install.json"
    try:
        stamp = json.loads(stamp_file.read_text(encoding="utf-8")) if stamp_file.is_file() else None
    except (OSError, ValueError):
        return info
    current = stamp == {"mode": mode, "source": bootstrap_env.source_digest(mode, root=root)} or (
        stamp is None and mode == "dev")
    info["ready"] = (current and bootstrap_env.installed_from_checkout(project, mode, root=root)
                     and info["groups"]["base"] and (mode != "dev" or info["groups"]["dev"]))
    return info


def registered_command(agent: str, path: Path) -> str | None:
    text = path.read_text(encoding="utf-8-sig")
    if agent == "codex":
        data = tomllib.loads(text)
        servers = data.get("mcp_servers", data.get("mcpServers", {}))
    else:
        if path.suffix.lower() == ".jsonc":
            # Preserve quoted strings (including URLs, commas and escapes).
            token = r'"(?:[^"\\]|\\.)*"'
            text = re.sub(token + r'|//[^\r\n]*|/\*.*?\*/',
                          lambda m: m[0] if m[0].startswith('"') else " ", text, flags=re.S)
            text = re.sub(token + r'|,(?=\s*[}\]])',
                          lambda m: m[0] if m[0].startswith('"') else "", text)
        data = json.loads(text)
        if agent == "opencode":
            servers = data.get("mcp", {})
        elif agent == "zcode":
            servers = data.get("mcp", {}).get("servers", {})
        else:
            servers = data.get("mcpServers", {})
    if autoconfig.SERVER_KEY not in servers:
        return None
    command = servers[autoconfig.SERVER_KEY].get("command")
    if isinstance(command, list) and command:
        command = command[0]
    return command if isinstance(command, str) else ""


def agent_diagnostics(python: Path):
    for agent in autoconfig.AGENT_ORDER:
        for path in autoconfig.agent_config_candidates(agent):
            try:
                command = registered_command(agent, path)
            except FileNotFoundError:
                continue
            except (OSError, ValueError, AttributeError, TypeError, RecursionError):
                yield f"{agent} 配置无法读取或解析，未核实（{path}）"
                continue
            if command is None:
                continue
            hint = f"请从目标环境重新运行 connect {agent}（{path}）"
            # Never run commands from assistant configurations or print their arguments.
            executable = shutil.which(command) if command and "\x00" not in command else None
            if not executable:
                yield f"{agent} 的 MCP 命令缺失或路径已失效。{hint}"
            elif Path(os.path.abspath(executable)) != python:
                # Keep distinct venv paths even when bin/python is a symlink.
                yield f"{agent} 的 MCP 命令与当前环境的 Python 不同。{hint}"
            else:
                yield f"{agent} 已指向当前环境"


def webview2_version() -> str | None:
    import winreg
    key = r"Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
    for hive, view in ((winreg.HKEY_CURRENT_USER, 0), (winreg.HKEY_LOCAL_MACHINE, winreg.KEY_WOW64_32KEY)):
        try:
            with winreg.OpenKey(hive, key, 0, winreg.KEY_READ | view) as handle:
                version, _ = winreg.QueryValueEx(handle, "pv")
                if isinstance(version, str) and re.fullmatch(r"\d+(\.\d+){3}", version) and version != "0.0.0.0":
                    return version
        except (FileNotFoundError, ValueError):
            continue
    return None


def report(root: Path, mode: str, source: str, prefix: Path) -> None:
    python = prefix / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    values = {**read_env_file(root / ".env"), **read_env_file(Path.cwd() / ".env"), **os.environ}
    legacy = mode == "user" and (prefix / ".lmem-use-runs").is_file()
    print(f"生效模式  {mode}（{source}）\n目标环境  {prefix}")
    print(f"数据目录  {environment_data_root(values, root if mode == 'dev' else None, prefix)}")
    print(f".lmem-use-runs  {'启用' if legacy else '未启用'}")
    info = {}
    state = "未创建" if not prefix.exists() else "解释器缺失或不可用"
    if python.is_file():
        try:
            probe = subprocess.run([str(python), "-B", "-I", "-X", "utf8", __file__,
                                    "--root", str(root), "--probe"], capture_output=True,
                                   encoding="utf-8", timeout=60, check=True)
            info = json.loads(probe.stdout)
            state = "已就绪" if info["ready"] else "需要准备依赖或更新源码"
        except (OSError, ValueError, subprocess.SubprocessError):
            state = "环境探测失败，请重新运行安装脚本"
    print(f"就绪状态  {state}\n目标 Python  {python}（{info.get('version', '版本未核实')}）")
    print(f"诊断 Python  {sys.executable}（{sys.version.split()[0]}）")
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    for name in ["base", *project["optional-dependencies"]]:
        ok = info.get("groups", {}).get(name)
        status = {True: "已安装", False: "缺少或版本不符"}.get(ok, "未核实" if info else state)
        print(f"  {name:<12} {status}")
    if os.name == "nt":
        try:
            version = webview2_version()
            print("WebView2 Runtime  " + (version or "未检测到。原生窗口将回退系统浏览器；可安装 Microsoft Edge WebView2 Evergreen Runtime。"))
        except OSError:
            print("WebView2 Runtime  无法读取注册表，未核实")
    print("Agent MCP")
    for line in list(agent_diagnostics(python)) or ["未发现已登记的 LMem 连接"]:
        print(f"  {line}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        mode, source = resolve_mode(root, os.environ)
        prefix = root / (".venv" if mode == "dev" else ".lmem-runtime")
        if args.probe:
            print(json.dumps(inspect_target(root, mode, prefix)))
        else:
            report(root, mode, source, prefix)
    except (ValueError, OSError, ImportError) as exc:
        print(f"诊断失败：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
