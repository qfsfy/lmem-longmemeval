"""Startup and assistant integration on macOS, Linux and Windows."""
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener
from unittest.mock import Mock

import pytest

from lmem import autoconfig, desktop, embedlaunch
from lmem.listener import hooks_install, host_lookup


@pytest.mark.parametrize(("platform", "folder"), [
    ("darwin", "Library/Application Support"), ("linux", "xdg-config"), ("win32", "roaming"),
])
def test_claude_desktop_config_uses_platform_default(monkeypatch, tmp_path, platform, folder):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(autoconfig, "_home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
    assert autoconfig.agent_config_path("claude-desktop") == tmp_path / folder / "Claude/claude_desktop_config.json"


def test_macos_user_and_system_application_bundles(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(autoconfig, "_home", lambda: tmp_path)
    monkeypatch.setattr(autoconfig.shutil, "which", lambda name: None)
    (tmp_path / "Applications/Cursor.app").mkdir(parents=True)
    assert autoconfig.detect_install("cursor") is True
    visited = []
    def installed(path):
        visited.append(path.as_posix())
        return path.as_posix() == "/Applications/Claude.app"
    monkeypatch.setattr(Path, "is_dir", installed)
    assert autoconfig.detect_install("claude-desktop") is True
    assert "/Applications/Claude.app" in visited


def test_linux_xdg_desktop_entries_and_path_commands(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(autoconfig, "_home", lambda: tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_DATA_DIRS", str(tmp_path / "system"))
    monkeypatch.setattr(autoconfig.shutil, "which", lambda name: "/bin/claude" if name == "claude" else None)
    assert autoconfig.detect_install("claude-code") is True
    assert autoconfig.detect_install("claude-desktop") is None
    for agent, directory in [("cursor", "data"), ("trae", "system")]:
        entry = tmp_path / directory / "applications" / f"{agent}.desktop"
        entry.parent.mkdir(parents=True)
        entry.touch()
        assert autoconfig.detect_install(agent) is True


def test_assistant_display_order():
    assert autoconfig.AGENT_ORDER == ["claude-code", "claude-desktop", "codex", "cursor", "opencode", "trae", "zcode"]


def test_agent_connection_keeps_explicit_fallback_protocol():
    block = autoconfig.server_block("openai", "none", env={"LMEM_FALLBACK_PROTOCOL": "gemini"})
    assert block["env"]["LMEM_FALLBACK_PROTOCOL"] == "gemini"


@pytest.mark.parametrize(("platform", "folder"), [
    ("darwin", "Library/Caches"), ("linux", "xdg-cache"), ("win32", "local"),
])
def test_host_lookup_cache_is_platform_specific(monkeypatch, tmp_path, platform, folder):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    directory = host_lookup._directory(tmp_path / "listener", "codex")
    assert directory.parent == tmp_path / folder / "lmem/host-lookup"
    assert not directory.exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell hook")
@pytest.mark.parametrize("agent", ["claude-code", "codex"])
def test_posix_hook_command_preserves_literal_paths(tmp_path, agent):
    path = tmp_path / '''my $root "space" 'quoted' \\name'''
    command = hooks_install._hook_block(agent, path)["command"]
    parts = shlex.split(command)
    assert parts[0] == sys.executable
    assert parts[parts.index("--listen-root") + 1] == str(path)


def test_embedding_process_is_detached_for_current_os(tmp_path, monkeypatch):
    monkeypatch.setenv("LMEM_ASSET_ROOT", str(tmp_path))
    monkeypatch.setenv("LMEM_DATA_DIR", str(tmp_path / "data"))
    cmd = embedlaunch.build_command("qwen4b")
    for name in (cmd[0], cmd[2]):
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    health = iter([False, True])
    monkeypatch.setattr(embedlaunch, "healthy", lambda _: next(health))
    launch = Mock()
    monkeypatch.setattr(embedlaunch.subprocess, "Popen", launch)
    assert embedlaunch.ensure("qwen4b", log=lambda *args, **kwargs: None)[0]
    kwargs = launch.call_args.kwargs
    assert kwargs["stdin"] == subprocess.DEVNULL
    if os.name == "nt":
        assert kwargs["creationflags"] & subprocess.DETACHED_PROCESS
    else:
        assert kwargs["start_new_session"] is True and "creationflags" not in kwargs


def test_missing_embedding_components_report_platform_instructions(tmp_path, monkeypatch):
    monkeypatch.setenv("LMEM_ASSET_ROOT", str(tmp_path))
    monkeypatch.setattr(embedlaunch, "healthy", lambda _: False)
    ok, message = embedlaunch.ensure("qwen4b")
    if os.name == "nt":
        setup = r"launch\windows\setup.bat"
    else:
        platform_dir = "macos" if sys.platform == "darwin" else "linux"
        setup = f"launch/{platform_dir}/setup.sh"
    assert not ok and f"{setup} --with-gpu-embed" in message


def test_headless_desktop_prints_url_without_starting_gui(monkeypatch, capsys):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    monkeypatch.setattr(desktop.subprocess, "run", lambda *a: pytest.fail("tried native window"))
    monkeypatch.setattr(desktop.webbrowser, "open", lambda *a: pytest.fail("tried browser"))
    url = "http://127.0.0.1:7870/"
    assert desktop._show_desktop(url) is False and url in capsys.readouterr().out


def test_linux_native_failure_keeps_url_when_browser_fails(monkeypatch, capsys):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("DISPLAY", ":5")
    monkeypatch.setattr(desktop.subprocess, "run", lambda args: subprocess.CompletedProcess(args, -6))
    monkeypatch.setattr(desktop.webbrowser, "open", Mock(side_effect=desktop.webbrowser.Error()))
    url = "http://127.0.0.1:7870/"
    assert desktop._show_desktop(url) is False
    desktop.webbrowser.open.assert_called_once_with(url)
    assert url in capsys.readouterr().out


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="headless Linux desktop")
def test_headless_desktop_serves_the_printed_url(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(root / "src"), str(root)]),
           "PYTHONIOENCODING": "utf-8", "HOME": str(tmp_path),
           "LMEM_CONFIG": str(tmp_path / "lmem.json"), "LMEM_DATA_DIR": str(tmp_path / "data"),
           "LMEM_LLM": "mock", "LMEM_EMBED": "none", "DISPLAY": "", "WAYLAND_DISPLAY": ""}
    output = tmp_path / "desktop.log"
    with output.open("wb") as log, subprocess.Popen(
        [sys.executable, "-c", "from lmem import desktop; desktop._PORT = 0; desktop.main()"],
        cwd=tmp_path, env=env, stdout=log, stderr=subprocess.STDOUT,
    ) as proc:
        try:
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                text = output.read_text(encoding="utf-8", errors="replace")
                if "未检测到图形会话" in text or proc.poll() is not None:
                    break
                time.sleep(0.05)
            assert "未检测到图形会话" in text, text
            url = re.search(r"http://127\.0\.0\.1:\d+/", text).group()
            with build_opener(ProxyHandler({})).open(url, timeout=5) as response:
                assert response.status == 200
            proc.send_signal(signal.SIGINT)
            assert proc.wait(timeout=10) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
