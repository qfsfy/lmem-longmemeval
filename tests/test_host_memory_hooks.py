"""Public Claude Code and Codex hook protocols, isolated from host configuration."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import pytest

from lmem.listener import hook_main, hooks_install, spool
from lmem.listener.config import ListenConfig


@pytest.mark.parametrize("agent,variable,filename", [
    ("codex", "CODEX_HOME", "hooks.json"),
    ("claude-code", "CLAUDE_CONFIG_DIR", "settings.json"),
])
def test_install_upgrade_and_remove_only_owned_handlers(tmp_path, monkeypatch, agent, variable, filename):
    home = tmp_path / "测试 profile"
    home.mkdir()
    monkeypatch.setenv(variable, str(home))
    path = home / filename
    foreign = {"type": "command", "command": 'python "D:/other/hook_main.py" --agent codex --listen-root "D:/other"'}
    original = {"hooks": {"Stop": [{"hooks": [foreign]}], "OtherEvent": []},
                "description": "other preferences"}
    path.write_text(json.dumps(original), encoding="utf-8")
    root = tmp_path / "memory space"
    assert not hooks_install.install(agent, root)["auto_recall"]
    assert hooks_install.install(agent, root, recall=True)["auto_recall"]
    assert hooks_install.install(agent, root, recall=True)["auto_recall"]
    hooks = json.loads(path.read_text(encoding="utf-8"))["hooks"]
    assert len(hooks["UserPromptSubmit"]) == 1
    assert hooks["Stop"][0]["hooks"] == [foreign]
    assert len(hooks["Stop"]) == 2
    assert not list(home.glob("*.toml"))
    assert hooks_install.uninstall(agent)["removed"]
    assert json.loads(path.read_text(encoding="utf-8")) == original


@pytest.mark.parametrize("agent", ["claude-code", "codex"])
def test_native_hook_protocol_and_capture_consent(tmp_path, monkeypatch, capsys, agent):
    root = tmp_path / "memory"
    root.mkdir()
    cfg = ListenConfig(enabled=True, require_consumer_alive=False)
    cfg.set_source(agent, True)
    cfg.save(root / "config.json")
    calls = []
    recall = ModuleType("lmem.listener.recall")

    def recall_context(*args):
        calls.append(args)
        return "来源为旧会话的事实"

    recall.recall_context = recall_context
    monkeypatch.setitem(sys.modules, recall.__name__, recall)
    event = {"session_id": "s1", "turn_id": "t1", "hook_event_name": "UserPromptSubmit",
             "prompt": "之前我说了什么？"}
    monkeypatch.setattr(hook_main, "_read_stdin_json", lambda: event)
    argv = ["--agent", agent, "--listen-root", str(root)]
    assert hook_main.main(argv) == 0
    assert capsys.readouterr().out == ""
    assert not calls
    assert hook_main.main([*argv, "--recall"]) == 0
    assert json.loads(capsys.readouterr().out) == {"hookSpecificOutput": {
        "hookEventName": "UserPromptSubmit", "additionalContext": "来源为旧会话的事实"}}
    assert calls == [(root, agent, "s1", event["prompt"])]
    event = {"session_id": "s1", "turn_id": "t1", "hook_event_name": "Stop",
             "last_assistant_message": "这是当前回复。"}
    assert hook_main.main([*argv, "--recall"]) == 0
    assert capsys.readouterr().out == ""
    log = spool.session_file(root / "inbox", agent, "s1")
    items, n = spool.read_events(log, 0)
    assert n == 3
    assert items[-1]["assistant"] == "这是当前回复。"
    assert items[-1]["reply_source"] == "last_assistant_message"
    assert items[-1]["auto_memory"] is True
    if agent == "codex":
        assert items[-1]["turn_id"] == "t1"
    assert "来源为旧会话的事实" not in log.read_text(encoding="utf-8")

    event = {"hook_event_name": "UserPromptSubmit", "prompt": "无会话"}
    assert hook_main.main([*argv, "--recall"]) == 0
    assert not spool.session_file(root / "inbox", agent, "unknown").exists()
    event.update(session_id="s1", agent_id="subagent")
    assert hook_main.main([*argv, "--recall"]) == 0
    assert spool.read_events(log, 0)[1] == n

    event = {"session_id": "s2", "hook_event_name": "UserPromptSubmit", "prompt": "新轮"}
    cfg.set_source(agent, False)
    cfg.save(root / "config.json")
    assert hook_main.main([*argv, "--recall"]) == 0
    assert not spool.session_file(root / "inbox", agent, "s2").exists()
    assert len(calls) == 1 and capsys.readouterr().out == ""


@pytest.mark.skipif(os.name != "nt", reason="Windows host shells")
@pytest.mark.parametrize("shell", ["powershell.exe", "cmd.exe"])
@pytest.mark.parametrize("dirname", ["空 格 & O'Brien", "空 格 $HOME %PATH% ! tick`"])
def test_codex_windows_command_runs_in_both_shells(tmp_path, shell, dirname):
    folder = tmp_path / dirname
    folder.mkdir()
    script = folder / "hook.py"
    script.write_text("import json, sys\nprint(json.dumps([sys.argv[1:], json.load(sys.stdin)]))",
                      encoding="utf-8")
    argv = [Path(sys.executable).as_posix(), script.as_posix(), "--listen-root", folder.as_posix()]
    command = hooks_install._windows_codex_command(argv)
    assert hooks_install._command_parts(command) == argv
    assert "--listen-root" in command
    if shell == "cmd.exe":
        # Rust's Windows command runner passes this final argument as a raw
        # string. Python list2cmdline would escape its embedded quotes.
        launch = 'cmd.exe /D /S /C "' + command + '"'
    else:
        launch = [shell, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", command]
    run = subprocess.run(launch, input=b'{"host":"codex"}', capture_output=True, timeout=8)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout) == [argv[2:], {"host": "codex"}]
