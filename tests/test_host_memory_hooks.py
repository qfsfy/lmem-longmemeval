"""Public Claude Code and Codex hook protocols, isolated from host configuration."""

import json
import os
from datetime import datetime
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import pytest

from lmem.listener import fileops, hook_main, hooks_install, spool
from lmem.listener.config import ListenConfig
from lmem.listener.service import ListenerService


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


@pytest.fixture
def capture(tmp_path):
    cfg = ListenConfig(enabled=True, rounds_per_store=1, session_idle_minutes=10)
    cfg.set_source("codex", True)
    cfg.save(tmp_path / "config.json")
    timestamp = "2026-10-26T10:00:00"
    clock = [datetime.fromisoformat(timestamp).timestamp()]
    calls = []

    def emit(event, *, session="s", channel="hook", **extra):
        assert spool.append_event_result(tmp_path, dict(
            ts=timestamp, agent="codex", channel=channel, session_id=session, event=event, **extra))

    def ingest(session):
        calls.append([turn.content for turn in session.turns])
        return {"atoms": 1}

    svc = ListenerService(tmp_path, ingest, clock=lambda: clock[0])
    return svc, emit, spool.session_file(tmp_path / "inbox", "codex", "s"), calls, clock


def test_success_redacts_only_the_committed_prefix(capture, tmp_path):
    svc, emit, path, calls, clock = capture
    transcript = tmp_path / "external.jsonl"
    transcript.write_bytes(b"host-owned")
    emit("user_prompt", prompt="first")
    with path.open("ab") as stream:
        stream.write(b"bad-json\r\n")
    emit("user_prompt", prompt="second", _spool_line=1000)
    emit("stop", assistant="reply", transcript_path=str(transcript))
    emit("user_prompt", prompt="third")
    ingest = svc.ingest_fn

    def ingest_while_writing(session):
        emit("stop", assistant="later")
        with path.open("ab") as stream:
            stream.write(b'{"prompt":"\xe5\x90')
        before.extend(path.read_bytes().splitlines(keepends=True))
        return ingest(session)

    before = []
    svc.ingest_fn = ingest_while_writing
    svc.poll()
    svc.ingest_fn = ingest
    assert calls == [["first"]]
    assert fileops.load_state(tmp_path / "state.json")["files"][path.name]["consumed"] == 5
    assert path.read_bytes() == b"\n" * 2 + b"".join(before[2:])
    for count in (4, 6):
        clock[0] += 60
        svc.poll()
        assert path.read_bytes() == b"\n" * count + b"".join(before[count:])
    assert calls == [["first"], ["second", "reply"], ["third", "later"]]
    assert transcript.read_bytes() == b"host-owned"
    clock[0] += 700
    svc.poll()
    assert path.read_bytes().endswith(before[-1])  # incomplete UTF-8 survives idle finalization
    with path.open("ab") as stream:
        stream.write(b'\x8c","event":"user_prompt"}\n')
    emit("stop", assistant="last")
    svc.poll()
    assert calls[-1] == ["同", "last"]
    assert all("first" not in p.read_text("utf-8") for p in tmp_path.rglob("*.json*"))


def test_failed_ingest_preserves_body_and_failed_cleanup_never_reingests(capture, tmp_path, monkeypatch):
    svc, emit, path, calls, clock = capture
    emit("user_prompt", prompt="private question")
    emit("stop", assistant="private reply")
    original = path.read_bytes()

    def fail(*_):
        raise OSError("busy")

    with monkeypatch.context() as patch:
        patch.setattr(svc, "ingest_fn", fail)
        svc.poll()
    assert path.read_bytes() == original
    clock[0] += 61
    with monkeypatch.context() as patch:
        patch.setattr(spool, "redact_prefix", fail)
        svc.poll()
    assert path.read_bytes() == original
    restarted = ListenerService(tmp_path, svc.ingest_fn, clock=svc.clock)
    restarted.poll()
    assert path.read_bytes() == b"\n\n"
    assert "private" not in (tmp_path / "state.json").read_text("utf-8")
    stale = fileops.load_state(tmp_path / "state.json")["files"][path.name]
    old = tmp_path / "archive" / "old.jsonl"
    old.parent.mkdir()
    old.write_bytes(original)
    clock[0] += 700
    restarted.poll()
    assert not path.exists() and old.read_bytes() == original
    receipt, = old.parent.glob(path.name + ".*")
    assert json.loads(receipt.read_bytes()) == {"version": 1, "events": 2}
    assert calls == [["private question", "private reply"]]
    emit("user_prompt", prompt="new generation")
    restarted._redact_delivered(path, stale)
    assert b"new generation" in path.read_bytes()


def test_legacy_pending_rounds_and_late_cross_channel_duplicates(capture, tmp_path):
    svc, emit, path, calls, clock = capture
    for prompt in ("one", "two"):
        emit("user_prompt", prompt=prompt)
        emit("stop", assistant="ok")
    svc._fold_all(clock[0])

    def legacy(state):
        for row in state["files"][path.name]["rounds"]:
            row.pop("spool_end")
        return "structural"

    fileops.state_transaction(tmp_path, legacy)
    svc.poll()
    assert b"two" in path.read_bytes()  # legacy entries have no safe line boundary
    clock[0] += 60
    svc.poll()
    assert path.read_bytes() == b"\n" * 4
    emit("turn", session="duplicate", channel="mcp", role="user", content="two")
    emit("turn", session="duplicate", channel="mcp", role="assistant", content="ok")
    clock[0] += 60
    svc.poll()
    assert spool.session_file(path.parent, "codex", "duplicate").read_bytes() == b"\n\n"
    assert calls == [["one", "ok"], ["two", "ok"]]


def test_idle_state_write_failure_keeps_new_appends_after_old_offset(capture, tmp_path, monkeypatch):
    svc, emit, path, calls, clock = capture
    emit("user_prompt", prompt="old")
    emit("stop", assistant="ok")
    svc.poll()
    clock[0] += 700
    write = fileops.atomic_write_json

    def fail_drop(target, state, **options):
        if target.name == "state.json" and not state.get("files"):
            raise OSError("disk full")
        write(target, state, **options)

    with monkeypatch.context() as patch:
        patch.setattr(fileops, "atomic_write_json", fail_drop)
        svc._idle_finalize(clock[0], attempted=False)
    assert path.read_bytes() == b"\n\n"
    assert path.name in fileops.load_state(tmp_path / "state.json")["files"]
    emit("user_prompt", prompt="new")
    emit("stop", assistant="ok")
    svc.poll()
    assert calls == [["old", "ok"], ["new", "ok"]]


def test_legacy_consumed_count_alone_does_not_authorize_removal(capture, tmp_path):
    svc, emit, path, calls, clock = capture
    emit("user_prompt", prompt="uncertain")
    emit("stop", assistant="ok")
    body = path.read_bytes()
    fileops.atomic_write_json(tmp_path / "state.json", {"files": {path.name: {
        "consumed": 2, "rounds": [], "last_event_ts": "2026-10-26T10:00:00"}}})
    clock[0] += 700
    svc.poll()
    assert path.read_bytes() == body and not calls
    assert not (tmp_path / "archive").exists()
    emit("user_prompt", prompt="next")
    emit("stop", assistant="ok")
    svc.poll()
    assert calls == [["next", "ok"]]
    assert path.read_bytes() == body + b"\n\n"


def test_stale_fold_cannot_revive_an_archived_file(capture, tmp_path, monkeypatch):
    svc, emit, path, calls, clock = capture
    emit("user_prompt", prompt="old")
    emit("stop", assistant="ok")
    clock[0] += 700
    fold = svc._fold_events

    def replace_generation(state, events):
        rows = fold(state, events)
        ListenerService(tmp_path, svc.ingest_fn, clock=svc.clock).poll()
        assert not path.exists()
        emit("user_prompt", prompt="new")
        emit("stop", assistant="ok")
        return rows

    with monkeypatch.context() as patch:
        patch.setattr(svc, "_fold_events", replace_generation)
        svc._fold_all(clock[0])
    clock[0] += 60
    svc.poll()
    assert calls == [["old", "ok"], ["new", "ok"]]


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
