"""Exercise the desktop setup path with separate temporary host and memory profiles."""
import json

import pytest

from lmem import apiprofiles, autoconfig, settings
from lmem.desktop import HTTPError, State
from lmem.listener import hooks_install


@pytest.fixture
def desktop(tmp_path, monkeypatch):
    from systems import config
    monkeypatch.setattr(config, "load_env", lambda *args: None)
    monkeypatch.setattr(apiprofiles, "_STATE", None)
    for key in ("LMEM_SPACE", "LMEM_STORE", "LMEM_LISTEN_DIR", "LMEM_CONFIG"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("LMEM_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    state = State(config_path=tmp_path / "data" / "settings.json", space="work")
    yield state
    state.close()


def setup(state, action="apply", agent="claude-code", mode="automatic"):
    return state.assistant_setup(action, {"agent": agent, "mode": mode, "space": "work"},
                                 state.view_revision())


@pytest.mark.parametrize("agent", ["claude-code", "codex"])
def test_modes_permissions_and_status(desktop, agent):
    other = "codex" if agent == "claude-code" else "claude-code"
    desktop.listener.set_source(other, True)  # old, paused permissions
    assert setup(desktop, agent=agent)["ok"]
    assert autoconfig._mcp_entry(agent)[0]["env"]["LMEM_ASSISTANT_AUTOMATIC"] == "1"
    assert desktop.memory.space == "work"
    info = setup(desktop, "status", agent)
    assert info["automatic"] and info["configured"] and info["capture"]
    assert not info["last_event"] and not info["last_mcp_read_at"] and not info["last_recall_at"]
    assert not desktop.listener.config.sources[other]
    assert not autoconfig.agent_config_path(other).exists()
    assert not hooks_install.hook_config_path(other).exists()
    again = setup(desktop, agent=agent)
    assert all(step.get("unchanged") for step in again["steps"] if step.get("path"))
    # Adding a second assistant while enabled keeps the existing authorization.
    assert setup(desktop, agent=other)["ok"]
    assert setup(desktop, agent=agent, mode="on-demand")["ok"]
    assert "LMEM_ASSISTANT_AUTOMATIC" not in autoconfig._mcp_entry(agent)[0]["env"]
    assert desktop.listener.config.sources[other]
    info = setup(desktop, "status", agent)
    assert info["configured"] and not info["capture"] and not info["automatic"]
    assert not hooks_install.status(agent, desktop.listen_root)["present"]


def test_corrupt_hook_reports_completed_changes_and_allows_retry(desktop):
    path = hooks_install.hook_config_path("claude-code")
    path.parent.mkdir(parents=True)
    path.write_text("{ broken", encoding="utf-8")
    mcp = autoconfig.agent_config_path("claude-code")
    previous = {"mcpServers": {"original": {"command": "preserve"}}}
    mcp.write_text(json.dumps(previous), encoding="utf-8")
    result = setup(desktop)
    assert not result["ok"] and result["failed_step"] == "安装自动记忆"
    assert len(result["steps"]) == 1 and result["steps"][0]["backup"]
    assert json.loads(mcp.read_text(encoding="utf-8"))["mcpServers"]["original"] == {"command": "preserve"}
    assert not desktop.listener.config.capture_allowed("claude-code")
    assert path.read_text(encoding="utf-8") == "{ broken"
    path.write_text("{}", encoding="utf-8")
    assert setup(desktop)["ok"]


def test_switching_to_on_demand_stops_capture_even_if_host_config_cannot_be_updated(desktop, monkeypatch):
    assert setup(desktop)["ok"]
    def read_only(*args, **kwargs):
        raise PermissionError("read-only host settings")
    monkeypatch.setattr(autoconfig, "connect", read_only)
    out = setup(desktop, mode="on-demand")
    assert not out["ok"] and not desktop.listener.config.capture_allowed("claude-code")


def test_probe_calls_real_mcp_and_rejects_changed_launch_settings(desktop):
    pytest.importorskip("mcp")
    assert setup(desktop, mode="on-demand")["ok"]
    result = setup(desktop, "probe")
    assert result["ok"], result
    assert result["space"] == "work" and result["tool_count"] >= 3
    status = setup(desktop, "status")
    assert not any(status[k] for k in ("last_event", "last_recall_at", "last_mcp_read_at", "last_mcp_write_at"))
    mcp = autoconfig.agent_config_path("claude-code")
    settings = json.loads(mcp.read_text(encoding="utf-8"))
    settings["mcpServers"][autoconfig.SERVER_KEY]["env"]["PYTHONPATH"] = "/modified"
    mcp.write_text(json.dumps(settings), encoding="utf-8")
    assert not setup(desktop, "probe")["ok"]


def test_rejects_unsupported_host_and_stale_space_before_writing(desktop):
    with pytest.raises(ValueError):
        setup(desktop, agent="chatgpt")
    with pytest.raises(HTTPError):
        desktop.assistant_setup("apply", {"agent": "codex", "mode": "automatic", "space": "other"},
                                desktop.view_revision())
    with pytest.raises(HTTPError):
        desktop.assistant_setup("apply", {"agent": "codex", "mode": "automatic", "space": "work"}, "")
    assert not autoconfig.agent_config_path("codex").exists()


def test_derived_space_allows_only_on_demand_before_any_host_writes(desktop):
    settings.patch_document({"memory": {"derived_only": True, "source_excerpts": False}},
                            desktop.config_result.path)
    with pytest.raises(HTTPError, match="按需记忆"):
        setup(desktop)
    assert not autoconfig.agent_config_path("claude-code").exists()
    assert not hooks_install.hook_config_path("claude-code").exists()
    assert setup(desktop, mode="on-demand")["ok"]


@pytest.mark.parametrize("agent", ["claude-code", "codex"])
def test_preserves_explicitly_disabled_host_hooks(desktop, agent):
    if agent == "claude-code":
        path = hooks_install.hook_config_path(agent)
        content = '{"disableAllHooks": true}'
    else:
        path = autoconfig.agent_config_path(agent)
        content = '[features]\nhooks = false\n'
    path.parent.mkdir(parents=True)
    path.write_text(content, encoding="utf-8")
    result = setup(desktop, agent=agent)
    assert not result["ok"] and result["steps"] == []
    assert "按需" in result["message"]
    assert path.read_text(encoding="utf-8") == content
