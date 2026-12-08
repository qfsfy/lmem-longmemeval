"""Exercise the read-only diagnostic independently of the active developer venv."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from scripts import launch_status as doctor


def test_uninitialized_status_is_readonly_and_honors_dotenv(tmp_path, monkeypatch, capsys):
    root = tmp_path / "解压 目录"
    root.mkdir()
    (root / "pyproject.toml").write_bytes((doctor.ROOT / "pyproject.toml").read_bytes())
    data = tmp_path / "existing memory"
    (root / ".env").write_text(f"LMEM_DATA_DIR={data}\nLMEM_API_KEY=secret-withheld\n", encoding="utf-8")
    monkeypatch.delenv("LMEM_DATA_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(doctor.autoconfig, "AGENT_ORDER", [])
    before = sorted(root.rglob("*"))
    doctor.report(root, "user", "默认", root / ".lmem-runtime")
    out = capsys.readouterr().out
    assert "user（默认）" in out and "未创建" in out and str(data) in out
    assert "secret-withheld" not in out
    assert all(group in out for group in ("base", "ui", "api", "desktop", "mcp", "embeddings", "dev"))
    assert sorted(root.rglob("*")) == before and not data.exists()


def test_diagnostic_uses_target_python_and_preserves_legacy_data(tmp_path):
    import venv
    root = tmp_path / "项目目录"
    runtime = root / ".lmem-runtime"
    venv.EnvBuilder(with_pip=False).create(runtime)
    (runtime / ".lmem-use-runs").touch()
    (root / "pyproject.toml").write_bytes((doctor.ROOT / "pyproject.toml").read_bytes())
    env = os.environ.copy()
    env.update(LMEM_LAUNCH_MODE="user", LMEM_DATA_DIR="")
    result = subprocess.run([sys.executable, "-B", "-I", "-X", "utf8", doctor.__file__, "--root", root],
                            cwd=tmp_path, env=env, encoding="utf-8", capture_output=True, check=True)
    assert "user（LMEM_LAUNCH_MODE）" in result.stdout
    assert str(root / "runs") in result.stdout and ".lmem-use-runs  启用" in result.stdout
    assert f"（{sys.version.split()[0]}）" in result.stdout
    assert "需要准备" in result.stdout
    assert not (runtime / ".lmem-install.json").exists()
    assert not (root / "runs").exists()


def test_ready_status_reads_installed_metadata_instead_of_checkout_egg_info(tmp_path, monkeypatch):
    import venv

    root = tmp_path / "source"
    prefix = root / ".venv"
    venv.EnvBuilder(with_pip=True).create(prefix)
    (prefix / ".lmem-dev").touch()
    (root / "pyproject.toml").write_text(
        '[project]\nname="lmem"\nversion="1"\ndependencies=[]\n[project.optional-dependencies]\ndev=[]\n',
        encoding="utf-8")
    python = prefix / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    site = subprocess.check_output([python, "-I", "-X", "utf8", "-c",
                                    "import sysconfig;print(sysconfig.get_path('purelib'))"], encoding="utf-8").strip()
    dist = Path(site) / "lmem-1.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: lmem\nVersion: 1\n", encoding="utf-8")
    (dist / "direct_url.json").write_text(json.dumps({"url": root.as_uri(), "dir_info": {"editable": True}}))
    monkeypatch.delenv("LMEM_LAUNCH_MODE", raising=False)
    result = subprocess.check_output([sys.executable, "-B", "-I", "-X", "utf8", doctor.__file__,
                                      "--root", root], cwd=root, encoding="utf-8")
    assert "就绪状态  已就绪" in result and "dev（.venv/.lmem-dev）" in result
    assert not (prefix / ".lmem-install.json").exists()


@pytest.mark.parametrize(("agent", "make_doc", "filename"), [
    ("claude-code", lambda cmd: json.dumps({"mcpServers": {"lmem-memory": {"command": cmd}}}), ".claude.json"),
    ("codex", lambda cmd: '[mcp_servers.lmem-memory]\ncommand = ' + json.dumps(cmd), "config.toml"),
    ("opencode", lambda cmd: json.dumps({"mcp": {"lmem-memory": {"command": [cmd, "-m", "lmem.mcp_server"]}}}), "opencode.json"),
    ("zcode", lambda cmd: json.dumps({"mcp": {"servers": {"lmem-memory": {"command": cmd}}}}), "config.json"),
])
def test_stale_and_current_mcp_commands_are_inspected_without_execution(tmp_path, monkeypatch, agent, make_doc, filename):
    path = tmp_path / filename
    current = Path(sys.executable)
    monkeypatch.setattr(doctor.autoconfig, "AGENT_ORDER", [agent])
    monkeypatch.setattr(doctor.autoconfig, "agent_config_candidates", lambda _: [path])
    path.write_text(make_doc(str(tmp_path / "old" / "python")), encoding="utf-8")
    assert f"connect {agent}" in " ".join(doctor.agent_diagnostics(current))
    path.write_text(make_doc(str(current)), encoding="utf-8")
    assert "与当前环境" in " ".join(doctor.agent_diagnostics(tmp_path / "another-python"))
    assert "已指向当前环境" in " ".join(doctor.agent_diagnostics(current))
    path.write_text("malformed-secret-content", encoding="utf-8")
    msg = " ".join(doctor.agent_diagnostics(current))
    assert "未核实" in msg and "malformed-secret-content" not in msg


@pytest.mark.parametrize(("version", "detected"), [("0.0.0.0", None), ("", None), ("130.0.1.0", "130.0.1.0")])
def test_webview2_registry_checks_both_scopes(monkeypatch, version, detected):
    registry = SimpleNamespace(HKEY_CURRENT_USER=1, HKEY_LOCAL_MACHINE=2, KEY_READ=8, KEY_WOW64_32KEY=4,
                               OpenKey=MagicMock(side_effect=[FileNotFoundError(), MagicMock()]),
                               QueryValueEx=lambda *_: (version, 1))
    monkeypatch.setitem(sys.modules, "winreg", registry)
    assert doctor.webview2_version() == detected
    assert registry.OpenKey.call_args.args[-1] == 12


def test_opencode_jsonc_preserves_quoted_punctuation(tmp_path):
    path = tmp_path / "opencode.jsonc"
    path.write_text('''{ // agent preferences
      "url": "https://example.invalid/commas,]",
      "mcp": { /* serialized command */ "lmem-memory": {
        "command": ["/old path/bin/python", "-m", "lmem.mcp_server",],
      }, },
    }''', encoding="utf-8")
    assert doctor.registered_command("opencode", path) == "/old path/bin/python"
