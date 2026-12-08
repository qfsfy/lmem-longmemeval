"""Exercise Python entry point selection, web options and research command dispatch."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from lmem import cli
from scripts import bootstrap_env, launch


ROOT = Path(__file__).resolve().parents[1]
PYTHON_ENTRY = Path("launch/dev/lmem.py")


def test_python_entry_creates_selected_venv_and_preserves_argv(tmp_path):
    checkout = tmp_path / "中文 源码 & %PATH% !"
    files = [PYTHON_ENTRY, "pyproject.toml", "scripts/launch.py", "scripts/launch_status.py",
             "src/lmem/cli.py", launch.setup_path(), "scripts/bootstrap_unix.sh"]
    files.extend(p.relative_to(ROOT) for p in (ROOT / "scripts/windows").glob("*.ps1"))
    for name in files:
        target = checkout / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    # Install only a recording CLI in the real freshly created virtual environment.
    # No network or developer packages are needed to observe executable, argv and cwd.
    (checkout / "scripts/bootstrap_env.py").write_text(
        "import json, pathlib, sys, sysconfig\n"
        "pkg = pathlib.Path(sysconfig.get_path('purelib')) / 'lmem'\n"
        "pkg.mkdir(exist_ok=True)\n"
        "for name in ('cli', 'desktop'):\n"
        "    (pkg / (name + '.py')).write_text("
        "'import os,sys,json; print(json.dumps([sys.prefix,os.getcwd(),"
        "os.environ.get(\"LMEM_ASSET_ROOT\"),sys.argv[1:]]))')\n"
        "(pathlib.Path(sys.prefix)/'requested.json').write_text(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8")
    env = os.environ.copy()
    for key in ("LMEM_LAUNCH_MODE", "LMEM_ASSET_ROOT"):
        env.pop(key, None)

    def invoke(args, override=None):
        child_env = env if override is None else dict(env, LMEM_LAUNCH_MODE=override)
        return subprocess.run([sys.executable, "-X", "utf8", str(checkout / PYTHON_ENTRY), *args],
                              env=child_env, cwd=tmp_path, capture_output=True, encoding="utf-8",
                              errors="replace", timeout=120)

    (checkout / ".venv").mkdir()  # An unmarked directory is not a dev opt-in.
    user = checkout / ".lmem-runtime"
    args = ["--config", "my file.json", "--port", "7861", "--embed", "small"]
    first = invoke(["web", *args])
    assert first.returncode == 0, first.stderr
    assert json.loads(first.stdout) == [str(user), str(tmp_path), str(checkout), ["serve", *args]]
    assert json.loads((user / "requested.json").read_text()) == ["user", "--cli", "serve", *args]
    dev = checkout / ".venv"
    result = invoke(["desktop", "--help"], override="dev")
    assert result.returncode == 0, result.stderr
    assert json.loads((dev / "requested.json").read_text()) == ["dev", "desktop"]
    (dev / ".lmem-dev").touch()
    result = invoke(["--help"])
    assert result.returncode == 0, result.stderr
    # Exactly one CLI invocation, without a launcher help preamble.
    assert json.loads(result.stdout) == [str(dev), str(tmp_path), str(checkout), ["--help"]]
    result = invoke(["ingest", "shell & 中文"], override="user")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [str(user), str(tmp_path), str(checkout), ["ingest", "shell & 中文"]]


def test_python_entry_rejects_invalid_mode_and_partial_zip(tmp_path):
    for override in (" ", 'dev & echo unsafe'):
        with pytest.raises(ValueError, match="LMEM_LAUNCH_MODE"):
            launch.resolve_mode(tmp_path, {"LMEM_LAUNCH_MODE": override})
    (tmp_path / PYTHON_ENTRY.parent).mkdir(parents=True)
    shutil.copyfile(ROOT / PYTHON_ENTRY, tmp_path / PYTHON_ENTRY)
    result = subprocess.run([sys.executable, "-X", "utf8", str(tmp_path / PYTHON_ENTRY)],
                            cwd=tmp_path, env=dict(os.environ, LMEM_LAUNCH_MODE="user"),
                            capture_output=True, encoding="utf-8")
    assert result.returncode == 1 and "完整解压到可写目录" in result.stderr
    assert not (tmp_path / ".lmem-runtime").exists()


def test_web_alias_honors_config_and_global_options_on_either_side(tmp_path):
    config = tmp_path / "settings with spaces.json"
    document = json.loads((ROOT / "configs/lmem.example.json").read_text(encoding="utf-8"))
    document["profiles"][0].update(protocol="openai", base_url="https://llm.example/v1", model="local")
    document["embedding"].update(tier="openai", base_url="https://embed.example/v1", model="vectors")
    config.write_text(json.dumps(document), encoding="utf-8")
    args = cli.build_parser().parse_args(["--space", "work", "serve", "--port", "7861", "--config", str(config)])
    effective = cli.runtime_config(args)
    assert (args.port, args.space, effective.protocol, effective.embed_tier) == (7861, "work", "openai", "openai")
    argv = ["serve", "--port=7861", "--llm", "openai", "--embed", "small", "--no-api"]
    assert bootstrap_env.cli_extras(argv) == {"ui", "mcp", "embeddings"}


@pytest.mark.parametrize(("args", "expected"), [
    (["eval", "--system", "v5"], []),
    (["judge", "my.jsonl", "--ref", "data.json"], []),
    (["test", "-k", "example"], ["dev"]),
    (["cli", "--embed", "none", "demo"], ["--cli", "--embed", "none", "demo"]),
    (["web", "--config", "my.json", "--embed=small"], ["--cli", "serve", "--config", "my.json", "--embed=small"]),
])
def test_only_cli_options_reach_dependency_inference(monkeypatch, args, expected):
    requested = []
    monkeypatch.setattr(launch.os, "environ", {})
    def prepare(argv, **kwargs):
        requested.extend(argv)
        return 17
    monkeypatch.setattr(launch.subprocess, "call", prepare)
    assert launch.main("user", args) == 17
    assert requested[requested.index("user") + 1:] == expected
    assert ("LMEM_ASSET_ROOT" in launch.os.environ) == (args[0] != "test")


@pytest.mark.parametrize(("argv", "message"), [
    (["eval", "--", "--data", "absent.json"], "找不到评测数据文件"),
    (["judge", "absent.jsonl"], "找不到预测文件"),
    (["judge", "result.jsonl", "--ref", "absent.json"], "找不到参考数据"),
])
def test_missing_research_data_gives_actionable_error(tmp_path, monkeypatch, capsys, argv, message):
    (tmp_path / "result.jsonl").touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(launch, "ROOT", tmp_path)
    monkeypatch.setattr(launch.os, "environ", {})
    monkeypatch.setattr(launch.sys, "argv", [])
    monkeypatch.setattr(launch.subprocess, "call", lambda *args, **kw: 0)
    with pytest.raises(SystemExit) as exc:
        launch.main("user", argv)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
