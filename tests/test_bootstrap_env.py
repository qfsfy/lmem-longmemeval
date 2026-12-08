"""Source updates, optional dependencies and retry behavior at the launch boundary."""
import json
import os
from types import SimpleNamespace

import pytest

from scripts import bootstrap_env as bootstrap


@pytest.mark.parametrize(("argv", "expected"), [
    (["--store", "serve", "demo"], set()),
    (["ingest", "mcp"], set()),
    (["--config", "my settings.json", "serve"], {"ui", "api", "mcp"}),
    (["serve", "--no-api"], {"ui", "mcp"}),
    (["--embed=small", "api"], {"embeddings", "api"}),
    (["--embed=fastembed", "demo"], {"embeddings"}),
    (["--embed=gemini", "demo"], set()),
    (["mcp"], {"mcp"}),
    (["connect", "status"], set()),
    (["connect", "codex"], {"mcp"}),
    (["serve", "--help"], set()),
])
def test_cli_dependencies_follow_parsed_command(argv, expected, capsys):
    assert bootstrap.cli_extras(argv) == expected
    assert capsys.readouterr() == ("", "")


def test_dependency_check_includes_versions_transitive_extras_and_markers(monkeypatch):
    packages = {"upstream": SimpleNamespace(name="upstream", version="1.5",
                requires=["optional[cli]>=2; extra == 'gui'", "unused; python_version < '2'"]),
                "optional": SimpleNamespace(name="optional", version="2.0",
                requires=["leaf; extra == 'cli'"])}

    def distribution(name):
        if name not in packages:
            raise bootstrap.metadata.PackageNotFoundError(name)
        return packages[name]

    monkeypatch.setattr(bootstrap.metadata, "distribution", distribution)
    assert bootstrap.requirements_met(["upstream>=1"])
    assert not bootstrap.requirements_met(["upstream>=2"])
    assert not bootstrap.requirements_met(["upstream[gui]>=1"])
    packages["leaf"] = SimpleNamespace(name="leaf", version="1", requires=["upstream"])
    assert bootstrap.requirements_met(["upstream[gui]>=1"])


@pytest.mark.parametrize("former_dev", [False, True])
def test_user_setup_retries_and_refreshes_same_version_sources(tmp_path, monkeypatch, former_dev):
    root = tmp_path / "源码 with spaces"
    venv = root / ".lmem-runtime"
    venv.mkdir(parents=True)
    if former_dev:
        (root / ".venv").mkdir()
        (root / ".venv/.lmem-install.json").write_text('{"mode":"dev"}')
    legacy = root / "runs"
    legacy.mkdir()
    (legacy / "interactive.sqlite3").touch()
    module = root / "src/lmem/example.py"
    module.parent.mkdir(parents=True)
    module.write_text("VERSION = 1", encoding="utf-8")
    (root / "pyproject.toml").write_text(
        '[project]\nname="lmem"\nversion="1"\ndependencies=["base"]\n'
        '[project.optional-dependencies]\nui=["web"]\n', encoding="utf-8")
    monkeypatch.setattr(bootstrap, "ROOT", root)
    monkeypatch.setattr(bootstrap.sys, "prefix", str(venv))
    monkeypatch.setattr(bootstrap, "installed_from_checkout", lambda project, mode: True)
    installed = {"pip>=26.2"}
    monkeypatch.setattr(bootstrap, "requirements_met", lambda reqs: installed.issuperset(reqs))
    attempts = []

    def install(argv, **kwargs):
        attempts.append(argv[-1])
        if len(attempts) == 1:
            raise bootstrap.subprocess.CalledProcessError(1, "pip")
        installed.add("base")
        if argv[-1] == ".[ui]":
            installed.add("web")

    monkeypatch.setattr(bootstrap.subprocess, "run", install)
    with pytest.raises(bootstrap.subprocess.CalledProcessError):
        bootstrap.ensure("user", set())
    assert not (venv / ".lmem-install.json").exists()
    bootstrap.ensure("user", set())
    from lmem.listener import paths
    monkeypatch.setattr(paths, "_REPO_ROOT", None)
    assert (paths.data_root({}) == legacy) == (not former_dev)
    assert paths.data_root({"LMEM_DATA_DIR": str(root / "custom")}) == root / "custom"
    bootstrap.ensure("user", set())
    bootstrap.ensure("user", {"ui"})
    bootstrap.ensure("user", {"ui"})
    module.write_text("VERSION = 2", encoding="utf-8")
    bootstrap.ensure("user", set())
    assert attempts == [".", ".", ".[ui]", "."]


@pytest.mark.parametrize(("mode", "directory"), [("dev", ".venv"), ("user", ".lmem-runtime")])
def test_ready_venv_with_old_pip_stays_offline(tmp_path, monkeypatch, mode, directory):
    prefix = tmp_path / directory
    prefix.mkdir()
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="lmem"\nversion="1"\ndependencies=["base"]\n'
        '[project.optional-dependencies]\ndev=["pytest"]\n', encoding="utf-8")
    monkeypatch.setattr(bootstrap, "ROOT", tmp_path)
    monkeypatch.setattr(bootstrap.sys, "prefix", str(prefix))
    monkeypatch.setattr(bootstrap, "installed_from_checkout", lambda *args: True)
    monkeypatch.setattr(bootstrap, "requirements_met", lambda specs: "pip>=26.2" not in specs)
    monkeypatch.setattr(bootstrap.subprocess, "run", lambda *a, **kw: pytest.fail("ran pip offline"))
    (prefix / ".lmem-install.json").write_text(json.dumps(
        {"mode": mode, "source": bootstrap.source_digest(mode, root=tmp_path)}))
    bootstrap.ensure(mode, set())


def test_user_launch_loads_checkout_dotenv_from_another_directory(tmp_path, monkeypatch):
    from systems.config import load_checkout_env

    runtime = tmp_path / ".lmem-runtime"
    runtime.mkdir()
    (runtime / ".lmem-install.json").touch()
    (tmp_path / ".env").write_text("LMEM_TEST_CHECKOUT=restored\n", encoding="utf-8")
    monkeypatch.setattr(bootstrap.sys, "prefix", str(runtime))
    monkeypatch.setattr(os, "environ", {})
    load_checkout_env(runtime / "Lib")
    assert os.environ["LMEM_TEST_CHECKOUT"] == "restored"
