"""Publish only Git-selected, allowlisted files and rebuild extracted sources."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import zipfile

import pytest

from scripts import build_release as release


def test_published_configuration_is_offline_even_on_a_configured_machine(tmp_path, monkeypatch):
    from dataclasses import asdict
    from lmem import apiprofiles
    from lmem.config import HarnessConfig, load_config
    from lmem.runtime import RuntimeConfig
    from lmem.settings import default_document

    root = Path(__file__).resolve().parents[1]
    release.audit_default_connections(root)
    release.audit_model_templates()
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "ZAI_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.setenv(key, "host-only")
    for key in list(os.environ):
        if key.startswith("LMEM_"):
            monkeypatch.delenv(key)
    cfg = RuntimeConfig.load(config_path=tmp_path / "first-start.json")
    assert (cfg.protocol, cfg.embed_tier, cfg.fallback.enabled) == ("mock", "none", False)
    assert not any((cfg.base_url, cfg.model, cfg.api_key, cfg.embed_url, cfg.embed_model, cfg.embed_api_key))
    assert json.loads((root / "configs/lmem.example.json").read_text("utf8")) == default_document()
    for harness in (HarnessConfig(), load_config(str(root / "configs/default.yaml"))):
        assert (harness.backend, harness.store_path) == ("mock", ":memory:")
        for model in (harness.flash, harness.flagship, harness.judge):
            assert model.protocol == "openai"
            assert not any((model.name, model.base_url, model.api_key_env, model.api_key(), model.extra_body))
    for preset in [*(asdict(p) for p in apiprofiles.PRESETS), *apiprofiles.EMBED_PRESETS]:
        assert not any(preset.get(key) for key in ("base_url", "model", "api_key"))
    assert {p.protocol for p in apiprofiles.PRESETS} == {"mock", "openai", "openai_responses", "anthropic", "gemini", "ollama"}
    assert {p["tier"] for p in apiprofiles.EMBED_PRESETS} == {"openai", "gemini", "ollama"}


def test_release_audit_rejects_preconfigured_endpoints(tmp_path):
    root = Path(__file__).resolve().parents[1]
    for name in (".env.example", "configs/lmem.example.json", "configs/default.yaml",
                 "src/lmem/config.py", "src/lmem/apiprofiles.py"):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, target)
    target = tmp_path / "configs/lmem.example.json"
    doc = json.loads(target.read_text("utf8"))
    doc["embedding"]["base_url"] = "https://unrelated.example/api"
    target.write_text(json.dumps(doc), encoding="utf8")
    with pytest.raises(ValueError, match="preconfigured"):
        release.audit_default_connections(tmp_path)


def test_sdist_preserves_executable_launchers_from_a_windows_checkout(tmp_path):
    path = tmp_path / "test.tar.gz"
    names = ["run.sh", "scripts/install.sh", "README.md"]
    with tarfile.open(path, "w:gz") as archive:
        for name in names:
            file = tmp_path / name
            file.parent.mkdir(exist_ok=True)
            file.write_bytes(name.encode())
            entry = archive.gettarinfo(str(file), arcname="lmem/" + name)
            entry.mode = 0o666
            with file.open("rb") as contents:
                archive.addfile(entry, contents)
    release.preserve_sdist_script_modes(path)
    with tarfile.open(path) as archive:
        for name in names:
            entry = archive.getmember("lmem/" + name)
            assert entry.mode == (0o755 if name.endswith(".sh") else 0o666)
            assert archive.extractfile(entry).read() == name.encode()
    original_bytes = path.read_bytes()
    release.preserve_sdist_script_modes(path)
    assert path.read_bytes() == original_bytes


def test_all_source_bootstrap_helpers_ship_in_zip_and_sdist():
    root = Path(__file__).resolve().parents[1]
    manifest = (root / "MANIFEST.in").read_text(encoding="utf-8")
    included = {name for line in manifest.splitlines() if line.startswith("include ")
                for name in line.split()[1:]}
    expected = {f"scripts/{name}" for name in release.BOOTSTRAP_SCRIPTS}
    expected.add("scripts/windows/ensure-python.ps1")
    assert expected <= included
    assert expected <= release.REQUIRED_FILES
    regressions = {"tests/test_launch_dispatch.py", "tests/test_launch_status.py",
                   "tests/test_bootstrap_env.py", "tests/test_unix_launch.py", "tests/test_windows_source_launch.py"}
    assert regressions <= included
    assert expected | regressions <= {p.as_posix() for p in release.source_files(root)}


def test_published_oracle_answers_and_scores_match_benchmark():
    prefix = "docs/evidence/oracle500-20261127/"
    evidence = Path(__file__).resolve().parents[1] / prefix

    def load(name):
        return json.loads((evidence / name).read_text(encoding="utf-8"))

    def rows(name):
        return [json.loads(line) for line in (evidence / name).read_text(encoding="utf-8").splitlines()]

    benchmark = load("benchmark.json")
    published = benchmark["publication"]["artifacts"]
    assert len(published) == len({item["path"] for item in published}) == 57
    assert {prefix + item["path"] for item in published} | {prefix + "benchmark.json"} == {
        name for name in release.PUBLIC_EVIDENCE if name.startswith(prefix)
    }
    for item in published:
        raw = (evidence / item["path"]).read_bytes()
        assert len(raw) == item["bytes"]
        assert hashlib.sha256(raw).hexdigest() == item["sha256"]

    hypotheses = rows("hypotheses.jsonl")
    ids = [row["question_id"] for row in hypotheses]
    assert len(ids) == len(set(ids)) == benchmark["dataset"]["questions"] == 500
    assert all(isinstance(row["hypothesis"], str) and row["hypothesis"].strip() for row in hypotheses)
    answer_hash = hashlib.sha256((evidence / "hypotheses.jsonl").read_bytes()).hexdigest()
    summary = load("gpt61-sol-judge/summary.json")
    manifest = load("gpt61-sol-judge/manifest.json")
    assert answer_hash == benchmark["input_hypotheses_sha256"] == summary["input_sha256"] == manifest["input_sha256"]

    audit = rows("single-pass-audit.jsonl")
    assert [row["question_id"] for row in audit] == ids
    assert {row["question_id"]: row["verdict"] for row in audit} == summary["verdicts"]
    counts = Counter(row["verdict"] for row in audit)
    assert set(counts) == {"yes", "no"}
    assert counts["yes"] == summary["passes"] == benchmark["results"]["correct"] == 469
    assert counts["yes"] / len(ids) == summary["overall_accuracy"] == benchmark["results"]["overall_accuracy"]

    batches = manifest["batches"]
    assert len(batches) == 25
    for number, batch in enumerate(batches, 1):
        directory = f"gpt61-sol-judge/batch-{number:02d}"
        attempt = load(directory + "/attempt-01.json")
        assert batch == load(directory + "/manifest.json") == attempt["batch_manifest"]
        assert batch["question_ids"] == ids[(number - 1) * 20:number * 20]
        assert attempt["status"] == "accepted" and attempt["returncode"] == 0
        assert attempt["model"] == manifest["model"] == benchmark["judge"]["model"]
        verdicts = attempt["verdicts"]
        assert [row["question_id"] for row in verdicts] == batch["question_ids"]
        assert all(row["verdict"] == summary["verdicts"][row["question_id"]] for row in verdicts)


def _write(root, name, contents="synthetic release fixture"):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")


@pytest.mark.skipif(shutil.which("git") is None, reason="requires Git")
def test_git_staging_excludes_ignored_local_content_and_keeps_public_files(tmp_path):
    checkout = tmp_path / "checkout with spaces"
    stage = tmp_path / "stage"
    _write(checkout, ".gitignore", "/tests/*\n!/tests/test_public.py\n/docs/private-report.md\n/docs/reviewed.md\n")
    subprocess.run(["git", "init", "-q"], cwd=checkout, check=True)
    for name in release.REQUIRED_FILES | {"docs/reviewed.md", "tests/test_public.py"}:
        _write(checkout, name)
    subprocess.run(["git", "add", "-f", "docs/reviewed.md"], cwd=checkout, check=True)
    for name in ("docs/private-report.md", "tests/test_private.py", "docs/recording.wav",
                 "tests/fixtures/stop_transcript_zcode.jsonl",
                 "docs/evidence/memory-types-20261125/raw-predictions.json"):
        _write(checkout, name, "local content excluded from release")
    subprocess.run(["git", "add", "-f", "tests/fixtures/stop_transcript_zcode.jsonl"], cwd=checkout, check=True)

    files = release.stage_sources(checkout, stage)
    archive = tmp_path / "lmem-source.zip"
    release.write_source_zip(stage, files, archive, "lmem-source")
    release.audit_archive(archive)
    with zipfile.ZipFile(archive) as source:
        names = {name.removeprefix("lmem-source/") for name in source.namelist()}
    assert release.REQUIRED_FILES | {"docs/reviewed.md", "tests/test_public.py"} <= names
    assert {"docs/private-report.md", "tests/test_private.py", "docs/recording.wav",
            "tests/fixtures/stop_transcript_zcode.jsonl",
            "docs/evidence/memory-types-20261125/raw-predictions.json"}.isdisjoint(names)
    assert release.source_files(stage) == files


def test_git_checkout_does_not_fall_back_when_git_cannot_list_files(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    _write(tmp_path, "docs/private-report.md")

    def missing_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(release.subprocess, "check_output", missing_git)
    with pytest.raises(ValueError, match="cannot list Git release candidates"):
        release.source_files(Path(tmp_path))


def test_installed_package_imports_do_not_change_paths_or_proxy_defaults(tmp_path):
    checkout = Path(__file__).resolve().parents[1]
    installed = tmp_path / "site-packages"
    for package in ("src/lmem", "systems"):
        shutil.copytree(checkout / package, installed / Path(package).name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    probe = """
import os
import sys

for key in ('NO_PROXY', 'no_proxy'):
    os.environ.pop(key, None)
sys.path.insert(0, sys.argv[1])
before_path = list(sys.path)

import lmem.cli
import lmem.settings
from lmem import network
from lmem.listener import fileops, paths

assert 'systems' not in sys.modules
assert 'lmem.listener.service' not in sys.modules
assert 'lmem.listener.config' not in sys.modules
assert sys.path == before_path

from lmem.listener import ListenConfig, ListenerService
from systems.model_catalog import normalize_base_url

assert ListenConfig is sys.modules['lmem.listener.config'].ListenConfig
assert ListenerService is sys.modules['lmem.listener.service'].ListenerService
assert normalize_base_url is network.normalize_base_url
assert sys.path == before_path
assert 'NO_PROXY' not in os.environ and 'no_proxy' not in os.environ
"""
    subprocess.run([sys.executable, "-B", "-P", "-c", probe, str(installed)],
                   cwd=tmp_path, check=True)


@pytest.mark.parametrize("dataset", [None, "missing.json"])
def test_eval_reports_missing_dataset_without_traceback(tmp_path, monkeypatch, capsys, dataset):
    from lmem.cli import main

    monkeypatch.chdir(tmp_path)
    if dataset is None:
        argv = ["eval"]
        dataset = "data/longmemeval/longmemeval_oracle.json"
    else:
        argv = ["eval", "--", "--data", dataset]
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert f"找不到评测数据文件 {dataset}" in error
    assert "--data" in error
