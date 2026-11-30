"""Publish only Git-selected, allowlisted files and rebuild extracted sources."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import pytest

from scripts import build_release as release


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
