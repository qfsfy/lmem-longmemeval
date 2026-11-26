"""Publish only Git-selected, allowlisted files and rebuild extracted sources."""
from pathlib import Path
import shutil
import subprocess
import zipfile

import pytest

from scripts import build_release as release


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
