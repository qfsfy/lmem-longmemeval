"""Build audited wheel, sdist and source ZIP from an allowlisted staging tree.

Usage: python scripts/build_release.py [--output dist] [--no-isolation]
The working checkout is never copied wholesale, modified, or cleaned.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib

ROOT_FILES = frozenset({
    "README.md", "LICENSE", "pyproject.toml", "MANIFEST.in", ".env.example",
    ".gitignore", ".gitattributes", "run.py", "run.bat", "run.sh",
    "LMem桌面版.bat", "启动记忆系统.bat",
})
SCRIPTS = frozenset({
    "build_release.py", "check_wheel_install.py", "install.bat", "install.sh",
    "start_embed_server.bat", "start_embed8b_server.bat", "start_local_server.bat",
    "benchmark_semantic_updates.py", "benchmark_glm_updates.py",
    "audit_input_oracle.py", "audit_source_context.py", "smoke_input_oracle.py",
    "sanitize_transcript_fixture.py",
})
BLOCKED_DIRS = frozenset({
    ".git", ".venv", "__pycache__", ".pytest_cache", "runs", "data", "dist",
    "build", "deliverables", "integrations", "tmp", "tts-assets", "rules",
    "research", ".models", ".tools", "艾拉语音包",
})
MAX_FILE_BYTES = 2 * 1024 * 1024
REQUIRED_FILES = frozenset({
    "pyproject.toml", "MANIFEST.in", "README.md", "LICENSE",
    "src/lmem/__init__.py", "src/lmem/settings.py",
    "src/lmem/schemas/config.schema.json", "configs/lmem.example.json",
    "src/lmem/assets/lmem.ico", "src/lmem/assets/fonts/OFL-Saira.txt",
    "src/lmem/assets/isla-avatar.png", "src/lmem/assets/lmem-isla.ico",
    "src/lmem/assets/fonts/Saira-w112-400.ttf", "src/lmem/webui/index.html",
    "scripts/build_release.py", "scripts/check_wheel_install.py",
})


def allowed_source(path: PurePosixPath) -> bool:
    """Only distributable product code, docs, examples and test fixtures."""
    parts = path.parts
    if not parts or path.is_absolute() or ".." in parts:
        return False
    if any(p in BLOCKED_DIRS or p.endswith(".egg-info") for p in parts):
        return False
    if path.name.startswith(".env") and str(path) != ".env.example":
        return False
    if len(parts) == 1:
        return path.name in ROOT_FILES
    if parts[0] == "scripts":
        return len(parts) == 2 and path.name in SCRIPTS
    if parts[0] == "configs":
        return len(parts) == 2 and path.name in {"default.yaml", "lmem.example.json"}
    if parts[0] == "docs":
        return path.suffix == ".md" or path in (
            PurePosixPath("docs/项目架构总览.svg"), PurePosixPath("docs/信息更新链路.svg"))
    if parts[0] == "tests":
        return path.suffix == ".py" or str(path) == "tests/fixtures/stop_transcript_zcode.jsonl"
    if parts[0] == "systems":
        return path.suffix == ".py"
    if parts[:2] == ("src", "lmem"):
        if path.suffix == ".py":
            return True
        if len(parts) > 3 and parts[2] == "schemas":
            return path.name == "config.schema.json"
        if len(parts) > 3 and parts[2] == "webui":
            return path.suffix in {".html", ".css", ".js", ".mjs", ".svg"}
        if len(parts) > 3 and parts[2] == "assets":
            return (str(path) in {"src/lmem/assets/lmem.ico",
                                  "src/lmem/assets/isla-avatar.png",
                                  "src/lmem/assets/lmem-isla.ico"} or
                    len(parts) == 5 and parts[3] == "fonts" and
                    (path.suffix == ".ttf" or path.name == "OFL-Saira.txt"))
    return False


def source_files(root: Path) -> list[Path]:
    """Return safe relative paths without traversing unrelated project trees."""
    root = root.resolve()
    candidates = [root / name for name in ROOT_FILES]
    for directory in ("src/lmem", "systems", "configs", "docs", "tests", "scripts"):
        base = root / directory
        if base.is_dir():
            candidates.extend(base.rglob("*"))
    selected = []
    for candidate in candidates:
        relative = candidate.relative_to(root)
        if not allowed_source(PurePosixPath(relative.as_posix())):
            continue
        if not candidate.exists():
            continue
        if candidate.is_symlink() or not candidate.resolve().is_relative_to(root):
            raise ValueError(f"release source must not be a link: {relative}")
        if not candidate.is_file():
            continue
        if candidate.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"unexpectedly large release source: {relative}")
        selected.append(relative)
    return sorted(set(selected), key=lambda p: p.as_posix())


def stage_sources(root: Path, destination: Path) -> list[Path]:
    files = source_files(root)
    missing = REQUIRED_FILES - {p.as_posix() for p in files}
    if missing:
        raise ValueError("required release files missing: " + ", ".join(sorted(missing)))
    for relative in files:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / relative, target)
    return files


def write_source_zip(staging: Path, files: list[Path], output: Path, prefix: str) -> None:
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for relative in files:
            info = zipfile.ZipInfo.from_file(staging / relative, f"{prefix}/{relative.as_posix()}")
            if relative.suffix == ".sh":
                info.create_system = 3
                info.external_attr = 0o100755 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, (staging / relative).read_bytes())


def audit_archive(path: Path) -> list[str]:
    """Reject unexpected payloads in built artifacts, including generated files."""
    wheel = path.suffix == ".whl"
    if path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as archive:
            entries = archive.getmembers()
            if any(member.issym() or member.islnk() for member in entries):
                raise ValueError("release archive contains links")
            names = [m.name for m in entries if m.isfile()]
    else:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
    normalized = []
    for name in names:
        member = PurePosixPath(name)
        if member.is_absolute() or ".." in member.parts or "\\" in name:
            raise ValueError(f"unsafe archive member: {name}")
        relative = member if wheel else PurePosixPath(*member.parts[1:])
        if wheel:
            if not (relative.parts and (relative.parts[0] in {"lmem", "systems"}
                    or relative.parts[0].endswith(".dist-info"))):
                raise ValueError(f"unexpected wheel member: {name}")
            if any(p in BLOCKED_DIRS for p in relative.parts) or relative.name.startswith(".env"):
                raise ValueError(f"private wheel payload: {name}")
        elif (str(relative) not in {"PKG-INFO", "setup.cfg"} and
              not any(p.endswith(".egg-info") for p in relative.parts) and
              not allowed_source(relative)):
            raise ValueError(f"unexpected source payload: {name}")
        normalized.append(str(relative))
    required = {"lmem/schemas/config.schema.json", "lmem/assets/lmem.ico",
                "lmem/assets/isla-avatar.png", "lmem/assets/lmem-isla.ico",
                "lmem/assets/fonts/Saira-w112-400.ttf", "lmem/assets/fonts/OFL-Saira.txt",
                "lmem/webui/index.html", "lmem/settings.py"} if wheel else REQUIRED_FILES
    missing = required - set(normalized)
    if missing:
        raise ValueError("artifact missing resources: " + ", ".join(sorted(missing)))
    return names


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("dist"))
    parser.add_argument("--no-isolation", action="store_true",
                        help="Use already installed build dependencies")
    args = parser.parse_args(argv)
    root, output = args.source.resolve(), args.output.resolve()
    metadata = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    name, version = metadata["name"], metadata["version"]
    prefix = f"{name}-{version}"
    if any(output.glob(f"{prefix}*")):
        parser.error(f"release {prefix} already exists in {output}; choose a new --output directory")
    with tempfile.TemporaryDirectory(prefix="lmem-release-") as temporary:
        staging, built = Path(temporary) / "source", Path(temporary) / "artifacts"
        files = stage_sources(root, staging)
        built.mkdir()
        source_zip = built / f"{prefix}-source.zip"
        write_source_zip(staging, files, source_zip, prefix)
        command = [sys.executable, "-m", "build", "--wheel", "--sdist", "--outdir", str(built)]
        if args.no_isolation:
            command.append("--no-isolation")
        subprocess.run(command, cwd=staging, check=True)
        artifacts = sorted(built.iterdir())
        for artifact in artifacts:
            audit_archive(artifact)
        checksums = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in artifacts)
        manifest = built / f"{prefix}-SHA256SUMS.txt"
        manifest.write_text(checksums, encoding="utf-8", newline="\n")
        artifacts.append(manifest)
        output.mkdir(parents=True, exist_ok=True)
        for artifact in artifacts:
            with (output / artifact.name).open("xb") as handle:
                handle.write(artifact.read_bytes())
        print(json.dumps({"version": version, "source_files": len(files),
                          "artifacts": [str(output / p.name) for p in artifacts]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
