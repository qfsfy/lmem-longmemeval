"""Build audited source and Python releases, with optional Windows packages.

Usage: python scripts/build_release.py [--output dist] [--no-isolation]
Windows: add --windows --embedded-python <zip> --iscc <ISCC.exe>
The working checkout is never copied wholesale, modified, or cleaned.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import tomllib
import zipfile

LAUNCHERS = frozenset({
    "launch/windows/lmem-desktop.bat", "launch/windows/lmem-web.bat",
    "launch/windows/lmem.bat", "launch/windows/setup.bat",
    "launch/macos/LMem-Desktop.command", "launch/macos/LMem-Web.command",
    "launch/macos/lmem.sh", "launch/macos/setup.sh",
    "launch/linux/lmem-desktop.sh", "launch/linux/lmem-web.sh",
    "launch/linux/lmem.sh", "launch/linux/setup.sh",
    "launch/dev/lmem.py", "launch/dev/start-local-llm.bat",
    "launch/dev/start-embed-4b.bat", "launch/dev/start-embed-8b.bat",
})
SHELL_SUFFIXES = (".sh", ".command")
BOOTSTRAP_SCRIPTS = frozenset({"bootstrap_env.py", "bootstrap_unix.sh", "launch.py", "launch_status.py"})
ROOT_FILES = frozenset({
    "README.md", "THIRD_PARTY_NOTICES.md", "LICENSE", "pyproject.toml",
    "MANIFEST.in", ".env.example", ".gitignore", ".gitattributes",
})
BENCH_SCRIPTS = frozenset({
    "benchmark_working_memory.py", "benchmark_product_oracle.py",
    "benchmark_memory_types.py", "benchmark_frozen_types.py",
    "frozen_oracle.py", "oracle_local_reader.py", "oracle_snapshot.py",
    "benchmark_archive_reader.py", "oracle_frozen_embeddings.py",
    "benchmark_fact_transfer.py", "benchmark_event_dates.py", "benchmark_event_holdout.py",
    "benchmark_private_dialogues.py", "benchmark_numbered_followups.py",
    "benchmark_choice_publication.py", "benchmark_numbered_evidence.py",
    "benchmark_chinese_context.py",
    "compare_event_snapshots.py", "fact_overlap.py", "quantity_coverage.py",
})
SCRIPTS = frozenset({
    "build_release.py", "check_wheel_install.py",
    "benchmark_semantic_updates.py", "benchmark_glm_updates.py",
}) | BENCH_SCRIPTS | BOOTSTRAP_SCRIPTS
WINDOWS_SOURCES = frozenset({"launcher.cs", "lmem-cli.cmd", "lmem-web.cmd", "setup.iss",
                             "WINDOWS-QUICKSTART.txt", "ensure-python.ps1"})
BENCH_SOURCES = frozenset({"build_competition_evidence.py", "audit_typed_memory.py"})
ORACLE500_EVIDENCE_DIR = "docs/evidence/oracle500-20261127"
PUBLIC_EVIDENCE = frozenset({"docs/evidence/event-frames-20261220/summary.json",
                             "docs/evidence/zh-context-20261222/summary.json",
                             "docs/evidence/memory-types-20261212/summary.json",
                             "docs/evidence/memory-quality-20261212/summary.json"}) | frozenset(
    f"docs/evidence/memory-types-20261125/{name}" for name in (
    "working-local12.json", "oracle500-summary.json", "oracle500-reproducibility.json",
    "oracle60-summary.json", "oracle60-paired-audit.json",
)) | {
    f"{ORACLE500_EVIDENCE_DIR}/{name}" for name in (
        "benchmark.json", "hypotheses.jsonl", "single-pass-audit.jsonl",
        "answer-manifest.json", "answer-summary.json", "independent-verification.json",
        "gpt61-sol-judge/manifest.json", "gpt61-sol-judge/summary.json",
    )
} | {
    f"{ORACLE500_EVIDENCE_DIR}/gpt61-sol-judge/batch-{batch:02d}/{name}"
    for batch in range(1, 26)
    for name in ("manifest.json", "attempt-01.json")
}
WINDOWS_VENDOR_EXCLUDES = {
    ".": {"PyWin32.chm"},
    "numpy": {"tests"},
    "numpy/_core": {"tests"},
    "numpy/_pyinstaller": {"tests"},
    "numpy/f2py": {"tests"},
    "numpy/fft": {"tests"},
    "numpy/lib": {"tests"},
    "numpy/linalg": {"tests"},
    "numpy/ma": {"tests"},
    "numpy/matrixlib": {"tests"},
    "numpy/polynomial": {"tests"},
    "numpy/random": {"tests"},
    "numpy/testing": {"tests"},
    "numpy/typing": {"tests"},
    "adodbapi": {"examples", "test"},
    "certifi": {"tests"},
    "colorama": {"tests"},
    "fsspec": {"tests"},
    "isapi": {"samples", "test"},
    "jsonschema": {"tests"},
    "jsonschema_specifications": {"tests"},
    "pandas": {"tests"},
    "pythonwin/pywin": {"Demos"},
    "referencing": {"tests"},
    "win32": {"Demos", "test"},
    "win32com": {"demos", "test"},
    "win32comext/adsi": {"demos"},
    "win32comext/authorization": {"demos"},
    "win32comext/axscript": {"demos", "test"},
    "win32comext/bits": {"test"},
    "win32comext/directsound": {"test"},
    "win32comext/ifilter": {"demos"},
    "win32comext/mapi": {"demos"},
    "win32comext/propsys": {"test"},
    "win32comext/shell": {"demos", "test"},
    "win32comext/taskscheduler": {"test"},
}
BRAND_ASSETS = frozenset({"lmem.ico", "isla-avatar.png", "lmem-isla.ico",
                          "isla-avatar-v2.png", "lmem-isla-v2.ico"})
BLOCKED_DIRS = frozenset({
    ".git", ".venv", ".lmem-runtime", "__pycache__", ".pytest_cache", "runs", "data", "dist",
    "build", "deliverables", "integrations", "tmp", "tts-assets", "rules",
    "research", ".models", ".tools", "艾拉语音包",
})
MAX_FILE_BYTES = 2 * 1024 * 1024
REQUIRED_FILES = frozenset({
    "pyproject.toml", "MANIFEST.in", "README.md", "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "src/lmem/__init__.py", "src/lmem/settings.py", "src/lmem/envfile.py", "src/lmem/protocols.py",
    ".env.example", "configs/default.yaml",
    "src/lmem/schemas/config.schema.json", "configs/lmem.example.json",
    "src/lmem/presets/bge16.json", "src/lmem/memory/context_slices.py",
    "src/lmem/assets/fonts/OFL-Saira.txt",
    "src/lmem/assets/fonts/Saira-w112-400.ttf", "src/lmem/webui/index.html",
    "scripts/build_release.py", "scripts/check_wheel_install.py",
    "docs/助手跨会话验收.md", "docs/记忆类型实验.md", "docs/记忆质量与回退.md",
    "docs/结构化事实抽取与泛化.md", "docs/结构化事件与助手答复.md", "docs/结构化事件评测.md",
    "docs/中文记忆评测.md", "tests/test_chinese_evaluation_report.py",
    "tests/test_benchmark_routes.py", "tests/test_numbered_evidence_probe.py", "tests/test_event_evaluation_report.py",
    "tests/test_chinese_time.py", "tests/test_chinese_quantity.py", "tests/test_chinese_choices.py",
    "tests/test_chinese_chronology.py", "tests/test_chinese_context_probe.py",
    "tests/test_event_participant.py", "tests/test_fact_context.py", "tests/test_event_checked_day.py",
    "tests/test_numbered_evidence.py", "tests/test_frozen_session_audit.py",
}) | LAUNCHERS | {f"src/lmem/assets/{name}" for name in BRAND_ASSETS} | {
    f"scripts/windows/{name}" for name in WINDOWS_SOURCES} | {
    f"scripts/bench/{name}" for name in BENCH_SOURCES} | PUBLIC_EVIDENCE | {
    f"scripts/{name}" for name in BENCH_SCRIPTS | BOOTSTRAP_SCRIPTS}


def allowed_source(path: PurePosixPath) -> bool:
    """Only distributable product code, docs, configuration and tests."""
    parts = path.parts
    if not parts or path.is_absolute() or ".." in parts:
        return False
    if any(p in BLOCKED_DIRS or p.endswith(".egg-info") for p in parts):
        return False
    if path.name.startswith(".env") and str(path) != ".env.example":
        return False
    if len(parts) == 1:
        return path.name in ROOT_FILES
    if parts[0] == "launch":
        return path.as_posix() in LAUNCHERS
    if parts[0] == "scripts":
        return (len(parts) == 2 and path.name in SCRIPTS or
                len(parts) == 3 and parts[1] == "windows" and path.name in WINDOWS_SOURCES or
                len(parts) == 3 and parts[1] == "bench" and path.name in BENCH_SOURCES)
    if parts[0] == "configs":
        return len(parts) == 2 and path.name in {"default.yaml", "lmem.example.json"}
    if parts[0] == "docs":
        if parts[1:2] == ("evidence",):
            return str(path) in PUBLIC_EVIDENCE
        return path.suffix == ".md" or path in (
            PurePosixPath("docs/项目架构总览.svg"), PurePosixPath("docs/信息更新链路.svg"),
            PurePosixPath("docs/assets/lmem-first-note.png"))
    if parts[0] == "tests":
        return path.suffix == ".py"
    if parts[0] == "systems":
        return path.suffix == ".py"
    if parts[:2] == ("src", "lmem"):
        if path.suffix == ".py":
            return True
        if len(parts) > 3 and parts[2] == "schemas":
            return path.name == "config.schema.json"
        if parts[2:] == ("presets", "bge16.json"):
            return True
        if len(parts) > 3 and parts[2] == "webui":
            return path.suffix in {".html", ".css", ".js", ".mjs", ".svg"}
        if len(parts) > 3 and parts[2] == "assets":
            return (len(parts) == 4 and path.name in BRAND_ASSETS or
                    len(parts) == 5 and parts[3] == "fonts" and
                    (path.suffix == ".ttf" or path.name == "OFL-Saira.txt"))
    return False


def source_files(root: Path) -> list[Path]:
    """Return safe relative paths without traversing unrelated project trees."""
    root = root.resolve()
    if os.path.lexists(root / ".git"):
        # Use this checkout's index even if the caller runs from a Git hook.
        env = {key: value for key, value in os.environ.items()
               if key not in {"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"}}
        try:
            paths = subprocess.check_output(
                ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                cwd=root, env=env)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ValueError(f"cannot list Git release candidates in {root}") from exc
        candidates = [root / os.fsdecode(path) for path in paths.split(b"\0") if path]
    else:
        candidates = [root / name for name in ROOT_FILES | LAUNCHERS]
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


def audit_model_templates() -> None:
    """Run inside the staged source tree using only its code and the standard library."""
    from dataclasses import asdict
    from lmem import apiprofiles
    from lmem.config import HarnessConfig

    cfg = HarnessConfig()
    if cfg.backend != "mock" or cfg.store_path != ":memory:" or apiprofiles.default_profile().protocol != "mock":
        raise ValueError("Default product and harness connections must be offline")
    for model in (cfg.flash, cfg.flagship, cfg.judge):
        if (model.protocol != "openai" or model.name or model.base_url or model.api_key_value
                or model.api_key_env or model.extra_body):
            raise ValueError("A default harness model contains service-specific configuration")
    templates = [*(asdict(profile) for profile in apiprofiles.PRESETS), *apiprofiles.EMBED_PRESETS]
    if any(row.get(key) for row in templates for key in ("model", "base_url", "api_key", "extra_body")):
        raise ValueError("Connection templates must leave service parameters empty")


def audit_default_connections(root: Path) -> None:
    """Check the actual staged product defaults, independently of the build host's environment."""
    env = (root / ".env.example").read_text(encoding="utf-8")
    assignments = [line.strip() for line in env.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if sorted(assignments) != ["LMEM_EMBED=none", "LMEM_LLM=mock"]:
        raise ValueError("The active .env.example settings must select offline LLM and embedding")
    config = json.loads((root / "configs/lmem.example.json").read_text(encoding="utf-8"))
    rows = [*config["profiles"], config["embedding"], config["fallback"]]
    if (not config["profiles"] or any(p["protocol"] != "mock" for p in config["profiles"])
            or config["embedding"]["tier"] != "none" or config["fallback"]["enabled"]
            or any(row.get(k) for row in rows for k in ("base_url", "model", "api_key", "extra_body"))):
        raise ValueError("The shared configuration example contains a preconfigured connection")
    harness = (root / "configs/default.yaml").read_text(encoding="utf-8")
    if not re.search(r"(?m)^backend:\s*mock\s*(?:#.*)?$", harness):
        raise ValueError("The default harness must be offline")
    for field in re.finditer(r"(?m)^\s+(?:name|base_url|api_key_env|api_key_value):[ \t]*([^#\n]*)", harness):
        if field[1].strip() not in {"", '""', "''"}:
            raise ValueError("The default harness contains an endpoint, model, or credential")
    for name in (".env.example", "configs/default.yaml", "configs/lmem.example.json",
                 "src/lmem/config.py", "src/lmem/apiprofiles.py"):
        content = (root / name).read_text(encoding="utf-8").lower()
        if any(token in content for token in ("bigmodel.cn", "glm-5.3", "deepseek.com", ":8322",
                                               "zai_api_key", "zai_coding_key", "deepseek_api_key")):
            raise ValueError(f"Provider-specific defaults in {name}")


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
            if relative.suffix in SHELL_SUFFIXES:
                info.create_system = 3
                info.external_attr = 0o100755 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, (staging / relative).read_bytes())


def preserve_sdist_script_modes(path: Path) -> None:
    """A Windows build cannot infer POSIX execute bits from its checkout."""
    fixed = path.with_suffix(".partial")
    with tarfile.open(path, "r:gz") as source:
        members = source.getmembers()
        scripts = [entry for entry in members if entry.isfile() and entry.name.endswith(SHELL_SUFFIXES)]
        if all(entry.mode == 0o755 for entry in scripts):
            return
        for entry in scripts:
            entry.mode = 0o755
        with tarfile.open(fixed, "w:gz", pax_headers=source.pax_headers) as target:
            for entry in members:
                if entry.isfile():
                    with source.extractfile(entry) as contents:
                        target.addfile(entry, contents)
                else:
                    target.addfile(entry)
    fixed.replace(path)


def audit_archive(path: Path) -> list[str]:
    """Reject unexpected payloads in built artifacts, including generated files."""
    wheel = path.suffix == ".whl"
    if path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as archive:
            entries = archive.getmembers()
            if any(member.issym() or member.islnk() for member in entries):
                raise ValueError("release archive contains links")
            for member in entries:
                if member.isfile() and member.name.endswith(SHELL_SUFFIXES) and member.mode != 0o755:
                    raise ValueError(f"source script must be executable (0755): {member.name}")
            names = [m.name for m in entries if m.isfile()]
    else:
        with zipfile.ZipFile(path) as archive:
            if not wheel:
                for entry in archive.infolist():
                    if entry.filename.endswith(SHELL_SUFFIXES) and (
                        entry.create_system != 3 or entry.external_attr >> 16 != 0o100755
                    ):
                        raise ValueError(f"source script must be executable (0755): {entry.filename}")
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
    required = ({"lmem/schemas/config.schema.json", "lmem/assets/fonts/Saira-w112-400.ttf",
                 "lmem/assets/fonts/OFL-Saira.txt", "lmem/webui/index.html", "lmem/settings.py"}
                | {f"lmem/assets/{name}" for name in BRAND_ASSETS}) if wheel else REQUIRED_FILES
    missing = required - set(normalized)
    if missing:
        raise ValueError("artifact missing resources: " + ", ".join(sorted(missing)))
    return names


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unpack_embedded_python(archive: Path, runtime: Path) -> Path:
    runtime.mkdir()
    version_tag = f"python{sys.version_info.major}{sys.version_info.minor}"
    with zipfile.ZipFile(archive) as source:
        names = set()
        for entry in source.infolist():
            name = entry.filename
            path = PurePosixPath(name)
            if (len(path.parts) != 1 or path.name != name or path.is_absolute()
                    or name in {".", ".."} or any(c in name for c in "\\:")
                    or stat.S_ISLNK(entry.external_attr >> 16) or name.casefold() in names):
                raise ValueError(f"unexpected entry in embeddable Python archive: {name}")
            names.add(name.casefold())
            with source.open(entry) as inp, (runtime / name).open("xb") as out:
                shutil.copyfileobj(inp, out)
    executable = runtime / "python.exe"
    stdlib, config = runtime / f"{version_tag}.zip", runtime / f"{version_tag}._pth"
    if not all(path.is_file() for path in (executable, stdlib, config)):
        raise ValueError(f"expected an embeddable x64 Python matching build Python {sys.version_info.major}.{sys.version_info.minor}")
    # The isolated runtime uses its own site directory, including pywin32's DLL bootstrap.
    config.write_text(f"{stdlib.name}\n.\nLib\\site-packages\nimport site\n", encoding="ascii")
    actual = subprocess.check_output(
        [str(executable), "-I", "-B", "-c", "import sysconfig; print(sysconfig.get_platform())"],
        cwd=runtime, text=True).strip()
    if actual != "win-amd64":
        raise ValueError(f"expected x64 Windows runtime, got {actual}")
    return executable


def bundle_windows_runtime(staging: Path, runtime: Path, wheel: Path, embedded_python: Path, extras: str) -> None:
    python = unpack_embedded_python(embedded_python, runtime)
    vendored = staging.parent / f"vendor-{runtime.name}"
    subprocess.run([sys.executable, "-m", "pip", "--isolated", "install", "--disable-pip-version-check",
                    "--no-compile", "--target", str(vendored), f"{wheel}[{extras}]"],
                   cwd=staging, check=True)

    def ignore_vendor_entries(directory, names):
        relative = Path(directory).relative_to(vendored).as_posix()
        # pip's generated launchers and the wheel's original file URI are specific to the build machine.
        exclude = {"bin", "Scripts"} if relative == "." else {"direct_url.json"}
        return set(names) & (exclude | WINDOWS_VENDOR_EXCLUDES.get(relative, set()))

    packages = runtime / "Lib" / "site-packages"
    shutil.copytree(vendored, packages, ignore=ignore_vendor_entries)
    required = ("lmem.desktop, webview, fastapi" if extras == "desktop,api" else "lmem.ui.app, gradio")
    subprocess.run([str(python), "-I", "-B", "-c", f"import {required}, lmem.mcp_server, mcp, numpy, win32api"],
                   cwd=runtime, check=True)
    runtime_version = subprocess.check_output([str(python), "--version"], cwd=runtime, text=True).strip()
    package_versions = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions(path=[packages])}
    manifest_dir = runtime.parent if runtime.name == "runtime" else runtime
    (manifest_dir / "windows-runtime.json").write_text(json.dumps({
        "python": runtime_version, "embedded_python_sha256": sha256_file(embedded_python),
        "lmem_wheel_sha256": sha256_file(wheel), "distributions": package_versions,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_windows(staging: Path, built: Path, wheel: Path, prefix: str, version: str,
                  embedded_python: Path, iscc: Path, chinese_messages: Path | None, web_ui: bool) -> None:
    root = staging.parent
    payload = root / f"{prefix}-windows-x64"
    payload.mkdir()
    bundle_windows_runtime(staging, payload / "runtime", wheel, embedded_python, "desktop,api")

    templates = staging / "scripts" / "windows"
    shutil.copy2(staging / "LICENSE", payload / "LICENSE.txt")
    shutil.copy2(staging / "THIRD_PARTY_NOTICES.md", payload / "THIRD_PARTY_NOTICES.md")
    for name in ("lmem-cli.cmd", "WINDOWS-QUICKSTART.txt"):
        shutil.copy2(templates / name, payload / name)
    icon = staging / "src" / "lmem" / "assets" / "lmem-isla-v2.ico"
    compiler = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([str(compiler), "/nologo", "/target:winexe", "/platform:x64", "/optimize+",
                    f"/out:{payload / 'LMem.exe'}", f"/win32icon:{icon}", "/reference:System.Windows.Forms.dll",
                    str(templates / "launcher.cs")], cwd=staging, check=True)
    compile_setup = [str(iscc), f"/DAppVersion={version}", f"/DPayloadDir={payload}", f"/DAppIcon={icon}",
                     f"/O{built}"]
    chinese_messages = chinese_messages or iscc.parent / "Languages" / "ChineseSimplified.isl"
    if chinese_messages.is_file():
        compile_setup.append(f"/DChineseMessages={chinese_messages}")
    setup = f"{prefix}-windows-x64-setup"
    setup_script = str(templates / "setup.iss")
    subprocess.run([*compile_setup, f"/DOutputName={setup}", setup_script], cwd=staging, check=True)
    if web_ui:
        web_runtime = root / "web-runtime"
        bundle_windows_runtime(staging, web_runtime, wheel, embedded_python, "ui,mcp")
        subprocess.run([*compile_setup, f"/DOutputName={setup}-with-web", f"/DWebRuntimeDir={web_runtime}",
                        f"/DWebLauncher={templates / 'lmem-web.cmd'}", setup_script], cwd=staging, check=True)
    required_exes = [f"{setup}.exe"] + ([f"{setup}-with-web.exe"] if web_ui else [])
    if any(not (built / name).is_file() for name in required_exes):
        raise ValueError("compiler did not create the requested setup executable")
    with zipfile.ZipFile(built / f"{prefix}-windows-x64-portable.zip", "w", zipfile.ZIP_DEFLATED) as portable:
        for path in sorted(payload.rglob("*")):
            if path.is_file():
                portable.write(path, path.relative_to(root))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("dist"))
    parser.add_argument("--no-isolation", action="store_true",
                        help="Use already installed build dependencies")
    parser.add_argument("--windows", action="store_true", help="Build Windows x64 setup and portable packages")
    parser.add_argument("--windows-web-ui", action="store_true",
                        help="Also build a setup executable with the optional offline Gradio component")
    parser.add_argument("--embedded-python", type=Path, help="Official Windows x64 embeddable Python ZIP")
    parser.add_argument("--iscc", type=Path, help="Inno Setup compiler executable")
    parser.add_argument("--chinese-messages", type=Path,
                        help="Inno Setup Simplified Chinese message file if the compiler does not bundle it")
    args = parser.parse_args(argv)
    root, output = args.source.resolve(), args.output.resolve()
    metadata = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    name, version = metadata["name"], metadata["version"]
    prefix = f"{name}-{version}"
    if any(output.glob(f"{prefix}*")):
        parser.error(f"release {prefix} already exists in {output}; choose a new --output directory")
    if args.windows:
        if sysconfig.get_platform() != "win-amd64":
            parser.error("Windows packages require an x64 Windows build Python")
        if not args.embedded_python or not args.embedded_python.is_file() or not args.iscc or not args.iscc.is_file():
            parser.error("--windows requires --embedded-python and --iscc files")
        if args.chinese_messages and not args.chinese_messages.is_file():
            parser.error("--chinese-messages must be a file")
    elif args.embedded_python or args.iscc or args.chinese_messages or args.windows_web_ui:
        parser.error("Windows package options require --windows")
    with tempfile.TemporaryDirectory(prefix="lmem-release-") as temporary:
        staging, built = Path(temporary) / "source", Path(temporary) / "artifacts"
        files = stage_sources(root, staging)
        audit_default_connections(staging)
        subprocess.run([sys.executable, "-I", "-S", "-B", "-X", "utf8", "-c",
                        "import sys; sys.path[:0] = ['src', 'scripts']; "
                        "from build_release import audit_model_templates; audit_model_templates()"],
                       cwd=staging, check=True)
        built.mkdir()
        source_zip = built / f"{prefix}-source.zip"
        write_source_zip(staging, files, source_zip, prefix)
        command = [sys.executable, "-m", "build", "--wheel", "--sdist", "--outdir", str(built)]
        if args.no_isolation:
            command.append("--no-isolation")
        subprocess.run(command, cwd=staging, check=True)
        artifacts = sorted(built.iterdir())
        for artifact in artifacts:
            if artifact.name.endswith(".tar.gz"):
                preserve_sdist_script_modes(artifact)
            audit_archive(artifact)
        if args.windows:
            wheel, = (p for p in artifacts if p.suffix == ".whl")
            build_windows(staging, built, wheel, prefix, version, args.embedded_python.resolve(), args.iscc.resolve(),
                          args.chinese_messages.resolve() if args.chinese_messages else None, args.windows_web_ui)
            artifacts = sorted(built.iterdir())
        checksums = "".join(f"{sha256_file(p)}  {p.name}\n" for p in artifacts)
        manifest = built / f"{prefix}-SHA256SUMS.txt"
        manifest.write_text(checksums, encoding="utf-8", newline="\n")
        artifacts.append(manifest)
        output.mkdir(parents=True, exist_ok=True)
        for artifact in artifacts:
            with artifact.open("rb") as source, (output / artifact.name).open("xb") as handle:
                shutil.copyfileobj(source, handle)
        print(json.dumps({"version": version, "source_files": len(files),
                          "artifacts": [str(output / p.name) for p in artifacts]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
