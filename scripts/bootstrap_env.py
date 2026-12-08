"""Install or verify this checkout inside its selected virtual environment.

Called by the platform launchers with: MODE [EXTRA ...] [--cli CLI_ARGS ...].
Keep stdout available for the launched command, including MCP over stdio.
"""
from __future__ import annotations

import contextlib
import hashlib
from importlib import metadata
import io
import json
from pathlib import Path
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
# Both modules use only the standard library and work before the first install.
sys.path.insert(0, str(ROOT / "src"))
from lmem.cli import build_parser
from lmem.listener.fileops import atomic_write_json, file_lock, read_json_with_retry


def cli_extras(argv: list[str]) -> set[str]:
    # Use the real grammar so a config path or a note named "serve" is just data.
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            args = build_parser().parse_args(argv)
        except SystemExit:
            return set()  # Help and usage errors are printed by the actual CLI.
    extras = set()
    if args.cmd == "serve":
        extras.update(("ui", "mcp"))
        if args.api:
            extras.add("api")
    elif args.cmd == "api":
        extras.add("api")
    elif args.cmd == "mcp" or (args.cmd == "connect" and args.agent != "status" and not args.remove):
        extras.add("mcp")
    if args.embed in {"small", "fastembed", "onnx", "onnx_sub"}:
        extras.add("embeddings")
    return extras


def source_digest(mode: str, *, root: Path | None = None) -> str:
    root = ROOT if root is None else root
    paths = [root / "pyproject.toml"]
    if mode == "user":
        # A pull or a ZIP update can change installed code without a version bump.
        for directory in (root / "src/lmem", root / "systems"):
            paths.extend(p for p in directory.rglob("*") if p.is_file()
                         and "__pycache__" not in p.parts and p.suffix not in {".pyc", ".pyo"})
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def requirements_met(requirements: list[str]) -> bool:
    # A fresh venv has pip but need not have a standalone packaging installation.
    from pip._vendor.packaging.requirements import Requirement

    pending = [(spec, "") for spec in requirements]
    seen = set()
    while pending:
        spec, extra = pending.pop()
        req = Requirement(spec)
        if req.marker and not req.marker.evaluate({"extra": extra}):
            continue
        try:
            dist = metadata.distribution(req.name)
        except metadata.PackageNotFoundError:
            return False
        if not req.specifier.contains(dist.version, prereleases=True):
            return False
        for child_extra in {""} | req.extras:
            key = (dist.name.lower(), child_extra)
            if key not in seen:
                seen.add(key)
                pending.extend((child, child_extra) for child in dist.requires or [])
    return True


def installed_from_checkout(project: dict, mode: str, *, root: Path | None = None) -> bool:
    root = ROOT if root is None else root
    try:
        dist = metadata.distribution(project["name"])
        origin = json.loads(dist.read_text("direct_url.json") or "{}")
    except (metadata.PackageNotFoundError, ValueError):
        return False
    return (dist.version == project["version"] and origin.get("url") == root.as_uri()
            and bool(origin.get("dir_info", {}).get("editable")) == (mode == "dev"))


def ensure(mode: str, extras: set[str]) -> None:
    venv = Path(sys.prefix).resolve()
    expected = ROOT / (".venv" if mode == "dev" else ".lmem-runtime")
    if venv != expected.resolve() or sys.prefix == sys.base_prefix:
        raise ValueError(f"Call the launcher with the Python in {expected}")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    groups = project["optional-dependencies"]
    if mode == "dev":
        extras.add("dev")
    if extras - groups.keys():
        raise ValueError(f"Unknown extras: {', '.join(sorted(extras - groups.keys()))}")

    with file_lock(venv / ".lmem-install.lock", timeout_s=900):
        stamp = venv / ".lmem-install.json"
        previous = read_json_with_retry(stamp)
        signature = {"mode": mode, "source": source_digest(mode)}
        requirements = [*project["dependencies"], *(r for name in extras for r in groups[name])]
        pip = [sys.executable, "-I", "-m", "pip", "--disable-pip-version-check", "install"]
        # Adopt a previously editable development install. Its code is already live.
        current = previous == signature or (previous is None and mode == "dev")
        if not (current and installed_from_checkout(project, mode) and requirements_met(requirements)):
            target = "." + ("[" + ",".join(sorted(extras)) + "]" if extras else "")
            print(f"[LMem] 正在准备 {mode} 环境的依赖 {target}，首次下载可能需要几分钟。",
                  file=sys.stderr, flush=True)
            if not requirements_met(["pip>=26.2"]):
                subprocess.run([*pip, "pip>=26.2"], stdout=sys.stderr, check=True)
            subprocess.run([*pip, *(["-e"] if mode == "dev" else []), target],
                           cwd=ROOT, stdout=sys.stderr, check=True)
        # Older source installs used runs/. Remember that choice across launches
        # and even if the owner later enables development in the same checkout.
        if mode == "user" and previous is None:
            development = any((ROOT / ".venv" / name).is_file()
                              for name in (".lmem-dev", ".lmem-install.json"))
            if not development and any((ROOT / "runs" / name).is_file()
                                       for name in ("lmem.json", "interactive.sqlite3")):
                (venv / ".lmem-use-runs").touch()
        if previous != signature:
            atomic_write_json(stamp, signature)


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in {"dev", "user"}:
        raise ValueError("Expected mode dev or user")
    options = argv[1:]
    split = options.index("--cli") if "--cli" in options else len(options)
    extras = set(options[:split])
    if split < len(options):
        extras.update(cli_extras(options[split + 1:]))
    ensure(argv[0], extras)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"[LMem] Environment setup failed: {exc}", file=sys.stderr)
        sys.exit(1)
