"""Launch LMem using this checkout's user or development environment."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def resolve_mode(root: Path, environ) -> tuple[str, str]:
    override = environ.get("LMEM_LAUNCH_MODE", "")
    if override:
        if override not in {"dev", "user"}:
            raise ValueError("LMEM_LAUNCH_MODE 只接受 dev 或 user。")
        return override, "LMEM_LAUNCH_MODE"
    if (root / ".venv/.lmem-dev").is_file():
        return "dev", ".venv/.lmem-dev"
    return "user", "默认"


def main() -> int:
    try:
        mode, _ = resolve_mode(ROOT, os.environ)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2

    installer = "scripts/install.bat" if os.name == "nt" else "scripts/install.sh"
    required = ("pyproject.toml", "scripts/bootstrap_env.py", "scripts/launch.py", installer)
    if not all((ROOT / path).is_file() for path in required):
        print("源码不完整，请先将整个 ZIP 完整解压到可写目录，再运行启动脚本。", file=sys.stderr)
        return 1

    # Use the same write probe, interpreter checks and creation lock as a shell
    # launch. Only fixed installer arguments reach cmd.exe; user input stays argv.
    if os.name == "nt":
        prepare = ["cmd.exe", "/d", "/c", r"scripts\install.bat", "--prepare-cli"]
        python = Path("Scripts/python.exe")
    else:
        prepare = ["bash", installer, "--prepare-cli"]
        python = Path("bin/python")
    env = dict(os.environ, LMEM_LAUNCH_MODE=mode, LMEM_BOOTSTRAP_PYTHON=sys.executable)
    try:
        status = subprocess.call(prepare, cwd=ROOT, env=env, stdout=sys.stderr)
        if status:
            return status
        interpreter = ROOT / (".venv" if mode == "dev" else ".lmem-runtime") / python
        return subprocess.call([str(interpreter), "-I", "-X", "utf8",
                                str(ROOT / "scripts/launch.py"), mode, *sys.argv[1:]])
    except OSError as exc:
        print(f"启动器无法运行：{exc}。请运行 {installer} --status 检查环境。", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
