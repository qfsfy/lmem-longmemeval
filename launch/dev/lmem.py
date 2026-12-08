"""Launch LMem using this checkout's user or development environment."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    required = ("pyproject.toml", "scripts/bootstrap_env.py", "scripts/launch.py")
    if not all((ROOT / path).is_file() for path in required):
        print("源码不完整，请先将整个 ZIP 完整解压到可写目录，再运行启动脚本。", file=sys.stderr)
        return 1

    sys.path.insert(0, str(ROOT / "scripts"))
    from launch import resolve_mode, setup_path

    try:
        mode, _ = resolve_mode(ROOT, os.environ)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2

    installer = setup_path()
    if not (ROOT / installer).is_file():
        print(f"缺少 {installer}。请先将整个 ZIP 完整解压到可写目录。", file=sys.stderr)
        return 1

    # Use the same write probe, interpreter checks and creation lock as a shell
    # launch. Only fixed installer arguments reach cmd.exe; user input stays argv.
    env = dict(os.environ, LMEM_LAUNCH_MODE=mode, LMEM_BOOTSTRAP_PYTHON=sys.executable)
    if os.name == "nt":
        # cmd.exe cannot use a UNC working directory. Expand the quoted absolute
        # path once, including any literal percent signs in the checkout name.
        env["LMEM_SETUP_SCRIPT"] = str(ROOT / installer)
        prepare = 'cmd.exe /d /v:off /s /c ""%LMEM_SETUP_SCRIPT%" --prepare-cli"'
        python = Path("Scripts/python.exe")
    else:
        prepare = ["bash", str(ROOT / installer), "--prepare-cli"]
        python = Path("bin/python")
    try:
        status = subprocess.call(prepare, env=env, stdout=sys.stderr)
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
