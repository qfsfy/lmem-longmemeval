"""Dispatch an entry point inside the environment selected by the launcher."""
from __future__ import annotations

from importlib import import_module
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]


def resolve_mode(root: Path, environ) -> tuple[str, str]:
    override = environ.get("LMEM_LAUNCH_MODE", "")
    if override:
        if override not in {"dev", "user"}:
            raise ValueError("LMEM_LAUNCH_MODE 只接受 dev 或 user。")
        return override, "LMEM_LAUNCH_MODE"
    if (root / ".venv/.lmem-dev").is_file():
        return "dev", ".venv/.lmem-dev"
    return "user", "默认"


def setup_path() -> Path:
    if os.name == "nt":
        return Path("launch/windows/setup.bat")
    return Path("launch", "macos" if sys.platform == "darwin" else "linux", "setup.sh")


def main(mode: str, argv: list[str]) -> int:
    command, rest = (argv[0], argv[1:]) if argv else ("", [])
    if command != "test" and not os.environ.get("LMEM_ASSET_ROOT"):
        os.environ["LMEM_ASSET_ROOT"] = str(ROOT)
    if command == "desktop":
        module, args, extras = "lmem.desktop", rest, ["desktop"]
    elif command == "test":
        module, args, extras = "pytest", rest, ["dev"]
    elif command in {"eval", "judge"}:
        module = "systems.run_eval" if command == "eval" else "systems.judge_official"
        args = rest[1:] if command == "eval" and rest[:1] == ["--"] else rest
        extras = []
    else:
        module = "lmem.cli"
        args = {"web": ["serve", *rest], "cli": rest}.get(command, argv)
        extras = ["--cli", *args]

    python = [sys.executable, "-I", "-X", "utf8"]
    status = subprocess.call([*python, str(ROOT / "scripts/bootstrap_env.py"), mode, *extras],
                             stdout=sys.stderr)
    if status:
        if mode == "user" and command in {"eval", "judge", "test"}:
            print(f"请检查依赖下载，或运行 ./{setup_path().as_posix()} --dev 初始化开发环境。", file=sys.stderr)
        return status
    if command == "test":
        if not (ROOT / "tests").is_dir():
            print("找不到 tests 目录。请使用含测试的完整源码包运行测试。", file=sys.stderr)
            return 1
        # Wait for pytest's subprocess to release its SQLite handles on Windows
        # before removing the temporary directory.
        with TemporaryDirectory(prefix="lmem-tests-") as temp:
            status = subprocess.call([sys.executable, "-X", "utf8", "-m", "pytest",
                                      "-q", "-o", "testpaths=tests", "--basetemp",
                                      str(Path(temp) / "pytest"), *args], cwd=ROOT)
        if status == 2 and mode == "user":
            print(f"测试收集未完成。如缺少可选依赖，可运行 ./{setup_path().as_posix()} --dev "
                  "--with-web --with-agent。",
                  file=sys.stderr)
        return status

    # The bootstrap runs in a separate process: user mode imports the installed
    # application, while development mode sees the editable checkout.
    sys.argv = [module, *args]
    if command in {"eval", "judge"}:
        from systems.config import load_checkout_env, load_env
        load_env()
        load_checkout_env(ROOT)
        try:
            import_module(module).main()
        except FileNotFoundError as exc:
            print(f"缺少评测文件 {exc.filename}。请用 --data 指定评测集，判分时提供"
                  "预测文件和 --ref 参考数据。", file=sys.stderr)
            return 2
        except ModuleNotFoundError as exc:
            print(f"评测缺少依赖 {exc.name}。请运行 ./{setup_path().as_posix()} --dev 初始化开发环境。",
                  file=sys.stderr)
            return 1
        except ValueError as exc:
            if command != "judge" or not str(exc).startswith("Judge API key is missing"):
                raise
            print("请设置 JUDGE_API_KEY（使用官方端点时也可设置 OPENAI_API_KEY），"
                  "并提供预测文件和 --ref 参考数据。", file=sys.stderr)
            return 2
    else:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in {"dev", "user"}:
        sys.exit("启动器需要 dev 或 user 模式。")
    raise SystemExit(main(sys.argv[1], sys.argv[2:]))
