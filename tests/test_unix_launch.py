"""Exercise the public Bash entry points without a network or global installs."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest


pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX launcher")
ROOT = Path(__file__).resolve().parents[1]
PLATFORM = "macos" if sys.platform == "darwin" else "linux"
CLI = f"launch/{PLATFORM}/lmem.sh"
SETUP = f"launch/{PLATFORM}/setup.sh"
SHORTCUTS = {
    "launch/macos/LMem-Desktop.command": "desktop",
    "launch/macos/LMem-Web.command": "web",
    "launch/linux/lmem-desktop.sh": "desktop",
    "launch/linux/lmem-web.sh": "web",
}
UNIX_ENTRIES = [
    *SHORTCUTS, "launch/macos/lmem.sh", "launch/macos/setup.sh",
    "launch/linux/lmem.sh", "launch/linux/setup.sh",
]


@pytest.fixture
def checkout(tmp_path):
    project = tmp_path / "LMem 中文路径"
    for name in [*UNIX_ENTRIES, "scripts/bootstrap_unix.sh"]:
        (project / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, project / name)
    (project / "pyproject.toml").touch()
    # Run the real shell bootstrap and venv creation without package downloads.
    (project / "scripts/bootstrap_env.py").write_text(
        "import json, sys\nassert sys.flags.utf8_mode\n"
        "print('setup', json.dumps(sys.argv[1:]), file=sys.stderr)\n",
        encoding="utf-8",
    )
    (project / "scripts/launch.py").write_text(
        "import json, os, sys\nassert sys.flags.utf8_mode\n"
        "print(json.dumps([os.getcwd(), os.environ.get('LMEM_ASSET_ROOT'), sys.argv[1:]]))\n")
    (project / "scripts/launch_status.py").write_text(
        "import json, sys\nassert sys.flags.dont_write_bytecode and sys.flags.utf8_mode\n"
        "print(json.dumps(sys.argv[1:]))\n")
    return project


def launch(checkout, script, *args, **env):
    environ = os.environ.copy()
    environ.pop("LMEM_LAUNCH_MODE", None)
    environ.pop("LMEM_BOOTSTRAP_PYTHON", None)
    environ.pop("LMEM_ASSET_ROOT", None)
    return subprocess.run(
        [os.environ.get("LMEM_TEST_BASH", "bash"), "-u", str(checkout / script), *args],
        stdin=subprocess.DEVNULL, capture_output=True, text=True,
        cwd=checkout.parent, env=environ | env, timeout=90, encoding="utf-8",
    )


@pytest.mark.parametrize("platform", ["linux", "macos"])
def test_empty_argument_lists_under_nounset(checkout, platform):
    cli = f"launch/{platform}/lmem.sh"
    setup = f"launch/{platform}/setup.sh"
    installed = launch(checkout, setup)
    assert installed.returncode == 0, installed.stderr
    assert 'setup ["user"]' in installed.stderr
    result = launch(checkout, cli)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)[2] == ["user"]
    empty = launch(checkout, cli, "")
    assert empty.returncode == 0, empty.stderr
    assert json.loads(empty.stdout)[2] == ["user", ""]


def test_desktop_and_web_shortcuts_from_another_directory(checkout):
    args = ["--config", "配置 file.json", ""]
    for script, command in SHORTCUTS.items():
        result = launch(checkout, script, *args, HOME=str(checkout.parent))
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout) == [str(checkout.parent), None, ["user", command, *args]]


def test_finder_keeps_failure_visible_only_in_a_terminal(checkout):
    import pty

    script = "launch/macos/LMem-Desktop.command"
    (checkout / "pyproject.toml").unlink()
    result = launch(checkout, script)
    assert result.returncode == 1 and "按回车" not in result.stderr

    master, slave = pty.openpty()
    try:
        os.write(master, b"\n")
        result = subprocess.run(
            [os.environ.get("LMEM_TEST_BASH", "bash"), str(checkout / script)],
            stdin=slave, stderr=subprocess.PIPE, cwd=checkout.parent,
            text=True, encoding="utf-8", timeout=10,
        )
        assert result.returncode == 1
        assert "完整解压" in result.stderr and "按回车" in result.stderr
    finally:
        os.close(slave)
        os.close(master)


def test_launch_modes_arguments_and_caller_directory(checkout):
    request = ["--config", "with spaces.json", "ingest", "$name * & 中文"]
    result = launch(checkout, CLI, *request, LC_ALL="C", PYTHONUTF8="0")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [str(checkout.parent), None, ["user", *request]]
    assert not (checkout / ".venv").exists()

    temporary = launch(checkout, SETUP, LMEM_LAUNCH_MODE="dev")
    assert temporary.returncode == 0, temporary.stderr
    assert not (checkout / ".venv/.lmem-dev").exists()
    installed = launch(checkout, SETUP, "--dev", "--with-web")
    assert installed.returncode == 0, installed.stderr
    assert 'setup ["dev", "dev", "ui", "api"]' in installed.stderr
    assert (checkout / ".venv/.lmem-dev").is_file()
    result = launch(checkout, CLI, "desktop", "--help")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)[2] == ["dev", "desktop", "--help"]
    result = launch(checkout, CLI, "web", "--config", "my file", "--port", "8700", LMEM_LAUNCH_MODE="user")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)[2] == ["user", "web", "--config", "my file", "--port", "8700"]
    retained = checkout / ".venv" / "keep-me"
    retained.touch()
    result = launch(checkout, SETUP, "--user", LMEM_LAUNCH_MODE="dev")
    assert result.returncode == 0 and "LMEM_LAUNCH_MODE" in result.stdout
    assert not (checkout / ".venv/.lmem-dev").exists() and retained.exists()
    result = launch(checkout, CLI, "--help")
    assert json.loads(result.stdout)[2] == ["user", "--help"]


def without_python(checkout):
    commands = checkout.parent / "commands"
    commands.mkdir()
    for name in ("python", "python3", "python3.11", "python3.12", "python3.13", "python3.14"):
        (commands / name).symlink_to(shutil.which("false") or "/bin/false")
    return commands, str(commands) + os.pathsep + os.environ["PATH"]


def test_missing_python_and_failed_download_are_recoverable(checkout):
    commands, path = without_python(checkout)
    # Simulate an intercepted/corrupt installer. Its contents must never run.
    curl = commands / "curl"
    curl.write_text('#!/bin/sh\nwhile [ "$1" != -o ]; do shift; done\n'
                    'echo "$3" > "$MIRROR_LOG"\necho "touch should-not-run" > "$2"\n')
    curl.chmod(0o755)
    mirror = "https://mirror.invalid/uv-installer.sh"
    mirror_log = checkout.parent / "observed-url"
    failed = launch(checkout, CLI, "--version", PATH=path,
                    LMEM_UV_INSTALLER_URL=mirror, MIRROR_LOG=str(mirror_log))
    assert failed.returncode != 0
    assert "SHA-256" in failed.stderr
    assert mirror_log.read_text().strip() == mirror
    assert not (checkout.parent / "should-not-run").exists()
    assert not (checkout / ".lmem-runtime").exists()
    failed = launch(checkout, SETUP, "--dev", PATH=path)
    assert failed.returncode != 0 and "Development setup needs Python" in failed.stderr
    assert not (checkout / ".venv/.lmem-dev").exists()

    uv = checkout / ".tools/posix/uv"
    uv.write_text('#!/bin/sh\ncase "$2" in\n'
                  'install) touch "$0.done"; echo installing >&2 ;;\n'
                  'find) [ -e "$0.done" ] && echo "$BASE_PYTHON" ;;\nesac\n')
    uv.chmod(0o755)
    retried = launch(checkout, CLI, "--version", PATH=path, BASE_PYTHON=sys.executable)
    assert retried.returncode == 0, retried.stderr
    assert "installing" in retried.stderr
    uv.unlink()
    repeat = launch(checkout, CLI, "--version", PATH=path)
    assert repeat.returncode == 0, repeat.stderr
    assert "Installing a project-local Python" not in repeat.stderr


@pytest.mark.parametrize("use_perl", [False, True])
def test_concurrent_managed_install_happens_once(checkout, use_perl):
    _, path = without_python(checkout)
    if use_perl:
        if not shutil.which("perl"):
            pytest.skip("no Perl flock(2) implementation")
        # Exercise the system lock used on macOS where there is no flock CLI.
        commands = checkout.parent / "bsd-path"
        commands.mkdir()
        for name in ("bash", "dirname", "mktemp", "mkdir", "rm", "sleep", "touch", "perl"):
            (commands / name).symlink_to(shutil.which(name))
        path = str(commands)
    uv = checkout / ".tools/posix/uv"
    uv.parent.mkdir(parents=True)
    uv.write_text('#!/bin/sh\ncase "$2" in\n'
                  'install) echo "$UV_PYTHON_INSTALL_MIRROR" >> "$0.calls"; sleep 0.3; touch "$0.done" ;;\n'
                  'find) [ -e "$0.done" ] && echo "$BASE_PYTHON" ;;\nesac\n')
    uv.chmod(0o755)
    mirror = "https://mirror.invalid/cpython"

    def first_run(_):
        return launch(checkout, CLI, "web", PATH=path, BASE_PYTHON=sys.executable,
                      UV_PYTHON_INSTALL_MIRROR=mirror)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(first_run, range(2)))
    for result in results:
        assert result.returncode == 0, result.stderr
    assert uv.with_suffix(".calls").read_text().splitlines() == [mirror]
    # A damaged venv can reuse the already cached managed interpreter offline.
    legacy = checkout / ".lmem-runtime/.lmem-use-runs"
    legacy.touch()
    (checkout / ".lmem-runtime/.lmem-creating").touch()
    again = first_run(0)
    assert again.returncode == 0 and uv.with_suffix(".calls").read_text().splitlines() == [mirror]
    assert legacy.is_file()


def test_bootstrap_diagnostics_for_missing_hash_tool_or_unreachable_mirror(checkout):
    commands = checkout.parent / "minimal-path"
    commands.mkdir()
    lock_tool = "flock" if shutil.which("flock") else "perl"
    for name in ("bash", "dirname", "mktemp", "mkdir", "rm", lock_tool):
        (commands / name).symlink_to(shutil.which(name))
    result = launch(checkout, CLI, "--version", PATH=str(commands))
    assert result.returncode != 0 and "sha256sum 或 shasum" in result.stderr
    checksum = "sha256sum" if shutil.which("sha256sum") else "shasum"
    (commands / checksum).symlink_to(shutil.which(checksum))
    curl = commands / "curl"
    curl.write_text("#!/bin/sh\nexit 7\n")
    curl.chmod(0o755)
    result = launch(checkout, CLI, "--version", PATH=str(commands))
    assert result.returncode != 0
    for text in ("HTTPS_PROXY", "UV_PYTHON_INSTALL_MIRROR", "手动安装"):
        assert text in result.stderr
    assert not (checkout / ".lmem-runtime").exists()


def test_prepare_cli_reuses_callers_python_without_installing_project(checkout):
    _, path = without_python(checkout)
    result = launch(checkout, SETUP, "--prepare-cli", PATH=path,
                    LMEM_BOOTSTRAP_PYTHON=sys.executable, LMEM_LAUNCH_MODE="dev")
    assert result.returncode == 0, result.stderr
    assert (checkout / ".venv/bin/python").is_file()
    assert not (checkout / ".venv/.lmem-dev").exists()
    assert not (checkout / ".tools/posix").exists() and "setup [" not in result.stderr


def test_status_and_user_are_independent_and_do_not_install(checkout):
    for option in ("--status", "--doctor"):
        result = launch(checkout, SETUP, option)
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout) == ["--root", str(checkout)]
    _, path = without_python(checkout)
    result = launch(checkout, SETUP, "--status", PATH=path)
    assert result.returncode == 0, result.stderr
    for text in ("user", "默认", ".lmem-runtime", "依赖组", "MCP", "数据目录"):
        assert text in result.stdout
    for options in [("--user", "--dev"), ("--dev", "--status"), ("--user", "--with-web")]:
        result = launch(checkout, SETUP, *options)
        assert result.returncode == 2, result.stderr
    assert not any((checkout / folder).exists() for folder in (".tools", ".venv", ".lmem-runtime"))


@pytest.mark.skipif(shutil.which("perl") is None, reason="Perl fallback parser")
def test_no_python_doctor_checks_registered_mcp_without_exposing_or_executing_commands(checkout):
    _, path = without_python(checkout)
    home = checkout.parent / "临时 HOME"
    home.mkdir()
    secret = "secret-must-not-appear"
    marker = home / "must-not-execute"
    old = home / "旧 Python"
    old.write_text(f'#!/bin/sh\ntouch "{marker}"\n')
    old.chmod(0o755)
    (home / ".claude.json").write_text(json.dumps({"mcpServers": {
        "lmem-memory": {"command": str(old), "env": {"KEY": secret}}}}))
    xdg = home / "user-config"
    desktop_config = (home / "Library/Application Support" if sys.platform == "darwin" else xdg) / "Claude"
    desktop_config.mkdir(parents=True)
    (desktop_config / "claude_desktop_config.json").write_text(json.dumps({
        "mcpServers": {"lmem-memory": {"command": "/missing/desktop-python"}}}))
    codex = home / "codex-profile"
    codex.mkdir()
    (codex / "config.toml").write_text(
        '[mcp_servers.other]\ncommand = "unrelated"\n'
        '[mcp_servers."lmem-memory"]\ncommand = "/gone/bin/python"\n'
        f'[mcp_servers.lmem-memory.env]\nKEY = "{secret}"\n')
    (home / ".cursor").mkdir()
    (home / ".cursor/mcp.json").write_text("bad-json-" + secret)
    (home / ".trae").mkdir()
    (home / ".trae/mcp.json").write_text(json.dumps({"mcpServers": {"another-server": {"command": str(old)}}}))
    result = launch(checkout, SETUP, "--status", PATH=path, HOME=str(home),
                    CLAUDE_CONFIG_DIR=str(home), CODEX_HOME=str(codex), APPDATA=str(home / "app"),
                    XDG_CONFIG_HOME=str(xdg), OPENCODE_CONFIG_DIR=str(home / "opencode"))
    assert result.returncode == 0, result.stderr
    assert "claude-code 的 MCP 命令与当前环境不同" in result.stdout and "connect claude-code" in result.stdout
    assert "codex 的 MCP 命令缺失或路径已失效" in result.stdout and "connect codex" in result.stdout
    assert "claude-desktop 的 MCP 命令缺失或路径已失效" in result.stdout
    assert "cursor 配置无法读取或解析，未核实" in result.stdout and "connect trae" not in result.stdout
    assert secret not in result.stdout + result.stderr and not marker.exists()
    assert not (checkout / ".tools").exists()


@pytest.mark.parametrize("script", UNIX_ENTRIES)
@pytest.mark.parametrize("missing", ["pyproject.toml", "scripts/bootstrap_unix.sh"])
def test_incomplete_checkout_explains_extraction(checkout, script, missing):
    (checkout / missing).unlink()
    failed = launch(checkout, script)
    assert failed.returncode != 0 and "完整解压到可写目录" in failed.stderr
    assert not (checkout / ".tools").exists()


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="requires POSIX permission enforcement")
def test_readonly_checkout_can_still_be_diagnosed(checkout):
    checkout.chmod(0o555)
    try:
        for script in UNIX_ENTRIES:
            failed = launch(checkout, script)
            assert failed.returncode != 0 and "完整解压到可写目录" in failed.stderr
        result = launch(checkout, SETUP, "--status")
        assert result.returncode == 0, result.stderr
    finally:
        checkout.chmod(0o755)


def test_windows_development_environment_is_preserved(checkout):
    environment = checkout / ".venv"
    (environment / "Scripts").mkdir(parents=True)
    (environment / "Scripts/python.exe").touch()
    (environment / ".lmem-dev").touch()
    result = launch(checkout, CLI, "--help")
    assert result.returncode != 0
    assert "Windows environment" in result.stderr
    assert (environment / "Scripts/python.exe").exists()
    assert not (checkout / ".lmem-runtime").exists()
