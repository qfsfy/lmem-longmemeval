"""Exercise the actual Windows launchers without installing the product in tests."""
import json
import os
import csv
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows source launchers")
ROOT = Path(__file__).resolve().parents[1]
WINDOWS = Path("launch/windows")
CLI = WINDOWS / "lmem.bat"
SETUP = WINDOWS / "setup.bat"


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "中文 & 100%! checkout"
    for name in (CLI, WINDOWS / "lmem-desktop.bat", WINDOWS / "lmem-web.bat",
                 SETUP, "scripts/launch.py", "scripts/windows/ensure-python.ps1"):
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    (root / "pyproject.toml").touch()
    (root / "scripts/launch_status.py").write_text("print('read-only status')", encoding="utf-8")
    # The production bootstrap has its own installation tests. Record what the
    # batch files request, and supply an isolated CLI to observe its argv/exit.
    (root / "scripts/bootstrap_env.py").write_text(
        "import json, os, sys, sysconfig\n"
        "from pathlib import Path\n"
        "print('Preparing test environment')\n"
        "(Path(__file__).resolve().parents[1] / 'bootstrap.json').write_text(json.dumps(sys.argv[1:]))\n"
        "if os.getenv('FAIL_INSTALL'): sys.exit(1)\n"
        "pkg = Path(sysconfig.get_path('purelib')) / 'lmem'\n"
        "pkg.mkdir(exist_ok=True)\n"
        "(pkg / '__init__.py').touch()\n"
        "(pkg / 'cli.py').write_text('import json, os, sys; print(json.dumps([os.getcwd(), *sys.argv[1:]])); sys.exit(17)')\n"
        "(pkg / 'desktop.py').write_bytes((pkg / 'cli.py').read_bytes())\n",
        encoding="utf-8",
    )
    return root


def cmd(checkout, args, **overrides):
    env = {key: value for key, value in os.environ.items() if key not in ("LMEM_LAUNCH_MODE", "FAIL_INSTALL")}
    return subprocess.run(f'cmd.exe /d /s /c "{args}"', cwd=checkout, env=env | overrides,
                          encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, capture_output=True, timeout=90)


def test_gui_launchers_select_extras_and_preserve_caller_directory(checkout):
    caller = checkout.parent
    for entry, args, extras, expected in (
        (WINDOWS / "lmem-desktop.bat", '--config "配置 file.json"', ["desktop"],
         ["--config", "配置 file.json"]),
        (WINDOWS / "lmem-web.bat", '--port 7861 --config "配置 file.json"',
         ["--cli", "serve", "--port", "7861", "--config", "配置 file.json"],
         ["serve", "--port", "7861", "--config", "配置 file.json"]),
        (CLI, "web --llm openai", ["--cli", "serve", "--llm", "openai"],
         ["serve", "--llm", "openai"]),
        (CLI, 'desktop --space work', ["desktop"], ["--space", "work"]),
    ):
        result = cmd(caller, f'"{checkout / entry}" {args}')
        assert result.returncode == 17, result.stderr
        assert json.loads(result.stdout.splitlines()[-1]) == [str(caller), *expected]
        mode, *requested = json.loads((checkout / "bootstrap.json").read_text())
        assert mode == "user" and requested == extras


def test_first_launch_repair_mode_selection_and_cli_arguments(checkout):
    (checkout / ".lmem-runtime").mkdir()
    (checkout / ".lmem-runtime/pyvenv.cfg").write_text("home = C:\\removed-python\n")
    (checkout / ".lmem-runtime/preserved.txt").touch()
    (checkout / ".lmem-runtime/.lmem-use-runs").touch()
    args = f'{CLI} ingest "中文 & second word"'
    first = cmd(checkout.parent, f'"{checkout / CLI}" ingest "中文 & second word"')
    assert first.returncode == 17, first.stderr
    assert json.loads(first.stdout) == [str(checkout.parent), "ingest", "中文 & second word"]
    assert json.loads((checkout / "bootstrap.json").read_text()) == ["user", "--cli", "ingest", "中文 & second word"]
    assert list((checkout / ".tools").glob(".lmem-runtime-broken-*/preserved.txt"))
    assert (checkout / ".lmem-runtime/.lmem-use-runs").is_file()

    # A failed explicit dev installation must leave the previous default active.
    failed = cmd(checkout, f"{SETUP} --dev", FAIL_INSTALL="1")
    assert failed.returncode == 1
    assert not (checkout / ".venv/.lmem-dev").exists()
    setup = cmd(checkout, f"{SETUP} --dev --with-web")
    assert setup.returncode == 0, setup.stderr + setup.stdout
    assert json.loads((checkout / "bootstrap.json").read_text()) == ["dev", "dev", "ui", "api"]
    assert (checkout / ".venv/.lmem-dev").is_file()
    for overrides, expected in (({}, "dev"), ({"LMEM_LAUNCH_MODE": "user"}, "user")):
        result = cmd(checkout, args, **overrides)
        assert result.returncode == 17
        assert "创建环境" not in result.stderr
        assert json.loads((checkout / "bootstrap.json").read_text())[0] == expected


def test_missing_python_rejects_damaged_download_and_skips_download_in_dev(checkout):
    # Simulate an empty Windows install without changing machine installations.
    harness = checkout / "no-python.ps1"
    harness.write_text(
        """param($Mode)
$env:PATH = "$env:SystemRoot\\System32"
function Get-Item {
    if ($args[0] -like 'HK*') { return }
    Microsoft.PowerShell.Management\\Get-Item @args
}
function Invoke-WebRequest { param([switch]$UseBasicParsing, $Uri, $OutFile, $TimeoutSec)
    [IO.File]::WriteAllText($OutFile, 'incomplete transfer')
}
& "$PSScriptRoot\\scripts\\windows\\ensure-python.ps1" -Mode $Mode
exit $LASTEXITCODE
""", encoding="utf-8",
    )
    for mode, message in (("dev", "开发模式需要"), ("user", "SHA-256")):
        result = cmd(checkout, f"powershell.exe -NoProfile -ExecutionPolicy Bypass -File no-python.ps1 {mode}")
        assert result.returncode == 1
        assert message in result.stderr
        assert not any((checkout / ".tools").glob("*"))
        assert not (checkout / ".lmem-runtime").exists()


@pytest.mark.parametrize("existing", ["notes.txt", "bin/activate"])
def test_existing_non_windows_directory_is_preserved(checkout, existing):
    path = checkout / ".lmem-runtime" / existing
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("original file")
    result = cmd(checkout, f"{CLI} --help")
    assert result.returncode == 1
    assert path.read_text() == "original file"
    assert not (checkout / ".tools").exists()
    assert not (checkout / "bootstrap.json").exists()
    assert not list(checkout.glob(".lmem-write-*"))


def test_read_only_status_safe_user_switch_and_untrusted_mode(checkout):
    marker = checkout / ".venv/.lmem-dev"
    marker.parent.mkdir()
    marker.touch()
    keep = marker.parent / "local.txt"
    keep.write_text("keep")
    for option in ("--status", "--doctor"):
        result = cmd(checkout, f"{SETUP} {option}")
        assert result.returncode == 0, result.stderr
        assert "read-only status" in result.stdout
        assert marker.exists() and not (checkout / ".tools").exists()
    for options in ("--user --with-web", "--with-agent --doctor", "--dev --user"):
        assert cmd(checkout, f"{SETUP} {options}").returncode == 2
        assert marker.exists()
    for mode in ('bad value', 'x" & echo wrong>MAGIC & rem "', '%TEMP%', '!'):
        result = cmd(checkout, f"{CLI} --help", LMEM_LAUNCH_MODE=mode)
        assert result.returncode == 2 and "LMEM_LAUNCH_MODE" in result.stderr
        assert not (checkout / "MAGIC").exists()
    assert cmd(checkout, f"{SETUP} --status", lmem_launch_mode="user").returncode == 0
    result = cmd(checkout, f"{SETUP} --user", LMEM_LAUNCH_MODE="dev")
    assert result.returncode == 0, result.stderr
    assert "切回 user" in result.stdout and "LMEM_LAUNCH_MODE" in result.stdout
    assert not marker.exists() and keep.read_text() == "keep"
    assert not (checkout / ".lmem-runtime").exists()


def test_doctor_resolves_env_files_and_relative_overrides_from_caller(tmp_path, monkeypatch):
    monkeypatch.delenv("LMEM_DATA_DIR", raising=False)
    caller = tmp_path / "工作目录"
    caller.mkdir()
    config = caller / ".env"
    config.write_text("LMEM_DATA_DIR=relative env data\n", encoding="utf-8")
    for overrides, name in (({}, "relative env data"), ({"LMEM_DATA_DIR": "shell data"}, "shell data")):
        result = cmd(caller, f'"{ROOT / SETUP}" --doctor', LMEM_LAUNCH_MODE="user",
                     LMEM_BOOTSTRAP_PYTHON=sys.executable, **overrides)
        assert result.returncode == 0, result.stderr
        assert str(caller / name) in result.stdout
        assert list(caller.iterdir()) == [config]


@pytest.mark.parametrize("entry", [WINDOWS / "lmem-desktop.bat", WINDOWS / "lmem-web.bat", CLI, SETUP])
def test_partial_zip_reports_action_before_install(checkout, entry):
    isolated = checkout.parent / "zip preview"
    isolated.mkdir()
    shutil.copyfile(checkout / entry, isolated / entry.name)
    result = cmd(isolated, entry.name)
    assert result.returncode and "完整解压到可写目录" in result.stderr
    (checkout / "pyproject.toml").unlink()
    result = cmd(checkout, entry)
    assert result.returncode and "pyproject.toml" in result.stderr and "完整解压" in result.stderr
    assert not (checkout / ".lmem-runtime").exists()


def test_readonly_checkout_refuses_launch_but_allows_diagnostics(checkout):
    # Grant no inherited deny ACEs: only new entries at this temporary root
    # are denied. Restore its DACL before pytest cleans up the test directory.
    identity = subprocess.check_output(["whoami", "/user", "/fo", "csv", "/nh"])
    sid = next(csv.reader([identity.decode(errors="replace").strip()]))[1]
    trustee = "*" + sid
    changed = subprocess.run(["icacls", str(checkout), "/deny", trustee + ":(WD)"], capture_output=True)
    if changed.returncode:
        pytest.skip("Cannot adjust ACLs of temporary checkout")
    try:
        status = cmd(checkout, f"{SETUP} --status")
        assert status.returncode == 0, status.stderr
        result = cmd(checkout, f'"{checkout / WINDOWS / "lmem-web.bat"}" --port 7862')
        assert result.returncode and "项目目录不可写" in result.stderr
        assert not (checkout / ".lmem-runtime").exists()
    finally:
        subprocess.run(["icacls", str(checkout), "/remove:d", trustee], check=True, capture_output=True)


def test_windows_external_venv_is_resolved_to_standalone_base_and_64_bit_preferred(checkout):
    external = checkout.parent / "external venv"
    subprocess.run([sys.executable, "-I", "-m", "venv", "--without-pip", str(external)], check=True)
    candidate = external / "Scripts/python.exe"
    # A PATH entry that advertises 32-bit is deliberately incapable of venv creation.
    stub = checkout / "python32.cmd"
    stub.write_bytes(b'@type "%~dp0probe32.json"\r\n')
    (checkout / "probe32.json").write_text(json.dumps([str(stub), 32]), encoding="ascii")
    harness = checkout / "pick.ps1"
    harness.write_text(r'''
function Get-Command {
    if ($args[0] -contains 'python.exe') {
        [pscustomobject]@{ Source = "$PSScriptRoot\python32.cmd" }
        [pscustomobject]@{ Source = $env:EXTERNAL_PYTHON }
    }
}
& "$PSScriptRoot\scripts\windows\ensure-python.ps1" -Mode dev
exit $LASTEXITCODE
''', encoding="utf-8")
    if os.environ.get("PROCESSOR_ARCHITECTURE", "").lower() == "x86" and not os.environ.get("PROCESSOR_ARCHITEW6432"):
        pytest.skip("64-bit architecture preference")
    result = cmd(checkout, "powershell.exe -NoProfile -ExecutionPolicy Bypass -File pick.ps1",
                 EXTERNAL_PYTHON=str(candidate), LMEM_BOOTSTRAP_PYTHON="")
    assert result.returncode == 0, result.stderr
    assert str(Path(sys._base_executable)).lower() in result.stderr.lower()
    assert str(external).lower() not in result.stderr.lower()
    assert (checkout / ".venv/Scripts/python.exe").is_file()


def test_private_runtime_mirror_retries_and_status_without_python(checkout, monkeypatch):
    harness = checkout / "mirror.ps1"
    harness.write_text(r'''
param([switch]$Status)
$env:PATH = "$env:SystemRoot\System32"
function Get-Item {
    if ($args[0] -like 'HK*') { return }
    Microsoft.PowerShell.Management\Get-Item @args
}
function Start-Sleep {}
function Invoke-WebRequest { param([switch]$UseBasicParsing, $Uri, $OutFile, $TimeoutSec)
    $log = Join-Path $PSScriptRoot 'attempts.txt'
    Add-Content -LiteralPath $log -Value $Uri
    if ((Get-Content $log).Count -lt 3) { throw 'transient network failure' }
    [IO.File]::WriteAllText($OutFile, 'wrong architecture or corrupt mirror')
}
& "$PSScriptRoot\scripts\windows\ensure-python.ps1" -Mode user -Status:$Status
exit $LASTEXITCODE
''', encoding="utf-8")
    profile = checkout.parent / "profile"
    config = profile / ".cursor/mcp.json"
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps({"mcpServers": {"lmem-memory": {
        "command": str(checkout / "removed/python.exe")}}}), encoding="utf-8")
    missing_command = str(checkout / "missing/python.exe")
    zcode = profile / ".zcode/cli/config.json"
    zcode.parent.mkdir(parents=True)
    zcode.write_text(json.dumps({"mcp": {"servers": {"lmem-memory": {"command": missing_command}}}}),
                     encoding="utf-8")
    codex = profile / ".codex/config.toml"
    codex.parent.mkdir()
    codex.write_text(f"[mcp_servers.example]\ncommand = 'echo'\n[mcp_servers.lmem-memory]\n"
                     f"command = {json.dumps(missing_command, ensure_ascii=False)}\n", encoding="utf-8")
    configs = {path: path.read_bytes() for path in (config, zcode, codex)}
    caller = checkout.parent / "工作目录"
    caller.mkdir()
    env_file = caller / ".env"
    env_file.write_text("LMEM_DATA_DIR=relative data\n", encoding="utf-8")
    monkeypatch.delenv("LMEM_DATA_DIR", raising=False)
    before = set(checkout.rglob("*"))
    runner = f'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "{harness}"'
    result = cmd(caller, runner + " -Status", LMEM_BOOTSTRAP_PYTHON="", USERPROFILE=str(profile),
                 CODEX_HOME=str(codex.parent))
    assert result.returncode == 0, result.stderr
    for field in ("user", ".lmem-runtime", ".lmem-use-runs", "embeddings", "MCP", "WebView2"):
        assert field in result.stdout
    assert str(caller / "relative data") in result.stdout
    for path, original in configs.items():
        assert f"MCP {path} 的 Python 路径已失效" in result.stdout
        assert path.read_bytes() == original
    assert list(caller.iterdir()) == [env_file]
    assert set(checkout.rglob("*")) == before
    for exact in ("", "https://mirror.example/full.zip"):
        result = cmd(checkout, runner, LMEM_PYTHON_MIRROR="https://mirror.example/cpython",
                     LMEM_PYTHON_URL=exact, LMEM_BOOTSTRAP_PYTHON="")
        assert result.returncode and "SHA-256" in result.stderr and "代理" in result.stderr
        log = checkout / "attempts.txt"
        attempts = log.read_text().splitlines()
        assert len(attempts) == 3 and len(set(attempts)) == 1
        if exact:
            assert attempts[0] == exact
        else:
            assert attempts[0].startswith("https://mirror.example/cpython/python-3.14.10-")
        log.unlink()
        assert not (checkout / ".lmem-runtime").exists()


@pytest.mark.parametrize("script", ["start-local-llm.bat", "start-embed-4b.bat", "start-embed-8b.bat"])
def test_gpu_scripts_identify_missing_files_and_recovery(tmp_path, script):
    checkout = tmp_path / "项目"
    launcher = checkout / "launch/dev" / script
    launcher.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "launch/dev" / script, launcher)
    entry = f'"{launcher}"'
    for override, expected_root in (("", checkout), (str(tmp_path), tmp_path)):
        result = cmd(tmp_path, entry, LMEM_ASSET_ROOT=override)
        assert result.returncode == 1, result.stderr
        assert str(expected_root / ".tools/llama.cpp/llama-server.exe") in result.stderr
        assert r"launch\windows\setup.bat --with-gpu-embed" in result.stderr
    binary = tmp_path / ".tools/llama.cpp/llama-server.exe"
    binary.parent.mkdir(parents=True)
    binary.touch()
    result = cmd(tmp_path, entry, LMEM_ASSET_ROOT=str(tmp_path))
    assert result.returncode == 1 and ".gguf" in result.stderr
    assert ("--with-gpu-embed" if script == "start-embed-4b.bat" else "安装部署.md") in result.stderr
