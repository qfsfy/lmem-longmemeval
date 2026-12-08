# Source-launch preflight, interpreter selection and first-use setup (Windows PowerShell 5.1).
param([Parameter(Mandatory)][ValidateSet('user', 'dev')][string]$Mode, [switch]$Status, [switch]$SelectUser)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
# Windows PowerShell may inherit incompatible module paths from a PowerShell 7 host.
$env:PSModulePath = Join-Path $PSHOME 'Modules'
$root = (Get-Item -LiteralPath "$PSScriptRoot\..\..").FullName
$venvName = if ($Mode -eq 'dev') { '.venv' } else { '.lmem-runtime' }
$venvDir = Join-Path $root $venvName
$venvExe = Join-Path $venvDir 'Scripts\python.exe'
$toolDir = Join-Path $root '.tools'

function Test-Python([string]$File, [switch]$Virtual, [switch]$WithPip) {
    if (-not [IO.File]::Exists($File)) { return $false }
    $probe = 'import ensurepip, sys, venv; assert sys.version_info >= (3, 11)'
    if ($Virtual) { $probe += '; assert sys.base_prefix != sys.prefix' }
    if ($WithPip) { $probe += '; import pip' }
    try {
        & $File -B -I -c $probe 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch { return $false }
}

function Get-PythonCandidates {
    # Probe Store-installed Pythons too. Empty Store aliases fail when passed
    # arguments, and the install manager must only discover existing runtimes.
    $env:PYTHON_MANAGER_AUTOMATIC_INSTALL = 'false'
    if ($env:LMEM_BOOTSTRAP_PYTHON) { $env:LMEM_BOOTSTRAP_PYTHON }
    $commands = Get-Command python.exe, python3.exe -CommandType Application -All -ErrorAction SilentlyContinue
    foreach ($command in $commands) {
        $command.Source
    }
    $launcher = Get-Command py.exe -CommandType Application -ErrorAction SilentlyContinue
    if ($launcher) {
        # Listing works with both the legacy launcher and the Python install manager.
        # Unlike invoking "py -3", it never requests an automatic machine installation.
        try { $lines = & $launcher.Source -0p 2>$null } catch { $lines = @() }
        foreach ($line in $lines) {
            if ($line -match '\s((?:[A-Za-z]:\\|\\\\).+\.exe)\s*$') {
                $Matches[1]
            }
        }
    }
    # python.org permits installing without PATH entries or a launcher.
    foreach ($hive in 'HKCU:', 'HKLM:') {
        foreach ($key in (Get-Item "$hive\Software\Python\PythonCore\*\InstallPath" -ErrorAction SilentlyContinue)) {
            $candidate = $key.GetValue('ExecutablePath')
            if (-not $candidate -and $key.GetValue('')) { $candidate = Join-Path $key.GetValue('') 'python.exe' }
            if ($candidate) { $candidate }
        }
    }
}

function Get-BasePython([string]$File) {
    if (-not [IO.File]::Exists($File)) { return }
    $probe = @'
import ensurepip, json, struct, sys, venv
from pathlib import Path
assert sys.version_info >= (3, 11)
base = Path(sys._base_executable).resolve()
# A conda env often reports itself as its base. Conda envs can be removed at
# any time, so never make the checkout's long-lived venv depend on one.
assert not (base.parent / 'conda-meta').is_dir()
print(json.dumps([str(base), struct.calcsize('P') * 8]))
'@
    try {
        $answer = & $File -B -I -c $probe 2>$null
        if ($LASTEXITCODE -ne 0) { return }
        $data = ConvertFrom-Json -InputObject $answer
        $base = $data[0]
        foreach ($localEnv in '.venv', '.lmem-runtime') {
            if ($base.StartsWith((Join-Path $root $localEnv) + '\', [StringComparison]::OrdinalIgnoreCase)) { return }
        }
        if (-not [IO.File]::Exists($base)) { return }
        if ($base -ine $File -and -not (Test-Python $base)) { return }
        return [PSCustomObject]@{ Path = $base; Bits = $data[1] }
    } catch { return }
}

function Find-Python {
    foreach ($candidate in (Get-PythonCandidates | Select-Object -Unique)) {
        $base = Get-BasePython $candidate
        if ($base -and (-not [Environment]::Is64BitOperatingSystem -or $base.Bits -eq 64)) {
            return $base.Path
        }
    }
}

function Test-Checkout {
    $hint = '请先将整个 ZIP 完整解压到可写目录，再启动。'
    foreach ($required in 'pyproject.toml', 'scripts\bootstrap_env.py', 'scripts\launch.py', 'scripts\launch_status.py') {
        if (-not [IO.File]::Exists((Join-Path $root $required))) { throw "缺少 $required。$hint" }
    }
    if ($Status) { return }
    try {
        $path = Join-Path $root ('.lmem-write-' + [guid]::NewGuid().ToString('N'))
        $stream = [IO.FileStream]::new($path, 'CreateNew', 'Write', 'None', 1, 'DeleteOnClose')
        $stream.Dispose()
        # Some redirected Windows filesystems keep the name after closing.
        if ([IO.File]::Exists($path)) { [IO.File]::Delete($path) }
    } catch { throw "项目目录不可写。$hint" }
}

function Get-ConfiguredDataDir {
    if (Test-Path Env:LMEM_DATA_DIR) { return $env:LMEM_DATA_DIR.Trim() }
    foreach ($directory in @((Get-Location).Path, $root)) {
        $file = Join-Path $directory '.env'
        if ([IO.File]::Exists($file)) {
            try {
                foreach ($line in [IO.File]::ReadLines($file)) {
                    if ($line -cmatch '^\s*LMEM_DATA_DIR\s*=(.*)$' -and -not $line.Contains([char]0)) {
                        return $Matches[1].Trim()
                    }
                }
            } catch { [Console]::Error.WriteLine("[LMem] 无法读取 $file") }
        }
    }
}

function Get-CodexCommand([string]$File) {
    # Read only the flat table written by connect. Unrecognized TOML is reported for review.
    $active = $false
    foreach ($line in [IO.File]::ReadLines($File)) {
        if ($line -match '^\s*\[') {
            $active = $line -cmatch '^\s*\[\s*mcp_servers\s*\.\s*(?:lmem-memory|"lmem-memory"|''lmem-memory'')\s*\]\s*(?:#.*)?$'
        } elseif ($active -and $line -cmatch '^\s*command\s*=\s*(''[^'']*''|"(?:[^"\\]|\\.)*")\s*(?:#.*)?$') {
            $value = $Matches[1]
            if ($value.StartsWith("'")) { return $value.Substring(1, $value.Length - 2) }
            return (ConvertFrom-Json -InputObject $value)
        }
    }
}

function Show-Status {
    $python = if (Test-Python $venvExe -Virtual) { $venvExe } else { Find-Python }
    if ($python) {
        & $python -B -I -X utf8 (Join-Path $root 'scripts\launch_status.py')
        exit $LASTEXITCODE
    }
    $source = if ($env:LMEM_LAUNCH_MODE) { 'LMEM_LAUNCH_MODE' } elseif ($Mode -eq 'dev') { '.venv/.lmem-dev' } else { '默认' }
    $legacy = $Mode -eq 'user' -and [IO.File]::Exists((Join-Path $venvDir '.lmem-use-runs'))
    $profileDir = if ($env:USERPROFILE) { $env:USERPROFILE } else { [Environment]::GetFolderPath('UserProfile') }
    $localData = if ($env:LOCALAPPDATA) { $env:LOCALAPPDATA } else { Join-Path $profileDir 'AppData\Local' }
    $roaming = if ($env:APPDATA) { $env:APPDATA } else { Join-Path $profileDir 'AppData\Roaming' }
    $configured = Get-ConfiguredDataDir
    $data = if ($configured) {
        if ($configured -eq '~') { $configured = $profileDir }
        elseif ($configured -match '^~[\\/]') { $configured = Join-Path $profileDir $configured.Substring(2) }
        $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($configured)
    } elseif ($Mode -eq 'dev' -or $legacy) {
        Join-Path $root 'runs'
    } else { Join-Path $localData 'lmem' }
    "模式 $Mode（来源 $source）"
    "环境 $venvDir（未就绪）；Python $venvExe（无可用版本）"
    "数据目录 $data；.lmem-use-runs = $legacy"
    $groups = if ([IO.Directory]::Exists($venvDir)) { '环境损坏，无法验证' } else { '未安装' }
    "依赖组 base / ui / api / mcp / desktop / embeddings / dev：$groups"
    $webview = 'Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}'
    $versions = foreach ($base in 'HKCU:\Software', 'HKLM:\Software\WOW6432Node', 'HKLM:\Software') {
        $key = Get-ItemProperty -LiteralPath (Join-Path $base $webview) -Name pv -ErrorAction SilentlyContinue
        if ($key.pv -and $key.pv -ne '0.0.0.0') { $key.pv }
    }
    if ($versions) { "WebView2 Runtime $(@($versions)[0])" } else {
        'WebView2 Runtime 未检测到，原生窗口将回退系统浏览器。可安装 Microsoft Edge WebView2 Evergreen Runtime：https://developer.microsoft.com/microsoft-edge/webview2/'
    }
    $codex = if ($env:CODEX_HOME) { $env:CODEX_HOME } else { Join-Path $profileDir '.codex' }
    $claude = if ($env:CLAUDE_CONFIG_DIR) { $env:CLAUDE_CONFIG_DIR } else { $profileDir }
    $openConfig = if ($env:OPENCODE_CONFIG_DIR) { $env:OPENCODE_CONFIG_DIR } elseif ($env:XDG_CONFIG_HOME) { $env:XDG_CONFIG_HOME } else { Join-Path $profileDir '.config' }
    $configs = @((Join-Path $codex 'config.toml'), (Join-Path $claude '.claude.json'),
                 (Join-Path $roaming 'Claude\claude_desktop_config.json'))
    foreach ($name in '.cursor\mcp.json', '.trae\mcp.json', '.trae-cn\mcp.json', '.zcode\cli\config.json',
                     '.opencode\opencode.json', '.opencode\opencode.jsonc') {
        $configs += Join-Path $profileDir $name
    }
    $configs += (Join-Path $openConfig 'opencode\opencode.json'), (Join-Path $openConfig 'opencode\opencode.jsonc')
    $found = $false
    foreach ($config in $configs) {
        if ([IO.File]::Exists($config) -and (Select-String -LiteralPath $config -SimpleMatch 'lmem-memory' -Quiet)) {
            $command = $null
            if ([IO.Path]::GetExtension($config) -eq '.json') {
                try {
                    $document = ConvertFrom-Json -InputObject ([IO.File]::ReadAllText($config))
                    $command = $document.mcpServers.'lmem-memory'.command
                    if (-not $command) { $command = $document.mcp.servers.'lmem-memory'.command }
                    if (-not $command) { $command = $document.mcp.'lmem-memory'.command }
                    if ($command -is [array]) { $command = $command[0] }
                } catch {}
            } elseif ([IO.Path]::GetExtension($config) -eq '.toml') {
                try { $command = Get-CodexCommand $config } catch {}
            }
            if ($command -is [string] -and [IO.Path]::IsPathRooted($command) -and -not [IO.File]::Exists($command)) {
                "MCP $config 的 Python 路径已失效。安装后请用 launch\windows\lmem.bat connect 重新接入。"
            } elseif ($command -is [string] -and [IO.Path]::IsPathRooted($command) -and $command -ine $venvExe) {
                "MCP $config 指向其他环境。请核对后用 launch\windows\lmem.bat connect 重新接入。"
            } else {
                "MCP $config 已包含 LMem 配置。安装后运行 --status 核对解释器，用 launch\windows\lmem.bat connect 重新接入。"
            }
            $found = $true
        }
    }
    if (-not $found) { 'MCP 默认配置路径中未检测到 LMem 接入。' }
}

function Install-PrivatePython {
    # The full 3.14.10 ZIPs include ensurepip/venv; pin all official hashes rather
    # than resolving "latest" at runtime. Development/CI can also use Python 3.11+.
    # https://www.python.org/ftp/python/3.14.10/windows-3.14.10.json
    $arch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
    $platform, $hash = switch ($arch) {
        'AMD64' { 'amd64', 'cc28026a650970cc1570bb127312f1f9634eb67abfe157ae6ca1acbbc627d091' }
        'ARM64' { 'arm64', 'a7dae9a65d9ffb674d6f3c6d0476cdd10adc77876bb4426007684f8886ac2f77' }
        'x86'   { 'win32', 'e1686e7cc076a53675510bba7ed715899f9bdbc6490d9bc238a8ed78f68d377d' }
        default { throw "Unsupported Windows CPU architecture: $arch. Install Python 3.11+ and try again." }
    }
    $name = "python-3.14.10-$platform"
    $installDir = Join-Path $toolDir $name
    $exe = Join-Path $installDir 'python.exe'
    if (Test-Python $exe) { return $exe }

    $staging = Join-Path $toolDir ([guid]::NewGuid().ToString('N'))
    $null = [IO.Directory]::CreateDirectory($staging)
    try {
        $zip = Join-Path $staging 'python.zip'
        $unpacked = Join-Path $staging 'runtime'
        $url = if ($env:LMEM_PYTHON_URL) { $env:LMEM_PYTHON_URL } elseif ($env:LMEM_PYTHON_MIRROR) {
            $env:LMEM_PYTHON_MIRROR.TrimEnd('/') + "/$name.zip"
        } else { "https://www.python.org/ftp/python/3.14.10/$name.zip" }
        $hint = '请检查网络与代理，或设置 LMEM_PYTHON_MIRROR / LMEM_PYTHON_URL 后重试。也可以手动安装适配本机架构的 Python 3.11+（含 venv）。'
        if ($url -notmatch '^https?://') { throw "Python 下载地址需要 http 或 https。$hint" }
        $ProgressPreference = 'SilentlyContinue'
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        for ($attempt = 1; $attempt -le 3; $attempt++) {
            [Console]::Error.WriteLine("[LMem] 正在下载 Python 3.14.10 ($platform)，第 $attempt/3 次。")
            try {
                Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $zip -TimeoutSec 120
                break
            } catch {
                if ($attempt -eq 3) { throw "Python 下载失败。$hint" }
                Start-Sleep -Seconds $attempt
            }
        }
        if ((Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash -ne $hash) {
            throw "Python 下载文件的 SHA-256 校验失败，请确认镜像提供原版 $name.zip。$hint"
        }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [IO.Compression.ZipFile]::ExtractToDirectory($zip, $unpacked)
        if (-not (Test-Python (Join-Path $unpacked 'python.exe'))) { throw 'Downloaded Python cannot run on this machine.' }
        if ([IO.Directory]::Exists($installDir)) {
            [IO.Directory]::Move($installDir, "$installDir-broken-$([guid]::NewGuid().ToString('N'))")
        }
        [IO.Directory]::Move($unpacked, $installDir)
        return $exe
    } finally {
        $actual = (Get-Item -LiteralPath $staging -Force).FullName
        if ([IO.Path]::GetDirectoryName($actual) -ne $toolDir -or [IO.Path]::GetFileName($actual) -notmatch '^[0-9a-f]{32}$') {
            throw "Unexpected Python staging directory: $actual"
        }
        Remove-Item -LiteralPath $actual -Recurse -Force
    }
}

try {
    Test-Checkout
    if ($Status) { Show-Status; exit 0 }
    if ($SelectUser) {
        $devDir = Join-Path $root '.venv'
        if ([IO.Directory]::Exists($devDir) -and ((Get-Item -LiteralPath $devDir -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw '.venv 指向其他目录，无法安全移除开发标记。'
        }
        $marker = Join-Path $devDir '.lmem-dev'
        if ([IO.File]::Exists($marker)) { [IO.File]::Delete($marker) }
        '当前目录默认模式已切回 user，保留已有 .venv 和记忆数据。'
        if ($env:LMEM_LAUNCH_MODE) { '当前终端设置了 LMEM_LAUNCH_MODE，仍会覆盖目录默认值。' }
        exit 0
    }
} catch {
    [Console]::Error.WriteLine("[LMem] $($_.Exception.Message)")
    exit 1
}

# Two launchers can start together while Python is downloading or venv is seeding pip.
$id = [BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash(
    [Text.Encoding]::UTF8.GetBytes($root.ToUpperInvariant()))).Replace('-', '')
$mutex = [Threading.Mutex]::new($false, "Local\LMemSourcePython-$id")
$locked = $false
try {
    try { $null = $mutex.WaitOne() } catch [Threading.AbandonedMutexException] {}
    $locked = $true
    if (Test-Python $venvExe -Virtual -WithPip) { exit 0 }
    $inProgress = Join-Path $venvDir '.lmem-creating'
    if ([IO.Directory]::Exists($venvDir)) {
        if ([IO.File]::Exists((Join-Path $venvDir 'bin/python')) -or [IO.File]::Exists((Join-Path $venvDir 'bin/activate'))) {
            throw "$venvDir is a POSIX environment. Use its shell launcher or a separate Windows checkout."
        }
        $contents = Get-ChildItem -LiteralPath $venvDir -Force | Select-Object -First 1
        if ($contents -and -not [IO.File]::Exists((Join-Path $venvDir 'pyvenv.cfg')) -and -not [IO.File]::Exists($inProgress)) {
            throw "$venvDir contains files but is not a Python virtual environment. Choose a separate checkout."
        }
    }
    foreach ($path in $venvDir, $toolDir) {
        if ([IO.Directory]::Exists($path) -and ((Get-Item -LiteralPath $path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Cannot automatically repair a linked directory: $path"
        }
    }
    if (Test-Python $venvExe -Virtual) {
        & $venvExe -I -m ensurepip --upgrade
        if ($LASTEXITCODE -eq 0 -and (Test-Python $venvExe -Virtual -WithPip)) { exit 0 }
    }
    $python = Find-Python
    if (-not $python) {
        if ($Mode -eq 'dev') { throw '开发模式需要适配本机架构的 Python 3.11+（含 venv）。请安装后重新运行 launch\windows\setup.bat --dev。' }
        $python = Install-PrivatePython
    }
    $rememberDev = ($Mode -eq 'dev' -and [IO.File]::Exists((Join-Path $venvDir '.lmem-dev')))
    $rememberRuns = ($Mode -eq 'user' -and [IO.File]::Exists((Join-Path $venvDir '.lmem-use-runs')))
    if ([IO.Directory]::Exists($venvDir)) {
        $null = [IO.Directory]::CreateDirectory($toolDir)
        $backup = Join-Path $toolDir "$venvName-broken-$([guid]::NewGuid().ToString('N'))"
        [IO.Directory]::Move($venvDir, $backup)
        [Console]::Error.WriteLine("[LMem] Saved the previous environment in $backup")
    }
    [Console]::Error.WriteLine("[LMem] 正在使用 $python 创建环境 $venvName ...")
    $null = [IO.Directory]::CreateDirectory($venvDir)
    [IO.File]::WriteAllText($inProgress, '')
    if ($rememberDev) { [IO.File]::WriteAllText((Join-Path $venvDir '.lmem-dev'), '') }
    if ($rememberRuns) { [IO.File]::WriteAllText((Join-Path $venvDir '.lmem-use-runs'), '') }
    & $python -I -m venv $venvDir
    if ($LASTEXITCODE -ne 0 -or -not (Test-Python $venvExe -Virtual -WithPip)) { throw "Could not create $venvDir. See the Python error above and retry." }
    [IO.File]::Delete($inProgress)
} catch {
    [Console]::Error.WriteLine("[FAIL] $($_.Exception.Message)")
    exit 1
} finally {
    if ($locked) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
