@echo off
setlocal DisableDelayedExpansion
set "PYTHONIOENCODING=utf-8"
chcp 65001 >nul
for %%I in ("%~dp0..\..") do set "ROOT=%%~fI"
set "EXTRAS="
set "DOWNLOAD_DATA="
set "GPU_EMBED="
set "PREPARE_CLI="
set "SELECT_DEV="
set "ACTION=install"
set "SEEN_OPTION="
set "PUSHED="
set "WAIT_ON_ERROR="
if "%~1"=="" set "WAIT_ON_ERROR=1"
set "PSEXE=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
:parse
if "%~1"=="" goto install
if /I "%~1"=="--help" goto help
if /I "%~1"=="--status" goto single_option
if /I "%~1"=="--doctor" goto single_option
if /I "%~1"=="--user" goto single_option
if /I "%~1"=="--prepare-cli" (
  set "PREPARE_CLI=1"
  goto next
)
if /I "%~1"=="--with-web" (
  set "EXTRAS=%EXTRAS% ui api"
  goto next
)
if /I "%~1"=="--with-agent" (
  set "EXTRAS=%EXTRAS% mcp"
  goto next
)
if /I "%~1"=="--with-desktop" (
  set "EXTRAS=%EXTRAS% desktop"
  goto next
)
if /I "%~1"=="--with-embeddings" (
  set "EXTRAS=%EXTRAS% embeddings"
  goto next
)
if /I "%~1"=="--dev" (
  set "EXTRAS=%EXTRAS% dev"
  set "SELECT_DEV=1"
  goto next
)
if /I "%~1"=="--data" (
  set "DOWNLOAD_DATA=1"
  goto next
)
if /I "%~1"=="--with-gpu-embed" (
  set "GPU_EMBED=1"
  goto next
)
if /I "%~1"=="--no-gpu-embed" (
  set "GPU_EMBED="
  goto next
)
echo [LMem] 未知安装选项。请运行 launch\windows\setup.bat --help。 1>&2
exit /b 2
:next
set "SEEN_OPTION=1"
shift
goto parse
:single_option
if defined SEEN_OPTION goto mixed_options
if not "%~2"=="" goto mixed_options
set "ACTION=status"
if /I "%~1"=="--user" set "ACTION=user"
goto install
:mixed_options
echo [LMem] --user 和 --status 请分别单独运行。 1>&2
exit /b 2

:install
if not exist "%ROOT%\scripts\windows\ensure-python.ps1" goto incomplete
if /I "%ACTION%"=="user" (
  "%PSEXE%" -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "%ROOT%\scripts\windows\ensure-python.ps1" -Mode user -SelectUser
  if errorlevel 1 goto error
  exit /b 0
)
set "MODE=user"
if exist "%ROOT%\.venv\.lmem-dev" if not exist "%ROOT%\.venv\.lmem-dev\" set "MODE=dev"
if defined SELECT_DEV goto dev
if not defined LMEM_LAUNCH_MODE goto resolved
rem Delay expansion until after cmd parses metacharacters. Use our own
rem spelling of the variable name even when the caller set lmem_launch_mode.
setlocal EnableDelayedExpansion
set "LMEM_CHECK_MODE=!LMEM_LAUNCH_MODE!"
set LMEM_CHECK_MODE | "%SystemRoot%\System32\findstr.exe" /l /x /c:"LMEM_CHECK_MODE=user" >nul
if not errorlevel 1 (endlocal & goto user)
set LMEM_CHECK_MODE | "%SystemRoot%\System32\findstr.exe" /l /x /c:"LMEM_CHECK_MODE=dev" >nul
if not errorlevel 1 (endlocal & goto dev)
endlocal
echo [LMem] LMEM_LAUNCH_MODE 只接受 dev 或 user。 1>&2
exit /b 2
:user
set "MODE=user"
goto resolved
:dev
set "MODE=dev"
:resolved
if "%MODE%"=="dev" (
  set "VENV=.venv"
) else (
  set "VENV=.lmem-runtime"
)
if "%ACTION%"=="status" (
  "%PSEXE%" -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "%ROOT%\scripts\windows\ensure-python.ps1" -Mode %MODE% -Status
  if errorlevel 1 goto error
  exit /b 0
)
pushd "%ROOT%" || goto incomplete
set "PUSHED=1"
set "PYTHON=%ROOT%\%VENV%\Scripts\python.exe"
"%PSEXE%" -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File scripts\windows\ensure-python.ps1 -Mode %MODE%
if errorlevel 1 goto error
if defined PREPARE_CLI goto done
"%PYTHON%" -I -X utf8 scripts\bootstrap_env.py %MODE% %EXTRAS% || goto error

if defined GPU_EMBED call :gpu || goto error
if defined DOWNLOAD_DATA call :data || goto error
if defined SELECT_DEV (
  type nul >".venv\.lmem-dev" || goto error
)
:done
popd
endlocal & set "LMEM_PYTHON=%PYTHON%" & set "LMEM_RESOLVED_MODE=%MODE%"
exit /b 0

:gpu
echo Downloading the explicitly selected GPU embedding stack, approximately 4.9GB ...
if not exist ".tools\llama.cpp\llama-server.exe" (
  if not exist ".tools" mkdir ".tools"
  curl -fL --retry 5 --retry-all-errors -o ".tools\llama.zip" https://github.com/ggml-org/llama.cpp/releases/download/b11609/llama-b11609-bin-win-cuda-13.4-x64.zip || exit /b 1
  curl -fL --retry 5 --retry-all-errors -o ".tools\cudart.zip" https://github.com/ggml-org/llama.cpp/releases/download/b11609/cudart-llama-bin-win-cuda-13.4-x64.zip || exit /b 1
  powershell -NoProfile -Command "$ErrorActionPreference='Stop'; Expand-Archive -Force -LiteralPath '.tools\llama.zip' -DestinationPath '.tools\llama.cpp'; Expand-Archive -Force -LiteralPath '.tools\cudart.zip' -DestinationPath '.tools\llama.cpp'" || exit /b 1
)
if not exist ".models\qwen3-embedding-4b-q8_0.gguf" (
  if not exist ".models" mkdir ".models"
  curl -fL --retry 5 --retry-all-errors -o ".models\qwen3-embedding-4b-q8_0.gguf.tmp" https://hf-mirror.com/Qwen/Qwen3-Embedding-4B-GGUF/resolve/main/Qwen3-Embedding-4B-Q8_0.gguf || exit /b 1
  "%PYTHON%" -I -c "from pathlib import Path; p=Path('.models/qwen3-embedding-4b-q8_0.gguf.tmp'); f=p.open('rb'); magic=f.read(4); f.close(); assert magic == b'GGUF', 'Invalid GGUF download'; p.replace(p.with_suffix(''))" || exit /b 1
)
echo Start the service with launch\dev\start-embed-4b.bat.
exit /b 0

:data
if not exist "data\longmemeval" mkdir "data\longmemeval"
curl -fL --retry 3 -o "data\longmemeval\longmemeval_oracle.json.tmp" https://hf-mirror.com/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json || exit /b 1
"%PYTHON%" -I -c "import json; from pathlib import Path; p=Path('data/longmemeval/longmemeval_oracle.json.tmp'); data=json.loads(p.read_text(encoding='utf-8')); assert isinstance(data, list) and data, 'Invalid Oracle data'; p.replace(p.with_suffix(''))" || exit /b 1
exit /b 0

:help
echo Usage: launch\windows\setup.bat [options]
echo   --with-web         Gradio and REST API extras
echo   --with-agent       MCP extra
echo   --with-desktop     pywebview desktop extra
echo   --with-embeddings  CPU embedding extra
echo   --dev              Use .venv for development; install test and build tools
echo   --user             切回用户模式，保留 .venv 和记忆数据
echo   --status, --doctor 只读诊断模式、Python、依赖、数据目录和 MCP 配置
echo   --data             Download LongMemEval Oracle data
echo   --with-gpu-embed   Download llama.cpp and the 4B GPU model explicitly
echo   --no-gpu-embed     Compatibility option; GPU download is off by default
exit /b 0

:error
if defined PUSHED popd
echo [LMem] 环境准备失败。请查看上方错误或运行 launch\windows\setup.bat --status。 1>&2
if defined WAIT_ON_ERROR pause
exit /b 1
:incomplete
echo [LMem] 启动文件不完整。请先将整个 ZIP 完整解压到可写目录，再启动。 1>&2
if defined WAIT_ON_ERROR pause
exit /b 1
