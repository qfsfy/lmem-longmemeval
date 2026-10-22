@echo off
REM LMem one-click installer (Windows)
REM Usage: scripts\install.bat [--with-web] [--with-agent] [--with-desktop] [--data] [--no-gpu-embed]
REM   --with-web     Web GUI + REST API dependencies
REM   --with-agent   MCP (agent integration) dependencies
REM   --with-desktop pywebview desktop window (Endfield UI)
REM   --data         Download LongMemEval Oracle dataset (15MB)
REM   --no-gpu-embed Skip GPU embed stack (llama.cpp + Qwen3-Embedding-4B, ~4.9GB;
REM                  downloaded by default -- whether to use it is a runtime
REM                  --embed choice, so the cost is yours to decide)
setlocal EnableDelayedExpansion
set PYTHONIOENCODING=utf-8
chcp 65001 >nul
cd /d %~dp0..

set EXTRA=
set DOWNLOAD_DATA=
set GPU_EMBED=1
:loop
if "%1"=="" goto run
if /I "%1"=="--with-web" set EXTRA=%EXTRA% -r requirements-web.txt
if /I "%1"=="--with-agent" set EXTRA=%EXTRA% -r requirements-agent.txt
if /I "%1"=="--with-desktop" set EXTRA=%EXTRA% -r requirements-desktop.txt
if /I "%1"=="--data" set DOWNLOAD_DATA=1
if /I "%1"=="--no-gpu-embed" set GPU_EMBED=0
shift
goto loop
:run

if not exist .venv (
  echo [1/5] Creating virtualenv .venv ...
  python -m venv .venv || goto :err
) else (
  echo [1/5] .venv exists, skip creating
)

echo [2/5] Installing dependencies (Aliyun mirror, fallback to official) ...
.venv\Scripts\python.exe -m pip install -q --upgrade pip || goto :err
.venv\Scripts\python.exe -m pip install -q -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/ || .venv\Scripts\python.exe -m pip install -q -r requirements.txt || goto :err
if not "%EXTRA%"=="" .venv\Scripts\python.exe -m pip install -q %EXTRA% -i https://mirrors.aliyun.com/pypi/simple/

echo [3/5] Injecting source path (editable-install equivalent) ...
for /f "delims=" %%i in ('.venv\Scripts\python.exe -c "import site; print(site.getsitepackages()[0])"') do set SP=%%i
echo %~dp0..\src> "%SP%\lmem-src.pth"

if "%GPU_EMBED%"=="1" (
  echo [4/5] Downloading GPU embed stack (default tier qwen4b: llama.cpp CUDA + Qwen3-Embedding-4B, ~4.9GB) ...
  if not exist .tools\llama.cpp\llama-server.exe (
    if not exist .tools mkdir .tools
    curl -L --retry 5 --retry-all-errors -o .tools\llama.zip https://github.com/ggml-org/llama.cpp/releases/download/b11609/llama-b11609-bin-win-cuda-13.4-x64.zip || goto :embedfail
    curl -L --retry 5 --retry-all-errors -o .tools\cudart.zip https://github.com/ggml-org/llama.cpp/releases/download/b11609/cudart-llama-bin-win-cuda-13.4-x64.zip || goto :embedfail
    powershell -Command "Expand-Archive -Force .tools\llama.zip .tools\llama.cpp; Expand-Archive -Force .tools\cudart.zip .tools\llama.cpp" || goto :embedfail
    del .tools\llama.zip .tools\cudart.zip
  ) else (
    echo        llama.cpp already present, skip
  )
  if not exist .models\qwen3-embedding-4b-q8_0.gguf (
    if not exist .models mkdir .models
    curl -L --retry 5 --retry-all-errors -o .models\qwen3-embedding-4b-q8_0.gguf.tmp https://hf-mirror.com/Qwen/Qwen3-Embedding-4B-GGUF/resolve/main/Qwen3-Embedding-4B-Q8_0.gguf || goto :embedfail
    powershell -Command "$h=[System.IO.File]::ReadAllBytes('.models\qwen3-embedding-4b-q8_0.gguf.tmp')[0..3]; if(-not([System.Text.Encoding]::ASCII.GetString($h) -eq 'GGUF')){exit 1}" || goto :embedfail
    move /y .models\qwen3-embedding-4b-q8_0.gguf.tmp .models\qwen3-embedding-4b-q8_0.gguf >nul
  ) else (
    echo        Qwen3-Embedding-4B already present, skip
  )
  echo        Done. Enable with: scripts\start_embed_server.bat (resident, ~5GB VRAM)
  echo        Too heavy for you: run with --embed small (bge-small CPU); the
  echo        download stays on disk and does no harm.
) else (
  echo [4/5] GPU embed stack skipped (--no-gpu-embed) -- use --embed small or --embed auto at runtime
)

:datasection
if defined DOWNLOAD_DATA (
  echo [5/5] Downloading LongMemEval Oracle dataset (15MB) ...
  if not exist data\longmemeval mkdir data\longmemeval
  curl -L -o data\longmemeval\longmemeval_oracle.json https://hf-mirror.com/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json
) else (
  echo [5/5] Dataset skipped (--data to enable)
)

echo.
echo [OK] Install finished. Quick start (see docs\ for manuals):
echo    Desktop app : double-click the "LMem desktop" .bat (native UI)
echo    Web GUI     : double-click the "start system" .bat, or: run.bat serve
echo    Offline demo: run.bat demo
goto :eof
:embedfail
echo [WARN] GPU embed stack download failed (network). Re-run this script later,
echo        or use --embed small / --embed auto at runtime.
goto :datasection
:err
echo [FAIL] Install failed, check the error above.
exit /b 1
