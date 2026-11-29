@echo off
setlocal DisableDelayedExpansion
set "PYTHONIOENCODING=utf-8"
chcp 65001 >nul
cd /d "%~dp0.."
set "EXTRAS="
set "DOWNLOAD_DATA="
set "GPU_EMBED="
:parse
if "%~1"=="" goto install
if /I "%~1"=="--help" goto help
if /I "%~1"=="--with-web" (
  set "EXTRAS=%EXTRAS%ui,api,"
  goto next
)
if /I "%~1"=="--with-agent" (
  set "EXTRAS=%EXTRAS%mcp,"
  goto next
)
if /I "%~1"=="--with-desktop" (
  set "EXTRAS=%EXTRAS%desktop,"
  goto next
)
if /I "%~1"=="--with-embeddings" (
  set "EXTRAS=%EXTRAS%embeddings,"
  goto next
)
if /I "%~1"=="--dev" (
  set "EXTRAS=%EXTRAS%dev,"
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
echo [FAIL] Unknown option: %~1
exit /b 2
:next
shift
goto parse

:install
if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Creating .venv ...
  python -m venv .venv || goto error
)
".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 'Python 3.11 or later is required')" || goto error
set "INSTALL_TARGET=."
if defined EXTRAS set "INSTALL_TARGET=.[%EXTRAS:~0,-1%]"
echo [2/3] Installing %INSTALL_TARGET% from pyproject.toml ...
".venv\Scripts\python.exe" -m pip install --upgrade "pip>=26.2" || goto error
".venv\Scripts\python.exe" -m pip install -e "%INSTALL_TARGET%" || goto error

if defined GPU_EMBED call :gpu
if errorlevel 1 goto error
if defined DOWNLOAD_DATA call :data
if errorlevel 1 goto error
echo [3/3] Installation complete.
echo Offline demo: run.bat --llm mock --embed none demo
echo Defaults: offline mock LLM and keyword retrieval; no model service required.
echo CPU embeddings: install --with-embeddings and choose --embed small.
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
  ".venv\Scripts\python.exe" -c "from pathlib import Path; p=Path('.models/qwen3-embedding-4b-q8_0.gguf.tmp'); f=p.open('rb'); magic=f.read(4); f.close(); assert magic == b'GGUF', 'Invalid GGUF download'; p.replace(p.with_suffix(''))" || exit /b 1
)
echo Start the service with scripts\start_embed_server.bat.
exit /b 0

:data
if not exist "data\longmemeval" mkdir "data\longmemeval"
curl -fL --retry 3 -o "data\longmemeval\longmemeval_oracle.json.tmp" https://hf-mirror.com/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json || exit /b 1
".venv\Scripts\python.exe" -c "import json; from pathlib import Path; p=Path('data/longmemeval/longmemeval_oracle.json.tmp'); data=json.loads(p.read_text(encoding='utf-8')); assert isinstance(data, list) and data, 'Invalid Oracle data'; p.replace(p.with_suffix(''))" || exit /b 1
exit /b 0

:help
echo Usage: scripts\install.bat [options]
echo   --with-web         Gradio and REST API extras
echo   --with-agent       MCP extra
echo   --with-desktop     pywebview desktop extra
echo   --with-embeddings  CPU embedding extra
echo   --dev              Test and build tools
echo   --data             Download LongMemEval Oracle data
echo   --with-gpu-embed   Download llama.cpp and the 4B GPU model explicitly
echo   --no-gpu-embed     Compatibility option; GPU download is off by default
exit /b 0

:error
echo [FAIL] Installation failed. See the error above.
exit /b 1
