@echo off
setlocal DisableDelayedExpansion
if /I "%~1"=="--help" goto help
if "%~1"=="" goto launch
if /I not "%~1"=="--config" goto invalid
if "%~2"=="" goto invalid
if not "%~3"=="" goto invalid
if not exist "%~f2" goto missing_config
set "LMEM_CONFIG=%~f2"

:launch
if defined LMEM_CONFIG for %%I in ("%LMEM_CONFIG%") do set "LMEM_CONFIG=%%~fI"
if defined LMEM_DATA_DIR for %%I in ("%LMEM_DATA_DIR%") do set "LMEM_DATA_DIR=%%~fI"
if not exist "%~dp0web-runtime\python.exe" (
  echo [LMem] Install the optional Web interface component first.
  pause
  exit /b 1
)
set "GRADIO_ANALYTICS_ENABLED=False"
set "GRADIO_SHARE=False"
set "GRADIO_SSR_MODE=False"
set "GRADIO_MCP_SERVER=False"
set "GRADIO_ALLOWED_PATHS="
set "GRADIO_ROOT_PATH="
set "GRADIO_SERVER_NAME=127.0.0.1"
set "GRADIO_SERVER_PORT=7860"
if not "%NO_PROXY%"=="*" set "NO_PROXY=127.0.0.1,localhost,%NO_PROXY%"
set "PYTHONUNBUFFERED=1"
echo [LMem] The local Web interface opens at http://127.0.0.1:7860 when ready.
echo [LMem] Keep this console open. Press Ctrl+C to stop the service.
pushd "%~dp0" || exit /b 1
"%~dp0web-runtime\python.exe" -X utf8 -B -m lmem.cli serve --host 127.0.0.1 --no-api
set "LMEM_WEB_EXIT=%errorlevel%"
popd
if not "%LMEM_WEB_EXIT%"=="0" pause
exit /b %LMEM_WEB_EXIT%

:missing_config
echo [LMem] The selected configuration file does not exist.
exit /b 2

:invalid
echo [LMem] Unsupported or incomplete argument. Run lmem-web.cmd --help.
exit /b 2

:help
echo Usage: lmem-web.cmd [--config "path\to\lmem.json"]
echo Starts the optional browser interface on http://127.0.0.1:7860.
echo By default it uses the same configuration and data as LMem Desktop.
exit /b 0
