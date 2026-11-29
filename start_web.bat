@echo off
setlocal DisableDelayedExpansion
set "PYTHONIOENCODING=utf-8"
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
  call scripts\install.bat --with-web --with-agent
  if errorlevel 1 exit /b 1
)
".venv\Scripts\python.exe" -c "import gradio, fastapi, uvicorn" >nul 2>nul
if errorlevel 1 (
  echo [FAIL] Web dependencies are missing. Run: scripts\install.bat --with-web --with-agent
  pause
  exit /b 1
)
call run.bat --llm mock --embed none serve %*
set "LMEM_EXIT=%errorlevel%"
if not "%LMEM_EXIT%"=="0" pause
exit /b %LMEM_EXIT%
