@echo off
setlocal DisableDelayedExpansion
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [FAIL] Install first: scripts\install.bat
  exit /b 1
)
".venv\Scripts\python.exe" -m lmem.cli %*
exit /b %errorlevel%
