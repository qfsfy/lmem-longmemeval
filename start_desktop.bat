@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
title LMem Desktop (Endfield UI)
cd /d "%~dp0" || exit /b 1
if not exist .venv\Scripts\python.exe (
  echo [First run] Installing dependencies...
  call scripts\install.bat --with-agent --with-desktop
  if errorlevel 1 (
    echo [FAIL] Install failed. See messages above.
    pause
    exit /b 1
  )
)
".venv\Scripts\python.exe" -m lmem.desktop %*
set "LMEM_EXIT=%errorlevel%"
if not "%LMEM_EXIT%"=="0" pause
exit /b %LMEM_EXIT%
