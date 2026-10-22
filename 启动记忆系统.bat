@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
title LMem - Long-term Memory System
cd /d %~dp0

REM ===== First run: auto-install dependencies (GPU embed stack included) =====
if not exist .venv\Scripts\python.exe (
  echo [First run] Installing dependencies, 5-15 min incl. 4.9GB embed model...
  call scripts\install.bat --with-web --with-agent
  if errorlevel 1 (
    echo [FAIL] Install failed. Take a screenshot of the error and ask for help.
    pause
    exit /b 1
  )
)

REM ===== Embed tier: qwen4b if the GPU embed server is up, else small (CPU) =====
set EMB=qwen4b
curl -s -m 2 http://127.0.0.1:8322/health | findstr /C:"ok" >nul 2>&1
if errorlevel 1 (
  set EMB=small
  echo [INFO] GPU embed server not running; using bge-small on CPU this session.
  echo        To enable Qwen3-Embedding-4B: run scripts\start_embed_server.bat
  echo        in another window, then restart this program.
)

echo.
echo ============================================
echo   LMem starting  (embed tier: %EMB%)
echo   Browser will open http://127.0.0.1:7860
echo   AGENT page: one-click MCP setup for
echo   Claude Code / Cursor / Codex / ZCode ...
echo   Close this window to stop the system.
echo ============================================
echo.
.venv\Scripts\python.exe -m lmem.cli --llm mock --embed %EMB% serve --port 7860 --api
pause
