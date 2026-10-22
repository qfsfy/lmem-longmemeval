@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
REM LMem CLI entry: run.bat [global args] <command> ...  (= python -m lmem.cli)
cd /d %~dp0
.venv\Scripts\python.exe -m lmem.cli %*
