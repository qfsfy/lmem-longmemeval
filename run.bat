set PYTHONIOENCODING=utf-8
@echo off
REM LMem 启动入口：run.bat [全局参数] <命令> ... （等价 python -m lmem.cli）
cd /d %~dp0
.venv\Scripts\python.exe -m lmem.cli %*
