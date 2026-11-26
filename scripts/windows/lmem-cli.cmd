@echo off
setlocal DisableDelayedExpansion
"%~dp0runtime\python.exe" -X utf8 -B -m lmem.cli %*
exit /b %errorlevel%
