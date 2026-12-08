@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
for %%I in ("%~dp0..\..") do set "ROOT=%%~fI"
if not exist "%ROOT%\launch\windows\setup.bat" goto incomplete
rem Expand ROOT only on CALL's second pass to preserve literal percent signs in paths.
call "%%ROOT%%\launch\windows\setup.bat" --prepare-cli 1>&2
set "LMEM_EXIT=%errorlevel%"
if not "%LMEM_EXIT%"=="0" goto failure
"%LMEM_PYTHON%" -I -X utf8 "%ROOT%\scripts\launch.py" %LMEM_RESOLVED_MODE% %*
set "LMEM_EXIT=%errorlevel%"
if "%LMEM_EXIT%"=="0" exit /b 0
:failure
goto finish
:incomplete
>&2 echo [LMem] 启动文件不完整或目录不可访问。请先将整个 ZIP 完整解压到可写目录，再启动。
set "LMEM_EXIT=1"
:finish
if "%~1"=="" pause
exit /b %LMEM_EXIT%
