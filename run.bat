@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
if not exist "%~dp0scripts\install.bat" goto incomplete
pushd "%~dp0" || goto incomplete
call scripts\install.bat --prepare-cli 1>&2
set "LMEM_EXIT=%errorlevel%"
popd
if not "%LMEM_EXIT%"=="0" goto failure
"%LMEM_PYTHON%" -I -X utf8 "%~dp0scripts\launch.py" %LMEM_RESOLVED_MODE% %*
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
