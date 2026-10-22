@echo off
REM ============================================================
REM  One-shot: rename this project folder to <drive>\lmem-longmemeval
REM  and repair the virtualenv afterwards.
REM
REM  BEFORE running: close ZCode / VS Code / terminals that have
REM  this folder open (Windows forbids renaming a folder that is
REM  any running process's working directory or has open files).
REM
REM  HOW IT AVOIDS LOCKING ITSELF: a running .bat keeps its own
REM  file open the whole time, so a script can never rename the
REM  folder it lives in directly. This script therefore:
REM    1. copies itself to %%TEMP%% and writes the parameters to
REM       a small argument file (cmd "start" silently fails when
REM       given quoted path arguments, so no args are passed),
REM    2. launches the copy with no arguments in a NEW window and
REM       EXITS at once, releasing the lock on its own file,
REM    3. the copy waits 2s, renames the folder, refreshes the
REM       .venv scripts, re-injects the source path and verifies
REM       the import, then shows the result and waits for a key.
REM
REM  Optional argument: a different new folder name (for testing).
REM  Environment LMEM_RENAME_NOPAUSE=1 skips the pauses (automation).
REM  ASCII-only on purpose (codepage-safe on any Windows locale).
REM ============================================================
setlocal EnableExtensions
set "ARGFILE=%TEMP%\lmem-rename.arg"
set "LOG=%TEMP%\lmem-rename.log"
REM child detection by our own location (not the argument file - that
REM would misfire if the parent is double-clicked twice in a row)
if /I "%~f0"=="%TEMP%\lmem-rename.bat" goto doit

REM ---------------- part 1: parent (the double-clicked script) ----
set "OLDDIR=%~dp0"
for %%i in ("%OLDDIR:~0,-1%") do set "OLDDIR=%%~dpi"
for %%i in ("%OLDDIR:~0,-1%") do set "OLDDIR=%%~fi"
if not exist "%OLDDIR%\src\lmem\" (
  echo [FAIL] Run this script from inside the project's scripts folder.
  set "RC=1" & goto fin
)
set "NEWNAME=lmem-longmemeval"
if not "%~1"=="" set "NEWNAME=%~1"
REM only allow simple names - ampersands etc. would break echo of args
echo %NEWNAME%| findstr /r "^[A-Za-z0-9_-][A-Za-z0-9_-]*$" >nul
if errorlevel 1 (
  echo [FAIL] Name may only contain A-Z a-z 0-9 _ -
  set "RC=1" & goto fin
)
set "DRIVE=%~d0"
set "NEW=%DRIVE%\%NEWNAME%"
if /I "%OLDDIR%"=="%NEW%" (
  echo [SKIP] Folder is already %NEW% - nothing to do.
  set "RC=0" & goto fin
)
if exist "%NEW%" (
  echo [FAIL] Target %NEW% already exists. Remove it or choose another name.
  set "RC=1" & goto fin
)
echo Project : %OLDDIR%
echo Rename  : %NEW%
echo A new window finishes the job; this window closes now.
copy /y "%~f0" "%TEMP%\lmem-rename.bat" >nul 2>&1
if not exist "%TEMP%\lmem-rename.bat" (
  echo [FAIL] Could not copy the script to TEMP.
  set "RC=1" & goto fin
)
>  "%ARGFILE%" echo %OLDDIR%
>> "%ARGFILE%" echo %NEWNAME%
cd /d %DRIVE%\
start "" "%TEMP%\lmem-rename.bat"
exit /b 0

REM ---------------- part 2: child (the TEMP copy) ------------------
:doit
REM parameters come from the argument file written by the parent
set "A="
set "B="
for /f "usebackq delims=" %%a in ("%ARGFILE%") do (
  if not defined A (set "A=%%a") else if not defined B set "B=%%a"
)
del /q "%ARGFILE%" >nul 2>&1
set "OLDDIR=%A%"
set "NEWNAME=%B%"
set "DRIVE=%OLDDIR:~0,2%"
set "NEW=%DRIVE%\%NEWNAME%"
echo [%date% %time%] child start > "%LOG%"
echo OLDDIR=%OLDDIR% >> "%LOG%"
echo NEWNAME=%NEWNAME% >> "%LOG%"
if not defined OLDDIR (
  echo [FAIL] Missing argument file - please run the original script.
  set "RC=1" & goto fin
)
if not exist "%OLDDIR%\src\lmem\" (
  echo [FAIL] "%OLDDIR%" does not look like this project - stopped.
  set "RC=1" & goto fin
)
REM drive roots never contain spaces - unquoted on purpose ("G:\" in
REM quotes is invalid path syntax and the cd would silently fail)
cd /d %DRIVE%\
echo cwd=%CD% >> "%LOG%"
REM give the parent window time to exit and release all handles
ping -n 3 127.0.0.1 >nul
ren "%OLDDIR%" "%NEWNAME%"
if errorlevel 1 (
  echo ren failed errorlevel %errorlevel% >> "%LOG%"
  type "%LOG%"
  echo [FAIL] "%OLDDIR%" is still in use.
  echo         Close every app that opened it ^(ZCode / VS Code /
  echo         terminals / Explorer previews^), then run this again.
  set "RC=1" & goto fin
)
echo [1/4] Folder renamed to %NEW%
echo ren ok >> "%LOG%"

if not exist "%NEW%\.venv\Scripts\python.exe" (
  echo [2/4] No .venv found - skipped
  echo [3/4] Skipped
  echo [4/4] Skipped
  set "RC=0" & goto fin
)
"%NEW%\.venv\Scripts\python.exe" -m venv "%NEW%\.venv" >nul 2>&1
if errorlevel 1 (
  echo [WARN] venv refresh failed - continuing with the existing scripts.
  echo venv refresh FAILED >> "%LOG%"
) else (
  echo [2/4] .venv scripts refreshed
  echo venv refresh ok >> "%LOG%"
)

for /f "delims=" %%i in ('%NEW%\.venv\Scripts\python.exe -c "import site; print(site.getsitepackages()[0])"') do set "SP=%%i"
if not defined SP (
  echo [FAIL] Could not locate site-packages of the venv.
  echo no site-packages >> "%LOG%"
  set "RC=1" & goto fin
)
> "%SP%\lmem-src.pth" echo %NEW%\src
echo [3/4] Source path re-injected: %NEW%\src

"%NEW%\.venv\Scripts\python.exe" -c "import lmem; print('[4/4] import lmem OK -> ' + lmem.__file__)"
if errorlevel 1 (
  echo [FAIL] import lmem failed - check the error above.
  echo import failed >> "%LOG%"
  set "RC=1" & goto fin
)
echo.
echo [OK] All done. Reopen your editor at %NEW%
echo all ok >> "%LOG%"
set "RC=0"

:fin
if not "%LMEM_RENAME_NOPAUSE%"=="1" pause
exit /b %RC%
