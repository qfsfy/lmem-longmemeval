@echo off
chcp 65001 >nul
title LMem 长交互式AI记忆系统
cd /d %~dp0

REM ===== 首次运行自动安装依赖 =====
if not exist .venv\Scripts\python.exe (
  echo [首次运行] 正在自动安装依赖，约 2-5 分钟，请勿关闭窗口...
  call scripts\install.bat --with-web --with-agent
  if errorlevel 1 (
    echo ❌ 安装失败，请截图错误信息寻求帮助。
    pause
    exit /b 1
  )
)

REM ===== 启动（自动开浏览器）：Web GUI + REST AGENT 端点 =====
echo.
echo ============================================
echo   LMem 记忆系统启动中...
echo   浏览器将自动打开 http://127.0.0.1:7860
echo   AGENT 接入页可一键接入 Claude / Cursor
echo   关闭本窗口即退出系统
echo ============================================
echo.
.venv\Scripts\python.exe -m lmem.cli --llm mock serve --port 7860 --api
pause
