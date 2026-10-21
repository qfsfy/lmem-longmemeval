set PYTHONIOENCODING=utf-8
@echo off
chcp 65001 >nul
title LMem 长交互式AI记忆系统
cd /d %~dp0

REM ===== 首次运行自动安装依赖（默认含 GPU 嵌入栈 Qwen3-Embedding-4B）=====
if not exist .venv\Scripts\python.exe (
  echo [首次运行] 正在自动安装依赖，约 5-15 分钟（含 4.9GB 嵌入模型下载），请勿关闭窗口...
  call scripts\install.bat --with-web --with-agent
  if errorlevel 1 (
    echo ❌ 安装失败，请截图错误信息寻求帮助。
    pause
    exit /b 1
  )
)

REM ===== 嵌入档位：GPU 服务在线用 qwen4b；未启动则本会话降级 small 并告知 =====
set EMB=qwen4b
curl -s -m 2 http://127.0.0.1:8322/health | findstr /C:"ok" >nul 2>&1
if errorlevel 1 (
  set EMB=small
  echo [提示] GPU 嵌入服务未启动，本会话使用 bge-small（CPU）。
  echo        启用 Qwen3-Embedding-4B：另开窗口运行 scripts\start_embed_server.bat 后重启本程序。
)

echo.
echo ============================================
echo   LMem 记忆系统启动中（嵌入档位：%EMB%）...
echo   浏览器将自动打开 http://127.0.0.1:7860
echo   AGENT 接入页可一键接入 Claude / Cursor
echo   关闭本窗口即退出系统
echo ============================================
echo.
.venv\Scripts\python.exe -m lmem.cli --llm mock --embed %EMB% serve --port 7860 --api
pause
