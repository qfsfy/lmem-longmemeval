@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
title LMem 桌面版（Windows 原生）
cd /d %~dp0
if not exist .venv\Scripts\python.exe (
  echo [首次运行] 正在自动安装依赖...
  call scripts\install.bat
)
.venv\Scripts\python.exe -m lmem.nativeui
