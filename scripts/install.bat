@echo off
REM LMem 一键安装（Windows）：创建 venv -> 装依赖 -> 注入 src 路径 -> 可选下载数据
REM 用法: scripts\install.bat [--with-web] [--with-agent] [--data]
setlocal
cd /d %~dp0..

set EXTRA=""
:loop
if "%1"=="" goto run
if /I "%1"=="--with-web" set EXTRA=%EXTRA% -r requirements-web.txt
if /I "%1"=="--with-agent" set EXTRA=%EXTRA% -r requirements-agent.txt
if /I "%1"=="--data" set DOWNLOAD_DATA=1
shift
goto loop
:run

if not exist .venv (
  echo [1/4] 创建虚拟环境 .venv ...
  python -m venv .venv || goto :err
) else (
  echo [1/4] .venv 已存在，跳过创建
)

echo [2/4] 安装依赖（阿里云镜像）...
.venv\Scripts\python.exe -m pip install -q --upgrade pip || goto :err
.venv\Scripts\python.exe -m pip install -q -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/ || .venv\Scripts\python.exe -m pip install -q -r requirements.txt || goto :err
if not %EXTRA%=="" .venv\Scripts\python.exe -m pip install -q %EXTRA% -i https://mirrors.aliyun.com/pypi/simple/

echo [3/4] 注入源码路径（等效可编辑安装，规避中文路径构建问题）...
for /f "delims=" %%i in ('.venv\Scripts\python.exe -c "import site; print(site.getsitepackages()[0])"') do set SP=%%i
echo %~dp0..\src> "%SP%\lmem-src.pth"

if defined DOWNLOAD_DATA (
  echo [4/4] 下载 LongMemEval Oracle 数据集（15MB，hf-mirror）...
  if not exist data\longmemeval mkdir data\longmemeval
  curl -L -o data\longmemeval\longmemeval_oracle.json "https://hf-mirror.com/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json"
) else (
  echo [4/4] 跳过数据集下载（评测时可用 --data 重跑本脚本，或见 README）
)

echo.
echo ✅ 安装完成。快速开始：
echo    run.bat demo                     无 API 离线演示
echo    run.bat serve --llm openai       Web GUI（OpenAI 兼容协议）
echo    run.bat serve --llm anthropic    Web GUI（Anthropic 协议）
goto :eof
:err
echo ❌ 安装失败，请检查上方错误信息。
exit /b 1
