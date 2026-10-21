@echo off
REM LMem 一键安装（Windows）
REM 用法: scripts\install.bat [--with-web] [--with-agent] [--data] [--no-gpu-embed]
REM   --with-web     Web GUI + REST 端点依赖
REM   --with-agent   MCP（电脑 AGENT 接入）依赖
REM   --data         下载 LongMemEval Oracle 数据集（15MB）
REM   --no-gpu-embed 跳过 GPU 嵌入栈（llama.cpp + Qwen3-Embedding-4B 约 4.9GB；
REM                  默认下载——是否使用由运行时 --embed 决定，开销大小交给你）
setlocal
set PYTHONIOENCODING=utf-8 enabledelayedexpansion
cd /d %~dp0..

set EXTRA=
set DOWNLOAD_DATA=
set GPU_EMBED=1
:loop
if "%1"=="" goto run
if /I "%1"=="--with-web" set EXTRA=%EXTRA% -r requirements-web.txt
if /I "%1"=="--with-agent" set EXTRA=%EXTRA% -r requirements-agent.txt
if /I "%1"=="--data" set DOWNLOAD_DATA=1
if /I "%1"=="--no-gpu-embed" set GPU_EMBED=0
shift
goto loop
:run

if not exist .venv (
  echo [1/5] 创建虚拟环境 .venv ...
  python -m venv .venv || goto :err
) else (
  echo [1/5] .venv 已存在，跳过创建
)

echo [2/5] 安装依赖（阿里云镜像，失败回退官方源）...
.venv\Scripts\python.exe -m pip install -q --upgrade pip || goto :err
.venv\Scripts\python.exe -m pip install -q -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/ || .venv\Scripts\python.exe -m pip install -q -r requirements.txt || goto :err
if not "%EXTRA%"=="" .venv\Scripts\python.exe -m pip install -q %EXTRA% -i https://mirrors.aliyun.com/pypi/simple/

echo [3/5] 注入源码路径（等效可编辑安装）...
for /f "delims=" %%i in ('.venv\Scripts\python.exe -c "import site; print(site.getsitepackages()[0])"') do set SP=%%i
echo %~dp0..\src> "%SP%\lmem-src.pth"

if "%GPU_EMBED%"=="1" (
  echo [4/5] 下载 GPU 嵌入栈（默认档位 qwen4b：llama.cpp CUDA + Qwen3-Embedding-4B，约 4.9GB）...
  if not exist .tools\llama.cpp\llama-server.exe (
    if not exist .tools mkdir .tools
    curl -L --retry 5 --retry-all-errors -o .tools\llama.zip https://github.com/ggml-org/llama.cpp/releases/download/b11609/llama-b11609-bin-win-cuda-13.4-x64.zip || goto :embedfail
    curl -L --retry 5 --retry-all-errors -o .tools\cudart.zip https://github.com/ggml-org/llama.cpp/releases/download/b11609/cudart-llama-bin-win-cuda-13.4-x64.zip || goto :embedfail
    powershell -Command "Expand-Archive -Force .tools\llama.zip .tools\llama.cpp; Expand-Archive -Force .tools\cudart.zip .tools\llama.cpp" || goto :embedfail
    del .tools\llama.zip .tools\cudart.zip
  ) else (
    echo        llama.cpp 已存在，跳过
  )
  if not exist .models\qwen3-embedding-4b-q8_0.gguf (
    if not exist .models mkdir .models
    curl -L --retry 5 --retry-all-errors -o .models\qwen3-embedding-4b-q8_0.gguf.tmp https://hf-mirror.com/Qwen/Qwen3-Embedding-4B-GGUF/resolve/main/Qwen3-Embedding-4B-Q8_0.gguf || goto :embedfail
    powershell -Command "$h=[System.IO.File]::ReadAllBytes('.models\qwen3-embedding-4b-q8_0.gguf.tmp')[0..3]; if(-not([System.Text.Encoding]::ASCII.GetString($h) -eq 'GGUF')){exit 1}" || goto :embedfail
    move /y .models\qwen3-embedding-4b-q8_0.gguf.tmp .models\qwen3-embedding-4b-q8_0.gguf >nul
  ) else (
    echo        Qwen3-Embedding-4B 已存在，跳过
  )
  echo        完成。启用：scripts\start_embed_server.bat（运行期常驻，显存约 5GB）
  echo        若认为开销过大：运行时加 --embed small（bge-small CPU），安装物保留不影响。
) else (
  echo [4/5] 跳过 GPU 嵌入栈（--no-gpu-embed）——运行时请用 --embed small 或 --embed auto
)

:datasection
if defined DOWNLOAD_DATA (
  echo [5/5] 下载 LongMemEval Oracle 数据集（15MB）...
  if not exist data\longmemeval mkdir data\longmemeval
  curl -L -o data\longmemeval\longmemeval_oracle.json https://hf-mirror.com/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json
) else (
  echo [5/5] 跳过数据集（--data 可启用）
)

echo.
echo ✅ 安装完成。快速开始（详见 docs\命令手册.md）：
echo    启动记忆系统.bat                  双击启动 Web GUI（--llm mock --embed qwen4b）
echo    run.bat demo                      无 API 离线演示
echo    run.bat serve --llm openai        Web GUI + REST（OpenAI 兼容协议）
goto :eof
:embedfail
echo ⚠️ GPU 嵌入栈下载失败（网络）。可稍后重跑本脚本，或运行时用 --embed small / --embed auto。
goto :datasection
:err
echo ❌ 安装失败，请检查上方错误信息。
exit /b 1
