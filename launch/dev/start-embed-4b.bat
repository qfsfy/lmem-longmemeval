@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
REM Local GPU embed server: Qwen3-Embedding-4B (GGUF Q8_0), OpenAI-compatible /v1/embeddings
REM Use with EMBED_BACKEND=llamacpp (query-side instruction prefix is built in)
if not defined LMEM_ASSET_ROOT for %%I in ("%~dp0..\..") do set "LMEM_ASSET_ROOT=%%~fI"
set "SERVER=%LMEM_ASSET_ROOT%\.tools\llama.cpp\llama-server.exe"
set "MODEL=%LMEM_ASSET_ROOT%\.models\qwen3-embedding-4b-q8_0.gguf"
if not exist "%SERVER%" (
  >&2 echo [LMem] Missing llama.cpp executable: "%SERVER%"
  >&2 echo [LMem] 可运行 launch\windows\setup.bat --with-gpu-embed 安装服务，或参阅 docs\安装部署.md。
  exit /b 1
)
if not exist "%MODEL%" (
  >&2 echo [LMem] Missing model: "%MODEL%"
  >&2 echo [LMem] 运行 launch\windows\setup.bat --with-gpu-embed 安装 4B 模型和服务。
  exit /b 1
)
"%SERVER%" ^
  -m "%MODEL%" ^
  --embedding --pooling last ^
  -ngl 99 -c 8192 -ub 8192 ^
  --host 127.0.0.1 --port 8322 ^
  --threads 6 ^
  --alias qwen3-embedding-4b %*
exit /b %errorlevel%
