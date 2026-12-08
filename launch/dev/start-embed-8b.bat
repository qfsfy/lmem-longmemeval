@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
REM Local GPU embed server: Qwen3-Embedding-8B (GGUF Q4_K_M, ~4.5GB weights)
REM Tight 6GB VRAM load: -c 4096 + q8_0 KV + FlashAttention; use with --embed qwen8b (port 8323)
if not defined LMEM_ASSET_ROOT for %%I in ("%~dp0..\..") do set "LMEM_ASSET_ROOT=%%~fI"
set "SERVER=%LMEM_ASSET_ROOT%\.tools\llama.cpp\llama-server.exe"
set "MODEL=%LMEM_ASSET_ROOT%\.models\qwen3-embedding-8b-q4km.gguf"
if not exist "%SERVER%" (
  >&2 echo [LMem] Missing llama.cpp executable: "%SERVER%"
  >&2 echo [LMem] 可运行 launch\windows\setup.bat --with-gpu-embed 安装服务，或参阅 docs\安装部署.md。
  exit /b 1
)
if not exist "%MODEL%" (
  >&2 echo [LMem] Missing model: "%MODEL%"
  >&2 echo [LMem] 8B 模型需单独准备，安装路径见 docs\安装部署.md。
  exit /b 1
)
"%SERVER%" ^
  -m "%MODEL%" ^
  --embedding --pooling last ^
  -ngl 99 -c 4096 -ub 2048 -fa on -ctk q8_0 -ctv q8_0 ^
  --host 127.0.0.1 --port 8323 ^
  --threads 6 ^
  --alias qwen3-embedding-8b %*
exit /b %errorlevel%
