@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
REM Local eval backend: Qwen3-4B-Instruct-2507 Q4_K_M, full GPU offload (Vulkan)
REM Needs 6GB+ VRAM; if short, lower -ngl 99 to 32 for partial offload
if not defined LMEM_ASSET_ROOT for %%I in ("%~dp0..\..") do set "LMEM_ASSET_ROOT=%%~fI"
set "SERVER=%LMEM_ASSET_ROOT%\.tools\llama.cpp\llama-server.exe"
set "MODEL=%LMEM_ASSET_ROOT%\.models\qwen3-4b-instruct-2507-q4km.gguf"
if not exist "%SERVER%" (
  >&2 echo [LMem] Missing llama.cpp executable: "%SERVER%"
  >&2 echo [LMem] 可运行 launch\windows\setup.bat --with-gpu-embed 安装服务，或参阅 docs\安装部署.md。
  exit /b 1
)
if not exist "%MODEL%" (
  >&2 echo [LMem] Missing model: "%MODEL%"
  >&2 echo [LMem] 本地生成模型的安装路径见 docs\安装部署.md。
  exit /b 1
)
"%SERVER%" ^
  -m "%MODEL%" ^
  -ngl 99 -c 24576 -fa on -ctk q8_0 -ctv q8_0 ^
  --host 127.0.0.1 --port 8321 ^
  --threads 6 ^
  --alias qwen3-4b-instruct-2507 %*
exit /b %errorlevel%
