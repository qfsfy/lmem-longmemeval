@echo off
REM Local eval backend: Qwen3-4B-Instruct-2507 Q4_K_M, full GPU offload (Vulkan)
REM Needs 6GB+ VRAM; if short, lower -ngl 99 to 32 for partial offload
cd /d "%~dp0.." || exit /b 1
.tools\llama.cpp\llama-server.exe ^
  -m .models\qwen3-4b-instruct-2507-q4km.gguf ^
  -ngl 99 -c 24576 -fa on -ctk q8_0 -ctv q8_0 ^
  --host 127.0.0.1 --port 8321 ^
  --threads 6 ^
  --alias qwen3-4b-instruct-2507
