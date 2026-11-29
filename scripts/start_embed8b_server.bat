@echo off
REM Local GPU embed server: Qwen3-Embedding-8B (GGUF Q4_K_M, ~4.5GB weights)
REM Tight 6GB VRAM load: -c 4096 + q8_0 KV + FlashAttention; use with --embed qwen8b (port 8323)
cd /d "%~dp0.." || exit /b 1
.tools\llama.cpp\llama-server.exe ^
  -m .models\qwen3-embedding-8b-q4km.gguf ^
  --embedding --pooling last ^
  -ngl 99 -c 4096 -ub 2048 -fa on -ctk q8_0 -ctv q8_0 ^
  --host 127.0.0.1 --port 8323 ^
  --threads 6 ^
  --alias qwen3-embedding-8b
