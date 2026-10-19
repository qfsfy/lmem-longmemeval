@echo off
REM 本地 GPU 8B 嵌入服务：Qwen3-Embedding-8B（GGUF Q4_K_M，约 4.5GB 权重）
REM 6GB 显存紧装载：-c 4096 + q8_0 KV + FlashAttention；配合 --embed qwen8b（端口 8323）
cd /d %~dp0..
.tools\llama.cpp\llama-server.exe ^
  -m .models\qwen3-embedding-8b-q4km.gguf ^
  --embedding --pooling last ^
  -ngl 99 -c 4096 -ub 2048 -fa on -ctk q8_0 -ctv q8_0 ^
  --host 127.0.0.1 --port 8323 ^
  --threads 6 ^
  --alias qwen3-embedding-8b
