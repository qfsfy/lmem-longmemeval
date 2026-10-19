@echo off
REM 本地 GPU 嵌入服务：Qwen3-Embedding-4B（GGUF Q8_0），OpenAI 兼容 /v1/embeddings
REM 配合 EMBED_BACKEND=llamacpp 使用（查询侧已内置指令前缀）
cd /d %~dp0..
.tools\llama.cpp\llama-server.exe ^
  -m .models\qwen3-embedding-4b-q8_0.gguf ^
  --embedding --pooling last ^
  -ngl 99 -c 8192 -ub 8192 ^
  --host 127.0.0.1 --port 8322 ^
  --threads 6 ^
  --alias qwen3-embedding-4b
