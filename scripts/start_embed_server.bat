@echo off
REM Local GPU embed server: Qwen3-Embedding-4B (GGUF Q8_0), OpenAI-compatible /v1/embeddings
REM Use with EMBED_BACKEND=llamacpp (query-side instruction prefix is built in)
cd /d "%~dp0.." || exit /b 1
.tools\llama.cpp\llama-server.exe ^
  -m .models\qwen3-embedding-4b-q8_0.gguf ^
  --embedding --pooling last ^
  -ngl 99 -c 8192 -ub 8192 ^
  --host 127.0.0.1 --port 8322 ^
  --threads 6 ^
  --alias qwen3-embedding-4b
