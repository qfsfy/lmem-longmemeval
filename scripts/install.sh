#!/usr/bin/env bash
# LMem 一键安装（Linux/macOS）
# 用法: ./scripts/install.sh [--with-web] [--with-agent] [--data] [--no-gpu-embed]
#   --no-gpu-embed  跳过 GPU 嵌入栈（默认下载 llama.cpp + Qwen3-Embedding-4B，约 4.9GB；
#                   是否使用由运行时 --embed 决定，开销大小交给用户）
set -e
cd "$(dirname "$0")/.."
EXTRA=""; DOWNLOAD_DATA=""; GPU_EMBED=1
for a in "$@"; do
  case "$a" in
    --with-web)   EXTRA="$EXTRA -r requirements-web.txt";;
    --with-agent) EXTRA="$EXTRA -r requirements-agent.txt";;
    --data)       DOWNLOAD_DATA=1;;
    --no-gpu-embed) GPU_EMBED=0;;
  esac
done

echo "[1/5] 创建虚拟环境 .venv ..."
[ -d .venv ] || python3 -m venv .venv

echo "[2/5] 安装依赖 ..."
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements.txt ${EXTRA}

echo "[3/5] 注入源码路径 ..."
SP=$(.venv/bin/python -c "import site; print(site.getsitepackages()[0])")
echo "$(pwd)/src" > "$SP/lmem-src.pth"

if [ "$GPU_EMBED" = "1" ]; then
  echo "[4/5] 下载 GPU 嵌入栈（默认档位 qwen4b，约 4.9GB）..."
  if [ ! -f .tools/llama.cpp/llama-server ]; then
    mkdir -p .tools
    echo "  （Linux 需自编译 llama.cpp：git clone https://github.com/ggml-org/llama.cpp && cmake -B build -DGGML_CUDA=ON && cmake --build build -j，产物放 .tools/llama.cpp/）"
  else
    echo "  llama.cpp 已存在，跳过"
  fi
  if [ ! -f .models/qwen3-embedding-4b-q8_0.gguf ]; then
    mkdir -p .models
    curl -L --retry 5 --retry-all-errors -o .models/qwen3-embedding-4b-q8_0.gguf.tmp \
      "https://hf-mirror.com/Qwen/Qwen3-Embedding-4B-GGUF/resolve/main/Qwen3-Embedding-4B-Q8_0.gguf"
    [ "$(head -c 4 .models/qwen3-embedding-4b-q8_0.gguf.tmp)" = "GGUF" ] || { echo "GGUF 校验失败"; rm -f .models/*.tmp; exit 1; }
    mv .models/qwen3-embedding-4b-q8_0.gguf.tmp .models/qwen3-embedding-4b-q8_0.gguf
  else
    echo "  Qwen3-Embedding-4B 已存在，跳过"
  fi
  echo "  启用：scripts/start_embed_server.sh 需自建（参考 start_embed_server.bat 参数）"
  echo "  开销过大：运行时 --embed small（bge-small CPU）"
else
  echo "[4/5] 跳过 GPU 嵌入栈 —— 运行时请用 --embed small 或 --embed auto"
fi

if [ -n "$DOWNLOAD_DATA" ]; then
  echo "[5/5] 下载 LongMemEval Oracle 数据集 ..."
  mkdir -p data/longmemeval
  curl -L -o data/longmemeval/longmemeval_oracle.json "https://hf-mirror.com/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json"
else
  echo "[5/5] 跳过数据集（--data 可启用）"
fi
echo "✅ 安装完成：./run.sh --help（详见 docs/命令手册.md）"
