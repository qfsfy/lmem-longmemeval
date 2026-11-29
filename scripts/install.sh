#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
extras=()
download_data=false
gpu_embed=false
for arg in "$@"; do
  case "$arg" in
    --with-web) extras+=(ui api) ;;
    --with-agent) extras+=(mcp) ;;
    --with-desktop) extras+=(desktop) ;;
    --with-embeddings) extras+=(embeddings) ;;
    --dev) extras+=(dev) ;;
    --data) download_data=true ;;
    --with-gpu-embed) gpu_embed=true ;;
    --no-gpu-embed) gpu_embed=false ;;
    --help)
      echo 'Usage: bash scripts/install.sh [--with-web] [--with-agent] [--with-desktop]'
      echo '       [--with-embeddings] [--dev] [--data] [--with-gpu-embed] [--no-gpu-embed]'
      echo 'Dependencies come from pyproject.toml. GPU downloads are off by default.'
      exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

echo '[1/3] Creating .venv if needed ...'
[[ -x .venv/bin/python ]] || python3 -m venv .venv
.venv/bin/python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 'Python 3.11 or later is required')"
target='.'
if ((${#extras[@]})); then
  extra_list=$(IFS=,; echo "${extras[*]}")
  target=".[$extra_list]"
fi
echo "[2/3] Installing $target from pyproject.toml ..."
.venv/bin/python -m pip install --upgrade 'pip>=26.2'
.venv/bin/python -m pip install -e "$target"

if "$gpu_embed"; then
  echo 'Downloading the explicitly selected 4B GPU model, approximately 4.9GB ...'
  mkdir -p .models
  if [[ ! -f .models/qwen3-embedding-4b-q8_0.gguf ]]; then
    curl -fL --retry 5 --retry-all-errors -o .models/qwen3-embedding-4b-q8_0.gguf.tmp \
      'https://hf-mirror.com/Qwen/Qwen3-Embedding-4B-GGUF/resolve/main/Qwen3-Embedding-4B-Q8_0.gguf'
    .venv/bin/python -c "from pathlib import Path; p=Path('.models/qwen3-embedding-4b-q8_0.gguf.tmp'); f=p.open('rb'); magic=f.read(4); f.close(); assert magic == b'GGUF', 'Invalid GGUF download'; p.replace(p.with_suffix(''))"
  fi
  echo 'Install a llama.cpp build for your platform separately; see docs/使用说明书.md.'
  echo 'This script does not install a Linux/macOS GPU server.'
fi
if "$download_data"; then
  mkdir -p data/longmemeval
  curl -fL --retry 3 -o data/longmemeval/longmemeval_oracle.json.tmp \
    'https://hf-mirror.com/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json'
  .venv/bin/python -c "import json; from pathlib import Path; p=Path('data/longmemeval/longmemeval_oracle.json.tmp'); data=json.loads(p.read_text(encoding='utf-8')); assert isinstance(data, list) and data, 'Invalid Oracle data'; p.replace(p.with_suffix(''))"
fi
echo '[3/3] Installation complete.'
echo 'Offline demo: bash run.sh --llm mock --embed none demo'
echo 'Defaults: offline mock LLM and keyword retrieval; no model service required.'
echo 'CPU embeddings: install --with-embeddings and choose --embed small.'
