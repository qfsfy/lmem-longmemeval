#!/usr/bin/env bash
set -eo pipefail
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd -P)
extras=()
download_data=false
gpu_embed=false
select_dev=false
operation=install
for arg do
  case "$arg" in
    --with-web) extras+=(ui api) ;;
    --with-agent) extras+=(mcp) ;;
    --with-desktop) extras+=(desktop) ;;
    --with-embeddings) extras+=(embeddings) ;;
    --dev) LMEM_LAUNCH_MODE=dev; select_dev=true; extras+=(dev) ;;
    --user|--status|--doctor|--prepare-cli)
      if [[ $# != 1 ]]; then
        echo "$arg 需要单独使用。" >&2
        exit 2
      fi
      operation=$arg ;;
    --data) download_data=true ;;
    --with-gpu-embed) gpu_embed=true ;;
    --no-gpu-embed) gpu_embed=false ;;
    --help)
      if [[ $# != 1 ]]; then echo '--help 需要单独使用。' >&2; exit 2; fi
      echo 'Usage: bash scripts/install.sh [--with-web] [--with-agent] [--with-desktop]'
      echo '       [--with-embeddings] [--dev] [--data] [--with-gpu-embed] [--no-gpu-embed]'
      echo '       --status / --doctor   只读环境诊断'
      echo '       --user               将本目录切回用户模式并保留开发环境'
      echo 'Dependencies come from pyproject.toml. GPU downloads are off by default.'
      exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

if [[ ! -r $root/scripts/bootstrap_unix.sh ]]; then
  echo '缺少 scripts/bootstrap_unix.sh。请将整个 ZIP 完整解压到可写目录，再从解压后的目录启动。' >&2
  exit 1
fi
source "$root/scripts/bootstrap_unix.sh"
if [[ $operation == --status || $operation == --doctor ]]; then
  check_checkout readonly
  select_environment
  show_status
  exit
fi
check_checkout writable
if [[ $operation == --user ]]; then
  if [[ -L $root/.venv ]]; then
    echo '开发环境是符号链接，请在其对应的开发目录切换模式。' >&2
    exit 1
  fi
  rm -f "$root/.venv/.lmem-dev"
  echo '当前目录默认模式已切回 user，已有 .venv 保留。'
  if [[ -n ${LMEM_LAUNCH_MODE:-} ]]; then
    echo '本终端设置了 LMEM_LAUNCH_MODE，该变量仍优先。使用 unset LMEM_LAUNCH_MODE 可恢复目录默认模式。'
  fi
  exit 0
fi
select_environment
ensure_interpreter
[[ $operation != --prepare-cli ]] || exit 0
"$env_python" -I -X utf8 "$root/scripts/bootstrap_env.py" "$mode" ${extras[@]+"${extras[@]}"}

cd "$root"
if "$gpu_embed"; then
  echo 'Downloading the explicitly selected 4B GPU model, approximately 4.9GB ...'
  mkdir -p .models
  if [[ ! -f .models/qwen3-embedding-4b-q8_0.gguf ]]; then
    curl -fL --retry 5 --retry-all-errors -o .models/qwen3-embedding-4b-q8_0.gguf.tmp \
      'https://hf-mirror.com/Qwen/Qwen3-Embedding-4B-GGUF/resolve/main/Qwen3-Embedding-4B-Q8_0.gguf'
    "$env_python" -I -c "from pathlib import Path; p=Path('.models/qwen3-embedding-4b-q8_0.gguf.tmp'); f=p.open('rb'); magic=f.read(4); f.close(); assert magic == b'GGUF', 'Invalid GGUF download'; p.replace(p.with_suffix(''))"
  fi
  echo 'Install a llama.cpp build for your platform separately; see docs/使用说明书.md.'
  echo 'This script does not install a Linux/macOS GPU server.'
fi
if "$download_data"; then
  mkdir -p data/longmemeval
  curl -fL --retry 3 -o data/longmemeval/longmemeval_oracle.json.tmp \
    'https://hf-mirror.com/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json'
  "$env_python" -I -c "import json; from pathlib import Path; p=Path('data/longmemeval/longmemeval_oracle.json.tmp'); data=json.loads(p.read_text(encoding='utf-8')); assert isinstance(data, list) and data, 'Invalid Oracle data'; p.replace(p.with_suffix(''))"
fi
if "$select_dev"; then
  touch "$env_dir/.lmem-dev"
fi
echo "Installed the $mode environment at $env_dir."
echo 'Offline demo: bash run.sh --llm mock --embed none demo'
echo 'Defaults: offline mock LLM and keyword retrieval; no model service required.'
echo 'CPU embeddings: install --with-embeddings and choose --embed small.'
