#!/usr/bin/env bash
# LMem 一键安装（Linux/macOS）：./scripts/install.sh [--with-web] [--with-agent] [--data]
set -e
cd "$(dirname "$0")/.."
EXTRA=""
DOWNLOAD_DATA=""
for a in "$@"; do
  case "$a" in
    --with-web)   EXTRA="$EXTRA -r requirements-web.txt";;
    --with-agent) EXTRA="$EXTRA -r requirements-agent.txt";;
    --data)       DOWNLOAD_DATA=1;;
  esac
done
echo "[1/4] 创建虚拟环境 .venv ..."
[ -d .venv ] || python3 -m venv .venv
echo "[2/4] 安装依赖 ..."
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements.txt ${EXTRA}
echo "[3/4] 注入源码路径 ..."
SP=$(.venv/bin/python -c "import site; print(site.getsitepackages()[0])")
echo "$(pwd)/src" > "$SP/lmem-src.pth"
if [ -n "$DOWNLOAD_DATA" ]; then
  echo "[4/4] 下载 LongMemEval Oracle 数据集 ..."
  mkdir -p data/longmemeval
  curl -L -o data/longmemeval/longmemeval_oracle.json "https://hf-mirror.com/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json"
else
  echo "[4/4] 跳过数据集（--data 可启用）"
fi
echo "✅ 安装完成：source .venv/bin/activate && python -m lmem.cli --help"
