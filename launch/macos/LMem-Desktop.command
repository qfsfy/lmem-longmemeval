#!/bin/bash
set -euo pipefail
# Finder opens this script in Terminal. Keep a failed launch visible until Return.
trap 'if [[ $? -ne 0 && -t 0 ]]; then read -r -p "启动失败。按回车键关闭窗口。" || :; fi' EXIT

root=$(CDPATH= cd -- "$(dirname "$0")/../.." && pwd -P)
launch_dir=launch/macos
if [[ ! -r $root/scripts/bootstrap_unix.sh ]]; then
  echo '缺少 scripts/bootstrap_unix.sh。请将整个 ZIP 完整解压到可写目录，再从解压后的目录启动。' >&2
  exit 1
fi
source "$root/scripts/bootstrap_unix.sh"
( run_lmem desktop ${1+"$@"} )
