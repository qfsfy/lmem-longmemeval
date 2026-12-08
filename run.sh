#!/usr/bin/env bash
set -euo pipefail

root=$(CDPATH= cd -- "$(dirname "$0")" && pwd -P)
if [[ ! -r $root/scripts/bootstrap_unix.sh ]]; then
  echo '缺少 scripts/bootstrap_unix.sh。请将整个 ZIP 完整解压到可写目录，再从解压后的目录启动。' >&2
  exit 1
fi
source "$root/scripts/bootstrap_unix.sh"
check_checkout writable
select_environment
ensure_interpreter
# macOS Bash 3.2 treats empty arrays as unset under nounset.
exec "$env_python" -I -X utf8 "$root/scripts/launch.py" "$mode" ${1+"$@"}
