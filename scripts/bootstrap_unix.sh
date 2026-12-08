# Shared by the Bash launch and setup entry points. The caller sets root and launch_dir.
# venv runs ensurepip in a child process that cannot inherit the parent's -X flag.
export PYTHONUTF8=1

check_checkout() {
  local name probe
  for name in pyproject.toml scripts/bootstrap_env.py scripts/launch.py scripts/launch_status.py; do
    if [[ ! -f $root/$name || ! -r $root/$name ]]; then
      echo "缺少可读的 ${name}。请将整个 ZIP 完整解压到可写目录，再从解压后的目录启动。" >&2
      return 1
    fi
  done
  if [[ $1 == writable ]]; then
    if ! probe=$(mktemp "$root/.lmem-write.XXXXXX" 2>/dev/null); then
      echo '项目目录无法写入。请将整个 ZIP 完整解压到可写目录，再从解压后的目录启动。' >&2
      return 1
    fi
    rm -f "$probe"
  fi
}

select_environment() {
  mode=${LMEM_LAUNCH_MODE-}
  mode_source=LMEM_LAUNCH_MODE
  if [[ -z $mode ]]; then
    if [[ -f $root/.venv/.lmem-dev ]]; then
      mode=dev
      mode_source=.venv/.lmem-dev
    else
      mode=user
      mode_source=默认
    fi
  fi
  case "$mode" in
    user) env_dir="$root/.lmem-runtime" ;;
    dev) env_dir="$root/.venv" ;;
    *) echo "LMEM_LAUNCH_MODE must be user or dev (got '$mode')." >&2; return 2 ;;
  esac
  env_python="$env_dir/bin/python"
}

find_python() {
  local candidate resolved code
  local candidates=("$env_python" "${LMEM_BOOTSTRAP_PYTHON:-}" python3 python3.12 python3.11 python3.13 python3.14 python)
  # Diagnosis needs only the standard library. Creation additionally needs venv.
  code='import sys; assert sys.version_info >= (3,11); print(sys.executable)'
  if [[ $1 == base ]]; then
    code='import ensurepip, sys, venv; assert sys.version_info >= (3,11); print(sys._base_executable)'
  else
    candidates+=("$root/.venv/bin/python" "$root/.lmem-runtime/bin/python" "$root"/.tools/posix/python/*/bin/python3)
  fi
  for candidate in "${candidates[@]}"; do
    [[ -n $candidate ]] || continue
    resolved=$(command -v "$candidate") || continue
    # The Apple shim may open the Xcode installation dialog on a clean Mac.
    if [[ $OSTYPE == darwin* && $resolved == /usr/bin/python3 ]] && ! /usr/bin/xcode-select -p >/dev/null 2>&1; then
      continue
    fi
    if "$resolved" -I -B -X utf8 -c "$code" 2>/dev/null; then return 0; fi
  done
  return 1
}

show_agents_without_python() {
  echo 'Agent MCP'
  if ! command -v perl >/dev/null || ! perl -MJSON::PP -e 1 2>/dev/null; then
    echo '  未找到可用的 JSON 解析器，Agent 配置未核实。环境就绪后请再运行 --status。'
    return
  fi
  perl - "$env_python" <<'PERL'
use strict;
use utf8;
use Encode qw(decode_utf8 encode_utf8 FB_CROAK);
use File::Spec;
use JSON::PP;
binmode STDOUT, ':encoding(UTF-8)';
my ($target) = @ARGV;
my $home = $ENV{HOME};
my $count = 0;

sub registered_command {
    my ($agent, $path) = @_;
    open my $fh, '<:raw', $path or die;
    local $/;
    my $text = decode_utf8(<$fh>, FB_CROAK);
    $text =~ s/^\x{FEFF}//;
    if ($agent eq 'codex') {
        # Read the flat section emitted by connect. Other TOML shapes are unknown.
        die if $text =~ /"""|'''/;
        my ($inside, $found);
        for (split /\r?\n/, $text) {
            if (/^\s*\[/) {
                $inside = /^\s*\[\s*(?:mcp_servers|mcpServers)\s*\.\s*(?:lmem-memory|"lmem-memory"|'lmem-memory')\s*\]\s*(?:#.*)?$/;
                $found ||= $inside;
            } elsif ($inside && /^\s*command\s*=/) {
                return $1 if /^\s*command\s*=\s*'([^']*)'\s*(?:#.*)?$/;
                return JSON::PP->new->decode($1) if /^\s*command\s*=\s*("(?:\\.|[^"\\])*")\s*(?:#.*)?$/;
                die;
            }
        }
        die if !$found && $text =~ /lmem-memory/;
        return $found ? '' : undef;
    }
    my $data = JSON::PP->new->relaxed($path =~ /\.jsonc$/ ? 1 : 0)->decode($text);
    my $servers = $agent eq 'opencode' ? $data->{mcp} : $agent eq 'zcode' ? $data->{mcp}{servers} : $data->{mcpServers};
    return undef unless exists $servers->{'lmem-memory'};
    my $cmd = $servers->{'lmem-memory'}{command};
    return ref($cmd) eq 'ARRAY' ? $cmd->[0] // '' : $cmd // '';
}

sub check_agent {
    my ($agent, @candidates) = @_;
    my %seen;
    for my $path (@candidates) {
        next if $seen{$path}++ || !-f $path;
        my $cmd = eval { registered_command($agent, $path) };
        if ($@) { print "  $agent 配置无法读取或解析，未核实\n"; ++$count; next; }
        next unless defined $cmd;
        ++$count;
        my $exe;
        if (!ref($cmd) && length($cmd) && $cmd !~ /\0/) {
            $cmd = encode_utf8($cmd);
            ($exe) = grep { -f $_ && -x $_ } ($cmd =~ m{/} ? ($cmd) : map { "$_/$cmd" } File::Spec->path);
        }
        if (!$exe) { print "  $agent 的 MCP 命令缺失或路径已失效。请重新运行 connect $agent\n"; }
        elsif (File::Spec->rel2abs($exe) ne $target) { print "  $agent 的 MCP 命令与当前环境不同。请重新运行 connect $agent\n"; }
        else { print "  $agent 配置指向目标路径，解释器版本未核实\n"; }
    }
}

# Keep candidates in sync with lmem.autoconfig.agent_config_candidates.
check_agent('claude-code', ($ENV{CLAUDE_CONFIG_DIR} || $home).'/.claude.json');
my $claude_desktop = $^O eq 'darwin' ? "$home/Library/Application Support" : ($ENV{XDG_CONFIG_HOME} || "$home/.config");
check_agent('claude-desktop', "$claude_desktop/Claude/claude_desktop_config.json",
    "$home/.config/Claude/claude_desktop_config.json", "$home/AppData/Roaming/Claude/claude_desktop_config.json");
check_agent('cursor', "$home/.cursor/mcp.json");
check_agent('trae', "$home/.trae/mcp.json", "$home/.trae-cn/mcp.json");
check_agent('codex', ($ENV{CODEX_HOME} || "$home/.codex").'/config.toml');
my $xdg = $ENV{OPENCODE_CONFIG_DIR} || $ENV{XDG_CONFIG_HOME} || "$home/.config";
check_agent('opencode', map { ("$_/opencode.json", "$_/opencode.jsonc") } ("$xdg/opencode", "$home/.opencode"));
check_agent('zcode', "$home/.zcode/cli/config.json");
print "  未发现已登记的 LMem 连接\n" unless $count;
PERL
}

show_status() {
  local inspector legacy=否 data
  if inspector=$(find_python status); then
    "$inspector" -I -B -X utf8 "$root/scripts/launch_status.py" --root "$root"
    return
  fi
  if [[ $mode == user && -f $env_dir/.lmem-use-runs ]]; then legacy=是; fi
  if [[ -n ${LMEM_DATA_DIR:-} ]]; then
    data=$LMEM_DATA_DIR
  elif [[ $mode == dev || $legacy == 是 ]]; then
    data="$root/runs"
  elif [[ $OSTYPE == darwin* ]]; then
    data="$HOME/Library/Application Support/lmem"
  else
    data="${XDG_DATA_HOME:-$HOME/.local/share}/lmem"
  fi
  printf '模式: %s (%s)\n虚拟环境: %s (未就绪)\nPython: %s (未找到可运行的 Python 3.11+)\n' "$mode" "$mode_source" "$env_dir" "$env_python"
  printf '数据目录: %s\n.lmem-use-runs: %s\n' "$data" "$legacy"
  echo '依赖组 base / ui / api / mcp / desktop / embeddings / dev：目标解释器不可用。'
  show_agents_without_python
}

download_help() {
  echo '下载失败。请检查网络和 HTTPS_PROXY，或设置镜像 LMEM_UV_INSTALLER_URL、UV_INSTALLER_GITHUB_BASE_URL、UV_PYTHON_INSTALL_MIRROR。也可手动安装带 venv 的 Python 3.11+ 后重试。' >&2
}

install_managed_python() (
  # Pin the official installer, which also checks the platform binary's digest.
  # CPython 3.12 is the Unix managed release, matching the CI dependency baseline.
  set -e
  tools_dir="$root/.tools/posix"
  uv="$tools_dir/uv"
  if [[ ! -x $uv ]]; then
    mkdir -p "$tools_dir"
    scratch=$(mktemp -d "$tools_dir/install.XXXXXX")
    trap 'rm -rf "$scratch"' EXIT
    installer="$scratch/uv-installer.sh"
    url=${LMEM_UV_INSTALLER_URL:-https://github.com/astral-sh/uv/releases/download/0.12.15/uv-installer.sh}
    checksum=716a1d6844740756c68770fcec2f79c2013fb9b03869a113f61e15f6f482a6a1
    if command -v sha256sum >/dev/null; then
      hash_cmd=(sha256sum)
    elif command -v shasum >/dev/null; then
      hash_cmd=(shasum -a 256)
    else
      echo '缺少 SHA-256 校验工具。请安装 sha256sum 或 shasum 后重试，也可手动安装 Python 3.11+。' >&2
      exit 1
    fi
    if command -v curl >/dev/null; then
      curl --proto '=https' --proto-redir '=https' -fsSL --retry 2 -o "$installer" "$url" || { download_help; exit 1; }
    elif command -v wget >/dev/null; then
      wget --https-only --tries=3 -O "$installer" "$url" >&2 || { download_help; exit 1; }
    else
      echo 'Python bootstrap needs curl or wget to download the verified installer.' >&2
      exit 1
    fi
    actual=$("${hash_cmd[@]}" < "$installer")
    if [[ ${actual%% *} != "$checksum" ]]; then
      echo 'uv 安装脚本 SHA-256 校验失败。请核对镜像是否提供 uv 0.12.15 的原版安装脚本及代理设置，或手动安装 Python 3.11+。' >&2
      exit 1
    fi
    UV_UNMANAGED_INSTALL="$scratch" sh "$installer" >&2 || { download_help; exit 1; }
    mv -f "$scratch/uv" "$uv"
  fi
  export UV_PYTHON_INSTALL_DIR="$tools_dir/python"
  # A previous process may have installed CPython before venv creation failed.
  if "$uv" python find --no-project --managed-python --offline 3.12 2>/dev/null; then exit 0; fi
  "$uv" python install --no-bin 3.12 >&2 || { download_help; exit 1; }
  "$uv" python find --no-project --managed-python 3.12
)

venv_ready() {
  [[ -x $env_python && ! -e $env_dir/.lmem-creating ]] &&
    "$env_python" -I -B -X utf8 -c 'import os, pip, sys; sys.exit(not (sys.version_info >= (3,11) and sys.prefix != sys.base_prefix and os.path.realpath(sys.prefix) == os.path.realpath(sys.argv[1])))' "$env_dir" 2>/dev/null
}

ensure_interpreter() (
  local base='' inspector lock="$root/.tools/$mode-bootstrap.lock"
  if venv_ready; then return 0; fi
  if [[ -e $env_dir/Scripts/python.exe && ! -e $env_dir/bin/python ]]; then
    echo "$env_dir is a Windows environment. Launch from Windows or use a separate POSIX checkout." >&2
    return 1
  fi
  mkdir -p "$root/.tools"
  # fd 9 stays open in this subshell through both downloads and venv creation.
  # BSD/macOS provides flock(2) through Perl without a flock command-line tool.
  exec 9>>"$lock"
  if command -v flock >/dev/null; then
    flock -x 9
  elif command -v perl >/dev/null; then
    perl -e 'open(my $fh, ">&=9") or die "bootstrap fd: $!"; flock($fh, 2) or die "bootstrap lock: $!"'
  elif inspector=$(find_python status); then
    "$inspector" -I -B -X utf8 -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX)'
  else
    echo '缺少环境安装锁工具。请安装 flock 或 Perl 后重试。' >&2
    return 1
  fi
  if venv_ready; then return 0; fi
  if ! base=$(find_python base); then
    if [[ $mode == dev ]]; then
      echo "Development setup needs Python 3.11+ with venv and ensurepip. Install it, then rerun bash $launch_dir/setup.sh --dev." >&2
      return 1
    fi
    echo 'Installing a project-local Python 3.12 runtime ...' >&2
    base=$(install_managed_python)
  fi

  # Serialize venv creation and preserve an old or damaged environment for recovery.
  "$base" -I -X utf8 - "$env_dir" <<'PY'
import sys
import venv
from pathlib import Path
from uuid import uuid4

directory = Path(sys.argv[1])
if directory.is_symlink():
    sys.exit(f"Cannot create an environment over a symlink: {directory}")
# Preserve the user's chosen data location during repairs, even when a newer
# development environment in the same checkout now has its own marker.
markers = (".lmem-use-runs",) if directory.name == ".lmem-runtime" else (".lmem-dev",)
retained = [name for name in markers if (directory / name).is_file()]
if directory.exists() and any(directory.iterdir()):
    if not (directory / "pyvenv.cfg").is_file() and not (directory / ".lmem-creating").is_file():
        sys.exit(f"Choose a clean project directory: {directory} contains unrelated files.")
    backup = directory.parent / ".tools" / (directory.name + ".backup-" + uuid4().hex[:8])
    directory.rename(backup)
    print(f"Preserved the old virtual environment at {backup}", file=sys.stderr)
print(f"Creating {directory} with Python {sys.version.split()[0]} ...", file=sys.stderr)
directory.mkdir(exist_ok=True)
for name in retained:
    (directory / name).touch()
marker = directory / ".lmem-creating"
marker.touch()
venv.create(directory, with_pip=True, symlinks=True)
marker.unlink()
PY
)

run_lmem() {
  check_checkout writable
  select_environment
  ensure_interpreter
  exec "$env_python" -I -X utf8 "$root/scripts/launch.py" "$mode" ${1+"$@"}
}

setup_lmem() {
  local extras=()
  local download_data=false gpu_embed=false select_dev=false operation=install arg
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
          return 2
        fi
        operation=$arg ;;
      --data) download_data=true ;;
      --with-gpu-embed) gpu_embed=true ;;
      --no-gpu-embed) gpu_embed=false ;;
      --help)
        if [[ $# != 1 ]]; then echo '--help 需要单独使用。' >&2; return 2; fi
        echo "Usage: bash $launch_dir/setup.sh [--with-web] [--with-agent] [--with-desktop]"
        echo '       [--with-embeddings] [--dev] [--data] [--with-gpu-embed] [--no-gpu-embed]'
        echo '       --status / --doctor   只读环境诊断'
        echo '       --user               将本目录切回用户模式并保留开发环境'
        echo 'Dependencies come from pyproject.toml. GPU downloads are off by default.'
        return 0 ;;
      *) echo "Unknown option: $arg" >&2; return 2 ;;
    esac
  done

  if [[ $operation == --status || $operation == --doctor ]]; then
    check_checkout readonly
    select_environment
    show_status
    return
  fi
  check_checkout writable
  if [[ $operation == --user ]]; then
    if [[ -L $root/.venv ]]; then
      echo '开发环境是符号链接，请在其对应的开发目录切换模式。' >&2
      return 1
    fi
    rm -f "$root/.venv/.lmem-dev"
    echo '当前目录默认模式已切回 user，已有 .venv 保留。'
    if [[ -n ${LMEM_LAUNCH_MODE:-} ]]; then
      echo '本终端设置了 LMEM_LAUNCH_MODE，该变量仍优先。使用 unset LMEM_LAUNCH_MODE 可恢复目录默认模式。'
    fi
    return 0
  fi
  select_environment
  ensure_interpreter
  [[ $operation != --prepare-cli ]] || return 0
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
  echo "Offline demo: bash $launch_dir/lmem.sh demo"
  echo 'Defaults: offline mock LLM and keyword retrieval; no model service required.'
  echo 'CPU embeddings: install --with-embeddings and choose --embed small.'
}
