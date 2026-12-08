# -*- coding: utf-8 -*-
"""llama.cpp 嵌入服务的自动拉起（qwen4b / qwen8b 档位）。

桌面版在「启动系统」时发现 GPU 嵌入服务不在线，会用仓库自带的
.tools/llama.cpp/llama-server.exe + .models/*.gguf 以分离进程拉起常驻服务
（默认参数与 launch/dev/start-embed-4b.bat 和 start-embed-8b.bat 一致），等待 /health 就绪。
显式设置 LMEM_EMBED_PROFILE=low_vram 可选择 qwen4b 低显存参数。
服务进程独立于桌面应用存活（关掉应用不关嵌入服务，与手工跑 bat 等价）。
只有本次 ensure 自行启动且未就绪的进程会在失败时被回收。
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from lmem.listener.paths import asset_root, data_root

_ROOT = asset_root()

# 端口与启动参数与 launch/dev 中的嵌入服务入口一致
TIERS = {
    "qwen4b": {
        "port": 8322,
        "model": ".models/qwen3-embedding-4b-q8_0.gguf",
        "args": ["--embedding", "--pooling", "last", "-ngl", "99",
                 "-c", "8192", "-ub", "8192",
                 "--host", "127.0.0.1", "--port", "8322", "--threads", "6",
                 "--alias", "qwen3-embedding-4b"],
    },
    "qwen8b": {
        "port": 8323,
        "model": ".models/qwen3-embedding-8b-q4km.gguf",
        "args": ["--embedding", "--pooling", "last", "-ngl", "99",
                 "-c", "4096", "-ub", "2048", "-fa", "on",
                 "-ctk", "q8_0", "-ctv", "q8_0",
                 "--host", "127.0.0.1", "--port", "8323", "--threads", "6",
                 "--alias", "qwen3-embedding-8b"],
    },
}


def build_command(tier: str, *, port: int | None = None, profile: str | None = None,
                  root: str | Path | None = None) -> list[str]:
    """Build a launch command without starting a process or inferring hardware.

    Omitted profile reads LMEM_EMBED_PROFILE. Empty/default preserves TIERS;
    low_vram is explicitly supported only for qwen4b. Its 8,192-token context
    retains long-card capacity; actual hardware readiness is checked by ensure.
    Explicit root is useful for local smoke runs sharing these exact settings.
    """
    if tier not in TIERS:
        raise ValueError(f"unknown embedding tier: {tier}")
    selected = (os.environ.get("LMEM_EMBED_PROFILE", "")
                if profile is None else profile).strip().lower()
    if selected not in ("", "default", "low_vram"):
        raise ValueError(f"unknown LMEM_EMBED_PROFILE: {selected}")
    args = list(TIERS[tier]["args"])
    if selected == "low_vram":
        if tier != "qwen4b":
            raise ValueError("LMEM_EMBED_PROFILE=low_vram currently supports qwen4b only")
        for flag, value in (("-ngl", "20"), ("-c", "8192"), ("-ub", "2048")):
            args[args.index(flag) + 1] = value
        args.extend(["-np", "1", "--no-warmup"])
    if port is not None:
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError("embedding port must be an integer from 1 to 65535")
        args[args.index("--port") + 1] = str(port)
    root = (Path(root) if root is not None else
            asset_root() if os.environ.get("LMEM_ASSET_ROOT", "").strip() else _ROOT)
    exe = root / ".tools" / "llama.cpp" / ("llama-server.exe" if os.name == "nt" else "llama-server")
    return [str(exe), "-m", str(root / TIERS[tier]["model"]), *args]


def _stop_owned(proc, timeout: float = 5.0) -> str:
    """Reap one process returned by our Popen; never search ports or other PIDs."""
    try:
        if proc.poll() is not None:
            proc.wait(timeout=timeout)
            return ""
    except Exception:
        pass  # Still try cleanup if inspecting the owned handle failed.
    try:
        proc.terminate()
        proc.wait(timeout=timeout)
        return ""
    except Exception:
        # A resistant child or failed terminate must not remain untracked.
        try:
            proc.kill()
            proc.wait(timeout=timeout)
            return ""
        except Exception as exc:
            return type(exc).__name__


def healthy(tier: str, timeout: float = 1.5) -> bool:
    """嵌入服务是否在线（与 systems.embedders.embed_server_alive 同协议）。"""
    import urllib.request
    from lmem.network import LoopbackProxyHandler
    if tier not in TIERS:
        return True
    url = f"http://127.0.0.1:{TIERS[tier]['port']}/health"
    try:
        with urllib.request.build_opener(LoopbackProxyHandler()).open(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def ensure(tier: str, log=print, wait_s: int = 180) -> tuple[bool, str]:
    """确保 tier 对应的嵌入服务在线；不在线则自动拉起并等待就绪。

    返回 (是否在线, 说明)。GPU 首次装载约需 30-90 秒。
    """
    if tier not in TIERS:
        return True, "该档位无需嵌入服务"
    if healthy(tier):
        return True, "嵌入服务已在运行"
    root = asset_root() if os.environ.get("LMEM_ASSET_ROOT", "").strip() else _ROOT
    try:
        command = build_command(tier, root=root)
    except ValueError as exc:
        return False, str(exc)
    exe, model = Path(command[0]), Path(command[2])
    missing = [str(p) for p in (exe, model) if not p.exists()]
    if missing:
        if os.name == "nt":
            hint = r"可用 .\launch\windows\setup.bat --with-gpu-embed 安装 4B 模型和 Windows 服务程序"
        else:
            platform_dir = "macos" if sys.platform == "darwin" else "linux"
            hint = f"可用 ./launch/{platform_dir}/setup.sh --with-gpu-embed 下载 4B 模型，请另备本平台的 llama-server"
        return False, f"缺少嵌入服务文件：{'、'.join(missing)}。{hint}。8B 模型需自行准备，详见 docs/安装部署.md。"
    log_path = data_root() / "embed_server.log"
    proc, ready, cleanup_error = None, False, ""
    failure = f"嵌入服务 {wait_s} 秒内未就绪，详见 {log_path}"
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            detached = {"creationflags": (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                                          | subprocess.CREATE_NO_WINDOW)}
        else:
            detached = {"start_new_session": True}
        with log_path.open("ab") as lf:
            proc = subprocess.Popen(          # 成功就绪后继续独立常驻
                command, cwd=str(root), stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
                **detached)
        log(f"[embed] 嵌入服务启动中（pid={proc.pid}，GPU 装载约 30-90 秒，"
            f"日志 {log_path}）", flush=True)
        deadline = time.monotonic() + max(0, wait_s)
        while time.monotonic() < deadline:
            if healthy(tier):
                ready = True
                break
            if proc.poll() is not None:
                failure = (f"llama-server 启动即退出（exit={proc.returncode}），"
                           f"详见 {log_path}")
                break
            time.sleep(min(2, max(0, deadline - time.monotonic())))
    except Exception as exc:
        failure = f"嵌入服务启动失败（{type(exc).__name__}），详见 {log_path}"
    finally:
        if proc is not None and not ready:
            cleanup_error = _stop_owned(proc)
    if ready:
        return True, "嵌入服务已自动启动"
    if cleanup_error:
        failure += f"；本次启动进程清理失败（{cleanup_error}，pid={proc.pid}）"
    return False, failure
