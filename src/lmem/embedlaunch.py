# -*- coding: utf-8 -*-
"""llama.cpp 嵌入服务的自动拉起（qwen4b / qwen8b 档位）。

桌面版在「启动系统」时发现 GPU 嵌入服务不在线，会用仓库自带的
.tools/llama.cpp/llama-server.exe + .models/*.gguf 以分离进程拉起常驻服务
（参数与 scripts/start_embed_server*.bat 完全一致），等待 /health 就绪。
服务进程独立于桌面应用存活（关掉应用不关嵌入服务，与手工跑 bat 等价）。
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]

# 端口与启动参数（与 scripts/start_embed_server*.bat 逐项一致）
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


def healthy(tier: str, timeout: float = 1.5) -> bool:
    """嵌入服务是否在线（与 systems.embedders.embed_server_alive 同协议）。"""
    import urllib.request
    if tier not in TIERS:
        return True
    url = f"http://127.0.0.1:{TIERS[tier]['port']}/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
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
    exe = _ROOT / ".tools" / "llama.cpp" / "llama-server.exe"
    model = _ROOT / TIERS[tier]["model"]
    missing = [str(p) for p in (exe, model) if not p.exists()]
    if missing:
        return False, ("未找到 GPU 嵌入栈：" + "、".join(missing) +
                       "。请重跑 scripts\\install.bat 安装，或改用 small / none 档位")
    log_path = _ROOT / "runs" / "embed_server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as lf:
        proc = subprocess.Popen(          # 分离进程：应用退出后继续常驻
            [str(exe), "-m", str(model), *TIERS[tier]["args"]],
            cwd=str(_ROOT), stdout=lf, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    log(f"[embed] 嵌入服务启动中（pid={proc.pid}，GPU 装载约 30-90 秒，"
        f"日志 runs/embed_server.log）", flush=True)
    deadline = time.time() + wait_s
    while time.time() < deadline:
        if healthy(tier):
            return True, "嵌入服务已自动启动"
        if proc.poll() is not None:
            return False, (f"llama-server 启动即退出（exit={proc.returncode}），"
                           "详见 runs/embed_server.log")
        time.sleep(2)
    return False, f"嵌入服务 {wait_s} 秒内未就绪，详见 runs/embed_server.log"
