# -*- coding: utf-8 -*-
"""主动监听 hook 入口 —— 由 Agent（ZCode / Claude Code）在对话事件时拉起。

    python hook_main.py --agent zcode --listen-root <abs>

职责刻意压到最小（hook 内联执行，阻塞即阻塞 Agent）：
读 stdin 事件 JSON → 策略预检 → 入队时复查授权。仅在已启用答前回忆的
UserPromptSubmit 返回宿主规定的上下文 JSON；其他事件安静退出。

v2 语义：
- 关闭/来源未选：不创建 inbox/原文文件，计 suppressed；
- v1/未知版本/损坏配置：一律按关闭，不迁移、不写 config、不写 inbox，
  按来源+原因限频记无正文 hook.log（只记 schema_status，不记 prompt）；
- policy.lock 等待预算 250ms，超时按 lock_timeout 丢弃并持久计数。

P1 修复（design §2.4）：Stop hook 进程存活期同步读取 transcript 快照，
把回复正文内联进 spool 事件（assistant 字段，完整保留，超出 spool 字节配额显式拒绝），
兼容保留 transcript_path 作后备。ZCode 在 hook 进程结束后删除临时快照
目录，事后轮询必然扑空——读取必须发生在 hook 存活期内。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]   # 仓库根
for _p in (str(_ROOT / "src"), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# P1-0 一次性诊断捕获（design §2.0）：marker 存在时，append accepted 后把
# transcript 尾部 min(2MiB, size) 复制到 <listen_root>/diagnostics/。
CAPTURE_MARKER = "capture-transcript.once"
CAPTURE_TAIL_BYTES = 2 * 1024 * 1024


def _read_stdin_json() -> dict:
    raw = sys.stdin.buffer.read() if not sys.stdin.isatty() else b""
    if not raw:
        return {}
    for enc in ("utf-8", "gbk"):
        try:
            data = json.loads(raw.decode(enc))
            return data if isinstance(data, dict) else {}
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    return {}


def _transcript_read_field(r, cap: int = 0) -> tuple[str, str]:
    """ExchangeResult → (内联 assistant 正文, 规范 transcript_read 状态串)。

    状态串（design §2.6）：ok:<n> | empty:<detail> | unavailable:<detail>。
    n 是**实际内联（截断后）**的 assistant 字符数——所以截断在这里做，
    cap=0 表示不截断。
    """
    if r.status == "ok":
        assistant = r.assistant[:cap] if cap else r.assistant
        return assistant, f"ok:{len(assistant)}"
    return "", f"{r.status}:{r.detail}"


def _capture_transcript_once(root: Path, transcript_path: str) -> None:
    """P1-0 诊断捕获：append accepted 后执行（design §2.0，不占锁预算）。

    - 复制 transcript 尾部 min(2MiB, size)（与解析器尾窗同口径——头部截断
      会丢最后一次交换）；先写 .part、校验字节数、os.replace 原子落位；
    - 复制与校验都成功才删 marker；失败保留 marker（下一次 accepted Stop
      自动重试）并写一行无正文/无路径错误日志；
    - 文件名 Windows 安全：time.strftime('%Y%m%d-%H%M%S')（now_ts() 带冒号
      在 Windows 实测 OSError [Errno 22]），同秒重名追加 -N。
    - 任何失败都不影响已 accepted 的事件与 exit 0。
    """
    try:
        marker = root / CAPTURE_MARKER
        if not marker.exists():
            return
        src = Path(transcript_path or "")
        if not src.is_file():
            # 快照已被删/路径缺失：按失败处理（保留 marker 待下次重试）
            raise OSError("snapshot missing")
        size = src.stat().st_size
        want = min(CAPTURE_TAIL_BYTES, size)
        with open(src, "rb") as fh:
            fh.seek(max(0, size - want))
            blob = fh.read(want)
        if len(blob) != want:
            raise OSError(f"short read {len(blob)}/{want}")
        diag = root / "diagnostics"
        diag.mkdir(parents=True, exist_ok=True)
        import time as _time
        stem = f"stop-{_time.strftime('%Y%m%d-%H%M%S')}"
        target = diag / f"{stem}.jsonl"
        n = 0
        while target.exists() and n < 99:      # 同秒多次捕获：追加序号防覆盖
            n += 1
            target = diag / f"{stem}-{n}.jsonl"
        part = target.with_suffix(".jsonl.part")
        with open(part, "wb") as fh:
            fh.write(blob)
        got = part.stat().st_size
        if got != want:
            part.unlink(missing_ok=True)
            raise OSError(f"part size mismatch {got}/{want}")
        os.replace(part, target)
        marker.unlink(missing_ok=True)          # 复制与校验都成功后才删 marker
    except Exception:  # noqa: BLE001 - 诊断失败不影响事件/exit 0
        try:
            from lmem.listener.spool import log_hook_error
            log_hook_error(root, "capture_transcript copy_failed")  # 无正文/路径
        except Exception:  # noqa: BLE001
            pass


def _stdin_schema_probe(root: Path, event: str, data: dict) -> None:
    """一次性 stdin 键名探针（design §2.8）：只记键名/JSON 类型/字符串长度。

    触发：capture_allowed 通过、事件为 Stop、hook-input-schema.jsonl 不存在。
    并发安全：专用 hook-input-schema.lock（50ms 预算，绝不占 policy.lock 的
    250ms 预算）；锁内二次检查不存在后单次追加一行。锁超时/IO 失败直接跳过。
    重探需人工删除该文件。
    """
    try:
        out = root / "hook-input-schema.jsonl"
        if event != "stop" or out.exists():
            return
        from lmem.listener import fileops
        keys = [{"name": str(k), "type": type(v).__name__,
                 "len": (len(v) if isinstance(v, str) else 0)}
                for k, v in data.items()]
        line = json.dumps({"ts": _now_iso(), "event": event, "keys": keys},
                          ensure_ascii=False)
        try:
            with fileops.file_lock(root / "hook-input-schema.lock",
                                   timeout_s=0.05):
                if out.exists():
                    return                # 并发 hook 已写：最多一行的保证
                with open(out, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
        except fileops.LockTimeout:
            return                        # 跳过：不阻塞 Stop、不影响 append
    except Exception:  # noqa: BLE001 - 探针绝不影响 hook
        pass


def _now_iso() -> str:
    from datetime import datetime
    return datetime.now().isoformat(timespec="seconds")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--agent", default="unknown")
    ap.add_argument("--recall", action="store_true")
    ap.add_argument("--listen-root", default=None,
                    help="安装时烘焙的绝对监听根目录（防止 Agent cwd 漂移分库）")
    args, _unknown = ap.parse_known_args(argv if argv is not None else sys.argv[1:])

    from lmem.listener import hook_metrics, spool
    from lmem.listener.config import ListenConfig, SCHEMA_OK, normalize_agent
    from lmem.listener.paths import resolve_listen_root

    # 唯一 resolver：烘焙 root → env → 默认（与桌面/CLI/MCP 同一函数）
    root = resolve_listen_root(explicit=args.listen_root, env=os.environ)

    try:
        data = _read_stdin_json()
    except Exception:  # noqa: BLE001
        data = {}

    event = str(data.get("hook_event_name") or data.get("event") or "")
    event = {"userpromptsubmit": "user_prompt", "stop": "stop"}.get(
        event.lower(), event.lower())
    agent = normalize_agent(args.agent)
    auto_memory = args.recall and agent in {"claude-code", "codex"}
    if auto_memory and (data.get("agent_id") or
                        data.get("hook_event_name") not in ("UserPromptSubmit", "Stop")):
        return 0
    prompt = str(data.get("prompt") or data.get("text") or "")
    sid = str(data.get("session_id") or "").strip()
    if not sid or (auto_memory and not isinstance(data.get("session_id"), str)):
        if auto_memory or agent == "codex":
            return 0   # 无法归属会话的事件不能与其他会话共用一个缓冲
        sid = (os.environ.get("CLAUDE_SESSION_ID")
               or os.environ.get("ZCODE_SESSION_ID") or "unknown")

    # 廉价预检（锁-free 读）：策略关闭/版本异常直接丢弃，不进锁
    cfg, status = ListenConfig.load_with_status(root / "config.json")
    if status != SCHEMA_OK:
        hook_metrics.record_drop(root, args.agent, f"schema_{status}")
        return 0
    if not cfg.enabled:
        hook_metrics.record_drop(root, args.agent, "disabled")
        return 0
    if not cfg.capture_allowed(args.agent):
        hook_metrics.record_drop(root, args.agent, "source_disabled")
        return 0

    # Only online-only capture needs a live local consumer.
    if cfg.require_consumer_alive:
        from lmem.listener import alive
        if not alive.is_fresh(root):
            hook_metrics.record_drop(root, args.agent, "service_down")
            return 0

    # P1：Stop 存活期同步读取 transcript 快照（≤2MiB 尾窗，见 transcripts.py），
    # 内联 assistant 正文；读取失败不阻塞事件落盘（transcript_read 记状态）
    ev: dict = {
        "ts": spool.now_ts(),
        "agent": args.agent,
        "channel": "hook",
        "session_id": sid,
        "event": event or ("user_prompt" if prompt else "unknown"),
        "prompt": prompt,
        # Codex promises a final message on Stop when available. Its transcript
        # is an unstable internal format that can also contain developer context.
        "transcript_path": "" if agent == "codex" else str(data.get("transcript_path") or ""),
    }
    if agent == "codex" and isinstance(data.get("turn_id"), str):
        ev["turn_id"] = data["turn_id"]
    if ev["event"] == "stop":
        from lmem.listener.transcripts import last_exchange_with_status
        inline = data.get("last_assistant_message")
        if isinstance(inline, str) and inline.strip() and agent in {"claude-code", "codex"}:
            assistant, read_status = inline, f"ok:{len(inline)}"
            reply_source = "last_assistant_message"
        else:
            reply_source = "transcript"
            assistant, read_status = _transcript_read_field(
                last_exchange_with_status(ev["transcript_path"]), cap=0)
        if not assistant.strip() and agent != "codex":
            # §2.8 stdin 探针真机证实（2026-10-30，runs/listener/
            # hook-input-schema.jsonl）：ZCode Stop stdin 含非空回复字段
            # responseText / last_assistant_message（与快照正文等长）。
            # 作为 transcript 读取失败/为空时的兜底内联源——保守取
            # fallback 而非 priority：字段语义仅一样本证实，transcript
            # 主路径已真机验证（ok:524）。
            inline = str(data.get("responseText")
                         or data.get("last_assistant_message") or "")
            if inline.strip():
                assistant = inline
                read_status = f"ok:{len(assistant)}"
                reply_source = "stdin_fallback"
        ev["assistant"] = assistant
        ev["transcript_read"] = read_status
        ev["reply_source"] = reply_source if assistant else "unavailable"
        if auto_memory:
            ev["auto_memory"] = True

    result = spool.append_event_result(
        root, ev, wait_budget_s=spool.HOOK_BUDGET_S, from_hook=True)
    if result.accepted:
        # P1-0 诊断捕获与 stdin 探针都在 append accepted 之后、锁外执行
        if ev["event"] == "stop":
            _capture_transcript_once(root, ev["transcript_path"])
            _stdin_schema_probe(root, ev["event"], data)
        elif auto_memory and ev["event"] == "user_prompt" and prompt.strip():
            try:
                from lmem.listener.recall import recall_context
                context = recall_context(root, agent, sid, prompt)
                if context:
                    print(json.dumps({"hookSpecificOutput": {
                        "hookEventName": "UserPromptSubmit", "additionalContext": context}}))
            except Exception:  # Fail open. Never put a query, retrieved text or paths in logs.
                spool.log_hook_error(root, f"recall_unavailable agent={agent}")
    else:
        hook_metrics.record_drop(root, args.agent, result.reason)
    return 0   # 永远成功：监听不能影响 Agent


if __name__ == "__main__":
    sys.exit(main())
