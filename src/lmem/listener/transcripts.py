# -*- coding: utf-8 -*-
"""Agent 会话转写文件解析（有状态、有界、可验证）。

背景：Stop hook 的 stdin 通常不含助手回复正文（只有 transcript_path 指向
完整会话记录）。P1 修复后 Stop hook 在进程存活期同步读取快照并内联
assistant 正文；本模块是该读取的唯一实现，也被消费者作后备（快照仍存活时）。

已适配格式（design §2.0）：
- 主格式（claude-code / zcode）：JSONL，每行 {"type": "user"|"assistant",
  "message": {"role": ..., "content": str | [{"type": "text", "text": ...}, ...]}}；
- 兜底格式（部分 Agent/版本）：{"role": "user"|"assistant", "content": ...}。

有界读取（design §2.2）：
- 文件 > 64MiB → unavailable/too_large（不做全量读）；
- 只读尾部 2MiB 窗口；窗口起点落在行中（首行不是完整记录）且找不到任何
  可接受主 assistant → unavailable/window_miss（启发式标签：疑似超长记录/
  窗口截断，不断言 assistant 一定超长）；
- 窗口内只取最后 400 行候选。

主链与顺序（design §2.3）：跳过 is_meta / isSidechain；定位最后一条主
assistant（a）与最后一条主 user（u）：
- 无 a → empty/no_main_assistant；
- u 在 a 之后 → empty/order_invalid（最后一轮只有新 user）；
- u 在 a 之前 → ok；
- 尾窗内只有 a 没有 u → ok/no_user_in_window（长工具轮可能把 user 挤出
  窗口；Stop 时最后一条主 assistant 就是本轮回复）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

TAIL_BYTES = 2 * 1024 * 1024            # 尾窗大小（与 hook 捕获分支同口径）
MAX_LINES = 400                         # 尾窗内最多考察的记录行数
MAX_TRANSCRIPT_BYTES = 64 * 1024 * 1024  # 文件硬上限（超过不做全量读）

# 已知非文本内容块类型（黑名单）：跳过；未知类型只要有字符串 text 就采用
_NON_TEXT_BLOCKS = frozenset({
    "tool_use", "tool_result", "thinking", "redacted_thinking",
    "image", "document",
})


@dataclass
class ExchangeResult:
    """last_exchange_with_status 的结果。

    status: "ok" | "empty" | "unavailable"（not_applicable 是「事件不是 Stop」
    的语义，只由 spool.append_event_result 对非 Stop 事件补默认，本枚举不含）。
    detail: ok → ""|no_user_in_window；
            empty → no_main_assistant|order_invalid；
            unavailable → missing|too_large|window_miss。
    """

    status: str
    user: str = ""
    assistant: str = ""
    detail: str = ""


def _text_from_content(content) -> str:
    """message.content 兼容：纯字符串或 content block 数组（拼接文本块）。

    黑名单 + text 兜底（design §2.0 第 3 条）：已知非文本类型跳过；未知
    类型只要有字符串 text 就采用——不把「非 type=text」直接判空。
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if not isinstance(b, dict):
                continue
            if str(b.get("type") or "") in _NON_TEXT_BLOCKS:
                continue
            if isinstance(b.get("text"), str):
                parts.append(b["text"])
            elif isinstance(b.get("content"), str):   # 嵌套块兜底
                parts.append(b["content"])
        return "\n".join(p for p in parts if p)
    return ""


def _looks_like_record(rec) -> bool:
    """首行完整性判定：至少含 type/message/role 之一才像一条完整记录。"""
    return isinstance(rec, dict) and any(
        k in rec for k in ("type", "message", "role"))


def _parse_record(line: str) -> dict | None:
    try:
        rec = json.loads(line)
    except (json.JSONDecodeError, ValueError):
        return None
    return rec if isinstance(rec, dict) else None


def _main_text(rec: dict) -> tuple[str, str]:
    """一条记录 → (主链角色, 文本)。meta/sidechain 一律返回 ("", "")。"""
    if rec.get("is_meta"):
        return "", ""
    if rec.get("isSidechain"):
        return "", ""
    msg = rec.get("message") if isinstance(rec.get("message"), dict) else {}
    role = str(rec.get("type") or msg.get("role") or rec.get("role") or "").lower()
    if role not in ("user", "assistant"):
        return "", ""
    text = _text_from_content(msg.get("content", rec.get("content")))
    return (role, text.strip()) if text.strip() else ("", "")


def _scan_candidates(cands: list[dict]) -> ExchangeResult:
    """§2.3 主链顺序校验（候选为窗口内最后 MAX_LINES 条完整记录，按原序）。"""
    u_idx = a_idx = -1
    u_text = a_text = ""
    for i, rec in enumerate(cands):
        role, text = _main_text(rec)
        if role == "user" and text:
            u_idx, u_text = i, text
        elif role == "assistant" and text:
            a_idx, a_text = i, text
    if a_idx == -1:
        return ExchangeResult("empty", "", "", "no_main_assistant")
    if u_idx > a_idx:
        # 完整的新 user 已证明本轮未回复：不能拿更老的 assistant 冒充
        return ExchangeResult("empty", "", "", "order_invalid")
    if u_idx == -1:
        return ExchangeResult("ok", "", a_text, "no_user_in_window")
    return ExchangeResult("ok", u_text, a_text, "")


def _read_tail(path: Path) -> tuple[str, int]:
    """读取尾部 2MiB 窗口（design §2.2）→ (窗口文本, 窗口起点偏移)。

    不做全量 read_bytes()；>64MiB 由调用方按 too_large 拒绝前先 stat 判定。
    """
    with open(path, "rb") as fh:
        size = fh.seek(0, 2)
        if size > MAX_TRANSCRIPT_BYTES:
            raise _TooLarge()
        start = max(0, size - TAIL_BYTES)
        fh.seek(start)
        raw = fh.read(size - start)
    return raw.decode("utf-8", errors="replace"), start


class _TooLarge(Exception):
    pass


def last_exchange_with_status(transcript_path: str | None) -> ExchangeResult:
    """入口：转写路径 → ExchangeResult。任何失败安全降级，绝不抛出。"""
    if not transcript_path:
        return ExchangeResult("unavailable", detail="missing")
    p = Path(transcript_path)
    try:
        if not p.is_file():
            return ExchangeResult("unavailable", detail="missing")
        window, start = _read_tail(p)
    except _TooLarge:
        return ExchangeResult("unavailable", detail="too_large")
    except Exception:  # noqa: BLE001 - stat/seek/read 间变化、读取失败均降级
        return ExchangeResult("unavailable", detail="missing")

    lines = window.split("\n")
    head_partial = False
    if start > 0 and lines:
        first = lines[0]
        if not first.strip():
            lines = lines[1:]          # 空白行：直接丢弃，不算 head_partial
        elif not _looks_like_record(_parse_record(first)):
            head_partial = True        # 窗口起点落在某条记录中间
            lines = lines[1:]          # 丢弃窗口起点残行
    candidates = []
    for line in lines:
        if not line.strip():
            continue
        rec = _parse_record(line)
        if rec is not None:
            candidates.append(rec)
    candidates = candidates[-MAX_LINES:]
    result = _scan_candidates(candidates)
    if result.status == "ok":
        return result                   # 找到主 assistant：窗口起点残片不影响
    if result.status == "empty" and result.detail == "order_invalid":
        return result                   # 已看到完整新 user：不是窗口问题
    if head_partial:
        # 尾窗内没有任何可接受的主 assistant，且窗口起点在行中：
        # 疑为超长记录/窗口截断（启发式标签，不改变结果安全性）
        return ExchangeResult("unavailable", detail="window_miss")
    return result


def last_exchange(transcript_path: str | None) -> tuple[str, str]:
    """旧 API 薄包装：→ (最后用户文本, 最后助手文本)。"""
    r = last_exchange_with_status(transcript_path)
    return r.user, r.assistant
