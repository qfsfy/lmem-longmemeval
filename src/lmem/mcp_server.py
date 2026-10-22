"""MCP (Model Context Protocol) stdio 服务 —— 供电脑 AGENT（Claude Desktop / Cursor 等）链接。

启动：
    lmem mcp --llm mock --embed small

Claude Desktop / Cursor 配置示例（claude_desktop_config.json）：
{
  "mcpServers": {
    "lmem-memory": {
      "command": "<仓库>/.venv/Scripts/python.exe",
      "args": ["-m", "lmem.mcp_server"],
      "env": {"LMEM_LLM": "mock", "LMEM_EMBED": "small"}
    }
  }
}
（实际接入无需手写——桌面版「接入」页或 `run.bat connect <agent>` 一键完成）

提供工具：
    add_memory(text, date?)      写入记忆（自动抽取/分层/索引，带原子数反馈与降级告警）
    search_memory(query, k?)     检索相关记忆
    answer_question(question)    让记忆系统回答问题（带证据与拒答门控）
    memory_stats()               记忆库统计（含 LLM 降级状态）
    api_status()                 查询 LLM/嵌入端点可用性（限流/余额/网络分类诊断）

错误暴露约定：所有工具在 API 层失败时返回以 [API_ERROR] 开头的文本（含分类
与处置建议），agent 应原样转告用户，不要静默吞掉。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# 自举：独立以 `python -m lmem.mcp_server` 启动时，确保 src 与仓库根可导入
_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT / "src"), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_repo_env() -> None:
    """agent 拉起的子进程没有 .env 里的密钥——启动时补读（不覆盖已有变量）。"""
    env_file = _ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def main(argv: list[str] | None = None) -> None:
    if "--selfcheck" in (argv if argv is not None else sys.argv[1:]):
        # 自检：不启动 stdio 循环，仅验证记忆系统可构造、工具可注册
        import json as _json
        from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice
        tier = os.environ.get("LMEM_EMBED", "none")
        if tier in ("qwen4b", "qwen8b"):
            from lmem import embedlaunch
            ok, msg = embedlaunch.ensure(tier)
            if not ok:
                print(f"[lmem-mcp] 嵌入服务自动启动失败：{msg}；自检降级 small",
                      file=sys.stderr, flush=True)
                tier = "small"
        memory = InteractiveMemory(
            llm=LLMChoice(protocol=os.environ.get("LMEM_LLM", "mock")),
            embed=EmbedChoice(tier=tier))
        st = memory.stats()
        tools = ["add_memory", "search_memory", "answer_question",
                 "memory_stats", "api_status"]
        # F3 加固：真实探一次 LLM 端点（提前暴露 429/402/模型名错），仅非 mock 时
        health = {}
        if os.environ.get("LMEM_LLM", "mock") != "mock":
            try:
                from systems.health import check_llm
                c = memory.llm_choice
                memory._model_cfg()
                r = memory._resolved_cache
                h = check_llm(c.protocol, r.get("base_url"), r.get("key"),
                              r.get("model"))
                health = h.as_dict()
            except Exception as e:  # noqa: BLE001
                health = {"status": "probe_failed", "detail": str(e)[:80]}
        print(_json.dumps({"ok": True, "tools": tools, "cards": st["cards"],
                           "llm": st["llm"], "embed": st["embed"],
                           "requested_embed": os.environ.get("LMEM_EMBED", "none"),
                           "llm_health": health}, ensure_ascii=False))
        return
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError:
        raise SystemExit("MCP 服务需要安装: pip install -r requirements-agent.txt")

    from systems.interactive import (EmbedChoice, InteractiveMemory, LLMChoice)

    _load_repo_env()
    # 记忆库默认落在仓库 runs/ 下（与桌面版/CLI 共享同一份记忆），
    # 不依赖 agent 启动时的当前目录；可用 LMEM_STORE 覆盖。
    default_store = str(Path(__file__).resolve().parents[2] /
                        "runs" / "interactive.sqlite3")
    embed_tier = os.environ.get("LMEM_EMBED", "small")
    # qwen 档需要本地 GPU 嵌入服务：MCP 被独立拉起时外部服务未必在线，
    # 这里自动拉起（复用桌面版同一模块；已在线则原样返回）。
    if embed_tier in ("qwen4b", "qwen8b"):
        from lmem import embedlaunch
        ok, msg = embedlaunch.ensure(embed_tier)
        if not ok:
            # 服务起不来：降级 small 保住 MCP 连接（宁可降级也不让 agent 侧
            # connection closed），并在工具输出里如实说明。
            print(f"[lmem-mcp] 嵌入服务自动启动失败：{msg}；降级 small", flush=True)
            embed_tier = "small"
    memory = InteractiveMemory(
        llm=LLMChoice(protocol=os.environ.get("LMEM_LLM", "mock"),
                      model=os.environ.get("LMEM_LLM_MODEL") or None,
                      base_url=os.environ.get("LMEM_LLM_URL") or None,
                      api_key=os.environ.get("LMEM_API_KEY") or None),
        embed=EmbedChoice(tier=embed_tier),
        store_path=os.environ.get("LMEM_STORE") or default_store,
    )

    def _api_error_text(exc: Exception, action: str) -> str:
        """把 API 层失败翻译成 agent 可读、可转述的诊断文本（不静默吞错）。"""
        from systems.interactive import InteractiveMemory
        cls = type(exc).__name__
        detail = str(exc)[:160]
        if InteractiveMemory._is_infra_error(exc):
            st = memory.stats()
            extra = ""
            if st.get("degraded_to"):
                extra = f"（已自动降级 {st['degraded_to']}，本次{action}可能仍部分成功）"
            return (f"[API_ERROR:限流或连接失败] {cls}: {detail}{extra}。"
                    "建议：调用 api_status 查看端点状态；稍后重试本操作；"
                    "若持续失败请告知用户检查 API 配额/网络。")
        return (f"[API_ERROR] {cls}: {detail}。"
                "建议：调用 api_status 诊断；检查输入与模型配置。")

    mcp = FastMCP("lmem-memory")

    @mcp.tool()
    def add_memory(text: str, date: str = "") -> str:
        """写入一条或多条长期记忆。空行分段=多会话；可用 "YYYY-MM-DD | 内容" 指定会话日期。

        返回写入原子数；若 LLM 不可用会自动降级（备用供应商→规则情景卡），
        降级信息会出现在返回文本中——请如实转告用户，不要重试超过一次。
        """
        try:
            out = memory.ingest_text(text, date or None)
        except Exception as exc:  # noqa: BLE001 - 暴露给 agent
            return _api_error_text(exc, "写入")
        msg = (f"已写入 {out['sessions']} 个会话，新增 {out.get('atoms', 0)} 条记忆原子，"
               f"记忆库现有 {out['cards']} 张卡片。")
        st = memory.stats()
        if st.get("degraded_to"):
            msg += f"（⚠ 当前经备用供应商 {st['degraded_to']} 写入）"
        if out.get("warning"):
            msg += "\n" + out["warning"]
        return msg

    @mcp.tool()
    def search_memory(query: str, k: int = 8) -> str:
        """按语义+关键词检索记忆库，返回最相关的记忆条目。"""
        try:
            rows = memory.search(query, k)
        except Exception as exc:  # noqa: BLE001
            return _api_error_text(exc, "检索")
        if not rows:
            return "记忆库中没有匹配的记忆。"
        return "\n".join(f"[{i}] ({r['date']}) {r['content']}"
                         for i, r in enumerate(rows, 1))

    @mcp.tool()
    def answer_question(question: str, as_of: str = "") -> str:
        """让记忆系统回答关于用户的问题；证据不足时自动拒答（反幻觉门控）。"""
        try:
            out = memory.answer(question, as_of or None)
        except Exception as exc:  # noqa: BLE001
            return _api_error_text(exc, "回答")
        head = f"答：{out['answer']}"
        if out["evidence"]:
            ev = "；".join(f"[{e['cite']}] {e['content'][:60]}"
                          for e in out["evidence"][:3])
            head += f"\n依据：{ev}"
        st = memory.stats()
        if st.get("degraded_to"):
            head += f"\n（⚠ 经备用供应商 {st['degraded_to']} 生成）"
        return head

    @mcp.tool()
    def memory_stats() -> str:
        """返回记忆库统计（卡片数/分型/后端/嵌入档位/LLM 降级状态）。"""
        st = memory.stats()
        out = (f"卡片 {st['cards']} 张（active {st['active']}），"
               f"llm={st['llm']}，embed={st['embed']}")
        if st.get("llm_status") and st["llm_status"] != "ok":
            out += f"，llm_status={st['llm_status'][:80]}"
        if st.get("degraded_to"):
            out += f"，degraded_to={st['degraded_to']}"
        return out

    @mcp.tool()
    def api_status() -> str:
        """查询 LLM/嵌入 API 可用性：限流(429, 含重置时刻)/余额不足(402)/密钥无效/
        网络不通/正常 分类诊断，并报告备用供应商是否可用。

        建议在收到任何 [API_ERROR] 后、以及每个长会话开始时调用一次；
        限流未重置前不要反复重试写操作。
        """
        try:
            r = memory.api_health()
        except Exception as exc:  # noqa: BLE001
            return _api_error_text(exc, "健康检查")
        lines = [f"LLM：{r['llm_summary']}",
                 f"备用供应商（DeepSeek）：{'✅ 可用' if r['fallback']['available'] else '⚪ 未配置'}"]
        if r.get("embed_summary"):
            lines.append(f"嵌入：{r['embed_summary']}")
        st = memory.stats()
        if st.get("degraded_to"):
            lines.append(f"当前实际使用：{st['degraded_to']}（熔断窗口内）")
        tip = {"rate_limited": "限流中：请等待重置时刻后再写入，期间写入将自动走备用或规则兜底。",
               "insufficient_balance": "余额不足：请用户充值或更换 API Key。",
               "auth_error": "密钥无效：请检查 .env 中的 Key。",
               "network_error": "网络不通：检查代理/防火墙；写入将自动降级。",
               "model_error": "模型名错误：检查 --llm-model / .env 配置。",
               "not_configured": "未配置密钥：当前为演示模式。"}.get(
                   r["llm"]["status"], "")
        if tip:
            lines.append(f"处置建议：{tip}")
        return "\n".join(lines)

    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
