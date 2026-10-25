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
    delete_memory(card_id)       删除单卡（先确认）
    set_memory_validity(id, a)   手动失效/恢复单卡（双时间轴入口）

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
                 "memory_stats", "api_status", "delete_memory",
                 "set_memory_validity"]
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
        """把一切"用户可通过配置解决"的失败翻译成 agent 可读、可转述的
        诊断文本（分类 + 具体配置建议）。绝不静默吞错。

        设计约定（2026-10-22 泛化）：返回前缀 [API_ERROR:分类]；
        agent 应将建议部分原样转告用户。分类覆盖：限流/余额/密钥/模型名/
        嵌入服务/配置缺失/网络/未知。
        """
        from systems.interactive import InteractiveMemory
        cls = type(exc).__name__
        msg = str(exc)
        detail = msg[:160]
        st = memory.stats()
        degraded = st.get("degraded_to", "")

        def _wrap(kind: str, advice: str) -> str:
            extra = f"（已自动降级 {degraded}，本次{action}可能仍部分成功）" if degraded else ""
            return (f"[API_ERROR:{kind}] {cls}: {detail}{extra}\n"
                    f"建议（请转告用户）：{advice}")

        # 嵌入服务类（GPU 服务未启动 / 档位不可用）
        if "嵌入服务未启动" in msg or "embed" in cls.lower():
            return _wrap("嵌入服务",
                         "两种解决方式任选：① 运行 scripts/start_embed_server.bat"
                         "（4B）或 start_embed8b_server.bat（8B）后重试；"
                         "② 告知用户改用 --embed small（CPU 降级档）或 --embed auto。")
        # 余额不足
        if "402" in msg or "balance" in msg.lower() or "Insufficient" in msg:
            return _wrap("余额不足",
                         "API 账户余额不足：请用户充值或更换 API Key（.env / 连接配置）。"
                         "期间写入会自动走备用供应商或规则兜底。")
        # 限流
        if "429" in msg or "RateLimit" in cls or "1308" in msg:
            reset = ""
            import re as _re
            m = _re.search(r"(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2})?)", msg)
            if m:
                reset = f"重置时刻约 {m.group(1)}。"
            return _wrap("限流",
                         f"端点限流中，{reset}可调用 api_status 查看实时状态；"
                         "等待重置前不要连续重试写操作，期间写入自动走备用/规则兜底。")
        # 认证
        if "401" in msg or "403" in msg or "auth" in cls.lower() or "Unauthorized" in msg:
            return _wrap("密钥无效",
                         "API Key 无效或过期：请检查 .env / 连接配置中的密钥"
                         "（支持 ENV:变量名 引用），修正后重启系统。")
        # 模型名/参数
        if "400" in msg or "model" in msg.lower()[:80] and "not" in msg.lower():
            return _wrap("模型或参数错误",
                         "模型名可能不被端点支持：请用户在新建连接时点「查询模型」"
                         "获取可用列表，或改用端点默认模型（DeepSeek→deepseek-chat，"
                         "智谱→glm-5.3-flash）。")
        # 未配置
        if "未配置" in msg or "not_configured" in msg or "ZHIPU_EMBED_KEY" in msg:
            return _wrap("配置缺失", str(exc)[:200] + "——请用户在 .env 中补上对应配置。")
        # 网络/连接（含可降级的 infra 族）
        if InteractiveMemory._is_infra_error(exc):
            return _wrap("限流或连接失败",
                         "调用 api_status 查看端点状态；检查网络/代理；稍后重试。"
                         "写入会自动降级（备用供应商→规则情景卡）。")
        # 未知
        return _wrap("未知错误",
                     "调用 api_status 诊断；检查输入与连接配置；"
                     "若持续出现请把上方错误信息反馈给用户/开发者。")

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
        return "\n".join(
            f"[{i}] (id={r['id']}{' · 已失效' if r.get('valid_to') else ''} "
            f"{r['date']}) {r['content']}"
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
    def delete_memory(card_id: str) -> str:
        """删除指定 id 的记忆卡（id 可从 search_memory 返回或 memory_stats 查询获得）。

        用于用户要求"忘掉某条记忆"或纠正错误记忆；删除不可恢复，请先向用户确认。
        """
        try:
            ok = memory.delete_card(card_id)
        except Exception as exc:  # noqa: BLE001
            return _api_error_text(exc, "删除")
        return (f"已删除记忆卡 {card_id}。" if ok
                else f"未找到 id 为 {card_id} 的记忆卡。")

    @mcp.tool()
    def set_memory_validity(card_id: str, active: bool) -> str:
        """手动失效（active=false，保留历史可 as-of 查询）或恢复一张记忆卡。

        用户说"这件事已经不对了/不再是事实"时优先用失效而非删除——历史仍可追溯。
        """
        try:
            ok = memory.set_card_validity(card_id, active)
        except Exception as exc:  # noqa: BLE001
            return _api_error_text(exc, "失效/恢复")
        return (f"记忆卡 {card_id} 已{'恢复为生效' if active else '标记为失效（历史保留）'}。"
                if ok else f"未找到 id 为 {card_id} 的记忆卡。")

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
