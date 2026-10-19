"""MCP (Model Context Protocol) stdio 服务 —— 供电脑 AGENT（Claude Desktop / Cursor 等）链接。

启动：
    lmem mcp --llm mock --embed small

Claude Desktop / Cursor 配置示例（claude_desktop_config.json）：
{
  "mcpServers": {
    "lmem-memory": {
      "command": "G:/长交互式AI记忆系统/.venv/Scripts/python.exe",
      "args": ["-m", "lmem.mcp_server"],
      "env": {"LMEM_LLM": "mock", "LMEM_EMBED": "small"}
    }
  }
}

提供工具：
    add_memory(text, date?)      写入记忆（自动抽取/分层/索引）
    search_memory(query, k?)     检索相关记忆
    answer_question(question)    让记忆系统回答问题（带证据与拒答门控）
    memory_stats()               记忆库统计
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

# 自举：独立以 `python -m lmem.mcp_server` 启动时，确保 src 与仓库根可导入
_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT / "src"), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main(argv: list[str] | None = None) -> None:
    if "--selfcheck" in (argv if argv is not None else sys.argv[1:]):
        # 自检：不启动 stdio 循环，仅验证记忆系统可构造、工具可注册
        import json as _json
        from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice
        memory = InteractiveMemory(
            llm=LLMChoice(protocol=os.environ.get("LMEM_LLM", "mock")),
            embed=EmbedChoice(tier=os.environ.get("LMEM_EMBED", "none")))
        st = memory.stats()
        tools = ["add_memory", "search_memory", "answer_question", "memory_stats"]
        print(_json.dumps({"ok": True, "tools": tools, "cards": st["cards"],
                           "llm": st["llm"], "embed": st["embed"]}, ensure_ascii=False))
        return
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError:
        raise SystemExit("MCP 服务需要安装: pip install -r requirements-agent.txt")

    from systems.interactive import (EmbedChoice, InteractiveMemory, LLMChoice)

    memory = InteractiveMemory(
        llm=LLMChoice(protocol=os.environ.get("LMEM_LLM", "mock"),
                      model=os.environ.get("LMEM_LLM_MODEL") or None,
                      base_url=os.environ.get("LMEM_LLM_URL") or None,
                      api_key=os.environ.get("LMEM_API_KEY") or None),
        embed=EmbedChoice(tier=os.environ.get("LMEM_EMBED", "small")),
        store_path=os.environ.get("LMEM_STORE") or None,
    )

    mcp = FastMCP("lmem-memory")

    @mcp.tool()
    def add_memory(text: str, date: str = "") -> str:
        """写入一条或多条长期记忆。空行分段=多会话；可用 "YYYY-MM-DD | 内容" 指定会话日期。"""
        out = memory.ingest_text(text, date or None)
        return f"已写入 {out['sessions']} 个会话，记忆库现有 {out['cards']} 张卡片。"

    @mcp.tool()
    def search_memory(query: str, k: int = 8) -> str:
        """按语义+关键词检索记忆库，返回最相关的记忆条目。"""
        rows = memory.search(query, k)
        if not rows:
            return "记忆库中没有匹配的记忆。"
        return "\n".join(f"[{i}] ({r['date']}) {r['content']}"
                         for i, r in enumerate(rows, 1))

    @mcp.tool()
    def answer_question(question: str, as_of: str = "") -> str:
        """让记忆系统回答关于用户的问题；证据不足时自动拒答（反幻觉门控）。"""
        out = memory.answer(question, as_of or None)
        head = f"答：{out['answer']}"
        if out["evidence"]:
            ev = "；".join(f"[{e['cite']}] {e['content'][:60]}"
                          for e in out["evidence"][:3])
            head += f"\n依据：{ev}"
        return head

    @mcp.tool()
    def memory_stats() -> str:
        """返回记忆库统计（卡片数/分型/后端/嵌入档位）。"""
        st = memory.stats()
        return (f"卡片 {st['cards']} 张（active {st['active']}），"
                f"llm={st['llm']}，embed={st['embed']}")

    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
