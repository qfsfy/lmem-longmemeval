"""Gradio Web GUI —— 对话 / 记忆库 / 导入 / Agent 接入 / 状态 五个标签页。

易用性设计：
- `lmem serve` 一条命令起全套：GUI + REST AGENT 端点并行；
- 无 API 时自动进入 Mock 演示模式，一键载入示例记忆即可体验全部流程；
- 每次回答展示证据与检索元信息，可解释可审计；
- Agent 接入页给出 REST / MCP / OpenAI 兼容三种链接方式的可复制配置。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

DEMO_TEXT = """2024-01-10 | My name is Xiaoming. I live in Beijing and I work as a software engineer. I love hiking on weekends and my favorite color is blue.

2024-03-02 | I moved to Shanghai last month. My new job is data scientist. Now I prefer red jackets, and I swapped hiking for running. I also adopted a corgi named Biscuit.

2024-05-20 | I finished reading The Three-Body Problem in two weeks. Planning a trip to Japan this summer for the cherry blossoms."""


def launch(memory, host: str = "127.0.0.1", port: int = 7860,
           share: bool = False, api_port: Optional[int] = None) -> None:
    import gradio as gr

    st = memory.stats()
    llm_badge = (f"🧪 Mock 演示模式（--llm mock 或未检测到密钥）"
                 if st["llm"] == "mock" else f"🟢 LLM: {st['llm']}")
    emb_badge = f"🧬 嵌入: {st['embed']}"
    api_badge = (f"🔌 REST: http://127.0.0.1:{api_port}" if api_port
                 else "🔌 REST: 未启用（--api 开启）")

    # ------------------------------------------------------------ 回调

    def do_chat(message: str, as_of: str, history: list):
        if not message.strip():
            return history, "", "", ""
        out = memory.answer(message.strip(), as_of.strip() or None)
        history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": out["answer"]},
        ]
        ev_rows = [[e.get("cite"), e.get("date"), (e.get("content") or "")[:120]]
                   for e in out.get("evidence", [])]
        meta = json.dumps(out.get("meta", {}), ensure_ascii=False, indent=1)
        return history, gr.update(value=""), ev_rows, meta

    def do_ingest(text: str, date: str):
        if not text.strip():
            return "⚠️ 请先粘贴会话文本。", _memory_table()
        out = memory.ingest_text(text, date.strip() or None)
        return (f"✅ 已导入 {out['sessions']} 个会话，记忆库现有 {out['cards']} 张卡片。"
                f"（含语义原子/情景句/助手笔记）"), _memory_table()

    def _memory_table(query: str = "") -> list:
        if query.strip():
            rows = memory.search(query, 20)
            return [[r["id"], r["kind"], r["date"], r["content"][:160], r["score"]]
                    for r in rows]
        cards = memory.store.all_cards()
        return [[c.id, c.kind, c.valid_from, c.content[:160], ""]
                for c in cards[-50:]][::-1]

    def refresh_table(query: str):
        return _memory_table(query)

    def do_reset():
        memory.reset()
        return "🗑️ 记忆库已清空。", _memory_table()

    def load_demo():
        return DEMO_TEXT, do_ingest(DEMO_TEXT, "")[0]

    def agent_snippets(host: str, api_port: int):
        base = f"http://{host}:{api_port}"
        curl = (
            f"# 写入记忆\n"
            f"curl -X POST {base}/memory/add -H \"Content-Type: application/json\" "
            f"-d '{{\"text\": \"I adopted a corgi named Biscuit.\", \"date\": \"2024-05-01\"}}'\n\n"
            f"# 检索记忆\n"
            f"curl -X POST {base}/memory/search -H \"Content-Type: application/json\" "
            f"-d '{{\"query\": \"pets\", \"k\": 5}}'\n\n"
            f"# 向记忆系统提问\n"
            f"curl -X POST {base}/chat -H \"Content-Type: application/json\" "
            f"-d '{{\"question\": \"What pets do I have?\"}}'"
        )
        mcp_cfg = json.dumps({
            "mcpServers": {
                "lmem-memory": {
                    "command": sys.executable.replace("\\", "/"),
                    "args": ["-m", "lmem.mcp_server"],
                    "env": {"LMEM_LLM": memory.stats()["llm"],
                            "LMEM_EMBED": memory.stats()["embed"]},
                    "cwd": str(Path.cwd()).replace("\\", "/"),
                }
            }
        }, ensure_ascii=False, indent=2)
        return curl, mcp_cfg

    # ------------------------------------------------------------ 界面
    with gr.Blocks(title="LMem · 长交互式AI记忆系统") as demo:
        gr.Markdown(
            f"# 🧠 LMem · 长交互式AI记忆系统\n"
            f"{llm_badge}　{emb_badge}　{api_badge}　"
            f"📚 记忆卡 {st['cards']} 张")
        with gr.Tabs():
            with gr.Tab("💬 对话"):
                chat = gr.Chatbot(height=380,
                                  label="与记忆系统对话（证据不足会自动拒答）")
                with gr.Row():
                    q = gr.Textbox(placeholder="例如：Where do I live now?",
                                   show_label=False, scale=5, autofocus=True)
                    as_of = gr.Textbox(label="as-of（可选，YYYY-MM-DD）", scale=2)
                    send = gr.Button("提问", variant="primary", scale=1)
                gr.Markdown("**引用证据**")
                ev = gr.Dataframe(headers=["cite", "日期", "内容"], wrap=True)
                meta = gr.Textbox(label="检索元信息", interactive=False)
                send.click(do_chat, [q, as_of, chat], [chat, q, ev, meta])
                q.submit(do_chat, [q, as_of, chat], [chat, q, ev, meta])

            with gr.Tab("🧠 记忆库"):
                with gr.Row():
                    stats_md = gr.Markdown(_stats_md(memory))
                    reset_btn = gr.Button("🗑️ 清空记忆库", variant="stop")
                search = gr.Textbox(label="搜索记忆", placeholder="关键词/短语后回车")
                table = gr.Dataframe(headers=["id", "kind", "日期", "内容", "分数"],
                                     wrap=True, value=_memory_table())
                search.submit(refresh_table, search, table)
                reset_btn.click(do_reset, None, [stats_md, table])

            with gr.Tab("📥 导入记忆"):
                gr.Markdown("粘贴会话文本：**空行分段=多会话**；可用 `YYYY-MM-DD | 内容` 前缀指定日期。"
                            "系统将自动抽取语义原子并建立双层记忆。")
                txt = gr.Textbox(lines=10, label="会话文本")
                date = gr.Textbox(label="默认会话日期（可选，YYYY-MM-DD）")
                with gr.Row():
                    imp_btn = gr.Button("导入", variant="primary")
                    demo_btn = gr.Button("载入示例记忆")
                imp_out = gr.Markdown()
                imp_btn.click(do_ingest, [txt, date], [imp_out, table])
                demo_btn.click(load_demo, None, [txt, imp_out])

            with gr.Tab("🔌 Agent 接入"):
                gr.Markdown(
                    "### 电脑 AGENT 链接方式\n"
                    "三种标准方式把本记忆系统接入你的 AGENT / 工具链：\n"
                    "**① REST API** —— 任何能发 HTTP 的 AGENT/脚本；\n"
                    "**② MCP** —— Claude Desktop / Cursor 等支持 Model Context Protocol 的客户端；\n"
                    "**③ OpenAI 兼容** —— 端点协议说明。")
                with gr.Accordion("① REST API（curl 示例，可复制）", open=True):
                    curl_box, mcp_box = agent_snippets(host, api_port or 8000)
                    gr.Code(curl_box, language="shell")
                with gr.Accordion("② MCP 配置（claude_desktop_config.json / Cursor）", open=True):
                    gr.Code(mcp_box, language="json")
                    gr.Markdown(
                        f"MCP 以 stdio 方式启动：`{sys.executable} -m lmem.mcp_server`\n"
                        f"提供工具：`add_memory` / `search_memory` / `answer_question` / `memory_stats`")
                with gr.Accordion("③ OpenAI 兼容说明", open=False):
                    gr.Markdown(
                        "记忆系统本身不模拟 OpenAI Chat 端点；AGENT 若走 OpenAI 协议，"
                        "推荐做法是：AGENT 侧把 `POST /chat` 当作工具调用（等价 function calling），"
                        "或在 AGENT 的系统提示中注入 `GET /stats` 与 `POST /memory/search` 的检索结果。")

            with gr.Tab("⚙️ 状态"):
                gr.Markdown(lambda: _stats_md(memory))

        demo.load(lambda: _stats_md(memory), None, stats_md)

    def _stats_md_local():
        return _stats_md(memory)

    import gradio as _g  # noqa: F401
    demo.launch(server_name=host, server_port=port, inbrowser=True, share=share,
                show_error=True, quiet=False)


def _stats_md(memory) -> str:
    st = memory.stats()
    by_kind = "、".join(f"{k}×{v}" for k, v in st.get("by_kind", {}).items()) or "空"
    return (f"**记忆卡** {st['cards']} 张（active {st['active']}）｜ 分型：{by_kind}\n\n"
            f"**LLM** {st['llm']} ｜ **嵌入** {st['embed']} ｜ 运行 {st.get('uptime_s', 0)}s")
