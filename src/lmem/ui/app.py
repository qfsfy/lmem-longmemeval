"""Gradio Web GUI —— 对话 / 记忆库 / 导入 / Agent 接入 / 状态 五个标签页。

易用性设计（面向电脑小白）：
- Windows 双击 `launch/windows/lmem-web.bat`，macOS 双击 `launch/macos/LMem-Web.command`。
- 无 API 自动进 Mock 演示模式，一键载入示例记忆即可体验全部流程；
- Agent 接入页自动检测 Claude Desktop / Cursor，点一次按钮完成 MCP 配置写入
  （自动备份原配置），另有自检按钮验证服务可用。
"""

from __future__ import annotations

import json
import os
from contextlib import nullcontext
from typing import Optional

from lmem.agent_api import is_loopback_host
from lmem.network import default_loopback_proxy_environment

DEMO_TEXT = """2024-01-10 | My name is Xiaoming. I live in Beijing and I work as a software engineer. I love hiking on weekends and my favorite color is blue.

2024-03-02 | I moved to Shanghai last month. My new job is data scientist. Now I prefer red jackets, and I swapped hiking for running. I also adopted a corgi named Biscuit.

2024-05-20 | I finished reading The Three-Body Problem in two weeks. Planning a trip to Japan this summer for the cherry blossoms."""


def _connection_env(memory, *, redact_keys: bool = False) -> dict[str, str]:
    """Use the selected connection for export, including the actual store file."""
    runtime = getattr(memory, "runtime_config", None)
    if runtime is not None:
        from lmem.runtime import connection_env
        return connection_env(runtime, snapshot=runtime.overrides_applied or not runtime.config_path)
    from lmem import autoconfig
    store_path = None
    store = getattr(memory, "store", None)
    conn = getattr(store, "conn", None)
    if conn is not None:
        with getattr(store, "_lock", nullcontext()):
            databases = conn.execute("PRAGMA database_list").fetchall()
        store_path = next((row[2] for row in databases
                           if row[1] == "main" and row[2]), None)
    # Preserve the base path when the library was used without RuntimeConfig;
    # exporting the resolved database as a base would nest its space twice.
    base_path = getattr(store, "base_path", None)
    env = autoconfig.choices_to_env(memory.llm_choice, memory.embed_choice, base_path or store_path)
    env["LMEM_SPACE"] = getattr(memory, "space", "default")
    if redact_keys:
        for key, placeholder in (("LMEM_API_KEY", "LMEM_LLM_SECRET"),
                                 ("LMEM_EMBED_API_KEY", "LMEM_EMBED_SECRET")):
            if env.get(key) and not env[key].startswith("ENV:"):
                env[key] = f"ENV:{placeholder}"
    return env


def launch(memory, host: str = "127.0.0.1", port: int = 7860,
           share: bool = False, api_port: Optional[int] = None) -> None:
    username = os.environ.get("LMEM_UI_USERNAME", "").strip()
    password = os.environ.get("LMEM_UI_PASSWORD", "")
    auth = (username, password) if username and password.strip() else None
    publicly_accessible = share or not is_loopback_host(host)
    if publicly_accessible and auth is None:
        raise ValueError("Public or non-loopback Gradio requires LMEM_UI_USERNAME and LMEM_UI_PASSWORD.")

    import gradio as gr
    from lmem import autoconfig

    def agent_snippets(host: str, api_port: Optional[int]):
        base = f"http://{host}:{api_port or 8000}"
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
        # 展示与实际写入同构：复用 autoconfig.server_block（含监听 env 注入）
        mcp_cfg = json.dumps({
            "mcpServers": {"lmem-memory": autoconfig.server_block(
                env=_connection_env(memory, redact_keys=True))}
        }, ensure_ascii=False, indent=2)
        return curl, mcp_cfg

    def _stats_md() -> str:
        st = memory.stats()
        by_kind = "、".join(f"{k}×{v}" for k, v in st.get("by_kind", {}).items()) or "空"
        return (f"**记忆空间** {st.get('space', 'default')} ｜ "
                f"**记忆卡** {st['cards']} 张（active {st['active']}）｜ 分型：{by_kind}\n\n"
                f"**LLM** {st['llm']} ｜ **嵌入** {st['embed']} ｜ 运行 {st.get('uptime_s', 0)}s")

    def _memory_table(query: str = "") -> list:
        """管理视图（design §8.3）：显式 include_invalid=True（可见失效/遗忘卡，
        状态来自 card_status 统一派生，禁止 bool(valid_to) 推断 forgotten）。"""
        if query.strip():
            rows = memory.search(query, 20, include_invalid=True)
            return [[r["id"], r["kind"], r["date"], r["content"][:160],
                     r.get("status", "active"), r["score"]]
                    for r in rows]
        cards = memory.store.all_cards()
        return [[c.id, c.kind, c.valid_from, c.content[:160], c.card_status, ""]
                for c in cards[-50:]][::-1]

    def refresh_table(query: str = ""):
        return _memory_table(query)

    def agent_status_rows():
        return [[s["name"], s["config_path"],
                 "✅ 已接入" if s["configured"] else
                 ("⚠️ 已安装未接入" if s["config_exists"] else "⚪ 未检测到")]
                for s in autoconfig.detect_all()]

    curl0, mcp0 = agent_snippets(host, api_port)
    st = memory.stats()
    llm_badge = ("🧪 Mock 演示模式（无 API 也能完整体验）"
                 if st["llm"] == "mock" else f"🟢 LLM: {st['llm']}")
    emb_badge = f"🧬 嵌入: {st['embed']}"
    api_badge = (f"🔌 REST: http://127.0.0.1:{api_port}" if api_port
                 else "🔌 REST: 未启用（serve --api 开启）")
    wizard_md = (
        "### 👋 欢迎使用 LMem！三步开始管理你的长期记忆：\n"
        "**① 载入示例记忆**（「导入记忆」页 → ⬇️ 载入示例记忆）　"
        "**② 连接你的 AGENT**（「Agent 接入」页 → 一键接入 Claude Desktop / Cursor）　"
        "**③ 开始对话**，或直接在 AGENT 里说「帮我记住……」") if st["cards"] == 0 else ""

    # ------------------------------------------------------------ 回调

    def do_chat(message: str, as_of: str, valid_at: str, known_at: str, history: list):
        if not message.strip():
            return history, "", "", "", _stats_md()
        axes = {field: value.strip() for field, value in (("valid_at", valid_at), ("known_at", known_at))
                if value and value.strip()}
        try:
            out = memory.answer(message.strip(), as_of.strip() or None, **axes)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": out["answer"]},
        ]
        ev_rows = [[e.get("cite"), e.get("valid_from") or e.get("date"), (e.get("content") or "")[:120],
                    "\n".join(row["claim"] for row in out.get("claim_citations", [])
                              if e.get("cite") in row["citations"])]
                   for e in out.get("evidence", [])]
        meta = json.dumps(out.get("meta", {}), ensure_ascii=False, indent=1)
        return history, "", ev_rows, meta, _stats_md()

    def do_ingest(text: str, date: str):
        if not text.strip():
            return "⚠️ 请先粘贴会话文本。", _memory_table(), _stats_md()
        out = memory.ingest_text(text, date.strip() or None)
        # P2-9：成功提示后展示 info/warning（落库口径 atoms_added）
        msg = (f"✅ 已导入 {out['sessions']} 个会话，"
               f"落库 {out.get('atoms_added', out.get('atoms', 0))} 条原子，"
               f"记忆库现有 {out['cards']} 张卡片。")
        if out.get("info"):
            msg += f"\nℹ️ {out['info']}"
        if out.get("warning"):
            msg += f"\n⚠️ {out['warning']}"
        return msg, _memory_table(), _stats_md()

    def do_reset():
        memory.reset()
        return "🗑️ 记忆库已清空。", _memory_table()

    def load_demo():
        msg, _, _ = do_ingest(DEMO_TEXT, "")
        return DEMO_TEXT, msg, _stats_md()

    def ac_connect(agent: str):
        out = autoconfig.connect(agent, env=_connection_env(memory))
        note = (f"✅ {out['name']} 接入成功！配置已写入 `{out['config_path']}`"
                f"（原配置已自动备份）。请**完全退出并重新打开**该应用后生效。")
        return note, agent_status_rows(), *agent_snippets(host, api_port)

    def ac_remove(agent: str):
        out = autoconfig.disconnect(agent)
        return out["note"], agent_status_rows(), *agent_snippets(host, api_port)

    def ac_selfcheck():
        return ("```\n" + autoconfig.selfcheck_text(
            env=_connection_env(memory)) + "\n```")

    # ------------------------------------------------------------ 界面
    with gr.Blocks(title="LMem · 长交互式AI记忆系统") as demo:
        gr.Markdown(
            f"# 🧠 LMem · 长交互式AI记忆系统\n"
            f"{llm_badge}　{emb_badge}　{api_badge}")
        stats_md = gr.Markdown(_stats_md())
        if wizard_md:
            gr.Markdown(wizard_md)
        with gr.Tabs():
            with gr.Tab("💬 对话"):
                chat = gr.Chatbot(height=380,
                                  label="与记忆系统对话（证据不足会自动拒答）")
                with gr.Row():
                    q = gr.Textbox(placeholder="例如：Where do I live now?",
                                   show_label=False, scale=5, autofocus=True)
                    as_of = gr.Textbox(label="as-of（可选，YYYY-MM-DD）", scale=2)
                    send = gr.Button("提问", variant="primary", scale=1)
                with gr.Accordion("按事实日期和获知日期查询", open=False):
                    with gr.Row():
                        valid_at = gr.Textbox(label="事实日期", placeholder="YYYY-MM-DD")
                        known_at = gr.Textbox(label="获知截止日", placeholder="YYYY-MM-DD")
                    gr.Markdown("使用这两个日期时，请留空 as-of。仅填事实日期可用最新记忆回看当时。")
                gr.Markdown("**引用证据**")
                ev = gr.Dataframe(headers=["编号", "日期", "记忆内容", "引用这条记忆的结论"], wrap=True)
                meta = gr.Textbox(label="检索元信息", interactive=False)
                send.click(do_chat, [q, as_of, valid_at, known_at, chat], [chat, q, ev, meta, stats_md])
                q.submit(do_chat, [q, as_of, valid_at, known_at, chat], [chat, q, ev, meta, stats_md])

            with gr.Tab("🧠 记忆库"):
                search = gr.Textbox(label="搜索记忆", placeholder="关键词/短语后回车")
                table = gr.Dataframe(headers=["id", "kind", "日期", "内容", "状态", "分数"],
                                     wrap=True, value=_memory_table())
                with gr.Row():
                    search2_btn = gr.Button("🔍 搜索")
                    reset_btn = gr.Button("🗑️ 清空记忆库", variant="stop")
                search.submit(refresh_table, search, table)
                search2_btn.click(refresh_table, search, table)
                reset_btn.click(do_reset, None, [stats_md, table])

            with gr.Tab("📥 导入记忆"):
                gr.Markdown("粘贴会话文本：**空行分段=多会话**；可用 `YYYY-MM-DD | 内容` 前缀指定日期。"
                            "系统将自动抽取语义原子并建立双层记忆。")
                txt = gr.Textbox(lines=10, label="会话文本")
                date = gr.Textbox(label="默认会话日期（可选，YYYY-MM-DD）")
                with gr.Row():
                    imp_btn = gr.Button("导入", variant="primary")
                    demo_btn = gr.Button("⬇️ 载入示例记忆", variant="primary")
                imp_out = gr.Markdown()
                imp_btn.click(do_ingest, [txt, date], [imp_out, table, stats_md])
                demo_btn.click(load_demo, None, [txt, imp_out, stats_md])

            with gr.Tab("🔌 Agent 接入"):
                gr.Markdown(
                    "### 电脑 AGENT 一键接入\n"
                    "自动检测你机器上的 AGENT 应用，点一次按钮即把记忆系统注册进它的 MCP 配置"
                    "（自动备份原配置）。接入后，在 AGENT 里直接说「帮我记住……」"
                    "「我之前说过什么？」即可管理长期记忆。")
                status_table = gr.Dataframe(
                    headers=["AGENT", "配置文件", "状态"], wrap=True,
                    value=agent_status_rows())
                with gr.Accordion("① REST API（curl 示例，可复制）", open=True):
                    curl_code = gr.Code(curl0, language="shell")
                with gr.Accordion("② MCP 配置（等效写入内容，可复制）", open=True):
                    mcp_code = gr.Code(mcp0, language="json")
                    gr.Markdown(
                        "MCP 以 stdio 方式启动：`python -m lmem.mcp_server`\n"
                        "显示的配置使用当前连接与嵌入设置。明文密钥会替换成环境变量引用；"
                        "手动复制时请在 AGENT 的启动环境设置 `LMEM_LLM_SECRET` / "
                        "`LMEM_EMBED_SECRET`，已有 `ENV:` 引用保持原样。"
                        "一键接入会直接使用当前保存的密钥。\n"
                        "提供工具：`add_memory` / `search_memory` / `answer_question` / `memory_stats`")
                with gr.Accordion("③ OpenAI 兼容说明", open=False):
                    gr.Markdown(
                        "记忆系统本身不模拟 OpenAI Chat 端点；AGENT 若走 OpenAI 协议，"
                        "推荐把 `POST /chat` 当作工具调用（等价 function calling），"
                        "或在 AGENT 的系统提示中注入 `POST /memory/search` 的检索结果。")
                with gr.Row():
                    btn_cd = gr.Button("🔗 一键接入 Claude Desktop")
                    btn_cur = gr.Button("🔗 一键接入 Cursor")
                    btn_chk = gr.Button("🩺 运行自检")
                    btn_rm = gr.Button("解除接入")
                ac_msg = gr.Markdown()
                outputs = [ac_msg, status_table, curl_code, mcp_code]
                btn_cd.click(ac_connect, [gr.State("claude-desktop")], outputs)
                btn_cur.click(ac_connect, [gr.State("cursor")], outputs)
                btn_rm.click(ac_remove, [gr.State("claude-desktop")], outputs)
                btn_chk.click(ac_selfcheck, None, ac_msg)

            with gr.Tab("⚙️ 状态"):
                api_btn = gr.Button("🔌 检查 API 可用性（限流/余额/网络分类 + 降级链）")
                api_out = gr.Markdown()
                stats_page = gr.Markdown(_stats_md())
                demo.load(_stats_md, None, stats_page)

        def _api_status_md():
            try:
                r = memory.api_health()
                lines = [f"**LLM**：{r['llm_summary']}",
                         f"**备用供应商**：{'✅ DeepSeek（主端点失败自动切换，熔断 5 分钟）' if r['fallback']['available'] else '⚪ 未配置'}"]
                if r.get("embed_summary"):
                    lines.append(f"**嵌入端点**：{r['embed_summary']}")
                st = memory.stats()
                if st.get("degraded_to"):
                    lines.append(f"⚠ **当前降级态**：{st['degraded_to']}（{st.get('llm_status','')[:60]}）")
                return "\n".join(lines)
            except Exception as e:  # noqa: BLE001
                return f"探测失败：{e}"

        api_btn.click(_api_status_md, None, api_out)
        demo.load(_stats_md, None, stats_md)

    try:
        # Gradio uses its own HTTP client to check the local server during launch.
        with default_loopback_proxy_environment():
            demo.launch(server_name=host, server_port=port, inbrowser=True, share=share,
                        auth=auth, show_error=not publicly_accessible, quiet=False)
    finally:
        demo.close()  # The CLI owns the borrowed memory, including its REST peer.
