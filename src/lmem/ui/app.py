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
from html import escape
from importlib.resources import files
from typing import Optional
from urllib.parse import quote

from lmem.agent_api import is_loopback_host
from lmem.network import default_loopback_proxy_environment
from lmem.ui import answer_from_facts, fact_rows

_LOGO = """<svg aria-hidden="true" width="36" height="36" viewBox="0 0 38 38" fill="#ffec24">
<path d="m1 11 18-9 18 9-18 9zm0 4 18 9 18-9v6l-18 9L1 21zm0 10 18 9 18-9v4L19 38 1 29z"/></svg>"""

_CSS = """
.gradio-container {
  --lm-yellow: #ffec24;
  --lm-cut: polygon(0 0,100% 0,100% calc(100% - 10px),calc(100% - 10px) 100%,0 100%);
  --lm-pad: clamp(16px, 4vw, 64px);
  width: 100%; min-width: 0; max-width: 1440px !important;
  padding: 0 var(--lm-pad) 36px !important;
  margin: auto;
}
.gradio-container > .main {padding: 0; min-width: 0}
gradio-app {background: linear-gradient(#1b1d20 68px, transparent 68px) no-repeat,
                        var(--body-background-fill) !important}
#lm-head .html-container, #lm-tabs .html-container {padding: 0}
#lm-head .lm-bar, .lm-brand, .lm-info {display: flex; align-items: center; gap: 14px}
#lm-head .lm-bar {height: 68px; color: #fff; justify-content: space-between; background: #1b1d20}
.lm-brand strong {font: 900 23px/1 Arial,sans-serif; letter-spacing: .08em; color: #fff}
.lm-brand span {border-left: 1px solid #565a60; padding-left: 16px; font-weight: 600}
.lm-info {font-size: 13px; min-width: 0; color: #ced1d5; gap: clamp(14px, 3vw, 40px)}
.lm-info span {min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap}
.lm-info b {color: white; margin-left: 7px; font-variant-numeric: tabular-nums}
#lm-tabs .tab-wrapper {margin: 0; padding: 0}
#lm-tabs [role=tablist] {gap: 6px; padding: 0 0 14px; background: transparent;
  border-bottom: 1px solid var(--border-color-primary)}
#lm-tabs [role=tab] {border: none; padding: 0 clamp(16px, 2.5vw, 36px); height: 44px; font-size: 15px;
  justify-content: center; background: transparent; font-weight: 600; color: var(--body-text-color);
  clip-path: var(--lm-cut)}
#lm-tabs [role=tab]:hover {background: var(--border-color-primary)}
#lm-tabs [role=tab][aria-selected=true] {color: #1b1d20; background: var(--lm-yellow); font-weight: 800}
#lm-tabs [role=tabpanel] {border: 0; padding: 16px 0 0}
#lm-tabs .lm-panel {background: var(--background-fill-primary); padding: clamp(16px, 2vw, 28px); gap: 16px}
.lm-heading {display: flex; align-items: center; gap: 14px; line-height: 1.15}
.lm-heading h2 {margin: 0; font-size: 21px; font-weight: 800; color: var(--body-text-color)}
.lm-heading span {font: 700 11px Arial,sans-serif; color: var(--body-text-color-subdued); letter-spacing: .13em}
.lm-heading:after {content: ""; flex: 1; height: 8px; opacity: .2;
  background: repeating-linear-gradient(-55deg, currentColor 0 1px, transparent 1px 5px)}
#lm-tabs .lm-action {clip-path: var(--lm-cut); min-height: 46px; font-size: 15px; font-weight: 700}
#lm-tabs .lm-primary {background: var(--lm-yellow); color: #1b1d20; border: none}
#lm-tabs .lm-primary:hover {background: #f5da00}
#lm-tabs button:focus-visible {outline: 2px solid currentColor; outline-offset: -4px}
#lm-tabs textarea:focus-visible {outline: 2px solid var(--body-text-color); outline-offset: -2px}
#lm-tabs .form {box-shadow: none; border: 0; background: transparent; gap: 16px}
#lm-tabs .form .block {padding: 0; border: 0}
#lm-tabs .table-container {overflow-x: auto}
#lm-tabs .table-wrap {min-width: 660px; --font-mono: var(--font)}
#lm-tabs .table-wrap table {font-family: var(--font); font-variant-numeric: tabular-nums}
#lm-tabs .table-wrap th {background: var(--background-fill-secondary)}
#lm-tabs .lm-short {max-width: 260px; align-self: start}
#lm-tabs textarea::placeholder {color: var(--body-text-color-subdued); opacity: .9}
#lm-tabs .lm-help p {color: var(--body-text-color-subdued); line-height: 1.75; font-size: 14px}
#lm-chat {border-width: 0; flex-grow: 1}
#lm-chat .placeholder {background-image: radial-gradient(var(--border-color-primary) .65px, transparent .8px);
  background-size: 16px 16px}
#lm-chat .lm-welcome {text-align: center; text-wrap: balance; color: var(--body-text-color-subdued);
  font-size: 14px; line-height: 1.8}
#lm-chat .lm-welcome strong {display: block; font-size: clamp(20px, 2vw, 26px); margin-bottom: 5px;
  color: var(--body-text-color); font-weight: 800}
#lm-chat .lm-welcome:before {content: ""; display: block; margin: 0 auto 12px; height: 148px;
  background: url("data:image/svg+xml,STACK") center / contain no-repeat}
#lm-tabs #lm-dates {border-top: 3px solid var(--body-text-color)}
#lm-tabs #lm-dates .form {display: grid; gap: 14px}
#lm-tabs #lm-dates .lm-help {margin-top: auto; padding-top: 12px}
@media (max-width: 800px) {
  .lm-brand span, .lm-info span:last-child {display: none}
  #lm-tabs [role=tablist] {gap: 3px; padding: 0 0 10px}
  #lm-tabs [role=tab] {font-size: 14px; padding: 0 12px}
  #lm-tabs [role=tabpanel] {padding-top: 12px}
}
@media (max-width: 540px) {
  .lm-info span:nth-child(2) {display: none}
  .lm-brand {gap: 8px}
  #lm-tabs [role=tab] {flex: 1; white-space: nowrap; padding: 0 4px; font-size: 13px}
  #lm-chat .lm-welcome:before {height: 115px}
  #lm-tabs .lm-panel {padding: 14px; gap: 12px}
  .lm-heading {gap: 9px}
  .lm-heading h2 {font-size: 18px}
}
@media (prefers-reduced-motion: reduce) {
  #lm-tabs * {transition: none !important; animation: none !important}
}
"""


def _theme(gr):
    return gr.themes.Base(
        primary_hue="neutral", secondary_hue="neutral", neutral_hue="zinc", radius_size="none",
        font=["Microsoft YaHei UI", "PingFang SC", "system-ui", "sans-serif"],
    ).set(
        body_background_fill="#f2f3f3", body_background_fill_dark="#17191b",
        background_fill_primary="#fff", background_fill_primary_dark="#232629",
        body_text_color="#1b1d20", body_text_color_subdued="#60666b",
        border_color_primary="#d7dbdd", input_shadow="none", input_shadow_focus="none",
        input_padding="12px 14px", input_text_size="15px", chatbot_text_size="15px",
        block_label_text_weight="600", block_label_text_size="14px", layout_gap="16px",
    )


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


def _source_policy(memory) -> str:
    if memory.atoms.derived_only:
        return "当前空间只存提炼后的事实，不保存会话原文。"
    minutes = memory.source_retention_minutes
    if minutes == 0:
        policy = "抽取成功后立即清除原文。"
    elif minutes is None:
        return ("记忆卡只存提炼后的事实。已选择长期保留，抽取成功或失败的原文均不设到期时间。"
                "启用按需回查时，相关历史归档也可能用于问答。")
    else:
        policy = f"抽取成功后，原文暂存 {minutes} 分钟。"
    return ("记忆卡只存提炼后的事实。" + policy + "抽取失败时，原文最多暂存 24 小时供重试。"
            "没有到期时间的历史归档不受影响。")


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

    kinds = {"profile": "画像", "atom": "原子", "fact": "事实", "note": "笔记"}
    statuses = {"active": "活跃", "manual_invalid": "已失效", "superseded": "已替代",
                "scheduled": "待生效", "forgotten": "已遗忘", "corrected": "已更正"}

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

    def _header() -> str:
        st = memory.stats()
        model = "离线规则" if st["llm"] == "mock" else st["llm"]
        return (
            f'<header class="lm-bar"><div class="lm-brand">{_LOGO}'
            '<strong>LMEM</strong><span>长期记忆系统</span></div>'
            f'<div class="lm-info"><span>空间<b>{escape(st["space"])}</b></span>'
            f'<span>记忆卡<b>{st["cards"]}</b></span>'
            f'<span>模型<b>{escape(model)}</b></span></div></header>'
        )

    def _stats_md() -> str:
        st = memory.stats()
        by_kind = "、".join(f"{kinds.get(k, k)} {v} 张" for k, v in st.get("by_kind", {}).items()) or "暂无记忆"
        address = f"http://{host}:{api_port}" if api_port else "未启用（可用 `serve --api` 启动）"
        embed = "BM25 词法检索" if st["embed"].startswith("none") else st["embed"]
        return (f"**当前空间**　{st['space']}　 /　**记忆卡**　{st['cards']} 张　 /　"
                f"**活跃**　{st['active']} 张　 /　**运行时间**　{st['uptime_s']} 秒\n\n"
                f"**记忆构成**　{by_kind}\n\n"
                f"**模型协议**　{st['llm']}　 /　**检索方式**　{embed}　 /　**REST API**　{address}")

    def _memory_table(query: str = "") -> list:
        return [[r["content"], statuses.get(r["status"], r["status"]), r["date"],
                 f'{r["memory_type_label"]} · {kinds.get(r["kind"], r["kind"])}', r["id"], r.get("score", "")]
                for r in fact_rows(memory, query, limit=20 if query.strip() else 50)]

    def refresh_table(query: str = ""):
        return _memory_table(query), _header()

    def open_library(query: str):
        # Switching tabs should not repeat a potentially billable embedding query.
        return (gr.skip(), _header()) if query.strip() else refresh_table()

    def agent_status_rows():
        return [[s["name"], s["config_path"],
                 "已接入" if s["configured"] else
                 ("已安装未接入" if s["config_exists"] else "未检测到")]
                for s in autoconfig.detect_all()]

    curl0, mcp0 = agent_snippets(host, api_port)

    # ------------------------------------------------------------ 回调

    def do_chat(message: str, as_of: str, valid_at: str, known_at: str, history: list):
        if not message.strip():
            return history, "", [], "", _header()
        axes = {field: value.strip() for field, value in (("valid_at", valid_at), ("known_at", known_at))
                if value and value.strip()}
        if as_of.strip() and axes:
            raise gr.Error("回看日期不能与事实日期或获知截止日同时使用。")
        try:
            out = answer_from_facts(memory, message.strip(), as_of.strip() or None, **axes)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": out["answer"]},
        ]
        ev_rows = [[e.get("cite"), e.get("valid_from") or e.get("date"), e.get("content") or "",
                    "\n".join(row["claim"] for row in out.get("claim_citations", [])
                              if e.get("cite") in row["citations"]), e.get("memory_type_label", "")]
                   for e in out["evidence"]]
        meta = json.dumps(out.get("meta", {}), ensure_ascii=False, indent=1)
        return history, "", ev_rows, meta, _header()

    def do_ingest(text: str, date: str):
        if not text.strip():
            return "请先粘贴会话文本。", _memory_table(), _header(), gr.skip()
        out = memory.ingest_text(text, date.strip() or None)
        msg = (f"已导入 {out['sessions']} 个会话，"
               f"新增 {out.get('cards_added', 0)} 张记忆卡，"
               f"现有 {out['cards']} 张记忆卡。")
        if out.get("info"):
            msg += f"\n\n{out['info']}"
        if out.get("warning"):
            msg += f"\n\n{out['warning']}"
        return msg, _memory_table(), _header(), gr.skip() if out.get("requires_resubmission") else ""

    def do_reset():
        memory.reset()
        return "当前空间的记忆已清空。", _memory_table(), _header()

    def load_demo():
        msg, rows, header, _ = do_ingest(DEMO_TEXT, "")
        return msg, rows, header

    def ac_connect(agent: str):
        out = autoconfig.connect(agent, env=_connection_env(memory))
        note = (f"{out['name']} 已接入，配置已写入 `{out['config_path']}`"
                f"（原配置已自动备份）。请**完全退出并重新打开**该应用后生效。")
        return note, agent_status_rows(), *agent_snippets(host, api_port)

    def ac_remove(agent: str):
        out = autoconfig.disconnect(agent)
        return out["note"], agent_status_rows(), *agent_snippets(host, api_port)

    def ac_selfcheck():
        return ("```\n" + autoconfig.selfcheck_text(
            env=_connection_env(memory)) + "\n```")

    # ------------------------------------------------------------ 界面
    def heading(zh: str, en: str):
        gr.HTML(f'<div class="lm-heading"><h2>{zh}</h2><span>// {en}</span></div>', apply_default_css=False)

    def action(label: str, *, short=False, **kwargs):
        classes = ["lm-action"]
        if short:
            classes.append("lm-short")
        if kwargs.get("variant") == "primary":
            classes.append("lm-primary")
        return gr.Button(label, elem_classes=classes, **kwargs)

    with gr.Blocks(title="LMem · 长交互式 AI 记忆系统") as demo:
        banner = gr.HTML(_header(), elem_id="lm-head", apply_default_css=False)
        with gr.Tabs(elem_id="lm-tabs", overflow_behavior="wrap"):
            with gr.Tab("对话"):
                with gr.Row(equal_height=True):
                    with gr.Column(scale=7, min_width=410, elem_classes="lm-panel"):
                        heading("记忆问答", "CHAT")
                        if memory.source_recall and memory.llm_choice.protocol != "mock":
                            gr.Markdown("仅在已有相关事实、模型明确缺少细节时，才会把有效的原文片段发给问答模型。",
                                        elem_classes="lm-help")
                        chat = gr.Chatbot(
                            label="记忆问答", show_label=False, elem_id="lm-chat", height="clamp(280px, 40vh, 520px)",
                            placeholder=('<div class="lm-welcome"><strong>想回顾哪段记忆？</strong>'
                                         '可在「导入」中添加会话或载入示例。</div>'),
                        )
                        with gr.Row(equal_height=True):
                            q = gr.Textbox(label="问题", placeholder="输入问题，回车发送",
                                           show_label=False, scale=5, min_width=138, container=False)
                            send = action("提问", variant="primary", scale=1, min_width=76)
                    with gr.Column(scale=3, min_width=268, elem_id="lm-dates", elem_classes="lm-panel"):
                        heading("查询时间", "TIME FILTER")
                        as_of = gr.Textbox(label="回看日期", placeholder="YYYY-MM-DD")
                        valid_at = gr.Textbox(label="事实日期", placeholder="YYYY-MM-DD")
                        known_at = gr.Textbox(label="获知截止日", placeholder="YYYY-MM-DD")
                        gr.Markdown("留空时查询最新记忆。若要区分事实发生的时间和系统得知的时间，"
                                    "请留空回看日期，填写后两项。",
                                    elem_classes="lm-help")
                with gr.Column(elem_classes="lm-panel"):
                    heading("引用事实", "FACTS")
                    ev = gr.Dataframe(headers=["编号", "日期", "记忆事实", "引用这条记忆的结论", "记忆类型"],
                                      show_label=False, wrap=True, interactive=False, value=[],
                                      column_widths=["8%", "15%", "34%", "31%", "12%"])
                    with gr.Accordion("查看检索详情", open=False):
                        meta = gr.Textbox(label="检索元信息", interactive=False, show_label=False, max_lines=12)
                inputs = [q, as_of, valid_at, known_at, chat]
                outputs = [chat, q, ev, meta, banner]
                send.click(do_chat, inputs, outputs)
                q.submit(do_chat, inputs, outputs)

            with gr.Tab("记忆库") as library_tab:
                with gr.Column(elem_classes="lm-panel"):
                    heading("记忆库", "MEMORIES")
                    with gr.Row(equal_height=True):
                        search = gr.Textbox(label="搜索记忆", placeholder="搜索关键词或短语",
                                            show_label=False, container=False, scale=6, min_width=138)
                        search_btn = action("搜索", variant="primary", scale=1, min_width=76)
                    table = gr.Dataframe(headers=["记忆事实", "状态", "日期", "类型", "编号", "分数"],
                                         wrap=True, value=[], interactive=False,
                                         column_widths=["34%", "10%", "14%", "16%", "17%", "9%"])
                    search.submit(refresh_table, search, [table, banner])
                    search_btn.click(refresh_table, search, [table, banner])
                    library_tab.select(open_library, search, [table, banner], show_progress="hidden")
                    with gr.Accordion("清空记忆库", open=False):
                        gr.Markdown("将永久删除当前空间的全部记忆和会话。")
                        reset_btn = action("清空当前空间", variant="stop", short=True)
                    reset_out = gr.Markdown()
                    reset_btn.click(do_reset, None, [reset_out, table, banner])

            with gr.Tab("导入"):
                with gr.Row():
                    with gr.Column(scale=7, min_width=410, elem_classes="lm-panel"):
                        heading("导入会话", "IMPORT")
                        gr.Markdown(_source_policy(memory), elem_classes="lm-help")
                        txt = gr.Textbox(lines=9, label="会话文本", placeholder="粘贴会话，以空行分隔不同会话")
                        date = gr.Textbox(label="默认会话日期（可选）", placeholder="YYYY-MM-DD")
                        imp_btn = action("导入记忆", variant="primary", short=True)
                        imp_out = gr.Markdown()
                    with gr.Column(scale=3, min_width=268, elem_classes="lm-panel"):
                        heading("示例记忆", "SAMPLE")
                        gr.Markdown("每段开头可用 `YYYY-MM-DD | 内容` 指定会话日期。\n\n"
                                    "载入示例会在当前空间写入小明的三次会话。导入后，回到「对话」提问"
                                    " *Where do I live now?*，查看回答及引用事实。", elem_classes="lm-help")
                        demo_btn = action("载入示例记忆")
                imp_btn.click(do_ingest, [txt, date], [imp_out, table, banner, txt])
                demo_btn.click(load_demo, None, [imp_out, table, banner])

            with gr.Tab("接入"):
                with gr.Column(elem_classes="lm-panel"):
                    heading("助手接入", "AGENTS")
                    gr.Markdown("接入会备份所选应用的配置，再写入当前模型及嵌入服务的 MCP 配置。"
                                "完全退出并重启应用后，即可让助手保存或检索记忆。", elem_classes="lm-help")
                    with gr.Row():
                        btn_cd = action("接入 Claude Desktop")
                        btn_cur = action("接入 Cursor")
                        btn_chk = action("运行自检")
                        btn_rm = action("解除 Claude Desktop 接入")
                    ac_msg = gr.Markdown()
                    status_table = gr.Dataframe(
                        headers=["应用", "配置文件", "状态"], wrap=True, interactive=False,
                        column_widths=["20%", "60%", "20%"], value=agent_status_rows())
                    with gr.Accordion("REST API 调用示例", open=False):
                        curl_code = gr.Code(curl0, language="shell")
                    with gr.Accordion("MCP 配置", open=False):
                        mcp_code = gr.Code(mcp0, language="json")
                        gr.Markdown(
                            "MCP 以 stdio 方式启动，命令为 `python -m lmem.mcp_server`。\n\n"
                            "手动复制时，明文密钥会替换为环境变量引用。请在助手的启动环境设置 "
                            "`LMEM_LLM_SECRET` 和 `LMEM_EMBED_SECRET`，已有 `ENV:` 引用保持原样。"
                            "点击接入按钮会直接使用已保存的密钥。\n\n"
                            "可用工具包括 `add_memory`、`search_memory`、`answer_question` 和 `memory_stats`。")
                    with gr.Accordion("OpenAI 兼容说明", open=False):
                        gr.Markdown("使用 OpenAI 协议的助手可将 `POST /chat` 注册为工具，"
                                    "或将 `POST /memory/search` 的结果加入系统提示。"
                                    "LMem 本身不提供 OpenAI Chat 端点。")
                    outputs = [ac_msg, status_table, curl_code, mcp_code]
                    btn_cd.click(ac_connect, [gr.State("claude-desktop")], outputs)
                    btn_cur.click(ac_connect, [gr.State("cursor")], outputs)
                    btn_rm.click(ac_remove, [gr.State("claude-desktop")], outputs)
                    btn_chk.click(ac_selfcheck, None, ac_msg)

            with gr.Tab("状态") as status_tab:
                with gr.Column(elem_classes="lm-panel"):
                    heading("运行状态", "STATUS")
                    stats_page = gr.Markdown(_stats_md())
                    status_tab.select(_stats_md, None, stats_page)
                    api_btn = action("检查模型与嵌入服务", variant="primary", short=True)
                    api_out = gr.Markdown()

        def _api_status_md():
            try:
                r = memory.api_health()
                fallback = "已配置" if r["fallback"]["available"] else "未配置"
                lines = [f"**主模型**　{r['llm_summary']}", f"**备用模型**　{fallback}"]
                if r.get("embed_summary"):
                    lines.append(f"**嵌入服务**　{r['embed_summary']}")
                st = memory.stats()
                if st.get("degraded_to"):
                    lines.append(f"**当前降级方式**　{st['degraded_to']}（{st.get('llm_status','')[:60]}）")
                return "\n\n".join(lines)
            except Exception as e:  # noqa: BLE001
                return f"探测失败：{e}"

        api_btn.click(_api_status_md, None, api_out)
        demo.load(_header, None, banner)

    # Reuse the bundled desktop visual without exposing any folders to the Gradio server.
    stack = files("lmem").joinpath("webui", "memory-stack.svg").read_text(encoding="utf-8")
    try:
        # Gradio uses its own HTTP client to check the local server during launch.
        with default_loopback_proxy_environment():
            demo.launch(server_name=host, server_port=port, inbrowser=True, share=share,
                        theme=_theme(gr), css=_CSS.replace("STACK", quote(stack)), footer_links=[],
                        auth=auth, show_error=not publicly_accessible, quiet=False)
    finally:
        demo.close()  # The CLI owns the borrowed memory, including its REST peer.
