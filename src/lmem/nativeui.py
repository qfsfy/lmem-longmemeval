"""Windows 原生 UI（tkinter，标准库零依赖）—— LMem 桌面应用 v2。

v2 美观与易用性升级：
- 高 DPI 感知（文字不再发虚）+ 统一现代浅色主题（卡片式、accent 蓝、斑马纹表格）
- 对话流：时间戳 + 说话人着色 + 用户消息气泡底色；Ctrl+L 清屏
- 易用性：示例记忆一键载入、建议问题快捷条、双击记忆卡看全文详情、
  搜索结果计数、窗口大小位置记忆、帮助菜单直达说明书/命令手册
启动：LMem桌面版.bat（或 .venv\\Scripts\\python -m lmem.nativeui）
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import queue
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, scrolledtext, ttk
from typing import Optional

from lmem import autoconfig

# ---------------------------------------------------------------- 主题
C = {
    "bg": "#eef1f5", "card": "#ffffff", "border": "#dfe3ea",
    "text": "#1f2328", "muted": "#6b7280",
    "accent": "#2563eb", "accent_hi": "#e8f0fe",
    "green": "#1a7f37", "green_hi": "#e6f4ea",
    "red": "#cf222e", "gray_hi": "#f2f4f7",
    "user_bubble": "#e8f0fe", "row_alt": "#f7f9fc",
}
FONT = "Microsoft YaHei UI"
MONO = "Consolas"
_STATE_FILE = Path("runs") / "ui_state.json"

DEMO_TEXT = """2024-01-10 | My name is Xiaoming. I live in Beijing and I work as a software engineer. I love hiking on weekends and my favorite color is blue.

2024-03-02 | I moved to Shanghai last month. My new job is data scientist. Now I prefer red jackets, and I swapped hiking for running. I also adopted a corgi named Biscuit.

2024-05-20 | I finished reading The Three-Body Problem in two weeks. Planning a trip to Japan this summer for the cherry blossoms."""
SUGGESTED = ["我现在住在哪里？", "我以前住在哪里？", "我养了什么宠物？", "我最近读过什么书？"]


def _enable_dpi_awareness() -> None:
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:  # noqa: BLE001
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:  # noqa: BLE001 - 非 Windows 优雅跳过
        pass


class LmemApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("LMem · 长交互式AI记忆系统")
        root.minsize(900, 600)
        self._restore_geometry()
        self.memory = None
        self.q: "queue.Queue[tuple]" = queue.Queue()
        self._busy_dots = 0
        self._build_style()
        self._build_header()
        self._build_toolbar()
        self._build_tabs()
        self._build_statusbar()
        self._welcome_chat()
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        root.after(120, self._poll)

    # ---------------------------------------------------------------- 样式
    def _build_style(self) -> None:
        st = ttk.Style(self.root)
        try:
            st.theme_use("clam")
        except Exception:  # noqa: BLE001
            pass
        base = (FONT, 10)
        st.configure(".", background=C["bg"], foreground=C["text"], font=base)
        st.configure("Card.TFrame", background=C["card"])
        st.configure("CardFlat.TFrame", background=C["card"], relief="solid",
                     borderwidth=1)
        for w in ("TLabel",):
            st.configure(w, background=C["card"], foreground=C["text"])
        st.configure("Muted.TLabel", foreground=C["muted"], background=C["card"])
        st.configure("Title.TLabel", font=(FONT, 16, "bold"))
        st.configure("Sub.TLabel", foreground=C["muted"], font=(FONT, 10))
        st.configure("H2.TLabel", font=(FONT, 11, "bold"))
        st.configure("TButton", padding=(10, 5),
                     background=C["card"], foreground=C["text"])
        st.map("TButton", background=[("active", C["gray_hi"])])
        st.configure("Primary.TButton", background=C["accent"],
                     foreground="#ffffff", font=(FONT, 10, "bold"), padding=(14, 5))
        st.map("Primary.TButton",
               background=[("active", "#1d4ed8"), ("disabled", "#9db8f0")],
               foreground=[("disabled", "#eef1f5")])
        st.configure("Danger.TButton", foreground=C["red"])
        st.configure("TEntry", fieldbackground="#ffffff", padding=4)
        st.configure("TCombobox", fieldbackground="#ffffff", padding=3)
        st.configure("TNotebook", background=C["bg"], borderwidth=0)
        st.configure("TNotebook.Tab", padding=(16, 7), font=(FONT, 10))
        st.map("TNotebook.Tab",
               background=[("selected", C["card"])],
               foreground=[("selected", C["accent"])])
        st.configure("Treeview", background="#ffffff", fieldbackground="#ffffff",
                     rowheight=30, font=base)
        st.configure("Treeview.Heading", font=(FONT, 10, "bold"),
                     background=C["gray_hi"])
        st.map("Treeview", background=[("selected", C["accent_hi"])],
               foreground=[("selected", C["text"])])

    # ---------------------------------------------------------------- 头部
    def _build_header(self) -> None:
        head = ttk.Frame(self.root, style="Card.TFrame", padding=(16, 10))
        head.pack(fill="x")
        left = ttk.Frame(head, style="Card.TFrame")
        left.pack(side="left")
        ttk.Label(left, text="🧠 LMem", style="Title.TLabel").pack(side="left")
        ttk.Label(left, text="  长交互式AI记忆系统", style="Sub.TLabel").pack(
            side="left", pady=(4, 0))
        self.var_dot = tk.StringVar(value="⚪ 未启动")
        self.lbl_dot = ttk.Label(head, textvariable=self.var_dot, style="Sub.TLabel",
                                 font=(FONT, 10, "bold"))
        self.lbl_dot.pack(side="right")

    # ---------------------------------------------------------------- 工具栏
    def _build_toolbar(self) -> None:
        bar = ttk.Frame(self.root, style="Card.TFrame", padding=(16, 8))
        bar.pack(fill="x")
        bar.config(style="Card.TFrame")
        ttk.Label(bar, text="LLM 协议").pack(side="left")
        self.var_llm = tk.StringVar(value="mock（无API）")
        ttk.Combobox(bar, textvariable=self.var_llm, width=17, state="readonly",
                     values=["mock（无API）", "openai（智谱/DeepSeek）", "anthropic"]
                     ).pack(side="left", padx=(4, 14))
        ttk.Label(bar, text="嵌入档位").pack(side="left")
        self.var_embed = tk.StringVar(value="qwen4b（GPU 4B · 默认）")
        ttk.Combobox(bar, textvariable=self.var_embed, width=20, state="readonly",
                     values=["qwen4b（GPU 4B · 默认）", "qwen8b（GPU 8B · 最佳分）",
                             "small（CPU 降级）", "auto（探测）", "none（纯词法）"]
                     ).pack(side="left", padx=(4, 14))
        self.btn_start = ttk.Button(bar, text="▶  启动系统 (Alt+S)",
                                    style="Primary.TButton", command=self._start)
        self.btn_start.pack(side="left")
        ttk.Label(bar, text="切换协议/档位后需重新启动（记忆不丢）",
                  style="Muted.TLabel").pack(side="left", padx=12)
        self.root.bind("<Alt-s>", lambda e: self._start())
        self.root.bind("<Alt-S>", lambda e: self._start())

    def _tier(self) -> str:
        return {"qwen4b（GPU 4B · 默认）": "qwen4b", "qwen8b（GPU 8B · 最佳分）": "qwen8b",
                "small（CPU 降级）": "small", "auto（探测）": "auto",
                "none（纯词法）": "none"}[self.var_embed.get()]

    def _protocol(self) -> str:
        v = self.var_llm.get()
        return "mock" if v.startswith("mock") else (
            "openai" if v.startswith("openai") else "anthropic")

    def _start(self) -> None:
        if self.memory is not None:
            if not messagebox.askyesno("重启系统", "系统已在运行，重启以应用新配置？"):
                return
        from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice
        from lmem.cli import _load_env_file
        _load_env_file()
        self.btn_start.config(state="disabled")
        self.set_status("启动中", busy=True)

        def work():
            try:
                mem = InteractiveMemory(
                    llm=LLMChoice(protocol=self._protocol()),
                    embed=EmbedChoice(tier=self._tier()),
                    store_path="runs/interactive.sqlite3")
                self.q.put(("started", mem))
            except Exception as e:  # noqa: BLE001
                self.q.put(("start_failed", str(e)))

        threading.Thread(target=work, daemon=True).start()

    # ---------------------------------------------------------------- 页签
    def _build_tabs(self) -> None:
        self.nb = ttk.Notebook(self.root, padding=6)
        self.nb.pack(fill="both", expand=True, padx=10, pady=(4, 2))
        self._tab_chat()
        self._tab_memory()
        self._tab_agent()

    def _card(self, parent: ttk.Notebook | ttk.Frame) -> ttk.Frame:
        outer = ttk.Frame(parent, padding=1, style="CardFlat.TFrame")
        inner = ttk.Frame(outer, padding=10, style="Card.TFrame")
        inner.pack(fill="both", expand=True)
        return outer, inner

    # ---------- 对话页 ----------
    def _tab_chat(self) -> None:
        f = ttk.Frame(self.nb, padding=(4, 4))
        self.nb.add(f, text="  💬  对话  ")
        outer, inner = self._card(f)
        inner.pack(fill="both", expand=True)
        self.chat = scrolledtext.ScrolledText(
            inner, wrap="word", state="disabled", bd=0, highlightthickness=0,
            background="#ffffff", font=(FONT, 10), padx=12, pady=8)
        self.chat.pack(fill="both", expand=True)
        for tag, fg, bg, font in (
                ("t", C["muted"], "#ffffff", (FONT, 8)),
                ("you", C["accent"], C["user_bubble"], (FONT, 10, "bold")),
                ("you_t", C["text"], C["user_bubble"], (FONT, 10)),
                ("bot", C["green"], "#ffffff", (FONT, 10, "bold")),
                ("bot_t", C["text"], "#ffffff", (FONT, 10)),
                ("ev", C["muted"], "#ffffff", (FONT, 9)),
                ("sys", "#9a6700", "#fff8c5", (FONT, 9))):
            self.chat.tag_config(tag, foreground=fg, background=bg, font=font,
                                 lmargin1=2, lmargin2=2)
        self.chat.tag_config("you_t", spacing1=1, spacing3=4)
        self.chat.tag_config("you", spacing1=4)
        self.chat.tag_config("you_t", lmargin1=14)
        self.chat.tag_config("you", lmargin1=14)
        # 建议问题快捷条
        chips = ttk.Frame(inner, style="Card.TFrame")
        chips.pack(fill="x", pady=(6, 0))
        ttk.Label(chips, text="试试：", style="Muted.TLabel").pack(side="left")
        for s in SUGGESTED:
            b = ttk.Button(chips, text=s, command=lambda s=s: (self.ent_q.delete(0, "end"),
                                                              self.ent_q.insert(0, s),
                                                              self._ask()))
            b.pack(side="left", padx=3)
        row = ttk.Frame(inner, style="Card.TFrame")
        row.pack(fill="x", pady=(8, 0))
        self.ent_q = ttk.Entry(row, font=(FONT, 11))
        self.ent_q.pack(side="left", fill="x", expand=True, ipady=4)
        self.ent_q.bind("<Return>", lambda e: self._ask())
        ttk.Label(row, text="  as-of", style="Muted.TLabel").pack(side="left")
        self.ent_asof = ttk.Entry(row, width=11)
        self.ent_asof.pack(side="left", padx=(3, 4))
        self.btn_ask = ttk.Button(row, text="提问 ↵", style="Primary.TButton",
                                  command=self._ask, state="disabled")
        self.btn_ask.pack(side="left")
        self.root.bind("<Control-l>", lambda e: self._clear_chat())

    # ---------- 记忆库页 ----------
    def _tab_memory(self) -> None:
        f = ttk.Frame(self.nb, padding=(4, 4))
        self.nb.add(f, text="  🧠  记忆库  ")
        outer, inner = self._card(f)
        outer.pack(fill="both", expand=True)
        r = ttk.Frame(inner, style="Card.TFrame"); r.pack(fill="x")
        self.ent_search = ttk.Entry(r)
        self.ent_search.pack(side="left", fill="x", expand=True, ipady=2)
        self.ent_search.bind("<Return>", lambda e: self._refresh_table())
        ttk.Button(r, text="🔍 搜索", command=self._refresh_table).pack(
            side="left", padx=5)
        self.lbl_count = ttk.Label(r, text="", style="Muted.TLabel")
        self.lbl_count.pack(side="left", padx=6)
        ttk.Button(r, text="🗑 清空记忆库", style="Danger.TButton",
                   command=self._reset).pack(side="right")
        cols = ("id", "kind", "date", "content")
        self.tree = ttk.Treeview(inner, columns=cols, show="headings", height=8)
        for c, w, t in zip(cols, (84, 76, 96, 560),
                           ("ID", "类型", "日期", "内容（双击查看全文）")):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="w")
        self.tree.pack(fill="both", expand=True, pady=6)
        self.tree.bind("<Double-1>", self._card_detail)
        imp = ttk.LabelFrame(inner, text=" 导入记忆 ", padding=8)
        imp.pack(fill="x")
        self.txt_add = tk.Text(imp, height=4, font=(FONT, 10), bd=0,
                               highlightthickness=1,
                               highlightbackground=C["border"], padx=8, pady=6)
        self.txt_add.pack(fill="x")
        hint = ttk.Frame(imp); hint.pack(fill="x", pady=(5, 0))
        ttk.Label(hint, text="一段=一个会话，空行分段；行首可加 “2024-05-01 | ” 指定日期",
                  style="Muted.TLabel").pack(side="left")
        self.btn_add = ttk.Button(hint, text="📥 导入", style="Primary.TButton",
                                  command=self._add, state="disabled")
        self.btn_add.pack(side="right")
        ttk.Button(hint, text="⬇️ 载入示例记忆", command=self._load_demo
                   ).pack(side="right", padx=6)

    # ---------- Agent 页 ----------
    def _tab_agent(self) -> None:
        f = ttk.Frame(self.nb, padding=(4, 4))
        self.nb.add(f, text="  🔌  Agent 接入  ")
        outer, inner = self._card(f)
        outer.pack(fill="both", expand=True)
        ttk.Label(inner, text="接入后可直接对 Claude / Cursor 说：\n"
                              "“帮我记住我下周三看牙医”“我之前说过养什么宠物吗？”",
                  style="Sub.TLabel", justify="left").pack(anchor="w", pady=(0, 6))
        acols = ("agent", "status", "path")
        self.tree_agent = ttk.Treeview(inner, columns=acols, show="headings", height=3)
        for c, w, t in zip(acols, (140, 110, 520), ("AGENT", "状态", "配置文件")):
            self.tree_agent.heading(c, text=t)
            self.tree_agent.column(c, width=w, anchor="w")
        self.tree_agent.pack(fill="x")
        rb = ttk.Frame(inner, style="Card.TFrame"); rb.pack(fill="x", pady=8)
        ttk.Button(rb, text="🔗 一键接入 Claude Desktop",
                   command=lambda: self._connect("claude-desktop")).pack(side="left", padx=3)
        ttk.Button(rb, text="🔗 一键接入 Cursor",
                   command=lambda: self._connect("cursor")).pack(side="left", padx=3)
        ttk.Button(rb, text="🔄 刷新状态", command=self._refresh_agents).pack(
            side="left", padx=3)
        ttk.Button(rb, text="🩺 运行自检", command=self._selfcheck).pack(
            side="left", padx=3)
        self.txt_agent = scrolledtext.ScrolledText(
            inner, height=7, state="disabled", bd=0, highlightthickness=0,
            background="#fbfcfe", font=(MONO, 9), padx=10, pady=6)
        self.txt_agent.pack(fill="both", expand=True)

    # ---------------------------------------------------------------- 状态栏
    def _build_statusbar(self) -> None:
        bar = ttk.Frame(self.root, padding=(12, 5))
        bar.pack(fill="x", side="bottom")
        self.var_status = tk.StringVar(value="选择协议与嵌入档位后点「启动系统」")
        ttk.Label(bar, textvariable=self.var_status, foreground=C["muted"]).pack(
            side="left")
        mb = tk.Menu(self.root)
        m_help = tk.Menu(mb, tearoff=0)
        m_help.add_command(label="使用说明书", command=lambda: self._open_doc(
            "docs/使用说明书.md"))
        m_help.add_command(label="命令手册", command=lambda: self._open_doc(
            "docs/命令手册.md"))
        m_help.add_separator()
        m_help.add_command(label="关于 LMem", command=lambda: messagebox.showinfo(
            "关于", "LMem 长交互式AI记忆系统\nLongMemEval Oracle 0.922（智谱口径）\n"
            "github.com/qfsfy/lmem-longmemeval"))
        mb.add_cascade(label="帮助", menu=m_help)
        self.root.config(menu=mb)

    @staticmethod
    def _open_doc(rel: str) -> None:
        p = Path(rel)
        if p.exists():
            os.startfile(p)  # type: ignore[attr-defined] # Windows
        else:
            messagebox.showinfo("提示", f"未找到 {rel}（仓库内查看 docs/ 目录）")

    def set_status(self, text: str, busy: bool = False) -> None:
        self._busy = busy
        self._status_base = text
        self.var_status.set(text + ("…" if busy else ""))

    # ---------------------------------------------------------------- 队列轮询
    def _poll(self) -> None:
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "started":
                    self.memory = payload
                    st = self.memory.stats()
                    self.btn_ask.config(state="normal")
                    self.btn_add.config(state="normal")
                    self.btn_start.config(state="normal")
                    self.var_dot.set(f"🟢 llm={st['llm']} · embed={st['embed']}")
                    self.set_status(f"记忆卡 {st['cards']} 张 · 就绪")
                    self._refresh_table()
                    self._refresh_agents()
                    self._chat_sys(f"系统就绪（{st['llm']} / {st['embed']}，"
                                   f"记忆卡 {st['cards']} 张）。直接提问，或在「记忆库」页"
                                   "点「⬇️ 载入示例记忆」快速体验。")
                    self.ent_q.focus_set()
                elif kind == "start_failed":
                    self.btn_start.config(state="normal")
                    self.set_status("启动失败")
                    messagebox.showerror("启动失败", payload)
                elif kind == "answer":
                    ans, ev = payload
                    self._chat_bot(ans, ev)
                    self.btn_ask.config(state="normal")
                    self.set_status(f"记忆卡 {self.memory.stats()['cards']} 张 · 就绪")
                    self.ent_q.focus_set()
                elif kind == "ingested":
                    self._chat_sys(payload)
                    self._refresh_table()
                    self.btn_add.config(state="normal")
        except queue.Empty:
            pass
        if getattr(self, "_busy", False):
            self._busy_dots = (self._busy_dots + 1) % 4
            self.var_status.set(self._status_base + "·" * self._busy_dots)
        self.root.after(150, self._poll)

    # ---------------------------------------------------------------- 动作
    def _ask(self) -> None:
        if not self.memory:
            messagebox.showinfo("提示", "请先在顶部点「启动系统」")
            return
        qtext = self.ent_q.get().strip()
        if not qtext:
            return
        self.ent_q.delete(0, "end")
        self._chat_you(qtext)
        self.btn_ask.config(state="disabled")
        self.set_status("思考中", busy=True)
        as_of = self.ent_asof.get().strip() or None

        def work():
            try:
                out = self.memory.answer(qtext, as_of)
                self.q.put(("answer", (out["answer"], out.get("evidence", []))))
            except Exception as e:  # noqa: BLE001
                self.q.put(("answer", (f"调用失败：{e}", [])))

        threading.Thread(target=work, daemon=True).start()

    def _add(self) -> None:
        if not self.memory:
            return
        text = self.txt_add.get("1.0", "end").strip()
        if not text:
            return
        self.btn_add.config(state="disabled")

        def work():
            try:
                out = self.memory.ingest_text(text)
                self.q.put(("ingested", f"已导入 {out['sessions']} 个会话，"
                            f"现有 {out['cards']} 张记忆卡"))
            except Exception as e:  # noqa: BLE001
                self.q.put(("ingested", f"导入失败：{e}"))

        threading.Thread(target=work, daemon=True).start()
        self.txt_add.delete("1.0", "end")

    def _load_demo(self) -> None:
        if not self.memory:
            messagebox.showinfo("提示", "请先「启动系统」")
            return
        self.txt_add.delete("1.0", "end")
        self.txt_add.insert("1.0", DEMO_TEXT)

        def work():
            try:
                out = self.memory.ingest_text(DEMO_TEXT)
                self.q.put(("ingested", f"示例记忆已载入（{out['cards']} 张卡）。"
                            "去「对话」页问问看！"))
            except Exception as e:  # noqa: BLE001
                self.q.put(("ingested", f"载入失败：{e}"))

        threading.Thread(target=work, daemon=True).start()

    def _reset(self) -> None:
        if not self.memory or not messagebox.askyesno("确认", "清空整个记忆库？"):
            return
        self.memory.reset()
        self._refresh_table()
        self._chat_sys("记忆库已清空。")

    def _refresh_table(self) -> None:
        for i in self.tree.get_children():
            self.tree.delete(i)
        if not self.memory:
            self.lbl_count.config(text="")
            return
        query = self.ent_search.get().strip()
        rows = (self.memory.search(query, 50) if query else
                [{"id": c.id, "kind": c.kind, "date": c.valid_from,
                  "content": c.content} for c in
                 self.memory.store.all_cards()[-50:]][::-1])
        kind_cn = {"profile": "画像", "atom": "原子", "fact": "事实", "note": "笔记"}
        for n, r in enumerate(rows):
            iid = self.tree.insert("", "end", values=(
                r["id"], kind_cn.get(r["kind"], r["kind"]), r["date"],
                r["content"][:90]))
            if n % 2 == 1:
                self.tree.item(iid, tags=("alt",))
        self.tree.tag_configure("alt", background=C["row_alt"])
        total = self.memory.stats()["cards"]
        self.lbl_count.config(text=f"{len(rows)} / {total} 张")

    def _card_detail(self, _e) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        _, kind, date, _ = self.tree.item(sel[0], "values")
        cid = self.tree.item(sel[0], "values")[0]
        card = self.memory.store.get(cid) if self.memory else None
        win = tk.Toplevel(self.root)
        win.title(f"记忆卡 {cid}")
        win.geometry("560x300")
        body = scrolledtext.ScrolledText(win, wrap="word", font=(FONT, 10), padx=10,
                                         pady=8, bd=0)
        body.pack(fill="both", expand=True)
        if card:
            body.insert("end", f"类型：{kind}    日期：{date}    "
                          f"生效期：{card.valid_from}"
                          f"{' → ' + card.valid_to + '（已失效）' if card.valid_to else '（有效）'}\n"
                          f"会话：{card.session_id or '-'}\n\n{card.content}")
        else:
            body.insert("end", "卡片详情不可用")
        body.config(state="disabled")

    def _refresh_agents(self) -> None:
        for i in self.tree_agent.get_children():
            self.tree_agent.delete(i)
        for n, s in enumerate(autoconfig.detect_all()):
            flag = "✅ 已接入" if s["configured"] else (
                "⚠️ 未接入" if s["config_exists"] else "⚪ 未检测到")
            iid = self.tree_agent.insert("", "end", values=(s["name"], flag,
                                                            s["config_path"]))
            if n % 2 == 1:
                self.tree_agent.item(iid, tags=("alt",))
        self.tree_agent.tag_configure("alt", background=C["row_alt"])

    def _connect(self, agent: str) -> None:
        llm = self.memory.stats()["llm"] if self.memory else "mock"
        try:
            out = autoconfig.connect(agent, llm=llm)
            self._append_area(self.txt_agent,
                              f"✅ {out['name']} 接入成功\n   配置：{out['config_path']}\n"
                              f"   备份：{out.get('backup', '（新文件）')}\n"
                              f"   ⚠️ 请完全退出并重新打开 {out['name']} 后生效。\n")
        except Exception as e:  # noqa: BLE001
            self._append_area(self.txt_agent, f"❌ 接入失败：{e}\n")
        self._refresh_agents()

    def _selfcheck(self) -> None:
        self._append_area(self.txt_agent, autoconfig.selfcheck_text(
            llm="mock", embed="none") + "\n")

    # ---------------------------------------------------------------- 对话渲染
    def _ts(self) -> str:
        return _dt.datetime.now().strftime("%H:%M:%S")

    def _welcome_chat(self) -> None:
        self._append_raw("欢迎使用 LMem 🧠\n", ("bot",))
        self._append_raw("1. 顶部选择协议与嵌入档位 → 「▶ 启动系统」\n"
                         "2. 「记忆库」页点「⬇️ 载入示例记忆」\n"
                         "3. 回到本页提问（Enter 发送，Ctrl+L 清屏）\n",
                         ("t",))

    def _chat_you(self, text: str) -> None:
        self._append_raw(f"[{self._ts()}] 你\n", ("you",), ("you_t",))
        self._append_raw(text + "\n", ("you_t",))

    def _chat_bot(self, ans: str, ev: list) -> None:
        self._append_raw(f"[{self._ts()}] LMem\n", ("bot",), ("bot_t",))
        self._append_raw(ans + "\n", ("bot_t",))
        if ev:
            top = "  ".join(f"[{e['cite']}]{e['content'][:38]}" for e in ev[:3])
            self._append_raw(f"依据 {top}\n", ("ev",))

    def _chat_sys(self, text: str) -> None:
        self._append_raw(text + "\n", ("sys",))

    def _append_raw(self, text: str, *tags: tuple) -> None:
        self.chat.config(state="normal")
        first, *rest = tags
        self.chat.insert("end", text, first)
        self.chat.see("end")
        self.chat.config(state="disabled")

    def _clear_chat(self) -> None:
        self.chat.config(state="normal")
        self.chat.delete("1.0", "end")
        self.chat.config(state="disabled")
        self._welcome_chat()

    @staticmethod
    def _append_area(widget: scrolledtext.ScrolledText, text: str) -> None:
        widget.config(state="normal")
        widget.insert("end", text)
        widget.see("end")
        widget.config(state="disabled")

    # ---------------------------------------------------------------- 窗口状态
    def _restore_geometry(self) -> None:
        geo = None
        try:
            if _STATE_FILE.exists():
                geo = json.loads(_STATE_FILE.read_text(encoding="utf-8")).get("geometry")
        except (json.JSONDecodeError, OSError):
            pass
        self.root.geometry(geo or "1000x700")

    def _on_close(self) -> None:
        try:
            _STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
            _STATE_FILE.write_text(json.dumps({"geometry": self.root.geometry()}),
                                   encoding="utf-8")
        except OSError:
            pass
        self.root.destroy()


import threading  # noqa: E402  (保持与 v1 相同的延迟导入位置)


def main() -> None:
    _enable_dpi_awareness()
    root = tk.Tk()
    app = LmemApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
