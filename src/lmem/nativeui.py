# -*- coding: utf-8 -*-
"""Windows 原生 UI（tkinter，标准库零依赖）—— LMem 桌面应用 v3。

v3 视觉与能力升级（工业操作台风格）：
- 终末地风格界面：左侧深色命令栏 + 三色条 + 黄色强调 + 切角按钮 + 细线分区，
  组件库见 lmem.eftheme；系统「减少动态效果」开启时自动关闭全部动效。
- 连接页：多协议 API 配置档（OpenAI 兼容 / Anthropic / Mock）+ 预设模板 +
  自定义 Base URL / 模型 / 密钥（支持 ENV:VAR 引用，不落明文）+ 连接测试。
- 接入页：一键接入 Claude Code / Claude Desktop / Cursor / Codex CLI /
  OpenCode / Trae / ZCode + 任意自定义 mcp.json 路径（见 lmem.autoconfig）。
- 对话 / 记忆库 / 导入体验沿用 v2 全部能力（示例记忆、检索、as-of 提问、
  双击看卡、窗口状态记忆）。

启动：LMem桌面版.bat（或 .venv\\Scripts\\python -m lmem.nativeui）
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from lmem import apiprofiles, autoconfig, eftheme as ef
from lmem.apiprofiles import Profile

_ROOT = Path(__file__).resolve().parents[2]
_STORE = _ROOT / "runs" / "interactive.sqlite3"
_STATE_FILE = _ROOT / "runs" / "ui_state.json"

DEMO_TEXT = """2024-01-10 | My name is Xiaoming. I live in Beijing and I work as a software engineer. I love hiking on weekends and my favorite color is blue.

2024-03-02 | I moved to Shanghai last month. My new job is data scientist. Now I prefer red jackets, and I swapped hiking for running. I also adopted a corgi named Biscuit.

2024-05-20 | I finished reading The Three-Body Problem in two weeks. Planning a trip to Japan this summer for the cherry blossoms."""
SUGGESTED = ["我现在住在哪里？", "我以前住在哪里？", "我养了什么宠物？",
             "我最近读过什么书？"]
KIND_CN = {"profile": "画像", "atom": "原子", "fact": "事实", "note": "笔记"}


def _enable_dpi_awareness() -> None:
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:  # noqa: BLE001
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:  # noqa: BLE001 - 非 Windows 优雅跳过
        pass


# ================================================================ 应用
class LmemApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("LMem · 长交互式AI记忆系统")
        root.minsize(1020, 680)
        root.configure(background=ef.LIGHT["paper"])
        self._restore_geometry()

        # 状态
        self.memory = None
        self.q: "queue.Queue[tuple]" = queue.Queue()
        self.qa_count = 0
        self.ingest_sessions = 0
        self._t0 = None
        try:  # 先加载 .env，首次运行的默认连接才能读到密钥
            from lmem.cli import _load_env_file
            _load_env_file()
        except Exception:  # noqa: BLE001
            pass
        self.profiles, self.active_name, self.embed_tier = apiprofiles.load_profiles()
        if not self.profiles:
            p = apiprofiles.default_profile()
            self.profiles = [p]
            self.active_name = p.name
        if self.active_name not in {p.name for p in self.profiles}:
            self.active_name = self.profiles[0].name

        # 布局骨架：命令栏 + 内容区 + 状态栏
        self.nav = ef.SideNav(
            root,
            items=[("overview", "OVERVIEW", "总览"),
                   ("records", "RECORDS", "记忆库"),
                   ("link", "CONNECTION", "连接"),
                   ("agents", "CHANNELS", "接入")],
            on_select=self._switch_page)
        self.nav.pack(side="left", fill="y")
        # 命令栏仪表：记忆构成（真实 by_kind 计数，启动后刷新）
        self.dial = ef.Dial(self.nav.dial_slot, size=112,
                            title_en="COMPOSITION", title_cn="记忆构成")
        self.dial.pack(anchor="w")
        self._build_statusbar()          # 先占住底边，再放内容区（pack 顺序）
        self.body = tk.Frame(root, background=ef.LIGHT["paper"])
        self.body.pack(side="left", fill="both", expand=True)

        self.pages: dict[str, tk.Frame] = {}
        self._page_overview()
        self._page_records()
        self._page_link()
        self._page_agents()

        self.nav.select(getattr(self, "_saved_page", "overview"))
        self._refresh_profiles()          # 首屏即显示当前连接与配置档列表
        self._refresh_stats()
        self._welcome_chat()

        root.protocol("WM_DELETE_WINDOW", self._on_close)
        root.after(150, self._poll)
        root.after(1000, self._tick_clock)
        root.bind("<Alt-s>", lambda e: self._start())
        root.bind("<Alt-S>", lambda e: self._start())

    # ------------------------------------------------------------ 状态栏
    def _build_statusbar(self) -> None:
        bar = tk.Frame(self.root, background=ef.LIGHT["paper"])
        bar.pack(side="bottom", fill="x")
        ef.Rule(bar).pack(fill="x")
        row = tk.Frame(bar, background=ef.LIGHT["paper"])
        row.pack(fill="x", padx=16, pady=6)
        self._busy_flag = tk.Canvas(row, width=10, height=10,
                                    highlightthickness=0, bd=0,
                                    background=ef.LIGHT["paper"])
        self.var_status = tk.StringVar(value="选择连接与嵌入档位后点「启动系统」")
        tk.Label(row, textvariable=self.var_status, font=ef.f_cn(9),
                 fg=ef.LIGHT["ink2"], background=ef.LIGHT["paper"]).pack(
            side="left")
        self.status_right = ef.field_label(row, [], size=9)
        self.status_right.pack(side="right")
        self._links_frame = row

        def _doc(rel: str):
            p = _ROOT / rel
            if p.exists():
                os.startfile(p)  # type: ignore[attr-defined] # Windows
            else:
                self.set_status(f"未找到 {rel}（仓库内查看 docs/ 目录）")

        for label, rel in (("使用说明书", "docs/使用说明书.md"),
                           ("命令手册", "docs/命令手册.md")):
            ef.ChamferButton(row, text=label, kind="ghost", small=True,
                             command=lambda r=rel: _doc(r)).pack(
                side="right", padx=(6, 0))

    def set_status(self, text: str, busy: bool = False) -> None:
        self._status_base = text
        self._busy = busy
        self.var_status.set(text + (" …" if busy else ""))
        if hasattr(self, "_busy_flag"):   # 忙碌 = 一小块强调黄（醒目提醒）
            if busy:
                self._busy_flag.delete("all")
                self._busy_flag.create_rectangle(0, 0, 10, 10,
                                                 fill=ef.LIGHT["signal"],
                                                 outline="")
                self._busy_flag.pack(side="left", padx=(0, 8))
            else:
                self._busy_flag.delete("all")
                self._busy_flag.pack_forget()

    def _tick_clock(self) -> None:
        self.status_right.configure(
            text=" │ ".join([_dt.date.today().strftime("%Y.%m.%d"), "LMEM v3"]))
        if self.memory is not None:   # 轻量计数（避免每秒全量物化所有卡片）
            try:
                c = self.memory.store.counts()
                self.kb_cards.set(str(c["cards"]), f"active {c['active']}")
                self.kb_sessions.set(str(c["sessions"]), "全部会话")
                self.nav.set_stats(f"{c['cards']}",
                                   f"记忆卡 {c['cards']} │ 问答 {self.qa_count}")
            except Exception:  # noqa: BLE001 - 窗口销毁竞态时静默跳过
                pass
        self.root.after(1000, self._tick_clock)

    # ------------------------------------------------------------ 页面切换
    def _switch_page(self, key: str) -> None:
        for k, page in self.pages.items():
            page.pack_forget()
        self.pages[key].pack(fill="both", expand=True)
        self._current_page = key
        if key == "records":
            self._refresh_records()
        elif key == "agents":
            self._refresh_agents()

    # ================================================================ 总览
    def _page_overview(self) -> None:
        p = tk.Frame(self.body, background=ef.LIGHT["paper"])
        self.pages["overview"] = p
        wrap = tk.Frame(p, background=ef.LIGHT["paper"])
        wrap.pack(fill="both", expand=True, padx=28, pady=18)

        # 区头 + 启动按钮（右侧操作区在标题行内）
        hdr = ef.SectionHeader(wrap, "OVERVIEW", "总览")
        self.chip_state = ef.StatusChip(hdr.right, "未启动", "off")
        self.chip_state.pack(side="right", padx=(10, 0))
        self.btn_start = ef.ChamferButton(
            hdr.right, text="启动系统", en_label="START", kind="primary",
            command=self._start)
        self.btn_start.pack(side="right")

        # 看板行（真实数字；最后一列朝中心切左上角）。
        # 布局修正：下方组件删除后整体偏上——看板行上下留白加大压回视觉重心
        kb = tk.Frame(wrap, background=ef.LIGHT["paper"])
        kb.pack(fill="x", pady=(26, 14))
        self.kb_cards = ef.Kanban(kb, "CARDS", "记忆卡", big_size=30,
                                  height=104, width=300)
        self.kb_cards.pack(side="left", fill="both", expand=True, padx=(0, 10))
        self.kb_sessions = ef.Kanban(kb, "SESSIONS", "会话", big_size=30,
                                     height=104, width=260)
        self.kb_sessions.pack(side="left", fill="both", expand=True,
                              padx=(0, 10))
        right_col = tk.Frame(kb, background=ef.LIGHT["paper"])
        right_col.pack(side="left", fill="both", expand=True)
        self.kb_backend = ef.Kanban(right_col, "BACKEND", "当前后端",
                                    big_size=15, height=66, width=240,
                                    cut_corner="tl")
        self.kb_backend.pack(fill="x")
        self.kb_qa = ef.Kanban(right_col, "THIS SESSION", "本会话问答",
                               big_size=15, height=66, width=240,
                               cut_corner="tl")
        self.kb_qa.pack(fill="x", pady=(10, 0))

        # 未启动引导
        self.quick_banner = ef.Banner(wrap)
        self.quick_banner.label.configure(wraplength=620)
        self.quick_banner.show(
            "三步开始：① 「连接」页选择或新建 API 连接 → ② 本页点「启动系统」"
            " → ③ 「记忆库」页点「载入示例记忆」，然后回来提问。无 API 也能用："
            "默认连接即离线演示。")

        # 对话：建议问题条 + 输入行固定在底部（先 pack），对话流占余下空间
        chips = tk.Frame(wrap, background=ef.LIGHT["paper"])
        chips.pack(side="bottom", fill="x", pady=(6, 0))
        tk.Label(chips, text="试试：", font=ef.f_cn(9),
                 fg=ef.LIGHT["ink2"], background=ef.LIGHT["paper"]).pack(side="left")
        for q in ("我现在住在哪里？", "我养了什么宠物？",
                  "我以前住在哪里？", "项目背景是什么？"):
            ef.ChamferButton(chips, text=q, kind="ghost",
                             command=lambda q=q: (self.ent_q.delete(0, "end"),
                                                  self.ent_q.insert(0, q),
                                                  self._ask())).pack(
                side="left", padx=(4, 0))
        row = tk.Frame(wrap, background=ef.LIGHT["paper"])
        row.pack(side="bottom", fill="x", pady=(8, 0))
        self.ent_q = ef.styled_entry(row, font=ef.f_cn(11))
        self.ent_q.pack(side="left", fill="x", expand=True, ipady=6)
        self.ent_q.bind("<Return>", lambda e: self._ask())
        tk.Label(row, text="AS-OF", font=ef.f_wide(8, "bold"),
                 fg=ef.LIGHT["ink2"],
                 background=ef.LIGHT["paper"]).pack(side="left", padx=(10, 4))
        self.ent_asof = ef.styled_entry(row, width=11)
        self.ent_asof.pack(side="left", padx=(0, 8))
        self.btn_ask = ef.ChamferButton(row, text="提问", en_label="ASK",
                                        kind="primary", command=self._ask)
        self.btn_ask.pack(side="left")
        self.btn_ask.set_enabled(False)

        chips = tk.Frame(wrap, background=ef.LIGHT["paper"])
        chips.pack(side="bottom", fill="x", pady=(8, 0))
        ef.field_label(chips, ["试试"], size=9).pack(side="left", padx=(0, 8))
        for s in SUGGESTED:
            ef.ChamferButton(chips, text=s, kind="chip", small=True,
                             command=lambda s=s: self._ask_text(s)).pack(
                side="left", padx=(0, 6))

        ef.SectionHeader(wrap, "DIALOG", "对话", pady=(14, 0))
        self.chat = tk.Text(
            wrap, wrap="word", state="disabled", bd=0, highlightthickness=0,
            background=ef.LIGHT["paper"], font=ef.f_cn(10), height=6,
            padx=4, pady=8, spacing1=2, spacing3=6)
        self.chat.pack(fill="both", expand=True, pady=(8, 0))
        for tag, fg, font in (
                ("ts", ef.LIGHT["ink2"], ef.f_en(9)),
                ("field", ef.LIGHT["ink2"], ef.f_cn(9)),
                ("name", ef.LIGHT["ink"], ef.f_cn(9, "bold")),
                ("body", ef.LIGHT["ink"], ef.f_cn(10)),
                ("ev", ef.LIGHT["ink2"], ef.f_cn(9)),
                ("sys", ef.LIGHT["ink2"], ef.f_cn(9))):
            self.chat.tag_config(tag, foreground=fg, font=font,
                                 lmargin1=2, lmargin2=2)
        self.chat.tag_config("field", spacing1=6)
        self.root.bind("<Control-l>", lambda e: self._clear_chat())

    # ================================================================ 记忆库
    def _page_records(self) -> None:
        p = tk.Frame(self.body, background=ef.LIGHT["paper"])
        self.pages["records"] = p
        wrap = tk.Frame(p, background=ef.LIGHT["paper"])
        wrap.pack(fill="both", expand=True, padx=28, pady=18)

        hdr = ef.SectionHeader(wrap, "RECORDS", "记忆库")
        self.lbl_rcount = ef.field_label(hdr.right, [], size=9)
        self.lbl_rcount.pack(side="right")

        # 工具行
        bar = tk.Frame(wrap, background=ef.LIGHT["paper"])
        bar.pack(fill="x", pady=(12, 8))
        self.ent_search = ef.styled_entry(bar)
        self.ent_search.pack(side="left", fill="x", expand=True, ipady=4)
        self.ent_search.bind("<Return>", lambda e: self._refresh_records())
        ef.ChamferButton(bar, text="搜索", en_label="SEARCH", kind="default",
                         command=self._refresh_records).pack(side="left",
                                                             padx=(8, 16))
        ef.ChamferButton(bar, text="清空记忆库", en_label="RESET",
                         kind="danger", small=True,
                         command=self._reset).pack(side="right")

        # 列表 + 空状态
        self.list = ef.ScrollList(wrap, height=300)
        self.list.pack(fill="both", expand=True)
        self.empty_records = tk.Frame(wrap, background=ef.LIGHT["panel"])
        ef.Rule(self.empty_records).pack(fill="x")
        empty_inner = tk.Frame(self.empty_records, background=ef.LIGHT["panel"])
        empty_inner.pack(fill="x", padx=14, pady=12)
        hatch = tk.Canvas(empty_inner, width=72, height=10,
                          highlightthickness=0, bd=0,
                          background=ef.LIGHT["panel"])
        hatch.pack(side="left", padx=(0, 10))
        ef.draw_hatch(hatch, 0, 0, 72, 10)
        tk.Label(empty_inner,
                 text="这里会列出你的每一条记忆：导入会话后自动生成编号、日期与内容。",
                 font=ef.f_cn(10), fg=ef.LIGHT["ink2"],
                 background=ef.LIGHT["panel"]).pack(side="left")

        # 导入
        ef.SectionHeader(wrap, "IMPORT", "导入", pady=(14, 0))
        self.txt_add = ef.styled_text(wrap, height=4)
        self.txt_add.pack(fill="x", pady=(10, 6))
        hint = tk.Frame(wrap, background=ef.LIGHT["paper"])
        hint.pack(fill="x")
        ef.field_label(hint, ["一段 = 一个会话，空行分段",
                              '行首可加 "2024-05-01 | " 指定日期'], size=9
                       ).pack(side="left")
        self.btn_demo = ef.ChamferButton(hint, text="载入示例记忆",
                                         kind="default", small=True,
                                         command=self._load_demo)
        self.btn_demo.pack(side="right", padx=(6, 0))
        self.btn_add = ef.ChamferButton(hint, text="导入", en_label="IMPORT",
                                        kind="primary", command=self._add)
        self.btn_add.pack(side="right")
        self.btn_add.set_enabled(False)

    # ================================================================ 连接
    def _page_link(self) -> None:
        p = tk.Frame(self.body, background=ef.LIGHT["paper"])
        self.pages["link"] = p
        wrap = tk.Frame(p, background=ef.LIGHT["paper"])
        wrap.pack(fill="both", expand=True, padx=28, pady=18)

        hdr = ef.SectionHeader(wrap, "CONNECTION", "连接")
        self.lbl_active = ef.field_label(hdr.right, [], size=9)
        self.lbl_active.pack(side="right")

        self.link_banner = ef.Banner(wrap)
        bar = tk.Frame(wrap, background=ef.LIGHT["paper"])
        bar.pack(fill="x", pady=(12, 8))
        ef.ChamferButton(bar, text="新建连接", en_label="NEW", kind="primary",
                         command=lambda: self._edit_profile(None)).pack(
            side="left")
        ef.ChamferButton(bar, text="测试连接", en_label="TEST", kind="default",
                         command=self._test_connection).pack(side="left",
                                                             padx=(10, 0))
        ef.ChamferButton(bar, text="API 可用性", en_label="API STATUS",
                         kind="default",
                         command=self._check_api).pack(side="left", padx=(10, 0))

        ef.SectionHeader(wrap, "PROFILES", "连接配置", pady=(10, 0))
        # 可滚动：配置档再多也不会挤出屏幕
        self.profile_list = ef.ScrollList(wrap, height=250)
        self.profile_list.pack(fill="both", expand=True, pady=(10, 4))

        ef.SectionHeader(wrap, "EMBEDDING", "嵌入档位", pady=(12, 0))
        erow = tk.Frame(wrap, background=ef.LIGHT["paper"])
        erow.pack(fill="x", pady=(10, 4))
        labels = [lbl for _, lbl in apiprofiles.EMBED_TIERS]
        self.var_embed = tk.StringVar(
            value=next((lbl for t, lbl in apiprofiles.EMBED_TIERS
                        if t == self.embed_tier), labels[0]))
        cb = ttk.Combobox(erow, textvariable=self.var_embed, state="readonly",
                          values=labels, width=42, style="EF.TCombobox",
                          font=ef.f_cn(9))
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", self._pick_embed)
        ef.field_label(erow, ["切换后需重新「启动系统」，记忆不丢"], size=9
                       ).pack(side="left", padx=12)

    # ================================================================ 接入
    def _page_agents(self) -> None:
        p = tk.Frame(self.body, background=ef.LIGHT["paper"])
        self.pages["agents"] = p
        wrap = tk.Frame(p, background=ef.LIGHT["paper"])
        wrap.pack(fill="both", expand=True, padx=28, pady=18)

        hdr = ef.SectionHeader(wrap, "CHANNELS", "一键接入")
        self.lbl_agent_count = ef.field_label(hdr.right, [], size=9)
        self.lbl_agent_count.pack(side="right")

        tk.Label(wrap, text="接入后可以直接对 Agent 说：「帮我记住我下周三看牙医」"
                            "「我之前说过养什么宠物吗？」。写入前自动备份，只增删 "
                            "lmem-memory 一项。",
                 font=ef.f_cn(9), fg=ef.LIGHT["ink2"],
                 background=ef.LIGHT["paper"], justify="left",
                 wraplength=640, anchor="w").pack(fill="x", pady=(8, 6))

        self.agent_banner = ef.Banner(wrap)
        # 可滚动列表：agent 再多也不会挤出屏幕
        self.agent_rows = ef.ScrollList(wrap, height=300)
        self.agent_rows.pack(fill="both", expand=True)

        # 自定义路径
        ef.SectionHeader(wrap, "CUSTOM", "自定义路径", pady=(12, 0))
        crow = tk.Frame(wrap, background=ef.LIGHT["paper"])
        crow.pack(fill="x", pady=(10, 4))
        self.ent_custom = ef.styled_entry(crow)
        self.ent_custom.pack(side="left", fill="x", expand=True, ipady=4)
        ef.ChamferButton(crow, text="接入", en_label="LINK", kind="default",
                         command=self._connect_custom).pack(side="left",
                                                            padx=(8, 0))
        ef.field_label(crow, ["任意标准 mcp.json（顶层 mcpServers）"], size=9
                       ).pack(side="left", padx=12)

        # 自检 + 日志
        arow = tk.Frame(wrap, background=ef.LIGHT["paper"])
        arow.pack(fill="x", pady=(10, 2))
        ef.ChamferButton(arow, text="刷新状态", en_label="REFRESH",
                         kind="ghost", small=True,
                         command=self._refresh_agents).pack(side="left")
        ef.ChamferButton(arow, text="运行自检", en_label="SELFCHECK",
                         kind="default", small=True,
                         command=self._selfcheck).pack(side="left",
                                                       padx=(8, 0))
        self.txt_agent = tk.Text(arow, height=5, state="disabled", bd=0,
                                 highlightthickness=1,
                                 highlightbackground=ef.LIGHT["rule"],
                                 background=ef.LIGHT["panel"],
                                 font=ef.f_mono(9), padx=10, pady=6)
        self.txt_agent.pack(side="left", fill="both", expand=True, padx=(12, 0))

    # ================================================================ 动作
    @property
    def active_profile(self) -> Profile:
        for p in self.profiles:
            if p.name == self.active_name:
                return p
        return self.profiles[0]

    def _embed_tier(self) -> str:
        for t, lbl in apiprofiles.EMBED_TIERS:
            if lbl == self.var_embed.get():
                return t
        return "qwen4b"

    def _pick_embed(self, _e=None):
        self.embed_tier = self._embed_tier()
        self._persist_profiles()

    def _persist_profiles(self):
        apiprofiles.save_state(self.profiles, self.active_name, self.embed_tier)

    # ---------- 启动 ----------
    def _start(self) -> None:
        if getattr(self, "_starting", False):
            return
        if self.memory is not None:
            if not self._confirm("重启系统", "系统已在运行，重启以应用新配置？"):
                return
        self._starting = True
        from systems.interactive import EmbedChoice, InteractiveMemory
        from lmem.cli import _load_env_file
        _load_env_file()
        profile = self.active_profile
        choice = profile.to_llm_choice()
        tier = self.embed_tier
        self.btn_start.set_enabled(False)
        self.set_status(f"启动中（{profile.name} / {tier}）", busy=True)

        def work():
            try:
                mem = InteractiveMemory(llm=choice,
                                        embed=EmbedChoice(tier=tier),
                                        store_path=str(_STORE))
                self.q.put(("started", mem))
            except Exception as e:  # noqa: BLE001
                self.q.put(("start_failed", str(e)))

        threading.Thread(target=work, daemon=True).start()

    # ---------- 提问 ----------
    def _ask_text(self, qtext: str) -> None:
        self.ent_q.delete(0, "end")
        self.ent_q.insert(0, qtext)
        self._ask()

    def _ask(self) -> None:
        if not self.memory:
            self.set_status("请先在本页右上角点「启动系统」")
            return
        if getattr(self, "_busy_answer", False):
            return                      # 提问进行中：回车/快捷问题/按钮共用此闸
        qtext = self.ent_q.get().strip()
        if not qtext:
            return
        self.ent_q.delete(0, "end")
        self._busy_answer = True
        self._chat_turn("你", qtext)
        self.btn_ask.set_enabled(False)
        self.set_status("思考中", busy=True)
        as_of = self.ent_asof.get().strip() or None

        def work():
            try:
                out = self.memory.answer(qtext, as_of)
                self.q.put(("answer", (out["answer"], out.get("evidence", []))))
            except Exception as e:  # noqa: BLE001
                self.q.put(("answer", (f"调用失败：{e}", [])))

        threading.Thread(target=work, daemon=True).start()

    # ---------- 导入 ----------
    def _add(self) -> None:
        if not self.memory or getattr(self, "_busy_ingest", False):
            return
        text = self.txt_add.get("1.0", "end").strip()
        if not text:
            return
        self._busy_ingest = True
        self.btn_add.set_enabled(False)
        self.txt_add.delete("1.0", "end")

        def work():
            try:
                out = self.memory.ingest_text(text)
                self.q.put(("ingested",
                            f"已导入 {out['sessions']} 个会话，现有 {out['cards']} 张记忆卡"))
            except Exception as e:  # noqa: BLE001
                self.q.put(("ingested", f"导入失败：{e}"))

        threading.Thread(target=work, daemon=True).start()

    def _load_demo(self) -> None:
        if not self.memory:
            self.set_status("请先回「总览」页启动系统")
            return
        if getattr(self, "_busy_ingest", False):
            return
        self._busy_ingest = True
        self.btn_demo.set_enabled(False)
        self.txt_add.delete("1.0", "end")
        self.txt_add.insert("1.0", DEMO_TEXT)

        def work():
            try:
                out = self.memory.ingest_text(DEMO_TEXT)
                self.q.put(("ingested",
                            f"示例记忆已载入（共 {out['cards']} 张卡）。去「总览」页提问试试"))
            except Exception as e:  # noqa: BLE001
                self.q.put(("ingested", f"载入失败：{e}"))

        threading.Thread(target=work, daemon=True).start()

    def _reset(self) -> None:
        if not self.memory or not self._confirm_danger(
                "清空记忆库", "将删除全部记忆卡与会话，无法恢复。确定清空？"):
            return
        self.memory.reset()
        self._refresh_records()
        self._refresh_stats()
        self._chat_sys("记忆库已清空。")

    # ---------- 连接测试 ----------
    def _check_api(self) -> None:
        """API 可用性分类诊断：限流(含重置时刻)/余额不足/密钥无效/网络不通/正常，
        并报告备用供应商与当前降级态（写失败自动降级的可见入口）。"""
        profile = self.active_profile
        self.set_status(f"探测 API 可用性：{profile.name} …", busy=True)

        def work():
            try:
                from systems.health import health_report
                c = profile.to_llm_choice()
                mem = (self.memory.stats() if self.memory else {})
                r = health_report(c.protocol, c.base_url, c.api_key, c.model)
                self.q.put(("api_status_ok", (profile.name, r, mem)))
            except Exception as e:  # noqa: BLE001
                self.q.put(("test_result",
                            (False, f"探测失败：{e}", profile.name)))

        threading.Thread(target=work, daemon=True).start()

    def _show_api_status(self, name: str, r: dict, mem_stats: dict) -> None:
        lines = [f"连接：{name}", f"LLM：{r['llm_summary']}",
                 f"备用供应商：{'✅ DeepSeek（主端点失败自动切换，熔断 5 分钟）' if r['fallback']['available'] else '⚪ 未配置（.env 加 DEEPSEEK_API_KEY 可启用）'}"]
        if r.get("embed_summary"):
            lines.append(f"嵌入端点：{r['embed_summary']}")
        if mem_stats.get("degraded_to"):
            lines.append(f"⚠ 当前处于降级态：{mem_stats['degraded_to']}")
        tip = {"rate_limited": "限流中：写入将自动走备用或规则兜底，等待重置时刻即可。",
               "insufficient_balance": "余额不足：请充值或更换 API Key。",
               "auth_error": "密钥无效：请检查连接配置中的 Key。",
               "network_error": "网络不通：检查代理/防火墙；写入会自动降级。",
               "model_error": "模型名错误：请修改连接配置中的模型名。",
               "not_configured": "未配置密钥：当前为离线演示模式。"}.get(
                   r["llm"]["status"], "")
        if tip:
            lines.append("建议：" + tip)
        self.set_status(f"API 状态：{r['llm_summary']}")
        import tkinter.messagebox as mb
        mb.showinfo("API 可用性", "\n".join(lines))

    def _test_connection(self) -> None:
        profile = self.active_profile
        self.set_status(f"测试连接：{profile.name} …", busy=True)
        self.link_banner.hide()

        def work():
            saved = os.environ.get("EMBED_BACKEND")
            try:
                from systems.interactive import EmbedChoice, InteractiveMemory
                mem = InteractiveMemory(llm=profile.to_llm_choice(),
                                        embed=EmbedChoice(tier="none"),
                                        store_path=":memory:")
                comp = mem.backend.complete(
                    task="generate", model_cfg=mem._model_cfg(),   # noqa: SLF001
                    system="You are a connectivity test. Reply with exactly: OK",
                    user="ping")
                reply = (comp.text or "").strip()[:120] or "(空回复)"
                self.q.put(("test_result",
                            (True, f"{profile.name} 连接正常。模型回复：{reply}",
                             profile.name)))
            except Exception as e:  # noqa: BLE001
                self.q.put(("test_result",
                            (False, f"{profile.name} 连接失败：{e}",
                             profile.name)))
            finally:
                if saved is None:
                    os.environ.pop("EMBED_BACKEND", None)
                else:
                    os.environ["EMBED_BACKEND"] = saved

        threading.Thread(target=work, daemon=True).start()

    # ---------- 配置档编辑 ----------
    def _edit_profile(self, profile: Profile | None, preset: Profile | None = None):
        dlg = tk.Toplevel(self.root)
        dlg.title("连接配置")
        dlg.configure(background=ef.LIGHT["paper"])
        dlg.transient(self.root)
        dlg.grab_set()
        dlg.geometry("+%d+%d" % (self.root.winfo_rootx() + 160,
                                 self.root.winfo_rooty() + 90))
        wrap = tk.Frame(dlg, background=ef.LIGHT["paper"])
        wrap.pack(fill="both", expand=True, padx=24, pady=16)
        src = profile or preset or Profile("")
        ef.SectionHeader(wrap, "EDIT PROFILE",
                         "编辑连接" if profile else "新建连接")

        def row(label_en, label_cn, widget_factory):
            r = tk.Frame(wrap, background=ef.LIGHT["paper"])
            r.pack(fill="x", pady=(10, 0))
            lab = tk.Frame(r, background=ef.LIGHT["paper"], width=150)
            lab.pack(side="left", anchor="nw")
            tk.Label(lab, text=label_en.upper(), font=ef.f_wide(7, "bold"),
                     fg=ef.LIGHT["ink2"], background=ef.LIGHT["paper"],
                     anchor="w").pack(anchor="w")
            tk.Label(lab, text=label_cn, font=ef.f_cn(10, "bold"),
                     fg=ef.LIGHT["ink"], background=ef.LIGHT["paper"],
                     anchor="w").pack(anchor="w")
            w = widget_factory(r)
            w.pack(side="left", fill="x", expand=True, ipady=4)
            return w

        # 名称行
        r0 = tk.Frame(wrap, background=ef.LIGHT["paper"])
        r0.pack(fill="x", pady=(12, 0))
        tk.Label(r0, text="NAME", font=ef.f_wide(7, "bold"),
                 fg=ef.LIGHT["ink2"], background=ef.LIGHT["paper"]).pack(
            side="left")
        ent_name = ef.styled_entry(r0)
        ent_name.pack(side="left", fill="x", expand=True, ipady=4, padx=(8, 0))
        ent_name.insert(0, src.name if not preset else f"{preset.name} 副本")

        var_proto = tk.StringVar(
            value=apiprofiles.PROTOCOLS[src.protocol] if src.protocol in
            apiprofiles.PROTOCOLS else apiprofiles.PROTOCOLS["openai"])

        def _proto_widget(r):
            cb = ttk.Combobox(r, textvariable=var_proto, state="readonly",
                              values=list(apiprofiles.PROTOCOLS.values()),
                              style="EF.TCombobox", font=ef.f_cn(9))
            return cb

        row("PROTOCOL", "协议", _proto_widget)
        ent_url = row("BASE URL", "接口地址",
                      lambda r: ef.styled_entry(r))
        ent_url.insert(0, src.base_url)

        # 模型行：支持「查询模型」——端点提供 /v1/models 则下拉选择，
        # 不提供则降级为手输（保持输入能力）
        mrow = tk.Frame(wrap, background=ef.LIGHT["paper"])
        mrow.pack(fill="x", pady=(10, 0))
        mlab = tk.Frame(mrow, background=ef.LIGHT["paper"], width=150)
        mlab.pack(side="left", anchor="nw")
        tk.Label(mlab, text="MODEL", font=ef.f_wide(7, "bold"),
                 fg=ef.LIGHT["ink2"], background=ef.LIGHT["paper"],
                 anchor="w").pack(anchor="w")
        tk.Label(mlab, text="模型名", font=ef.f_cn(10, "bold"),
                 fg=ef.LIGHT["ink"], background=ef.LIGHT["paper"],
                 anchor="w").pack(anchor="w")
        var_model = tk.StringVar(value=src.model or "")
        cmb_model = ttk.Combobox(mrow, textvariable=var_model, width=36,
                                 style="EF.TCombobox", font=ef.f_cn(9))
        cmb_model.pack(side="left", fill="x", expand=True, ipady=4, padx=(0, 8))
        lbl_models = ef.field_label(mrow, [], size=9)
        lbl_models.pack(side="left")

        def _query_models():
            from systems.config import load_env
            load_env()
            from systems.health import list_models
            url = ent_url.get().strip()
            key = ent_key.get().strip()
            proto = next((k for k, v in apiprofiles.PROTOCOLS.items()
                          if v == var_proto.get()), "openai")
            if proto == "anthropic":
                lbl_models.configure(text="Anthropic 协议暂无列表服务，请直接输入")
                cmb_model.configure(state="normal")
                return
            if not url:
                lbl_models.configure(text="请先填写接口地址")
                return
            lbl_models.configure(text="查询中…")
            dlg.update_idletasks()

            def work():
                models = list_models(url, key or None)
                def apply():
                    if models:
                        cmb_model.configure(state="readonly", values=models,
                                            postcommand=None)
                        if var_model.get() not in models:
                            # 智能挑默认：deepseek 端点→deepseek-chat
                            pick = next((m for m in models
                                         if m in ("deepseek-chat", "glm-5.3-flash")),
                                        models[0])
                            var_model.set(pick)
                        lbl_models.configure(text=f"✅ 查到 {len(models)} 个模型，下拉选择")
                    else:
                        cmb_model.configure(state="normal")
                        lbl_models.configure(text="端点不提供模型查询，请直接输入模型名")
                self.root.after(0, apply)
            import threading as _th
            _th.Thread(target=work, daemon=True).start()

        ef.ChamferButton(mrow, text="查询模型", en_label="LIST", kind="default",
                         command=_query_models).pack(side="left")
        ent_key = row("API KEY", "密钥",
                      lambda r: ef.styled_entry(r, show="•"))
        ent_key.insert(0, src.api_key)
        ef.field_label(wrap, ["密钥支持 ENV:变量名 引用环境变量（推荐，不落明文）",
                              "留空则沿用 .env / 环境变量回退逻辑"], size=9
                       ).pack(anchor="w", pady=(8, 0))

        if preset is not None and preset.note:
            ef.field_label(wrap, [preset.note], size=9).pack(anchor="w")

        btns = tk.Frame(wrap, background=ef.LIGHT["paper"])
        btns.pack(fill="x", pady=(16, 0))
        lbl_test = ef.field_label(btns, [], size=9)
        lbl_test.pack(side="left")

        def _test_in_dialog():
            from systems.config import load_env
            load_env()
            from systems.health import check_llm
            proto = next((k for k, v in apiprofiles.PROTOCOLS.items()
                          if v == var_proto.get()), "openai")
            url = ent_url.get().strip() or None
            key = ent_key.get().strip() or None
            model = var_model.get().strip() or None
            lbl_test.configure(text="测试中…")
            dlg.update_idletasks()

            def work():
                h = check_llm(proto, url, key, model)
                def apply():
                    if h.ok:
                        lbl_test.configure(
                            foreground=ef.LIGHT["ok"] if "ok" in dir(ef.LIGHT) else "#1a7f37",
                            text=f"✅ 连接正常 {h.model} {h.latency_ms}ms")
                    else:
                        lbl_test.configure(
                            foreground="#cf222e",
                            text=f"❌ {h.summary()[:90]}")
                self.root.after(0, apply)
            import threading as _th
            _th.Thread(target=work, daemon=True).start()

        ef.ChamferButton(btns, text="测试连接", en_label="TEST", kind="default",
                         command=_test_in_dialog).pack(side="left", padx=(0, 8))
        ef.ChamferButton(btns, text="取消", kind="ghost",
                         command=dlg.destroy).pack(side="right")

        def save():
            name = ent_name.get().strip()
            if not name:
                self.link_banner.show("连接名称不能为空。")
                return
            if any(p.name == name and p is not profile for p in self.profiles):
                self.link_banner.show(f"已有名为「{name}」的连接，请换一个名字。")
                return
            proto = next((k for k, v in apiprofiles.PROTOCOLS.items()
                          if v == var_proto.get()), "openai")
            p = Profile(name=name, protocol=proto,
                        base_url=ent_url.get().strip(),
                        model=var_model.get().strip(),
                        api_key=ent_key.get().strip())
            for i, old in enumerate(self.profiles):
                if (profile is not None and old.name == profile.name) or \
                        (preset is not None and old.name == name):
                    self.profiles[i] = p
                    break
            else:
                self.profiles.append(p)
            if profile is not None and self.active_name == profile.name:
                self.active_name = name
            self._persist_profiles()
            self._refresh_profiles()
            dlg.destroy()
            self.set_status(f"已保存连接「{name}」。启动系统后生效。")

        ef.ChamferButton(btns, text="保存", en_label="SAVE", kind="primary",
                         command=save).pack(side="right", padx=(0, 8))
        dlg.bind("<Escape>", lambda e: dlg.destroy())

    def _delete_profile(self, profile: Profile):
        if len(self.profiles) <= 1:
            self.link_banner.show("至少保留一个连接配置。")
            return
        if not self._confirm_danger("删除连接", f"删除连接「{profile.name}」？"):
            return
        self.profiles = [p for p in self.profiles if p.name != profile.name]
        if self.active_name == profile.name:
            self.active_name = self.profiles[0].name
        self._persist_profiles()
        self._refresh_profiles()

    def _pick_profile(self, name: str):
        self.active_name = name
        self._persist_profiles()
        self._refresh_profiles()
        self.set_status(f"当前连接：{name}。启动系统后生效。")

    def _refresh_profiles(self):
        self.profile_list.clear()
        for p in self.profiles:
            self._profile_row(p)

    def _profile_row(self, p: Profile):
        active = p.name == self.active_name
        row = tk.Frame(self.profile_list.inner, background=ef.LIGHT["panel"])
        row.pack(fill="x")
        inner = tk.Frame(row, background=ef.LIGHT["panel"])
        inner.pack(fill="x", side="left", expand=True)
        l1 = tk.Frame(inner, background=ef.LIGHT["panel"])
        l1.pack(fill="x", anchor="w", padx=14, pady=(8, 0))
        ef.TagNum(l1, "No." + str(self.profiles.index(p) + 1).zfill(3),
                  current=active).pack(side="left")
        tk.Label(l1, text=p.name, font=ef.f_cn(11, "bold"), fg=ef.LIGHT["ink"],
                 background=ef.LIGHT["panel"]).pack(side="left", padx=(10, 0))
        if active:
            ef.StatusChip(l1, "当前", "on").pack(side="left", padx=(10, 0))
        ef.field_label(inner, [p.describe(), p.key_source()],
                       size=9).pack(anchor="w", padx=14, pady=(0, 2))
        ef.field_label(inner, [p.note] if p.note else [], size=9
                       ).pack(anchor="w", padx=14, pady=(0, 8))
        btns = tk.Frame(row, background=ef.LIGHT["panel"])
        btns.pack(side="right", padx=(0, 14))
        ef.ChamferButton(btns, text="删除", kind="danger", small=True,
                         command=lambda p=p: self._delete_profile(p)).pack(
            side="right")
        ef.ChamferButton(btns, text="编辑", kind="default", small=True,
                         command=lambda p=p: self._edit_profile(p)).pack(
            side="right", padx=(0, 6))
        ef.ChamferButton(btns, text="设为当前" if not active else "使用中",
                         kind="chip", small=True,
                         command=lambda p=p: self._pick_profile(p.name)
                         ).pack(side="right", padx=(0, 6))
        ef.Rule(row).pack(fill="x")
        for w in (row, inner, l1):
            w.bind("<Button-1>", lambda e, n=p.name: self._pick_profile(n))
        self.lbl_active.configure(text=f"当前连接 │ {self.active_name}")

    # ---------- 记忆库列表 ----------
    def _refresh_records(self) -> None:
        self.list.clear()
        rows = []
        if self.memory:
            query = self.ent_search.get().strip()
            if query:
                rows = self.memory.search(query, 50)
            else:
                rows = [{"id": c.id, "kind": c.kind, "date": c.valid_from,
                         "content": c.content}
                        for c in self.memory.store.all_cards()[-50:]][::-1]
        total = self.memory.stats()["cards"] if self.memory else 0
        self.lbl_rcount.configure(text=f"显示 {len(rows)} │ 共 {total} 张")
        if not rows:
            self.list.pack_forget()
            self.empty_records.pack(fill="x", pady=(0, 6))
            return
        self.empty_records.pack_forget()
        self.list.pack(fill="both", expand=True, pady=(0, 6))
        self._row_widgets = []
        for i, r in enumerate(rows):
            date = (r["date"] or "无日期").replace("-", ".")
            w = ef.RecordRow(
                self.list.inner, no="No.%03d" % (i + 1),
                meta=[KIND_CN.get(r["kind"], r["kind"]), date],
                content=r["content"],
                on_click=lambda rid=r["id"]: self._select_record(rid),
                on_double=lambda rid=r["id"]: self._card_detail(rid))
            w.pack(fill="x")
            self._row_widgets.append((r["id"], w))

    def _select_record(self, rid: str) -> None:
        for _id, w in getattr(self, "_row_widgets", []):
            w.set_selected(_id == rid)

    def _card_detail(self, rid: str) -> None:
        card = self.memory.store.get(rid) if self.memory else None
        win = tk.Toplevel(self.root)
        win.title(f"记忆卡 {rid}")
        win.configure(background=ef.LIGHT["paper"])
        win.geometry("+%d+%d" % (self.root.winfo_rootx() + 220,
                                 self.root.winfo_rooty() + 120))
        wrap = tk.Frame(win, background=ef.LIGHT["paper"])
        wrap.pack(fill="both", expand=True, padx=20, pady=14)
        ef.SectionHeader(wrap, "MEMORY CARD", "记忆卡详情")
        if card:
            ef.field_label(wrap, [
                f"编号 {card.id}",
                f"类型 {KIND_CN.get(card.kind, card.kind)}",
                f"日期 {card.valid_from}".replace("-", "."),
                f"状态 {'已失效' if card.valid_to else '有效'}",
                f"会话 {card.session_id or '-'}"], size=9
                ).pack(anchor="w", pady=(8, 6))
            body = ef.styled_text(wrap, height=8, wrap="word")
            body.pack(fill="both", expand=True)
            body.insert("1.0", card.content)
            body.configure(state="disabled")
        else:
            ef.field_label(wrap, ["卡片详情不可用"], size=10).pack(pady=8)
        ef.ChamferButton(wrap, text="关闭", kind="ghost",
                         command=win.destroy).pack(anchor="e", pady=(10, 0))
        win.bind("<Escape>", lambda e: win.destroy())

    # ---------- Agent 接入 ----------
    def _refresh_agents(self) -> None:
        self.agent_rows.clear()
        statuses = autoconfig.detect_all()
        n_on = sum(1 for s in statuses if s["configured"])
        self.lbl_agent_count.configure(text=f"已接入 {n_on} / {len(statuses)}")
        for i, st in enumerate(statuses, 1):
            self._agent_row(st, i)

    def _agent_row(self, st: dict, idx: int) -> None:
        inner = self.agent_rows.inner
        row = tk.Frame(inner, background=ef.LIGHT["panel"])
        row.pack(fill="x")
        line1 = tk.Frame(row, background=ef.LIGHT["panel"])
        line1.pack(fill="x", anchor="w", padx=14, pady=(8, 0))
        ef.TagNum(line1, "No.%02d" % idx).pack(side="left")
        tk.Label(line1, text=st["name"].upper(), font=ef.f_wide(8, "bold"),
                 fg=ef.LIGHT["ink"], background=ef.LIGHT["panel"]).pack(
            side="left", padx=(10, 0))
        tk.Label(line1, text=st["cn"], font=ef.f_cn(9, "bold"),
                 fg=ef.LIGHT["ink"],
                 background=ef.LIGHT["panel"]).pack(side="left", padx=(8, 0))
        state = "on" if st["configured"] else (
            "off" if st["config_exists"] else "na")
        text = "已接入" if st["configured"] else (
            "未接入" if st["config_exists"] else "未检测到")
        ef.StatusChip(line1, text, state).pack(side="left", padx=(12, 0))
        btns = tk.Frame(row, background=ef.LIGHT["panel"])
        btns.place(relx=1.0, x=-14, anchor="ne", y=6)
        ef.ChamferButton(btns, text="移除", kind="ghost", small=True,
                         command=lambda a=st["agent"]: self._disconnect_agent(a)
                         ).pack(side="right")
        ef.ChamferButton(btns, text="接入", en_label="LINK", kind="default",
                         small=True,
                         command=lambda a=st["agent"]: self._connect_agent(a)
                         ).pack(side="right", padx=(0, 6))
        path = st["config_path"]
        if len(path) > 66:
            path = path[:44] + " … " + path[-18:]
        ef.field_label(row, [path], size=9).pack(anchor="w", padx=14,
                                                 pady=(2, 8), fill="x")
        ef.Rule(row).pack(fill="x")

    def _connect_agent(self, agent: str) -> None:
        profile = self.active_profile
        tier = self.embed_tier
        try:
            out = autoconfig.connect(agent, embed=tier, env=profile.to_env())
            self.agent_banner.show(
                f"{out['name']} 接入成功：{out['config_path']}"
                f"（备份：{out.get('backup') or '新文件'}）。"
                f"请完全退出并重新打开 {out['name']} 后生效。")
            self._agent_log(
                f"[OK] {out['name']} -> {out['config_path']}\n"
                f"      env: {profile.to_env()}\n")
        except Exception as e:  # noqa: BLE001
            self.agent_banner.show(f"{agent} 接入失败：{e}")
            self._agent_log(f"[FAIL] {agent}: {e}\n")
        self._refresh_agents()

    def _disconnect_agent(self, agent: str) -> None:
        try:
            out = autoconfig.disconnect(agent)
            self.agent_banner.show(f"{autoconfig.AGENT_NAMES.get(agent, agent)}："
                                   f"{out.get('note', '')}")
            self._agent_log(f"[DEL] {agent}: {out}\n")
        except Exception as e:  # noqa: BLE001
            self.agent_banner.show(f"移除失败：{e}")
        self._refresh_agents()

    def _connect_custom(self) -> None:
        path = self.ent_custom.get().strip()
        if not path:
            self.agent_banner.show("请先填写配置文件的完整路径。")
            return
        profile = self.active_profile
        try:
            out = autoconfig.connect_custom(path, embed=self.embed_tier,
                                            env=profile.to_env())
            self.agent_banner.show(f"已写入 {out['config_path']}。")
            self._agent_log(f"[OK] custom -> {out['config_path']}\n")
        except Exception as e:  # noqa: BLE001
            self.agent_banner.show(f"接入失败：{e}")
            self._agent_log(f"[FAIL] custom: {e}\n")

    def _selfcheck(self) -> None:
        self.set_status("自检运行中（约十几秒）", busy=True)

        def work():
            self.q.put(("selfcheck", autoconfig.selfcheck_text(
                llm="mock", embed="none")))

        threading.Thread(target=work, daemon=True).start()

    def _agent_log(self, text: str) -> None:
        self.txt_agent.configure(state="normal")
        self.txt_agent.insert("end", text)
        self.txt_agent.see("end")
        self.txt_agent.configure(state="disabled")

    # ---------- 确认对话框 ----------
    def _confirm(self, title: str, message: str) -> bool:
        return self._confirm_dialog(title, message, danger=False)

    def _confirm_danger(self, title: str, message: str) -> bool:
        return self._confirm_dialog(title, message, danger=True)

    def _confirm_dialog(self, title: str, message: str, danger: bool) -> bool:
        dlg = tk.Toplevel(self.root)
        dlg.title(title)
        dlg.configure(background=ef.LIGHT["paper"])
        dlg.transient(self.root)
        dlg.grab_set()
        dlg.resizable(False, False)
        dlg.geometry("+%d+%d" % (self.root.winfo_rootx() + 300,
                                 self.root.winfo_rooty() + 240))
        wrap = tk.Frame(dlg, background=ef.LIGHT["paper"])
        wrap.pack(padx=24, pady=18)
        ef.SectionHeader(wrap, "CONFIRM", title)
        tk.Label(wrap, text=message, font=ef.f_cn(10), fg=ef.LIGHT["ink"],
                 background=ef.LIGHT["paper"], wraplength=380,
                 justify="left").pack(anchor="w", pady=(12, 4))
        result = {"ok": False}
        btns = tk.Frame(wrap, background=ef.LIGHT["paper"])
        btns.pack(fill="x", pady=(12, 0))
        ef.ChamferButton(btns, text="取消", kind="ghost",
                         command=dlg.destroy).pack(side="right")

        def yes():
            result["ok"] = True
            dlg.destroy()

        ef.ChamferButton(btns, text="确认", kind="danger" if danger
                         else "primary", command=yes).pack(side="right",
                                                           padx=(0, 8))
        dlg.bind("<Escape>", lambda e: dlg.destroy())
        dlg.wait_window()
        return result["ok"]

    # ================================================================ 对话渲染
    def _chat_ts(self) -> str:
        return _dt.datetime.now().strftime("%H:%M:%S")

    def _welcome_chat(self) -> None:
        self._chat_append(f"[{_dt.date.today().strftime('%Y.%m.%d')}] LMEM v3\n",
                          ("sys",))
        self._chat_append("1. 「连接」页选好 API 与嵌入档位 → 「总览」页右上角「启动系统」\n"
                          "2. 「记忆库」页「载入示例记忆」\n"
                          "3. 回本页提问（Enter 发送，Ctrl+L 清屏）。提问旁的 AS-OF\n"
                          "   留空按今天回答，填 2024-06-01 则按那天为止的记忆回答。\n",
                          ("sys",))

    def _chat_turn(self, who: str, text: str) -> None:
        self.chat.configure(state="normal")
        self.chat.insert("end", self._chat_ts(), ("ts",))
        self.chat.insert("end", f" │ {who}\n", ("field",))
        self.chat.insert("end", text + "\n", ("body",))
        self.chat.see("end")
        self.chat.configure(state="disabled")

    def _chat_bot(self, ans: str, ev: list) -> None:
        self._chat_turn("LMem", ans)
        if ev:
            top = "  ".join(f"[{e['cite']}] {e['content'][:38]}"
                            for e in ev[:3])
            self._chat_append(f"依据 {top}\n", ("ev",))

    def _chat_sys(self, text: str) -> None:
        self._chat_append(text + "\n", ("sys",))

    def _chat_append(self, text: str, tags: tuple) -> None:
        self.chat.configure(state="normal")
        self.chat.insert("end", text, tags)
        self.chat.see("end")
        self.chat.configure(state="disabled")

    def _clear_chat(self) -> None:
        self.chat.configure(state="normal")
        self.chat.delete("1.0", "end")
        self.chat.configure(state="disabled")
        self._welcome_chat()

    # ================================================================ 统计
    def _refresh_stats(self) -> None:
        if self.memory is None:
            self.kb_cards.set("0", "未启动")
            self.kb_sessions.set("0", "未启动")
            self.kb_backend.set("—", "启动后显示")
            self.kb_qa.set("0", "本次会话")
            self.nav.set_stats("OFFLINE", "系统未启动")
            self.dial.set([], "")          # 空态默认文案：启动系统后这里显示记忆构成
            return
        st = self.memory.stats()
        self.kb_cards.set(str(st["cards"]), f"active {st.get('active', '—')}")
        self.kb_sessions.set(str(st.get("sessions", "—")), "全部会话")
        self.kb_backend.set(st["llm"], st["embed"])
        self.kb_qa.set(str(self.qa_count), "本次会话")
        self.nav.set_stats(f"{st['cards']}",
                           f"记忆卡 {st['cards']} │ 问答 {self.qa_count}")
        by_kind = st.get("by_kind") or {}
        self.dial.set([(KIND_CN.get(k, k), v) for k, v in by_kind.items()],
                      "暂无记忆")

    # ================================================================ 队列轮询
    def _poll(self) -> None:
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "started":
                    if self.memory is not None:   # 重启：释放旧库连接
                        try:
                            self.memory.store.conn.close()
                        except Exception:  # noqa: BLE001
                            pass
                    self.memory = payload
                    self._starting = False
                    st = self.memory.stats()
                    self.btn_ask.set_enabled(True)
                    self.btn_add.set_enabled(True)
                    self.btn_demo.set_enabled(True)
                    self.btn_start.set_enabled(True)
                    self.btn_start.config_text("重启系统", "RESTART")
                    self.chip_state.set(f"{st['llm']} · {st['embed']}", "on")
                    self.quick_banner.hide()
                    self.set_status(f"记忆卡 {st['cards']} 张 · 就绪")
                    self._refresh_stats()
                    self._refresh_records()
                    self._chat_sys(f"系统就绪（{st['llm']} / {st['embed']}，"
                                   f"记忆卡 {st['cards']} 张）。直接提问，或到"
                                   "「记忆库」页「载入示例记忆」快速体验。")
                    self.ent_q.focus_set()
                elif kind == "start_failed":
                    self._starting = False
                    self.btn_start.set_enabled(True)
                    self.set_status("启动失败")
                    self.quick_banner.show(f"启动失败：{payload}")
                elif kind == "answer":
                    ans, ev = payload
                    self.qa_count += 1
                    self._busy_answer = False
                    self._chat_bot(ans, ev)
                    self.btn_ask.set_enabled(True)
                    self.set_status(f"记忆卡 {self.memory.stats()['cards']} 张 · 就绪")
                    self._refresh_stats()
                    self.ent_q.focus_set()
                elif kind == "ingested":
                    self._busy_ingest = False
                    self.btn_demo.set_enabled(True)
                    self._chat_sys(payload)
                    self._refresh_records()
                    self._refresh_stats()
                    self.btn_add.set_enabled(True)
                elif kind == "api_status_ok":
                    self._show_api_status(*payload)
                elif kind == "test_result":
                    ok, text, _name = payload
                    self.link_banner.show(text)
                    self.set_status("连接测试完成" if ok else "连接测试失败")
                elif kind == "selfcheck":
                    self._agent_log(payload + "\n")
                    self.set_status("自检完成")
        except queue.Empty:
            pass
        if getattr(self, "_busy", False):
            self.var_status.set(self._status_base + " …")
        self.root.after(150, self._poll)

    # ================================================================ 窗口状态
    def _restore_geometry(self) -> None:
        geo, page = "1180x760", None
        try:
            if _STATE_FILE.exists():
                data = json.loads(_STATE_FILE.read_text(encoding="utf-8"))
                geo = data.get("geometry") or geo
                page = data.get("page")
        except (json.JSONDecodeError, OSError):
            pass
        self.root.geometry(geo)
        self._saved_page = page or "overview"

    def _on_close(self) -> None:
        try:
            _STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
            _STATE_FILE.write_text(json.dumps({
                "geometry": self.root.geometry(),
                "page": getattr(self, "_current_page", "overview"),
            }, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
        self.root.destroy()


def main() -> None:
    _enable_dpi_awareness()
    ef.load_fonts()
    root = tk.Tk()
    ef.verify_fonts(root)
    ef.install_ttk_styles(root)
    try:
        root.iconbitmap(str(Path(__file__).parent / "assets" / "lmem.ico"))
    except Exception:  # noqa: BLE001 - 图标缺失不影响使用
        pass
    LmemApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
