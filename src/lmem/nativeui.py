"""Windows 原生 UI（tkinter，标准库零依赖）—— LMem 桌面应用。

启动：lmemUI.bat（或 .venv\\Scripts\\python -m lmem.nativeui）
首次进入选协议与嵌入档 →「启动系统」；三页：
  💬 对话    问问题（可 as-of 时间旅行），答案附引用证据
  🧠 记忆库  搜索/浏览/导入/清空
  🔌 Agent   一键接入 Claude Desktop / Cursor（写 MCP 配置，自动备份）
线程模型：LLM/嵌入调用在后台线程，结果经队列回 UI 主循环，界面不卡死。
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk
from typing import Optional

from lmem import autoconfig


class LmemApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("LMem · 长交互式AI记忆系统")
        root.geometry("980x680")
        self.memory = None
        self.q: "queue.Queue[tuple]" = queue.Queue()
        self._build_toolbar()
        self._build_tabs()
        self._build_statusbar()
        self.root.after(120, self._poll)

    # ---------------------------------------------------------------- 工具栏
    def _build_toolbar(self) -> None:
        bar = ttk.Frame(self.root, padding=(8, 6))
        bar.pack(fill="x")
        ttk.Label(bar, text="LLM 协议:").pack(side="left")
        self.var_llm = tk.StringVar(value="mock（无API）")
        ttk.Combobox(bar, textvariable=self.var_llm, width=16, state="readonly",
                     values=["mock（无API）", "openai（智谱/DeepSeek）",
                             "anthropic"]).pack(side="left", padx=(2, 10))
        ttk.Label(bar, text="嵌入档位:").pack(side="left")
        self.var_embed = tk.StringVar(value="qwen4b（GPU 4B·默认）")
        ttk.Combobox(bar, textvariable=self.var_embed, width=22, state="readonly",
                     values=["qwen4b（GPU 4B·默认）", "qwen8b（GPU 8B·最佳分）",
                             "small（CPU 降级）", "auto（探测）",
                             "none（纯词法）"]).pack(side="left", padx=(2, 10))
        self.btn_start = ttk.Button(bar, text="▶ 启动系统", command=self._start)
        self.btn_start.pack(side="left")
        ttk.Label(bar, foreground="#888", text="｜切换协议/档位后需重新「启动系统」"
                   ).pack(side="left", padx=8)

    def _tier(self) -> str:
        return {"qwen4b（GPU 4B·默认）": "qwen4b", "qwen8b（GPU 8B·最佳分）": "qwen8b",
                "small（CPU 降级）": "small", "auto（探测）": "auto",
                "none（纯词法）": "none"}[self.var_embed.get()]

    def _protocol(self) -> str:
        v = self.var_llm.get()
        return "mock" if v.startswith("mock") else ("openai" if v.startswith("openai")
                                                    else "anthropic")

    def _start(self) -> None:
        from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice
        from lmem.cli import _load_env_file
        _load_env_file()
        tier = self._tier()
        self.set_status("启动中…（首次嵌入档可能需下载/加载模型）")

        def work():
            try:
                mem = InteractiveMemory(
                    llm=LLMChoice(protocol=self._protocol()),
                    embed=EmbedChoice(tier=tier),
                    store_path="runs/interactive.sqlite3")
                self.q.put(("started", mem))
            except Exception as e:  # noqa: BLE001
                self.q.put(("start_failed", str(e)))

        threading.Thread(target=work, daemon=True).start()

    # ---------------------------------------------------------------- 页签
    def _build_tabs(self) -> None:
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill="both", expand=True, padx=8, pady=4)

        # 对话页
        f1 = ttk.Frame(self.nb, padding=6); self.nb.add(f1, text=" 💬 对话 ")
        self.chat = scrolledtext.ScrolledText(f1, wrap="word", state="disabled",
                                              font=("Microsoft YaHei UI", 10))
        self.chat.pack(fill="both", expand=True)
        row = ttk.Frame(f1); row.pack(fill="x", pady=4)
        self.ent_q = ttk.Entry(row, font=("Microsoft YaHei UI", 11))
        self.ent_q.pack(side="left", fill="x", expand=True, ipady=4)
        self.ent_q.bind("<Return>", lambda e: self._ask())
        ttk.Label(row, text="as-of:").pack(side="left", padx=(8, 2))
        self.ent_asof = ttk.Entry(row, width=11); self.ent_asof.pack(side="left")
        self.btn_ask = ttk.Button(row, text="提问", command=self._ask, state="disabled")
        self.btn_ask.pack(side="left", padx=6)

        # 记忆库页
        f2 = ttk.Frame(self.nb, padding=6); self.nb.add(f2, text=" 🧠 记忆库 ")
        r2 = ttk.Frame(f2); r2.pack(fill="x", pady=2)
        self.ent_search = ttk.Entry(r2); self.ent_search.pack(side="left",
                                                              fill="x", expand=True)
        self.ent_search.bind("<Return>", lambda e: self._refresh_table())
        ttk.Button(r2, text="🔍 搜索", command=self._refresh_table).pack(side="left", padx=4)
        ttk.Button(r2, text="🗑 清空记忆库", command=self._reset).pack(side="right")
        cols = ("id", "kind", "date", "content")
        self.tree = ttk.Treeview(f2, columns=cols, show="headings", height=9)
        for c, w in zip(cols, (90, 70, 90, 620)):
            self.tree.heading(c, text={"id": "ID", "kind": "类型", "date": "日期",
                                       "content": "内容"}[c])
            self.tree.column(c, width=w, anchor="w")
        self.tree.pack(fill="both", expand=True, pady=4)
        imp = ttk.LabelFrame(f2, text=" 导入记忆（空行分段=多会话；可加 YYYY-MM-DD | 前缀） ",
                             padding=4)
        imp.pack(fill="x")
        self.txt_add = tk.Text(imp, height=4, font=("Microsoft YaHei UI", 10))
        self.txt_add.pack(fill="x")
        rb = ttk.Frame(imp); rb.pack(fill="x", pady=2)
        self.btn_add = ttk.Button(rb, text="📥 导入", command=self._add,
                                  state="disabled")
        self.btn_add.pack(side="left")

        # Agent 页
        f3 = ttk.Frame(self.nb, padding=6); self.nb.add(f3, text=" 🔌 Agent 接入 ")
        ttk.Label(f3, text="检测到本机的 AGENT 应用（接入=把记忆系统写入其 MCP 配置，"
                           "自动备份；重启 AGENT 后生效）", foreground="#555"
                  ).pack(anchor="w", pady=2)
        acols = ("agent", "status", "path")
        self.tree_agent = ttk.Treeview(f3, columns=acols, show="headings", height=4)
        for c, w, t in zip(acols, (150, 120, 520),
                           ("AGENT", "状态", "配置文件")):
            self.tree_agent.heading(c, text=t)
            self.tree_agent.column(c, width=w, anchor="w")
        self.tree_agent.pack(fill="x", pady=4)
        rb3 = ttk.Frame(f3); rb3.pack(fill="x")
        ttk.Button(rb3, text="🔗 一键接入 Claude Desktop",
                   command=lambda: self._connect("claude-desktop")).pack(side="left", padx=3)
        ttk.Button(rb3, text="🔗 一键接入 Cursor",
                   command=lambda: self._connect("cursor")).pack(side="left", padx=3)
        ttk.Button(rb3, text="🔄 刷新状态",
                   command=self._refresh_agents).pack(side="left", padx=3)
        ttk.Button(rb3, text="🩺 运行自检",
                   command=self._selfcheck).pack(side="left", padx=3)
        self.txt_agent = scrolledtext.ScrolledText(f3, height=8, state="disabled",
                                                   font=("Consolas", 9))
        self.txt_agent.pack(fill="both", expand=True, pady=4)

    def _build_statusbar(self) -> None:
        self.var_status = tk.StringVar(value="未启动 —— 选择协议与嵌入档后点「启动系统」")
        ttk.Label(self.root, textvariable=self.var_status, relief="sunken",
                  anchor="w", padding=(8, 3)).pack(fill="x", side="bottom")

    def set_status(self, text: str) -> None:
        self.var_status.set(text)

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
                    self.set_status(f"🟢 已启动：llm={st['llm']} embed={st['embed']} "
                                    f"卡片 {st['cards']} 张")
                    self._refresh_table(); self._refresh_agents()
                    self._append_chat("系统", f"记忆系统就绪（{st['llm']} / {st['embed']}）。"
                                     "试试问我：记忆里有什么？\n")
                elif kind == "start_failed":
                    self.set_status("❌ 启动失败")
                    messagebox.showerror("启动失败", payload)
                elif kind == "answer":
                    ans, ev = payload
                    self._append_chat("LMem", ans + "\n")
                    if ev:
                        top = "；".join(f"[{e['cite']}]{e['content'][:36]}"
                                       for e in ev[:3])
                        self._append_chat("依据", top + "\n", color="#666")
                    self.btn_ask.config(state="normal"); self.ent_q.focus_set()
                elif kind == "ingested":
                    self._append_chat("系统", payload + "\n", color="#070")
                    self._refresh_table(); self.btn_add.config(state="normal")
                elif kind == "agent":
                    self._append_area(self.txt_agent, payload + "\n")
                    self._refresh_agents()
        except queue.Empty:
            pass
        self.root.after(120, self._poll)

    # ---------------------------------------------------------------- 动作
    def _ask(self) -> None:
        if not self.memory:
            return
        qtext = self.ent_q.get().strip()
        if not qtext:
            return
        self.ent_q.delete(0, "end")
        self._append_chat("你", qtext + "\n")
        self.btn_ask.config(state="disabled")
        as_of = self.ent_asof.get().strip() or None
        self.set_status("思考中…")

        def work():
            try:
                out = self.memory.answer(qtext, as_of)
                self.q.put(("answer", (out["answer"], out.get("evidence", []))))
                self.q.put(("status_done", None))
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
                            f"现有 {out['cards']} 张卡片"))
            except Exception as e:  # noqa: BLE001
                self.q.put(("ingested", f"导入失败：{e}"))

        threading.Thread(target=work, daemon=True).start()
        self.txt_add.delete("1.0", "end")

    def _reset(self) -> None:
        if not self.memory or not messagebox.askyesno("确认", "清空整个记忆库？"):
            return
        self.memory.reset()
        self._refresh_table()
        self.set_status("记忆库已清空")

    def _refresh_table(self) -> None:
        for i in self.tree.get_children():
            self.tree.delete(i)
        if not self.memory:
            return
        query = self.ent_search.get().strip()
        rows = (self.memory.search(query, 50) if query else
                [{"id": c.id, "kind": c.kind, "date": c.valid_from,
                  "content": c.content} for c in self.memory.store.all_cards()[-50:]][::-1])
        for r in rows:
            self.tree.insert("", "end", values=(r["id"], r["kind"], r["date"],
                                                r["content"][:100]))

    def _refresh_agents(self) -> None:
        for i in self.tree_agent.get_children():
            self.tree_agent.delete(i)
        for s in autoconfig.detect_all():
            flag = "✅ 已接入" if s["configured"] else (
                "⚠️ 未接入" if s["config_exists"] else "⚪ 未检测到")
            self.tree_agent.insert("", "end", values=(s["name"], flag, s["config_path"]))

    def _connect(self, agent: str) -> None:
        llm = self.memory.stats()["llm"] if self.memory else "mock"
        try:
            out = autoconfig.connect(agent, llm=llm)
            self._append_area(self.txt_agent,
                              f"✅ {out['name']} 接入成功 → {out['config_path']}\n"
                              f"   备份：{out.get('backup','（新文件）')}\n"
                              f"   请完全退出并重新打开 {out['name']} 后生效。\n")
        except Exception as e:  # noqa: BLE001
            self._append_area(self.txt_agent, f"❌ 接入失败：{e}\n")
        self._refresh_agents()

    def _selfcheck(self) -> None:
        self._append_area(self.txt_agent, autoconfig.selfcheck_text(
            llm="mock", embed="none") + "\n")

    # ---------------------------------------------------------------- 输出
    def _append_chat(self, who: str, text: str, color: str = "#000") -> None:
        self.chat.config(state="normal")
        self.chat.insert("end", f"{who}> ", ("tag_h",))
        self.chat.tag_config("tag_h", foreground="#0a58ca" if who == "你" else
                             ("#6a737d" if who in ("依据", "系统") else "#1a7f37"),
                             font=("Microsoft YaHei UI", 10, "bold"))
        self.chat.insert("end", text)
        self.chat.see("end")
        self.chat.config(state="disabled")

    def _append_area(self, widget: scrolledtext.ScrolledText, text: str) -> None:
        widget.config(state="normal")
        widget.insert("end", text)
        widget.see("end")
        widget.config(state="disabled")


def main() -> None:
    root = tk.Tk()
    try:
        from tkinter import font as tkfont
        tkfont.nametofont("TkDefaultFont").configure(family="Microsoft YaHei UI", size=10)
    except Exception:  # noqa: BLE001 - 非关键美化
        pass
    LmemApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
