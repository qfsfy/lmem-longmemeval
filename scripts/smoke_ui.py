# -*- coding: utf-8 -*-
"""离屏冒烟：构建桌面版 v3 全部页面并销毁（不进入主循环）。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from lmem import eftheme as ef  # noqa: E402
from lmem.nativeui import LmemApp  # noqa: E402

ef.load_fonts()
import tkinter as tk  # noqa: E402

root = tk.Tk()
root.withdraw()
ef.verify_fonts(root)
ef.install_ttk_styles(root)
app = LmemApp(root)
for page in ("records", "link", "agents", "overview"):
    app.nav.select(page)
    for _ in range(6):
        root.update_idletasks()
        root.update()
# 触发一次数据刷新
app._refresh_agents()
app._refresh_profiles()
app._refresh_records()
for _ in range(10):
    root.update()
print("UI smoke OK: pages built, agents:",
      sum(1 for _ in app.pages), "profiles:", len(app.profiles))
root.destroy()
