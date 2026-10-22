# -*- coding: utf-8 -*-
"""带数据的视觉自查截图：构建 app → 启动 mock 记忆 → 载入示例 → 提问 → 四页截图。"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

OUT = ROOT / "runs" / "ui_shots"
OUT.mkdir(parents=True, exist_ok=True)

from PIL import ImageGrab  # noqa: E402
from lmem import eftheme as ef  # noqa: E402
from lmem.nativeui import _enable_dpi_awareness  # noqa: E402

_enable_dpi_awareness()
ef.load_fonts()
import tkinter as tk  # noqa: E402
from lmem.nativeui import DEMO_TEXT, LmemApp  # noqa: E402

root = tk.Tk()
ef.verify_fonts(root)
ef.install_ttk_styles(root)
app = LmemApp(root)
root.geometry("1180x780+40+30")


def pump(sec=0.6):
    end = time.time() + sec
    while time.time() < end:
        root.update_idletasks()
        root.update()
        time.sleep(0.02)


def shot(name):
    pump(0.8)
    x, y = root.winfo_rootx(), root.winfo_rooty()
    w, h = root.winfo_width(), root.winfo_height()
    ImageGrab.grab((x, y, x + w, y + h)).save(OUT / f"{name}.png")
    print("saved", name)


# 启动 mock 记忆系统（走应用同一条队列路径）
from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice  # noqa: E402

mem = InteractiveMemory(llm=LLMChoice(protocol="mock"),
                        embed=EmbedChoice(tier="none"),
                        store_path=":memory:")
app.q.put(("started", mem))
pump(1.0)

# 载入示例记忆（圆盘/看板/记录行都要有真实数据）
mem.ingest_text(DEMO_TEXT)
pump(0.6)

# 提问（mock 即时返回）
app._ask_text("我现在住在哪里？")
pump(0.8)
app._ask_text("我养了什么宠物？")
pump(0.8)

pump(0.8)
for page in ("overview", "records", "link", "agents"):
    app.nav.select(page)
    shot(page)

root.destroy()
print("done")
