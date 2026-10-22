# -*- coding: utf-8 -*-
"""UI 几何自检：检查关键控件是否溢出容器 / 文本是否超出控件宽度。"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from lmem import eftheme as ef  # noqa: E402
from lmem.nativeui import _enable_dpi_awareness  # noqa: E402

_enable_dpi_awareness()
ef.load_fonts()
import tkinter as tk  # noqa: E402
from tkinter import font as tkfont  # noqa: E402
from lmem.nativeui import LmemApp  # noqa: E402

root = tk.Tk()
ef.verify_fonts(root)
ef.install_ttk_styles(root)
app = LmemApp(root)
root.geometry("1180x780+40+30")

problems = []


def pump(sec=0.6):
    end = time.time() + sec
    while time.time() < end:
        root.update_idletasks()
        root.update()
        time.sleep(0.02)


pump()
root.geometry("1180x780+40+30")
pump()


def walk(widget, depth=0, out=None):
    for child in widget.winfo_children():
        out.append(child)
        walk(child, depth + 1, out)
    return out


def check_page(page):
    app.nav.select(page)
    pump(0.5)
    widgets = walk(app.pages[page], out=[])
    n_over, n_clip = 0, 0
    for w in widgets:
        try:
            x0, y0, x1, y1 = w.winfo_x(), w.winfo_y(), \
                w.winfo_x() + w.winfo_width(), w.winfo_y() + w.winfo_height()
            pw, ph = w.master.winfo_width(), w.master.winfo_height()
        except Exception:  # noqa: BLE001
            continue
        if x1 > pw + 2 and w.winfo_ismapped():
            n_over += 1
            if n_over <= 5:
                problems.append(
                    f"[{page}] {w.winfo_name()} 溢出父容器: x1={x1} > {pw}")
        # 文本截断：Label 文本宽于控件
        if isinstance(w, tk.Label) and w.winfo_ismapped():
            try:
                f = tkfont.Font(font=w.cget("font"))
                tw = f.measure(w.cget("text"))
                if tw > w.winfo_width() + 4:
                    n_clip += 1
                    if n_clip <= 5:
                        problems.append(
                            f"[{page}] Label 文本截断: {w.cget('text')[:28]!r} "
                            f"tw={tw} > w={w.winfo_width()}")
            except Exception:  # noqa: BLE001
                pass
        # Canvas 固定尺寸控件（按钮）文本溢出
        if isinstance(w, tk.Canvas) and getattr(w, "text", None):
            f = tkfont.Font(font=w._font)  # noqa: SLF001
            tw = f.measure(w.text)
            if tw > int(w.cget("width")) - w.pad_x:
                problems.append(f"[{page}] 按钮文本溢出: {w.text!r}")
    print(f"{page}: widgets={len(widgets)} 溢出={n_over} 截断={n_clip}")


for p in ("overview", "records", "link", "agents"):
    check_page(p)

print("---")
if problems:
    print("PROBLEMS:")
    for p in problems:
        print(" ", p)
else:
    print("几何自检通过：无溢出/截断")
root.destroy()
