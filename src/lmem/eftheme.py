# -*- coding: utf-8 -*-
"""LMem 桌面版 v3 视觉层 —— 终末地工业风主题与 tkinter 组件库。

设计规则（固定，不可变）：
- 单一强调黄 #FFFA00：只做填充，只表示「当前位置 / 可点 / 提醒」；
  浅色主题里黄色从不作为线或文字颜色。
- 切角 = 可点击；正文、展示栏目一律直角。
- 英文小字宽体大写在 上，中文黑体加粗在 下。
- 编号、日期、计数等数字一律真实数据。
- 1px 细线分区，无圆角、无投影、无发光、无装饰渐变。
- 红色只用于删除。
- 动效短、硬、机械；系统「减少动态效果」开启时全部关闭。

字体：创建 Tk 前调用 load_fonts() 私有加载打包的 Saira 静态字体
（wdth 112/125，OFL 许可，见 assets/fonts/），再在 Tk 后调用
verify_fonts()；加载失败自动回退 Bahnschrift。中文用系统黑体。
"""

from __future__ import annotations

import ctypes
import random
from pathlib import Path
from tkinter import Canvas, Frame, Label, Widget
from tkinter import font as tkfont
from tkinter import ttk

# ---------------------------------------------------------------- 颜色 token
LIGHT = {
    "paper": "#F4F4F2",      # 页面底
    "panel": "#FFFFFF",      # 面板、输入
    "ink": "#161616",        # 文字与重要线条
    "ink2": "#5C5C5C",       # 次要文字
    "rule": "#D9D9D6",       # 1px 细线
    "chip": "#E4E4E0",       # 安静填充：次按钮、筛选块
    "signal": "#FFFA00",     # 强调黄：填充专用
    "on_signal": "#161616",
    "danger": "#B3261E",     # 仅删除
    "tag_bg": "#161616",
    "tag_fg": "#FFFFFF",
    "bar": "#161616",        # 命令栏（两套主题下都是深色）
    "bar_text": "#EDEDED",
    "bar_dim": "#8A8A8A",
    "bar_hover": "#2A2A2A",
    "hatch": "#DBDBD7",      # 斜线纹（墨 22% 的近似）
    "row_hover": "#FAFAF8",
    "tri": ("#FF00F0", "#FFFA00", "#00FFA2"),  # 三色条：品红 / 黄 / 薄荷绿
}

FONT_EN = "Saira SemiExpanded"      # wdth 112：界面、数字
FONT_EN_WIDE = "Saira Expanded"     # wdth 125：眉标、字标
FONT_CN = "Microsoft YaHei UI"
FONT_MONO = "Consolas"

CUT = {"tag": 7, "button": 8, "panel": 26}
_FONT_DIR = Path(__file__).resolve().parent / "assets" / "fonts"

_fallbacks: dict[str, str] = {}
_reduced_motion: bool | None = None


# ---------------------------------------------------------------- 字体
def load_fonts() -> None:
    """在创建 Tk 之前调用：私有加载打包字体（仅本进程可见，无需安装）。"""
    if _fallbacks:
        return
    _fallbacks.update({FONT_EN: FONT_EN, FONT_EN_WIDE: FONT_EN_WIDE,
                       FONT_MONO: FONT_MONO})
    try:
        gdi = ctypes.windll.gdi32
        for ttf in sorted(_FONT_DIR.glob("Saira-*.ttf")):
            gdi.AddFontResourceExW(str(ttf), 0x10, 0)  # FR_PRIVATE
    except Exception:  # noqa: BLE001 - 任何失败都在 verify 阶段回退
        pass


def verify_fonts(root) -> None:
    """Tk 创建后调用：探测字体是否可用，登记回退。"""
    fams = set(tkfont.families(root))
    if FONT_EN not in fams:
        fb = "Bahnschrift" if "Bahnschrift" in fams else "TkDefaultFont"
        _fallbacks[FONT_EN] = fb
        _fallbacks[FONT_EN_WIDE] = fb
    elif FONT_EN_WIDE not in fams:
        _fallbacks[FONT_EN_WIDE] = FONT_EN


def f_en(size: int, weight: str = "normal") -> tuple:
    return (_fallbacks.get(FONT_EN, FONT_EN), size, weight)


def f_wide(size: int, weight: str = "normal") -> tuple:
    return (_fallbacks.get(FONT_EN_WIDE, FONT_EN_WIDE), size, weight)


def f_cn(size: int, weight: str = "normal") -> tuple:
    return (FONT_CN, size, weight)


def f_mono(size: int) -> tuple:
    return (_fallbacks.get(FONT_MONO, FONT_MONO), size)


# ---------------------------------------------------------------- 动效
def reduced_motion() -> bool:
    """Windows「显示动画」关闭 → 全部动效关闭。"""
    global _reduced_motion
    if _reduced_motion is None:
        _reduced_motion = False
        try:
            v = ctypes.c_int(0)
            if ctypes.windll.user32.SystemParametersInfoW(
                    0x1042, 0, ctypes.byref(v), 0):  # SPI_GETCLIENTAREAANIMATION
                _reduced_motion = not bool(v.value)
        except Exception:  # noqa: BLE001
            pass
    return _reduced_motion


# ---------------------------------------------------------------- 基础形状
def chamfer_poly(x0, y0, x1, y1, cut, corner="br"):
    """直角矩形 + 指定角切角的多边形顶点列表。corner: br/tr/bl/tl。"""
    pts = {
        "br": [(x0, y0), (x1, y0), (x1, y1 - cut), (x1 - cut, y1), (x0, y1)],
        "tr": [(x0, y0), (x1 - cut, y0), (x1, cut), (x1, y1), (x0, y1)],
        "bl": [(x0, y0), (x1, y0), (x1, y1), (x0 + cut, y1), (x0, y1 - cut)],
        "tl": [(x0 + cut, y0), (x1, y0), (x1, y1), (x0, y1), (x0, cut)],
    }[corner]
    return [c for p in pts for c in p]


def draw_hatch(cv: Canvas, x0, y0, x1, y1, color=None, step=9):
    """45° 斜线纹（空状态 / 禁用 / 处理中）。"""
    color = color or LIGHT["hatch"]
    h = y1 - y0
    x = x0 - h
    while x < x1:
        sx = max(x, x0)
        sy = y0 + (sx - x)
        ey = min(y0 + (x + h), y1)
        ex = x0 + (ey - y0)
        cv.create_line(sx, sy, ex, ey, fill=color, width=1)
        x += step


# ---------------------------------------------------------------- 切角按钮
class ChamferButton(Canvas):
    """切角按钮：悬停/按下时强调黄从左擦入；禁用铺斜线纹；完成时黄色穿过一次。

    kind: primary（墨底白字，主操作，每组一个）/ default（安静灰底）/
          ghost（透明，弱操作）/ danger（红色，仅删除）/ chip（筛选块，
          set_current(True) 时黄底表示当前位置）
    """

    def __init__(self, master, text="", command=None, kind="default", *,
                 en_label=None, small=False, width=None, height=None,
                 font=None, cut=None, padx=None, **kw):
        self.kind = kind
        self.cut = cut if cut is not None else (CUT["button"] if not small
                                                else CUT["tag"])
        self.pad_x = padx if padx is not None else (16 if not small else 11)
        self._wipe = 0.0
        self._target = 0.0
        self._anim = None
        self._flash_job = None
        self._flash_lead = None
        self._disabled = False
        self._current = False
        self._hover = False
        self._pressed = False
        self._focused = False
        self.command = command
        self._font = tkfont.Font(font=font or (f_cn(10, "bold") if not small
                                               else f_cn(9, "bold")))
        self._en_font = tkfont.Font(font=f_wide(7, "bold"))
        self.text = text
        self.en_label = en_label
        self._remeasure(width)
        super().__init__(master, width=self._bw, height=(height or
                                                        (34 if not small else 26)),
                         highlightthickness=0, bd=0, **kw)
        try:
            self.configure(background=master.cget("background"))
        except Exception:  # noqa: BLE001
            self.configure(background=LIGHT["paper"])
        self._draw()
        self.bind("<Enter>", lambda e: self._set_hover(True))
        self.bind("<Leave>", lambda e: (self._set_hover(False),
                                        self._set_press(False)))
        self.bind("<Button-1>", self._on_click)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<FocusIn>", lambda e: self._set_focus(True))
        self.bind("<FocusOut>", lambda e: self._set_focus(False))
        self.bind("<Return>", lambda e: self.invoke())
        self.bind("<space>", lambda e: self.invoke())

    # ------------------------------------------------------------ 尺寸/文本
    def _remeasure(self, width=None):
        w_text = self._font.measure(self.text) + self.pad_x * 2
        w_en = self._en_font.measure(self.en_label or "") + self.pad_x * 2 + self.cut
        # _bw：按钮请求宽度（不得叫 _w——那是 tkinter 的控件路径内部属性）
        self._bw = width or max(w_text, w_en, self.pad_x * 2 + self.cut + 4)

    def config_text(self, text=None, en_label=None):
        if text is not None:
            self.text = text
        if en_label is not None:
            self.en_label = en_label
        self._remeasure()
        self.configure(width=self._bw)
        self._draw()

    # ------------------------------------------------------------ 状态
    def _set_hover(self, on):
        self._hover = on
        self._retarget()

    def _set_press(self, on):
        self._pressed = on
        self._retarget()

    def _retarget(self):
        if self._disabled:
            self._target = 0.0
        elif self.kind == "chip":
            self._target = 1.0 if (self._current or self._hover) else 0.0
        else:
            self._target = 1.0 if (self._hover or self._pressed) else 0.0
        self._animate()

    def _set_focus(self, on):
        self._focused = on
        self._draw()

    def set_current(self, on=True):
        self._current = on
        self._retarget()

    def set_enabled(self, on=True):
        self._disabled = not on
        self._retarget()

    def invoke(self):
        if not self._disabled and self.command:
            self.flash_done()
            self.command()

    # ------------------------------------------------------------ 动效
    def _animate(self):
        if self._anim is not None:
            return
        if reduced_motion():
            self._wipe = self._target
            self._draw()
            return

        def step():
            if not self.winfo_exists():   # 控件可能已随列表重建被销毁
                self._anim = None
                return
            d = 0.24 if self._target > self._wipe else -0.34
            self._wipe = max(0.0, min(1.0, self._wipe + d))
            if abs(self._wipe - self._target) < 0.01:
                self._wipe = self._target
                self._draw()
                self._anim = None
            else:
                self._draw()
                self._anim = self.after(16, step)

        self._anim = self.after(16, step)

    def flash_done(self):
        """完成反馈：一条黄色自左向右穿过一次。"""
        if reduced_motion() or self.kind == "danger" or self._flash_job:
            return
        self._flash_lead = 0.0

        def sweep():
            if not self.winfo_exists():   # 控件可能已随列表重建被销毁
                self._flash_job = None
                self._flash_lead = None
                return
            self._flash_lead += 0.10
            if self._flash_lead >= 1.1:
                self._flash_lead = None
                self._flash_job = None
                self._draw()
                return
            self._draw()
            self._flash_job = self.after(30, sweep)

        self._draw()
        self._flash_job = self.after(30, sweep)

    # ------------------------------------------------------------ 绘制
    def _draw(self):
        cv = self
        cv.delete("all")
        w, h = int(cv.cget("width")), int(cv.cget("height"))
        cut = max(2, min(self.cut, h - 4, w - 4))
        bg = self.cget("background")

        if self._disabled:
            cv.create_polygon(chamfer_poly(0, 0, w, h, cut), fill=LIGHT["panel"],
                              outline=LIGHT["rule"])
            draw_hatch(cv, 2, 2, w - 2, h - 2)
            col = LIGHT["ink2"]
        else:
            base = {"primary": LIGHT["ink"], "default": LIGHT["chip"],
                    "ghost": bg, "danger": LIGHT["panel"],
                    "chip": LIGHT["chip"]}[self.kind]
            outline = {"primary": LIGHT["ink"], "default": LIGHT["chip"],
                       "ghost": bg, "danger": LIGHT["danger"],
                       "chip": LIGHT["chip"]}[self.kind]
            cv.create_polygon(chamfer_poly(0, 0, w, h, cut), fill=base,
                              outline=outline)
            if self._wipe > 0:  # 擦入色：默认强调黄；删除类操作擦入红色
                ww = max(w * self._wipe, cut + 2)
                wipe_fill = LIGHT["danger"] if self.kind == "danger" \
                    else LIGHT["signal"]
                poly = chamfer_poly(0, 0, w, h, cut) if ww >= w - 1 else \
                    [(0, 0), (ww, 0), (ww, h), (0, h)]
                cv.create_polygon(poly, fill=wipe_fill, outline="")
            if self._flash_lead is not None:  # 完成反馈的黄条穿过
                x = int(w * self._flash_lead)
                cv.create_rectangle(x - 7, 0, x, h, fill=LIGHT["signal"],
                                    outline="")
            col = self._text_color()

        cy = h // 2
        if self.en_label and self.text:
            cv.create_text(self.pad_x, cy - 7, anchor="w", text=self.en_label,
                           fill=col, font=self._en_font)
            cv.create_text(self.pad_x, cy + 8, anchor="w", text=self.text,
                           fill=col, font=self._font)
        elif self.en_label:
            cv.create_text(w // 2, cy, text=self.en_label, fill=col,
                           font=self._en_font)
        else:
            cv.create_text(w // 2, cy, text=self.text, fill=col,
                           font=self._font)
        if self._focused:  # 键盘焦点可见
            cv.create_rectangle(2, 2, w - 3, h - 3, outline=LIGHT["ink"],
                                width=1)

    def _text_color(self):
        if self._disabled:
            return LIGHT["ink2"]
        if self.kind == "danger":
            return "#FFFFFF" if self._wipe > 0 else LIGHT["danger"]
        if self.kind == "primary":
            return LIGHT["on_signal"] if self._wipe > 0 else "#FFFFFF"
        return LIGHT["ink"]
    def _on_click(self, _e):
        self._set_press(True)
        self.focus_set()

    def _on_release(self, _e):
        if self._pressed:
            self._set_press(False)
            self.invoke()

    def destroy(self):
        for job in (getattr(self, "_anim", None),
                    getattr(self, "_flash_job", None)):
            if job is not None:
                try:
                    self.after_cancel(job)
                except Exception:  # noqa: BLE001 - 控件已销毁
                    pass
        super().destroy()


# ---------------------------------------------------------------- 区头
class SectionHeader(Frame):
    """// ENGLISH 宽体小字在上 + 中文粗体在下 + 底部 1px 细线。

    自 pack（fill=x）；右侧操作区用 self.right（已 pack 到标题行右端）。
    """

    def __init__(self, master, en: str, cn: str, *, pady=(0, 0)):
        super().__init__(master, background=LIGHT["paper"])
        Rule(self).pack(side="bottom", fill="x", pady=(4, 0))  # 先占底边，贯穿整行
        left = Frame(self, background=LIGHT["paper"])
        left.pack(side="left", anchor="nw")
        Label(left, text=f"// {en.upper()}", font=f_wide(8, "bold"),
              fg=LIGHT["ink2"], background=LIGHT["paper"],
              anchor="w").pack(anchor="w")
        Label(left, text=cn, font=f_cn(15, "bold"), fg=LIGHT["ink"],
              background=LIGHT["paper"], anchor="w").pack(anchor="w", pady=(1, 4))
        self.right = Frame(self, background=LIGHT["paper"])
        self.right.pack(side="right", anchor="se", pady=(0, 8))
        self.pack(fill="x", anchor="nw", pady=pady)


class Rule(Frame):
    """1px 细线（用 Canvas 保证视觉 1px）。"""

    def __init__(self, master, color=None):
        super().__init__(master, height=1, background=_bg_of(master, LIGHT["paper"]))
        self._color = color or LIGHT["rule"]
        self._cv = Canvas(self, height=1, highlightthickness=0, bd=0,
                          background=_bg_of(master, LIGHT["paper"]))
        self._cv.pack(fill="x")
        self._cv.bind("<Configure>", lambda e: self._draw())

    def _draw(self):
        self._cv.delete("all")
        w = int(self._cv.winfo_width()) or int(self._cv.winfo_reqwidth()) or 3000
        self._cv.create_line(0, 0, w, 0, fill=self._color)


def _bg_of(widget, default):
    try:
        return widget.cget("background")
    except Exception:  # noqa: BLE001
        return default


# ---------------------------------------------------------------- 细节部件
def field_label(master, parts, *, size=9, color=None, weight="normal",
                family=None) -> Label:
    """字段：竖线分隔的元数据行（只放真实数据）。纯 ASCII 内容用宽体英文字体。"""
    text = " │ ".join(str(p) for p in parts if p not in (None, ""))
    if family is None:
        family = FONT_EN if text.isascii() else FONT_CN
    return Label(master, text=text,
                 font=(family, size, weight),
                 fg=color or LIGHT["ink2"], bd=0,
                 background=_bg_of(master, LIGHT["paper"]))


class TagNum(Canvas):
    """编号标签（如 No.024）：墨底白字右下切角；current=True 黄底。"""

    def __init__(self, master, text: str, *, current=False, size=8):
        f = tkfont.Font(font=f_en(size, "bold"))
        w = f.measure(text) + 14
        h = size * 2 + 6
        super().__init__(master, width=w, height=h, highlightthickness=0, bd=0,
                         background=_bg_of(master, LIGHT["paper"]))
        self.create_polygon(chamfer_poly(0, 0, w, h, 6),
                            fill=LIGHT["signal"] if current else LIGHT["tag_bg"],
                            outline="")
        self.create_text(w // 2, h // 2, text=text,
                         fill=LIGHT["on_signal"] if current else LIGHT["tag_fg"],
                         font=f)


class StatusChip(Canvas):
    """状态：实线框=已接入 / 虚线框=文件在未接入 / 灰字=未检测到。"""

    def __init__(self, master, text: str, state: str):
        self._text, self._state = text, state
        self._f = tkfont.Font(font=f_cn(9, "bold"))
        self._cw = self._f.measure(text) + 18
        super().__init__(master, width=self._cw, height=22, highlightthickness=0,
                         bd=0, background=_bg_of(master, LIGHT["paper"]))
        self._draw()

    def set(self, text: str, state: str):
        """原地更新（不重建控件，避免 pack 位置变化）。"""
        self._text, self._state = text, state
        self._cw = self._f.measure(text) + 18
        self.configure(width=self._cw)
        self._draw()

    def _draw(self):
        self.delete("all")
        w = self._cw
        if self._state == "on":
            self.create_rectangle(0, 0, w - 1, 21, outline=LIGHT["ink"],
                                  width=1)
            self.create_text(w // 2, 11, text=self._text, fill=LIGHT["ink"],
                             font=self._f)
        elif self._state == "off":
            self.create_rectangle(0, 0, w - 1, 21, outline=LIGHT["ink2"],
                                  width=1, dash=(3, 2))
            self.create_text(w // 2, 11, text=self._text, fill=LIGHT["ink2"],
                             font=self._f)
        else:
            self.create_text(w // 2, 11, text=self._text, fill=LIGHT["ink2"],
                             font=self._f)


class Banner(Frame):
    """提示条：白底细框 + 黄色小旗（出错/注意，不用红色）。"""

    def __init__(self, master):
        super().__init__(master, background=LIGHT["panel"],
                         highlightthickness=1,
                         highlightbackground=LIGHT["rule"])
        flag = Canvas(self, width=10, height=16, highlightthickness=0, bd=0,
                      background=LIGHT["panel"])
        flag.pack(side="left", padx=(10, 6), pady=8)
        flag.create_polygon(0, 0, 9, 0, 0, 12, fill=LIGHT["signal"], outline="")
        self.label = Label(self, text="", font=f_cn(10), fg=LIGHT["ink"],
                           background=LIGHT["panel"], justify="left",
                           wraplength=520, anchor="w")
        self.label.pack(side="left", fill="x", expand=True, pady=8,
                        padx=(0, 10))
        self.pack_forget()

    def show(self, text: str):
        self.label.configure(text=text)
        self.pack(fill="x")

    def hide(self):
        self.pack_forget()


# ---------------------------------------------------------------- 侧边命令栏
class SideNav(Frame):
    """深色命令栏：三色条 + 字标 + 分区导航（当前 = 黄块切角）+ 底部真实统计。"""

    def __init__(self, master, items, on_select, *, width=196):
        super().__init__(master, width=width, background=LIGHT["bar"])
        self.pack_propagate(False)
        self.on_select = on_select
        self._items = {key: (en, cn) for key, en, cn in items}
        self._states: dict[str, dict] = {}
        bar = LIGHT["bar"]

        strip = Canvas(self, height=3, highlightthickness=0, bd=0,
                       background=bar)
        strip.pack(fill="x")
        self.update_idletasks()
        strip.bind("<Configure>", lambda e: self._draw_strip(strip))

        head = Frame(self, background=bar)
        head.pack(fill="x", padx=20, pady=(18, 14))
        self._wordmark = Label(head, text="LMEM", font=f_wide(24, "bold"),
                               fg=LIGHT["bar_text"], background=bar)
        self._wordmark.pack(anchor="w")
        Label(head, text="LONG-TERM MEMORY", font=f_wide(7, "bold"),
              fg=LIGHT["bar_dim"], background=bar).pack(anchor="w")
        self._scramble()

        for key, en, cn in items:
            self._make_item(key, en, cn)

        # 仪表插槽（应用可放 Dial 等真实数据仪表；位于导航项与底部统计之间）
        self.dial_slot = Frame(self, background=bar)
        self.dial_slot.pack(fill="x", padx=18, pady=(10, 0))

        self._foot = Frame(self, background=bar)
        self._foot.pack(fill="x", padx=20, pady=(6, 16), side="bottom")
        self._stat_big = Label(self._foot, text="", font=f_en(12, "bold"),
                               fg=LIGHT["bar_text"], background=bar,
                               anchor="w")
        self._stat_big.pack(anchor="w")
        self._stat_sub = Label(self._foot, text="", font=f_cn(8),
                               fg=LIGHT["bar_dim"], background=bar,
                               anchor="w", justify="left")
        self._stat_sub.pack(anchor="w")

    @staticmethod
    def _draw_strip(strip: Canvas):
        strip.delete("all")
        w = max(int(strip.winfo_width()), 10)
        third = w // 3
        for i, col in enumerate(LIGHT["tri"]):
            x0 = i * third
            x1 = w if i == len(LIGHT["tri"]) - 1 else (i + 1) * third
            strip.create_rectangle(x0, 0, x1, 3, fill=col, outline="")

    def _make_item(self, key, en, cn):
        bar = LIGHT["bar"]
        cv = Canvas(self, height=52, highlightthickness=0, bd=0,
                    background=bar, cursor="hand2")
        cv.pack(fill="x")
        self._states[key] = {"cv": cv, "current": False, "hover": False}
        cv.bind("<Button-1>", lambda e, k=key: self.select(k))
        cv.bind("<Enter>", lambda e, k=key: self._hover(k, True))
        cv.bind("<Leave>", lambda e, k=key: self._hover(k, False))
        self._render(key)

    def _hover(self, key, on):
        self._states[key]["hover"] = on
        self._render(key)

    def select(self, key):
        for k, st in self._states.items():
            st["current"] = (k == key)
            self._render(k)
        self.on_select(key)

    def _render(self, key):
        cv: Canvas = self._states[key]["cv"]
        cv.delete("all")
        w = max(int(cv.winfo_width()), int(self.cget("width")), 190)
        cur = self._states[key]["current"]
        hov = self._states[key]["hover"]
        en, cn = self._items[key]
        if cur:
            cv.configure(background=LIGHT["bar"])
            cv.create_polygon(chamfer_poly(12, 4, w - 12, 48, 7),
                              fill=LIGHT["signal"], outline="")
            en_col = cn_col = LIGHT["on_signal"]
        elif hov:
            cv.configure(background=LIGHT["bar_hover"])
            cv.create_line(12, 26, 18, 26, fill=LIGHT["signal"], width=4)
            en_col, cn_col = LIGHT["bar_text"], "#FFFFFF"
        else:
            cv.configure(background=LIGHT["bar"])
            en_col, cn_col = LIGHT["bar_dim"], LIGHT["bar_text"]
        cv.create_text(28, 19, anchor="w", text=en.upper(),
                       font=f_wide(7, "bold"), fill=en_col)
        cv.create_text(28, 36, anchor="w", text=cn, font=f_cn(11, "bold"),
                       fill=cn_col)

    def _scramble(self):
        """字标入场：乱码后落定（减少动态效果时跳过）。"""
        if reduced_motion():
            return
        final = "LMEM"
        chars = "AZKXWMEN0137/"
        state = {"i": 0}

        def tick():
            i = state["i"]
            state["i"] += 1
            if i >= 6:
                self._wordmark.configure(text=final)
                return
            n = 1 + i // 3
            self._wordmark.configure(
                text=final[:n] + "".join(random.choice(chars)
                                         for _ in range(len(final) - n)))
            self.after(45, tick)

        self.after(45, tick)

    def set_stats(self, big: str, sub: str):
        self._stat_big.configure(text=big)
        self._stat_sub.configure(text=sub)


# ---------------------------------------------------------------- 记录行
class RecordRow(Frame):
    """记录行：编号 / 元数据 / 内容，细线分隔；选中 = 左侧当前位置条 + 右移 6px。"""

    def __init__(self, master, no: str, meta: list[str], content: str, *,
                 on_click=None, on_double=None, selected=False,
                 max_chars=120, bg=None):
        self._bg = bg or LIGHT["panel"]
        super().__init__(master, background=self._bg)
        self._selected = False
        self._hover = False
        outer = Frame(self, background=self._bg)
        outer.pack(fill="x")
        self._trace = Canvas(outer, width=4, height=36, highlightthickness=0,
                             bd=0, background=self._bg)
        self._trace.pack(side="left", fill="y")
        inner = Frame(outer, background=self._bg)
        inner.pack(side="left", fill="x", expand=True)
        self._pad = Frame(inner, width=12, height=1, background=self._bg)
        self._pad.pack(side="left")
        row1 = Frame(inner, background=self._bg)
        row1.pack(fill="x", anchor="w", pady=(6, 0))
        TagNum(row1, no).pack(side="left")
        for m in meta:
            Label(row1, text=m, font=f_en(9, "bold"), fg=LIGHT["ink"],
                  background=self._bg).pack(side="left", padx=(12, 0))
        row2 = Frame(inner, background=self._bg)
        row2.pack(fill="x", anchor="w", pady=(2, 8))
        shown = content if len(content) <= max_chars else \
            content[:max_chars] + " …"
        self._content = Label(row2, text=shown, font=f_cn(10), fg=LIGHT["ink"],
                              background=self._bg, anchor="w", justify="left")
        self._content.pack(fill="x")
        Rule(self).pack(fill="x")
        clickable = [self, outer, inner, row1, row2, self._pad, self._content,
                     self._trace]
        for w in clickable:
            w.bind("<Button-1>", lambda e: on_click and on_click())
            w.bind("<Double-Button-1>", lambda e: on_double and on_double())
            w.bind("<Enter>", lambda e: self._set_hover(True))
            w.bind("<Leave>", lambda e: self._set_hover(False))
        self.set_selected(selected)

    def _recolor(self, widget, color):
        try:
            widget.configure(background=color)
        except Exception:  # noqa: BLE001
            return
        for child in widget.winfo_children():
            self._recolor(child, color)

    def _current_bg(self):
        return LIGHT["row_hover"] if (self._hover and not self._selected) \
            else self._bg

    def _set_hover(self, on):
        self._hover = on
        if not self._selected:
            self._recolor(self, self._current_bg())

    def set_selected(self, on):
        self._selected = on
        color = self._bg
        self._recolor(self, color)
        self._trace.delete("all")
        if on:
            self._trace.create_rectangle(0, 0, 4, 36, fill=LIGHT["ink"],
                                         outline="")
            self._pad.configure(width=18)   # 选中整行右移 6px
        else:
            self._pad.configure(width=12)


class ScrollList(Frame):
    """Canvas 滚动容器（记录行列表）。"""

    def __init__(self, master, *, height=260, bg=None):
        super().__init__(master, background=bg or LIGHT["panel"])
        self._c = Canvas(self, highlightthickness=1, highlightbackground=LIGHT["rule"],
                         highlightcolor=LIGHT["ink"],
                         background=bg or LIGHT["panel"], height=height, bd=0)
        sb = ttk.Scrollbar(self, orient="vertical", command=self._c.yview)
        sb.pack(side="right", fill="y")
        self._c.pack(side="left", fill="both", expand=True)
        self._inner = Frame(self._c, background=bg or LIGHT["panel"])
        self._win = self._c.create_window(0, 0, window=self._inner, anchor="nw")
        self._c.configure(yscrollcommand=sb.set)
        self._inner.bind("<Configure>",
                         lambda e: self._c.configure(
                             scrollregion=self._c.bbox("all")))
        self._c.bind("<Configure>",
                     lambda e: self._c.itemconfigure(self._win, width=e.width))
        # 指针进入子控件会触发画布的 NotifyInferior Leave——只在指针
        # 真正离开整个列表时才解绑滚轮，否则滚轮在行内容上会失效
        self._c.bind("<Enter>", lambda e: self._bind_wheel())
        self._c.bind("<Leave>", lambda e: self._leave_wheel())

    def _bind_wheel(self):
        self.bind_all("<MouseWheel>",
                      lambda e: self._c.yview_scroll(
                          int(-e.delta / 120) * 3, "units"))

    def _leave_wheel(self):
        x, y = self.winfo_pointerxy()
        w = self.winfo_containing(x, y)
        while w is not None and w is not self:
            w = getattr(w, "master", None)
        if w is None:   # 指针已在列表之外
            self.unbind_all("<MouseWheel>")

    @property
    def inner(self) -> Frame:
        return self._inner

    def clear(self):
        for child in self.inner.winfo_children():
            child.destroy()


# ---------------------------------------------------------------- 看板
class Kanban(Canvas):
    """数据看板：白板、顶边一段粗墨页签、朝中心的角切掉、大数字 + 小标签。

    mark=True 时大数字垫黄（需要处理的数字）；cut_corner 选择朝中心切掉的角
    （左列 "tr"、右列 "tl"）。
    """

    def __init__(self, master, label_en: str, label_cn: str, *,
                 big_size=26, mark=False, height=92, width=220,
                 cut_corner="tr"):
        super().__init__(master, height=height, width=width,
                         highlightthickness=0, bd=0,
                         background=_bg_of(master, LIGHT["paper"]))
        self._en = label_en
        self._cn = label_cn
        self._big = big_size
        self._mark = mark
        self._corner = cut_corner
        self._value = "0"
        self._sub = ""
        self.bind("<Configure>", lambda e: self._draw())

    def set(self, value: str, sub: str = ""):
        self._value = value
        self._sub = sub
        self._draw()

    def _draw(self):
        self.delete("all")
        w = max(self.winfo_width(), 60)
        h = max(self.winfo_height(), 60)
        cut = 14 if self._big < 24 else CUT["panel"]
        # 白板（先画），朝中心角切掉
        if self._corner == "tl":
            pts = [(cut, 1), (w - 1, 1), (w - 1, h - 1), (1, h - 1), (1, 1 + cut)]
        else:
            pts = [1, 1, (w - 1 - cut, 1), (w - 1, 1 + cut), (w - 1, h - 1),
                   (1, h - 1)]
        self.create_polygon(*pts, fill=LIGHT["panel"], outline=LIGHT["rule"])
        # 顶边一段粗墨页签（白板之上，约 14% 宽；tl 切角时避开切角区）
        tab = max(26, int(w * 0.14))
        tx0 = cut if self._corner == "tl" else 1
        self.create_rectangle(tx0, 1, tab, 6, fill=LIGHT["ink"], outline="")
        x0 = 16
        self.create_text(x0, 22, anchor="w", text=self._en.upper(),
                         font=f_wide(7, "bold"), fill=LIGHT["ink2"])
        self.create_text(x0, 36, anchor="w", text=self._cn,
                         font=f_cn(10, "bold"), fill=LIGHT["ink"])
        y_big = int(h * 0.62) if self._big < 24 else int(h * 0.68)
        if self._mark:
            tw = tkfont.Font(font=f_en(self._big, "bold")).measure(self._value)
            self.create_rectangle(x0 - 2, y_big - self._big + 8,
                                  x0 + tw + 6, y_big + 10,
                                  fill=LIGHT["signal"], outline="")
        self.create_text(x0, y_big, anchor="w", text=self._value,
                         font=f_en(self._big, "bold"), fill=LIGHT["ink"])
        if self._sub:
            self.create_text(x0 + 4, h - 15, anchor="w", text=self._sub,
                             font=f_cn(8), fill=LIGHT["ink2"])


# ---------------------------------------------------------------- 圆盘仪表
class Dial(Canvas):
    """分段圆盘仪表（深色命令栏用）：展示真实占比数据（如记忆构成）。

    segments: [(label, value)]；分段用灰阶，仅当某一类占比 >85%
    （记忆库快被单一类别灌满，真正需要看一眼）时该段用强调黄。
    未启动时虚线圆环 + 一句完整说明。
    """

    _GREYS = ["#8A8A8A", "#6E6E6E", "#5C5C5C", "#4A4A4A", "#404040"]
    _ALERT_SHARE = 0.85

    def __init__(self, master, *, size=118, thickness=12, title_en="",
                 title_cn=""):
        self._size = size
        self._thickness = thickness
        self._legend_h = 5 * 16 + 14   # 5 行图例 + 底部余量（不裁字）
        super().__init__(master, width=size, height=size + self._legend_h + 30,
                         highlightthickness=0, bd=0,
                         background=_bg_of(master, LIGHT["bar"]))
        self._title_en = title_en
        self._title_cn = title_cn
        self._segments: list[tuple[str, int]] = []
        self._sub = ""
        self.bind("<Configure>", lambda e: self._draw())

    def set(self, segments: list[tuple[str, int]], sub: str = ""):
        self._segments = [(l, v) for l, v in segments if v > 0]
        self._sub = sub
        self._draw()

    def _draw(self):
        self.delete("all")
        w = max(self.winfo_width(), self._size)
        s = self._size
        if self._title_en:
            self.create_text(0, 2, anchor="nw",
                             text=f"// {self._title_en.upper()}",
                             font=f_wide(7, "bold"), fill=LIGHT["bar_dim"])
        if self._title_cn:
            self.create_text(0, 15, anchor="nw", text=self._title_cn,
                             font=f_cn(9, "bold"), fill=LIGHT["bar_text"])
        cx, cy = w // 2, 30 + s // 2
        r = s // 2 - 7           # 留出描边宽度，避免圆环贴画布边裁 1px
        bbox = (cx - r, cy - r, cx + r, cy + r)
        total = sum(v for _, v in self._segments)
        if total <= 0:
            self.create_oval(bbox, outline=LIGHT["bar_hover"], width=2,
                             dash=(4, 3))
            self.create_text(cx, cy, text=self._sub or "启动系统后这里显示记忆构成",
                             font=f_cn(8), fill=LIGHT["bar_dim"])
            return
        # 告警判定：单一类别占比 >85% 才用强调黄（其余一律灰阶）
        alert_idx = -1
        if len(self._segments) >= 1 and \
                max(v for _, v in self._segments) / total > self._ALERT_SHARE:
            alert_idx = max(range(len(self._segments)),
                            key=lambda i: self._segments[i][1])
        # 分段：从正午起顺时针，段间留 3° 缝
        frac = 0.0
        ordered = sorted(self._segments, key=lambda t: -t[1])
        for i, (_, v) in enumerate(ordered):
            a0 = frac
            frac += v / total
            col = LIGHT["signal"] if i == alert_idx else self._GREYS[i %
                                                                      len(self._GREYS)]
            self.create_arc(bbox, start=90 - a0 * 360,
                            extent=-(v / total) * 360 + 3, style="arc",
                            outline=col, width=self._thickness)
        # 圆心：总数（真实数字）
        self.create_text(cx, cy - 7, text=str(total), font=f_en(15, "bold"),
                         fill=LIGHT["bar_text"])
        self.create_text(cx, cy + 10, text="TOTAL", font=f_wide(6, "bold"),
                         fill=LIGHT["bar_dim"])
        # 图例（真实计数）
        y = 30 + s + 8
        for i, (label, v) in enumerate(ordered[:5]):
            col = LIGHT["signal"] if i == alert_idx else \
                self._GREYS[i % len(self._GREYS)]
            self.create_rectangle(0, y, 7, y + 7, fill=col, outline="")
            self.create_text(12, y - 1, anchor="nw", text=label,
                             font=f_cn(8), fill=LIGHT["bar_text"])
            self.create_text(w - 4, y - 1, anchor="ne", text=str(v),
                             font=f_en(8, "bold"), fill=LIGHT["bar_text"])
            y += 16


# ---------------------------------------------------------------- 输入部件
def styled_entry(master, **kw) -> "tkinter.Entry":
    """扁平输入框：白底 + 1px 细线；聚焦时细线变墨（当前位置）。"""
    import tkinter as tk
    opts = dict(relief="flat", font=f_cn(10), fg=LIGHT["ink"],
                insertbackground=LIGHT["ink"], highlightthickness=1,
                highlightbackground=LIGHT["rule"],
                highlightcolor=LIGHT["ink"], background=LIGHT["panel"], bd=0)
    opts.update(kw)
    return tk.Entry(master, **opts)


def styled_text(master, **kw) -> "tkinter.Text":
    import tkinter as tk
    opts = dict(relief="flat", font=f_cn(10), fg=LIGHT["ink"],
                insertbackground=LIGHT["ink"], highlightthickness=1,
                highlightbackground=LIGHT["rule"],
                highlightcolor=LIGHT["ink"], background=LIGHT["panel"],
                bd=0, padx=10, pady=8)
    opts.update(kw)
    return tk.Text(master, **opts)


# ---------------------------------------------------------------- ttk 样式
def install_ttk_styles(root) -> None:
    st = ttk.Style(root)
    try:
        st.theme_use("clam")
    except Exception:  # noqa: BLE001
        pass
    st.configure(".", background=LIGHT["paper"], foreground=LIGHT["ink"])
    st.configure("EF.TFrame", background=LIGHT["paper"])
    st.configure("EFPanel.TFrame", background=LIGHT["panel"])
    st.configure("EFBar.TFrame", background=LIGHT["bar"])
    st.configure("EF.TLabel", background=LIGHT["paper"], foreground=LIGHT["ink"])
    st.configure("EFPanel.TLabel", background=LIGHT["panel"],
                 foreground=LIGHT["ink"])
    st.configure("EF.TCheckbutton", background=LIGHT["paper"],
                 foreground=LIGHT["ink"], focuscolor=LIGHT["paper"])
    st.configure("EF.TCombobox", fieldbackground=LIGHT["panel"],
                 background=LIGHT["chip"], foreground=LIGHT["ink"],
                 bordercolor=LIGHT["rule"], lightcolor=LIGHT["rule"],
                 darkcolor=LIGHT["rule"], arrowcolor=LIGHT["ink"],
                 arrowsize=12, borderwidth=1, padding=4)
    st.map("EF.TCombobox",
           fieldbackground=[("readonly", LIGHT["panel"])],
           arrowcolor=[("active", LIGHT["ink"])])
