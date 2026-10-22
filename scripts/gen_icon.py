"""构建期脚本：生成应用图标 src/lmem/assets/lmem.ico（墨底 + 黄色切角 + 白 L）。

运行时零依赖（tkinter iconbitmap 直接加载 .ico）。
"""

from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "src" / "lmem" / "assets" / "lmem.ico"
INK, SIGNAL, PAPER = (22, 22, 22), (255, 250, 0), (244, 244, 242)


def draw(size: int) -> Image.Image:
    s = 16  # 超采样抗锯齿
    n = size * s
    img = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cut = int(n * 0.22)
    # 墨色方块，右下角切掉
    d.polygon([(0, 0), (n, 0), (n, n - cut), (n - cut, n), (0, n)], fill=INK)
    # 白色 L（比例随尺寸固定）
    bar = max(int(n * 0.16), s)
    x0, y0 = int(n * 0.28), int(n * 0.24)
    d.rectangle([x0, y0, x0 + bar, y0 + int(n * 0.52)], fill=PAPER)
    d.rectangle([x0, y0 + int(n * 0.52) - bar + 1,
                 x0 + int(n * 0.40), y0 + int(n * 0.52)], fill=PAPER)
    # 黄色小方块（切角旁的强调）
    side = max(int(n * 0.16), s)
    d.rectangle([n - side - int(n * 0.10), int(n * 0.10),
                 n - int(n * 0.10), int(n * 0.10) + side], fill=SIGNAL)
    return img.resize((size, size), Image.LANCZOS)


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sizes = [16, 24, 32, 48, 64, 128, 256]
    imgs = [draw(s) for s in sizes]
    # PIL 的 ICO 插件以基图为起点、跳过大于基图的尺寸——必须用最大图作基图
    imgs[-1].save(OUT, format="ICO", sizes=[(s, s) for s in sizes],
                  append_images=imgs[:-1])
    print("saved", OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
