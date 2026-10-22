"""构建期脚本：从 endfield-ui 技能自带的 Saira 可变字体切出静态宽度实例。

产出 src/lmem/assets/fonts/Saira-w<wdth>-<wght>.ttf（随包分发，OFL 许可）。
运行时由 lmem.eftheme 通过 AddFontResourceExW 私有加载，应用保持零依赖。

注意：fontTools 的 instantiateVariableFont 默认 inplace=False，
实例在返回值里，必须接住返回值再保存（否则存下的是未实例化的原字体）。
"""

from pathlib import Path

from fontTools import ttLib
from fontTools.varLib.instancer import instantiateVariableFont

_REPO = Path(__file__).resolve().parents[1]
SKILL_FONTS = [
    Path.home() / ".zcode" / "skills" / "endfield-ui" / "templates" / "flutter" / "fonts",
    _REPO / ".zcode" / "skills" / "endfield-ui" / "templates" / "flutter" / "fonts",
]
OUT = Path(__file__).resolve().parents[1] / "src" / "lmem" / "assets" / "fonts"

JOBS = [
    # (wdth, wght, family, style)
    (112, 400, "Saira SemiExpanded", "Regular"),
    (112, 600, "Saira SemiExpanded", "SemiBold"),
    (112, 700, "Saira SemiExpanded", "Bold"),
    (125, 600, "Saira Expanded", "SemiBold"),
    (125, 700, "Saira Expanded", "Bold"),
]

# 验收：Saira 'O' 在 wdth100 约 0.726em；静态化后必须显著变宽
EXPECT_ADV = {112: (0.75, 0.82), 125: (0.79, 0.93)}


def main() -> None:
    src = next(p / "Saira.ttf" for p in SKILL_FONTS if (p / "Saira.ttf").exists())
    OUT.mkdir(parents=True, exist_ok=True)
    for wdth, wght, fam, style in JOBS:
        font = instantiateVariableFont(
            ttLib.TTFont(src), {"wdth": wdth, "wght": wght})
        name = font["name"]
        ps = f"{fam.replace(' ', '')}-{style}"
        for nid, val in ((1, fam), (2, style), (4, f"{fam} {style}"), (6, ps),
                         (16, fam), (17, style)):
            name.setName(val, nid, 3, 1, 0x409)
            name.setName(val, nid, 1, 0, 0)
        out = OUT / f"Saira-w{wdth}-{wght}.ttf"
        font.save(out)

        # 验收：真静态（无 fvar）且宽度真实变宽
        chk = ttLib.TTFont(out)
        assert "fvar" not in chk, f"{out} 仍是可变字体（instancer 结果没接住？）"
        upem = chk["head"].unitsPerEm
        adv = chk["hmtx"][chk.getBestCmap()[ord("O")]][0] / upem
        lo, hi = EXPECT_ADV[wdth]
        assert lo <= adv <= hi, f"{out} 'O' 宽度 {adv:.3f} 不在 [{lo},{hi}]"
        print(f"saved {out.name}  adv(O)={adv:.3f}  {fam} {style}")
    for lic_name in ("OFL-Saira.txt", "Saira-OFL.txt", "OFL.txt"):
        lic = src.parent / lic_name
        if lic.exists():
            (OUT / "OFL-Saira.txt").write_text(lic.read_text(encoding="utf-8"),
                                               encoding="utf-8")
            print("license copied:", lic_name)
            break
    else:
        raise SystemExit("未找到 Saira 的 OFL 许可证文件（技能目录应有）")


if __name__ == "__main__":
    main()
