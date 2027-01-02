"""mcm_style.py — 美赛 / MCM-ICM 论文统一绘图风格（数据图 + 示意图共用）。

用法:
    import mcm_style as ms
    P = ms.use("ocean")          # 主题: ocean / earth / eco（全文只用一个）
    fig, ax = plt.subplots(figsize=(ms.HALF_W, 2.4))
    ...
    ms.panel_label(ax, "a")
    ms.save(fig, "fig3_tte_heatmap")   # -> figures/fig3_tte_heatmap.pdf + .png
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from cycler import cycler

# ---- 尺寸（英寸）。美赛正文宽约 6.3–6.5 in ----
FULL_W = 6.5      # 通栏图
HALF_W = 3.2      # 半栏 / 并排两图之一
TALL_H = 4.2

# ---- 主题配色（从优秀论文样图中提取）----
THEMES = {
    # 深海蓝 + 砖红：电池/工程/物理类（参考 battery 论文）
    "ocean": dict(
        primary="#1F4E79", secondary="#4A90B8", accent="#B5473A", warm="#D98C3A",
        neutral="#8C8C8C", light="#DCEAF4", pale="#F2F7FB", dark="#16324F",
        highlight="#6B2F6B", arrow="#2A9DB5",
        cycle=["#1F4E79", "#B5473A", "#4C9A8A", "#D98C3A", "#7A5C99", "#8C8C8C", "#5B8DB8"],
        seq="Blues", div="RdBu_r",
    ),
    # 青蓝 + 土棕：生态/地理/空间规划类（参考 Mara 保护区论文）
    "earth": dict(
        primary="#1B5E7A", secondary="#5FA3BF", accent="#A6773F", warm="#C9A36B",
        neutral="#8C8C8C", light="#E6EEF1", pale="#F6F3EE", dark="#0F3D52",
        highlight="#8A5A2B", arrow="#3E8FB0",
        cycle=["#1B5E7A", "#A6773F", "#5FA3BF", "#C9A36B", "#2E7D6B", "#8C8C8C", "#6B4E3D"],
        seq="YlOrBr", div="BrBG",
    ),
    # 草绿 + 青 + 蓝：环境/农业/可持续类（参考 Task 框架图）
    "eco": dict(
        primary="#2E7D5B", secondary="#1FA3A3", accent="#3B6FB6", warm="#E0A030",
        neutral="#8C8C8C", light="#E3F0DA", pale="#F4F9F0", dark="#1E4D3A",
        highlight="#C0504D", arrow="#2BB3B8",
        cycle=["#2E7D5B", "#3B6FB6", "#1FA3A3", "#E0A030", "#C0504D", "#8C8C8C", "#7FB069"],
        seq="YlGn", div="PiYG",
    ),
}

_state = {"theme": "ocean", "base": 8}


def _available(names):
    have = {f.name for f in font_manager.fontManager.ttflist}
    return [n for n in names if n in have]


def use(theme: str = "ocean", base_size: float = 8, cjk: bool = False,
        serif_math: bool = True) -> dict:
    """设置全局 rcParams，返回主题色字典。

    theme      : 'ocean' | 'earth' | 'eco'
    base_size  : 基础字号 (pt)。通栏图 8，半栏图 7.5–8；不要超过 9。
    cjk        : 需要中文（国赛）时设 True，自动选微软雅黑/黑体。
    serif_math : 公式用 STIX 衬线斜体，和 LaTeX 正文一致。
    """
    if theme not in THEMES:
        raise ValueError(f"unknown theme {theme!r}; choose from {list(THEMES)}")
    _state.update(theme=theme, base=base_size)
    t = THEMES[theme]
    sans = _available(["Arial", "Helvetica", "Liberation Sans"]) + ["DejaVu Sans"]
    if cjk:
        sans = _available(["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                           "Source Han Sans SC", "PingFang SC"]) + sans
    b = base_size
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": sans,
        "font.size": b,
        "axes.titlesize": b + 1,
        "axes.titleweight": "bold",
        "axes.labelsize": b,
        "xtick.labelsize": b - 1,
        "ytick.labelsize": b - 1,
        "legend.fontsize": b - 1,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#222222",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": cycler(color=t["cycle"]),
        "axes.axisbelow": True,
        "axes.grid": False,
        "grid.color": "#E6E6E6",
        "grid.linewidth": 0.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "lines.linewidth": 1.4,
        "lines.markersize": 4,
        "patch.linewidth": 0.6,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.borderaxespad": 0.3,
        "legend.columnspacing": 1.2,
        "mathtext.fontset": "stix" if serif_math else "dejavusans",
        "axes.unicode_minus": False,
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "image.cmap": t["seq"],
    })
    return t


def palette() -> dict:
    """当前主题色字典。"""
    return THEMES[_state["theme"]]


def blender_palette(linear: bool = True) -> dict:
    """返回当前主题色的 (r, g, b, 1.0) 字典，供 Blender bpy 材质直接上色。

    linear=True 时将 sRGB hex 转为 Blender Principled BSDF 所需的线性空间 RGB。
    """
    from matplotlib.colors import to_rgb
    p = palette()
    out = {}
    for k in ("primary", "secondary", "accent", "warm", "neutral", "light", "pale", "dark", "highlight", "arrow"):
        rgb = to_rgb(p[k])
        if linear:
            rgb = tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb)
        out[k] = (*rgb, 1.0)
    return out


def colors(n: int, cmap: str | None = None):
    """取 n 个颜色：n<=7 用主题离散色，否则从连续色图等距采样。"""
    t = palette()
    if cmap is None and n <= len(t["cycle"]):
        return t["cycle"][:n]
    cm = plt.get_cmap(cmap or t["seq"])
    return [cm(v) for v in np.linspace(0.25, 0.95, n)]


def panel_label(ax, label: str, x: float = -0.14, y: float = 1.02, size=None):
    """Nature 风格小写粗体面板标号 a, b, c ..."""
    ax.text(x, y, label, transform=ax.transAxes, fontweight="bold",
            fontsize=size or _state["base"] + 2, va="bottom", ha="left")


def label_panels(axes, start: str = "a", **kw):
    for i, ax in enumerate(np.ravel(axes)):
        panel_label(ax, chr(ord(start) + i), **kw)


def legend_top(ax_or_fig, ncol: int = 4, y: float = 1.02, **kw):
    """图例放在图上方居中，无边框。"""
    if isinstance(ax_or_fig, plt.Figure):
        return ax_or_fig.legend(loc="lower center", bbox_to_anchor=(0.5, y),
                                ncol=ncol, **kw)
    return ax_or_fig.legend(loc="lower center", bbox_to_anchor=(0.5, y),
                            ncol=ncol, **kw)


def diverging_cmap(name: str = "mcm_div"):
    """基于当前主题 primary/accent 构造清爽的发散色图（避免中间发灰发脏）。"""
    from matplotlib.colors import LinearSegmentedColormap
    p = palette()
    return LinearSegmentedColormap.from_list(
        name, [p["primary"], p["light"], "#F9FAFB", "#F4D8D4", p["accent"]]
    )


def style_3d(ax, z_left: bool = True):
    """美赛 O 奖风 3D 坐标轴清理：透明背景面、浅灰细网格、可选将 Z 轴移到左侧。"""
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.set_pane_color((1, 1, 1, 0))
        pane._axinfo["grid"].update(color=(0.85, 0.85, 0.85, 1), linewidth=0.5)
    if z_left:
        ax.zaxis._axinfo["juggled"] = (1, 2, 0)
    ax.tick_params(pad=0, labelsize=_state["base"] - 1.5)


def light_grid(ax, axis: str = "y"):
    ax.grid(True, axis=axis, color="#E6E6E6", lw=0.6)


def clean_heatmap_axes(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def annotate_heatmap(ax, data, fmt="{:.1f}", threshold=None, fontsize=None,
                     dark="#1A1A1A", light="white", norm=None):
    """在 imshow 热力图格子里写数值；深色格用白字。"""
    data = np.asarray(data)
    vals = norm(data) if norm is not None else (data - np.nanmin(data)) / (np.ptp(data) or 1)
    thr = 0.55 if threshold is None else threshold
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, fmt.format(v), ha="center", va="center",
                    fontsize=fontsize or _state["base"] - 1.5,
                    color=light if vals[i, j] > thr else dark)


def save(fig, name: str, outdir: str | Path = "figures",
         formats=("pdf", "png"), dpi: int = 300, close: bool = True):
    """保存为 PDF(矢量, 插入 LaTeX) + PNG(预览/Word)。返回路径列表。"""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in formats:
        p = outdir / f"{name}.{ext}"
        fig.savefig(p, dpi=dpi)
        paths.append(str(p))
    if close:
        plt.close(fig)
    print("saved:", *paths)
    return paths
