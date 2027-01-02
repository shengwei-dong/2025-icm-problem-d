"""diagram_kit.py — 用 matplotlib 画美赛风格的矢量示意图
(技术路线图 / 模型框架图 / 总览图 / 闭环图 / 机理图)。

坐标约定
--------
* canvas(w, h) 以英寸给画布尺寸；内部坐标 1 单位 = 0.1 英寸，
  所以 6.5x4 英寸画布的坐标范围是 x∈[0,65], y∈[0,40]。
* 所有形状都用 **中心点 (cx, cy) + 宽高 (w, h)** 定位，返回 Box，
  可用 b.l / b.r / b.t / b.b 取四边中点连箭头，b.at(fx, fy) 取相对位置。
* 先用 canvas(..., grid=True) 打网格规划坐标，定稿后去掉 grid。

依赖 mcm_style：先 ms.use(theme) 再画，颜色自动跟随主题。
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, FancyArrow,
                                Circle, Ellipse, Wedge, Polygon, Rectangle)
from matplotlib.lines import Line2D

import mcm_style as ms

UNIT = 10          # 每英寸的坐标单位数
INK = "#1A1A1A"    # 文字
LINE = "#3A3A3A"   # 线框
GREY = "#8C8C8C"   # 虚线分组框


# --------------------------------------------------------------------------
# 基础
# --------------------------------------------------------------------------
@dataclass
class Box:
    cx: float
    cy: float
    w: float
    h: float

    @property
    def left(self): return self.cx - self.w / 2
    @property
    def right(self): return self.cx + self.w / 2
    @property
    def top(self): return self.cy + self.h / 2
    @property
    def bottom(self): return self.cy - self.h / 2
    @property
    def l(self): return (self.left, self.cy)
    @property
    def r(self): return (self.right, self.cy)
    @property
    def t(self): return (self.cx, self.top)
    @property
    def b(self): return (self.cx, self.bottom)
    @property
    def c(self): return (self.cx, self.cy)

    def at(self, fx: float, fy: float):
        """相对位置：fx, fy ∈ [0,1]，(0,0)=左下角。"""
        return (self.left + fx * self.w, self.bottom + fy * self.h)


def canvas(w: float = 6.5, h: float = 4.0, grid: bool = False):
    """新建示意图画布。返回 (fig, ax)。grid=True 画坐标网格用于排版。"""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    W, H = w * UNIT, h * UNIT
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.autoscale(False)
    if grid:
        for x in range(0, int(W) + 1, 5):
            ax.plot([x, x], [0, H], color="red", alpha=0.25 if x % 10 == 0 else 0.08, lw=0.5, zorder=0)
            if x % 10 == 0:
                ax.text(x + 0.2, 0.3, str(x), fontsize=5, color="red")
        for y in range(0, int(H) + 1, 5):
            ax.plot([0, W], [y, y], color="red", alpha=0.25 if y % 10 == 0 else 0.08, lw=0.5, zorder=0)
            if y % 10 == 0:
                ax.text(0.3, y + 0.2, str(y), fontsize=5, color="red")
    return fig, ax


def text_width(s: str, fs: float = 7.5, bold: bool = False) -> float:
    """估计文字宽度（坐标单位），用于自动确定框宽。"""
    longest = max((len(line) for line in str(s).split("\n")), default=0)
    return longest * fs / 72 * UNIT * (0.60 if bold else 0.54)


def _styles():
    p = ms.palette()
    return {
        "node":   dict(fc="white", ec=LINE, lw=0.9, tc=INK, weight="normal"),
        "bold":   dict(fc="white", ec=LINE, lw=0.9, tc=INK, weight="bold"),
        "soft":   dict(fc=p["light"], ec=p["primary"], lw=0.9, tc=p["dark"], weight="normal"),
        "tag":    dict(fc="white", ec="#7A7A7A", lw=0.7, tc=INK, weight="normal", fs=6.5),
        "header": dict(fc=p["dark"], ec=p["dark"], lw=0.9, tc="white", weight="bold"),
        "output": dict(fc=p["highlight"], ec=p["highlight"], lw=0.9, tc="white", weight="bold"),
        "accent": dict(fc=p["accent"], ec=p["accent"], lw=0.9, tc="white", weight="bold"),
        "banner": dict(fc=p["light"], ec="none", lw=0, tc=INK, weight="bold"),
        "ghost":  dict(fc="none", ec="none", lw=0, tc=INK, weight="normal"),
    }


def box(ax, cx, cy, w, h, text="", style="node", fs=None, r=0.8, shadow=False,
        weight=None, tc=None, fc=None, ec=None, lw=None, ls="-", ha="center",
        z=3, italic=False):
    """圆角框 + 居中文字。

    style: node(白底黑框) | bold | soft(主题浅色底) | tag(小标签) | header(深色标题牌)
           | output(结果牌, 高亮色) | accent | banner(浅色标题条, 无边框) | ghost(仅文字)
    """
    st = _styles()[style]
    fc = fc or st["fc"]
    ec = ec or st["ec"]
    lw = st["lw"] if lw is None else lw
    tc = tc or st["tc"]
    weight = weight or st["weight"]
    fs = fs or st.get("fs", 7.5)
    r = max(0.0, min(r, h / 2, w / 2))
    bs = f"round,pad=0,rounding_size={r}" if r > 0 else "square,pad=0"
    if shadow:
        ax.add_patch(FancyBboxPatch((cx - w / 2 + 0.3, cy - h / 2 - 0.3), w, h, boxstyle=bs,
                                    fc="black", ec="none", alpha=0.13, zorder=z - 0.05))
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle=bs,
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
    if text:
        # 自动缩字：估计宽度超出框宽时缩小字号（最小 5.5pt），避免文字溢出
        avail = w - 1.0
        est = text_width(text, fs, bold=(weight == "bold"))
        if est > avail and "$" not in text:
            fs = max(5.5, fs * avail / est)
        tx = cx if ha == "center" else cx - w / 2 + 0.8
        ax.text(tx, cy, text, ha=ha, va="center", fontsize=fs, color=tc,
                fontweight=weight, fontstyle="italic" if italic else "normal",
                zorder=z + 0.1, linespacing=1.1)
    return Box(cx, cy, w, h)


def rich(ax, x, y, parts, fs=7, ha="left", z=6):
    """同一行混排粗体/颜色：parts=[('Ecological', dict(weight='bold')), (': diversity', {})]。
    用真实渲染宽度逐段拼接，不会用到 mathtext 的衬线粗体。"""
    fig = ax.figure
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    texts, cur = [], x
    for s, kw in parts:
        t = ax.text(cur, y, s, fontsize=kw.get("fs", fs), fontweight=kw.get("weight", "normal"),
                    color=kw.get("color", INK), fontstyle=kw.get("style", "normal"),
                    ha="left", va="center", zorder=z)
        bb = t.get_window_extent(renderer=r)
        x0 = inv.transform((bb.x0, bb.y0))[0]
        x1 = inv.transform((bb.x1, bb.y0))[0]
        cur += x1 - x0
        texts.append(t)
    if ha == "center":
        shift = (cur - x) / 2
        for t in texts:
            t.set_x(t.get_position()[0] - shift)
    return cur


def label(ax, x, y, s, fs=7.5, color=INK, weight="normal", ha="center", va="center",
          italic=False, rotation=0, z=6, bg=None):
    """自由文字。bg='white' 时带白底（压在线上时用）。"""
    kw = {}
    if bg:
        kw["bbox"] = dict(boxstyle="round,pad=0.15", fc=bg, ec="none")
    return ax.text(x, y, s, fontsize=fs, color=color, fontweight=weight, ha=ha, va=va,
                   fontstyle="italic" if italic else "normal", rotation=rotation,
                   zorder=z, linespacing=1.1, **kw)


def group(ax, cx, cy, w, h, title=None, title_style="tab", dashed=True, fc="none",
          ec=GREY, lw=0.9, r=1.2, fs=8.5, title_w=None, title_h=2.6,
          title_align="center", title_fc=None, title_tc=None, z=1):
    """分组框（默认灰色虚线圆角）。

    title_style:
      tab    — 深色标题牌压在上边框（Power demand / Battery supply 式）
      inline — 白底黑框标题压在上边框（Data source 式）
      banner — 框内顶部浅色标题条（Task 面板式）
      text   — 框外上方粗体文字
    """
    ls = (0, (4, 2.5)) if dashed else "-"
    rr = min(r, h / 2, w / 2)
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle=f"round,pad=0,rounding_size={rr}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
    b = Box(cx, cy, w, h)
    if title:
        tw = title_w or text_width(title, fs, bold=True) + 2.4
        if title_align == "left":
            tx = b.left + 1.5 + tw / 2
        elif title_align == "right":
            tx = b.right - 1.5 - tw / 2
        else:
            tx = cx
        if title_style == "tab":
            box(ax, tx, b.top, tw, title_h, title, style="header", fs=fs, r=0.6,
                z=z + 2, fc=title_fc, tc=title_tc)
        elif title_style == "inline":
            box(ax, tx, b.top, tw, title_h, title, style="bold", fs=fs, r=0.6,
                z=z + 2, fc=title_fc or "white", tc=title_tc)
        elif title_style == "banner":
            box(ax, cx, b.top - title_h / 2 - 0.5, w - 1.0, title_h, title, style="banner",
                fs=fs, r=0.6, z=z + 1, fc=title_fc, tc=title_tc)
        elif title_style == "text":
            if title_align == "left":
                ax.text(b.left + 0.4, b.top + 0.5, title, ha="left", va="bottom", fontsize=fs,
                        fontweight="bold", color=title_tc or INK, zorder=z + 2)
            else:
                ax.text(tx, b.top + 0.5, title, ha="center", va="bottom", fontsize=fs,
                        fontweight="bold", color=title_tc or INK, zorder=z + 2)
    return b


# --------------------------------------------------------------------------
# 箭头
# --------------------------------------------------------------------------
def _point_along(pts, frac):
    seg = [math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    total = sum(seg) or 1.0
    target = frac * total
    for i, s in enumerate(seg):
        if target <= s or i == len(seg) - 1:
            t = 0 if s == 0 else min(1.0, target / s)
            return (pts[i][0] + t * (pts[i + 1][0] - pts[i][0]),
                    pts[i][1] + t * (pts[i + 1][1] - pts[i][1]))
        target -= s
    return pts[-1]


def arrow(ax, *pts, color=LINE, lw=1.0, ls="-", rad=0.0, head=9, both=False,
          label=None, label_at=0.5, label_offset=(0, 0.9), fs=7, label_color=None,
          label_bg=None, italic=False, z=4):
    """细线箭头。

    arrow(ax, p1, p2)               直线
    arrow(ax, p1, p2, rad=0.3)      弧线（rad>0 逆时针弯）
    arrow(ax, p1, p2, p3, ...)      折线，箭头在最后一段（配合 elbow()）
    ls='--' 虚线（箭头保持实心）；both=True 双向。
    """
    pts = [tuple(map(float, p)) for p in pts]
    astyle = ("<|-|>" if both else "-|>") + ",head_length=0.5,head_width=0.25"
    if len(pts) == 2 and (rad != 0 or ls == "-"):
        ax.add_patch(FancyArrowPatch(pts[0], pts[1], arrowstyle=astyle,
                                     connectionstyle=f"arc3,rad={rad}", mutation_scale=head,
                                     color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0,
                                     zorder=z))
    else:
        (x1, y1), (x2, y2) = pts[-2], pts[-1]
        L = math.hypot(x2 - x1, y2 - y1) or 1.0
        back = min(0.9, L * 0.5)
        mid = (x2 - (x2 - x1) / L * back, y2 - (y2 - y1) / L * back)
        line_pts = pts[:-1] + [mid]
        ax.add_line(Line2D([p[0] for p in line_pts], [p[1] for p in line_pts], color=color,
                           lw=lw, ls=ls, zorder=z, solid_capstyle="butt",
                           solid_joinstyle="miter"))
        ax.add_patch(FancyArrowPatch(mid, pts[-1], arrowstyle=astyle.replace("<|-|>", "-|>"),
                                     mutation_scale=head, color=color, lw=lw, shrinkA=0,
                                     shrinkB=0, zorder=z))
        if both:
            (a1, b1), (a2, b2) = pts[1], pts[0]
            ax.add_patch(FancyArrowPatch(((a1 + a2) / 2, (b1 + b2) / 2) if math.dist(pts[0], pts[1]) < 2
                                         else (a2 + (a1 - a2) * 0.9 / math.dist(pts[0], pts[1]),
                                               b2 + (b1 - b2) * 0.9 / math.dist(pts[0], pts[1])),
                                         pts[0], arrowstyle="-|>,head_length=0.5,head_width=0.25",
                                         mutation_scale=head, color=color, lw=lw, shrinkA=0,
                                         shrinkB=0, zorder=z))
    if label:
        if len(pts) == 2 and rad != 0:
            (x1, y1), (x2, y2) = pts
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            # arc3 控制点偏移：垂直于弦、距离 rad*弦长 的一半处近似弧中点
            dx, dy = x2 - x1, y2 - y1
            px, py = mx + rad * dy * 0.5, my - rad * dx * 0.5
        else:
            px, py = _point_along(pts, label_at)
        ax.text(px + label_offset[0], py + label_offset[1], label, fontsize=fs,
                color=label_color or INK, ha="center", va="center", zorder=z + 1,
                fontstyle="italic" if italic else "normal",
                bbox=dict(boxstyle="round,pad=0.15", fc=label_bg, ec="none") if label_bg else None)


def elbow(p1, p2, mode="hv", mid=None):
    """折线路径点。mode: 'hv' 先横后竖 | 'vh' 先竖后横 | 'hvh' 横-竖-横 | 'vhv' 竖-横-竖。
    mid 为 hvh 的中间 x 或 vhv 的中间 y。"""
    (x1, y1), (x2, y2) = p1, p2
    if mode == "hv":
        return [p1, (x2, y1), p2]
    if mode == "vh":
        return [p1, (x1, y2), p2]
    if mode == "hvh":
        m = (x1 + x2) / 2 if mid is None else mid
        return [p1, (m, y1), (m, y2), p2]
    if mode == "vhv":
        m = (y1 + y2) / 2 if mid is None else mid
        return [p1, (x1, m), (x2, m), p2]
    raise ValueError(mode)


def fork(ax, src, dsts, bus=None, color=LINE, lw=1.0, head=9, vertical=True, z=4):
    """一分多（总线式）：src 竖直到 bus 线，再横向展开，最后箭头指向各 dst。
    vertical=False 时为水平方向的总线。"""
    if vertical:
        by = bus if bus is not None else (src[1] + min(d[1] for d in dsts)) / 2
        xs = [d[0] for d in dsts] + [src[0]]
        ax.add_line(Line2D([src[0], src[0]], [src[1], by], color=color, lw=lw, zorder=z))
        ax.add_line(Line2D([min(xs), max(xs)], [by, by], color=color, lw=lw, zorder=z))
        for d in dsts:
            arrow(ax, (d[0], by), d, color=color, lw=lw, head=head, z=z)
    else:
        bx = bus if bus is not None else (src[0] + min(d[0] for d in dsts)) / 2
        ys = [d[1] for d in dsts] + [src[1]]
        ax.add_line(Line2D([src[0], bx], [src[1], src[1]], color=color, lw=lw, zorder=z))
        ax.add_line(Line2D([bx, bx], [min(ys), max(ys)], color=color, lw=lw, zorder=z))
        for d in dsts:
            arrow(ax, (bx, d[1]), d, color=color, lw=lw, head=head, z=z)


def merge(ax, srcs, dst, bus=None, color=LINE, lw=1.0, head=9, vertical=True, z=4):
    """多合一：各 src 汇到 bus，再一根箭头到 dst。"""
    if vertical:
        by = bus if bus is not None else (max(s[1] for s in srcs) + dst[1]) / 2
        xs = [s[0] for s in srcs] + [dst[0]]
        for s in srcs:
            ax.add_line(Line2D([s[0], s[0]], [s[1], by], color=color, lw=lw, zorder=z))
        ax.add_line(Line2D([min(xs), max(xs)], [by, by], color=color, lw=lw, zorder=z))
        arrow(ax, (dst[0], by), dst, color=color, lw=lw, head=head, z=z)
    else:
        bx = bus if bus is not None else (max(s[0] for s in srcs) + dst[0]) / 2
        ys = [s[1] for s in srcs] + [dst[1]]
        for s in srcs:
            ax.add_line(Line2D([s[0], bx], [s[1], s[1]], color=color, lw=lw, zorder=z))
        ax.add_line(Line2D([bx, bx], [min(ys), max(ys)], color=color, lw=lw, zorder=z))
        arrow(ax, (bx, dst[1]), dst, color=color, lw=lw, head=head, z=z)


def block_arrow(ax, p1, p2, width=1.6, color=None, alpha=1.0, head_ratio=2.0, z=5):
    """粗块状箭头（面板之间的青色大箭头 / 行与行之间的蓝色大箭头）。"""
    color = color or ms.palette()["arrow"]
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    L = math.hypot(dx, dy)
    hl = min(width * 1.2, L * 0.65)
    ax.add_patch(FancyArrow(p1[0], p1[1], dx, dy, width=width, head_width=width * head_ratio,
                            head_length=hl, length_includes_head=True, fc=color, ec="none",
                            alpha=alpha, zorder=z))


def band_arrow(ax, p1, p2, rad=0.0, color=None, lw=5, head=16, alpha=0.9, z=2):
    """宽带弧形箭头（总览图中从中心模块流向各问题的粗流线）。"""
    color = color or ms.palette()["secondary"]
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>,head_length=0.55,head_width=0.45",
                                 connectionstyle=f"arc3,rad={rad}", mutation_scale=head,
                                 color=color, lw=lw, alpha=alpha, shrinkA=0, shrinkB=0,
                                 zorder=z, capstyle="butt"))


# --------------------------------------------------------------------------
# 形状
# --------------------------------------------------------------------------
def circle(ax, cx, cy, r, text=None, fc="white", ec=LINE, lw=1.0, tc=INK, fs=8,
           weight="bold", ls="-", z=3):
    ax.add_patch(Circle((cx, cy), r, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
    if text:
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=tc,
                fontweight=weight, zorder=z + 0.1, linespacing=1.1)
    return Box(cx, cy, 2 * r, 2 * r)


def ellipse(ax, cx, cy, w, h, text=None, fc="white", ec=LINE, lw=1.0, tc=INK, fs=7.5,
            weight="bold", z=3):
    """椭圆节点（多主体交互图：Crops / Pests / Bats ...）。"""
    ax.add_patch(Ellipse((cx, cy), w, h, fc=fc, ec=ec, lw=lw, zorder=z))
    if text:
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=tc,
                fontweight=weight, zorder=z + 0.1, linespacing=1.1)
    return Box(cx, cy, w, h)


def diamond(ax, cx, cy, w, h, text=None, fc="white", ec=LINE, lw=0.9, fs=7, z=3):
    """判断菱形（Converged? 等）。"""
    ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)],
                         closed=True, fc=fc, ec=ec, lw=lw, zorder=z))
    if text:
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=INK, zorder=z + 0.1)
    return Box(cx, cy, w, h)


def ring(ax, cx, cy, r, width, top=None, bottom=None, split=0.0, z=1):
    """闭环图的圆环：上半一种颜色、下半另一种颜色（Evaluation / Selection）。"""
    p = ms.palette()
    ax.add_patch(Wedge((cx, cy), r, split, 180 + split, width=width,
                       fc=top or p["secondary"], ec="none", zorder=z))
    ax.add_patch(Wedge((cx, cy), r, 180 + split, 360 + split, width=width,
                       fc=bottom or p["dark"], ec="none", zorder=z))


def arc_arrow(ax, cx, cy, r, theta1, theta2, color="white", lw=1.6, head=9, z=4):
    """沿圆弧的箭头，角度单位为度；theta2<theta1 即顺时针。"""
    th = np.radians(np.linspace(theta1, theta2, 60))
    xs, ys = cx + r * np.cos(th), cy + r * np.sin(th)
    ax.add_line(Line2D(xs[:-3], ys[:-3], color=color, lw=lw, zorder=z, solid_capstyle="round"))
    ax.add_patch(FancyArrowPatch((xs[-4], ys[-4]), (xs[-1], ys[-1]),
                                 arrowstyle="-|>,head_length=0.5,head_width=0.3",
                                 mutation_scale=head, color=color, lw=lw, shrinkA=0,
                                 shrinkB=0, zorder=z))


def polar(cx, cy, r, deg):
    """圆上一点。"""
    return (cx + r * math.cos(math.radians(deg)), cy + r * math.sin(math.radians(deg)))


def badge(ax, cx, cy, n, r=1.1, fc=None, tc="white", fs=7, z=6):
    """编号圆标（步骤 ①②③）。"""
    circle(ax, cx, cy, r, str(n), fc=fc or ms.palette()["dark"], ec="none", tc=tc, fs=fs, z=z)


def formula(ax, cx, cy, tex, fs=8.5, boxed=True, fc="white", ec="#7A7A7A", z=5):
    """公式牌。tex 用 matplotlib mathtext，如 r'$\\dot{z}=-I/(3600Q)$'。"""
    kw = dict(bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.4", fc=fc, ec=ec, lw=0.7)) if boxed else {}
    return ax.text(cx, cy, tex, ha="center", va="center", fontsize=fs, color=INK, zorder=z, **kw)


def note(ax, cx, cy, w, text, h=2.0, fs=6.8, fc=None, star_color=None, z=4):
    """创新点/结论提示条：浅色底 + 星标（'★ Innovation: ...'）。"""
    p = ms.palette()
    b = box(ax, cx, cy, w, h, "", style="banner", fc=fc or p["light"], r=0.5, z=z)
    x0 = b.left + 1.1
    ax.plot([x0], [cy], marker="*", ms=7, color=star_color or p["primary"], zorder=z + 1,
            markeredgewidth=0)
    avail = w - 2.6
    est = text_width(text, fs, bold=True)
    if est > avail:
        fs = max(5.5, fs * avail / est)
    ax.text(x0 + 0.9, cy, text, ha="left", va="center", fontsize=fs, fontweight="bold",
            color=INK, zorder=z + 1)
    return b


def icon(ax, img, cx, cy, size, z=4):
    """嵌入 PNG 图标/插画（AI 生成的无文字插画也用它）。size = 宽度（单位）。"""
    arr = plt.imread(img) if isinstance(img, str) else np.asarray(img)
    h_px, w_px = arr.shape[:2]
    w, h = size, size * h_px / w_px
    ax.imshow(arr, extent=(cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2), zorder=z,
              interpolation="antialiased")
    return Box(cx, cy, w, h)


# --------------------------------------------------------------------------
# 矢量小图标 & 示意小图（直接画在画布坐标里，不用子坐标轴）
# --------------------------------------------------------------------------
def _axes_L(ax, left, bottom, w, h, color=LINE, lw=0.8, z=4):
    arrow(ax, (left, bottom), (left, bottom + h), color=color, lw=lw, head=6, z=z)
    arrow(ax, (left, bottom), (left + w, bottom), color=color, lw=lw, head=6, z=z)


def mini_line(ax, cx, cy, w, h, n=3, kind="growth", colors=None, axes=True, lw=1.2,
              vlines=None, xlabels=None, tag=None, seed=0, fs=6.5, z=4):
    """示意折线。kind: growth(趋稳) | wave(周期) | decay(衰减) | random(随机游走)。
    vlines=[0.35,0.7] 画阶段分隔虚线；xlabels=[(0.2,'Early'),...] 阶段名；tag='Schematic'。"""
    rng = np.random.default_rng(seed)
    colors = colors or ms.colors(n)
    left, bottom = cx - w / 2, cy - h / 2
    x = np.linspace(0, 1, 120)
    for k in range(n):
        if kind == "growth":
            y = (0.35 + 0.2 * k) * (1 - np.exp(-5 * x)) + 0.03 * np.sin(14 * x + k)
        elif kind == "wave":
            y = 0.5 + 0.32 * np.sin(2 * np.pi * (2 * x) + k * 1.2) * (0.8 + 0.1 * k)
        elif kind == "decay":
            y = 0.9 * np.exp(-(2 + k) * x) + 0.05
        else:
            y = 0.5 + np.cumsum(rng.normal(0, 0.04, x.size))
            y = (y - y.min()) / (np.ptp(y) or 1) * 0.8 + 0.1
        ax.add_line(Line2D(left + 0.06 * w + x * 0.9 * w, bottom + 0.08 * h + y * 0.85 * h,
                           color=colors[k % len(colors)], lw=lw, zorder=z))
    if axes:
        _axes_L(ax, left, bottom, w, h, z=z)
    for v in vlines or []:
        xv = left + 0.06 * w + v * 0.9 * w
        ax.add_line(Line2D([xv, xv], [bottom, bottom + h], color=LINE, lw=0.7, ls=(0, (3, 2)), zorder=z))
    for fx, s in xlabels or []:
        ax.text(left + 0.06 * w + fx * 0.9 * w, bottom - 0.9, s, ha="center", va="top",
                fontsize=fs, color=INK, zorder=z)
    if tag:
        ax.text(left + 1.0, bottom + h - 0.4, tag, ha="left", va="top", fontsize=fs,
                fontstyle="italic", color=INK, zorder=z)


def mini_bars(ax, cx, cy, w, h, values, colors=None, labels=None, axes=True, fs=6.2,
              legend=None, z=4):
    """示意柱状图。values: 1D（单系列）或 2D [类别, 系列]；支持负值。"""
    v = np.atleast_2d(np.asarray(values, float))
    if v.shape[0] == 1 and np.ndim(values) == 1:
        v = v.T
    ncat, nser = v.shape
    colors = colors or ms.colors(nser)
    left, bottom = cx - w / 2, cy - h / 2
    vmax = np.abs(v).max() or 1
    has_neg = (v < 0).any()
    base = bottom + (h * 0.45 if has_neg else 0.0)
    scale = (h * 0.5 if has_neg else h * 0.9) / vmax
    slot = w * 0.9 / ncat
    bw = slot * 0.7 / nser
    for i in range(ncat):
        for j in range(nser):
            x0 = left + w * 0.08 + i * slot + j * bw
            val = v[i, j] * scale
            ax.add_patch(Rectangle((x0, base if val >= 0 else base + val), bw * 0.92, abs(val),
                                   fc=colors[j % len(colors)], ec="none", zorder=z))
        if labels:
            ax.text(left + w * 0.08 + i * slot + nser * bw / 2, bottom - 0.9, labels[i],
                    ha="center", va="top", fontsize=fs, color=INK, zorder=z)
    if axes:
        arrow(ax, (left, bottom), (left, bottom + h), lw=0.8, head=6, z=z)
        ax.add_line(Line2D([left, left + w], [base, base], color=LINE, lw=0.8, zorder=z))
    if legend:   # 水平图例放在小图正上方
        step = w / max(len(legend), 1)
        for j, s in enumerate(legend):
            lx, yy = left + w * 0.1 + j * step, bottom + h + 1.0
            ax.add_patch(Rectangle((lx, yy - 0.45), 0.9, 0.9, fc=colors[j], ec="none", zorder=z))
            ax.text(lx + 1.3, yy, s, fontsize=fs, va="center", ha="left", zorder=z)


def mini_radar(ax, cx, cy, r, values, labels=None, color=None, rings=3, fs=6.2,
               second=None, second_color=None, z=4):
    """示意雷达图。values ∈ [0,1]；second 为第二组（对比 Before/After）。"""
    p = ms.palette()
    n = len(values)
    ang = np.pi / 2 + 2 * np.pi * np.arange(n) / n
    for k in range(1, rings + 1):
        rr = r * k / rings
        ax.add_patch(Polygon(np.c_[cx + rr * np.cos(ang), cy + rr * np.sin(ang)], closed=True,
                             fc="none", ec="#B5B5B5", lw=0.6, zorder=z))
    for a in ang:
        ax.add_line(Line2D([cx, cx + r * np.cos(a)], [cy, cy + r * np.sin(a)], color="#B5B5B5", lw=0.6, zorder=z))
    for vals, col, alpha in [(second, second_color or p["accent"], 0.30), (values, color or p["primary"], 0.35)]:
        if vals is None:
            continue
        vv = np.asarray(vals)
        pts = np.c_[cx + r * vv * np.cos(ang), cy + r * vv * np.sin(ang)]
        ax.add_patch(Polygon(pts, closed=True, fc=col, ec=col, alpha=alpha, lw=0, zorder=z + 0.1))
        ax.add_patch(Polygon(pts, closed=True, fc="none", ec=col, lw=1.1, zorder=z + 0.2))
        ax.plot(pts[:, 0], pts[:, 1], "o", ms=2.2, color=col, zorder=z + 0.3)
    if labels:
        for a, s in zip(ang, labels):
            ax.text(cx + (r + 1.3) * np.cos(a), cy + (r + 1.1) * np.sin(a), s, ha="center",
                    va="center", fontsize=fs, fontweight="bold", color=INK, zorder=z)


def mini_scatter(ax, cx, cy, w, h, n=60, kind="pareto", cmap="viridis", axes=True, seed=0,
                 xlabel=None, ylabel=None, fs=6.2, mark_best=True, z=4):
    """示意散点：pareto(前沿) | cloud(相关云)。"""
    rng = np.random.default_rng(seed)
    left, bottom = cx - w / 2, cy - h / 2
    if kind == "pareto":
        x = np.sort(rng.uniform(0.05, 0.95, n))
        y = 0.08 / (x + 0.02) + rng.normal(0, 0.015, n)
        y = (y - y.min()) / (np.ptp(y) or 1) * 0.85 + 0.08
    else:
        x = rng.uniform(0.05, 0.95, n)
        y = 0.2 + 0.6 * x + rng.normal(0, 0.1, n)
    cm = plt.get_cmap(cmap)
    px = left + 0.09 * w + x * 0.83 * w
    py = bottom + 0.12 * h + y * 0.80 * h
    ax.scatter(px, py, s=5, c=[cm(0.35 + 0.6 * v) for v in x],
               zorder=z, linewidths=0)
    if mark_best and kind == "pareto":
        i = n // 2
        ax.plot(px[i], py[i], marker="*", ms=8,
                color=ms.palette()["highlight"], zorder=z + 1, markeredgecolor="white", markeredgewidth=0.4)
    if axes:
        _axes_L(ax, left, bottom, w, h, z=z)
    if xlabel:
        ax.text(left + w, bottom - 0.8, xlabel, ha="right", va="top", fontsize=fs, zorder=z)
    if ylabel:
        ax.text(left - 0.6, bottom + h, ylabel, ha="right", va="top", fontsize=fs, zorder=z)


def mini_grid(ax, cx, cy, w, h, rows=4, cols=4, values=None, cmap=None, seed=0, ec="white",
              lw=0.8, z=4):
    """示意栅格/热力矩阵（空间网格、rank acceptability、混淆矩阵）。"""
    rng = np.random.default_rng(seed)
    vals = rng.uniform(0, 1, (rows, cols)) if values is None else np.asarray(values)
    cm = plt.get_cmap(cmap or ms.palette()["seq"])
    cw, ch = w / cols, h / rows
    left, top = cx - w / 2, cy + h / 2
    for i in range(rows):
        for j in range(cols):
            ax.add_patch(Rectangle((left + j * cw, top - (i + 1) * ch), cw, ch,
                                   fc=cm(0.15 + 0.8 * vals[i, j]), ec=ec, lw=lw, zorder=z))
    ax.add_patch(Rectangle((left, top - h), w, h, fc="none", ec=LINE, lw=0.7, zorder=z + 0.1))


def doc_icon(ax, cx, cy, w, h, fc="white", ec=LINE, lines=4, lw=0.9, z=5):
    """文档/报告图标（Memo、Report、Recommendation）。"""
    f = min(w, h) * 0.28
    l, b = cx - w / 2, cy - h / 2
    ax.add_patch(Polygon([(l, b), (l + w, b), (l + w, b + h - f), (l + w - f, b + h), (l, b + h)],
                         closed=True, fc=fc, ec=ec, lw=lw, zorder=z))
    ax.add_patch(Polygon([(l + w - f, b + h), (l + w - f, b + h - f), (l + w, b + h - f)],
                         closed=True, fc="#DDDDDD", ec=ec, lw=lw * 0.8, zorder=z + 0.1))
    for k in range(lines):
        yy = b + h * (0.72 - k * 0.16)
        ax.add_line(Line2D([l + w * 0.18, l + w * (0.82 if k < lines - 1 else 0.55)], [yy, yy],
                           color=ec, lw=lw * 0.9, zorder=z + 0.1))


def db_icon(ax, cx, cy, w, h, fc=None, ec=LINE, lw=0.9, z=5):
    """数据库圆柱图标（数据源）。"""
    fc = fc or ms.palette()["light"]
    eh = h * 0.25
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2 + eh / 2), w, h - eh, fc=fc, ec="none", zorder=z))
    ax.add_patch(Ellipse((cx, cy - h / 2 + eh / 2), w, eh, fc=fc, ec=ec, lw=lw, zorder=z - 0.1))
    ax.add_line(Line2D([cx - w / 2] * 2, [cy - h / 2 + eh / 2, cy + h / 2 - eh / 2], color=ec, lw=lw, zorder=z))
    ax.add_line(Line2D([cx + w / 2] * 2, [cy - h / 2 + eh / 2, cy + h / 2 - eh / 2], color=ec, lw=lw, zorder=z))
    for k in (0.33, 0.62):
        th = np.linspace(np.pi, 2 * np.pi, 40)
        yy = cy - h / 2 + eh / 2 + k * (h - eh)
        ax.add_line(Line2D(cx + w / 2 * np.cos(th), yy + eh / 2 * np.sin(th), color=ec, lw=lw * 0.8, zorder=z + 0.1))
    ax.add_patch(Ellipse((cx, cy + h / 2 - eh / 2), w, eh, fc="white", ec=ec, lw=lw, zorder=z + 0.2))


def slider_icon(ax, cx, cy, w, h, n=3, color=None, z=5):
    """滑杆图标（policy levers / 参数调节）。"""
    color = color or ms.palette()["primary"]
    rng = np.random.default_rng(3)
    for k in range(n):
        yy = cy + h / 2 - (k + 0.5) * h / n
        ax.add_line(Line2D([cx - w / 2, cx + w / 2], [yy, yy], color="#555555", lw=1.0, zorder=z))
        kx = cx - w / 2 + rng.uniform(0.25, 0.8) * w
        ax.add_patch(FancyBboxPatch((kx - 0.45, yy - 0.6), 0.9, 1.2, boxstyle="round,pad=0,rounding_size=0.25",
                                    fc=color, ec="white", lw=0.5, zorder=z + 0.1))


def blob(ax, cx, cy, r, fc=None, ec=LINE, seed=1, lw=0.9, parts=0, river=True, z=4):
    """不规则区域（研究区/地图轮廓）。parts>0 时切成若干色块；river=True 画一条河。"""
    p = ms.palette()
    rng = np.random.default_rng(seed)
    th = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    k = rng.normal(0, 1, 6)
    rad = r * (1 + 0.08 * sum(k[i] * np.sin((i + 2) * th + k[-1 - i]) for i in range(3)) / 2)
    pts = np.c_[cx + rad * np.cos(th), cy + rad * np.sin(th)]
    poly = Polygon(pts, closed=True, fc=fc or p["warm"], ec=ec, lw=lw, zorder=z)
    ax.add_patch(poly)
    if parts:
        cm = plt.get_cmap(p["seq"])
        for i in range(parts):
            a0 = 2 * np.pi * i / parts + k[0]
            wedge = Polygon([(cx, cy), (cx + 2 * r * np.cos(a0), cy + 2 * r * np.sin(a0)),
                             (cx + 2 * r * np.cos(a0 + 2 * np.pi / parts), cy + 2 * r * np.sin(a0 + 2 * np.pi / parts))],
                            closed=True, fc=cm(0.12 + 0.4 * rng.uniform()), ec="white", lw=0.8, zorder=z + 0.05)
            ax.add_patch(wedge)
            wedge.set_clip_path(poly)
    if river:
        t = np.linspace(-1, 1, 60)
        rx, ry = cx + t * r * 0.9, cy + 0.35 * r * np.sin(3 * t + k[1])
        ln = Line2D(rx, ry, color=p["secondary"], lw=2.2, zorder=z + 0.2, solid_capstyle="round")
        ax.add_line(ln)
        ln.set_clip_path(poly)
    return Box(cx, cy, 2 * r, 2 * r)


def pyramid(ax, cx, base_y, w, h, levels, colors=None, fs=6.8, z=4):
    """分层金字塔（营养级/层次结构）。levels 自底向上；放不下的标签自动外置到右侧。"""
    n = len(levels)
    colors = colors or [plt.get_cmap(ms.palette()["seq"])(0.75 - 0.45 * i / max(n - 1, 1)) for i in range(n)]
    for i, name in enumerate(levels):
        y0, y1 = base_y + h * i / n, base_y + h * (i + 1) / n
        hw0, hw1 = w / 2 * (1 - i / n), w / 2 * (1 - (i + 1) / n)
        ax.add_patch(Polygon([(cx - hw0, y0), (cx + hw0, y0), (cx + hw1, y1), (cx - hw1, y1)],
                             closed=True, fc=colors[i], ec="white", lw=1.0, zorder=z))
        ym = (y0 + y1) / 2
        hwm = w / 2 * (1 - (i + 0.5) / n)
        if text_width(name, fs, True) < 2 * hwm * 0.85:
            ax.text(cx, ym, name, ha="center", va="center", fontsize=fs, fontweight="bold",
                    color=INK, zorder=z + 0.1)
        else:
            ax.text(cx + hwm + 0.6, ym, name, ha="left", va="center", fontsize=fs,
                    fontweight="bold", color=INK, zorder=z + 0.1)


# --------------------------------------------------------------------------
# 机理/工程扩展组件（局部放大、马尔可夫环、多层空间栅格、等效电路）
# --------------------------------------------------------------------------
def zoom_callout(ax, src, dst, r_src=1.3, r_dst=5.5, color="#666666", lw=0.8,
                 ls=(0, (3, 2)), fc_src="none", z=2):
    """局部放大虚线切线：从 src 小圆引出两条切线连接到 dst 放大圆。"""
    x0, y0 = src
    cx, cy = dst
    ax.add_patch(Circle((x0, y0), r_src, fc=fc_src, ec=color, lw=lw, ls=ls, zorder=z + 2))
    dx, dy = cx - x0, cy - y0
    L = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / L, dx / L
    for sgn in (-1, 1):
        ax.add_line(Line2D([x0 + sgn * r_src * nx, cx + sgn * r_dst * nx],
                           [y0 + sgn * r_src * ny, cy + sgn * r_dst * ny],
                           color=color, lw=lw, ls=ls, zorder=z))


def markov_ring(ax, cx, cy, r, n=5, colors=None, node_r=0.55, line_color="#666666",
                chords=((0, 2), (1, 4)), z=5):
    """马尔可夫状态转移环：外圈相邻弧线转移 + 少量内部弦转移。"""
    colors = colors or ms.colors(n)
    pts = [polar(cx, cy, r, 90 - 360 * k / n) for k in range(n)]
    for k in range(n):
        p1 = pts[k]
        p2 = pts[(k + 1) % n]
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        L = math.hypot(dx, dy) or 1.0
        ux, uy = dx / L, dy / L
        s1 = (p1[0] + ux * (node_r + 0.15), p1[1] + uy * (node_r + 0.15))
        s2 = (p2[0] - ux * (node_r + 0.15), p2[1] - uy * (node_r + 0.15))
        arrow(ax, s1, s2, rad=-0.25, head=5, lw=0.7, color=line_color, z=z)
    for i, j in (chords or ()):
        if i < n and j < n:
            p1, p2 = pts[i], pts[j]
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            L = math.hypot(dx, dy) or 1.0
            ux, uy = dx / L, dy / L
            s1 = (p1[0] + ux * (node_r + 0.2), p1[1] + uy * (node_r + 0.2))
            s2 = (p2[0] - ux * (node_r + 0.2), p2[1] - uy * (node_r + 0.2))
            arrow(ax, s1, s2, rad=0.15, head=4.5, lw=0.55, color="#9AA5B1", z=z - 0.1)
    for k, (px, py) in enumerate(pts):
        circle(ax, px, py, node_r, fc=colors[k % len(colors)], ec="white", lw=0.6, z=z + 0.5)


def stacked_layers(ax, cx, cy, w, h, n=3, labels=None, cmaps=None, skew=0.24,
                   fs=6.3, seed=2, z=4):
    """2.5D 等距叠层空间图层（GIS 多源栅格 / 多尺度研究区）。"""
    rng = np.random.default_rng(seed)
    cmaps = cmaps or [ms.palette()["seq"], "YlGn", "PuBu", "YlOrBr"]
    pw = w * (1 - skew)
    dx = w * skew
    left0 = cx - w / 2
    layer_h = h * 0.42 if n == 1 else h * 0.36
    step_y = 0 if n == 1 else (h - layer_h) / (n - 1)
    y_bottom = cy - h / 2
    rows, cols = 4, 5
    for k in range(n):
        yk = y_bottom + k * step_y
        cm = plt.get_cmap(cmaps[k % len(cmaps)])
        # 底层到顶层画平行四边形单元
        for i in range(rows):
            fi0, fi1 = i / rows, (i + 1) / rows
            for j in range(cols):
                fj0, fj1 = j / cols, (j + 1) / cols
                poly_pts = [
                    (left0 + dx * fi0 + pw * fj0, yk + layer_h * fi0),
                    (left0 + dx * fi0 + pw * fj1, yk + layer_h * fi0),
                    (left0 + dx * fi1 + pw * fj1, yk + layer_h * fi1),
                    (left0 + dx * fi1 + pw * fj0, yk + layer_h * fi1),
                ]
                ax.add_patch(Polygon(poly_pts, closed=True,
                                     fc=cm(0.18 + 0.52 * rng.uniform()),
                                     ec="white", lw=0.35, zorder=z + k * 0.2))
        border = [
            (left0, yk),
            (left0 + pw, yk),
            (left0 + pw + dx, yk + layer_h),
            (left0 + dx, yk + layer_h),
        ]
        ax.add_patch(Polygon(border, closed=True, fc="none", ec=LINE, lw=0.8,
                             zorder=z + k * 0.2 + 0.1))
        if labels and k < len(labels):
            ax.text(left0 + pw + dx + 0.5, yk + layer_h * 0.45, labels[k],
                    ha="left", va="center", fontsize=fs, color=INK, fontweight="bold",
                    zorder=z + n * 0.2 + 0.5)


def wire(ax, *pts, color=LINE, lw=0.9, ls="-", z=4):
    """折线导线（等效电路 / 物理连接）。"""
    ax.add_line(Line2D([p[0] for p in pts], [p[1] for p in pts], color=color, lw=lw,
                       ls=ls, zorder=z, solid_capstyle="round", solid_joinstyle="round"))


def resistor(ax, p1, p2, teeth=5, amp=0.55, frac=0.55, color=LINE, lw=0.9,
             label=None, label_offset=(0, 1.0), fs=6.8, z=4):
    """两端口锯齿电阻符号，居中绘制于 p1→p2。"""
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    L = math.hypot(dx, dy) or 1.0
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux
    body = L * frac
    lead = (L - body) / 2
    pts = [(x1, y1), (x1 + ux * lead, y1 + uy * lead)]
    for k in range(teeth * 2):
        t = lead + body * (k + 0.5) / (teeth * 2)
        s = amp if k % 2 == 0 else -amp
        pts.append((x1 + ux * t + nx * s, y1 + uy * t + ny * s))
    pts += [(x1 + ux * (lead + body), y1 + uy * (lead + body)), (x2, y2)]
    wire(ax, *pts, color=color, lw=lw, z=z)
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx + label_offset[0], my + label_offset[1], label, fontsize=fs,
                color=INK, ha="center", va="center", zorder=z + 1)


def capacitor(ax, p1, p2, gap=0.45, plate=1.3, color=LINE, lw=0.9,
              label=None, label_offset=(0, -1.2), fs=6.8, z=4):
    """两端口平行板电容符号，居中绘制于 p1→p2。"""
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    L = math.hypot(dx, dy) or 1.0
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    a = (mx - ux * gap / 2, my - uy * gap / 2)
    b = (mx + ux * gap / 2, my + uy * gap / 2)
    wire(ax, (x1, y1), a, color=color, lw=lw, z=z)
    wire(ax, b, (x2, y2), color=color, lw=lw, z=z)
    hp = plate / 2
    for pt in (a, b):
        wire(ax, (pt[0] - nx * hp, pt[1] - ny * hp),
             (pt[0] + nx * hp, pt[1] + ny * hp), color=color, lw=lw * 1.25, z=z)
    if label:
        ax.text(mx + label_offset[0], my + label_offset[1], label, fontsize=fs,
                color=INK, ha="center", va="center", zorder=z + 1)


def vsource(ax, cx, cy, r=1.25, label=None, label_offset=(-2.2, 0), fs=6.8,
            fc="white", ec=LINE, lw=0.9, z=4):
    """圆形电压源符号（内含 + / −）。"""
    circle(ax, cx, cy, r, fc=fc, ec=ec, lw=lw, z=z)
    ax.text(cx, cy + r * 0.44, "+", ha="center", va="center", fontsize=fs + 0.2,
            color=INK, fontweight="bold", zorder=z + 0.2)
    ax.text(cx, cy - r * 0.44, "−", ha="center", va="center", fontsize=fs + 0.4,
            color=INK, fontweight="bold", zorder=z + 0.2)
    if label:
        ax.text(cx + label_offset[0], cy + label_offset[1], label, fontsize=fs,
                color=INK, ha="center", va="center", zorder=z + 1)
    return Box(cx, cy, 2 * r, 2 * r)
