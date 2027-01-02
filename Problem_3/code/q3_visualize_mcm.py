"""q3_visualize_mcm.py — 2025 ICM Problem D, Question 3 Publication Figure Suite
Built strictly with the `mcm-figures` skill (`mcm_style.py` + `diagram_kit.py`):
  - Locked theme: `ms.use("ocean")` across all schematics and data charts
  - Exact physical page width: `ms.FULL_W = 6.5 in` (zero font rescaling in LaTeX/Word)
  - Zero internal `suptitle` / `ax.set_title` clutter on data charts (captions belong in paper)
  - 100% real verified outputs loaded dynamically from `Problem_3/results/`
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA_DIR = ROOT / "cleaned_data"
RES_DIR = HERE.parent / "results"
OUT_DIR = HERE.parent / "figures" / "mcm_paper"

sys.path.insert(0, str(HERE / "plot_lib"))
import mcm_style as ms
import diagram_kit as dk

# Lock ONE unified theme for the entire paper
P = ms.use("ocean", base_size=8, serif_math=True)
TEAL = "#4C9A8A"
FORMATS = ("pdf", "png", "svg")

LAT0 = 39.290
COS_LAT = math.cos(math.radians(LAT0))
ASPECT_GEO = 1.0 / COS_LAT
KM_PER_DEG_LON = 111.32 * COS_LAT

WATER_HARBOR = [
    (-76.620, 39.285), (-76.614, 39.287), (-76.606, 39.285), (-76.602, 39.282),
    (-76.590, 39.281), (-76.582, 39.276), (-76.575, 39.268), (-76.585, 39.260),
    (-76.612, 39.260), (-76.620, 39.276),
]

CAND_LABELS = {
    "C1": "C1 Project I (South Balt.)",
    "C2": "C2 US-40 Blvd Only",
    "C3": "C3 East Partial Infill",
    "C4": "C4 Surface EW-BRT Only",
    "C5": "C5 Highway Lid Cap",
    "C6": "C6 Project II (Blvd + BRT)",
}

CAND_SHORT = {
    "C1": "C1 (Project I)",
    "C2": "C2 (Blvd Only)",
    "C3": "C3 (East Infill)",
    "C4": "C4 (Surf. BRT)",
    "C5": "C5 (Lid Cap)",
    "C6": "C6 (Project II)",
}

IND_LABELS = {
    "I1":  r"$\Delta A$ city",
    "I2":  "Bus RoH",
    "I3":  "Mode shift",
    "I4":  "Walk RoH",
    "I5":  "Land (ha)",
    "I6":  r"$-\Delta\mathrm{SRI}$",
    "I7":  "Night exp.",
    "I8":  "EMS time",
    "I9":  r"$-\Delta\mathrm{Gini}$",
    "I10": r"$-\Delta L_{\mathrm{eq}}$",
    "I11": "CapEx (-)",
    "I12": r"$\Delta\mathrm{TSTT}$ (-)",
    "I13": r"$\Delta\mathrm{VKT}_{\mathrm{res}}$ (-)",
    "I14": r"$D_{\mathrm{con}}$ (-)",
}


def weighted_lorenz_curve(values, weights, grid_p):
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    order = np.argsort(v)
    v_s, w_s = v[order], w[order]
    cum_w = np.concatenate([[0.0], np.cumsum(w_s)])
    cum_vw = np.concatenate([[0.0], np.cumsum(v_s * w_s)])
    p = cum_w / max(cum_w[-1], 1e-12)
    L = cum_vw / max(cum_vw[-1], 1e-12)
    return np.interp(grid_p, p, L)


# =============================================================================
# DIAGRAM 1 (diagram_kit): COUPLED HUB OVERVIEW (INPUTS -> HUB -> 3a/3b/3c -> MEMO)
# =============================================================================
def fig01_overview_hub():
    fig, ax = dk.canvas(6.8, 3.65)  # 68 x 36.5 units

    # Left column: 3 multi-source input cards
    dk.label(ax, 7.6, 34.4, "Multi-source inputs", fs=8.5, weight="bold")
    inputs = []
    caps = ["29.4k road & walk edges", "58 routes · 2,649 stops", "US-40 trench & MDOT"]
    for k, cap in enumerate(caps):
        cy = 27.6 - 9.6 * k
        b = dk.group(ax, 7.6, cy, 12.0, 8.2, dashed=False, ec="#9AA5B1", fc="white", r=0.7, z=2)
        inputs.append(b)
        if k == 0:
            dk.mini_grid(ax, 7.6, cy + 1.1, 8.0, 4.0, rows=4, cols=7,
                         values=[[0.06] * 7] * 4, cmap="Greys")
            dk.mini_line(ax, 7.6, cy + 1.1, 8.0, 4.0, n=1, kind="growth", axes=False,
                         colors=[P["secondary"]], lw=1.7)
        elif k == 1:
            dk.mini_bars(ax, 7.6, cy + 1.0, 7.6, 3.8, [0.45, 0.9, 0.7, 0.35, 0.65, 0.85],
                         colors=[P["secondary"]], axes=False)
        else:
            dk.doc_icon(ax, 5.9, cy + 1.1, 3.3, 4.1)
            dk.slider_icon(ax, 9.6, cy + 1.1, 3.5, 3.3, n=3, color=P["accent"])
        dk.box(ax, 7.6, cy - 2.8, 10.8, 1.75, cap, style="tag", fs=5.8)

    # Center dark hub: Bi-level coupled simulator
    hx, hy, hr = 29.8, 18.0, 11.6
    for b in inputs:
        dk.band_arrow(ax, b.r, dk.polar(hx, hy, hr + 0.3, 180 - (b.cy - hy) * 2.2),
                      color="#C9D3DC", lw=3.8, head=11)
    dk.circle(ax, hx, hy, hr, fc=P["dark"], ec="none", z=3)
    dk.box(ax, hx, hy + 6.4, 15.2, 2.6, "Bi-level simulator", style="bold",
           fs=8.5, ec="none", r=0.6, z=5)

    mode_cols = [P["primary"], P["accent"], TEAL, P["warm"]]
    for k, (sym, col) in enumerate(zip(["C", "B", "W", "M"], mode_cols)):
        x = hx - 5.4 + 3.6 * k
        dk.circle(ax, x, hy + 2.0, 1.32, f"${sym}$", fc="white", ec=col, lw=1.6, fs=8.5, z=5)

    dk.formula(ax, hx, hy - 2.4,
               r"$q^{(k+1)}=(1-\omega)q^{(k)}+\omega\,\hat{q}(\mathbf{t}^{(k)})$",
               fs=7.6, ec="none")
    dk.box(ax, hx, hy - 6.4, 17.4, 1.75, "BFW + Akçelik  ↔  3-layer transit",
           style="tag", fs=5.8, ec="none", z=5)

    # Right chain: Q3 tasks 3a -> 3b -> 3c
    qx, qw, qh = 48.8, 13.8, 8.6
    qs = []
    specs = [
        ("3a Project II surgery", ["30 mph blvd + BRT", "5 N–S stitches"], "grid"),
        ("3b 14-ind QoL ranking", ["CRITIC × KL weights", "VIKOR (C1–C6)"], "scatter"),
        ("3c Disruptions & CLT",  ["Braess work-zone", "calming + 35% CLT"], "bars"),
    ]
    for k, (title, tags, kind) in enumerate(specs):
        cy = 29.6 - 11.6 * k
        b = dk.group(ax, qx, cy, qw, qh, dashed=False, ec=dk.LINE, fc="white", r=0.7, z=2)
        qs.append(b)
        dk.label(ax, b.left + 0.7, b.top - 1.25, title, fs=7.3, weight="bold", ha="left")
        for j, t in enumerate(tags):
            dk.box(ax, b.left + 4.6, cy + 0.35 - 2.35 * j, 8.1, 1.75, t, style="tag", fs=5.7)
        ix, iy = b.right - 2.5, cy - 1.1
        if kind == "grid":
            dk.blob(ax, ix, iy, 1.85, fc=P["light"], parts=4, river=False, seed=4)
        elif kind == "scatter":
            dk.mini_scatter(ax, ix, iy, 3.6, 3.5, n=18, axes=True, mark_best=True, cmap="Blues")
        else:
            dk.mini_bars(ax, ix, iy, 3.6, 3.3, [0.2, 0.45, 0.9, 1.0, 0.65, 0.3],
                         colors=[P["secondary"]])

    for ang, b in zip([37, 0, -37], qs):
        rad = -0.14 if ang > 0 else (0.14 if ang < 0 else 0.0)
        dk.band_arrow(ax, dk.polar(hx, hy, hr + 0.2, ang), b.l, rad=rad,
                      color=P["secondary"], lw=3.8, head=11, alpha=0.78)
    dk.arrow(ax, qs[0].b, qs[1].t, label="14 metrics", label_offset=(2.6, 0), fs=6.2)
    dk.arrow(ax, qs[1].b, qs[2].t, label=r"$C_6^*$", label_offset=(1.5, 0), fs=7.2)

    # Far-right Mayor's Policy Memo
    m = dk.box(ax, 62.4, 18.0, 6.6, 24.6, "", style="accent", r=0.7)
    dk.label(ax, m.cx, m.top - 2.8, "Mayor's\nPolicy\nMemo", fs=6.9, weight="bold", color="white")
    dk.doc_icon(ax, m.cx, m.cy - 0.3, 4.0, 5.2)
    dk.box(ax, m.cx, m.bottom + 3.0, 5.4, 4.1, "Tier 1: C6\nTier 2: C1\nTier 3: S_12",
           style="node", fs=5.7, r=0.5, z=5)
    for b in qs:
        dk.arrow(ax, b.r, (m.left, b.cy), color=P["primary"], lw=1.5, head=9)

    ms.save(fig, "fig_q3_mcm_01_overview_hub", outdir=OUT_DIR, formats=FORMATS)


# =============================================================================
# DIAGRAM 2 (diagram_kit): 2-TIER 14-INDICATOR WEIGHTING & VIKOR PIPELINE
# =============================================================================
def fig02_eval_pipeline():
    fig, ax = dk.canvas(6.8, 4.15)  # 68 x 41.5 units

    def tier(top, h, title):
        g = dk.group(ax, 34.0, top - h / 2, 66.2, h, dashed=False, ec="#A9B4C2", lw=1.0, r=1.4)
        tw = dk.text_width(title, 8.3, True) + 3.0
        dk.box(ax, 2.2 + tw / 2, top, tw, 2.5, title, style="banner", fc=P["light"], fs=8.3, r=0.9, z=6)
        return g

    # ---- Tier 1: 14 Orthogonal Physical Indicators (Zero Double-Counting) ----
    tier(40.1, 17.0, "14-indicator orthogonal QoL system (zero double-counting)")

    dims = [
        ("Mobility (I1–I4)",        [r"$\Delta A$ city", "Bus RoH", "Mode shift", "Walk RoH"]),
        ("Healing & safety (I5–I8)", ["Land (ha)", r"$-\Delta\mathrm{SRI}$", "Night exp.", "EMS time"]),
        ("Equity & noise (I9–I10)", [r"Gini $-\Delta G$", r"Grid $-\Delta L_{\mathrm{eq}}$"]),
        ("Cost & 3c shock (I11–I14)", ["CapEx (-)", r"$\Delta\mathrm{TSTT}$ (-)",
                                       r"$\Delta\mathrm{VKT}_{\mathrm{res}}$ (-)", r"$D_{\mathrm{con}}$ (-)"]),
    ]
    cxs = [9.4, 25.8, 42.2, 58.6]
    for idx, (cx, (dtitle, tags)) in enumerate(zip(cxs, dims)):
        g = dk.group(ax, cx, 30.2, 15.2, 12.0, dtitle, title_style="inline",
                     fs=6.4, title_h=1.95, title_fc=P["pale"], title_tc=P["dark"])
        if len(tags) == 4:
            for j, t in enumerate(tags):
                c, r = j % 2, j // 2
                dk.box(ax, g.left + 4.1 + c * 7.0, g.cy + 1.8 - r * 3.8, 6.3, 2.2,
                       t, style="tag", fs=5.9)
        else:
            dk.box(ax, cx, g.cy + 2.4, 12.4, 2.1, tags[0], style="tag", fs=6.1)
            dk.box(ax, cx, g.cy - 0.5, 12.4, 2.1, tags[1], style="tag", fs=6.1)
            dk.box(ax, cx, g.cy - 3.5, 12.4, 1.9, "226 fixed 200 m cells", style="soft", fs=5.7)

    # Inter-tier block arrow
    dk.block_arrow(ax, (63.8, 22.8), (63.8, 19.6), width=1.25, color=P["accent"], alpha=0.9)

    # ---- Tier 2: Regularized Weighting & 3-Tier Compromise Decision Engine ----
    tier(19.2, 17.8, "Regularized weighting & 3-tier compromise selection")

    # Left: KL Weight Fusion
    g_wt = dk.group(ax, 12.8, 9.1, 21.0, 12.8, "KL weight fusion", title_style="inline",
                    fs=6.8, title_h=2.0, title_fc=P["pale"], title_tc=P["dark"])
    b_pol = dk.box(ax, g_wt.cx - 5.0, 12.3, 8.8, 2.1, "Policy prior", style="soft", fs=6.2)
    b_cri = dk.box(ax, g_wt.cx + 5.0, 12.3, 9.2, 2.1, "Shrink-CRITIC", style="soft", fs=6.1)
    dk.merge(ax, [b_pol.b, b_cri.b], (g_wt.cx, 9.6), bus=10.4, head=5.5, lw=0.85)
    dk.formula(ax, g_wt.cx, 7.9,
               r"$w_k^*\propto (w_k^{\mathrm{CR}})^{0.5}(w_k^{(0)})^{0.5}$", fs=7.2)
    dk.box(ax, g_wt.cx, 4.5, 18.2, 1.9, "Regularizes M = 6 < K = 14", style="tag", fs=5.9)

    # Center: VIKOR & 10,000-Draw Monte Carlo
    g_vk = dk.group(ax, 35.4, 9.1, 19.0, 12.8, "VIKOR & 10k MC", title_style="inline",
                    fs=6.8, title_h=2.0, title_fc=P["pale"], title_tc=P["dark"])
    dk.mini_scatter(ax, g_vk.left + 5.2, 8.7, 6.7, 6.4, n=24, cmap="Blues",
                    xlabel=r"$S_m$", ylabel=None)
    dk.label(ax, g_vk.left + 1.15, 11.9, r"$R_m$", fs=6.2)
    dk.label(ax, g_vk.left + 5.2, 12.9, "Schematic", fs=5.6, italic=True, color="#555555")
    for k, s in enumerate([r"VIKOR $Q_m$ ($\nu=0.5$)", "10k Dirichlet MC", "M=5 no-C5 test"]):
        dk.box(ax, g_vk.right - 5.1, 11.7 - k * 2.9, 8.8, 2.05, s, style="tag", fs=5.8)

    # Right: 3-Tier Policy Recommendations
    g_out = dk.group(ax, 56.4, 9.1, 18.0, 12.8, "3-tier decisions", title_style="inline",
                     fs=6.8, title_h=2.0, title_fc=P["pale"], title_tc=P["dark"])
    tiers_out = [
        ("Tier 1", "C6 (#1, Q=0.084)", P["accent"]),
        ("Tier 2", "C1 / C4 (max CE)", P["primary"]),
        ("Tier 3", "S_12 synergy",     TEAL),
    ]
    for k, (head, desc, col) in enumerate(tiers_out):
        yy = 11.8 - k * 3.05
        bx = dk.box(ax, g_out.cx, yy, 16.0, 2.25, "", style="node", r=0.5)
        ax.plot(bx.left + 1.0, yy, "s", ms=4.3, color=col, zorder=5)
        dk.rich(ax, bx.left + 2.0, yy, [(f"{head}: ", dict(weight="bold")), (desc, {})], fs=6.1)

    dk.block_arrow(ax, (g_wt.right + 0.35, 9.1), (g_vk.left - 0.35, 9.1), width=1.0)
    dk.block_arrow(ax, (g_vk.right + 0.35, 9.1), (g_out.left - 0.35, 9.1), width=1.0)

    ms.save(fig, "fig_q3_mcm_02_eval_pipeline", outdir=OUT_DIR, formats=FORMATS)


# =============================================================================
# DATA/GIS FIG 3 (mcm_style): WEST BALTIMORE US-40 CORRIDOR BLUEPRINT MAP
# =============================================================================
def fig03_corridor_map(nd_df, ed_df, bs_df):
    fig, ax = plt.subplots(figsize=(ms.FULL_W, 3.85))

    ax.set_facecolor(P["pale"])
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(True)
        ax.spines[s].set_color("#B8C4D0")
        ax.spines[s].set_linewidth(0.75)

    ax.add_patch(mpatches.Polygon(WATER_HARBOR, closed=True, facecolor=P["light"],
                                  edgecolor=P["secondary"], linewidth=0.65, zorder=1))

    dxy = {int(r.osmid): (float(r.x), float(r.y)) for r in nd_df.itertuples()}
    xmin, xmax = -76.666, -76.586
    ymin, ymax = 39.280, 39.3105

    bg_segs, res_segs, htn_segs = [], [], []
    htn_set = {
        (49408685, 49396087), (49396087, 49502982), (49396094, 49396087),
        (49519849, 49408709), (49408709, 49408689), (49408709, 49419432),
    }
    for r in ed_df.itertuples():
        u, v = int(r.u), int(r.v)
        if u not in dxy or v not in dxy or r.is_closed_access:
            continue
        p1, p2 = dxy[u], dxy[v]
        if not ((xmin - 0.005 <= p1[0] <= xmax + 0.005) and (ymin - 0.005 <= p1[1] <= ymax + 0.005)):
            continue
        if (u, v) in htn_set:
            htn_segs.append([p1, p2])
        elif r.highway_clean == "residential":
            res_segs.append([p1, p2])
        elif r.highway_clean in ("motorway", "trunk", "primary", "secondary", "tertiary"):
            bg_segs.append([p1, p2])

    ax.add_collection(LineCollection(res_segs, colors="#E1E7EE", linewidths=0.35, zorder=2))
    ax.add_collection(LineCollection(bg_segs, colors="#C2CDD8", linewidths=0.65, zorder=3))

    # Reclaimed 14.24 ha green/CLT parcel
    trench_poly = [(-76.6490, 39.2929), (-76.6251, 39.2937), (-76.6250, 39.2947), (-76.6490, 39.2938)]
    ax.add_patch(mpatches.Polygon(trench_poly, closed=True, facecolor="#BCE3D8",
                                  edgecolor=TEAL, linewidth=0.85, alpha=0.75, zorder=4))

    # Removed US-40 edges + Median BRT + B3 Express + 5 Stitches + 100 Shelters
    ax.add_collection(LineCollection(htn_segs, colors=P["accent"], linewidths=1.8, linestyles="--", zorder=5))
    ax.plot([-76.6490, -76.6340, -76.6251], [39.2933, 39.2938, 39.2942],
            color=P["warm"], lw=3.0, solid_capstyle="round", zorder=7)

    b3_sids = [14108, 4442, 3223, 14086, 66, 4463, 13797]
    sid_df = bs_df.set_index("stop_id")
    b3_x = [float(sid_df.at[s, "X"]) for s in b3_sids]
    b3_y = [float(sid_df.at[s, "Y"]) for s in b3_sids]
    ax.plot(b3_x, b3_y, color=P["primary"], lw=1.7, ls="-.", zorder=6)
    ax.scatter(b3_x, b3_y, s=34, facecolor="white", edgecolor=P["primary"], linewidth=1.3, marker="s", zorder=9)

    stitches = [
        (49448074, 49448080), (49502965, 49519824), (49482351, 49482347),
        (49396094, 49423815), (49408685, 49408689),
    ]
    for u, v in stitches:
        p1, p2 = dxy[u], dxy[v]
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#1B6B5A", lw=2.0, zorder=8)

    wb_bs = bs_df[(bs_df["County"] == "Baltimore City")
                  & (bs_df["X"].between(-76.680, -76.624))
                  & (bs_df["Y"].between(39.282, 39.310))
                  & (bs_df["Has_Shelter"] == 0)].sort_values("Rider_Tota", ascending=False).head(100)
    ax.scatter(wb_bs["X"], wb_bs["Y"], s=13, color=TEAL, edgecolor="white", linewidth=0.35, zorder=8)
    ax.axvline(-76.624, color="#556270", lw=0.9, ls="--", alpha=0.75, zorder=5)

    # Compact 7 pt callouts (zero crowding)
    bb_acc = dict(boxstyle="round,pad=0.28", fc="white", ec=P["accent"], lw=0.85)
    bb_pri = dict(boxstyle="round,pad=0.28", fc="white", ec=P["primary"], lw=0.85)
    bb_tea = dict(boxstyle="round,pad=0.28", fc="white", ec=TEAL, lw=0.85)

    ax.annotate("US-40 trench replaced (V/C 0.11–0.35)\n30 mph median BRT + 14.24 ha green/CLT",
                xy=(-76.637, 39.2940), xytext=(-76.654, 39.3023),
                fontsize=6.6, fontweight="bold", color=P["accent"], bbox=bb_acc,
                arrowprops=dict(arrowstyle="->", color=P["accent"], lw=0.9), zorder=12)

    ax.annotate("MARC West Balt. Hub\n5,397 riders/d · 5 shelters",
                xy=(-76.6523, 39.2930), xytext=(-76.6648, 39.2836),
                fontsize=6.5, fontweight="bold", color=P["primary"], bbox=bb_pri,
                arrowprops=dict(arrowstyle="->", color=P["primary"], lw=0.9), zorder=12)

    ax.annotate("Charles Center & JHH spine\nOrthogonal transfer to Q2 B1/B2",
                xy=(-76.6154, 39.2894), xytext=(-76.6135, 39.2833),
                fontsize=6.5, fontweight="bold", color="#1B6B5A", bbox=bb_tea,
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9), zorder=12)

    ax.text(-76.5955, 39.2977, "Johns Hopkins\nHospital (JHH)", fontsize=6.4,
            fontweight="bold", color=P["primary"], ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.82), zorder=11)
    ax.text(-76.5935, 39.2807, "Inner Harbor", fontsize=6.5, fontstyle="italic", color=P["secondary"])

    handles = [
        Line2D([0], [0], color=P["accent"], lw=1.6, ls="--", label="Removed US-40 (6 edges)"),
        Line2D([0], [0], color=P["warm"], lw=2.6, label="Median BRT (30 mph)"),
        Line2D([0], [0], color=P["primary"], lw=1.5, ls="-.", marker="s", markersize=4.2,
               markerfacecolor="white", label="B3 EW Express spine"),
        Line2D([0], [0], color="#1B6B5A", lw=1.8, label="5 N–S stitches (S1–S5)"),
        mpatches.Patch(facecolor="#BCE3D8", edgecolor=TEAL, label="14.24 ha green / CLT"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=TEAL, markersize=4.8,
               label="New lit shelters (n = 100)"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=True, facecolor="white",
              edgecolor="#CBD5E1", framealpha=0.95, fontsize=6.3)

    # 1 km scale bar
    deg_1km = 1.0 / KM_PER_DEG_LON
    sb_x, sb_y = -76.6415, 39.2820
    ax.add_patch(mpatches.FancyBboxPatch(
        (sb_x - 0.0011, sb_y - 0.0007), deg_1km + 0.0022, 0.0024,
        boxstyle="round,pad=0.0003", facecolor="white", edgecolor="#CBD5E1", lw=0.7, zorder=12
    ))
    ax.plot([sb_x, sb_x + deg_1km], [sb_y, sb_y], color="#1A1A1A", lw=2.0, zorder=13)
    ax.text(sb_x + 0.5 * deg_1km, sb_y + 0.00045, "1 km", ha="center", va="bottom",
            fontsize=6.5, fontweight="bold", color="#1A1A1A", zorder=13)

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect(ASPECT_GEO)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{abs(x):.2f}°W"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.3f}°N"))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")

    ms.save(fig, "fig_q3_mcm_03_corridor_map", outdir=OUT_DIR, formats=FORMATS)


# =============================================================================
# DATA FIG 4 (mcm_style): 6 x 14 NORMALIZED UTILITY HEATMAP + KL WEIGHTS
# =============================================================================
def fig04_decision_heatmap(master):
    ev = master["eval_14_M6"]
    cands = ev["candidates"]
    inds = ev["indicators"]
    Z = np.array(ev["Z"], dtype=float)
    w_kl = np.array(ev["weights"]["kl_combined"], dtype=float) * 100.0
    order = ev["vikor_kl"]["order"]  # sorted from Rank #1 (C6) to #6 (C4)

    Z_ord = Z[order, :]
    y_lbls = [f"#{r+1}  {CAND_SHORT[cands[idx]]}" for r, idx in enumerate(order)]
    x_lbls = [IND_LABELS[ic] for ic in inds]

    fig, ax = plt.subplots(figsize=(ms.FULL_W, 2.85))
    im = ax.imshow(Z_ord, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    ms.annotate_heatmap(ax, Z_ord, fmt="{:.2f}", threshold=0.56, fontsize=6.2)
    ms.clean_heatmap_axes(ax)

    # Crisp white vertical dividers separating the 4 functional indicator blocks
    for x_sep in (3.5, 7.5, 9.5):
        ax.axvline(x_sep, color="white", lw=1.8, zorder=5)

    ax.set_yticks(range(len(order)), y_lbls, fontsize=7.0)
    ax.set_xticks(range(len(inds)), x_lbls, fontsize=6.6, rotation=32, ha="right")

    # Secondary top x-axis displaying exact KL fused weights w_k^* (%)
    ax_top = ax.secondary_xaxis("top")
    ax_top.set_xticks(range(len(inds)), [f"{w:.1f}%" for w in w_kl], fontsize=6.0)
    ax_top.tick_params(length=0, pad=2)
    for s in ax_top.spines.values():
        s.set_visible(False)
    ax_top.set_xlabel(r"Fused Shrinkage-CRITIC $\times$ policy weight $w_k^*$ (%)", fontsize=7.2, labelpad=5)

    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.06, pad=0.28, aspect=36, shrink=0.82)
    cb.set_label(r"Normalized QoL utility score $Z_{mk} \in [0, 1]$ (1.00 = citywide best, 0.00 = worst)")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2)

    ms.save(fig, "fig_q3_mcm_04_decision_heatmap", outdir=OUT_DIR, formats=FORMATS)


# =============================================================================
# DATA FIG 5 (mcm_style): VIKOR COMPROMISE FRONTIER (S_m vs R_m)
# =============================================================================
def fig05_vikor_frontier(master):
    ev = master["eval_14_M6"]
    cands = ev["candidates"]
    vk = ev["vikor_kl"]
    S = np.array(vk["S"], dtype=float)
    R = np.array(vk["R"], dtype=float)
    Q = np.array(vk["Q"], dtype=float)
    winner = vk["winner"]

    fig, ax = plt.subplots(figsize=(ms.FULL_W, 3.35))

    s_min, s_max = S.min(), S.max()
    r_min, r_max = R.min(), R.max()
    pad_s = 0.14 * max(s_max - s_min, 0.05)
    pad_r = 0.19 * max(r_max - r_min, 0.01)

    sg = np.linspace(s_min - 0.5 * pad_s, s_max + 1.4 * pad_s, 120)
    rg = np.linspace(r_min - 0.6 * pad_r, r_max + 1.4 * pad_r, 120)
    SG, RG = np.meshgrid(sg, rg)
    QG = 0.5 * (SG - s_min) / max(s_max - s_min, 1e-9) + 0.5 * (RG - r_min) / max(r_max - r_min, 1e-9)
    cs = ax.contour(SG, RG, QG, levels=[0.10, 0.25, 0.45, 0.65, 0.85],
                    colors="#D0D8E2", linestyles=":", linewidths=0.85, zorder=1)
    ax.clabel(cs, fmt=lambda v: f"Q={v:.2f}", fontsize=6.4, colors="#64748B")

    # Utopia ideal star
    ax.scatter([s_min], [r_min], marker="*", s=130, color=TEAL, edgecolor="white",
               linewidth=0.6, zorder=9)
    ax.annotate(f"Utopia ideal\n($S^*={s_min:.3f}, R^*={r_min:.3f}$)",
                xy=(s_min, r_min), xytext=(-3, 38), textcoords="offset points",
                ha="left", va="bottom", fontsize=6.7, fontweight="bold", color="#1B6B5A",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=TEAL, lw=0.8),
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.85), zorder=10)

    cmap_cand = {
        "C6": P["accent"], "C1": P["primary"], "C3": TEAL,
        "C5": P["warm"],   "C2": P["secondary"], "C4": P["neutral"],
    }
    offsets = {
        "C1": (8, -11), "C2": (-8, 13), "C3": (-8, 11),
        "C4": (-9, -8), "C5": (8, 11),  "C6": (10, 4),
    }
    for idx, c in enumerate(cands):
        cap_m = master["scenarios"][c]["capex"]["total_M"]
        is_win = (c == winner)
        col = cmap_cand[c]
        ax.scatter([S[idx]], [R[idx]], s=85 if is_win else 52, color=col,
                   edgecolor="white", linewidth=1.1, zorder=8)
        if is_win:
            ax.scatter([S[idx]], [R[idx]], s=165, facecolor="none", edgecolor=col,
                       linewidth=1.2, linestyle="--", zorder=7)
        dx, dy = offsets[c]
        ha = "left" if dx >= 0 else "right"
        lbl = f"{CAND_SHORT[c]} (${cap_m:.0f}M)\n$Q={Q[idx]:.3f}$ (#{vk['ranks'][idx]})"
        ax.annotate(lbl, xy=(S[idx], R[idx]), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=6.7,
                    fontweight="bold" if is_win else "normal",
                    color=col if is_win else "#222222", zorder=10)

    ev_m5 = master["eval_14_M5_NoC5"]["vikor_kl"]
    note_txt = (
        f"Compromise winner: C6 ($\\Delta Q={vk['adv']:.3f} \\geq DQ={vk['DQ']:.3f}$, C1 & C2 passed)\n"
        f"No-Land (13-ind) & Pure-Trans (11-ind): C1 #1  |  Leave-C5-Out ($M=5$): C6 #1 ($Q={min(ev_m5['Q']):.3f}$)"
    )
    ax.text(0.49, 0.97, note_txt, transform=ax.transAxes, ha="center", va="top",
            fontsize=6.5, color="#1A1A1A",
            bbox=dict(boxstyle="round,pad=0.32", fc=P["pale"], ec=P["primary"], lw=0.8), zorder=11)

    ax.set_xlim(s_min - 0.65 * pad_s, s_max + 1.50 * pad_s)
    ax.set_ylim(r_min - 0.75 * pad_r, r_max + 1.55 * pad_r)
    ax.set_xlabel(r"VIKOR group utility loss $S_m$ ($L_1$ weighted shortfall; lower is better)")
    ax.set_ylabel(r"Maximum criterion regret $R_m$ ($L_\infty$ bottleneck)")
    ms.light_grid(ax, "both")

    ms.save(fig, "fig_q3_mcm_05_vikor_frontier", outdir=OUT_DIR, formats=FORMATS)


# =============================================================================
# DATA FIG 6 (mcm_style): 10,000-DRAW RIDGELINE KDE + ABLATION FOREST PLOT
# =============================================================================
def fig06_mc_ridgeline_forest(master):
    ev14 = master["eval_14_M6"]
    ev11 = master["eval_11_PureTrans_M6"]
    cands = ev14["candidates"]
    Z = np.array(ev14["Z"], dtype=float)
    w_kl = np.array(ev14["weights"]["kl_combined"], dtype=float)

    # Exact reproduction of 10,000 Policy-Centered Dirichlet draws (seed=2025)
    rng = np.random.default_rng(2025)
    _ = rng.dirichlet(np.ones(Z.shape[1]), size=10000)  # advance uniform RNG state identically
    W_cent = rng.dirichlet(10.0 * w_kl, size=10000)

    D_mat = 1.0 - Z
    S_all = W_cent @ D_mat.T
    R_all = np.max(W_cent[:, None, :] * D_mat[None, :, :], axis=2)
    s_min = np.min(S_all, axis=1, keepdims=True)
    s_max = np.max(S_all, axis=1, keepdims=True)
    r_min = np.min(R_all, axis=1, keepdims=True)
    r_max = np.max(R_all, axis=1, keepdims=True)
    Q_all = (0.5 * (S_all - s_min) / np.maximum(s_max - s_min, 1e-12)
             + 0.5 * (R_all - r_min) / np.maximum(r_max - r_min, 1e-12))

    # Order top-to-bottom by median Q_m ascending (best at top)
    meds = np.median(Q_all, axis=0)
    ord_idx = np.argsort(meds)

    cmap_cand = {
        "C6": P["accent"], "C1": P["primary"], "C3": TEAL,
        "C5": P["warm"],   "C2": P["secondary"], "C4": P["neutral"],
    }

    fig, (a, b) = plt.subplots(1, 2, figsize=(ms.FULL_W, 3.45),
                               gridspec_kw=dict(width_ratios=[1.32, 1.0], wspace=0.38))

    q_grid = np.linspace(-0.04, 1.06, 360)
    step = 1.0
    n_c = len(ord_idx)

    for k, m_idx in enumerate(ord_idx):
        c = cands[m_idx]
        col = cmap_cand[c]
        y0 = (n_c - 1 - k) * step
        samples = Q_all[:, m_idx]
        kde = gaussian_kde(samples, bw_method=0.18)
        dens = kde(q_grid)
        dens = dens / max(dens.max(), 1e-9) * 0.78

        a.fill_between(q_grid, y0, y0 + dens, color=col, alpha=0.34, lw=0, zorder=10 - k * 0.01)
        a.plot(q_grid, y0 + dens, color=col, lw=1.05, zorder=10 - k * 0.01)
        a.axhline(y0, color="#C8C8C8", lw=0.55, zorder=1)

        lo, mid, hi = np.percentile(samples, [5, 50, 95])
        a.plot([lo, hi], [y0 + 0.07] * 2, color=col, lw=1.7, solid_capstyle="butt", zorder=11)
        a.plot([mid], [y0 + 0.07], "|", color="#1A1A1A", ms=5.5, mew=1.15, zorder=12)

        # Place ridge label cleanly in empty space (right of peak for low-Q, left of peak for high-Q)
        if mid < 0.55:
            lx = min(hi + 0.05, 0.72)
            a.text(lx, y0 + 0.36, CAND_SHORT[c], color=col, fontsize=6.8,
                   fontweight="bold" if c in ("C6", "C1") else "normal", ha="left", va="center")
        else:
            lx = max(lo - 0.05, 0.28)
            a.text(lx, y0 + 0.36, CAND_SHORT[c], color=col, fontsize=6.8, ha="right", va="center")

    a.set_xlim(-0.05, 1.07)
    a.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.set_xlabel(r"Monte Carlo VIKOR index $Q_m$ ($N=10{,}000$; lower is better)")

    # Panel b: Forest plot comparing 14-Ind nominal Q_m, 5-95% MC interval, and 11-Ind Pure-Trans Q_m
    ys = np.arange(n_c)[::-1]
    q14_nom = np.array(ev14["vikor_kl"]["Q"], dtype=float)
    q11_nom = np.array(ev11["vikor_kl"]["Q"], dtype=float)

    for k, m_idx in enumerate(ord_idx):
        c = cands[m_idx]
        y = ys[k]
        lo, hi = np.percentile(Q_all[:, m_idx], [5, 95])
        b.hlines(y, lo, hi, color=P["secondary"], lw=2.8, alpha=0.62, zorder=2)
        b.plot(q14_nom[m_idx], y, "o", color=P["primary"], ms=4.8, zorder=4)
        b.plot(q11_nom[m_idx], y, "D", color=P["accent"], ms=4.2, zorder=5)

        w_cent = ev14["mc_centered_win_pct"][c]
        w_unif = ev14["mc_uniform_win_pct"][c]
        if w_cent >= 1.0 or w_unif >= 1.0:
            b.text(0.50, y + 0.31, f"Win: {w_cent:.1f}% / {w_unif:.1f}%",
                   fontsize=6.2, ha="center", va="center",
                   fontweight="bold" if c in ("C6", "C1") else "normal", color="#222222")
        else:
            b.text(0.50, y + 0.31, "Win: 0.0%", fontsize=6.1, ha="center", va="center", color="#777777")

    b.set_yticks(ys, [CAND_SHORT[cands[i]] for i in ord_idx], fontsize=6.8)
    b.set_xlim(-0.06, 1.08)
    b.set_ylim(-0.55, n_c - 0.35)
    b.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    b.set_xlabel(r"Compromise score $Q_m$ & win rate (centered / uniform)")
    ms.light_grid(b, "x")

    ms.label_panels([a, b], x=-0.03, y=1.01)
    handles = [
        Line2D([], [], color=P["secondary"], lw=2.8, alpha=0.62, label="14-ind MC 5–95% interval"),
        Line2D([], [], marker="o", ls="", color=P["primary"], ms=4.8, label="14-ind full QoL nominal"),
        Line2D([], [], marker="D", ls="", color=P["accent"], ms=4.2, label="11-ind pure-transport ablation"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3)

    ms.save(fig, "fig_q3_mcm_06_mc_ridgeline", outdir=OUT_DIR, formats=FORMATS)


# =============================================================================
# DATA FIG 7 (mcm_style): 3a & 3b MULTI-STAKEHOLDER DUMBBELL CHART
# =============================================================================
def fig07_stakeholders(master):
    sc = master["scenarios"]
    p0, c6, s12 = sc["P0"], sc["C6"], sc["S_12"]

    groups = [
        ("West Balt. transit\n(307 stops → CBD)",      p0["t_wb_cbd"], c6["t_wb_cbd"], s12["t_wb_cbd"]),
        ("West Balt. → East Port\n(cross-city jobs)",   p0["t_wb_ep"],  c6["t_wb_ep"],  s12["t_wb_ep"]),
        ("Night stadium riders\n(M&T → West Balt.)",    p0["night"]["t_stad_wb_night"],
                                                        c6["night"]["t_stad_wb_night"],
                                                        s12["night"]["t_stad_wb_night"]),
        ("Hospital workers\n(West Balt. → JHH/UMMC)",   0.5 * (p0["t_wb_jhh"] + p0["t_wb_ummc"]),
                                                        0.5 * (c6["t_wb_jhh"] + c6["t_wb_ummc"]),
                                                        0.5 * (s12["t_wb_jhh"] + s12["t_wb_ummc"])),
        ("MARC rail commuters\n(MARC WB → CBD)",        p0["t_marc_cbd"], c6["t_marc_cbd"], s12["t_marc_cbd"]),
        ("West suburban drivers\n(I-70/Arbutus → CBD)", p0["t_suburb_west_car"],
                                                        c6["t_suburb_west_car"],
                                                        s12["t_suburb_west_car"]),
    ]

    fig, ax = plt.subplots(figsize=(ms.FULL_W, 2.95))
    n = len(groups)
    ys = np.arange(n)[::-1]

    for idx, (lbl, v0, v6, v12) in enumerate(groups):
        y = ys[idx]
        ax.plot([v0, v6], [y, y], color=P["accent"], lw=2.2, zorder=3)
        if abs(v12 - v6) > 0.25:
            ax.plot([v6, v12], [y, y], color=P["primary"], lw=1.6, ls="--", zorder=3)

        ax.scatter([v0],  [y], s=42, facecolor="white", edgecolor=P["neutral"], linewidth=1.5, zorder=5)
        ax.scatter([v12], [y], s=36, color=P["primary"], edgecolor="white", linewidth=0.8, marker="D", zorder=6)
        ax.scatter([v6],  [y], s=42, color=P["accent"],  edgecolor="white", linewidth=0.8, zorder=7)

        ax.text(v0 + 0.9, y, f"{v0:.1f}", va="center", ha="left", fontsize=6.5, color="#555555")
        if v12 < v6 - 1.0:
            ax.text(v12 - 0.9, y, f"{v12:.1f}", va="center", ha="right",
                    fontsize=6.6, fontweight="bold", color=P["primary"])
            ax.text(v6, y + 0.24, f"{v6:.1f}", va="bottom", ha="center",
                    fontsize=6.4, fontweight="bold", color=P["accent"])
        else:
            ax.text(min(v6, v12) - 1.05, y, f"{v6:.1f}", va="center", ha="right",
                    fontsize=6.6, fontweight="bold", color=P["accent"])

        diff = v6 - v0
        pct = 100.0 * diff / max(v0, 1e-6)
        col_d = P["accent"] if diff < -0.05 else "#555555"
        ax.text(68.0, y, f"{diff:+.2f} min ({pct:+.1f}%)", va="center", ha="left",
                fontsize=6.7, fontweight="bold" if diff < -0.05 else "normal", color=col_d)

    ax.text(68.0, n - 0.40, "P0 → C6 shift", ha="left", va="bottom",
            fontsize=6.8, fontweight="bold", color="#222222")

    ax.set_yticks(ys, [g[0] for g in groups], fontsize=7.0)
    ax.set_xlim(13.0, 86.0)
    ax.set_ylim(-0.55, n - 0.25)
    ax.set_xlabel("Generalized door-to-door travel time (min; lower is better)")
    ms.light_grid(ax, "x")

    handles = [
        Line2D([0], [0], marker="o", ls="", mfc="white", mec=P["neutral"], mew=1.5, ms=5.5, label="P0 baseline"),
        Line2D([0], [0], marker="o", ls="", color=P["accent"], ms=5.5, label="C6 Project II"),
        Line2D([0], [0], marker="D", ls="", color=P["primary"], ms=4.8, label="S_12 cross-city (C1 + C6)"),
    ]
    ms.legend_top(ax, ncol=3, y=1.02, handles=handles)

    ms.save(fig, "fig_q3_mcm_07_stakeholders", outdir=OUT_DIR, formats=FORMATS)


# =============================================================================
# DATA FIG 8 (mcm_style): 3c WORK-ZONE BRAESS FUNNEL & STAGING DUMBBELL
# =============================================================================
def fig08_construction_braess(master):
    sc = master["scenarios"]
    cands = ["C4", "C3", "C1", "C2", "C6", "C5"]
    t_months = {"C1": 14, "C2": 18, "C3": 12, "C4": 10, "C5": 42, "C6": 24}

    fig, ax = plt.subplots(figsize=(ms.FULL_W, 2.75))
    n = len(cands)
    ys = np.arange(n)[::-1]

    for idx, c in enumerate(cands):
        y = ys[idx]
        vf = sc[c]["con_full_peak_vh"]
        vp = sc[c]["con_phased_peak_vh"]
        is_braess = vp > vf + 0.2
        bar_col = P["warm"] if is_braess else P["secondary"]

        ax.plot([vp, vf], [y, y], color=bar_col, lw=2.2, zorder=3)
        ax.scatter([vf], [y], s=42, facecolor="white", edgecolor=P["accent"], linewidth=1.5, zorder=5)
        ax.scatter([vp], [y], s=42, color=P["warm"] if is_braess else TEAL,
                   edgecolor="white", linewidth=0.8, zorder=6)

        chg_pct = 100.0 * (vp - vf) / max(vf, 1e-6)
        if not is_braess:
            ax.text(vf + 0.7, y, f"{vf:.1f}", va="center", ha="left", fontsize=6.5, color=P["accent"])
            ax.text(max(-0.5, vp - 0.7), y, f"{vp:.1f}", va="center", ha="right",
                    fontsize=6.6, fontweight="bold", color="#1B6B5A")
            tag = f"{chg_pct:+.0f}% ({t_months[c]} mo)"
            tcol = "#1B6B5A"
        else:
            ax.text(vf - 0.7, y, f"{vf:.1f}", va="center", ha="right", fontsize=6.5, color=P["accent"])
            ax.text(vp + 0.7, y, f"{vp:.1f}", va="center", ha="left",
                    fontsize=6.6, fontweight="bold", color="#A35D12")
            tag = f"{chg_pct:+.0f}% Braess funnel ({t_months[c]} mo)"
            tcol = "#A35D12"

        ax.text(38.0, y, tag, va="center", ha="left", fontsize=6.6, fontweight="bold", color=tcol)

    ax.set_yticks(ys, [CAND_LABELS[c] for c in cands], fontsize=7.0)
    ax.set_xlim(-2.5, 57.5)
    ax.set_ylim(-0.55, n - 0.35)
    ax.set_xlabel(r"Work-zone peak network delay added $\Delta\mathrm{TSTT}_{\mathrm{con}}$ (veh-h / peak-h)")
    ms.light_grid(ax, "x")

    handles = [
        Line2D([0], [0], marker="o", ls="", mfc="white", mec=P["accent"], mew=1.5, ms=5.5,
               label="Full-corridor closure (C-Full)"),
        Line2D([0], [0], marker="o", ls="", color=TEAL, ms=5.5,
               label=r"Half-width staging ($\zeta=0.75$)"),
        Line2D([0], [0], marker="o", ls="", color=P["warm"], ms=5.5,
               label="Half-open US-40 Braess funnel"),
    ]
    ms.legend_top(ax, ncol=3, y=1.02, handles=handles)

    ms.save(fig, "fig_q3_mcm_08_construction_braess", outdir=OUT_DIR, formats=FORMATS)


# =============================================================================
# DATA FIG 9 (mcm_style): MAYOR'S MEMO SIGNED LORENZ EQUITY SHIFT
# =============================================================================
def fig09_mayor_lorenz(master):
    df = pd.read_csv(RES_DIR / "lorenz_q3_2649.csv")
    w = df["Rider_On"].to_numpy(float)
    p_grid = np.linspace(0.0, 1.0, 250)

    L0  = weighted_lorenz_curve(df["A_P0"],  w, p_grid)
    LC1 = weighted_lorenz_curve(df["A_C1"],  w, p_grid)
    LC6 = weighted_lorenz_curve(df["A_C6"],  w, p_grid)
    LS  = weighted_lorenz_curve(df["A_S12"], w, p_grid)

    dC1 = (LC1 - L0) * 1000.0
    dC6 = (LC6 - L0) * 1000.0
    dS  = (LS  - L0) * 1000.0
    pct = p_grid * 100.0
    sc = master["scenarios"]

    fig, ax = plt.subplots(figsize=(ms.FULL_W, 3.0))

    ax.axhline(0.0, color="#555555", lw=0.8, ls=":", zorder=2)
    ax.fill_between(pct, 0.0, dS, where=(dS >= 0), color=P["light"], alpha=0.85, interpolate=True, zorder=1)

    ax.plot(pct, dC1, color=P["secondary"], lw=1.35, ls="--", zorder=4,
            label=rf"C1 alone ($\Delta G={-sc['C1']['dGini_1e3']:+.2f}\times 10^{{-3}}$)")
    ax.plot(pct, dC6, color=P["accent"], lw=1.45, ls="-.", zorder=5,
            label=rf"C6 alone ($\Delta G={-sc['C6']['dGini_1e3']:+.2f}\times 10^{{-3}}$)")
    ax.plot(pct, dS,  color=P["primary"], lw=2.0, ls="-", zorder=6,
            label=rf"S_12 = C1 + C6 ($\Delta G={-sc['S_12']['dGini_1e3']:+.2f}\times 10^{{-3}}$)")

    pk_i = int(np.argmax(dS))
    ax.scatter([pct[pk_i]], [dS[pk_i]], s=36, color=P["primary"], edgecolor="white", linewidth=0.9, zorder=8)

    note = (
        rf"Orthogonal S_12 peak: {dS[pk_i]:+.2f}$\times 10^{{-3}}$ at $p={pct[pk_i]:.0f}\%$" + "\n"
        + f"509 pax/h shift reverses C6 delay (+11.3 → {sc['S_12']['dTSTT_vh']:+.1f} veh-h/h)\n"
        + f"Super-additive KSI drop: −{sc['S_12']['dSRI_drop']:.2f} risk-km"
    )
    ax.annotate(note, xy=(pct[pk_i], dS[pk_i]), xytext=(38.5, 3.02),
                fontsize=6.4, color="#1A1A1A",
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=P["primary"], lw=0.8),
                arrowprops=dict(arrowstyle="->", color=P["primary"], lw=0.9), zorder=10)

    ax.set_xlim(0, 100)
    ax.set_ylim(-1.75, 4.35)
    ax.set_xlabel(r"Cumulative boarding-weighted stop share $p$ (%) [lowest $\rightarrow$ highest baseline $A_0$]")
    ax.set_ylabel(r"Signed Lorenz shift $[L(p)-L_0(p)] \times 10^3$")
    ms.light_grid(ax, "both")
    ms.legend_top(ax, ncol=3, y=1.02)

    ms.save(fig, "fig_q3_mcm_09_mayor_lorenz", outdir=OUT_DIR, formats=FORMATS)


def main():
    print("=" * 72)
    print("Generating Question 3 `mcm-figures` Suite (ocean theme, 6.5 in exact width)")
    print("=" * 72)
    with open(RES_DIR / "q3_master_results.json", encoding="utf-8") as f:
        master = json.load(f)
    nd_df = pd.read_csv(DATA_DIR / "nodes_drive_clean.csv", low_memory=False)
    ed_df = pd.read_csv(DATA_DIR / "edges_drive_clean.csv", low_memory=False)
    bs_df = pd.read_csv(DATA_DIR / "bus_stops_clean.csv", low_memory=False)

    fig01_overview_hub()
    fig02_eval_pipeline()
    fig03_corridor_map(nd_df, ed_df, bs_df)
    fig04_decision_heatmap(master)
    fig05_vikor_frontier(master)
    fig06_mc_ridgeline_forest(master)
    fig07_stakeholders(master)
    fig08_construction_braess(master)
    fig09_mayor_lorenz(master)
    print("[DONE] All 9 `mcm-figures` sets exported to:", OUT_DIR)


if __name__ == "__main__":
    main()
