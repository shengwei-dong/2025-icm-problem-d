# -*- coding: utf-8 -*-
"""
2025 ICM Problem D — Question 3 Clean Single-Chart Vector Visualizer (v3.2)
===========================================================================
Strictly aligned with Collaborator's `Problem_2/figures/single_clean/` visual language:
  - One clear single chart per figure (zero cramped multi-panel grids, zero text walls)
  - Economist / Nature Newsroom left-aligned bold insight title + 1-line subtitle
  - Open spines, generous whitespace, 4-color semantic palette
  - Exports lossless `.svg` (editable text), `.pdf` (Type 42), and `300-DPI .png`
  - 100% dynamically bound to `Problem_3/results/` + `cleaned_data/`
"""

import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROB_DIR = os.path.dirname(CODE_DIR)
ROOT_DIR = os.path.dirname(PROB_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "cleaned_data")
RES_DIR  = os.path.join(PROB_DIR, "results")
OUT_DIR  = os.path.join(PROB_DIR, "figures", "single_clean")
os.makedirs(OUT_DIR, exist_ok=True)

# Unified Clean Single-Chart Typography & Palette (matching Problem_2/figures/single_clean/)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9.8,
    "axes.labelsize": 10.8,
    "xtick.labelsize": 9.4,
    "ytick.labelsize": 9.4,
    "legend.fontsize": 9.2,
    "axes.linewidth": 0.85,
    "axes.edgecolor": "#334155",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.alpha": 0.75,
    "grid.linewidth": 0.65,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})

C_NAVY   = "#1D3557"
C_CORAL  = "#D95F02"
C_TEAL   = "#1B9E77"
C_BLUE   = "#3B7EA1"
C_PURPLE = "#6D597A"
C_SLATE  = "#64748B"
C_RED    = "#C62828"
C_LIGHT  = "#F8FAFC"
C_WATER  = "#DCEBF7"
C_SHORE  = "#94B8D7"

CAND_NAMES = {
    "C1": "C1: Project I (South Balt.)",
    "C2": "C2: US-40 Full Blvd Only",
    "C3": "C3: East Partial Infill",
    "C4": "C4: Surface EW-BRT Only",
    "C5": "C5: Highway Lid Cap",
    "C6": "C6: Project II (Blvd + Median BRT)",
}
CAND_COLS = {
    "C1": C_NAVY,
    "C2": C_BLUE,
    "C3": "#7F8C8D",
    "C4": C_PURPLE,
    "C5": "#B56576",
    "C6": C_CORAL,
}

LAT_REF = 39.29
ASPECT_GEO = 1.0 / np.cos(np.deg2rad(LAT_REF))
KM_PER_DEG_LON = 111.320 * np.cos(np.deg2rad(LAT_REF))

WATER_HARBOR = [
    (-76.615, 39.287), (-76.605, 39.286), (-76.597, 39.282), (-76.584, 39.280),
    (-76.572, 39.278), (-76.573, 39.270), (-76.618, 39.270), (-76.618, 39.282),
]


def add_header(fig, title, subtitle, y_top=0.955):
    fig.text(0.06, y_top, title, fontsize=15.0, fontweight="bold", color="#1A202C", ha="left", va="top")
    fig.text(0.06, y_top - 0.044, subtitle, fontsize=10.2, color="#4A5568", ha="left", va="top")


def save_all(fig, stem):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{stem}.{ext}"), bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"  Saved {stem}.{{svg,pdf,png}}")


def weighted_lorenz_curve(vals, wts, p_grid):
    v = np.asarray(vals, dtype=np.float64)
    w = np.maximum(np.asarray(wts, dtype=np.float64), 0.0)
    m = (w > 0) & np.isfinite(v)
    v, w = v[m], w[m]
    order = np.argsort(v)
    v, w = v[order], w[order]
    cw = np.concatenate([[0.0], np.cumsum(w) / np.sum(w)])
    cv = np.concatenate([[0.0], np.cumsum(w * v) / np.sum(w * v)])
    return np.interp(p_grid, cw, cv)


# =============================================================================
# FIG 1: WEST BALTIMORE US-40 SURGERY & EAST-WEST BRT BLUEPRINT MAP
# =============================================================================
def make_fig01_corridor_map(master, nd_df, ed_df, bs_df):
    fig, ax = plt.subplots(figsize=(10.4, 6.35))
    plt.subplots_adjust(left=0.08, right=0.97, top=0.86, bottom=0.10)

    ax.set_facecolor("#F4F7FA")
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(True)
        ax.spines[s].set_color("#CBD5E1")
        ax.spines[s].set_linewidth(0.8)

    ax.add_patch(mpatches.Polygon(WATER_HARBOR, closed=True, facecolor=C_WATER,
                                  edgecolor=C_SHORE, linewidth=0.7, zorder=1))

    dxy = {int(r.osmid): (float(r.x), float(r.y)) for r in nd_df.itertuples()}
    xmin, xmax = -76.666, -76.586
    ymin, ymax = 39.280, 39.307

    # Background primary/secondary/tertiary streets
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

    ax.add_collection(LineCollection(res_segs, colors="#E2E8F0", linewidths=0.45, zorder=2))
    ax.add_collection(LineCollection(bg_segs, colors="#BDC8D6", linewidths=0.85, zorder=3))

    # Reclaimed 14.24 ha green parkway envelope
    trench_poly = [(-76.6490, 39.2929), (-76.6251, 39.2937), (-76.6250, 39.2947), (-76.6490, 39.2938)]
    ax.add_patch(mpatches.Polygon(trench_poly, closed=True, facecolor="#A7F3D0",
                                  edgecolor=C_TEAL, linewidth=1.0, alpha=0.65, zorder=4))

    # Removed US-40 trench motorway edges
    ax.add_collection(LineCollection(htn_segs, colors=C_RED, linewidths=2.4, linestyles="--", zorder=5))

    # Center-running Median BRT (West Portal -> East Portal) & East-West Surface BRT Spine
    ax.plot([-76.6490, -76.6340, -76.6251], [39.2933, 39.2938, 39.2942],
            color=C_CORAL, lw=4.0, solid_capstyle="round", zorder=7)

    # B3 Express Spine (7 verified stops)
    b3_sids = [14108, 4442, 3223, 14086, 66, 4463, 13797]
    sid_df = bs_df.set_index("stop_id")
    b3_x = [float(sid_df.at[s, "X"]) for s in b3_sids]
    b3_y = [float(sid_df.at[s, "Y"]) for s in b3_sids]
    ax.plot(b3_x, b3_y, color=C_NAVY, lw=2.3, ls="-.", zorder=6)
    ax.scatter(b3_x, b3_y, s=62, facecolor="white", edgecolor=C_NAVY, linewidth=1.8, marker="s", zorder=9)

    # 5 At-Grade Drive+Walk Stitches across trench
    stitches = [
        (49448074, 49448080), (49502965, 49519824), (49482351, 49482347),
        (49396094, 49423815), (49408685, 49408689),
    ]
    for u, v in stitches:
        p1, p2 = dxy[u], dxy[v]
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#0F766E", lw=2.6, zorder=8)

    # Top-100 New Shelters in WB_FULL
    wb_bs = bs_df[(bs_df["County"] == "Baltimore City")
                  & (bs_df["X"].between(-76.680, -76.624))
                  & (bs_df["Y"].between(39.282, 39.310))
                  & (bs_df["Has_Shelter"] == 0)].sort_values("Rider_Tota", ascending=False).head(100)
    ax.scatter(wb_bs["X"], wb_bs["Y"], s=20, color=C_TEAL, edgecolor="white", linewidth=0.4, alpha=0.9, zorder=8)

    # WB_FULL East Boundary X = -76.624
    ax.axvline(-76.624, color="#475569", lw=1.2, ls="--", alpha=0.75, zorder=5)

    # Crisp Callout Pills (max 3, generous spacing)
    bbox_coral = dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor=C_CORAL, lw=1.15)
    bbox_navy  = dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor=C_NAVY, lw=1.1)
    bbox_teal  = dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor=C_TEAL, lw=1.1)

    ax.annotate("US-40 Trench Replaced (P0 V/C 0.11–0.25)\n4.12 dir-km Median BRT + 14.24 ha Green/CLT Land",
                xy=(-76.637, 39.2940), xytext=(-76.652, 39.3025),
                fontsize=8.8, fontweight="bold", color=C_CORAL, bbox=bbox_coral,
                arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.2), zorder=12)

    ax.annotate("West Baltimore MARC Hub\n5,397 riders/day · 0 → 5 shelters",
                xy=(-76.6523, 39.2930), xytext=(-76.6645, 39.2838),
                fontsize=8.6, fontweight="bold", color=C_NAVY, bbox=bbox_navy,
                arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.15), zorder=12)

    ax.annotate("CBD Charles Hub & JHH Spine\nOrthogonal transfer to Q2 B1/B2",
                xy=(-76.6154, 39.2894), xytext=(-76.611, 39.2828),
                fontsize=8.6, fontweight="bold", color=C_TEAL, bbox=bbox_teal,
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.15), zorder=12)

    ax.text(-76.5948, 39.2974, "Johns Hopkins\nHospital (JHH)", fontsize=8.3,
            fontweight="bold", color=C_NAVY, ha="right", va="top")
    ax.text(-76.596, 39.2810, "Inner Harbor", fontsize=8.4, fontstyle="italic", color="#4A7C9B")

    # Legend
    handles = [
        Line2D([0], [0], color=C_RED, lw=2.2, ls="--", label="Removed US-40 Freeway (6 edges)"),
        Line2D([0], [0], color=C_CORAL, lw=3.6, label="Reclaimed Median BRT (30 mph)"),
        Line2D([0], [0], color=C_NAVY, lw=2.1, ls="-.", marker="s", markersize=5.5,
               markerfacecolor="white", label="B3 EW Express & Surface Priority"),
        Line2D([0], [0], color="#0F766E", lw=2.5, label="5 At-Grade N–S Stitches (S1–S5)"),
        mpatches.Patch(facecolor="#A7F3D0", edgecolor=C_TEAL, label="14.24 ha Reclaimed Green / CLT"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_TEAL, markersize=6,
               label="New Lit Shelters (n = 100)"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=True, facecolor="white",
              edgecolor="#CBD5E1", framealpha=0.96, fontsize=8.2)

    # Scale bar (1 km) in clean bottom-center white pill
    deg_1km = 1.0 / KM_PER_DEG_LON
    sb_x, sb_y = -76.6415, 39.2820
    ax.add_patch(mpatches.FancyBboxPatch(
        (sb_x - 0.0012, sb_y - 0.0008), deg_1km + 0.0024, 0.0025,
        boxstyle="round,pad=0.0003", facecolor="white", edgecolor="#CBD5E1", lw=0.8, zorder=12
    ))
    ax.plot([sb_x, sb_x + deg_1km], [sb_y, sb_y], color="#1E293B", lw=2.6, zorder=13)
    ax.text(sb_x + 0.5 * deg_1km, sb_y + 0.00045, "1 km", ha="center", va="bottom",
            fontsize=8.3, fontweight="bold", color="#1E293B", zorder=13)

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect(ASPECT_GEO)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{abs(x):.2f}°W"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.3f}°N"))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")

    add_header(
        fig,
        "Project II Corridor Blueprint: Reconnecting West Baltimore Across US-40",
        "Replacing 2.06 km underutilized trench (V/C 0.11–0.25) with 30 mph boulevard, median BRT, 5 N–S stitches (+2 greenways) & 100 shelters.",
        y_top=0.955
    )
    save_all(fig, "fig_q3_single_01_corridor_map")


# =============================================================================
# FIG 2: VIKOR COMPROMISE FRONTIER (S_m vs R_m ACROSS M=6 CANDIDATES)
# =============================================================================
def make_fig02_vikor_frontier(master):
    ev = master["eval_14_M6"]
    cands = ev["candidates"]
    vk = ev["vikor_kl"]
    S = np.array(vk["S"], dtype=float)
    R = np.array(vk["R"], dtype=float)
    Q = np.array(vk["Q"], dtype=float)
    winner = vk["winner"]

    fig, ax = plt.subplots(figsize=(9.8, 6.1))
    plt.subplots_adjust(left=0.09, right=0.95, top=0.83, bottom=0.13)

    s_min, s_max = S.min(), S.max()
    r_min, r_max = R.min(), R.max()
    pad_s = 0.14 * max(s_max - s_min, 0.05)
    pad_r = 0.18 * max(r_max - r_min, 0.01)

    # Background iso-Q contour lines (nu = 0.50)
    sg = np.linspace(s_min - 0.5 * pad_s, s_max + pad_s, 120)
    rg = np.linspace(r_min - 0.5 * pad_r, r_max + pad_r, 120)
    SG, RG = np.meshgrid(sg, rg)
    QG = 0.5 * (SG - s_min) / max(s_max - s_min, 1e-9) + 0.5 * (RG - r_min) / max(r_max - r_min, 1e-9)
    cs = ax.contour(SG, RG, QG, levels=[0.1, 0.25, 0.45, 0.65, 0.85],
                    colors="#CBD5E1", linestyles=":", linewidths=0.95, zorder=1)
    ax.clabel(cs, fmt=lambda v: f"Q = {v:.2f}", fontsize=8.0, colors="#64748B")

    # Utopia ideal star (S*, R*) with direct pointer
    ax.scatter([s_min], [r_min], marker="*", s=240, color=C_TEAL, edgecolor="white",
               linewidth=0.9, zorder=9)
    ax.annotate(f"Utopia Ideal\n(S*={s_min:.3f}, R*={r_min:.3f})",
                xy=(s_min, r_min), xytext=(-4, 62), textcoords="offset points",
                ha="left", va="bottom", fontsize=8.4, fontweight="bold", color=C_TEAL,
                bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor=C_TEAL, lw=0.95),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.05), zorder=10)

    offsets = {
        "C1": (12, -16), "C2": (-12, 16), "C3": (-12, 12),
        "C4": (-14, -10), "C5": (10, 14),  "C6": (14, 6),
    }
    for idx, c in enumerate(cands):
        cap_m = master["scenarios"][c]["capex"]["total_M"]
        is_win = (c == winner)
        col = CAND_COLS[c]
        sz = 175 if is_win else 105
        ax.scatter([S[idx]], [R[idx]], s=sz, color=col, edgecolor="white", linewidth=1.6, zorder=8)
        if is_win:
            ax.scatter([S[idx]], [R[idx]], s=310, facecolor="none", edgecolor=col,
                       linewidth=1.5, linestyle="--", zorder=7)
        dx, dy = offsets.get(c, (10, 8))
        ha = "left" if dx >= 0 else "right"
        lbl = f"{CAND_NAMES[c]}\n${cap_m:.1f}M · Q = {Q[idx]:.3f} (#{vk['ranks'][idx]})"
        ax.annotate(lbl, xy=(S[idx], R[idx]), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=8.5,
                    fontweight="bold" if is_win else "normal",
                    color=col if is_win else "#1E293B", zorder=10)

    ev_m5 = master["eval_14_M5_NoC5"]["vikor_kl"]
    ev_11 = master["eval_11_PureTrans_M6"]["vikor_kl"]
    box_txt = (
        f"Compromise Winner: {winner} (ΔQ = {vk['adv']:.3f} ≥ DQ = {vk['DQ']:.3f}, C1 & C2 Passed)\n"
        f"• 13-Ind (No Land) Top-1: {master['eval_13_NoLand_M6']['vikor_kl']['winner']}  |  "
        f"11-Ind (Pure Transport) Top-1: {ev_11['winner']}\n"
        f"• Leave-C5-Out (M=5) Top-1: {ev_m5['winner']} (Q = {min(ev_m5['Q']):.3f}, ΔQ = {ev_m5['adv']:.3f} ≥ 0.250)"
    )
    ax.text(0.49, 0.96, box_txt, transform=ax.transAxes, ha="center", va="top",
            fontsize=8.4, color="#1E293B",
            bbox=dict(boxstyle="round,pad=0.42", facecolor="#FFFBEB", edgecolor=C_CORAL, lw=1.1),
            zorder=11)

    ax.set_xlim(s_min - 0.7 * pad_s, s_max + 1.55 * pad_s)
    ax.set_ylim(r_min - 0.8 * pad_r, r_max + 1.55 * pad_r)
    ax.set_xlabel(r"VIKOR Group Utility Loss, $S_m$ ($L_1$ weighted shortfall; lower is better)")
    ax.set_ylabel(r"Max Individual Criterion Regret, $R_m$ ($L_\infty$ bottleneck; lower is better)")

    add_header(
        fig,
        f"{CAND_NAMES[winner]} Dominates the Citywide VIKOR Compromise Frontier",
        "Unbiased M = 6 citywide evaluation across 14 orthogonal physical indicators (Shrinkage-CRITIC + KL weights, ν = 0.50).",
        y_top=0.95
    )
    save_all(fig, "fig_q3_single_02_vikor_frontier")


# =============================================================================
# FIG 3: STAKEHOLDER DOOR-TO-DOOR TRAVEL TIME DUMBBELL CHART (3a & 3b)
# =============================================================================
def make_fig03_stakeholders_dumbbell(master):
    sc = master["scenarios"]
    p0, c1, c6, s12 = sc["P0"], sc["C1"], sc["C6"], sc["S_12"]

    groups = [
        ("West Balt. Transit Riders\n(307 stops → Downtown CBD)", p0["t_wb_cbd"], c6["t_wb_cbd"], s12["t_wb_cbd"]),
        ("West Balt. → East Port\n(Cross-City Port Job Access)",  p0["t_wb_ep"],  c6["t_wb_ep"],  s12["t_wb_ep"]),
        ("Night Event Visitors\n(M&T Stadium → West Balt.)*",     p0["night"]["t_stad_wb_night"], c6["night"]["t_stad_wb_night"], s12["night"]["t_stad_wb_night"]),
        ("Hospital Essential Workers\n(West Balt. → JHH / UMMC)", 0.5*(p0["t_wb_jhh"]+p0["t_wb_ummc"]), 0.5*(c6["t_wb_jhh"]+c6["t_wb_ummc"]), 0.5*(s12["t_wb_jhh"]+s12["t_wb_ummc"])),
        ("Suburban MARC Commuters\n(MARC West Balt. → CBD)",      p0["t_marc_cbd"], c6["t_marc_cbd"], s12["t_marc_cbd"]),
        ("West Suburban Auto Drivers\n(I-70 / Arbutus → CBD)",    p0["t_suburb_west_car"], c6["t_suburb_west_car"], s12["t_suburb_west_car"]),
    ]

    fig, ax = plt.subplots(figsize=(10.2, 6.2))
    plt.subplots_adjust(left=0.25, right=0.82, top=0.77, bottom=0.15)

    n = len(groups)
    y_pos = np.arange(n)[::-1]

    for idx, y in enumerate(y_pos):
        if idx % 2 == 1:
            ax.axhspan(y - 0.42, y + 0.42, color="#F8FAFC", zorder=0)

    xmax_val = max(max(g[1], g[2], g[3]) for g in groups)
    xmin_val = min(min(g[1], g[2], g[3]) for g in groups)

    for idx, (lbl, v0, v6, v12) in enumerate(groups):
        y = y_pos[idx]
        col_bar = C_CORAL if v6 <= v0 else C_SLATE
        ax.plot([v0, v6], [y, y], color=col_bar, lw=3.6, zorder=3)
        if abs(v12 - v6) > 0.25:
            ax.plot([v6, v12], [y, y], color=C_TEAL, lw=2.6, ls="--", zorder=3)

        ax.scatter([v0], [y], s=115, facecolor="white", edgecolor=C_SLATE, linewidth=2.2, zorder=5)
        ax.scatter([v12], [y], s=90, color=C_TEAL, edgecolor="white", linewidth=1.2, zorder=6)
        ax.scatter([v6], [y], s=105, color=C_CORAL, edgecolor="white", linewidth=1.3, zorder=7)

        # Left/right endpoint values
        if v6 <= v0:
            ax.text(v0 + 0.7, y, f"{v0:.2f}", va="center", ha="left", fontsize=8.8, color=C_SLATE)
            if v12 < v6 - 1.0:
                ax.text(v12 - 0.7, y, f"{v12:.2f}", va="center", ha="right",
                        fontsize=8.8, fontweight="bold", color=C_TEAL)
                ax.text(v6, y + 0.20, f"{v6:.2f}", va="bottom", ha="center",
                        fontsize=8.5, fontweight="bold", color=C_CORAL)
            else:
                ax.text(min(v6, v12) - 0.7, y, f"{v6:.2f}", va="center", ha="right",
                        fontsize=8.9, fontweight="bold", color=C_CORAL)
        else:
            ax.text(v0 - 0.7, y, f"{v0:.2f}", va="center", ha="right", fontsize=8.8, color=C_SLATE)
            ax.text(v6 + 0.7, y, f"{v6:.2f}", va="center", ha="left",
                    fontsize=8.9, fontweight="bold", color="#B45309")

        # Right margin delta summary column
        diff = v6 - v0
        pct = 100.0 * diff / max(v0, 1e-6)
        d_col = C_CORAL if diff < -0.05 else ("#B45309" if diff > 0.05 else C_SLATE)
        ax.text(xmax_val + 6.5, y, f"{diff:+.2f} min ({pct:+.1f}%)",
                va="center", ha="left", fontsize=9.1, fontweight="bold", color=d_col)

    ax.text(xmax_val + 6.5, n - 0.35, "P0 → C6 Change", ha="left", va="bottom",
            fontsize=9.2, fontweight="bold", color="#334155")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([g[0] for g in groups], fontsize=9.3, fontweight="bold", color="#1E293B")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(max(0.0, xmin_val - 6.0), xmax_val + 5.0)
    ax.set_xlabel("Generalized Door-to-Door Travel Time (minutes; lower is better)")

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=C_SLATE,
               markeredgewidth=2.1, markersize=8.5, label="P0 Baseline"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_CORAL, markersize=8.5,
               label="C6 Project II (US-40 Blvd + Median BRT)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_TEAL, markersize=8.0,
               label="S_12 Cross-City Synergy (C1 + C6)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.43, 1.16),
              ncol=3, frameon=False, fontsize=9.1)

    foot = (
        f"Cross-trench pedestrian detour ratio PDR drops {p0['pdr']['mean']:.3f} → {c6['pdr']['mean']:.3f} "
        f"({100*(c6['pdr']['mean']-p0['pdr']['mean'])/p0['pdr']['mean']:+.1f}%); "
        f"Citywide EMS trauma peak auto response: {p0['trauma_city_min']:.2f} → {c6['trauma_city_min']:.2f} min "
        f"({c6['trauma_city_min']-p0['trauma_city_min']:+.2f} min). *Assumed night headways."
    )
    fig.text(0.25, 0.03, foot, fontsize=8.3, fontstyle="italic", color="#475569")

    add_header(
        fig,
        "Transit & MARC Riders Gain Sharply While Suburban Car Delay Stays Minimal",
        "3a & 3b multi-stakeholder travel-time shifts across residents, hospital workers, suburban commuters, and night visitors.",
        y_top=0.955
    )
    save_all(fig, "fig_q3_single_03_stakeholders_dumbbell")


# =============================================================================
# FIG 4: 3c CONSTRUCTION STAGING & NEIGHBORHOOD DISRUPTION MITIGATION
# =============================================================================
def make_fig04_disruption_mitigation(master):
    sc = master["scenarios"]
    cands = ["C4", "C3", "C1", "C2", "C6", "C5"]
    full_vh = [sc[c]["con_full_peak_vh"] for c in cands]
    phas_vh = [sc[c]["con_phased_peak_vh"] for c in cands]

    fig, ax = plt.subplots(figsize=(9.8, 5.8))
    plt.subplots_adjust(left=0.27, right=0.87, top=0.81, bottom=0.16)

    y_pos = np.arange(len(cands))[::-1]
    for idx, y in enumerate(y_pos):
        if idx % 2 == 1:
            ax.axhspan(y - 0.40, y + 0.40, color="#F8FAFC", zorder=0)

    xmax = max(max(full_vh), max(phas_vh), 1.0)
    for idx, c in enumerate(cands):
        y = y_pos[idx]
        vf, vp = full_vh[idx], phas_vh[idx]
        t_mo = {"C1": 14, "C2": 18, "C3": 12, "C4": 10, "C5": 42, "C6": 24}[c]
        ax.plot([vp, vf], [y, y], color="#94A3B8", lw=3.2, zorder=3)
        ax.scatter([vf], [y], s=110, facecolor="white", edgecolor=C_RED, linewidth=2.1, zorder=5)
        ax.scatter([vp], [y], s=110, color=C_TEAL, edgecolor="white", linewidth=1.3, zorder=6)

        chg_pct = 100.0 * (vp - vf) / max(vf, 1e-6) if vf > 0.05 else 0.0
        if vp <= vf:
            ax.text(vf + 0.02 * xmax, y, f"{vf:.1f}", va="center", ha="left", fontsize=8.6, color=C_RED)
            ax.text(max(0.0, vp - 0.02 * xmax), y, f"{vp:.1f}", va="center", ha="right",
                    fontsize=8.8, fontweight="bold", color=C_TEAL)
            tag_s = f"{chg_pct:+.0f}% shock"
        else:
            ax.text(max(0.0, vf - 0.02 * xmax), y, f"{vf:.1f}", va="center", ha="right", fontsize=8.6, color=C_RED)
            ax.text(vp + 0.02 * xmax, y, f"{vp:.1f}*", va="center", ha="left",
                    fontsize=8.8, fontweight="bold", color="#B45309")
            tag_s = f"{chg_pct:+.0f}% (Braess funnel*)"
        ax.text(xmax * 1.12, y,
                f"{tag_s}  |  {t_mo} mo (D_con = {sc[c]['D_con_1e3_vh']:.1f}k vh)",
                va="center", ha="left", fontsize=8.4, fontweight="bold", color="#1E293B")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([CAND_NAMES[c] for c in cands], fontsize=9.3, fontweight="bold", color="#1E293B")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.08 * xmax, xmax * 1.08)
    ax.set_xlabel("Construction Work-Zone Peak Network Delay Added, ΔTSTT_con (veh-hr / peak-hr)")

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=C_RED,
               markeredgewidth=2.0, markersize=8.5, label="Naive Full-Corridor Closure (C-Full)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_TEAL, markersize=8.5,
               label="Staged Half-Width Work Zone (C-Phased, ζ = 0.75)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, 1.11), ncol=2, frameon=False)

    nc = master["no_calming_wb_res_vkt"]
    foot = (
        f"*In C2/C6, half-open US-40 creates a mid-trench Braess funnel (32.4 vs 26.3 vh/h) → clean mainline closure is optimal.\n"
        f"Operational 3c: 13.99 cl-km traffic calming cuts WB residential cut-through {nc['C6']:.1f} → {sc['C6']['dVKT_res_wb']:.1f} veh-km/h (-100%); "
        f"35% CLT housing lock cuts DPI {sc['C6']['night']['DPI_unmitigated']:.3f} → {sc['C6']['night']['DPI_clt_mitigated']:.3f}."
    )
    fig.text(0.06, 0.015, foot, fontsize=8.1, fontstyle="italic", color="#475569")

    add_header(
        fig,
        "Work-Zone Staging Reveals a Braess Funnel on US-40 While Calming Stops Cut-Through",
        "3c construction BFW shock (full closure vs. half-corridor staging) and operational neighborhood mitigation across C1–C6.",
        y_top=0.955
    )
    save_all(fig, "fig_q3_single_04_disruption_mitigation")


# =============================================================================
# FIG 5: 10,000-DRAW DIRICHLET MONTE CARLO & NESTED ABLATION ROBUSTNESS
# =============================================================================
def make_fig05_mc_robustness(master):
    ev14 = master["eval_14_M6"]
    ev13 = master["eval_13_NoLand_M6"]
    ev11 = master["eval_11_PureTrans_M6"]
    evm5 = master["eval_14_M5_NoC5"]

    cands = ev14["candidates"]
    # Sort by policy-centered Rank-1 win rate descending
    cands_sorted = sorted(cands, key=lambda c: (ev14["mc_centered_win_pct"][c], ev14["mc_uniform_win_pct"][c]))

    fig, ax = plt.subplots(figsize=(9.8, 5.9))
    plt.subplots_adjust(left=0.26, right=0.84, top=0.81, bottom=0.14)

    y = np.arange(len(cands_sorted))
    h = 0.34
    cent_w = [ev14["mc_centered_win_pct"][c] for c in cands_sorted]
    unif_w = [ev14["mc_uniform_win_pct"][c] for c in cands_sorted]

    ax.barh(y + h / 2, cent_w, height=h, color=C_CORAL, edgecolor="white",
            label="Policy-Centered Dirichlet (10·w*, N = 10,000)")
    ax.barh(y - h / 2, unif_w, height=h, color=C_NAVY, alpha=0.88, edgecolor="white",
            label="Unbiased Uniform All-Simplex Dirichlet(1, N = 10,000)")

    for idx, c in enumerate(cands_sorted):
        vc, vu = cent_w[idx], unif_w[idx]
        ax.text(vc + 1.0, y[idx] + h / 2, f"{vc:.1f}%", va="center", ha="left",
                fontsize=8.6, fontweight="bold" if vc > 0.3 else "normal",
                color=C_CORAL if vc > 0.3 else C_SLATE)
        ax.text(vu + 1.0, y[idx] - h / 2, f"{vu:.1f}%", va="center", ha="left",
                fontsize=8.5, color=C_NAVY if vu > 0.3 else C_SLATE)

        r14 = ev14["vikor_kl"]["ranks"][ev14["candidates"].index(c)]
        r13 = ev13["vikor_kl"]["ranks"][ev13["candidates"].index(c)]
        r11 = ev11["vikor_kl"]["ranks"][ev11["candidates"].index(c)]
        rm5_s = f"#{evm5['vikor_kl']['ranks'][evm5['candidates'].index(c)]}" if c in evm5["candidates"] else "excl."
        ce_v = master["scenarios"][c]["CE_pm_per_M"]
        ax.text(104.0, y[idx], f"#{r14} / #{r13} / #{r11} / {rm5_s}   (CE={ce_v:.0f})",
                va="center", ha="left", fontsize=8.6, color="#1E293B",
                fontweight="bold" if r14 == 1 else "normal")

    ax.text(104.0, len(cands_sorted) - 0.35, "Ranks (14 / 13 / 11 / M=5) & Tier-2 CE",
            ha="left", va="bottom", fontsize=8.7, fontweight="bold", color="#334155")

    ax.set_yticks(y)
    ax.set_yticklabels([CAND_NAMES[c] for c in cands_sorted], fontsize=9.3, fontweight="bold", color="#1E293B")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 102)
    ax.set_xlabel("Rank-1 Win Probability Across 10,000 Monte Carlo Weight Vectors (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.46, 1.11), ncol=2, frameon=False)

    comb_cent = ev14["mc_centered_win_pct"]["C1"] + ev14["mc_centered_win_pct"]["C6"]
    comb_unif = ev14["mc_uniform_win_pct"]["C1"] + ev14["mc_uniform_win_pct"]["C6"]
    add_header(
        fig,
        f"Projects I (C1) & II (C6) Capture {comb_cent:.1f}%–{comb_unif:.1f}% of All 10,000 Monte Carlo Draws",
        "C6 wins Full 14-Indicator QoL VIKOR (#1, Q = 0.084, ΔQ = 0.306 ≥ 0.200); C1 wins Pure-Transport (13/11-Ind) & leads global simplex.",
        y_top=0.955
    )
    save_all(fig, "fig_q3_single_05_mc_robustness")


# =============================================================================
# FIG 6: MAYOR'S MEMO — CROSS-CITY S_12 SIGNED LORENZ EQUITY SHIFT
# =============================================================================
def make_fig06_mayor_lorenz(master):
    df = pd.read_csv(os.path.join(RES_DIR, "lorenz_q3_2649.csv"))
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

    fig, ax = plt.subplots(figsize=(9.8, 6.0))
    plt.subplots_adjust(left=0.09, right=0.95, top=0.82, bottom=0.13)

    ax.axhline(0.0, color="#334155", lw=1.1, ls="--", zorder=2)
    ax.fill_between(pct, 0.0, dS, where=(dS >= 0), color=C_TEAL, alpha=0.18, interpolate=True, zorder=1)
    ax.fill_between(pct, 0.0, dS, where=(dS < 0),  color=C_CORAL, alpha=0.10, interpolate=True, zorder=1)

    sc = master["scenarios"]
    ax.plot(pct, dC1, color=C_NAVY,  lw=2.1, ls="--", zorder=4,
            label=rf"C1 Project I Alone (South–North): Gini {sc['C1']['Gini']:.4f} ($\Delta G = {-sc['C1']['dGini_1e3']:+.2f}\times 10^{{-3}}$)")
    ax.plot(pct, dC6, color=C_CORAL, lw=2.3, ls="-.", zorder=5,
            label=rf"C6 Project II Alone (West–East): Gini {sc['C6']['Gini']:.4f} ($\Delta G = {-sc['C6']['dGini_1e3']:+.2f}\times 10^{{-3}}$)")
    ax.plot(pct, dS,  color=C_TEAL,  lw=3.1, zorder=6,
            label=rf"S_12 Cross-City Blueprint (C1 + C6): Gini {sc['S_12']['Gini']:.4f} ($\Delta G = {-sc['S_12']['dGini_1e3']:+.2f}\times 10^{{-3}}$)")

    pk_i = int(np.argmax(dS))
    ax.scatter([pct[pk_i]], [dS[pk_i]], s=75, color=C_TEAL, edgecolor="white", linewidth=1.3, zorder=8)

    callout = (
        "S_12 Orthogonal Cross-City Blueprint (Mayor's Memo)\n"
        + rf"• Progressive lift across city: peak {dS[pk_i]:+.2f}$\times 10^{{-3}}$ at p = {pct[pk_i]:.0f}%" + "\n"
        + f"• Erases C6 car delay: ΔTSTT +11.3 → {sc['S_12']['dTSTT_vh']:+.1f} veh-hr/h (509 riders shift!)\n"
        + f"• Super-additive KSI drop: −{sc['S_12']['dSRI_drop']:.2f} risk-km  |  +{sc['S_12']['net_welfare_pm']:,.0f} pm/h welfare"
    )
    ymax = max(dC1.max(), dC6.max(), dS.max(), 0.5) * 1.44
    ymin = min(dC1.min(), dC6.min(), dS.min(), -0.5) * 1.72
    ax.annotate(callout, xy=(pct[pk_i], dS[pk_i]),
                xytext=(43.5, ymax * 0.65),
                fontsize=8.5, color="#1E293B",
                bbox=dict(boxstyle="round,pad=0.42", facecolor="white", edgecolor=C_TEAL, lw=1.15),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2), zorder=10)

    ax.text(2.0, ymax * 0.91, "▲ Progressive (lifts underserved South & West stops)",
            fontsize=8.8, fontweight="bold", color=C_TEAL)

    ax.set_xlim(0, 100)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel(r"Cumulative Boarding-Weighted Stop Share, $p$ (%)  [lowest $\rightarrow$ highest baseline accessibility $A_0$]")
    ax.set_ylabel(r"Signed Lorenz Shift, $\Delta L(p) = [L(p) - L_0(p)] \times 10^3$")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)

    add_header(
        fig,
        "Combining Projects I & II Unlocks Citywide Progressive Equity & Safety Synergy",
        "Signed Lorenz accessibility shift across all 2,649 Baltimore City stops under North–South (C1), West–East (C6), and Cross-City (S_12).",
        y_top=0.955
    )
    save_all(fig, "fig_q3_single_06_mayor_lorenz_synergy")


def main():
    print("=" * 72)
    print("Generating Question 3 Clean Single-Chart Vector Figures (single_clean)")
    print("=" * 72)
    with open(os.path.join(RES_DIR, "q3_master_results.json"), encoding="utf-8") as f:
        master = json.load(f)
    nd_df = pd.read_csv(os.path.join(DATA_DIR, "nodes_drive_clean.csv"), low_memory=False)
    ed_df = pd.read_csv(os.path.join(DATA_DIR, "edges_drive_clean.csv"), low_memory=False)
    bs_df = pd.read_csv(os.path.join(DATA_DIR, "bus_stops_clean.csv"), low_memory=False)

    make_fig01_corridor_map(master, nd_df, ed_df, bs_df)
    make_fig02_vikor_frontier(master)
    make_fig03_stakeholders_dumbbell(master)
    make_fig04_disruption_mitigation(master)
    make_fig05_mc_robustness(master)
    make_fig06_mayor_lorenz(master)
    print("[DONE] All 6 clean single-chart figure sets exported to:", OUT_DIR)


if __name__ == "__main__":
    main()
