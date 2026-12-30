# -*- coding: utf-8 -*-
"""
2025 ICM Problem D — Question 1 Publication-Grade Vector Figures (v5.2, O-Award Style)
======================================================================================
Unified Nature / ICM O-Award visual grammar across all 5 figures:
  - Consistent semantic colorblind-safe palette (scenarios, periods, stakeholders, maps)
  - Consistent Arial typography with verified Unicode glyphs (α, β, Δ, ↔, →, ≤, −, ×, °)
  - Unified legend styling helper across every panel
  - Cartographic polish on maps: correct geographic aspect ratio, degree ticks, 5 km scale bar, N arrow
  - Lossless vector export: .svg (editable text), .pdf (TrueType 42), plus 300-DPI .png preview

Reads:  ../results/ and ../../cleaned_data/
Writes: ../figures/
"""

import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROB_DIR = os.path.dirname(CODE_DIR)
ROOT_DIR = os.path.dirname(PROB_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "cleaned_data")
RES_DIR  = os.path.join(PROB_DIR, "results")
FIG_DIR  = os.path.join(PROB_DIR, "figures", "standard")
os.makedirs(FIG_DIR, exist_ok=True)

# =============================================================================
# GLOBAL UNIFIED O-AWARD / NATURE STYLE & SEMANTIC PALETTE
# =============================================================================
C_BASE  = "#2A9D8F"   # s=0 Baseline, favorable sensitivity, MD 173
C_COLL  = "#D64550"   # s=1 Collapsed, P1 Peak, severe surge, compliant I-695W, unfavorable
C_EXTRM = "#8C1D40"   # s=1 (+15%) No Rebuild, extreme surge
C_REB4  = "#3B75AF"   # s=2 Rebuild (4L, +15%), flow decrease
C_EXP6  = "#1D3557"   # s=2B Expansion (6L, +15%), P2 Reverse, internal zones, Counted C
C_ABL   = "#7A8B99"   # s=1 Pure BPR ablation, neutral road cues
C_AMBER = "#E58E26"   # Queue delay, stitches, V/C=0.85, car detour, gateway markers, Val F
C_PLUM  = "#7B5EA7"   # Virtual south closure, unregulated detour, exposed bus stops
C_INK   = "#0F172A"   # Primary title & strong text
C_SPINE = "#334155"   # Axis spines
C_MAPBG = "#F8FAFC"   # Editorial map canvas
C_GRID  = "#CBD5E1"   # Subtle dashed grid & legend border

COS_LAT = math.cos(math.radians(39.32))

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.titlecolor": C_INK,
    "axes.labelsize": 9.5,
    "axes.labelcolor": C_INK,
    "axes.edgecolor": C_SPINE,
    "axes.linewidth": 0.85,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": C_GRID,
    "grid.alpha": 0.45,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "xtick.color": C_SPINE,
    "ytick.color": C_SPINE,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})

# 13 Zones: (code, short_label, (lon, lat), is_gateway, (dx_lbl, dy_lbl), ha)
ZONES_META = [
    ("Z1",  "Z1 Port East",  (-76.500, 39.255), False, ( 0.008,  0.010), "left"),
    ("Z2",  "Z2 South/I-97", (-76.582, 39.205), True,  (-0.004, -0.016), "center"),
    ("Z3",  "Z3 Brooklyn",   (-76.602, 39.233), False, ( 0.008,  0.006), "left"),
    ("Z4",  "Z4 CBD",        (-76.615, 39.291), False, ( 0.000,  0.012), "center"),
    ("Z5",  "Z5 W. Balt.",   (-76.654, 39.297), False, (-0.006,  0.013), "right"),
    ("Z6",  "Z6 E. Balt.",   (-76.577, 39.294), False, ( 0.008,  0.009), "left"),
    ("Z7",  "Z7 Towson",     (-76.604, 39.375), False, ( 0.008,  0.006), "left"),
    ("Z8",  "Z8 Arbutus",    (-76.716, 39.272), False, (-0.008, -0.012), "right"),
    ("Z9",  "Z9 NE I-95",    (-76.480, 39.370), True,  (-0.004,  0.014), "center"),
    ("Z10", "Z10 SW Gate",   (-76.705, 39.228), True,  (-0.008, -0.015), "right"),
    ("Z11", "Z11 N I-83",    (-76.642, 39.452), True,  ( 0.010,  0.002), "left"),
    ("Z12", "Z12 NW I-795",  (-76.819, 39.437), True,  ( 0.010,  0.006), "left"),
    ("Z13", "Z13 W I-70",    (-76.753, 39.307), True,  (-0.006,  0.014), "right"),
]


def style_legend(ax, **kwargs):
    params = dict(
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=C_GRID,
        framealpha=0.96,
        fancybox=True,
        borderpad=0.45,
        handlelength=1.8,
        fontsize=7.9,
        labelspacing=0.35,
    )
    params.update(kwargs)
    leg = ax.legend(**params)
    leg.get_frame().set_linewidth(0.75)
    return leg


def style_map_axis(ax, xlim, ylim, scale_pos, north_pos, tick_step_x=0.10, tick_step_y=0.05):
    ax.set_facecolor(C_MAPBG)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect(1.0 / COS_LAT)
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#475569")
        ax.spines[sp].set_linewidth(0.8)
    ax.tick_params(direction="in", top=True, right=True, length=3.5, width=0.75, labelsize=8.0, color="#475569")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(tick_step_x))
    ax.yaxis.set_major_locator(mticker.MultipleLocator(tick_step_y))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{abs(v):.2f}°W"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.2f}°N"))
    ax.grid(color="#CBD5E1", alpha=0.35, linestyle=":", linewidth=0.55, zorder=0)

    # 5 km scale bar
    dx_5km = 5000.0 / (111320.0 * COS_LAT)
    sx, sy = scale_pos
    pad_x = dx_5km * 0.18
    pad_y = (ylim[1] - ylim[0]) * 0.022
    ax.add_patch(plt.Rectangle(
        (sx - pad_x, sy - pad_y * 0.7), dx_5km + 2 * pad_x, pad_y * 2.1,
        facecolor="#FFFFFF", edgecolor=C_GRID, linewidth=0.65, alpha=0.92, zorder=8
    ))
    ax.plot([sx, sx + dx_5km], [sy, sy], color=C_INK, lw=2.0, solid_capstyle="butt", zorder=9)
    ax.plot([sx, sx], [sy - pad_y * 0.25, sy + pad_y * 0.25], color=C_INK, lw=1.2, zorder=9)
    ax.plot([sx + dx_5km, sx + dx_5km], [sy - pad_y * 0.25, sy + pad_y * 0.25], color=C_INK, lw=1.2, zorder=9)
    ax.text(sx + dx_5km / 2.0, sy + pad_y * 0.35, "5 km", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_INK, zorder=9)

    # Minimal North arrow
    nx, ny = north_pos
    hlen = (ylim[1] - ylim[0]) * 0.055
    ax.annotate(
        "", xy=(nx, ny + hlen), xytext=(nx, ny),
        arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color=C_INK, lw=1.5),
        zorder=9
    )
    ax.text(nx, ny + hlen + (ylim[1] - ylim[0]) * 0.008, "N", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_INK, zorder=9)


def save_vector_and_png(fig, stem):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"{stem}.{ext}"), format=ext)
    plt.close(fig)


def load_all():
    with open(os.path.join(RES_DIR, "q1_master_results.json"), "r", encoding="utf-8") as f:
        master = json.load(f)
    with open(os.path.join(RES_DIR, "freight_paths_coords.json"), "r", encoding="utf-8") as f:
        fcoords = json.load(f)
    t1 = pd.read_csv(os.path.join(RES_DIR, "table1_calibration_validation.csv"))
    t2 = pd.read_csv(os.path.join(RES_DIR, "table2_scenarios_summary.csv"))
    t4 = pd.read_csv(os.path.join(RES_DIR, "table4_sensitivity_analysis.csv"))
    ediff = pd.read_csv(os.path.join(RES_DIR, "edge_flow_diff_P1.csv"))
    nd = pd.read_csv(os.path.join(DATA_DIR, "nodes_drive_clean.csv"))
    ed = pd.read_csv(os.path.join(DATA_DIR, "edges_drive_clean.csv"), low_memory=False)
    bs = pd.read_csv(os.path.join(DATA_DIR, "bus_stops_clean.csv"))
    return master, fcoords, t1, t2, t4, ediff, nd, ed, bs


# =============================================================================
# FIG. 1: 13-ZONE NETWORK & EQUILIBRIUM FLOW SHIFT
# =============================================================================
def plot_fig1(master, ediff, nd, ed):
    nm = nd.set_index("osmid")[["x", "y"]].to_dict("index")
    nm[-1] = {"x": -76.532, "y": 39.209}; nm[-2] = {"x": -76.632, "y": 39.202}

    keep_hw = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link", "tertiary"}
    bg = ed[(~ed["is_closed_access"]) & ed["highway_clean"].isin(keep_hw)]
    segs_bg = [[(nm[int(u)]["x"], nm[int(u)]["y"]), (nm[int(v)]["x"], nm[int(v)]["y"])] for u, v in zip(bg["u"], bg["v"])]
    hw_bg = bg[bg["highway_clean"] == "motorway"]
    segs_hw = [[(nm[int(u)]["x"], nm[int(u)]["y"]), (nm[int(v)]["x"], nm[int(v)]["y"])] for u, v in zip(hw_bg["u"], hw_bg["v"])]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.7), gridspec_kw={"wspace": 0.14})
    xlim = (-76.845, -76.430)
    ylim = (39.175, 39.475)

    # Panel (a)
    ax1.add_collection(LineCollection(segs_bg, colors="#D6DCE5", linewidths=0.42, zorder=1))
    ax1.add_collection(LineCollection(segs_hw, colors="#7E90A4", linewidths=1.35, zorder=2))

    stitches = [
        (2700205168, 49473041), (268094742, 37707505), (3219333344, 649805776), (649805924, 2723685986),
        (37850982, 1931024008), (49452282, 37355413), (4453501435, 649805776), (649805924, 49394161),
        (37558356, 49431788), (49540946, 968161630),
    ]
    ax1.add_collection(LineCollection([[(nm[u]["x"], nm[u]["y"]), (nm[v]["x"], nm[v]["y"])] for u, v in stitches], colors=C_AMBER, linewidths=2.7, zorder=4))
    ax1.add_collection(LineCollection([[(nm[11763173297]["x"], nm[11763173297]["y"]), (-76.532, 39.209)]], colors=C_COLL, linewidths=3.4, zorder=6))
    ax1.add_collection(LineCollection([[(-76.532, 39.209), (-76.632, 39.202)], [(-76.632, 39.202), (nm[37384740]["x"], nm[37384740]["y"])]], colors=C_PLUM, linewidths=2.5, linestyles="--", zorder=5))
    ax1.add_collection(LineCollection([[(-76.532, 39.209), (nm[49506791]["x"], nm[49506791]["y"])]], colors=C_BASE, linewidths=2.1, linestyles=":", zorder=5))
    cl = ed[ed["is_closed_access"] & ed["ref_clean"].fillna("").str.contains("695")]
    ax1.add_collection(LineCollection([[(nm[int(u)]["x"], nm[int(u)]["y"]), (nm[int(v)]["x"], nm[int(v)]["y"])] for u, v in zip(cl["u"], cl["v"])], colors=C_COLL, linewidths=2.6, linestyles="--", zorder=5))

    for _, zlbl, (zx, zy), is_gw, (dx, dy), ha in ZONES_META:
        if is_gw:
            ax1.scatter(zx, zy, s=72, marker="D", color=C_AMBER, edgecolor=C_EXP6, linewidth=1.1, zorder=7)
        else:
            ax1.scatter(zx, zy, s=66, marker="o", color=C_EXP6, edgecolor="#FFFFFF", linewidth=1.1, zorder=7)
        ax1.text(
            zx + dx, zy + dy, zlbl, fontsize=7.4, fontweight="bold",
            color=C_EXP6 if not is_gw else "#92400E", ha=ha, va="center",
            bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec=C_GRID, lw=0.6, alpha=0.92),
            zorder=8
        )

    ax1.scatter([-76.532, -76.632], [39.209, 39.202], s=44, marker="s", color=C_PLUM, edgecolor="#FFFFFF", lw=0.9, zorder=7)
    ax1.annotate("v_HP", (-76.532, 39.209), xytext=(-76.502, 39.188), fontsize=7.3, color=C_PLUM, fontweight="bold", ha="left",
                 arrowprops=dict(arrowstyle="->", color=C_PLUM, lw=0.9), zorder=8)
    ax1.annotate("v_I97", (-76.632, 39.202), xytext=(-76.665, 39.188), fontsize=7.3, color=C_PLUM, fontweight="bold", ha="right",
                 arrowprops=dict(arrowstyle="->", color=C_PLUM, lw=0.9), zorder=8)

    leg1 = [
        Line2D([0], [0], color="#7E90A4", lw=1.6, label="Existing Motorways"),
        Line2D([0], [0], color=C_COLL, lw=2.8, label="Key Bridge & Closed I-695 (14 edges)"),
        Line2D([0], [0], color=C_AMBER, lw=2.6, label="City–County Stitches (10 edges)"),
        Line2D([0], [0], color=C_PLUM, lw=2.3, ls="--", label="Virtual South Closure (v_HP–v_I97)"),
        Line2D([0], [0], color=C_BASE, lw=2.1, ls=":", label="MD 173 Link (35 mph, 900 veh/h)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_EXP6, markeredgecolor="#FFFFFF", ms=7, label="Internal Zones (7)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=C_AMBER, markeredgecolor=C_EXP6, ms=6.5, label="Interstate Gateways (6)"),
    ]
    style_legend(ax1, handles=leg1, loc="upper center", ncol=3, fontsize=7.2, bbox_to_anchor=(0.5, -0.115), columnspacing=1.1)
    style_map_axis(ax1, xlim, ylim, scale_pos=(-76.535, 39.442), north_pos=(-76.453, 39.433))
    ax1.set_xlabel("Longitude"); ax1.set_ylabel("Latitude")
    ax1.set_title("(a) Reconstructed 13-Zone Network", loc="left", pad=7)

    # Panel (b)
    ax2.add_collection(LineCollection(segs_bg, colors="#E3E8EE", linewidths=0.40, zorder=1))
    sig = ediff[ediff["delta_flow"].abs() > 80].copy()
    dec = sig[sig["delta_flow"] < 0]
    inc = sig[sig["delta_flow"] > 0].sort_values("delta_flow")
    if len(dec):
        ax2.add_collection(LineCollection(
            [[(r.x_u, r.y_u), (r.x_v, r.y_v)] for r in dec.itertuples()],
            colors=C_REB4, linewidths=np.clip(np.abs(dec["delta_flow"]) / 620.0, 0.9, 4.0), alpha=0.88, zorder=3
        ))
    if len(inc):
        def surge_color(dv):
            if dv > 900:
                return C_EXTRM
            elif dv > 450:
                return C_COLL
            return "#F09B48"
        cols_i = [surge_color(v) for v in inc["delta_flow"]]
        ax2.add_collection(LineCollection(
            [[(r.x_u, r.y_u), (r.x_v, r.y_v)] for r in inc.itertuples()],
            colors=cols_i, linewidths=np.clip(inc["delta_flow"] / 580.0, 0.85, 4.2), alpha=0.92, zorder=4
        ))

    kb_bi = master["scenarios"]["P1_s0_Baseline"]["Key_Bridge"]["flow_bi"]
    fmt_chg = master["sensitivity_summary"][0]["FMT_Flow_Chg_pct"]
    ht_chg  = master["sensitivity_summary"][0]["HT_Flow_Chg_pct"]
    ax2.annotate(
        f"Key Bridge Closed\n(−{kb_bi:,.0f} veh/h bi-dir)",
        (-76.526, 39.216), xytext=(-76.440, 39.190), fontsize=7.6, fontweight="bold",
        color=C_REB4, ha="right",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec=C_REB4, lw=0.8, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=C_REB4, lw=1.1), zorder=8
    )
    ax2.annotate(
        f"Harbor Tunnels\nFMT +{fmt_chg:.1f}%, HT +{ht_chg:.1f}%",
        (-76.578, 39.260), xytext=(-76.565, 39.322), fontsize=7.6, fontweight="bold",
        color=C_COLL, ha="left",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec=C_COLL, lw=0.8, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=C_COLL, lw=1.1), zorder=8
    )
    ax2.annotate(
        "South Ring / MD 173\n(Detour Spillover)",
        (-76.665, 39.233), xytext=(-76.835, 39.210), fontsize=7.5, fontweight="bold",
        color=C_EXTRM, ha="left",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec=C_EXTRM, lw=0.8, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=C_EXTRM, lw=1.1), zorder=8
    )
    ax2.annotate(
        "I-695 West Ring\n(Ring Redistribution)",
        (-76.738, 39.315), xytext=(-76.835, 39.365), fontsize=7.5, fontweight="bold",
        color="#B45309", ha="left",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec=C_AMBER, lw=0.8, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.1), zorder=8
    )

    leg2 = [
        Line2D([0], [0], color=C_REB4, lw=3.0, label="Flow Decrease (ΔV < −80 veh/h)"),
        Line2D([0], [0], color="#F09B48", lw=2.0, label="Mild Surge (+80 to +450 veh/h)"),
        Line2D([0], [0], color=C_COLL, lw=2.8, label="High Surge (+450 to +900 veh/h)"),
        Line2D([0], [0], color=C_EXTRM, lw=3.6, label="Severe Surge (> +900 veh/h)"),
    ]
    style_legend(ax2, handles=leg2, loc="upper center", ncol=2, fontsize=7.3, bbox_to_anchor=(0.5, -0.115), columnspacing=1.3)
    style_map_axis(ax2, xlim, ylim, scale_pos=(-76.535, 39.442), north_pos=(-76.453, 39.433))
    ax2.set_xlabel("Longitude"); ax2.set_ylabel("Latitude")
    ax2.set_title("(b) Equilibrium Flow Shift (ΔV = s=1 − s=0, P1)", loc="left", pad=7)

    fig.suptitle("Fig. 1 Baltimore 13-Zone Network and Collapse Flow Shift", fontsize=12.5, fontweight="bold", color=C_INK, y=0.985)
    fig.subplots_adjust(top=0.89, bottom=0.185, left=0.055, right=0.985)
    save_vector_and_png(fig, "fig1_network_and_delta_flow")


# =============================================================================
# FIG. 2: FREIGHT DETOURS & SAFETY EXPOSURE
# =============================================================================
def plot_fig2(master, fcoords, nd, ed, bs):
    nm = nd.set_index("osmid")[["x", "y"]].to_dict("index")
    bg = ed[(~ed["is_closed_access"]) & ed["highway_clean"].isin({"motorway", "motorway_link", "trunk", "primary", "secondary"})]
    segs_bg = [[(nm[int(u)]["x"], nm[int(u)]["y"]), (nm[int(v)]["x"], nm[int(v)]["y"])] for u, v in zip(bg["u"], bg["v"])]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.2), gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.18})
    xlim = (-76.780, -76.440)
    ylim = (39.180, 39.440)

    ax1.add_collection(LineCollection(segs_bg, colors="#DAE0E8", linewidths=0.45, zorder=1))
    bs_ok = bs[bs["dist_to_drive_node_m"] <= 200.0]
    ax1.scatter(bs_ok["X"], bs_ok["Y"], s=2.0, color="#94A3B8", alpha=0.32, zorder=2)

    styles = [
        ("base_12",  C_BASE,  3.2, "-",  "Baseline (Key Bridge)"),
        ("car_12",   C_AMBER, 2.7, "--", "Regular Car (Tunnels)"),
        ("unreg_12", C_PLUM,  2.9, "-.", "Unregulated (No-Tunnel)"),
        ("comp_12",  C_COLL,  3.1, "-",  "Compliant HazMat (I-695 W)"),
    ]
    for key, col, lw, ls, _ in styles:
        ax1.add_collection(LineCollection(fcoords[key], colors=col, linewidths=lw, linestyles=ls, zorder=4 if key != "comp_12" else 5))

    ax1.scatter([-76.500, -76.582], [39.255, 39.205], s=88, color=C_EXP6, edgecolor="#FFFFFF", linewidth=1.3, zorder=7)
    ax1.text(-76.493, 39.260, "Z1: Port East", fontsize=8.0, fontweight="bold", color=C_EXP6,
             bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec=C_EXP6, lw=0.75, alpha=0.94), zorder=8)
    ax1.text(-76.582, 39.190, "Z2: South / I-97", fontsize=8.0, fontweight="bold", color=C_EXP6, ha="center",
             bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec=C_EXP6, lw=0.75, alpha=0.94), zorder=8)

    lh = [Line2D([0], [0], color=col, lw=lw, ls=ls, label=lbl) for _, col, lw, ls, lbl in styles]
    lh.append(Line2D([0], [0], marker="o", color="w", markerfacecolor="#94A3B8", ms=5.0, label="City Bus Stops (n=2,632)"))
    style_legend(ax1, handles=lh, loc="upper left", fontsize=7.8, bbox_to_anchor=(0.015, 0.985))
    style_map_axis(ax1, xlim, ylim, scale_pos=(-76.525, 39.410), north_pos=(-76.458, 39.402))
    ax1.set_xlabel("Longitude"); ax1.set_ylabel("Latitude")
    ax1.set_title("(a) Z1→Z2 Detour Corridors", loc="left", pad=7)

    fr = master["freight_option_A"]
    cats = ["Baseline\n(Key Bridge)", "Regular Car\n(Tunnels)", "Unregulated\n(No-Tunnel)", "Compliant\n(I-695 West)"]
    dists = [fr["base_Z1_to_Z2"]["dist_km"], fr["normal_car_detour_Z1_to_Z2"]["dist_km"], fr["unregulated_tunnel_banned_Z1_to_Z2"]["dist_km"], fr["compliant_I695W_Z1_to_Z2"]["dist_km"]]
    times = [fr["base_Z1_to_Z2"]["time_min"], fr["normal_car_detour_Z1_to_Z2"]["time_min"], fr["unregulated_tunnel_banned_Z1_to_Z2"]["time_min"], fr["compliant_I695W_Z1_to_Z2"]["time_min"]]
    exps  = [fr["base_Z1_to_Z2"]["exposed_bus_stops"], fr["normal_car_detour_Z1_to_Z2"]["exposed_bus_stops"], fr["unregulated_tunnel_banned_Z1_to_Z2"]["exposed_bus_stops"], fr["compliant_I695W_Z1_to_Z2"]["exposed_bus_stops"]]

    x = np.arange(len(cats)); w = 0.26
    for bars in (
        ax2.bar(x - w, dists, width=w, color=C_EXP6,  edgecolor="#FFFFFF", lw=0.6, label="Distance (km)", zorder=3),
        ax2.bar(x,     times, width=w, color=C_AMBER, edgecolor="#FFFFFF", lw=0.6, label="Travel Time (min)", zorder=3),
        ax2.bar(x + w, exps,  width=w, color=C_PLUM,  edgecolor="#FFFFFF", lw=0.6, label="Exposed Bus Stops (#)", zorder=3),
    ):
        for bar in bars:
            h = bar.get_height()
            txt = f"{h:.0f}" if h >= 10 else f"{h:.1f}"
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 1.1, txt, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_INK)

    ax2.set_xticks(x); ax2.set_xticklabels(cats, fontsize=8.6)
    ax2.set_ylabel("Distance (km) / Time (min) / Bus Stops (#)")
    ax2.set_ylim(0, max(max(dists), max(times), max(exps)) * 1.24)
    style_legend(ax2, loc="upper left", fontsize=8.0)
    ax2.set_title("(b) Distance, Time, and Bus Exposure", loc="left", pad=7)

    fig.suptitle("Fig. 2 Cross-Harbor Freight Detours and Exposure", fontsize=12.5, fontweight="bold", color=C_INK, y=0.98)
    fig.subplots_adjust(top=0.87, bottom=0.11, left=0.055, right=0.985)
    save_vector_and_png(fig, "fig2_freight_detour_comparison")


# =============================================================================
# FIG. 3: CORRIDOR SATURATION & REBUILD BENEFIT
# =============================================================================
def plot_fig3(master):
    sc = master["scenarios"]
    sel = [
        ("P1_s0_Baseline",      "s=0 Baseline",         C_BASE),
        ("P1_s1_Collapsed",     "s=1 Collapsed (UE)",   C_COLL),
        ("P1_s1_PureBPR_Abl",   "s=1 Pure BPR Abl.",    C_ABL),
        ("P1_s2_Rebuild4L_g15", "s=2 Rebuild (4L, +15%)", C_REB4),
        ("P1_s2B_Exp6L_g15",    "s=2B Expand (6L, +15%)", C_EXP6),
    ]
    corridors = [
        ("Key_Bridge",    "Key Bridge\n(MD 695)"),
        ("Fort_McHenry",  "Fort McHenry\n(I-95)"),
        ("Harbor_Tunnel", "Harbor Tunnel\n(I-895)"),
        ("Hanover_St",    "Hanover St\n(MD 2)"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.7), gridspec_kw={"wspace": 0.24})

    x = np.arange(len(corridors)); w = 0.16
    for idx, (sk, slbl, col) in enumerate(sel):
        vals = [max(sc[sk][ck]["vc_dir1"], sc[sk][ck]["vc_dir2"]) for ck, _ in corridors]
        bars = ax1.bar(x + (idx - 2) * w, vals, width=w, color=col, edgecolor="#FFFFFF", lw=0.5, label=slbl, zorder=3)
        for b, v in zip(bars, vals):
            if v > 0.01:
                ax1.text(
                    b.get_x() + b.get_width() / 2.0, v + 0.018, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7.0, rotation=90, color=C_INK,
                    bbox=dict(boxstyle="square,pad=0.06", fc="#FFFFFF", ec="none", alpha=0.84), zorder=5
                )

    ax1.axhline(0.85, color=C_AMBER, ls="--", lw=1.35, zorder=2, label="Congestion Warn (V/C=0.85)")
    ax1.axhline(1.00, color=C_COLL,  ls=":",  lw=1.55, zorder=2, label="Saturation (V/C=1.00)")
    ax1.set_xticks(x); ax1.set_xticklabels([c[1] for c in corridors], fontsize=8.9)
    ax1.set_ylabel("Peak-Direction Volume-to-Capacity (V/C)")
    ax1.set_ylim(0, 1.38)
    style_legend(ax1, loc="upper left", fontsize=7.4, ncol=2, bbox_to_anchor=(0.01, 0.99))
    ax1.set_title("(a) Peak-Direction Saturation (V/C)", loc="left", pad=7)

    sc_keys = [
        ("P1_s0_Baseline",      "s=0\nBaseline",        C_BASE),
        ("P1_s1_Collapsed",     "s=1\nCollapsed",       C_COLL),
        ("P1_s1_PureBPR_Abl",   "s=1\nPure BPR",        C_ABL),
        ("P1_s1_NoReb_g15",     "s=1 (+15%)\nNo Rebuild", C_EXTRM),
        ("P1_s2_Rebuild4L_g15", "s=2 (+15%)\n4-Lane",   C_REB4),
        ("P1_s2B_Exp6L_g15",    "s=2B (+15%)\n6-Lane",  C_EXP6),
    ]
    tstts = [sc[k]["_global"]["TSTT_veh_hr"] / 1000.0 for k, _, _ in sc_keys]
    ht_q  = [max(sc[k]["Harbor_Tunnel"]["q_delay_dir1_min"], sc[k]["Harbor_Tunnel"]["q_delay_dir2_min"]) for k, _, _ in sc_keys]
    cols2 = [c for _, _, c in sc_keys]
    x2 = np.arange(len(sc_keys))
    bars2 = ax2.bar(x2, tstts, width=0.56, color=cols2, edgecolor="#FFFFFF", lw=0.6, alpha=0.94, label="System TSTT (k veh-hr/h)", zorder=3)
    for b, v in zip(bars2, tstts):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.52, f"{v:.2f}k", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_INK, zorder=5)

    ax2.set_xticks(x2); ax2.set_xticklabels([lbl for _, lbl, _ in sc_keys], fontsize=8.2)
    ax2.set_ylabel("Total System Travel Time (1,000 veh-hr/h)", color=C_INK)
    ax2.set_ylim(28, max(tstts) * 1.15)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color("#B45309")
    ax2_r.spines["right"].set_linewidth(0.85)
    ax2_r.grid(False)
    ax2_r.plot(x2, ht_q, color=C_AMBER, marker="D", ms=6.2, lw=2.1, markeredgecolor="#FFFFFF", markeredgewidth=0.7, zorder=6, label="Harbor Tunnel Queue (min)")
    for xi, qv in zip(x2, ht_q):
        if xi == 3:
            y_pos, va = qv - 0.08, "top"
        else:
            y_pos, va = qv + 0.06, "bottom"
        ax2_r.text(
            xi, y_pos, f"+{qv:.2f}m", ha="center", va=va, fontsize=7.5, fontweight="bold", color="#92400E",
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec=C_AMBER, lw=0.75, alpha=0.95), zorder=7
        )
    ax2_r.set_ylabel("Harbor Tunnel Peak Queue Delay (min)", color="#92400E")
    ax2_r.tick_params(axis="y", colors="#92400E", labelsize=8.4)
    ax2_r.set_ylim(-0.10, max(max(ht_q), 0.5) * 1.50)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    style_legend(ax2, handles=h1 + h2, loc="upper left", fontsize=7.8)
    ax2.set_title("(b) System Travel Time and Tunnel Queue", loc="left", pad=7)

    fig.suptitle("Fig. 3 Corridor Saturation and Rebuild Benefit", fontsize=12.5, fontweight="bold", color=C_INK, y=0.99)
    fig.subplots_adjust(top=0.86, bottom=0.13, left=0.055, right=0.94)
    save_vector_and_png(fig, "fig3_scenario_vc_and_delay")


# =============================================================================
# FIG. 4: STAKEHOLDER BURDEN & SAFETY IMPACT
# =============================================================================
def plot_fig4(master):
    s_p1 = master["stakeholder_kpis_P1_s1_vs_s0"]
    s_p2 = master["stakeholder_kpis_P2_s1_vs_s0"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.6), gridspec_kw={"wspace": 0.25})

    labels = [
        "City Residents\n(Port Jobs Z3↔Z1)",
        "Port Shipping &\nLocal Businesses",
        "Suburban\nCommuters",
        "Passthrough\n(Z9↔Z10)",
        "Tourists\n(Gateways↔CBD)",
    ]
    p1_pct = [
        s_p1["City_Residents"]["Z3_Z1_delta_pct"],
        s_p1["Port_Shipping_Local_Biz"]["delta_pct"],
        s_p1["Suburban_Commuters"]["delta_pct"],
        s_p1["Passthrough_Travelers"]["delta_pct"],
        s_p1["Tourists"]["delta_pct"],
    ]
    p2_pct = [
        s_p2["City_Residents"]["Z3_Z1_delta_pct"],
        s_p2["Port_Shipping_Local_Biz"]["delta_pct"],
        s_p2["Suburban_Commuters"]["delta_pct"],
        s_p2["Passthrough_Travelers"]["delta_pct"],
        s_p2["Tourists"]["delta_pct"],
    ]
    p1_min = [
        s_p1["City_Residents"]["Z3_Z1_delta_min"],
        s_p1["Port_Shipping_Local_Biz"]["delta_min"],
        s_p1["Suburban_Commuters"]["delta_min"],
        s_p1["Passthrough_Travelers"]["delta_min"],
        s_p1["Tourists"]["delta_min"],
    ]

    y = np.arange(len(labels)); h = 0.35
    b1 = ax1.barh(y - h / 2.0, p1_pct, height=h, color=C_COLL, edgecolor="#FFFFFF", lw=0.6, label="P1: Observed Peak", zorder=3)
    b2 = ax1.barh(y + h / 2.0, p2_pct, height=h, color=C_EXP6, edgecolor="#FFFFFF", lw=0.6, alpha=0.90, label="P2: Reverse Peak", zorder=3)
    xmax = max(max(p1_pct), max(p2_pct), 1.0)
    for bar, dm in zip(b1, p1_min):
        ax1.text(bar.get_width() + xmax * 0.018, bar.get_y() + bar.get_height() / 2.0, f"+{bar.get_width():.1f}% (+{dm:.1f} min)", va="center", fontsize=8.0, fontweight="bold", color=C_COLL)
    for bar in b2:
        ax1.text(bar.get_width() + xmax * 0.018, bar.get_y() + bar.get_height() / 2.0, f"+{bar.get_width():.1f}%", va="center", fontsize=7.9, color=C_EXP6)

    ax1.set_yticks(y); ax1.set_yticklabels(labels, fontsize=8.8); ax1.invert_yaxis()
    ax1.set_xlim(0, xmax * 1.40)
    ax1.set_xlabel("Average Travel Time Increase (%)")
    style_legend(ax1, loc="lower right", fontsize=8.0)
    ax1.set_title("(a) Travel Time Increase by Group", loc="left", pad=7)

    emg0 = master["emergency_access_P1"]["s0"]; emg1 = master["emergency_access_P1"]["s1"]
    bus0 = master["bus_exposure_P1"]["s0"]; bus1 = master["bus_exposure_P1"]["s1"]
    g0 = master["scenarios"]["P1_s0_Baseline"]["_global"]; g1 = master["scenarios"]["P1_s1_Collapsed"]["_global"]

    s_labels = [
        "Z1 → Trauma\n(min)",
        "Z2 → Trauma\n(min)",
        "Z3 → Trauma\n(min)",
        "Core V/C>0.85\n(km ÷ 5)",
        "Bus ≤100m\nV/C>0.85 (÷ 20)",
    ]
    v0 = [emg0["Z1"]["nearest_trauma_min"], emg0["Z2"]["nearest_trauma_min"], emg0["Z3"]["nearest_trauma_min"], g0["CityCore_Congested_km_gt085"] / 5.0, bus0["stops_within_100m_vc_gt085"] / 20.0]
    v1 = [emg1["Z1"]["nearest_trauma_min"], emg1["Z2"]["nearest_trauma_min"], emg1["Z3"]["nearest_trauma_min"], g1["CityCore_Congested_km_gt085"] / 5.0, bus1["stops_within_100m_vc_gt085"] / 20.0]
    raw0 = [f"{v0[0]:.1f}m", f"{v0[1]:.1f}m", f"{v0[2]:.1f}m", f"{g0['CityCore_Congested_km_gt085']:.1f}km", f"{bus0['stops_within_100m_vc_gt085']}"]
    raw1 = [f"{v1[0]:.1f}m", f"{v1[1]:.1f}m", f"{v1[2]:.1f}m", f"{g1['CityCore_Congested_km_gt085']:.1f}km", f"{bus1['stops_within_100m_vc_gt085']}"]

    x2 = np.arange(len(s_labels)); w2 = 0.35
    r0 = ax2.bar(x2 - w2 / 2.0, v0, width=w2, color=C_BASE, edgecolor="#FFFFFF", lw=0.6, label="s=0 Baseline", zorder=3)
    r1 = ax2.bar(x2 + w2 / 2.0, v1, width=w2, color=C_COLL, edgecolor="#FFFFFF", lw=0.6, label="s=1 Collapsed", zorder=3)
    for bar, txt in zip(r0, raw0):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.45, txt, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1C6E63")
    for bar, txt in zip(r1, raw1):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.45, txt, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_COLL)

    ax2.set_xticks(x2); ax2.set_xticklabels(s_labels, fontsize=8.3)
    ax2.set_ylabel("Scaled Value (True Units Above Bars)")
    ax2.set_ylim(0, max(max(v0), max(v1)) * 1.24)
    style_legend(ax2, loc="upper right", fontsize=8.0)
    ax2.set_title("(b) Trauma Access and Core Spillover", loc="left", pad=7)

    fig.suptitle("Fig. 4 Stakeholder Burden and Safety Impact", fontsize=12.5, fontweight="bold", color=C_INK, y=0.99)
    fig.subplots_adjust(top=0.86, bottom=0.13, left=0.10, right=0.985)
    save_vector_and_png(fig, "fig4_stakeholder_and_safety")


# =============================================================================
# FIG. 5: MODEL VALIDATION & 7-FACTOR SENSITIVITY
# =============================================================================
def plot_fig5(master, t1, t4):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.9), gridspec_kw={"width_ratios": [1.02, 1.26], "wspace": 0.34})

    cal_c = t1[(t1["Group"] == "cal") & (t1["C_or_F"] == "C")]
    cal_f = t1[(t1["Group"] == "cal") & (t1["C_or_F"] == "F")]
    val_c = t1[(t1["Group"] == "val") & (t1["C_or_F"] == "C")]
    val_f = t1[(t1["Group"] == "val") & (t1["C_or_F"] == "F")]

    lim = max(t1["Obs_Bi"].max(), t1["Mod_Bi"].max()) * 1.12
    xs = np.linspace(0, lim, 100)
    ax1.fill_between(xs, xs * 0.90, xs * 1.10, color="#CBD5E1", alpha=0.32, zorder=1, label="±10% Band")
    ax1.plot(xs, xs, color=C_INK, lw=1.25, zorder=2, label="Perfect Fit (y = x)")

    ax1.scatter(cal_c["Obs_Bi"], cal_c["Mod_Bi"], s=68, marker="o", color=C_EXP6,  edgecolor="#FFFFFF", lw=0.9, zorder=4, label="Cal — Counted C (n=8)")
    ax1.scatter(cal_f["Obs_Bi"], cal_f["Mod_Bi"], s=74, marker="s", color=C_BASE,  edgecolor="#FFFFFF", lw=0.9, zorder=4, label="Cal — Harbor F (n=4)")
    ax1.scatter(val_c["Obs_Bi"], val_c["Mod_Bi"], s=82, marker="^", color=C_COLL,  edgecolor="#FFFFFF", lw=0.9, zorder=5, label="Val — Counted C (n=2)")
    ax1.scatter(val_f["Obs_Bi"], val_f["Mod_Bi"], s=80, marker="D", color=C_AMBER, edgecolor="#FFFFFF", lw=0.9, zorder=5, label="Val — Factored F (n=3)")

    offs = {
        "T0006":   (10, -14),
        "T0007":   (-42, 22),
        "T0004":   (10, -12),
        "B240006": (10, -11),
        "P0078":   (10, -11),
        "P0076":   (10, -12),
        "B1103":   (14, -18),
        "P0032":   (-44, 6),
        "BC044":   (8, 3),
        "B240123": (8, -11),
        "B240124": (-54, 14),
    }
    leader_ids = {"T0007", "B1103", "B240124"}
    for r in t1.itertuples():
        if r.Station_ID in offs:
            ap = dict(arrowstyle="-", color="#64748B", lw=0.65) if r.Station_ID in leader_ids else None
            ax1.annotate(
                r.Station_ID, (r.Obs_Bi, r.Mod_Bi),
                xytext=offs[r.Station_ID], textcoords="offset points",
                fontsize=7.3, fontweight="bold" if r.Group == "val" else "normal",
                color=C_INK, arrowprops=ap, zorder=6
            )

    ns = master["network_stats"]
    kpi_txt = (
        f"Harbor 4 MAPE      = {ns['cal_harbor4_mape_pct']:.2f}%\n"
        f"Cal MAPE (n=12)    = {ns['cal_mape_pct']:.2f}%\n"
        f"Val MAPE (n=5)     = {ns['val_mape_pct']:.1f}%\n"
        f"Mainline Val (n=4) = {ns['val_mainline4_mape_pct']:.1f}%"
    )
    ax1.text(
        0.03, 0.97, kpi_txt, transform=ax1.transAxes,
        fontsize=7.7, fontweight="bold", va="top", color=C_INK,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFFFFF", ec=C_EXP6, lw=0.85, alpha=0.95), zorder=7
    )
    ax1.set_xlim(0, lim); ax1.set_ylim(0, lim)
    ax1.set_xlabel("Observed Peak Bidirectional Flow (AADT×K, veh/h)")
    ax1.set_ylabel("Modeled Equilibrium Flow (veh/h)")
    style_legend(ax1, loc="lower right", fontsize=7.3)
    ax1.set_title("(a) Station Fit (12 Cal + 5 Held-Out Val)", loc="left", pad=7)

    # Panel (b): Tornado
    base_dt = float(t4.loc[0, "Z1_Z2_Delta_Min"])
    sub = t4.iloc[1:].copy()
    sub["diff"] = sub["Z1_Z2_Delta_Min"] - base_dt
    sub = sub.sort_values("Z1_Z2_Delta_Min")
    y2 = np.arange(len(sub))
    ax2.barh(
        y2, sub["diff"], left=base_dt, height=0.62,
        color=[C_COLL if v > base_dt else C_BASE for v in sub["Z1_Z2_Delta_Min"]],
        edgecolor="#FFFFFF", lw=0.5, alpha=0.92, zorder=3
    )
    ax2.axvline(base_dt, color=C_EXP6, lw=1.75, ls="--", zorder=4, label=f"v5.2 Baseline (+{base_dt:.2f} min)")
    span = max(abs(sub["diff"].max()), abs(sub["diff"].min()), 1.8)
    for idx, r in enumerate(sub.itertuples()):
        val = r.Z1_Z2_Delta_Min
        off = span * 0.038 if val >= base_dt else -span * 0.038
        ax2.text(
            val + off, idx, f"+{val:.1f}m (FMT {r.FMT_Flow_Chg_pct:+.1f}%)",
            va="center", ha=("left" if val >= base_dt else "right"),
            fontsize=7.6, fontweight="bold", color=C_INK
        )
    ax2.set_yticks(y2); ax2.set_yticklabels(sub["Case"], fontsize=8.1)
    ax2.set_xlim(min(sub["Z1_Z2_Delta_Min"].min(), base_dt) - span * 0.72, max(sub["Z1_Z2_Delta_Min"].max(), base_dt) + span * 0.80)
    ax2.set_xlabel("Cross-Harbor Detour Delay Δt (Z1↔Z2, min)")
    style_legend(ax2, loc="lower right", fontsize=8.0)
    ax2.set_title(f"(b) 7-Factor Sensitivity (+{sub['Z1_Z2_Delta_Min'].min():.1f} to +{sub['Z1_Z2_Delta_Min'].max():.1f} min)", loc="left", pad=7)

    fig.suptitle("Fig. 5 Model Validation and Sensitivity Analysis", fontsize=12.5, fontweight="bold", color=C_INK, y=0.99)
    fig.subplots_adjust(top=0.86, bottom=0.12, left=0.055, right=0.985)
    save_vector_and_png(fig, "fig5_sensitivity_tornado")


def main():
    master, fcoords, t1, t2, t4, ediff, nd, ed, bs = load_all()
    for fn, args in [
        (plot_fig1, (master, ediff, nd, ed)),
        (plot_fig2, (master, fcoords, nd, ed, bs)),
        (plot_fig3, (master,)),
        (plot_fig4, (master,)),
        (plot_fig5, (master, t1, t4)),
    ]:
        fn(*args)
    print("All 5 unified O-award v5.2 vector figures (.svg + .pdf + .png) saved to:", FIG_DIR)


if __name__ == "__main__":
    main()
