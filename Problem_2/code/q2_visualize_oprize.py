# -*- coding: utf-8 -*-
"""
2025 ICM Problem D — Question 2 O-Prize / Nature-Style Vector Figures (v2.1)
=============================================================================
Project I: South Baltimore - Hanover - Downtown Bus Priority & 500 m Safe Pedestrian Corridor.
Matches Problem 1 O-Prize styling verbatim:
  - Pure Matplotlib + NumPy + Pandas (zero external geo dependencies)
  - Baltimore vector water polygons, Okabe-Ito / Paul Tol palette, Crameri roma_r & diverging DV
  - Editable vector SVG (svg.fonttype='none'), TrueType 42 PDF, and 300-DPI PNG
  - 100% dynamic data binding from Problem_2/results/ + cleaned_data/
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------------
# Portable Paths
# ---------------------------------------------------------------------------
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROB_DIR = os.path.dirname(CODE_DIR)
ROOT_DIR = os.path.dirname(PROB_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "cleaned_data")
RES_DIR  = os.path.join(PROB_DIR, "results")
OUT_DIR  = os.path.join(PROB_DIR, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Shared Nature / Science / ICM O-Prize Styling (Synced with Problem 1)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.titlepad": 6,
    "axes.labelsize": 8.0,
    "axes.labelweight": "normal",
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.9,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#334155",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "axes.grid": True,
    "grid.color": "#CBD5E1",
    "grid.alpha": 0.45,
    "grid.linewidth": 0.5,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

DV_HEX = [
    "#0B3C78", "#2166AC", "#4E92C4", "#9DC4E0", "#ECEFF2",
    "#F5B895", "#E46E42", "#C62828", "#6D0A1A",
]
ROMA_R_HEX = [
    "#033198", "#1E5FAC", "#2D88BE", "#4DB3CF", "#89DAD7",
    "#C0EAC3", "#D2D484", "#C1A343", "#AC7726", "#984E14", "#7E1700",
]
CMAP_DV = LinearSegmentedColormap.from_list("dv_oprize", DV_HEX, N=256)
CMAP_ROMA_R = LinearSegmentedColormap.from_list("crameri_roma_r", ROMA_R_HEX, N=256)

# Unified Okabe-Ito / Paul Tol Semantic Palette
COL_S0     = "#4477AA"   # S0 Baseline (collapsed road)
COL_W1     = "#E69F00"   # W1 Walk + Shelter
COL_B1     = "#0072B2"   # B1 Bus Priority
COL_S3     = "#009E73"   # S3 W1+B1 (Recommended Project I)
COL_S4     = "#AA3377"   # S4 W1+B1+B2 Express
COL_B1B2   = "#D55E00"   # B1-b2 Hard lane drop comparator
COL_RED    = "#C62828"   # Threshold / penalty
COL_NAVY   = "#1B365D"
COL_SLATE  = "#64748B"
COL_WATER  = "#CFE4F3"
COL_SHORE  = "#89B0CE"
COL_LAND   = "#F6F7F9"

# Component colors (walk / wait / in-vehicle / transfer)
COMP_COLS = {
    "walk": "#E69F00",
    "wait": "#56B4E9",
    "in_veh": "#0072B2",
    "transfer": "#CC79A7",
}

LAT_REF = 39.29
ASPECT_GEO = 1.0 / np.cos(np.deg2rad(LAT_REF))
KM_PER_DEG_LON = 111.320 * np.cos(np.deg2rad(LAT_REF))

WATER_POLYGONS = [
    [
        (-76.615, 39.287), (-76.605, 39.286), (-76.597, 39.282), (-76.584, 39.280),
        (-76.572, 39.278), (-76.573, 39.271), (-76.564, 39.264), (-76.554, 39.259),
        (-76.544, 39.251), (-76.528, 39.243), (-76.522, 39.234), (-76.520, 39.226),
        (-76.512, 39.222), (-76.504, 39.216), (-76.496, 39.212), (-76.485, 39.205),
        (-76.472, 39.198), (-76.462, 39.196), (-76.448, 39.203), (-76.430, 39.208),
        (-76.430, 39.170), (-76.535, 39.170), (-76.544, 39.190), (-76.552, 39.204),
        (-76.561, 39.212), (-76.568, 39.216), (-76.578, 39.221), (-76.584, 39.229),
        (-76.586, 39.239), (-76.580, 39.247), (-76.577, 39.255), (-76.580, 39.263),
        (-76.590, 39.268), (-76.601, 39.274), (-76.614, 39.278), (-76.618, 39.282),
    ],
    [
        (-76.590, 39.268), (-76.598, 39.261), (-76.607, 39.258), (-76.620, 39.256),
        (-76.630, 39.259), (-76.629, 39.265), (-76.618, 39.268), (-76.607, 39.268),
        (-76.596, 39.273),
    ],
    [
        (-76.568, 39.216), (-76.576, 39.214), (-76.588, 39.215), (-76.594, 39.212),
        (-76.595, 39.204), (-76.587, 39.202), (-76.576, 39.204), (-76.566, 39.208),
    ],
    [
        (-76.508, 39.225), (-76.502, 39.236), (-76.495, 39.246), (-76.489, 39.251),
        (-76.486, 39.248), (-76.491, 39.236), (-76.496, 39.223), (-76.501, 39.216),
    ],
]


def draw_water_basemap(ax, zorder=0):
    ax.set_facecolor(COL_LAND)
    for poly in WATER_POLYGONS:
        ax.add_patch(mpatches.Polygon(
            poly, closed=True, facecolor=COL_WATER, edgecolor=COL_SHORE,
            linewidth=0.55, zorder=zorder, alpha=0.92
        ))


def add_scalebar_and_north(ax, x0, y0, km=2.0, loc_north=(0.06, 0.16), bar_lw=2.0, fs=6.6):
    deg = km / KM_PER_DEG_LON
    h_pad = deg * 0.12
    # compute y-height from axes extent
    y0_ax, y1_ax = ax.get_ylim()
    dy = (y1_ax - y0_ax) * 0.032
    ax.add_patch(mpatches.Rectangle(
        (x0 - h_pad, y0 - dy * 0.55), deg + 2 * h_pad, dy * 2.15,
        facecolor="white", edgecolor="#CBD5E1", linewidth=0.5, alpha=0.92, zorder=15
    ))
    ax.plot([x0, x0 + deg / 2], [y0, y0], color="#1E293B", lw=bar_lw, solid_capstyle="butt", zorder=16)
    ax.plot([x0 + deg / 2, x0 + deg], [y0, y0], color="#64748B", lw=bar_lw, solid_capstyle="butt", zorder=16)
    ax.text(x0 + deg / 2, y0 + dy * 0.35, f"{km:.1f} km" if km < 1 else f"{km:.0f} km",
            ha="center", va="bottom", fontsize=fs, fontweight="bold", color="#1E293B", zorder=16)
    nx, ny = loc_north
    ax.annotate("N", xy=(nx, ny + 0.055), xytext=(nx, ny - 0.025),
                xycoords="axes fraction", textcoords="axes fraction",
                ha="center", va="center", fontsize=7.4, fontweight="bold", color="#1E293B",
                arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#1E293B", mutation_scale=10),
                zorder=16)


def halo(lw=2.2, col="white"):
    return [pe.withStroke(linewidth=lw, foreground=col)]


def panel_tag(ax, letter, title, x=0.0, y=1.02):
    ax.text(x, y, f"{letter}  ", transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", color="#0F172A", va="bottom", ha="left")
    ax.set_title(f"    {title}", loc="left", fontsize=9.0, fontweight="bold", color="#0F172A", pad=6)


def save_all(fig, stem):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{stem}.{ext}"), format=ext)
    plt.close(fig)
    print(f"Saved {stem}.{{svg,pdf,png}}")


def load_all():
    with open(os.path.join(RES_DIR, "q2_master_results.json"), "r", encoding="utf-8") as f:
        master = json.load(f)
    with open(os.path.join(RES_DIR, "edge_vc_diff_bridge.json"), "r", encoding="utf-8") as f:
        evc = json.load(f)
    with open(os.path.join(RES_DIR, "w1_walk_edges_coords.json"), "r", encoding="utf-8") as f:
        w1_coords = json.load(f)
    b1_df = pd.read_csv(os.path.join(RES_DIR, "b1_corridor_edges.csv"))
    t1 = pd.read_csv(os.path.join(RES_DIR, "table1_corridor_ablation.csv"))
    t2 = pd.read_csv(os.path.join(RES_DIR, "table2_bridge_bfw_feedback.csv"))
    t3 = pd.read_csv(os.path.join(RES_DIR, "table3_stakeholders_night.csv"))
    t4 = pd.read_csv(os.path.join(RES_DIR, "table4_equity_sensitivity.csv"))
    acc = pd.read_csv(os.path.join(RES_DIR, "lorenz_accessibility_2649.csv"))

    nd = pd.read_csv(os.path.join(DATA_DIR, "nodes_drive_clean.csv"), usecols=["osmid", "x", "y"])
    ed = pd.read_csv(os.path.join(DATA_DIR, "edges_drive_clean.csv"),
                     usecols=["u", "v", "highway_clean", "is_closed_access", "lanes_dir"], low_memory=False)
    bs = pd.read_csv(os.path.join(DATA_DIR, "bus_stops_clean.csv"),
                     usecols=["stop_id", "X", "Y", "County", "Rider_Tota", "Has_Shelter"])
    return master, evc, w1_coords, b1_df, t1, t2, t3, t4, acc, nd, ed, bs


# ===========================================================================
# FIGURE 1: Corridor Engineering Blueprint & Hanover Bridge Zoom
# ===========================================================================
def make_fig1(master, w1_coords, b1_df, nd, ed, bs):
    fig = plt.figure(figsize=(11.4, 5.1))
    gs = GridSpec(1, 2, width_ratios=[1.65, 1.0], wspace=0.14)
    ax = fig.add_subplot(gs[0, 0])
    axz = fig.add_subplot(gs[0, 1])

    nd_xy = nd.set_index("osmid")[["x", "y"]]
    draw_water_basemap(ax)

    # Background city arterial network
    art_hw = {"motorway", "trunk", "primary", "secondary", "tertiary"}
    ed_bg = ed[(~ed["is_closed_access"]) & (ed["highway_clean"].isin(art_hw))].copy()
    ux = nd_xy.loc[ed_bg["u"].to_numpy(), "x"].to_numpy()
    uy = nd_xy.loc[ed_bg["u"].to_numpy(), "y"].to_numpy()
    vx = nd_xy.loc[ed_bg["v"].to_numpy(), "x"].to_numpy()
    vy = nd_xy.loc[ed_bg["v"].to_numpy(), "y"].to_numpy()
    segs_bg = np.stack([np.column_stack([ux, uy]), np.column_stack([vx, vy])], axis=1)
    ax.add_collection(LineCollection(segs_bg, colors="#CBD5E1", linewidths=0.45, alpha=0.72, zorder=1))

    # W1 500 m arterial sidewalk upgrade pool
    w1_segs = [[(c[0], c[1]), (c[2], c[3])] for c in w1_coords]
    ax.add_collection(LineCollection(w1_segs, colors=COL_W1, linewidths=0.95, alpha=0.55, zorder=2))

    # B1 corridor edges from Module 1 reconstruction
    b1_ded = b1_df[b1_df["treatment_b1b1"] == "DedLane_TSP"]
    b1_tsp = b1_df[b1_df["treatment_b1b1"] == "TSP_only"]
    b1_br  = b1_df[b1_df["segment"] == "B1-b_bridge"]
    b1_ap  = b1_df[b1_df["segment"] == "B1-b_approach"]

    def df_segs(sub):
        if len(sub) == 0:
            return []
        x1 = nd_xy.loc[sub["u"].to_numpy(), "x"].to_numpy()
        y1 = nd_xy.loc[sub["u"].to_numpy(), "y"].to_numpy()
        x2 = nd_xy.loc[sub["v"].to_numpy(), "x"].to_numpy()
        y2 = nd_xy.loc[sub["v"].to_numpy(), "y"].to_numpy()
        return np.stack([np.column_stack([x1, y1]), np.column_stack([x2, y2])], axis=1)

    ax.add_collection(LineCollection(df_segs(b1_ded), colors=COL_B1, linewidths=2.2, alpha=0.92, zorder=5))
    ax.add_collection(LineCollection(df_segs(b1_tsp), colors="#56B4E9", linewidths=1.5, linestyle="--", alpha=0.95, zorder=5))
    ax.add_collection(LineCollection(df_segs(b1_br),  colors=COL_RED, linewidths=3.1, zorder=6))
    ax.add_collection(LineCollection(df_segs(b1_ap),  colors=COL_S3, linewidths=3.1, zorder=6))

    # B2 Express corridor dashed arc (S4 extension)
    b2_pts = master["meta"]["b2_stops_info"]
    bx = [p["X"] for p in b2_pts]
    by = [p["Y"] for p in b2_pts]
    ax.plot(bx, by, color=COL_S4, lw=1.6, ls=":", marker="o", ms=3.5, zorder=7, alpha=0.9)

    # Geographic Boxes: South Baltimore City, Dundalk/East Port, and Q3 West Baltimore US-40
    ax.add_patch(mpatches.Rectangle(
        (-76.630, 39.205), 0.060, 39.256 - 39.205,
        fill=False, edgecolor=COL_NAVY, lw=1.1, ls="--", zorder=4
    ))
    ax.text(-76.628, 39.208, "South Balt. Box\n(126 city stops, 11.1% shelter)",
            fontsize=6.3, color=COL_NAVY, fontweight="bold", path_effects=halo(2.0), zorder=10)

    ax.add_patch(mpatches.Rectangle(
        (-76.548, 39.225), 0.055, 39.285 - 39.225,
        fill=True, facecolor="#E9D5FF", alpha=0.22, edgecolor=COL_S4, lw=1.1, ls="--", zorder=4
    ))
    ax.text(-76.545, 39.277, "Dundalk / Port East\n(31 stops; 0 direct)",
            fontsize=6.3, color=COL_S4, fontweight="bold", va="top", path_effects=halo(2.0), zorder=10)

    # Q3 US-40 Non-overlap Zone
    ax.add_patch(mpatches.Rectangle(
        (-76.680, 39.287), 0.050, 0.018,
        fill=True, facecolor="#CBD5E1", alpha=0.38, edgecolor="#475569", lw=0.9, ls="-.", zorder=4
    ))
    ax.text(-76.655, 39.296, "Q3: US-40\n(Excluded)", fontsize=6.0, ha="center", va="center",
            color="#334155", fontweight="bold", path_effects=halo(1.8), zorder=10)

    # W1 upgraded shelters (73 stops)
    sb_all = bs[(bs["County"] == "Baltimore City") & (bs["Y"] < 39.256)]
    sh_old = sb_all[sb_all["Has_Shelter"] == 1]
    ax.scatter(sh_old["X"], sh_old["Y"], s=14, c="#0F172A", marker="s", zorder=8, alpha=0.75)

    acc_df = pd.read_csv(os.path.join(RES_DIR, "lorenz_accessibility_2649.csv"))
    w1_sh = acc_df[acc_df["W1_Shelter"] == True]
    ax.scatter(w1_sh["X"], w1_sh["Y"], s=20, c=COL_W1, edgecolors="#7C2D12", linewidths=0.5, marker="^", zorder=9)

    # Transfer hub & key anchors
    top_hub = master["s0_sb_ep_transfer_diag"]["top_transfer_hubs"][0]
    ax.scatter([top_hub["X"]], [top_hub["Y"]], s=85, c=COL_S4, edgecolors="white", linewidths=1.2, marker="*", zorder=12)
    ax.annotate(f"Top S0 transfer ({top_hub['share_pct']:.1f}%)\nCharles & Pratt",
                xy=(top_hub["X"], top_hub["Y"]), xytext=(-76.592, 39.307),
                fontsize=6.2, fontweight="bold", color=COL_S4, path_effects=halo(2.0),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=COL_S4), zorder=12)

    # M&T Bank Stadium, JHH, UMMC
    for label, nid, off in [
        ("JHH (Z6)", 49464574, (0.006, -0.005)),
        ("UMMC (Z4)", 1234772876, (-0.027, -0.004)),
        ("M&T Stadium", 49401512, (-0.050, -0.004)),
    ]:
        lx, ly = float(nd_xy.at[nid, "x"]), float(nd_xy.at[nid, "y"])
        ax.scatter([lx], [ly], s=38, c=COL_NAVY, edgecolors="white", linewidths=0.8, marker="D", zorder=11)
        ax.text(lx + off[0], ly + off[1], label, fontsize=6.0, fontweight="bold", color=COL_NAVY,
                path_effects=halo(2.0), zorder=11)

    ax.set_xlim(-76.685, -76.495)
    ax.set_ylim(39.198, 39.322)
    ax.set_aspect(ASPECT_GEO)
    ax.set_xlabel("Longitude (°W)")
    ax.set_ylabel("Latitude (°N)")
    ax.grid(False)
    add_scalebar_and_north(ax, -76.676, 39.208, km=2.0, loc_north=(0.06, 0.16))
    panel_tag(ax, "a", "Project I Corridor Blueprint (Zero Overlap with Q3 US-40)")

    # Zoom box rectangle on panel a
    zx0, zx1, zy0, zy1 = -76.625, -76.605, 39.247, 39.266
    ax.add_patch(mpatches.Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0,
                                    fill=False, edgecolor="#0F172A", lw=1.0, zorder=11))

    # Unified Legend below panel a
    handles = [
        Line2D([0], [0], color=COL_B1, lw=2.3, label=f"B1 Dedicated + TSP (ℓ_e ≥ 2)"),
        Line2D([0], [0], color="#56B4E9", lw=1.6, ls="--", label="B1 TSP-Only (ℓ_e < 2)"),
        Line2D([0], [0], color=COL_RED, lw=2.8, label="Hanover Br. (694 m, cap 2,200)"),
        Line2D([0], [0], color=COL_S3, lw=2.8, label="S. Approach QJ (236 m, ℓ_e = 3→2)"),
        Line2D([0], [0], color=COL_W1, lw=1.6, label=f"W1 500 m Arterial Walk ({master['meta']['w1_cl_km']:.1f} cl-km)"),
        Line2D([0], [0], color=COL_S4, lw=1.6, ls=":", marker="o", ms=3.5, label="B2 Express (S4 ext., 35.1 km)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=COL_W1, markeredgecolor="#7C2D12", ms=6.5, label=f"W1 New Shelter (n={master['meta']['w1_shelters_added']})"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.14),
              ncol=3, frameon=True, edgecolor="#CBD5E1", facecolor="white", fontsize=6.4)

    # Panel b: Hanover Street Bridge Engineering Zoom
    draw_water_basemap(axz)
    ed_z = ed[(~ed["is_closed_access"])].copy()
    zux = nd_xy.loc[ed_z["u"].to_numpy(), "x"].to_numpy()
    zuy = nd_xy.loc[ed_z["u"].to_numpy(), "y"].to_numpy()
    zvx = nd_xy.loc[ed_z["v"].to_numpy(), "x"].to_numpy()
    zvy = nd_xy.loc[ed_z["v"].to_numpy(), "y"].to_numpy()
    zm = (np.maximum(zux, zvx) >= zx0) & (np.minimum(zux, zvx) <= zx1) & (np.maximum(zuy, zvy) >= zy0) & (np.minimum(zuy, zvy) <= zy1)
    segs_z = np.stack([np.column_stack([zux[zm], zuy[zm]]), np.column_stack([zvx[zm], zvy[zm]])], axis=1)
    axz.add_collection(LineCollection(segs_z, colors="#CBD5E1", linewidths=0.75, zorder=1))

    axz.add_collection(LineCollection(df_segs(b1_ded), colors=COL_B1, linewidths=3.2, alpha=0.85, zorder=4))
    axz.add_collection(LineCollection(df_segs(b1_ap),  colors=COL_S3, linewidths=4.6, zorder=6))
    axz.add_collection(LineCollection(df_segs(b1_br),  colors=COL_RED, linewidths=4.6, zorder=6))

    # Highlight key bridge nodes
    n_s, n_n, n_ap = 49438222, 1921377315, 49399033
    for nid, lbl, off, col in [
        (n_n,  "North End\n41 m short link (ℓ=2.5)", (0.0012, 0.0005), "#0F172A"),
        (n_s,  "South End (49438222)\nCap=2,200 (Q1 HAN)", (0.0013, -0.0004), COL_RED),
        (n_ap, "S. Approach (236 m)\nℓ=3→2 (cap 3,300→2,200)", (0.0012, -0.0012), COL_S3),
    ]:
        px, py = float(nd_xy.at[nid, "x"]), float(nd_xy.at[nid, "y"])
        axz.scatter([px], [py], s=48, c=col, edgecolors="white", linewidths=1.0, zorder=9)
        axz.text(px + off[0], py + off[1], lbl, fontsize=6.4, fontweight="bold", color=col,
                 path_effects=halo(2.2), zorder=10, va="center")

    # Side-by-side policy badge inside zoom panel
    badge_txt = (
        "Controlled 2×2 Bridge Comparison\n"
        "• B1-b(1) (Selected): Bridge 2,200 + QJ\n"
        "   NB/SB cap=2,200 | Appr=2,200\n"
        "• B1-b(2) (Comparator): Hard lane drop\n"
        "   Bridge cap=1,320 (ℓ=2.5→1.5)"
    )
    axz.text(0.03, 0.96, badge_txt, transform=axz.transAxes, va="top", ha="left",
             fontsize=6.3, color="#0F172A",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#94A3B8", alpha=0.94, lw=0.7),
             zorder=12)

    axz.text(-76.621, 39.2605, "Middle Branch\n(Patapsco River)", fontsize=6.8,
             fontstyle="italic", color="#2B6CB0", ha="center", zorder=3)

    axz.set_xlim(zx0, zx1)
    axz.set_ylim(zy0, zy1)
    axz.set_xticks([-76.624, -76.618, -76.612, -76.606])
    axz.set_xticklabels(["-76.624", "-76.618", "-76.612", "-76.606"], fontsize=6.8)
    axz.set_aspect(ASPECT_GEO)
    axz.set_xlabel("Longitude (°W)")
    axz.grid(False)
    add_scalebar_and_north(axz, -76.624, 39.2483, km=0.4, loc_north=(0.90, 0.12))
    panel_tag(axz, "b", "Hanover Bridge Bottleneck Zoom")

    save_all(fig, "fig1_corridor_blueprint")


# ===========================================================================
# FIGURE 2: S0-S4 Ablation Decomposition & Stakeholder / Night Dumbbells
# ===========================================================================
def make_fig2(master, t1, t3):
    fig = plt.figure(figsize=(11.6, 4.9))
    gs = GridSpec(1, 2, width_ratios=[1.18, 1.05], wspace=0.30)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # Panel a: Stacked Generalized Travel Time Decomposition (S0..S4) for 3 destinations
    sc_keys = ["S0_Baseline", "S1_W1_Only", "S2_B1_Only", "S3_W1_B1", "S4_W1_B1_B2"]
    sc_lbls = ["S0", "S1\nW1", "S2\nB1", "S3\nW1+B1", "S4\n+B2"]
    dests = [("decomp_cbd", "SB → CBD"), ("decomp_hosp", "SB → Hosp."), ("decomp_ep", "SB → East Port")]
    x_pos = []
    x_lbls = []
    bar_w = 0.66
    group_centers = []
    cur_x = 0.0
    for dkey, dlbl in dests:
        start_x = cur_x
        for si, sc in enumerate(sc_keys):
            dec = master["ablation_dq0"][sc][dkey]
            bottom = 0.0
            for ckey in ("walk", "wait", "in_veh", "transfer"):
                val = float(dec[ckey])
                ax1.bar(cur_x, val, width=bar_w, bottom=bottom, color=COMP_COLS[ckey],
                        edgecolor="white", linewidth=0.4, zorder=3)
                bottom += val
            if si in (0, 3, 4):
                ax1.text(cur_x, bottom + 1.1, f"{bottom:.1f}", ha="center", va="bottom",
                         fontsize=5.9, fontweight="bold", color="#0F172A")
            x_pos.append(cur_x)
            x_lbls.append(sc_lbls[si])
            cur_x += 1.05
        group_centers.append((0.5 * (start_x + cur_x - 1.05), dlbl))
        cur_x += 0.95

    # Group separator lines & headers
    for gc, dlbl in group_centers:
        ax1.text(gc, 79.0, dlbl, ha="center", va="bottom", fontsize=7.6,
                 fontweight="bold", color=COL_NAVY)
    ax1.axvline(5.15, color="#94A3B8", lw=0.7, ls=":")
    ax1.axvline(11.35, color="#94A3B8", lw=0.7, ls=":")

    # Delta annotation for S4 vs S0 on East Port
    ep0 = master["ablation_dq0"]["S0_Baseline"]["decomp_ep"]["total"]
    ep4 = master["ablation_dq0"]["S4_W1_B1_B2"]["decomp_ep"]["total"]
    ax1.annotate(f"−{ep0-ep4:.1f} min\n({100*(ep4-ep0)/ep0:.0f}%)",
                 xy=(x_pos[-1], ep4 + 5.5), xytext=(x_pos[-1] - 0.5, 71.0),
                 ha="center", fontsize=6.2, fontweight="bold", color=COL_S4,
                 arrowprops=dict(arrowstyle="->", lw=0.8, color=COL_S4))

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_lbls, fontsize=5.6)
    ax1.set_ylim(0, 86)
    ax1.set_ylabel("Generalized Travel Time (min)")
    comp_handles = [
        mpatches.Patch(color=COMP_COLS["walk"], label="Walk + Stress"),
        mpatches.Patch(color=COMP_COLS["wait"], label="Wait + Shelter"),
        mpatches.Patch(color=COMP_COLS["in_veh"], label="In-Vehicle"),
        mpatches.Patch(color=COMP_COLS["transfer"], label="Transfer Penalty"),
    ]
    ax1.legend(handles=comp_handles, loc="upper center", bbox_to_anchor=(0.5, -0.14),
               ncol=4, frameon=True, edgecolor="#CBD5E1", facecolor="white", fontsize=6.3)
    panel_tag(ax1, "a", "S0–S4 Travel Time Decomposition (Δq = 0)")

    # Panel b: Stakeholder % Change Dumbbell Chart (S3 & S4 vs S0) + Night Stress Test
    short_names = [
        "SB Transit Riders\n(126 stops, all dest.)",
        "Pedestrians (W1)\n(walk+stress to CBD)",
        "Hospital Workers\n(SB → JHH / UMMC)",
        "Port Commuters\n(SB → East Port)",
        "Auto & Freight\n(road TSTT, veh-hr)",
        "Night Stadium*\n(M&T → Brooklyn)",
    ]
    y_pos = np.arange(len(short_names))[::-1]
    d3_pct = t3["Delta_S3_Pct"].to_numpy(float)
    d4_pct = np.array([
        100.0 * (row.S4_Min - row.S0_Min) / row.S0_Min for row in t3.itertuples()
    ])

    ax2.axvline(0.0, color="#334155", lw=0.9, ls="-", zorder=2)
    for i, yp in enumerate(y_pos):
        ax2.plot([0, d3_pct[i]], [yp + 0.12, yp + 0.12], color=COL_S3, lw=2.0, alpha=0.85, zorder=3)
        ax2.plot([0, d4_pct[i]], [yp - 0.12, yp - 0.12], color=COL_S4, lw=1.6, ls="--", alpha=0.8, zorder=3)
        ax2.scatter([d3_pct[i]], [yp + 0.12], s=48, color=COL_S3, edgecolors="white", lw=0.7, zorder=4)
        ax2.scatter([d4_pct[i]], [yp - 0.12], s=40, color=COL_S4, edgecolors="white", lw=0.7, marker="D", zorder=4)
        # Value labels placed cleanly outside endpoints
        ha3 = "right" if d3_pct[i] < 0 else "left"
        dx3 = -0.9 if d3_pct[i] < 0 else 0.9
        ax2.text(d3_pct[i] + dx3, yp + 0.13, f"{d3_pct[i]:+.1f}%", va="center", ha=ha3,
                 fontsize=6.1, fontweight="bold", color=COL_S3)
        if abs(d4_pct[i] - d3_pct[i]) > 1.5:
            ha4 = "right" if d4_pct[i] < 0 else "left"
            dx4 = -0.9 if d4_pct[i] < 0 else 0.9
            ax2.text(d4_pct[i] + dx4, yp - 0.14, f"{d4_pct[i]:+.1f}%", va="center", ha=ha4,
                     fontsize=5.9, color=COL_S4)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(short_names, fontsize=6.7)
    xmin = min(d3_pct.min(), d4_pct.min()) - 9.0
    xmax = max(d3_pct.max(), d4_pct.max()) + 6.0
    ax2.set_xlim(xmin, xmax)
    ax2.set_xlabel("Change vs. S0 Baseline (%)   [← Better / Faster]")
    leg2 = [
        Line2D([0], [0], color=COL_S3, lw=2.0, marker="o", ms=5.5, label="S3: W1+B1 (Δq=0)"),
        Line2D([0], [0], color=COL_S4, lw=1.6, ls="--", marker="D", ms=4.8, label="S4: +B2 Express"),
    ]
    ax2.legend(handles=leg2, loc="upper center", bbox_to_anchor=(0.5, -0.14),
               ncol=2, frameon=True, edgecolor="#CBD5E1", facecolor="white", fontsize=6.3)
    ax2.text(0.02, 0.02, "*Hypothetical low-freq night scenario\n (H_CL=30, H_LL=45, θ_u=0.80)",
             transform=ax2.transAxes, ha="left", va="bottom", fontsize=5.5, color="#64748B", style="italic")
    panel_tag(ax2, "b", "Stakeholder Impacts & Night Stress Test")

    save_all(fig, "fig2_ablation_stakeholders")


# ===========================================================================
# FIGURE 3: 2x2 Bridge Policy, Fixed-Point Convergence & Spillover Map
# ===========================================================================
def make_fig3(master, evc, t2, nd):
    fig = plt.figure(figsize=(13.4, 4.65))
    gs = GridSpec(1, 3, width_ratios=[1.12, 0.96, 1.25], wspace=0.44)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # Panel a: Controlled 2x2 Bridge Policy (V/C & Akcelik Queue Delay)
    labels = ["B1-b(1)\nΔq=0", "B1-b(1)\nFP", "B1-b(2)\nΔq=0", "B1-b(2)\nFP"]
    keys = ["b1b1_dq0", "b1b1_FP", "b1b2_dq0", "b1b2_FP"]
    vcs = [master["bridge_2x2"][k]["HAN_MaxVC"] for k in keys]
    qs  = [master["bridge_2x2"][k]["HAN_QDelay_Min"] for k in keys]
    cols = [COL_S3, "#34D399", COL_B1B2, "#F59E0B"]
    xp = np.arange(4)

    bars = ax1.bar(xp - 0.17, vcs, width=0.33, color=cols, edgecolor="#1E293B", linewidth=0.5, zorder=3)
    ax1.axhline(1.05, color=COL_RED, lw=1.2, ls="--", zorder=4)
    ax1.text(3.42, 1.065, "Gate 1.05", color=COL_RED, fontsize=6.0, fontweight="bold", ha="right")
    ax1.axhline(master["ablation_dq0"]["S0_Baseline"]["HAN_MaxVC"], color=COL_S0, lw=1.0, ls=":", zorder=2)
    ax1.text(-0.42, master["ablation_dq0"]["S0_Baseline"]["HAN_MaxVC"] + 0.02,
             f"S0 ({master['ablation_dq0']['S0_Baseline']['HAN_MaxVC']:.3f})", color=COL_S0, fontsize=5.8, fontweight="bold")
    for i, v in enumerate(vcs):
        ax1.text(xp[i] - 0.17, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold")
    ax1.set_ylim(0, 1.18)
    ax1.set_ylabel("Hanover Bridge Max V/C Ratio")
    ax1.set_xticks(xp)
    ax1.set_xticklabels(labels, fontsize=6.6)

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.spines["right"].set_color(COL_NAVY)
    ax1r.bar(xp + 0.17, qs, width=0.30, color="#1E293B", alpha=0.80, hatch="//", edgecolor="white", linewidth=0.4, zorder=3)
    for i, qv in enumerate(qs):
        ax1r.text(xp[i] + 0.17, qv + 0.008, f"{qv:.2f}m", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=COL_NAVY)
    ax1r.set_ylim(0, 0.38)
    ax1r.set_ylabel("Akçelik Queue Delay (min)", color=COL_NAVY, fontsize=7.6)
    ax1r.tick_params(axis="y", colors=COL_NAVY, labelsize=6.8)
    ax1r.grid(False)

    leg1 = [
        mpatches.Patch(color=COL_S3, label="V/C: B1-b(1)"),
        mpatches.Patch(color=COL_B1B2, label="V/C: B1-b(2)"),
        mpatches.Patch(facecolor="#1E293B", alpha=0.8, hatch="//", label="Queue (right axis)"),
    ]
    ax1.legend(handles=leg1, loc="upper left", frameon=True, edgecolor="#CBD5E1", fontsize=5.8)
    panel_tag(ax1, "a", "Bridge 2×2 Policy Comparison")

    # Panel b: Damped Fixed-Point Convergence (res_q & res_t)
    for key, lbl, col, ls, mk in [
        ("b1b1_FP", "B1-b(1) (S3)", COL_S3, "-", "o"),
        ("b1b2_FP", "B1-b(2) (drop)", COL_B1B2, "--", "s"),
    ]:
        hist = master["bridge_2x2"][key]["fp_history"]
        its = [h["iter"] for h in hist]
        rq = [h["res_q_inf"] for h in hist]
        ax2.semilogy(its, rq, color=col, lw=1.9, ls=ls, marker=mk, ms=4.8, label=f"{lbl}  res_q")
    ax2.axhline(0.5, color=COL_RED, lw=1.0, ls=":", zorder=2)
    ax2.text(1.05, 0.56,
             "tol = 0.5 pax/h", fontsize=6.0, color=COL_RED, ha="left", fontweight="bold")
    ax2.set_xlabel("Outer Iteration k (ω = 0.50)")
    ax2.set_ylabel("Mode-Shift Residual ‖Δq‖∞ (pax/h)")
    ax2.set_xticks(range(1, max(len(master["bridge_2x2"]["b1b1_FP"]["fp_history"]),
                                len(master["bridge_2x2"]["b1b2_FP"]["fp_history"])) + 1))
    ax2.set_ylim(0.25, 30)
    ax2.legend(loc="upper right", frameon=True, edgecolor="#CBD5E1", fontsize=6.2)

    # Small note inside panel b showing final mode shift
    s1 = master["bridge_2x2"]["b1b1_FP"]["shifted_pax_hr"]
    n1 = master["bridge_2x2"]["b1b1_FP"]["net_pax_min_saved"]
    ax2.text(0.04, 0.06, f"Converged B1-b(1):\nShift = +{s1:.1f} pax/h\nNet = +{n1:,.0f} pax-min/h",
             transform=ax2.transAxes, fontsize=6.1, color="#0F172A",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.6))
    panel_tag(ax2, "b", "Damped Fixed-Point Convergence")

    # Panel c: Spatial Δ(V/C) Spillover Map (B1-b2 comparator minus S0 around Hanover Bridge)
    draw_water_basemap(ax3)
    recs = evc["b1b2_dq0"]
    segs = [[(r["ux"], r["uy"]), (r["vx"], r["vy"])] for r in recs]
    dvcs = np.array([r["dvc"] for r in recs])
    norm = TwoSlopeNorm(vmin=-0.20, vcenter=0.0, vmax=0.25)
    lc = LineCollection(segs, cmap=CMAP_DV, norm=norm, linewidths=1.35, alpha=0.92, zorder=3)
    lc.set_array(dvcs)
    ax3.add_collection(lc)

    # Emphasize Hanover Bridge
    nd_xy = nd.set_index("osmid")[["x", "y"]]
    bx = [nd_xy.at[49438222, "x"], nd_xy.at[1921377315, "x"]]
    by = [nd_xy.at[49438222, "y"], nd_xy.at[1921377315, "y"]]
    ax3.plot(bx, by, color="#7F1D1D", lw=3.0, zorder=6)
    ax3.annotate("Hanover Br. ΔV/C\n+0.19 (B1-b(2))\nvs −0.09 (B1-b(1))",
                 xy=(np.mean(bx), np.mean(by)), xytext=(-76.605, 39.266),
                 fontsize=6.1, fontweight="bold", color="#7F1D1D", path_effects=halo(2.0),
                 arrowprops=dict(arrowstyle="->", lw=0.8, color="#7F1D1D"), zorder=10)

    ax3.set_xlim(-76.638, -76.572)
    ax3.set_ylim(39.218, 39.298)
    ax3.set_aspect(ASPECT_GEO)
    ax3.set_xlabel("Longitude (°W)")
    ax3.set_ylabel("Latitude (°N)")
    ax3.grid(False)
    add_scalebar_and_north(ax3, -76.634, 39.223, km=1.0, loc_north=(0.08, 0.17))
    cbar = fig.colorbar(lc, ax=ax3, fraction=0.046, pad=0.03)
    cbar.set_label("Δ(V/C) under B1-b(2) vs. S0", fontsize=6.8)
    cbar.ax.tick_params(labelsize=6.2)
    panel_tag(ax3, "c", "B1-b(2) Bridge Spillover (ΔV/C)")

    save_all(fig, "fig3_bridge_bfw_feedback")


# ===========================================================================
# FIGURE 4: Citywide Accessibility Map, Lorenz/Gini & Cost-Sensitivity Tornado
# ===========================================================================
def make_fig4(master, acc, t4, nd, ed):
    fig = plt.figure(figsize=(12.6, 4.7))
    gs = GridSpec(1, 3, width_ratios=[1.22, 0.96, 1.15], wspace=0.28)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # Panel a: 2,649 City Stops ΔA_i (%) Spatial Map under S3
    draw_water_basemap(ax1)
    nd_xy = nd.set_index("osmid")[["x", "y"]]
    ed_bg = ed[(~ed["is_closed_access"]) & (ed["highway_clean"].isin({"motorway", "trunk", "primary", "secondary"}))]
    ux = nd_xy.loc[ed_bg["u"].to_numpy(), "x"].to_numpy()
    uy = nd_xy.loc[ed_bg["u"].to_numpy(), "y"].to_numpy()
    vx = nd_xy.loc[ed_bg["v"].to_numpy(), "x"].to_numpy()
    vy = nd_xy.loc[ed_bg["v"].to_numpy(), "y"].to_numpy()
    segs_bg = np.stack([np.column_stack([ux, uy]), np.column_stack([vx, vy])], axis=1)
    ax1.add_collection(LineCollection(segs_bg, colors="#CBD5E1", linewidths=0.35, alpha=0.65, zorder=1))

    vmax = float(np.percentile(acc["dA_S3_pct"], 98))
    norm_a = Normalize(vmin=0.0, vmax=max(vmax, 15.0))
    sizes = 5.0 + 36.0 * (acc["Rider_On"].to_numpy() / max(acc["Rider_On"].max(), 1.0)) ** 0.55
    sc = ax1.scatter(acc["X"], acc["Y"], s=sizes, c=acc["dA_S3_pct"], cmap=CMAP_ROMA_R,
                     norm=norm_a, alpha=0.88, edgecolors="none", zorder=4)
    # Highlight South Baltimore box
    ax1.add_patch(mpatches.Rectangle((-76.630, 39.205), 0.060, 0.051,
                                     fill=False, edgecolor=COL_NAVY, lw=1.0, ls="--", zorder=5))
    sb_gain = float(np.average(acc.loc[acc["Is_SB"] == True, "dA_S3_pct"],
                               weights=np.maximum(acc.loc[acc["Is_SB"] == True, "Rider_On"], 1.0)))
    ax1.text(-76.600, 39.200, f"South Balt. mean ΔA: +{sb_gain:.1f}%",
             ha="center", va="top", fontsize=6.0, fontweight="bold", color=COL_NAVY, path_effects=halo(1.8))

    ax1.set_xlim(-76.715, -76.525)
    ax1.set_ylim(39.190, 39.375)
    ax1.set_aspect(ASPECT_GEO)
    ax1.set_xlabel("Longitude (°W)")
    ax1.set_ylabel("Latitude (°N)")
    ax1.grid(False)
    add_scalebar_and_north(ax1, -76.706, 39.206, km=3.0, loc_north=(0.08, 0.16))
    cb = fig.colorbar(sc, ax=ax1, fraction=0.046, pad=0.03)
    cb.set_label("ΔA_i under S3 (%)", fontsize=6.8)
    cb.ax.tick_params(labelsize=6.2)
    panel_tag(ax1, "a", "Accessibility Gain (2,649 City Stops)")

    # Panel b: Rider_On-Weighted Lorenz Curve & Gini + 30-min Capture Inset
    ax2.plot([0, 1], [0, 1], color="#94A3B8", lw=0.9, ls="--", label="Perfect Equality")
    for sn, lbl, col, ls in [
        ("S0_Baseline", "S0", COL_S0, "-"),
        ("S3_W1_B1", "S3 (W1+B1)", COL_S3, "-"),
        ("S4_W1_B1_B2", "S4 (+B2)", COL_S4, ":"),
    ]:
        lc_d = master["lorenz_curves"][sn]
        ax2.plot(lc_d["x"], lc_d["y"], color=col, lw=1.9, ls=ls, label=f"{lbl}: G={lc_d['gini']:.4f}")
    ax2.set_xlabel("Cumulative Share of Boardings (O_i)")
    ax2.set_ylabel("Cumulative Share of Opportunity (O_i · A_i)")
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1)
    ax2.legend(loc="upper left", frameon=True, edgecolor="#CBD5E1", fontsize=6.2)

    # Inset: 30-min Rider_Off Capture Share (South Baltimore)
    ax_in = ax2.inset_axes([0.55, 0.10, 0.41, 0.34])
    sc_i = ["S0_Baseline", "S3_W1_B1", "S4_W1_B1_B2"]
    vals_i = [master["ablation_dq0"][s]["cap30_sb_pct"] for s in sc_i]
    ax_in.bar([0, 1, 2], vals_i, color=[COL_S0, COL_S3, COL_S4], width=0.62, edgecolor="white", lw=0.4)
    for ii, vi in enumerate(vals_i):
        ax_in.text(ii, vi + 0.8, f"{vi:.1f}%", ha="center", va="bottom", fontsize=5.6, fontweight="bold")
    ax_in.set_xticks([0, 1, 2])
    ax_in.set_xticklabels(["S0", "S3", "S4"], fontsize=5.8)
    ax_in.set_ylim(0, max(vals_i) * 1.38)
    ax_in.set_title("SB 30-min D_j Capture", fontsize=5.9, fontweight="bold", pad=2)
    ax_in.tick_params(axis="y", labelsize=5.2)
    ax_in.grid(False)
    panel_tag(ax2, "b", "Lorenz Equity & 30-min Capture")

    # Panel c: 6 Consistent dq=0 Factors Tornado Sensitivity of S3 Cost-Effectiveness (pax-min / $M)
    base_ce_dq0 = master["ablation_dq0"]["S3_W1_B1"]["net_saved_per_M"]
    t_sub = t4[(t4["Level"].isin(["-30%", "+30%"])) & (~t4["Factor"].str.contains("bet_m"))].copy()
    factors = list(dict.fromkeys(t_sub["Factor"].tolist()))
    label_map = {
        "Walk Stress (lam_s)":       "Walk Stress ($\\lambda_s$)",
        "No-Shelter Penalty (th_u)": "No-Shelter ($\\theta_u$)",
        "Bunching Factor (th_b)":    "Bunching ($\\theta_b$)",
        "Headways (H_r)":            "Headways ($H_r$)",
        "Priority Gain (1-gam)":     "Priority Gain ($1-\\gamma$)",
        "Capital Cost ($M)":         "Capital Cost (\\$M)",
    }
    rows_tor = []
    for fn in factors:
        sub = t_sub[t_sub["Factor"] == fn]
        d_lo = float(sub[sub["Level"] == "-30%"]["CE_per_M"].iloc[0]) - base_ce_dq0
        d_hi = float(sub[sub["Level"] == "+30%"]["CE_per_M"].iloc[0]) - base_ce_dq0
        rows_tor.append((label_map.get(fn, fn), d_lo, d_hi, abs(d_hi - d_lo)))
    rows_tor.sort(key=lambda x: x[3])

    yt = np.arange(len(rows_tor))
    for i, (fn, d_lo, d_hi, _) in enumerate(rows_tor):
        ax3.barh(i, d_lo, height=0.56, color=COL_S0, alpha=0.88, edgecolor="white", lw=0.4, zorder=3)
        ax3.barh(i, d_hi, height=0.56, color=COL_B1B2, alpha=0.88, edgecolor="white", lw=0.4, zorder=3)
    ax3.axvline(0.0, color="#0F172A", lw=1.0, zorder=4)
    ax3.set_yticks(yt)
    ax3.set_yticklabels([r[0] for r in rows_tor], fontsize=6.6)
    ax3.set_ylim(-0.6, 6.95)
    ax3.set_xlabel(f"$\\Delta$ Cost-Effectiveness vs. Base ({base_ce_dq0:.1f} pax-min/\\$M)")
    leg3 = [
        mpatches.Patch(color=COL_S0, alpha=0.88, label="−30% Parameter"),
        mpatches.Patch(color=COL_B1B2, alpha=0.88, label="+30% Parameter"),
    ]
    ax3.legend(handles=leg3, loc="lower right", frameon=True, edgecolor="#CBD5E1", fontsize=6.0)

    # Callout box: FP Logit beta_m ±30% + walk-cutoff d_w = 1.5 / 2.0 / 3.0 km
    bm_sub = t4[t4["Factor"].str.contains("bet_m")]
    bm_lo = float(bm_sub[bm_sub["Level"] == "-30%"]["Shifted_Pax_Hr"].iloc[0])
    bm_hi = float(bm_sub[bm_sub["Level"] == "+30%"]["Shifted_Pax_Hr"].iloc[0])
    bm_mid = master["ablation_fp"]["S3_W1_B1"]["shifted_pax_hr"]
    dw_sub = t4[t4["Level"] == "radius"]
    g_vals = [f"{r.Gini_S3:.3f}" for r in dw_sub.itertuples()]
    dc_vals = [f"{r.SB_CBD_Saving_Min:.2f}" for r in dw_sub.itertuples()]
    note_txt = (
        f"FP $\\beta_m$ ±30%: shift = {bm_lo:.1f} / {bm_mid:.1f} / {bm_hi:.1f} pax/h\n"
        f"$d_w$ = 1.5/2.0/3.0 km: G = {'/'.join(g_vals)}\n"
        f"  $\\Delta$CBD = {dc_vals[0]} min (invariant)"
    )
    ax3.text(0.02, 0.97, note_txt,
             transform=ax3.transAxes, va="top", ha="left", fontsize=5.55, color="#334155",
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.55),
             zorder=10)
    panel_tag(ax3, "c", "S3 Cost-Effectiveness Tornado (±30%)")

    save_all(fig, "fig4_equity_cost_tornado")


def main():
    master, evc, w1_coords, b1_df, t1, t2, t3, t4, acc, nd, ed, bs = load_all()
    make_fig1(master, w1_coords, b1_df, nd, ed, bs)
    make_fig2(master, t1, t3)
    make_fig3(master, evc, t2, nd)
    make_fig4(master, acc, t4, nd, ed)
    print("All 4 O-Prize vector figures generated in", OUT_DIR)


if __name__ == "__main__":
    main()
