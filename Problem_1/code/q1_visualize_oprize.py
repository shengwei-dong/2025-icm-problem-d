# -*- coding: utf-8 -*-
"""
2025 ICM Problem D — Question 1 O-Prize / Top-Journal Vector Figures (v5.2, 13-Zone BFW)
========================================================================================
Pure Matplotlib + NumPy + Pandas (zero external geo/palette installs needed).
Reads v5.2 results (../results/) + cleaned data (../../cleaned_data/).
100% dynamic data binding — zero hardcoded legacy numbers or external paths.
Exports lossless vector (.svg editable text, .pdf TrueType 42) + 300-DPI .png.
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.path import Path
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

# ---------------------------------------------------------------------------
# Relative Paths (Portable)
# ---------------------------------------------------------------------------
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROB_DIR = os.path.dirname(CODE_DIR)
ROOT_DIR = os.path.dirname(PROB_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "cleaned_data")
RES_DIR  = os.path.join(PROB_DIR, "results")
OUT_DIR  = os.path.join(PROB_DIR, "figures", "oprize")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Global Nature / Science / ICM O-Prize Styling
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.2,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.titlepad": 6,
    "axes.labelsize": 8.2,
    "axes.labelweight": "normal",
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 7.2,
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

# Scientific colorblind-safe colormaps (diverging + Crameri roma_r)
DV_HEX = [
    "#0B3C78", "#2166AC", "#4E92C4", "#9DC4E0", "#ECEFF2",
    "#F5B895", "#E46E42", "#C62828", "#6D0A1A",
]
ROMA_R_HEX = [
    "#033198", "#1E5FAC", "#2D88BE", "#4DB3CF", "#89DAD7",
    "#C0EAC3", "#D2D484", "#C1A343", "#AC7726", "#984E14", "#7E1700",
]
CMAP_DV     = LinearSegmentedColormap.from_list("dv_oprize", DV_HEX, N=256)
CMAP_ROMA_R = LinearSegmentedColormap.from_list("crameri_roma_r", ROMA_R_HEX, N=256)

# Locked semantic palette (Okabe-Ito + Paul Tol Bright/Muted)
COL_BASE   = "#4477AA"   # s=0 Baseline
COL_COLL   = "#D55E00"   # s=1 Collapsed / higher stress
COL_4L     = "#009E73"   # s=2 Official 4L rebuild
COL_6L     = "#AA3377"   # s=2B Policy 6L expansion
COL_COMP   = "#0072B2"   # Compliant HazMat (I-695 W)
COL_UNREG  = "#C62828"   # Unregulated surface cut-through
COL_BPR    = "#7A869A"   # Pure BPR ablation
COL_NAVY   = "#1B365D"
COL_AMBER  = "#E69F00"
COL_WATER  = "#CFE4F3"
COL_SHORE  = "#89B0CE"
COL_LAND   = "#F6F7F9"

# 13 Zones (7 internal + 6 radial interstate gateways)
ZONE_COLORS = {
    "Z1":  "#332288", "Z2":  "#44AA99", "Z3":  "#CC6677", "Z4":  "#88CCEE",
    "Z5":  "#AA4499", "Z6":  "#117733", "Z7":  "#882255", "Z8":  "#999933",
    "Z9":  "#DDCC77", "Z10": "#4477AA", "Z11": "#EE7733", "Z12": "#009988",
    "Z13": "#EE3377",
}
ZONE_NAMES = {
    "Z1":  "Port East", "Z2":  "South/I-97", "Z3":  "Brooklyn", "Z4":  "CBD",
    "Z5":  "W. Balt.",  "Z6":  "E. Balt.",   "Z7":  "Towson",   "Z8":  "Arbutus",
    "Z9":  "NE Gate",   "Z10": "SW Gate",    "Z11": "N I-83",   "Z12": "NW I-795",
    "Z13": "W I-70",
}
ZONE_XY = {
    "Z1":  (-76.500, 39.255), "Z2":  (-76.582, 39.205), "Z3":  (-76.602, 39.233),
    "Z4":  (-76.615, 39.291), "Z5":  (-76.654, 39.297), "Z6":  (-76.577, 39.294),
    "Z7":  (-76.604, 39.375), "Z8":  (-76.716, 39.272), "Z9":  (-76.480, 39.370),
    "Z10": (-76.705, 39.228), "Z11": (-76.642, 39.452), "Z12": (-76.819, 39.437),
    "Z13": (-76.753, 39.307),
}

# Baltimore geographic aspect correction at 39.31°N
LAT_REF = 39.31
ASPECT_GEO = 1.0 / np.cos(np.deg2rad(LAT_REF))
KM_PER_DEG_LON = 111.320 * np.cos(np.deg2rad(LAT_REF))

# Vector water polygons for Baltimore Harbor / Patapsco River / Estuary inlets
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
    [
        (-76.430, 39.295), (-76.456, 39.297), (-76.473, 39.302), (-76.476, 39.296),
        (-76.463, 39.288), (-76.430, 39.282),
    ],
]


def draw_water_and_basemap(ax, zorder_water=0):
    ax.set_facecolor(COL_LAND)
    for poly in WATER_POLYGONS:
        p = mpatches.Polygon(
            poly, closed=True, facecolor=COL_WATER, edgecolor=COL_SHORE,
            linewidth=0.55, zorder=zorder_water, alpha=0.92
        )
        ax.add_patch(p)


def add_scalebar_and_north(ax, x0, y0, km=5.0, loc_north=(0.06, 0.145), bar_lw=2.0, fs=6.8):
    deg = km / KM_PER_DEG_LON
    pad_x, pad_y = deg * 0.14, 0.0045
    ax.add_patch(mpatches.Rectangle(
        (x0 - pad_x, y0 - pad_y), deg + 2 * pad_x, 0.0155,
        facecolor="white", edgecolor="#CBD5E1", linewidth=0.5, alpha=0.92, zorder=15
    ))
    ax.plot([x0, x0 + deg / 2], [y0, y0], color="#1E293B", lw=bar_lw, solid_capstyle="butt", zorder=16)
    ax.plot([x0 + deg / 2, x0 + deg], [y0, y0], color="#64748B", lw=bar_lw, solid_capstyle="butt", zorder=16)
    ax.plot([x0, x0], [y0 - 0.0018, y0 + 0.0018], color="#1E293B", lw=0.9, zorder=16)
    ax.plot([x0 + deg, x0 + deg], [y0 - 0.0018, y0 + 0.0018], color="#1E293B", lw=0.9, zorder=16)
    ax.text(x0 + deg / 2, y0 + 0.0028, f"{km:.0f} km", ha="center", va="bottom",
            fontsize=fs, fontweight="bold", color="#1E293B", zorder=16)
    nx, ny = loc_north
    ax.annotate("N", xy=(nx, ny + 0.045), xytext=(nx, ny - 0.032),
                xycoords="axes fraction", textcoords="axes fraction",
                ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1E293B",
                arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#1E293B", mutation_scale=10),
                zorder=16)


def save_all(fig, stem):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{stem}.{ext}"), format=ext)
    plt.close(fig)
    print(f"Saved {stem}.{{svg,pdf,png}}")


def load_data():
    with open(os.path.join(RES_DIR, "q1_master_results.json"), "r", encoding="utf-8") as f:
        master = json.load(f)
    with open(os.path.join(RES_DIR, "freight_paths_coords.json"), "r", encoding="utf-8") as f:
        fcoords = json.load(f)
    ediff = pd.read_csv(os.path.join(RES_DIR, "edge_flow_diff_P1.csv"))
    od1   = pd.read_csv(os.path.join(RES_DIR, "od_matrix_P1_calibrated.csv"), index_col=0)
    t1    = pd.read_csv(os.path.join(RES_DIR, "table1_calibration_validation.csv"))
    t2    = pd.read_csv(os.path.join(RES_DIR, "table2_scenarios_summary.csv"))
    t3    = pd.read_csv(os.path.join(RES_DIR, "table3_stakeholders_summary.csv"))
    t4    = pd.read_csv(os.path.join(RES_DIR, "table4_sensitivity_analysis.csv"))

    nd = pd.read_csv(os.path.join(DATA_DIR, "nodes_drive_clean.csv"), usecols=["osmid", "x", "y"])
    ed = pd.read_csv(os.path.join(DATA_DIR, "edges_drive_clean.csv"),
                     usecols=["u", "v", "highway_clean", "is_closed_access"], low_memory=False)
    bs = pd.read_csv(os.path.join(DATA_DIR, "bus_stops_clean.csv"),
                     usecols=["X", "Y", "Rider_Tota", "dist_to_drive_node_m"])
    bs = bs[bs["dist_to_drive_node_m"] <= 200.0].copy()
    bs["Rider_Tota"] = pd.to_numeric(bs["Rider_Tota"], errors="coerce").fillna(0.0)
    return master, fcoords, ediff, od1, t1, t2, t3, t4, nd, ed, bs


# ---------------------------------------------------------------------------
# Pure-Matplotlib Quadratic Bezier 13-Zone OD Flow Chord Diagram
# ---------------------------------------------------------------------------
def draw_od_chord(ax, od_df, title, total_trips_k):
    zones = list(od_df.index)
    mat = od_df.values.astype(float)
    n = len(zones)
    totals = mat.sum(axis=1) + mat.sum(axis=0)
    grand = totals.sum()

    gap_deg = 2.6
    avail_deg = 360.0 - n * gap_deg
    angles = []
    cur = 90.0
    for i in range(n):
        span = avail_deg * (totals[i] / grand)
        angles.append((cur, cur - span))
        cur = cur - span - gap_deg

    R_in, R_out = 0.85, 0.95
    ax.set_aspect("equal")
    ax.axis("off")

    for i, z in enumerate(zones):
        t1, t2 = angles[i]
        wedge = mpatches.Wedge(
            (0, 0), R_out, t2, t1, width=(R_out - R_in),
            facecolor=ZONE_COLORS[z], edgecolor="white", linewidth=0.85, zorder=4
        )
        ax.add_patch(wedge)
        mid = 0.5 * (t1 + t2)
        rad = np.deg2rad(mid)
        ha = "left" if np.cos(rad) > 0.15 else ("right" if np.cos(rad) < -0.15 else "center")
        va = "bottom" if np.sin(rad) > 0.28 else ("top" if np.sin(rad) < -0.28 else "center")
        ax.text(
            1.02 * np.cos(rad), 1.02 * np.sin(rad),
            f"{z}\n{ZONE_NAMES[z]}", ha=ha, va=va,
            fontsize=6.0, fontweight="bold", color="#1E293B", linespacing=1.05, zorder=6
        )

    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            fij, fji = mat[i, j], mat[j, i]
            ftot = fij + fji
            if ftot >= 500.0:
                pairs.append((ftot, i, j, fij, fji))
    key_pairs = {(0, 1), (0, 2), (8, 9), (10, 8), (11, 9)}
    pairs.sort(key=lambda x: x[0], reverse=True)

    inc_sum = np.zeros(n)
    for _, i, j, fij, fji in pairs:
        inc_sum[i] += fij + fji
        inc_sum[j] += fij + fji
    inc_sum = np.maximum(inc_sum, 1.0)
    span_each = [a[0] - a[1] for a in angles]
    cur_pos = [a[0] for a in angles]

    for ftot, i, j, fij, fji in sorted(pairs, key=lambda x: (1 if (x[1], x[2]) in key_pairs else 0, x[0])):
        wi = span_each[i] * (ftot / inc_sum[i]) * 0.96
        wj = span_each[j] * (ftot / inc_sum[j]) * 0.96
        i1, i0 = cur_pos[i], cur_pos[i] - wi
        j1, j0 = cur_pos[j], cur_pos[j] - wj
        cur_pos[i] -= wi + span_each[i] * 0.004
        cur_pos[j] -= wj + span_each[j] * 0.004

        ai = np.linspace(np.deg2rad(i1), np.deg2rad(i0), 10)
        aj = np.linspace(np.deg2rad(j1), np.deg2rad(j0), 10)
        verts, codes = [], []
        for k, th in enumerate(ai):
            verts.append((R_in * np.cos(th), R_in * np.sin(th)))
            codes.append(Path.MOVETO if k == 0 else Path.LINETO)
        verts.extend([(0.0, 0.0), (R_in * np.cos(aj[0]), R_in * np.sin(aj[0]))])
        codes.extend([Path.CURVE3, Path.CURVE3])
        for th in aj[1:]:
            verts.append((R_in * np.cos(th), R_in * np.sin(th)))
            codes.append(Path.LINETO)
        verts.extend([(0.0, 0.0), (R_in * np.cos(ai[0]), R_in * np.sin(ai[0])), verts[0]])
        codes.extend([Path.CURVE3, Path.CURVE3, Path.CLOSEPOLY])

        dominant_z = zones[i] if fij >= fji else zones[j]
        is_ns = (zones[i] == "Z9" and zones[j] == "Z10") or (zones[i] == "Z10" and zones[j] == "Z9")
        is_key = (i, j) in key_pairs
        alpha = 0.72 if is_key else 0.39
        ec = "#1E293B" if is_ns else "white"
        lw = 0.65 if is_ns else 0.28
        ax.add_patch(mpatches.PathPatch(
            Path(verts, codes), facecolor=ZONE_COLORS[dominant_z],
            edgecolor=ec, linewidth=lw, alpha=alpha, zorder=3 if is_key else 2
        ))

    ax.set_xlim(-1.42, 1.42)
    ax.set_ylim(-1.32, 1.28)
    ax.set_title(title, fontsize=9.2, fontweight="bold", loc="left", pad=8)
    ax.text(
        0.0, -1.24,
        f"Inter-zonal OD flows ≥ 500 veh/h ({n} zones, {total_trips_k:.1f}k veh/h total, P1);\n"
        "color matches dominant origin zone. N–S I-95/895 (Z9↔Z10) outlined.",
        ha="center", va="top", fontsize=6.3, color="#475569", style="italic"
    )


# ---------------------------------------------------------------------------
# Figure 1 — Spatial Flow Shift, Harbor Zoom & 13-Zone OD
# ---------------------------------------------------------------------------
def build_fig1(master, ediff, nd, ed, od1):
    nm = nd.set_index("osmid")[["x", "y"]].to_dict("index")
    keep_hw = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link"}
    bg = ed[(~ed["is_closed_access"]) & ed["highway_clean"].isin(keep_hw)]
    segs_bg = [[(nm[u]["x"], nm[u]["y"]), (nm[v]["x"], nm[v]["y"])]
               for u, v in zip(bg["u"], bg["v"]) if u in nm and v in nm]
    hw = bg[bg["highway_clean"] == "motorway"]
    segs_hw = [[(nm[u]["x"], nm[u]["y"]), (nm[v]["x"], nm[v]["y"])]
               for u, v in zip(hw["u"], hw["v"]) if u in nm and v in nm]

    fig = plt.figure(figsize=(12.4, 6.2))
    gs = GridSpec(1, 2, width_ratios=[1.36, 1.0], wspace=0.14)
    ax = fig.add_subplot(gs[0, 0])
    ax_od = fig.add_subplot(gs[0, 1])

    draw_water_and_basemap(ax, zorder_water=0)
    ax.add_collection(LineCollection(segs_bg, colors="#D6DCE3", linewidths=0.36, zorder=1))
    ax.add_collection(LineCollection(segs_hw, colors="#AEB9C6", linewidths=0.80, zorder=2))

    vmax = 2400.0
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    sig = ediff[ediff["delta_flow"].abs() > 60].copy()
    sig["abs_dv"] = sig["delta_flow"].abs()
    sig = sig.sort_values("abs_dv")
    segs_dv = [[(r.x_u, r.y_u), (r.x_v, r.y_v)] for r in sig.itertuples()]
    cols_dv = CMAP_DV(norm(sig["delta_flow"].values))
    lws_dv = np.clip(sig["abs_dv"].values / 540.0, 0.72, 3.9)
    ax.add_collection(LineCollection(segs_dv, colors=cols_dv, linewidths=lws_dv, alpha=0.92, zorder=4))

    kb_n = (nm[11763173297]["x"], nm[11763173297]["y"])
    kb_s = (-76.532, 39.209)
    ax.plot([kb_n[0], kb_s[0]], [kb_n[1], kb_s[1]], color="#0B3C78", lw=2.8, ls=(0, (2.2, 1.4)), zorder=6)
    ax.scatter([-76.528], [39.217], s=60, marker="X", color="#C62828", edgecolor="white", lw=0.7, zorder=8)

    badge_off = {
        "Z1":  (-0.028, -0.005), "Z2":  (0.000,  0.011), "Z3":  (-0.029, -0.002),
        "Z4":  (-0.023,  0.009), "Z5":  (-0.027, 0.009), "Z6":  ( 0.011,  0.006),
        "Z7":  (-0.028,  0.007), "Z8":  (-0.029,-0.008), "Z9":  (-0.030, -0.012),
        "Z10": (-0.032, -0.015), "Z11": (-0.033, 0.002), "Z12": ( 0.010,  0.005),
        "Z13": (-0.034,  0.008),
    }
    for z, (zx, zy) in ZONE_XY.items():
        ax.scatter(zx, zy, s=26, color=ZONE_COLORS[z], edgecolor="white", lw=0.8, zorder=9)
        dx, dy = badge_off[z]
        ax.text(
            zx + dx, zy + dy, z, fontsize=6.2, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.13", fc="white", ec=ZONE_COLORS[z], lw=0.75, alpha=0.93),
            zorder=10
        )

    # Harbor Zoom Inset in upper-right clear quadrant (avoids Z9, Z11 & Z12 completely)
    hx0, hx1, hy0, hy1 = -76.622, -76.512, 39.205, 39.282
    axins = inset_axes(ax, width="34%", height="25.5%", loc="upper right",
                       bbox_to_anchor=(-0.012, -0.038, 1.0, 1.0), bbox_transform=ax.transAxes, borderpad=0)
    draw_water_and_basemap(axins, zorder_water=0)
    axins.add_collection(LineCollection(segs_bg, colors="#D6DCE3", linewidths=0.33, zorder=1))
    axins.add_collection(LineCollection(segs_dv, colors=cols_dv, linewidths=lws_dv * 1.12, alpha=0.95, zorder=4))
    axins.plot([kb_n[0], kb_s[0]], [kb_n[1], kb_s[1]], color="#0B3C78", lw=2.6, ls=(0, (2, 1.2)), zorder=6)
    axins.scatter([-76.528], [39.217], s=44, marker="X", color="#C62828", edgecolor="white", lw=0.6, zorder=8)

    halo = [pe.withStroke(linewidth=2.0, foreground="white")]
    fmt_chg = master["sensitivity_summary"][0]["FMT_Flow_Chg_pct"]
    ht_chg  = master["sensitivity_summary"][0]["HT_Flow_Chg_pct"]
    axins.text(-76.578, 39.266, f"I-95 FMT\n+{fmt_chg:.1f}%", fontsize=5.6, fontweight="bold", color="#7F1D1D", ha="center", path_effects=halo, zorder=9)
    axins.text(-76.551, 39.248, f"I-895 HT\n+{ht_chg:.1f}%", fontsize=5.6, fontweight="bold", color="#7F1D1D", ha="center", path_effects=halo, zorder=9)
    axins.text(-76.609, 39.256, "MD 2\nHanover", fontsize=5.3, fontweight="bold", color="#334155", ha="center", path_effects=halo, zorder=9)
    axins.text(-76.533, 39.210, "Key Br.\n(Collapsed)", fontsize=5.4, fontweight="bold", color="#0B3C78", ha="center", va="top", path_effects=halo, zorder=9)

    axins.set_xlim(hx0, hx1)
    axins.set_ylim(hy0, hy1)
    axins.set_aspect(ASPECT_GEO)
    axins.set_xticks([]); axins.set_yticks([])
    for sp in axins.spines.values():
        sp.set_visible(True); sp.set_edgecolor("#1E293B"); sp.set_linewidth(0.85)
    axins.set_title("Harbor Crossings (Zoom)", fontsize=6.4, fontweight="bold", pad=3.5,
                    bbox=dict(fc="white", ec="none", alpha=0.90, pad=1.2))
    mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="#475569", lw=0.72, ls="--", zorder=7)

    ax.set_xlim(-76.838, -76.432)
    ax.set_ylim(39.152, 39.468)
    ax.set_aspect(ASPECT_GEO)
    add_scalebar_and_north(ax, x0=-76.824, y0=39.166, km=5.0, loc_north=(0.062, 0.145))

    ax.text(-76.742, 39.358, "I-695\nWest Ring", fontsize=6.0, fontweight="bold", color="#9A3412", ha="center", path_effects=halo, zorder=10)
    ax.text(-76.462, 39.322, "I-95 NE", fontsize=5.9, fontweight="bold", color="#334155", ha="center", path_effects=halo, zorder=10)
    ax.text(-76.620, 39.418, "I-83 N", fontsize=5.8, fontweight="bold", color="#334155", ha="center", path_effects=halo, zorder=10)

    ax.add_patch(mpatches.FancyBboxPatch(
        (0.505, 0.014), 0.478, 0.102, boxstyle="round,pad=0.008",
        transform=ax.transAxes, facecolor="white", edgecolor="#CBD5E1",
        linewidth=0.55, alpha=0.95, zorder=11
    ))
    cax = inset_axes(ax, width="43%", height="2.8%", loc="lower right",
                     bbox_to_anchor=(-0.032, 0.058, 1.0, 1.0), bbox_transform=ax.transAxes, borderpad=0)
    sm = plt.cm.ScalarMappable(cmap=CMAP_DV, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([-2400, -1200, 0, 1200, 2400])
    cb.set_ticklabels(["−2.4k", "−1.2k", "0", "+1.2k", "+2.4k"])
    cb.ax.tick_params(labelsize=6.3, length=2, pad=1.8)
    cb.outline.set_linewidth(0.55)
    cb.set_label("Equilibrium Flow Change ΔV (veh/h)", fontsize=6.6, fontweight="bold", labelpad=2.0)
    cax.set_zorder(12)

    ax.set_xlabel("Longitude (°W)")
    ax.set_ylabel("Latitude (°N)")
    ax.tick_params(labelsize=7.0)
    ax.grid(alpha=0.22)
    ax.set_title("(a) Equilibrium Flow Shift (P1, ΔV = s=1 − s=0)", loc="left", fontsize=9.1, pad=7)

    total_k = master["network_stats"]["total_trips_P1"] / 1000.0
    draw_od_chord(ax_od, od1, "(b) Peak-Hour OD Structure (13 Zones, P1)", total_k)

    fig.suptitle("Fig. 1  Spatial Flow Shift, Harbor Zoom & 13-Zone OD",
                 fontsize=10.8, fontweight="bold", y=0.995, color="#0F172A")
    save_all(fig, "fig1_network_delta_flow_chord")


# ---------------------------------------------------------------------------
# Exact planar point-to-segment distance helper (meters around 39.31°N)
# ---------------------------------------------------------------------------
def dist_stops_to_segments_m(stops_xy, segs):
    kx = KM_PER_DEG_LON * 1000.0
    ky = 111320.0
    sx = stops_xy[:, 0] * kx
    sy = stops_xy[:, 1] * ky
    arr = np.asarray(segs, dtype=float)
    ax = arr[:, 0, 0] * kx; ay = arr[:, 0, 1] * ky
    bx = arr[:, 1, 0] * kx; by = arr[:, 1, 1] * ky
    vx, vy = bx - ax, by - ay
    v2 = np.maximum(vx * vx + vy * vy, 1e-9)

    min_d = np.full(len(sx), np.inf)
    for i in range(0, len(sx), 250):
        px = sx[i:i+250, None]
        py = sy[i:i+250, None]
        t = np.clip(((px - ax) * vx + (py - ay) * vy) / v2, 0.0, 1.0)
        dx = px - (ax + t * vx)
        dy = py - (ay + t * vy)
        min_d[i:i+250] = np.sqrt(np.min(dx * dx + dy * dy, axis=1))
    return min_d


# ---------------------------------------------------------------------------
# Figure 2 — Freight Detour, Safety Exposure & Annual Cost
# ---------------------------------------------------------------------------
def build_fig2(master, fcoords, nd, ed, bs):
    nm = nd.set_index("osmid")[["x", "y"]].to_dict("index")
    bg = ed[(~ed["is_closed_access"]) & ed["highway_clean"].isin({"motorway", "motorway_link", "trunk", "primary", "secondary"})]
    segs_bg = [[(nm[u]["x"], nm[u]["y"]), (nm[v]["x"], nm[v]["y"])]
               for u, v in zip(bg["u"], bg["v"]) if u in nm and v in nm]

    fr = master["freight_option_A"]
    un12_st = fr["unregulated_tunnel_banned_Z1_to_Z2"]["exposed_bus_stops"]
    un12_rd = fr["unregulated_tunnel_banned_Z1_to_Z2"]["exposed_bus_ridership"]
    un21_st = fr["unregulated_tunnel_banned_Z2_to_Z1"]["exposed_bus_stops"]
    un21_rd = fr["unregulated_tunnel_banned_Z2_to_Z1"]["exposed_bus_ridership"]

    fig = plt.figure(figsize=(12.2, 6.6))
    gs = GridSpec(2, 2, width_ratios=[1.26, 1.04], height_ratios=[1.15, 1.0], wspace=0.25, hspace=0.56)
    ax_m = fig.add_subplot(gs[:, 0])
    gs_b = gs[0, 1].subgridspec(1, 3, wspace=0.46)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])
    ax_b3 = fig.add_subplot(gs_b[0, 2])
    ax_c  = fig.add_subplot(gs[1, 1])

    draw_water_and_basemap(ax_m, zorder_water=0)
    ax_m.add_collection(LineCollection(segs_bg, colors="#D7DDE4", linewidths=0.42, zorder=1))

    bs_clip = bs[(bs["X"].between(-76.76, -76.44)) & (bs["Y"].between(39.18, 39.42))].copy()
    ax_m.scatter(bs_clip["X"], bs_clip["Y"], s=1.6, color="#94A3B8", alpha=0.26, zorder=2, label="_nolegend_")

    d_unreg = dist_stops_to_segments_m(bs_clip[["X", "Y"]].values, fcoords["unreg_12"])
    bs_exp = bs_clip[d_unreg <= 160.0].copy()
    sizes = np.clip(bs_exp["Rider_Tota"].values / 10.0, 12, 115)
    ax_m.scatter(bs_exp["X"], bs_exp["Y"], s=sizes, facecolor=COL_AMBER, edgecolor="#92400E",
                 linewidth=0.45, alpha=0.68, zorder=5)

    v_hp = [-76.532, 39.209]; v_i97 = [-76.632, 39.202]
    z2 = list(ZONE_XY["Z2"]); z1 = list(ZONE_XY["Z1"])
    base_segs  = fcoords["base_12"]  + [[z1, fcoords["base_12"][0][0]]]
    car_segs   = fcoords["car_12"]   + [[z1, fcoords["car_12"][0][0]], [v_hp, z2]]
    unreg_plot = fcoords["unreg_12"] + [[z1, fcoords["unreg_12"][0][0]]]
    comp_plot  = fcoords["comp_12"]  + [[z1, fcoords["comp_12"][0][0]]]
    virt_sring = [[v_i97, z2], [z2, v_hp]]

    ax_m.add_collection(LineCollection(base_segs,  colors=COL_4L,    linewidths=2.9, linestyles="-",  zorder=4))
    ax_m.add_collection(LineCollection(car_segs,   colors=COL_AMBER, linewidths=2.2, linestyles="--", zorder=4))
    ax_m.add_collection(LineCollection(unreg_plot, colors=COL_UNREG, linewidths=2.7, linestyles="-.", zorder=6))
    ax_m.add_collection(LineCollection(comp_plot,  colors=COL_COMP,  linewidths=2.9, linestyles="-",  zorder=7))
    ax_m.add_collection(LineCollection(virt_sring, colors=COL_COMP,  linewidths=1.8, linestyles=":",  zorder=6))

    ax_m.scatter([z1[0], z2[0]], [z1[1], z2[1]], s=65, color=COL_NAVY, edgecolor="white", lw=1.1, zorder=9)
    halo = [pe.withStroke(linewidth=2.0, foreground="white")]
    ax_m.text(z1[0] + 0.006, z1[1] + 0.007, "Z1: Port East\n(Dundalk)", fontsize=7.0, fontweight="bold", color=COL_NAVY, path_effects=halo, zorder=10)
    ax_m.text(z2[0], z2[1] - 0.015, "Z2: Hawkins Pt / I-97", fontsize=6.9, fontweight="bold", color=COL_NAVY, ha="center", path_effects=halo, zorder=10)
    ax_m.text(-76.688, 39.270, f"Unregulated\nsurface cut-through\n({un12_st} stops, {un12_rd:,} riders)", fontsize=6.1,
              fontweight="bold", color=COL_UNREG, ha="center",
              bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COL_UNREG, lw=0.65, alpha=0.92), zorder=10)
    ax_m.text(-76.710, 39.355, "Compliant\nI-695 W Beltway\n(0 city stops)", fontsize=6.1,
              fontweight="bold", color=COL_COMP, ha="center",
              bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COL_COMP, lw=0.65, alpha=0.92), zorder=10)

    lh = [
        Line2D([0], [0], color=COL_4L,    lw=2.6, label="Baseline (Key Bridge)"),
        Line2D([0], [0], color=COL_AMBER, lw=2.2, ls="--", label="Regular Car (Tunnels)"),
        Line2D([0], [0], color=COL_UNREG, lw=2.5, ls="-.", label="Unregulated (No-Tunnel Surface)"),
        Line2D([0], [0], color=COL_COMP,  lw=2.6, label="Compliant HazMat (I-695 West)"),
        Line2D([0], [0], color=COL_COMP,  lw=1.8, ls=":", label="South Ring Virtual Connector"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COL_AMBER, markeredgecolor="#92400E",
               markersize=6.2, label="Exposed Stops (sized by Rider_Tota)"),
    ]
    ax_m.legend(handles=lh, loc="upper center", bbox_to_anchor=(0.50, -0.10), ncol=2,
                fontsize=6.4, frameon=True, framealpha=0.96, edgecolor="#CBD5E1", columnspacing=1.2)
    ax_m.set_xlim(-76.762, -76.440)
    ax_m.set_ylim(39.180, 39.420)
    ax_m.set_aspect(ASPECT_GEO)
    add_scalebar_and_north(ax_m, x0=-76.750, y0=39.190, km=5.0, loc_north=(0.945, 0.90))
    ax_m.set_xlabel("Longitude (°W)")
    ax_m.set_ylabel("Latitude (°N)")
    ax_m.tick_params(labelsize=7.0)
    ax_m.grid(alpha=0.22)
    ax_m.set_title("(a) Cross-Harbor Detour Paths & Bus Exposure (Z1 → Z2)", loc="left", fontsize=9.0, pad=7)

    # Panel (b): 3 independent unit facets
    cats_s = ["Base\n(KB)", "Car\n(Tun)", "Unreg\n(Surf)", "Compl\n(695W)"]
    cols_s = [COL_4L, COL_AMBER, COL_UNREG, COL_COMP]
    dists  = [fr["base_Z1_to_Z2"]["dist_km"], fr["normal_car_detour_Z1_to_Z2"]["dist_km"],
              fr["unregulated_tunnel_banned_Z1_to_Z2"]["dist_km"], fr["compliant_I695W_Z1_to_Z2"]["dist_km"]]
    times  = [fr["base_Z1_to_Z2"]["time_min"], fr["normal_car_detour_Z1_to_Z2"]["time_min"],
              fr["unregulated_tunnel_banned_Z1_to_Z2"]["time_min"], fr["compliant_I695W_Z1_to_Z2"]["time_min"]]
    riders = [fr["base_Z1_to_Z2"]["exposed_bus_ridership"] / 1000.0,
              fr["normal_car_detour_Z1_to_Z2"]["exposed_bus_ridership"] / 1000.0,
              un12_rd / 1000.0,
              fr["compliant_I695W_Z1_to_Z2"]["exposed_bus_ridership"] / 1000.0]
    stops  = [fr["base_Z1_to_Z2"]["exposed_bus_stops"], fr["normal_car_detour_Z1_to_Z2"]["exposed_bus_stops"],
              un12_st, fr["compliant_I695W_Z1_to_Z2"]["exposed_bus_stops"]]

    for axi, vals, ylab, title_b, fmt in [
        (ax_b1, dists, "km", "(b1) Distance", "{:.1f}"),
        (ax_b2, times, "min", "(b2) Time", "{:.1f}"),
        (ax_b3, riders, "k riders", "(b3) Bus Exposure", "{:.1f}k"),
    ]:
        x = np.arange(4)
        bars = axi.bar(x, vals, width=0.62, color=cols_s, edgecolor="white", linewidth=0.6, alpha=0.92)
        ymax = max(vals) * 1.34
        axi.set_ylim(0, ymax)
        for i, (b, v) in enumerate(zip(bars, vals)):
            lbl = fmt.format(v) if not (axi is ax_b3 and v == 0) else "0"
            if axi is ax_b3 and stops[i] > 0:
                lbl = f"{v:.1f}k\n({stops[i]} st)"
            axi.text(b.get_x() + b.get_width() / 2, v + ymax * 0.03, lbl,
                     ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#1E293B")
        axi.set_xticks(x); axi.set_xticklabels(cats_s, fontsize=5.8)
        axi.set_ylabel(ylab, fontsize=7.0, labelpad=1)
        axi.set_title(title_b, fontsize=7.8, fontweight="bold", pad=5)
        axi.grid(axis="x", visible=False)
        axi.tick_params(axis="y", labelsize=6.5)

    ax_b3.text(0.05, 0.94, f"Rev Z2→Z1\nunreg: {un21_rd/1000.0:.1f}k\n({un21_st} stops)", transform=ax_b3.transAxes,
               ha="left", va="top", fontsize=5.3, color="#475569", style="italic",
               bbox=dict(boxstyle="round,pad=0.14", fc="#F8FAFC", ec="#CBD5E1", lw=0.45))

    # Panel (c): Annual Cost vs θ
    ts = fr["theta_sensitivity"]
    th = np.array([r["theta_pct"] for r in ts])
    cost = np.array([r["annual_cost_MUSD"] for r in ts])
    trks = [int(r["daily_trucks"]) for r in ts]

    ax_c.axvspan(1.0, 3.0, color=COL_COMP, alpha=0.10, label="MDTA HazMat / Oversized Band (1–3%)")
    ax_c.plot(th, cost, color=COL_COMP, lw=2.2, marker="o", ms=6.2, markeredgecolor="white", markeredgewidth=0.9, zorder=4)
    ax_c.fill_between(th, 0, cost, color=COL_COMP, alpha=0.06, zorder=1)
    ann_specs = [
        (0, (0.55, 25.0),  "left"),
        (1, (2.30, 38.0),  "left"),
        (2, (4.35, 51.0),  "left"),
        (3, (11.55, 59.0), "right"),
    ]
    for idx, (tx, ty), ha in ann_specs:
        xv, yv, tk = th[idx], cost[idx], trks[idx]
        tag = f"${yv:.1f}M/yr\n({tk:,}/d)" if idx in (0, 2, 3) else f"${yv:.1f}M/yr ({tk:,}/d)"
        ax_c.annotate(tag, xy=(xv, yv), xytext=(tx, ty), ha=ha, va="center",
                      fontsize=6.2, fontweight="bold", color="#0F172A",
                      bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#CBD5E1", lw=0.5, alpha=0.95),
                      arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.65, shrinkA=0, shrinkB=4))

    ax_c.text(11.73, 3.2, f"P0074 all-truck\nupper bound ({th[-1]:.2f}%)", ha="right", va="bottom",
              fontsize=5.8, color="#475569", style="italic")
    ax_c.set_xlim(0.2, 12.6)
    ax_c.set_ylim(0, 96)
    ax_c.set_xlabel("Restricted Freight Share of Key Bridge AADT, θ (%)")
    ax_c.set_ylabel("Annual Detour Cost ($M/yr)")
    ax_c.legend(loc="upper left", fontsize=6.7, frameon=True, framealpha=0.94, edgecolor="#CBD5E1")
    ax_c.set_title("(c) Annual I-695 W Detour Cost vs. Share θ", loc="left", fontsize=8.8, pad=6)

    fig.suptitle("Fig. 2  Freight Detour, Safety Exposure & Annual Cost",
                 fontsize=10.8, fontweight="bold", y=0.995, color="#0F172A")
    save_all(fig, "fig2_freight_detour_safety")


# ---------------------------------------------------------------------------
# Figure 3 — Corridor Saturation, Ablation & Rebuild Cost
# ---------------------------------------------------------------------------
def build_fig3(master):
    sc = master["scenarios"]
    corridors = [
        ("Key_Bridge",    "Key Bridge\n(MD 695)"),
        ("Fort_McHenry",  "Fort McHenry\n(I-95)"),
        ("Harbor_Tunnel", "Harbor Tunnel\n(I-895)"),
        ("Hanover_St",    "Hanover St\n(MD 2)"),
    ]
    fig = plt.figure(figsize=(12.2, 6.8))
    gs = GridSpec(2, 2, height_ratios=[1.12, 1.0], width_ratios=[1.18, 1.0], hspace=0.42, wspace=0.26)
    gs_top = gs[0, :].subgridspec(1, 2, wspace=0.14)
    ax_p1 = fig.add_subplot(gs_top[0, 0])
    ax_p2 = fig.add_subplot(gs_top[0, 1], sharey=ax_p1)
    ax_b  = fig.add_subplot(gs[1, 0])
    ax_c  = fig.add_subplot(gs[1, 1])

    scen_meta = [
        ("s0_Baseline",      "s=0 Baseline",          COL_BASE, "o", -0.24),
        ("s1_Collapsed",     "s=1 Collapsed (UE)",    COL_COLL, "D", -0.08),
        ("s2_Rebuild4L_g15", "s=2 4L Rebuild (+15%)", COL_4L,   "s",  0.08),
        ("s2B_Exp6L_g15",    "s=2B 6L Policy (+15%)", COL_6L,   "^",  0.24),
    ]

    for axi, prefix, ptitle in [
        (ax_p1, "P1", "(a1) P1 Observed Peak — Max V/C"),
        (ax_p2, "P2", "(a2) P2 Reverse Peak — Max V/C"),
    ]:
        axi.axvspan(0.85, 1.00, color=COL_AMBER, alpha=0.10, zorder=0)
        axi.axvspan(1.00, 1.24, color=COL_COLL,  alpha=0.10, zorder=0)
        axi.axvline(0.85, color=COL_AMBER, ls="--", lw=1.0, zorder=1)
        axi.axvline(1.00, color=COL_COLL,  ls=":",  lw=1.2, zorder=1)

        halo3 = [pe.withStroke(linewidth=2.2, foreground="white")]
        y_base = np.arange(len(corridors))
        for sk_suf, lbl, col, mk, yoff in scen_meta:
            sk = f"{prefix}_{sk_suf}"
            vals = [max(sc[sk][ck]["vc_dir1"], sc[sk][ck]["vc_dir2"]) for ck, _ in corridors]
            ys = y_base + yoff
            for idx_c, (yv, xv) in enumerate(zip(ys, vals)):
                if xv > 0.01:
                    axi.plot([0, xv], [yv, yv], color=col, lw=1.35, alpha=0.55, zorder=2)
                    axi.scatter(xv, yv, s=42, marker=mk, color=col, edgecolor="white", lw=0.65, zorder=4)
                    if sk_suf == "s1_Collapsed":
                        axi.text(xv + 0.018, yv, f"{xv:.3f}", va="center", ha="left", fontsize=6.1, fontweight="bold", color=col, path_effects=halo3, zorder=6)
                    elif sk_suf == "s0_Baseline":
                        axi.text(xv + 0.018, yv, f"{xv:.2f}", va="center", ha="left", fontsize=5.8, color="#475569", path_effects=halo3, zorder=6)
                    elif sk_suf in ("s2_Rebuild4L_g15", "s2B_Exp6L_g15") and idx_c == 0:
                        axi.text(xv + 0.018, yv, f"{xv:.2f}", va="center", ha="left", fontsize=5.8, color=col, path_effects=halo3, zorder=6)
                else:
                    axi.scatter(0.015, yv, s=28, marker="x", color=col, lw=1.0, zorder=4)
                    axi.text(0.04, yv, "Closed", va="center", fontsize=5.6, color=col, style="italic")

        if prefix == "P2":
            ht_p2 = max(sc["P2_s1_Collapsed"]["Harbor_Tunnel"]["vc_dir1"],
                        sc["P2_s1_Collapsed"]["Harbor_Tunnel"]["vc_dir2"])
            ht_noreb = max(sc["P1_s1_NoReb_g15"]["Harbor_Tunnel"]["vc_dir1"],
                           sc["P1_s1_NoReb_g15"]["Harbor_Tunnel"]["vc_dir2"])
            axi.annotate(f"HT V/C = {ht_p2:.3f}\n(+15% No Reb → {ht_noreb:.3f})",
                         xy=(ht_p2, 2 - 0.08), xytext=(0.91, 3.16),
                         fontsize=5.8, fontweight="bold", color=COL_COLL, ha="center",
                         bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=COL_COLL, lw=0.65, alpha=0.94),
                         arrowprops=dict(arrowstyle="->", color=COL_COLL, lw=0.85))

        axi.text(0.85, 1.015, "0.85 Warn", transform=axi.get_xaxis_transform(),
                 ha="center", va="bottom", fontsize=5.6, color="#92400E", fontweight="bold")
        axi.text(1.00, 1.015, "1.00 Sat.", transform=axi.get_xaxis_transform(),
                 ha="center", va="bottom", fontsize=5.6, color=COL_COLL, fontweight="bold")
        axi.set_yticks(y_base)
        axi.set_yticklabels([c[1] for c in corridors], fontsize=7.8, fontweight="bold")
        axi.set_xlim(0, 1.22)
        axi.set_ylim(-0.55, 3.55)
        axi.set_xlabel("Peak-Direction Volume-to-Capacity Ratio (V/C)")
        axi.grid(axis="y", visible=False)
        axi.set_title(ptitle, loc="left", fontsize=8.8, pad=16)

    ax_p1.invert_yaxis()
    plt.setp(ax_p2.get_yticklabels(), visible=False)
    lh = [Line2D([0], [0], color=col, marker=mk, ms=5.8, lw=1.4, label=lbl) for _, lbl, col, mk, _ in scen_meta]
    fig.legend(handles=lh, loc="upper center", bbox_to_anchor=(0.52, 0.945), ncol=4, fontsize=7.1, frameon=False)
    fig.subplots_adjust(top=0.835)

    # Panel (b): Ablation on Harbor Tunnel Peak V/C
    aon_ht_vc = max(master["aon_flow_vc_only"]["Harbor_Tunnel"]["vc_dir1"],
                    master["aon_flow_vc_only"]["Harbor_Tunnel"]["vc_dir2"])
    bpr_ht_vc = max(sc["P1_s1_PureBPR_Abl"]["Harbor_Tunnel"]["vc_dir1"],
                    sc["P1_s1_PureBPR_Abl"]["Harbor_Tunnel"]["vc_dir2"])
    ue1_ht_vc = max(sc["P1_s1_Collapsed"]["Harbor_Tunnel"]["vc_dir1"],
                    sc["P1_s1_Collapsed"]["Harbor_Tunnel"]["vc_dir2"])
    ue1_q = max(sc["P1_s1_Collapsed"]["Harbor_Tunnel"]["q_delay_dir1_min"],
                sc["P1_s1_Collapsed"]["Harbor_Tunnel"]["q_delay_dir2_min"])
    nr_ht_vc = max(sc["P1_s1_NoReb_g15"]["Harbor_Tunnel"]["vc_dir1"],
                   sc["P1_s1_NoReb_g15"]["Harbor_Tunnel"]["vc_dir2"])
    nr_q = max(sc["P1_s1_NoReb_g15"]["Harbor_Tunnel"]["q_delay_dir1_min"],
               sc["P1_s1_NoReb_g15"]["Harbor_Tunnel"]["q_delay_dir2_min"])

    d_4l = sc["P1_s2_Rebuild4L_g15"]["_global"]["TSTT_veh_hr"] - sc["P1_s1_NoReb_g15"]["_global"]["TSTT_veh_hr"]
    d_6l = sc["P1_s2B_Exp6L_g15"]["_global"]["TSTT_veh_hr"] - sc["P1_s2_Rebuild4L_g15"]["_global"]["TSTT_veh_hr"]

    methods = ["Naïve AON\n(No Feedback)", "Pure BPR\n(P1 s=1)", "BFW+Akçelik\n(P1 s=1)", "BFW+Akçelik\n(P1 +15% No Reb)"]
    vcs = [aon_ht_vc, bpr_ht_vc, ue1_ht_vc, nr_ht_vc]
    mcols = ["#94A3B8", COL_BPR, COL_COLL, "#8B1D1D"]
    extras = ["0 queue\n(unreal.)", "0.00 min\nqueue", f"+{ue1_q:.2f} min\nqueue", f"+{nr_q:.2f} min\nqueue"]
    xm = np.arange(len(methods))
    bars = ax_b.bar(xm, vcs, width=0.56, color=mcols, edgecolor="white", lw=0.7, zorder=3)
    ax_b.axhline(1.0, color=COL_COLL, ls=":", lw=1.2, zorder=2)
    for b, v, extra in zip(bars, vcs, extras):
        ax_b.text(b.get_x() + b.get_width() / 2, v + 0.07, f"{v:.3f}\n{extra}",
                  ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#1E293B")
    ax_b.set_xticks(xm)
    ax_b.set_xticklabels(methods, fontsize=6.8)
    ax_b.set_ylim(0, max(vcs) * 1.32)
    ax_b.set_ylabel("Harbor Tunnel Peak V/C (Zero Baseline)")
    ax_b.grid(axis="x", visible=False)
    ax_b.text(
        0.98, 0.94,
        f"ΔTSTT (P1, +15% growth):\n• 4L saves {d_4l:,.0f} veh-hr/h\n• 6L extra gain {d_6l:+.1f} veh-hr/h ≈ 0",
        transform=ax_b.transAxes, ha="right", va="top", fontsize=6.1, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=0.6)
    )
    ax_b.set_title("(b) Ablation: AON vs. Pure BPR vs. BFW+Akçelik", loc="left", fontsize=8.8, pad=6)

    # Panel (c): 4.5-Year Reconstruction Cumulative Delay Cost
    ci = master["construction_4_5yr_impact"]
    yrs = np.linspace(0, 4.5, 46)
    cum_base = yrs * ci["annual_time_cost_MUSD"]
    cum_fast = np.minimum(yrs, 3.5) * ci["annual_time_cost_MUSD"]
    cum_45 = ci["cumulative_4_5yr_cost_MUSD"]
    save_1y = ci["saving_per_1yr_faster_rebuild_MUSD"]

    ax_c.fill_between(yrs, cum_fast, cum_base, color=COL_4L, alpha=0.22, label=f"1-Yr Faster Saves ${save_1y:.1f}M")
    ax_c.plot(yrs, cum_base, color=COL_COLL, lw=2.3, label="Baseline Rebuild (4.5 yr)")
    ax_c.plot(yrs, cum_fast, color=COL_4L,   lw=2.0, ls="--", label="Accelerated Rebuild (3.5 yr)")
    ax_c.scatter([4.5], [cum_45], s=55, color=COL_COLL, edgecolor="white", lw=0.8, zorder=5)
    ax_c.scatter([3.5], [3.5 * ci["annual_time_cost_MUSD"]], s=48, color=COL_4L, edgecolor="white", lw=0.8, zorder=5)

    ax_c.annotate(
        f"${cum_45:.1f}M\n({ci['annual_extra_delay_M_veh_hr']*4.5:.2f}M veh-hr)",
        (4.5, cum_45), xytext=(-14, -44), textcoords="offset points",
        ha="right", fontsize=6.6, fontweight="bold", color=COL_COLL,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=COL_COLL, lw=0.6),
        arrowprops=dict(arrowstyle="-", color=COL_COLL, lw=0.7)
    )
    ax_c.annotate(
        f"−${save_1y:.1f}M saved",
        (4.15, 0.5 * (cum_45 + 3.5 * ci["annual_time_cost_MUSD"]) - 6),
        xytext=(2.85, cum_45 * 0.96), ha="center", fontsize=6.3, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.14", fc="#ECFDF5", ec=COL_4L, lw=0.5),
        arrowprops=dict(arrowstyle="->", color=COL_4L, lw=0.9)
    )
    ax_c.set_xlim(0, 4.75)
    ax_c.set_ylim(0, cum_45 * 1.24)
    ax_c.set_xlabel("Years Since Bridge Collapse (1,068 equiv. peak hrs/yr @ $30/veh-hr)")
    ax_c.set_ylabel("Cumulative System Delay Cost ($M)")
    ax_c.legend(loc="upper left", fontsize=6.5, frameon=True, framealpha=0.94, edgecolor="#CBD5E1")
    ax_c.set_title("(c) 4.5-Year Reconstruction Delay Cost", loc="left", fontsize=8.8, pad=6)

    fig.suptitle("Fig. 3  Corridor Saturation, Ablation & Rebuild Cost",
                 fontsize=10.8, fontweight="bold", y=0.99, color="#0F172A")
    save_all(fig, "fig3_scenarios_ablation_cost")


# ---------------------------------------------------------------------------
# Figure 4 — Stakeholder Equity & Urban Safety Impacts
# ---------------------------------------------------------------------------
def build_fig4(master):
    s1 = master["stakeholder_kpis_P1_s1_vs_s0"]
    s2 = master["stakeholder_kpis_P2_s1_vs_s0"]

    rows = [
        ("City Residents:\nPort Jobs (Z3↔Z1)",
         s1["City_Residents"]["Z3_Z1_port_job_min"] - s1["City_Residents"]["Z3_Z1_delta_min"],
         s1["City_Residents"]["Z3_Z1_port_job_min"],
         s1["City_Residents"]["Z3_Z1_delta_pct"],
         s2["City_Residents"]["Z3_Z1_delta_pct"]),
        ("Port Shipping &\nLocal Businesses",
         s1["Port_Shipping_Local_Biz"]["avg_port_corridor_min"] - s1["Port_Shipping_Local_Biz"]["delta_min"],
         s1["Port_Shipping_Local_Biz"]["avg_port_corridor_min"],
         s1["Port_Shipping_Local_Biz"]["delta_pct"],
         s2["Port_Shipping_Local_Biz"]["delta_pct"]),
        ("Passthrough\n(I-95/895 Z9↔Z10)",
         s1["Passthrough_Travelers"]["Z9_Z10_avg_min"] - s1["Passthrough_Travelers"]["delta_min"],
         s1["Passthrough_Travelers"]["Z9_Z10_avg_min"],
         s1["Passthrough_Travelers"]["delta_pct"],
         s2["Passthrough_Travelers"]["delta_pct"]),
        ("Tourists\n(Gateways↔CBD)",
         s1["Tourists"]["gateway_to_CBD_min"] - s1["Tourists"]["delta_min"],
         s1["Tourists"]["gateway_to_CBD_min"],
         s1["Tourists"]["delta_pct"],
         s2["Tourists"]["delta_pct"]),
        ("Suburban\nCommuters",
         s1["Suburban_Commuters"]["avg_commute_min"] - s1["Suburban_Commuters"]["delta_min"],
         s1["Suburban_Commuters"]["avg_commute_min"],
         s1["Suburban_Commuters"]["delta_pct"],
         s2["Suburban_Commuters"]["delta_pct"]),
    ]

    fig = plt.figure(figsize=(12.2, 6.2))
    gs = GridSpec(3, 2, width_ratios=[1.25, 1.0], wspace=0.28, hspace=0.55)
    ax_a  = fig.add_subplot(gs[:, 0])
    ax_b1 = fig.add_subplot(gs[0, 1])
    ax_b2 = fig.add_subplot(gs[1, 1])
    ax_b3 = fig.add_subplot(gs[2, 1])

    # Panel (a): Dumbbell plot
    ys = np.arange(len(rows))
    for i, (lbl, t0, t1, pct1, pct2) in enumerate(rows):
        col = COL_COLL if pct1 >= 40 else (COL_AMBER if pct1 >= 5 else COL_BASE)
        ax_a.plot([t0, t1], [i, i], color=col, lw=3.2, solid_capstyle="round", alpha=0.85, zorder=3)
        ax_a.scatter(t0, i, s=68, color=COL_BASE, edgecolor="white", lw=1.0, zorder=5,
                     label="s=0 Baseline (min)" if i == 0 else None)
        ax_a.scatter(t1, i, s=78, color=COL_COLL, edgecolor="white", lw=1.0, zorder=6,
                     label="s=1 Collapsed (min)" if i == 0 else None)
        dm = t1 - t0
        ax_a.text(t0 - 0.50, i, f"{t0:.1f}", ha="right", va="center", fontsize=6.8, color="#334155")
        ax_a.text(t1 + 0.50, i, f"{t1:.1f}  (+{dm:.1f}m / +{pct1:.1f}%)\nP2: +{pct2:.1f}%",
                  ha="left", va="center", fontsize=6.4, fontweight="bold",
                  color=COL_COLL if pct1 >= 40 else "#1E293B", linespacing=1.18)

    ax_a.set_yticks(ys)
    ax_a.set_yticklabels([r[0] for r in rows], fontsize=8.0, fontweight="bold")
    ax_a.invert_yaxis()
    ax_a.set_xlim(9.5, 38.5)
    ax_a.set_xlabel("Average Trip Travel Time (min, P1 Observed Peak)")
    ax_a.grid(axis="y", visible=False)
    ax_a.legend(loc="lower right", fontsize=7.2, frameon=True, framealpha=0.94, edgecolor="#CBD5E1")
    ax_a.set_title("(a) Stakeholder Burden (s=0 → s=1, P1 & P2)", loc="left", fontsize=9.0, pad=7)

    # Panel (b1): Urban arterial congestion & transit exposure
    g0 = master["scenarios"]["P1_s0_Baseline"]["_global"]
    g1 = master["scenarios"]["P1_s1_Collapsed"]["_global"]
    bus1 = master["bus_exposure_P1"]["s1"]
    km0, km1 = g0["CityCore_Congested_km_gt085"], g1["CityCore_Congested_km_gt085"]
    ax_b1.barh([0, 1], [km0, km1], height=0.52, color=[COL_4L, COL_COLL], edgecolor="white")
    ax_b1.text(km0 + 2.0, 0, f"{km0:.1f} km", va="center", fontsize=7.0, fontweight="bold", color="#065F46")
    ax_b1.text(km1 + 2.2, 1, f"{km1:.1f} km (+{km1-km0:.1f}, +{(km1-km0)/km0*100:.1f}%)", va="center",
               fontsize=6.5, fontweight="bold", color=COL_COLL)
    ax_b1.text(
        0.99, 0.94,
        f"Degraded stops (≤100 m): {bus1['stops_within_100m_degraded']}\n"
        f"{bus1['ridership_within_100m_degraded']:,} riders · {bus1['routes_within_100m_degraded']} routes",
        transform=ax_b1.transAxes, ha="right", va="top", fontsize=5.5, color="#7F1D1D",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec="#FECACA", lw=0.6)
    )
    ax_b1.set_yticks([0, 1]); ax_b1.set_yticklabels(["s=0 Base", "s=1 Coll."], fontsize=7.3, fontweight="bold")
    ax_b1.invert_yaxis()
    ax_b1.set_xlim(0, 238)
    ax_b1.set_xlabel("City Core Arterial Length with V/C > 0.85 (km)", fontsize=7.2)
    ax_b1.grid(axis="y", visible=False)
    ax_b1.set_title("(b1) Arterial Congestion & Transit Exposure (P1)", loc="left", fontsize=8.1, pad=4)

    # Panel (b2): Level-I trauma access & hospital switch
    emg = master["emergency_access_P1"]
    zs = ["Z1\n(Port E.)", "Z2\n(South)", "Z3\n(Brooklyn)"]
    zkeys = ["Z1", "Z2", "Z3"]
    ye = np.arange(3)
    for i, zk in enumerate(zkeys):
        u0, u1 = emg["s0"][zk]["to_UMMC_min"], emg["s1"][zk]["to_UMMC_min"]
        j0, j1 = emg["s0"][zk]["to_JHH_min"],  emg["s1"][zk]["to_JHH_min"]
        ax_b2.plot([u0, u1], [i - 0.14, i - 0.14], color=COL_COLL, lw=2.0, zorder=3)
        ax_b2.scatter(u0, i - 0.14, s=34, color="white", edgecolor=COL_COLL, lw=1.2, zorder=5,
                      label="UMMC (s=0 → s=1)" if i == 0 else None)
        ax_b2.scatter(u1, i - 0.14, s=36, color=COL_COLL, edgecolor="white", lw=0.5, zorder=6)
        ax_b2.plot([j0, j1], [i + 0.14, i + 0.14], color=COL_COMP, lw=2.0, zorder=3)
        ax_b2.scatter(j0, i + 0.14, s=34, color="white", edgecolor=COL_COMP, lw=1.2, zorder=5,
                      label="JHH (s=0 → s=1)" if i == 0 else None)
        ax_b2.scatter(j1, i + 0.14, s=36, color=COL_COMP, edgecolor="white", lw=0.5, zorder=6)
        if zk == "Z1":
            ax_b2.annotate(
                f"UMMC +{u1-u0:.1f}m →\nswitches to JHH!",
                xy=(u1, i - 0.14), xytext=(31.2, 0.80),
                fontsize=5.5, fontweight="bold", color=COL_COLL, ha="center",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=COL_COLL, lw=0.55),
                arrowprops=dict(arrowstyle="->", color=COL_COLL, lw=0.8)
            )
    ax_b2.set_yticks(ye); ax_b2.set_yticklabels(zs, fontsize=7.1, fontweight="bold")
    ax_b2.invert_yaxis()
    ax_b2.set_xlim(6, 36.8)
    ax_b2.set_xlabel("Emergency Travel Time to Level-I Trauma (min)", fontsize=7.2)
    ax_b2.grid(axis="y", visible=False)
    ax_b2.legend(loc="lower right", fontsize=6.1, frameon=True, framealpha=0.92, edgecolor="#CBD5E1")
    ax_b2.set_title("(b2) Trauma Access & Hospital Switch", loc="left", fontsize=8.1, pad=4)

    # Panel (b3): Restricted freight bus ridership exposure (dynamic counts & stops)
    fr = master["freight_option_A"]
    u12 = fr["unregulated_tunnel_banned_Z1_to_Z2"]
    u21 = fr["unregulated_tunnel_banned_Z2_to_Z1"]
    c12 = fr["normal_car_detour_Z1_to_Z2"]
    cp  = fr["compliant_I695W_Z1_to_Z2"]
    h_lbls = ["Unreg. Z1→Z2", "Unreg. Z2→Z1", "Car Z1→Z2", "Compl. I-695 W"]
    h_vals = [u12["exposed_bus_ridership"], u21["exposed_bus_ridership"], c12["exposed_bus_ridership"], cp["exposed_bus_ridership"]]
    h_st   = [u12["exposed_bus_stops"],     u21["exposed_bus_stops"],     c12["exposed_bus_stops"],     cp["exposed_bus_stops"]]
    h_cols = [COL_UNREG, "#E06666", COL_AMBER, COL_COMP]
    bh = ax_b3.barh(np.arange(4), np.array(h_vals) / 1000.0, height=0.58, color=h_cols, edgecolor="white")
    for b, v, st in zip(bh, h_vals, h_st):
        txt = f"{v:,} riders ({st} stops)" if v > 0 else "0 riders (0 city stops)"
        ax_b3.text(b.get_width() + 0.35, b.get_y() + b.get_height() / 2, txt,
                   va="center", fontsize=6.2, fontweight="bold", color="#1E293B")
    ax_b3.set_yticks(np.arange(4)); ax_b3.set_yticklabels(h_lbls, fontsize=6.9, fontweight="bold")
    ax_b3.invert_yaxis()
    ax_b3.set_xlim(0, 23.5)
    ax_b3.set_xlabel("Bus Ridership Within 100 m of Route (k riders, Rider_Tota)", fontsize=7.0)
    ax_b3.grid(axis="y", visible=False)
    ax_b3.set_title("(b3) Restricted Freight Bus Exposure", loc="left", fontsize=8.1, pad=4)

    fig.suptitle("Fig. 4  Stakeholder Equity & Urban Safety Impacts",
                 fontsize=10.8, fontweight="bold", y=0.995, color="#0F172A")
    save_all(fig, "fig4_stakeholder_safety")


# ---------------------------------------------------------------------------
# Figure 5 — Calibration Validation & 7-Factor Sensitivity
# ---------------------------------------------------------------------------
def build_fig5(master, t1, t4):
    fig = plt.figure(figsize=(13.4, 6.0))
    gs = GridSpec(1, 2, width_ratios=[1.18, 1.88], wspace=0.42)
    gs_r = gs[0, 1].subgridspec(1, 2, width_ratios=[1.12, 0.72], wspace=0.07)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs_r[0, 0])
    ax3 = fig.add_subplot(gs_r[0, 1], sharey=ax2)

    groups = [
        ("cal", "C", "o", COL_NAVY,  54, "Cal — Counted (C, n=8)"),
        ("cal", "F", "s", COL_4L,    58, "Cal — Harbor F (n=4)"),
        ("val", "C", "^", COL_COLL,  62, "Val — Counted (C, n=2)"),
        ("val", "F", "D", COL_AMBER, 58, "Val — Factored (F, n=3)"),
    ]
    for grp, cf, mk, col, sz, lbl in groups:
        sub = t1[(t1["Group"] == grp) & (t1["C_or_F"] == cf)]
        ax1.scatter(sub["Obs_Bi"], sub["Mod_Bi"], s=sz, marker=mk, color=col,
                    edgecolor="white", lw=0.75, zorder=4, label=lbl)

    lim = max(t1["Obs_Bi"].max(), t1["Mod_Bi"].max()) * 1.12
    xs = np.linspace(0, lim, 100)
    ax1.fill_between(xs, xs * 0.90, xs * 1.10, color="#CBD5E1", alpha=0.35, label="±10% Band", zorder=1)
    ax1.plot(xs, xs, color="#0F172A", lw=1.1, ls="-", label="y = x", zorder=2)

    offs = {
        "T0006":   (7,  -11, "left"),
        "T0007":   (-14, 15, "right"),
        "B240124": (-14,  8, "right"),
        "T0004":   (7,  -10, "left"),
        "B240006": (-6, -11, "right"),
        "P0076":   (7,   -9, "left"),
        "B240123": (8,   -9, "left"),
        "P0078":   (6,  -11, "left"),
        "P0032":   (-8,   8, "right"),
        "B1103":   (10, -14, "left"),
        "BC044":   (-7,   7, "right"),
    }
    leader_ids = {"T0007", "B240124", "B1103", "P0032"}
    for r in t1.itertuples():
        if r.Station_ID in offs:
            ox, oy, ha = offs[r.Station_ID]
            ax1.annotate(
                r.Station_ID, (r.Obs_Bi, r.Mod_Bi),
                xytext=(ox, oy), textcoords="offset points", ha=ha,
                fontsize=5.9, color="#1E293B",
                fontweight="bold" if r.Station_ID in ("T0006", "T0007", "B1103", "P0032", "BC044") else "normal",
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.48) if r.Station_ID in leader_ids else None
            )

    ns = master["network_stats"]
    ax1.text(
        0.03, 0.97,
        f"Harbor 4 MAPE = {ns['cal_harbor4_mape_pct']:.2f}%\n"
        f"All 12 Cal MAPE = {ns['cal_mape_pct']:.2f}%\n"
        f"Mainline Val (n=4) = {ns['val_mainline4_mape_pct']:.2f}%",
        transform=ax1.transAxes, fontsize=6.4, fontweight="bold", va="top", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=COL_NAVY, lw=0.65, alpha=0.94)
    )
    ax1.set_xlim(0, lim); ax1.set_ylim(0, lim)
    ax1.set_xlabel("Observed Peak Bidirectional Flow (AADT×K, veh/h)")
    ax1.set_ylabel("Modeled Equilibrium Flow (veh/h)")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.80), fontsize=6.0, frameon=True, framealpha=0.92, edgecolor="#CBD5E1")
    ax1.set_title("(a) ODME Calibration & Held-Out Validation", loc="left", fontsize=9.0, pad=7)

    # Lower-right residual inset: Bi-dir vs Major-dir error (%)
    ax_res = inset_axes(ax1, width="43%", height="24%", loc="lower right",
                        bbox_to_anchor=(-0.02, 0.11, 1.0, 1.0), bbox_transform=ax1.transAxes, borderpad=0)
    r_ids = ["T0006", "T0007", "T0004", "B240006", "B1113", "P0076"]
    r_df = t1.set_index("Station_ID").loc[r_ids]
    xr = np.arange(len(r_ids))
    ax_res.bar(xr - 0.19, r_df["Err_Bi_Pct"], width=0.36, color=COL_BASE, label="Bi-dir")
    ax_res.bar(xr + 0.19, r_df["Err_Maj_Pct"], width=0.36, color=COL_COLL, label="Major-dir")
    ax_res.axhline(0, color="#0F172A", lw=0.6)
    ax_res.set_xticks(xr); ax_res.set_xticklabels(["KB", "FMT", "HT", "HAN", "695W", "I83N"], fontsize=4.8)
    ax_res.set_ylim(-28, 12)
    ax_res.tick_params(axis="y", labelsize=5.0, pad=1)
    ax_res.tick_params(axis="x", pad=1.5)
    ax_res.grid(axis="x", visible=False)
    ax_res.legend(loc="lower left", fontsize=4.7, frameon=False, ncol=2)
    ax_res.set_title("Bi vs. Dir Error (%)", fontsize=5.5, fontweight="bold", pad=1.5)
    ax_res.set_facecolor("#FFFFFF")
    for sp in ax_res.spines.values():
        sp.set_visible(True); sp.set_edgecolor("#64748B"); sp.set_linewidth(0.55)

    # Panel (b): 7-Factor Sensitivity Tornado (11 runs)
    base_dt = float(t4.loc[0, "Z1_Z2_Delta_Min"])
    sub = t4.iloc[1:].copy()
    sub["diff"] = sub["Z1_Z2_Delta_Min"] - base_dt
    sub = sub.sort_values("Z1_Z2_Delta_Min").reset_index(drop=True)
    LABEL_MAP = {
        "1. AAWDT×K Weekday Basis":      "1. AAWDT×K Weekday",
        "2a. Tunnel Cap (7400/3500)":    "2a. Tunnel Cap (7400/3500)",
        "2b. City Primary Cap 850":      "2b. City Signal Cap 850",
        "3a. Queue Window T=0.5 h":      "3a. Queue Dur. T=0.5 h",
        "3b. Stiffer BPR (α=0.25, β=5)": "3b. Stiffer BPR (0.25, 5)",
        "4a. Gravity Prior β=0.035":     "4a. Gravity β=0.035",
        "4b. Gravity Prior β=0.080":     "4b. Gravity β=0.080",
        "5a. South Ring Length −15%":    "5a. South Ring −15%",
        "5b. South Ring Length +15%":    "5b. South Ring +15%",
        "6a. Post-Collapse Demand −5%":  "6a. Demand −5%",
        "6b. Post-Collapse Demand −10%": "6b. Demand −10%",
    }
    short_case = [LABEL_MAP.get(c, c) for c in sub["Case"]]
    y2 = np.arange(len(sub))
    ax2.barh(y2, sub["diff"], left=base_dt, height=0.60,
             color=[COL_COLL if v >= base_dt else COL_BASE for v in sub["Z1_Z2_Delta_Min"]],
             edgecolor="white", lw=0.5, alpha=0.90)
    ax2.axvline(base_dt, color=COL_NAVY, lw=1.4, ls="--", label=f"v5.2 Base (+{base_dt:.2f}m)")
    for i, v in enumerate(sub["Z1_Z2_Delta_Min"]):
        off = 0.14 if v >= base_dt else -0.14
        ax2.text(v + off, i, f"+{v:.1f}m", va="center", ha="left" if v >= base_dt else "right",
                 fontsize=6.3, fontweight="bold", color="#1E293B")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(short_case, fontsize=6.9, fontweight="bold")
    ax2.set_xlim(28.8, 37.3)
    ax2.set_xlabel("Cross-Harbor Detour Δt (Z1↔Z2, min)")
    ax2.grid(axis="y", visible=False)
    ax2.legend(loc="lower right", fontsize=6.5, frameon=True, framealpha=0.94, edgecolor="#CBD5E1")
    ax2.set_title("(b) 7-Factor Sensitivity Tornado (11 Runs)", loc="left", fontsize=9.0, pad=7)

    # Panel (c): Aligned Multi-Metric Heatmap Matrix
    cols_hm = ["ΔTSTT\n(%)", "FMT\nMax V/C", "HT\nMax V/C"]
    vals_dtstt = sub["Delta_TSTT_pct"].values
    vals_fmt   = sub["FMT_Max_VC"].values
    vals_ht    = sub["HT_Max_VC"].values

    norm_tstt = TwoSlopeNorm(vmin=-12.0, vcenter=0.0, vmax=12.0)
    norm_vc   = Normalize(vmin=0.68, vmax=1.02)

    ax3.set_xlim(-0.5, 2.5)
    ax3.set_ylim(-0.5, len(sub) - 0.5)
    ax3.grid(False)
    for i in range(len(sub)):
        v0 = vals_dtstt[i]
        c0 = CMAP_DV(norm_tstt(v0))
        ax3.add_patch(mpatches.Rectangle((-0.47, i - 0.44), 0.94, 0.88, facecolor=c0, edgecolor="white", lw=0.8))
        ax3.text(0, i, f"{v0:+.1f}%", ha="center", va="center", fontsize=6.2, fontweight="bold",
                 color="white" if abs(v0) > 7.5 else "#0F172A")
        v1 = vals_fmt[i]
        c1 = CMAP_ROMA_R(norm_vc(v1))
        ax3.add_patch(mpatches.Rectangle((0.53, i - 0.44), 0.94, 0.88, facecolor=c1, edgecolor="white", lw=0.8))
        ax3.text(1, i, f"{v1:.3f}", ha="center", va="center", fontsize=6.2, fontweight="bold",
                 color="white" if (v1 > 0.94 or v1 < 0.74) else "#0F172A")
        v2 = vals_ht[i]
        c2 = CMAP_ROMA_R(norm_vc(v2))
        ax3.add_patch(mpatches.Rectangle((1.53, i - 0.44), 0.94, 0.88, facecolor=c2, edgecolor="white", lw=0.8))
        ax3.text(2, i, f"{v2:.3f}", ha="center", va="center", fontsize=6.2, fontweight="bold",
                 color="white" if (v2 > 0.94 or v2 < 0.74) else "#0F172A")

    ax3.set_xticks([0, 1, 2])
    ax3.set_xticklabels(cols_hm, fontsize=7.0, fontweight="bold")
    ax3.xaxis.tick_top()
    plt.setp(ax3.get_yticklabels(), visible=False)
    ax3.tick_params(length=0)
    for sp in ax3.spines.values():
        sp.set_visible(False)
    ax3.set_xlabel("Red = Higher Stress | Blue = Relief", fontsize=6.0, color="#64748B", labelpad=5)
    ax3.set_title("(c) Multi-Metric Matrix", loc="left", fontsize=9.0, pad=26)

    fig.suptitle("Fig. 5  Calibration Validation & 7-Factor Sensitivity",
                 fontsize=10.8, fontweight="bold", y=1.01, color="#0F172A")
    save_all(fig, "fig5_calibration_sensitivity")


def main():
    print("Loading v5.2 results and cleaned OSM/Bus CSVs...")
    master, fcoords, ediff, od1, t1, t2, t3, t4, nd, ed, bs = load_data()
    build_fig1(master, ediff, nd, ed, od1)
    build_fig2(master, fcoords, nd, ed, bs)
    build_fig3(master)
    build_fig4(master)
    build_fig5(master, t1, t4)
    print("DONE! All 5 O-Prize vector figures exported to:", OUT_DIR)


if __name__ == "__main__":
    main()
