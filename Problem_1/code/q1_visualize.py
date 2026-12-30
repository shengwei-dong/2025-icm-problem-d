# -*- coding: utf-8 -*-
"""
2025 ICM Problem D — Question 1 Publication-Grade Vector Figures (v5.1)
Reads:  ../results/ and ../../cleaned_data/
Writes: ../figures/  (Vector .svg + Vector .pdf + 300-DPI .png for every figure!)
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROB_DIR = os.path.dirname(CODE_DIR)
ROOT_DIR = os.path.dirname(PROB_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "cleaned_data")
RES_DIR  = os.path.join(PROB_DIR, "results")
FIG_DIR  = os.path.join(PROB_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "svg.fonttype": "none",     # Keep text crisp and editable in vector SVG
    "pdf.fonttype": 42,         # TrueType embedded fonts in vector PDF
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

NAVY   = "#1B365D"
RED    = "#C82333"
ORANGE = "#E07A2F"
TEAL   = "#2A9D8F"
PURPLE = "#6F42C1"
BLUE   = "#2B6CB0"
GRAY   = "#7A869A"

ZONES_XY = {
    "Z1\nPort East": (-76.500, 39.255),
    "Z2\nSouth/I-97": (-76.582, 39.205),
    "Z3\nBrooklyn": (-76.602, 39.233),
    "Z4\nCBD": (-76.615, 39.291),
    "Z5\nW. Balt.": (-76.654, 39.297),
    "Z6\nE. Balt.": (-76.577, 39.294),
    "Z7\nTowson": (-76.604, 39.375),
    "Z8\nArbutus": (-76.716, 39.272),
    "Z9\nNE Gate": (-76.480, 39.370),
    "Z10\nSW Gate": (-76.705, 39.228),
}


def save_vector_and_png(fig, stem):
    """Save lossless vector SVG + PDF (for LaTeX/Word/AI) plus 300 DPI PNG (for GitHub preview)."""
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


def plot_fig1(master, ediff, nd, ed):
    nm = nd.set_index("osmid")[["x", "y"]].to_dict("index")
    nm[-1] = {"x": -76.532, "y": 39.209}; nm[-2] = {"x": -76.632, "y": 39.202}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.8))

    keep_hw = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link", "tertiary"}
    bg = ed[(~ed["is_closed_access"]) & ed["highway_clean"].isin(keep_hw)]
    segs_bg = [[(nm[int(u)]["x"], nm[int(u)]["y"]), (nm[int(v)]["x"], nm[int(v)]["y"])] for u, v in zip(bg["u"], bg["v"])]
    hw_bg = bg[bg["highway_clean"] == "motorway"]
    segs_hw = [[(nm[int(u)]["x"], nm[int(u)]["y"]), (nm[int(v)]["x"], nm[int(v)]["y"])] for u, v in zip(hw_bg["u"], hw_bg["v"])]

    # Panel A
    ax1.add_collection(LineCollection(segs_bg, colors="#D7DCE2", linewidths=0.45, zorder=1))
    ax1.add_collection(LineCollection(segs_hw, colors="#7E8FA6", linewidths=1.35, zorder=2))
    stitches = [
        (2700205168, 49473041), (268094742, 37707505), (3219333344, 649805776), (649805924, 2723685986),
        (37850982, 1931024008), (49452282, 37355413), (4453501435, 649805776), (649805924, 49394161),
        (37558356, 49431788), (49540946, 968161630),
    ]
    ax1.add_collection(LineCollection([[(nm[u]["x"], nm[u]["y"]), (nm[v]["x"], nm[v]["y"])] for u, v in stitches], colors=ORANGE, linewidths=2.8, zorder=4))
    ax1.add_collection(LineCollection([[(nm[11763173297]["x"], nm[11763173297]["y"]), (-76.532, 39.209)]], colors=RED, linewidths=3.5, zorder=6))
    ax1.add_collection(LineCollection([[(-76.532, 39.209), (-76.632, 39.202)], [(-76.632, 39.202), (nm[37384740]["x"], nm[37384740]["y"])]], colors=PURPLE, linewidths=2.6, linestyles="--", zorder=5))
    ax1.add_collection(LineCollection([[(-76.532, 39.209), (nm[49506791]["x"], nm[49506791]["y"])]], colors=TEAL, linewidths=2.0, linestyles=":", zorder=5))
    cl = ed[ed["is_closed_access"] & ed["ref_clean"].fillna("").str.contains("695")]
    ax1.add_collection(LineCollection([[(nm[int(u)]["x"], nm[int(u)]["y"]), (nm[int(v)]["x"], nm[int(v)]["y"])] for u, v in zip(cl["u"], cl["v"])], colors=RED, linewidths=2.6, linestyles="--", zorder=5))

    for zlbl, (zx, zy) in ZONES_XY.items():
        ax1.scatter(zx, zy, s=70, color=NAVY, edgecolor="white", linewidth=1.2, zorder=7)
        ax1.text(zx + 0.004, zy + 0.003, zlbl, fontsize=7.8, fontweight="bold", color=NAVY,
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E0", alpha=0.88), zorder=8)
    ax1.scatter([-76.532, -76.632], [39.209, 39.202], s=65, marker="D", color=PURPLE, edgecolor="white", zorder=7)
    ax1.annotate("v_HP\n(Hawkins Pt)", (-76.532, 39.209), xytext=(-76.515, 39.193), fontsize=7.5, color=PURPLE, fontweight="bold", arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.9))
    ax1.annotate("v_I97\n(I-695/I-97)", (-76.632, 39.202), xytext=(-76.665, 39.191), fontsize=7.5, color=PURPLE, fontweight="bold", arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.9))

    leg1 = [
        Line2D([0],[0], color="#7E8FA6", lw=1.6, label="Existing Motorways"),
        Line2D([0],[0], color=RED, lw=3.0, label="Key Bridge Span & Closed I-695 (14 edges)"),
        Line2D([0],[0], color=ORANGE, lw=2.8, label="City-County Boundary Stitches (10 edges)"),
        Line2D([0],[0], color=PURPLE, lw=2.4, ls="--", label="Virtual South I-695 Closure (v_HP–v_I97)"),
        Line2D([0],[0], color=TEAL, lw=2.0, ls=":", label="MD 173 Industrial Link (35 mph, 900 cap)"),
    ]
    ax1.legend(handles=leg1, loc="upper left", fontsize=7.8, frameon=True, framealpha=0.94)
    ax1.set_xlim(-76.76, -76.43); ax1.set_ylim(39.185, 39.435)
    ax1.set_xlabel("Longitude"); ax1.set_ylabel("Latitude")
    ax1.set_title("(a) Reconstructed Baltimore Drive Network (v5.1) & 10 Zones")
    ax1.grid(alpha=0.2)

    # Panel B
    ax2.add_collection(LineCollection(segs_bg, colors="#E6E9EE", linewidths=0.4, zorder=1))
    sig = ediff[ediff["delta_flow"].abs() > 80].copy()
    dec = sig[sig["delta_flow"] < 0]; inc = sig[sig["delta_flow"] > 0].sort_values("delta_flow")
    if len(dec):
        ax2.add_collection(LineCollection([[(r.x_u, r.y_u), (r.x_v, r.y_v)] for r in dec.itertuples()], colors=BLUE, linewidths=np.clip(np.abs(dec["delta_flow"])/600.0, 0.9, 4.2), alpha=0.85, zorder=3))
    if len(inc):
        cols_i = [plt.cm.YlOrRd(v) for v in np.clip(inc["delta_flow"]/2200.0, 0.25, 1.0)]
        ax2.add_collection(LineCollection([[(r.x_u, r.y_u), (r.x_v, r.y_v)] for r in inc.itertuples()], colors=cols_i, linewidths=np.clip(inc["delta_flow"]/550.0, 0.9, 4.5), alpha=0.92, zorder=4))

    kb_bi = master["scenarios"]["P1_s0_Baseline"]["Key_Bridge"]["flow_bi"]
    ax2.annotate(f"Key Bridge Collapsed\n(-{kb_bi:,.0f} veh/h bi-dir)", (-76.526, 39.216), xytext=(-76.505, 39.193), fontsize=8.2, fontweight="bold", color=BLUE, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=BLUE, alpha=0.9), arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2))
    ax2.annotate("I-95 Fort McHenry &\nI-895 Harbor Tunnels\n(Major Surge)", (-76.578, 39.260), xytext=(-76.545, 39.318), fontsize=8.2, fontweight="bold", color=RED, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=RED, alpha=0.9), arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))
    ax2.annotate("South Ring / MD 173\n(Detour Bottleneck)", (-76.665, 39.233), xytext=(-76.752, 39.252), fontsize=8.0, fontweight="bold", color="#A61C1C", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#A61C1C", alpha=0.9), arrowprops=dict(arrowstyle="->", color="#A61C1C", lw=1.2))
    ax2.annotate("I-695 West Beltway\n(Ring Redistribution)", (-76.738, 39.315), xytext=(-76.755, 39.375), fontsize=8.0, fontweight="bold", color=ORANGE, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=ORANGE, alpha=0.9), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2))

    leg2 = [
        Line2D([0],[0], color=BLUE, lw=3.0, label="Flow Decrease (ΔV < -80 veh/h, Closed Corridor)"),
        Line2D([0],[0], color="#FD8D3C", lw=2.2, label="Moderate Surge (+80 to +800 veh/h)"),
        Line2D([0],[0], color=RED, lw=3.8, label="Severe Surge (> +800 veh/h, Tunnels & Spillover)"),
    ]
    ax2.legend(handles=leg2, loc="upper right", fontsize=7.8, frameon=True, framealpha=0.94)
    ax2.set_xlim(-76.76, -76.43); ax2.set_ylim(39.185, 39.435)
    ax2.set_xlabel("Longitude"); ax2.set_ylabel("Latitude")
    ax2.set_title("(b) Equilibrium Flow Redistribution After Collapse (ΔV = s=1 − s=0, P1)")
    ax2.grid(alpha=0.2)
    plt.tight_layout()
    save_vector_and_png(fig, "fig1_network_and_delta_flow")


def plot_fig2(master, fcoords, nd, ed, bs):
    nm = nd.set_index("osmid")[["x", "y"]].to_dict("index")
    bg = ed[(~ed["is_closed_access"]) & ed["highway_clean"].isin({"motorway","motorway_link","trunk","primary","secondary"})]
    segs_bg = [[(nm[int(u)]["x"], nm[int(u)]["y"]), (nm[int(v)]["x"], nm[int(v)]["y"])] for u, v in zip(bg["u"], bg["v"])]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    ax1.add_collection(LineCollection(segs_bg, colors="#DDE2E8", linewidths=0.5, zorder=1))
    bs_ok = bs[bs["dist_to_drive_node_m"] <= 200.0]
    ax1.scatter(bs_ok["X"], bs_ok["Y"], s=2.2, color="#94A3B8", alpha=0.30, zorder=2)

    styles = [
        ("base_12",  TEAL,   3.4, "-",  "Baseline via Key Bridge"),
        ("car_12",   ORANGE, 2.8, "--", "Regular Traffic (Tunnel Detour)"),
        ("unreg_12", PURPLE, 3.0, "-.", "Unregulated Tunnel-Banned (Surface Cut-through)"),
        ("comp_12",  RED,    3.2, "-",  "Compliant HazMat/Oversized (I-695 West Beltway)"),
    ]
    for key, col, lw, ls, lbl in styles:
        ax1.add_collection(LineCollection(fcoords[key], colors=col, linewidths=lw, linestyles=ls, zorder=4 if key != "comp_12" else 5))

    ax1.scatter([-76.500, -76.582], [39.255, 39.205], s=95, color=NAVY, edgecolor="white", linewidth=1.3, zorder=6)
    ax1.text(-76.495, 39.260, "Z1: Port East\n(Dundalk)", fontsize=8.5, fontweight="bold", color=NAVY, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=NAVY, alpha=0.9))
    ax1.text(-76.578, 39.190, "Z2: Hawkins Pt / I-97", fontsize=8.5, fontweight="bold", color=NAVY, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=NAVY, alpha=0.9))

    lh = [Line2D([0],[0], color=col, lw=lw, ls=ls, label=lbl) for _, col, lw, ls, lbl in styles]
    lh.append(Line2D([0],[0], marker="o", color="w", markerfacecolor="#94A3B8", markersize=5, label="Baltimore City Bus Stops"))
    ax1.legend(handles=lh, loc="upper left", fontsize=8.2, frameon=True, framealpha=0.95)
    ax1.set_xlim(-76.76, -76.44); ax1.set_ylim(39.185, 39.435)
    ax1.set_xlabel("Longitude"); ax1.set_ylabel("Latitude")
    ax1.set_title("(a) Cross-Harbor Detour Trajectories (Z1 Port East → Z2 South)")

    fr = master["freight_option_A"]
    cats = ["Baseline\n(Key Bridge)", "Regular Car\n(Tunnels)", "Unregulated\n(No-Tunnel)", "Compliant\n(I-695 West)"]
    dists = [fr["base_Z1_to_Z2"]["dist_km"], fr["normal_car_detour_Z1_to_Z2"]["dist_km"], fr["unregulated_tunnel_banned_Z1_to_Z2"]["dist_km"], fr["compliant_I695W_Z1_to_Z2"]["dist_km"]]
    times = [fr["base_Z1_to_Z2"]["time_min"], fr["normal_car_detour_Z1_to_Z2"]["time_min"], fr["unregulated_tunnel_banned_Z1_to_Z2"]["time_min"], fr["compliant_I695W_Z1_to_Z2"]["time_min"]]
    exps  = [fr["base_Z1_to_Z2"]["exposed_bus_stops"], fr["normal_car_detour_Z1_to_Z2"]["exposed_bus_stops"], fr["unregulated_tunnel_banned_Z1_to_Z2"]["exposed_bus_stops"], fr["compliant_I695W_Z1_to_Z2"]["exposed_bus_stops"]]

    x = np.arange(len(cats)); w = 0.27
    for bars in (ax2.bar(x-w, dists, width=w, color=NAVY, label="Route Distance (km)"),
                 ax2.bar(x,   times, width=w, color=ORANGE, label="Congested Time (min)"),
                 ax2.bar(x+w, exps,  width=w, color=PURPLE, label="Exposed City Bus Stops (#)")):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, h + 1.0, f"{h:.0f}" if h >= 10 else f"{h:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(cats, fontsize=8.8)
    ax2.set_ylabel("Distance (km) / Time (min) / Exposed Stops (#)")
    ax2.set_ylim(0, max(max(dists), max(times), max(exps)) * 1.22)
    ax2.legend(loc="upper left", fontsize=8.4)
    ax2.set_title("(b) Option A Freight Trade-Off: Distance vs. Community Safety Exposure")
    plt.tight_layout()
    save_vector_and_png(fig, "fig2_freight_detour_comparison")


def plot_fig3(master):
    sc = master["scenarios"]
    sel = [
        ("P1_s0_Baseline",      "s=0 Baseline",       TEAL),
        ("P1_s1_Collapsed",     "s=1 Collapsed (UE)", RED),
        ("P1_s1_PureBPR_Abl",   "s=1 Pure BPR Abl.",  GRAY),
        ("P1_s2_Rebuild4L_g15", "s=2 4L (+15%)",      BLUE),
        ("P1_s2B_Exp6L_g15",    "s=2B 6L (+15%)",     NAVY),
    ]
    corridors = [("Key_Bridge", "Key Bridge"), ("Fort_McHenry", "Fort McHenry\n(I-95)"), ("Harbor_Tunnel", "Harbor Tunnel\n(I-895)"), ("Hanover_St", "Hanover St\n(MD 2)")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8))

    x = np.arange(len(corridors)); w = 0.16
    for idx, (sk, slbl, col) in enumerate(sel):
        vals = [max(sc[sk][ck]["vc_dir1"], sc[sk][ck]["vc_dir2"]) for ck, _ in corridors]
        bars = ax1.bar(x + (idx - 2) * w, vals, width=w, color=col, label=slbl)
        for b, v in zip(bars, vals):
            if v > 0.01:
                ax1.text(b.get_x() + b.get_width()/2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax1.axhline(0.85, color=ORANGE, ls="--", lw=1.3, label="Congestion Warning (V/C = 0.85)")
    ax1.axhline(1.00, color=RED, ls=":", lw=1.5, label="Oversaturation Threshold (V/C = 1.00)")
    ax1.set_xticks(x); ax1.set_xticklabels([c[1] for c in corridors], fontsize=9.5)
    ax1.set_ylabel("Peak-Direction Volume-to-Capacity Ratio (V/C)")
    ax1.set_ylim(0, max(1.45, ax1.get_ylim()[1] * 1.15))
    ax1.legend(loc="upper right", fontsize=7.8, ncol=2)
    ax1.set_title("(a) Corridor Saturation (V/C) Across Scenarios (P1)")

    sc_keys = [
        ("P1_s0_Baseline",      "s=0\nBaseline"),
        ("P1_s1_Collapsed",     "s=1\nCollapsed\n(Akçelik)"),
        ("P1_s1_PureBPR_Abl",   "s=1\nCollapsed\n(Pure BPR)"),
        ("P1_s1_NoReb_g15",     "s=1 (+15%)\nNo Rebuild"),
        ("P1_s2_Rebuild4L_g15", "s=2 (+15%)\nOfficial 4L"),
        ("P1_s2B_Exp6L_g15",    "s=2B (+15%)\nPolicy 6L"),
    ]
    tstts = [sc[k]["_global"]["TSTT_veh_hr"] / 1000.0 for k, _ in sc_keys]
    ht_q  = [max(sc[k]["Harbor_Tunnel"]["q_delay_dir1_min"], sc[k]["Harbor_Tunnel"]["q_delay_dir2_min"]) for k, _ in sc_keys]
    x2 = np.arange(len(sc_keys))
    bars2 = ax2.bar(x2, tstts, width=0.56, color=[TEAL, RED, GRAY, "#8B0000", BLUE, NAVY], alpha=0.92, label="Total System Travel Time (k veh-hr/h)")
    for b, v in zip(bars2, tstts):
        ax2.text(b.get_x() + b.get_width()/2, v + 0.45, f"{v:.2f}k", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(x2); ax2.set_xticklabels([lbl for _, lbl in sc_keys], fontsize=8.3)
    ax2.set_ylabel("Total System Travel Time — TSTT (1,000 veh-hr / peak hr)", color=NAVY)
    ax2.set_ylim(22, max(tstts) * 1.14)

    ax2_r = ax2.twinx(); ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(x2, ht_q, color=ORANGE, marker="D", ms=6.5, lw=2.2, zorder=6, label="Harbor Tunnel Queue Delay (min)")
    for xi, qv in zip(x2, ht_q):
        y_off = -0.14 if xi == 3 else 0.08
        ax2_r.text(xi, qv + y_off, f"+{qv:.2f}m", ha="center", va=("top" if xi == 3 else "bottom"), fontsize=7.6, fontweight="bold", color="#9A4500",
                   bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=ORANGE, alpha=0.92), zorder=7)
    ax2_r.set_ylabel("Harbor Tunnel Peak Queue Delay (min)", color="#9A4500")
    ax2_r.set_ylim(-0.08, max(max(ht_q), 0.5) * 1.48); ax2_r.grid(False)
    h1, l1 = ax2.get_legend_handles_labels(); h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0)
    ax2.set_title("(b) System TSTT & Harbor Tunnel Queue Delay (4L vs. 6L Rebuild)")
    plt.tight_layout()
    save_vector_and_png(fig, "fig3_scenario_vc_and_delay")


def plot_fig4(master):
    s_p1 = master["stakeholder_kpis_P1_s1_vs_s0"]
    s_p2 = master["stakeholder_kpis_P2_s1_vs_s0"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8))

    labels = ["City Residents:\nPort Jobs (Z3↔Z1)", "Port Shipping &\nLocal Businesses", "Suburban\nCommuters", "Passthrough\nTravelers (Z9↔Z10)", "Tourists\n(Gateways↔CBD)"]
    p1_pct = [s_p1["City_Residents"]["Z3_Z1_delta_pct"], s_p1["Port_Shipping_Local_Biz"]["delta_pct"], s_p1["Suburban_Commuters"]["delta_pct"], s_p1["Passthrough_Travelers"]["delta_pct"], s_p1["Tourists"]["delta_pct"]]
    p2_pct = [s_p2["City_Residents"]["Z3_Z1_delta_pct"], s_p2["Port_Shipping_Local_Biz"]["delta_pct"], s_p2["Suburban_Commuters"]["delta_pct"], s_p2["Passthrough_Travelers"]["delta_pct"], s_p2["Tourists"]["delta_pct"]]
    p1_min = [s_p1["City_Residents"]["Z3_Z1_delta_min"], s_p1["Port_Shipping_Local_Biz"]["delta_min"], s_p1["Suburban_Commuters"]["delta_min"], s_p1["Passthrough_Travelers"]["delta_min"], s_p1["Tourists"]["delta_min"]]

    y = np.arange(len(labels)); h = 0.35
    b1 = ax1.barh(y - h/2, p1_pct, height=h, color=RED, label="P1: Observed Peak Hour")
    b2 = ax1.barh(y + h/2, p2_pct, height=h, color=NAVY, alpha=0.85, label="P2: Reverse-Peak Tidal")
    xmax = max(max(p1_pct), max(p2_pct), 1.0)
    for bar, dm in zip(b1, p1_min):
        ax1.text(bar.get_width() + xmax*0.02, bar.get_y() + bar.get_height()/2, f"+{bar.get_width():.1f}% (+{dm:.1f} min)", va="center", fontsize=8.3, fontweight="bold", color=RED)
    for bar in b2:
        ax1.text(bar.get_width() + xmax*0.02, bar.get_y() + bar.get_height()/2, f"+{bar.get_width():.1f}%", va="center", fontsize=8.0, color=NAVY)
    ax1.set_yticks(y); ax1.set_yticklabels(labels, fontsize=9.2); ax1.invert_yaxis()
    ax1.set_xlim(0, xmax * 1.38); ax1.set_xlabel("Average Travel Time Increase After Collapse (%)")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.set_title("(a) Travel Time Burden Across 5 Stakeholder Groups (s=1 vs. s=0)")

    emg0 = master["emergency_access_P1"]["s0"]; emg1 = master["emergency_access_P1"]["s1"]
    bus0 = master["bus_exposure_P1"]["s0"]; bus1 = master["bus_exposure_P1"]["s1"]
    g0 = master["scenarios"]["P1_s0_Baseline"]["_global"]; g1 = master["scenarios"]["P1_s1_Collapsed"]["_global"]

    s_labels = ["Z1 (Port East)\n→ Trauma\n(min)", "Z2 (South)\n→ Trauma\n(min)", "Z3 (Brooklyn)\n→ Trauma\n(min)", "City Core\nV/C>0.85\n(km ÷ 5)", "Bus Stops ≤100m\nSurface V/C>0.85\n(count ÷ 20)"]
    v0 = [emg0["Z1"]["nearest_trauma_min"], emg0["Z2"]["nearest_trauma_min"], emg0["Z3"]["nearest_trauma_min"], g0["CityCore_Congested_km_gt085"]/5.0, bus0["stops_within_100m_vc_gt085"]/20.0]
    v1 = [emg1["Z1"]["nearest_trauma_min"], emg1["Z2"]["nearest_trauma_min"], emg1["Z3"]["nearest_trauma_min"], g1["CityCore_Congested_km_gt085"]/5.0, bus1["stops_within_100m_vc_gt085"]/20.0]
    raw0 = [f"{v0[0]:.1f}m", f"{v0[1]:.1f}m", f"{v0[2]:.1f}m", f"{g0['CityCore_Congested_km_gt085']:.1f}km", f"{bus0['stops_within_100m_vc_gt085']}"]
    raw1 = [f"{v1[0]:.1f}m", f"{v1[1]:.1f}m", f"{v1[2]:.1f}m", f"{g1['CityCore_Congested_km_gt085']:.1f}km", f"{bus1['stops_within_100m_vc_gt085']}"]

    x2 = np.arange(len(s_labels)); w2 = 0.35
    r0 = ax2.bar(x2 - w2/2, v0, width=w2, color=TEAL, label="s=0 Pre-Collapse Baseline")
    r1 = ax2.bar(x2 + w2/2, v1, width=w2, color=RED, label="s=1 Collapsed State")
    for bar, txt in zip(r0, raw0):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.45, txt, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1A5E56")
    for bar, txt in zip(r1, raw1):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.45, txt, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=RED)
    ax2.set_xticks(x2); ax2.set_xticklabels(s_labels, fontsize=8.1)
    ax2.set_ylabel("Scaled Indicator Value (True Units Annotated Above Bars)")
    ax2.set_ylim(0, max(max(v0), max(v1)) * 1.24)
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.set_title("(b) Quantitative Safety & Emergency Access Degradation (P1)")
    plt.tight_layout()
    save_vector_and_png(fig, "fig4_stakeholder_and_safety")


def plot_fig5(t1, t4):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.0), gridspec_kw={"width_ratios": [1.0, 1.25]})

    cal_c = t1[(t1["Group"]=="cal") & (t1["C_or_F"]=="C")]
    cal_f = t1[(t1["Group"]=="cal") & (t1["C_or_F"]=="F")]
    val_c = t1[(t1["Group"]=="val") & (t1["C_or_F"]=="C")]
    val_f = t1[(t1["Group"]=="val") & (t1["C_or_F"]=="F")]
    ax1.scatter(cal_c["Obs_Bi"], cal_c["Mod_Bi"], s=75, marker="o", color=NAVY, edgecolor="white", lw=1.0, zorder=4, label="Calibration — Counted (C, n=8)")
    ax1.scatter(cal_f["Obs_Bi"], cal_f["Mod_Bi"], s=85, marker="s", color=TEAL, edgecolor="white", lw=1.0, zorder=4, label="Calibration — Harbor Factored (F, n=4)")
    ax1.scatter(val_c["Obs_Bi"], val_c["Mod_Bi"], s=90, marker="^", color=RED, edgecolor="white", lw=1.0, zorder=5, label="Held-Out Validation — Counted (C, n=2)")
    ax1.scatter(val_f["Obs_Bi"], val_f["Mod_Bi"], s=90, marker="D", color=ORANGE, edgecolor="white", lw=1.0, zorder=5, label="Held-Out Validation — Factored (F, n=3)")

    lim = max(t1["Obs_Bi"].max(), t1["Mod_Bi"].max()) * 1.12
    xs = np.linspace(0, lim, 100)
    ax1.plot(xs, xs, color="black", lw=1.3, label="Perfect Fit (y = x)")
    ax1.fill_between(xs, xs*0.90, xs*1.10, color="#CBD5E0", alpha=0.30, label="±10% Band")

    offs = {"T0006":(6,-6),"T0007":(6,-6),"T0004":(6,-6),"B240006":(6,-6),"P0032":(-38,6),"P0078":(6,-4),"B1103":(6,-4),"P0076":(6,-4),"BC044":(6,-4),"B240123":(6,-8),"B240124":(6,-10)}
    for r in t1.itertuples():
        if r.Station_ID in offs:
            ax1.annotate(r.Station_ID, (r.Obs_Bi, r.Mod_Bi), xytext=offs[r.Station_ID], textcoords="offset points", fontsize=7.5, color="#2D3748")

    h4_mape = t1[t1["Station_ID"].isin(["T0006","T0007","T0004","B240006"])]["Err_Bi_Pct"].abs().mean()
    cal_mape = t1[t1["Group"]=="cal"]["Err_Bi_Pct"].abs().mean()
    val_mape = t1[t1["Group"]=="val"]["Err_Bi_Pct"].abs().mean()
    ax1.text(0.03, 0.97, f"Harbor 4 MAPE    = {h4_mape:.2f}%\nCal MAPE (n=12)  = {cal_mape:.1f}%\nVal MAPE (n=5)   = {val_mape:.1f}%\n(NW/N ring reflects cordon scope)",
             transform=ax1.transAxes, fontsize=8.0, fontweight="bold", va="top", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=NAVY, alpha=0.93))
    ax1.set_xlim(0, lim); ax1.set_ylim(0, lim)
    ax1.set_xlabel("MDOT Observed Peak Bidirectional Flow (AADT×K, veh/h)")
    ax1.set_ylabel("Modeled Equilibrium Bidirectional Flow (veh/h)")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.74), fontsize=7.1, frameon=True, framealpha=0.92)
    ax1.set_title("(a) Baseline ODME Calibration & Held-Out Validation Fit")

    base_dt = float(t4.loc[0, "Z1_Z2_Delta_Min"])
    sub = t4.iloc[1:].copy()
    sub["diff"] = sub["Z1_Z2_Delta_Min"] - base_dt
    sub = sub.sort_values("Z1_Z2_Delta_Min")
    y2 = np.arange(len(sub))
    ax2.barh(y2, sub["diff"], left=base_dt, height=0.62, color=[RED if v > base_dt else TEAL for v in sub["Z1_Z2_Delta_Min"]], alpha=0.88)
    ax2.axvline(base_dt, color=NAVY, lw=1.8, ls="--", label=f"v5.1 Baseline (+{base_dt:.2f} min)")
    span = max(abs(sub["diff"].max()), abs(sub["diff"].min()), 2.0)
    for idx, r in enumerate(sub.itertuples()):
        val = r.Z1_Z2_Delta_Min
        off = span * 0.04 if val >= base_dt else -span * 0.04
        ax2.text(val + off, idx, f"+{val:.1f}m (FMT {r.FMT_Flow_Chg_pct:+.1f}%)", va="center", ha=("left" if val >= base_dt else "right"), fontsize=7.7, fontweight="bold")
    ax2.set_yticks(y2); ax2.set_yticklabels(sub["Case"], fontsize=8.3)
    ax2.set_xlim(min(sub["Z1_Z2_Delta_Min"].min(), base_dt) - span*0.72, max(sub["Z1_Z2_Delta_Min"].max(), base_dt) + span*0.78)
    ax2.set_xlabel("Cross-Harbor Detour Delay Δt (Z1↔Z2, min)  [Label: Fort McHenry Surge]")
    ax2.legend(loc="lower right", fontsize=8.2)
    ax2.set_title(f"(b) 7-Factor Sensitivity Tornado (Band: +{sub['Z1_Z2_Delta_Min'].min():.1f} to +{sub['Z1_Z2_Delta_Min'].max():.1f} min)")
    plt.tight_layout()
    save_vector_and_png(fig, "fig5_sensitivity_tornado")


def main():
    master, fcoords, t1, t2, t4, ediff, nd, ed, bs = load_all()
    for fn, args in [
        (plot_fig1, (master, ediff, nd, ed)),
        (plot_fig2, (master, fcoords, nd, ed, bs)),
        (plot_fig3, (master,)),
        (plot_fig4, (master,)),
        (plot_fig5, (t1, t4)),
    ]:
        fn(*args)
    print("All 5 figures exported in lossless vector (.svg + .pdf) and 300-DPI .png to:", FIG_DIR)


if __name__ == "__main__":
    main()
