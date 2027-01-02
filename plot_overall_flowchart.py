"""plot_overall_flowchart.py — 2025 ICM Problem D Master Technical Roadmap
Built with the `mcm-figures` skill (`plot_lib/mcm_style.py` + `diagram_kit.py`).
  - Locked theme: `ms.use("ocean", base_size=8, serif_math=True)` (matches Q1–Q3 suite)
  - Exact physical width: `ms.FULL_W = 6.5 in` (`6.5 × 8.6 in`, full-page roadmap)
  - Exports lossless vector `.pdf` (Type 42), `.svg` (editable text), and 300-DPI `.png`
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "plot_lib"))

import mcm_style as ms
import diagram_kit as dk

P = ms.use("ocean", base_size=8, serif_math=True)
TEAL = "#4C9A8A"


def draw_task_row(ax, top: float, title: str, panel_titles: list[str],
                  row_h: float = 18.8, panel_h: float = 16.2):
    """Draw one outer task frame with left-aligned header pill and 3 dashed sub-panels."""
    dk.group(ax, 32.5, top - row_h / 2, 63.4, row_h,
             dashed=False, ec="#A9B4C2", lw=1.0, r=1.4, z=0.5)
    tw = dk.text_width(title, 8.2, bold=True) + 2.8
    dk.box(ax, 1.8 + tw / 2, top, tw, 2.3, title,
           style="banner", fc="#DCEAF4", fs=8.2, r=1.0, z=6)

    pcy = top - 9.9
    col_specs = [(10.7, 18.2), (32.5, 22.2), (54.3, 18.2)]
    panels = []
    for (cx, w), ptitle in zip(col_specs, panel_titles):
        g = dk.group(ax, cx, pcy, w, panel_h, ptitle,
                     title_style="banner", title_h=2.1, fs=7.5,
                     ec="#8C8C8C", lw=0.85, r=1.0, title_fc=P["light"],
                     title_tc=P["dark"], z=1.5)
        panels.append(g)

    for left_p, right_p in zip(panels[:-1], panels[1:]):
        dk.block_arrow(ax, (left_p.right + 0.25, pcy), (right_p.left - 0.25, pcy),
                       width=0.95, color=P["arrow"], head_ratio=1.85, z=5)
    return panels, pcy


def draw_handoff(ax, y_top: float, y_bot: float, text: str, x: float = 61.6):
    """Right-side inter-row vertical coupling arrow with concise italic handoff note."""
    dk.block_arrow(ax, (x, y_top), (x, y_bot), width=1.05,
                   color=P["primary"], alpha=0.92, head_ratio=1.8, z=6)
    dk.label(ax, x - 1.8, (y_top + y_bot) / 2, text,
             fs=6.2, color=P["dark"], italic=True, ha="right", z=6)


def main():
    fig, ax = dk.canvas(ms.FULL_W, 8.6)  # 65 x 86 units

    # =========================================================================
    # ROW 1 — Problem 1: Regional Network Calibration & Key Bridge Shock
    # =========================================================================
    (p1, p2, p3), pcy = draw_task_row(
        ax, 84.4,
        "Task 1 | Regional Network Calibration & Key Bridge Shock (Problem 1)",
        ["Multi-source GIS cordon", "Bi-level ODME & BFW-UE", "Collapse diagnosis"],
    )

    # Col 1: 3 stacked GIS layers + 2x2 cordon stats
    dk.stacked_layers(
        ax, p1.left + 4.9, pcy + 1.4, 7.6, 5.4, n=3,
        labels=["OSM road", "58 bus", "MDOT AADT"],
        cmaps=["Blues", "PuBu", "Greys"], fs=5.2, seed=4, z=3,
    )
    tags_r1 = [
        ("14.6k nodes", "27.5k edges"),
        ("13-zone cordon", "1.60 km gap"),
    ]
    for r_idx, row_vals in enumerate(tags_r1):
        yy = pcy - 3.4 - r_idx * 2.2
        for c_idx, txt in enumerate(row_vals):
            xx = p1.cx + (-4.2 if c_idx == 0 else 4.2)
            dk.box(ax, xx, yy, 7.9, 1.75, txt, style="tag", fs=5.8)

    # Col 2: WLS-Entropy ODME + BPR+Akcelik -> BFW-UE -> Objective + HazMat
    b_odme = dk.box(ax, p2.cx - 5.1, pcy + 3.5, 9.6, 2.0, "WLS-Entropy ODME",
                    style="node", fs=6.2, shadow=True)
    b_akc = dk.box(ax, p2.cx + 5.1, pcy + 3.5, 9.6, 2.0, "BPR + Akçelik queue",
                   style="node", fs=6.2, shadow=True)
    b_bfw = dk.box(ax, p2.cx, pcy + 0.4, 19.6, 2.2, "Bi-Conjugate Frank–Wolfe (BFW-UE)",
                   style="bold", fs=6.6, shadow=True)
    dk.arrow(ax, b_odme.b, (b_odme.cx, b_bfw.top), head=6.5, lw=0.9)
    dk.arrow(ax, b_akc.b, (b_akc.cx, b_bfw.top), head=6.5, lw=0.9)

    f_ue = dk.formula(ax, p2.cx - 4.8, pcy - 2.9,
                      r"$\min\sum_e\int_0^{q_e} t_e(x)\,dx$", fs=6.3, boxed=True)
    b_haz = dk.box(ax, p2.cx + 5.5, pcy - 2.9, 8.6, 2.2, "Option A HazMat\nDijkstra",
                   style="soft", fs=5.6)
    dk.arrow(ax, (p2.cx - 4.8, b_bfw.bottom), (p2.cx - 4.8, pcy - 1.55), head=6.5, lw=0.9)
    dk.arrow(ax, (p2.cx + 5.5, b_bfw.bottom), b_haz.t, head=6.5, lw=0.9)

    dk.note(ax, p2.cx, pcy - 6.1, 20.2,
            "Innovation: 1.08% MAPE × queue-aware UE", h=1.75, fs=5.9)

    # Col 3: Schematic paired bars + 3 collapse metrics
    dk.mini_bars(
        ax, p3.cx - 0.1, pcy + 0.65, 13.0, 2.75,
        [[0.48, 0.88], [0.42, 0.84], [0.32, 0.96]],
        colors=[P["secondary"], P["accent"]],
        labels=["I-95", "I-895", "Arterial"],
        legend=["pre", "post"], fs=5.4,
    )
    dk.label(ax, p3.right - 0.8, pcy + 4.45, "Schematic", fs=5.0, italic=True, ha="right")

    for k, (txt, style, fc) in enumerate([
        ("Harbor tunnels +11.4% / +21.4%", "node", "white"),
        ("119.7 km arterials V/C > 0.85", "node", "white"),
        ("93 bus stops degraded (21.1k riders)", "banner", P["light"]),
    ]):
        dk.box(ax, p3.cx, pcy - 3.0 - k * 1.75, 16.4, 1.52, txt,
               style=style, fc=fc, fs=5.7, r=0.45)

    draw_handoff(ax, 65.4, 63.1, r"calibrated $t_e^c$ & spillover")

    # =========================================================================
    # ROW 2 — Problem 2: Project I (South Baltimore Bus Priority & Safe Walk)
    # =========================================================================
    (q1, q2, q3), pcy = draw_task_row(
        ax, 62.9,
        "Task 2 | Project I: South Baltimore Bus Priority & Safe Walk (Problem 2)",
        ["Project I design (South)", "3-layer supergraph & FP", "Ablation & equity (S0–S4)"],
    )

    # Col 1: Reconstruction + 3 intervention cards + scope pill
    dk.box(ax, q1.cx, pcy + 3.7, 16.4, 1.85, "58-route tangent reconstruction",
           style="soft", fs=6.0)
    interventions = [
        ("W1", ": 73 shelters · 40.8 km walk", P["primary"]),
        ("B1", ": Hanover lanes + queue jump", P["secondary"]),
        ("B2", ": Cross-Harbor Express", P["accent"]),
    ]
    for k, (prefix, desc, col) in enumerate(interventions):
        yy = pcy + 1.2 - k * 2.3
        bx = dk.box(ax, q1.cx, yy, 16.4, 1.95, "", style="node", r=0.55)
        ax.plot(bx.left + 0.9, yy, "o", ms=3.8, color=col, zorder=5)
        dk.rich(ax, bx.left + 1.7, yy,
                [(prefix, dict(weight="bold")), (desc, {})], fs=5.65)
    dk.box(ax, q1.cx, pcy - 5.9, 16.4, 1.6, "Zero overlap with West Balt. US-40",
           style="tag", fs=5.55)

    # Col 2: 3-layer supergraph + impedance formula + damped FP loop
    lw1 = dk.box(ax, q2.cx - 6.8, pcy + 3.6, 5.6, 1.95, "Walk W", style="soft", fs=6.0)
    lw2 = dk.box(ax, q2.cx, pcy + 3.6, 5.6, 1.95, "Route R", style="soft", fs=6.0)
    lw3 = dk.box(ax, q2.cx + 6.8, pcy + 3.6, 5.6, 1.95, "Board E", style="soft", fs=6.0)
    dk.arrow(ax, (lw1.right + 0.1, pcy + 3.6), (lw2.left - 0.1, pcy + 3.6), both=True, head=5.2, lw=0.8)
    dk.arrow(ax, (lw2.right + 0.1, pcy + 3.6), (lw3.left - 0.1, pcy + 3.6), both=True, head=5.2, lw=0.8)

    dk.formula(ax, q2.cx, pcy + 0.7,
               r"$c_e^w = t_e^w(1 + \lambda_s I_a I_u \rho_e)$", fs=6.5, boxed=True)

    b_lg = dk.box(ax, q2.cx - 5.3, pcy - 2.6, 9.0, 2.1, "Logit mode shift", style="bold", fs=6.0)
    b_fp = dk.box(ax, q2.cx + 5.3, pcy - 2.6, 9.0, 2.1, r"BFW-UE ($\omega = 0.5$)", style="bold", fs=6.0)
    dk.arrow(ax, (b_lg.right + 0.1, pcy - 2.05), (b_fp.left - 0.1, pcy - 2.05),
             rad=-0.26, head=5.8, lw=0.85, color=P["primary"])
    dk.arrow(ax, (b_fp.left - 0.1, pcy - 3.15), (b_lg.right + 0.1, pcy - 3.15),
             rad=-0.26, head=5.8, lw=0.85, color=P["accent"])
    dk.arrow(ax, (q2.cx, pcy + 2.55), (q2.cx, pcy + 1.85), head=5.5, lw=0.8)

    dk.note(ax, q2.cx, pcy - 6.1, 20.2,
            "Innovation: 0-penalty E-layer × 2×2 bridge FP", h=1.75, fs=5.85)

    # Col 3: Schematic decay curve + 3 ablation results
    dk.mini_line(
        ax, q3.cx, pcy + 1.2, 13.8, 3.5, n=2, kind="decay",
        colors=[P["primary"], P["accent"]], fs=5.5,
    )
    dk.label(ax, q3.right - 0.9, pcy + 4.2, "Schematic", fs=5.1, italic=True, ha="right")
    for k, (txt, style, fc) in enumerate([
        ("SB → East Port: 69.1 → 52.5 min", "node", "white"),
        ("Hanover V/C: 0.651 (QJ) vs 0.932", "node", "white"),
        ("C1 ($53.9M): +6,361 pm/h · CE 118", "banner", P["light"]),
    ]):
        dk.box(ax, q3.cx, pcy - 3.0 - k * 1.75, 16.4, 1.52, txt,
               style=style, fc=fc, fs=5.7, r=0.45)

    draw_handoff(ax, 43.9, 41.6, r"3-layer supergraph & $C_1$")

    # =========================================================================
    # ROW 3 — Problem 3: Project II (US-40 Healing & Citywide QoL Ranking)
    # =========================================================================
    (r1, r2, r3), pcy = draw_task_row(
        ax, 41.4,
        "Task 3 | Project II: US-40 Healing & Citywide QoL Ranking (Problem 3)",
        ["Project II surgery (West)", "14-ind QoL & 3c audit", "QoL & 3a–3c findings"],
    )

    # Col 1: Trench removal -> Blvd + BRT -> 2x2 tags -> scope pill
    b_rem = dk.box(ax, r1.cx, pcy + 3.7, 16.4, 1.85, "Remove 2.06 km US-40 trench",
                   style="soft", fs=5.95)
    b_spn = dk.box(ax, r1.cx, pcy + 1.1, 16.4, 1.95, "30 mph Blvd + Median BRT + B3",
                   style="bold", fs=5.95)
    dk.arrow(ax, b_rem.b, b_spn.t, head=5.8, lw=0.85)
    tags_r3 = [
        ("7 N–S stitches", "100 lit shelters"),
        ("14.2 ha + 35% CLT", "14 km calming"),
    ]
    for r_idx, row_vals in enumerate(tags_r3):
        yy = pcy - 1.5 - r_idx * 2.15
        for c_idx, txt in enumerate(row_vals):
            xx = r1.cx + (-4.2 if c_idx == 0 else 4.2)
            dk.box(ax, xx, yy, 7.9, 1.72, txt, style="tag", fs=5.65)
    dk.box(ax, r1.cx, pcy - 5.9, 16.4, 1.6, "M = 6 unbiased citywide candidates",
           style="tag", fs=5.55)

    # Col 2: 4 dims -> merge -> Shrinkage-CRITIC x KL -> fork -> VIKOR / 3c
    dims = []
    for k, d_name in enumerate(["Mobility", "Safety", "Equity", "3c/Cost"]):
        xx = r2.cx - 7.5 + k * 5.0
        dims.append(dk.box(ax, xx, pcy + 3.7, 4.6, 1.8, d_name, style="tag", fs=5.6))
    b_wt = dk.box(ax, r2.cx, pcy + 0.7, 18.8, 2.0, "Shrinkage-CRITIC × KL weights",
                  style="bold", fs=6.2)
    dk.merge(ax, [d.b for d in dims], b_wt.t, bus=pcy + 2.2, head=5.8, lw=0.8)

    b_vik = dk.box(ax, r2.cx - 5.1, pcy - 2.7, 9.3, 2.1, "VIKOR + 10k MC",
                   style="node", fs=5.95)
    b_3c = dk.box(ax, r2.cx + 5.1, pcy - 2.7, 9.3, 2.1, "3c Braess & CLT",
                  style="soft", fs=5.95)
    dk.fork(ax, b_wt.b, [b_vik.t, b_3c.t], bus=pcy - 0.85, head=5.8, lw=0.85)

    dk.note(ax, r2.cx, pcy - 6.1, 20.2,
            "Innovation: regularized QoL × mid-trench Braess", h=1.75, fs=5.85)

    # Col 3: Schematic VIKOR Pareto scatter + 3 findings
    dk.mini_scatter(
        ax, r3.cx + 0.4, pcy + 1.5, 13.4, 3.8, n=22, kind="pareto",
        cmap="Blues", xlabel=r"$S_m$", ylabel=r"$R_m$", fs=5.6, seed=3,
    )
    dk.label(ax, r3.right - 0.9, pcy + 4.0, "Schematic", fs=5.2, italic=True, ha="right")
    for k, (txt, style, fc) in enumerate([
        ("C6 ranks #1 (Q = 0.084, $100.1M)", "node", "white"),
        ("WB → JHH −9.8% · 0 WB cut-thru", "node", "white"),
        ("Full closure avoids +23% Braess", "banner", P["light"]),
    ]):
        dk.box(ax, r3.cx, pcy - 3.0 - k * 1.75, 16.4, 1.52, txt,
               style=style, fc=fc, fs=5.7, r=0.45)

    draw_handoff(ax, 22.4, 20.1, r"ranked $C_1, C_6$ & $\mathrm{SRI}$")

    # =========================================================================
    # ROW 4 — Insights: Multi-Scale Safety Synthesis & Mayor's Cross-City Memo
    # =========================================================================
    (s1, s2, s3), pcy = draw_task_row(
        ax, 19.9,
        "Task 4 | Multi-Scale Safety Synthesis & Mayor's Cross-City Memo",
        ["3-scale safety strategy", "Orthogonal synergy (S_12)", "Mayor's policy memo"],
    )

    # Col 1: 3 safety scale cards
    safety_tiers = [
        ("Macro", "I-695 W HazMat (Opt. A)", "0 urban bus stops exposed", P["primary"]),
        ("Meso", "SRI speed & conflict control", "14 km calming · 0 WB cut-thru", TEAL),
        ("Micro", "173 CPTED shelters (+48% PSI)", "500 m walk buffer + 35% CLT", P["accent"]),
    ]
    for k, (lvl, head, sub, col) in enumerate(safety_tiers):
        yy = pcy + 3.2 - k * 2.9
        bx = dk.box(ax, s1.cx, yy, 16.4, 2.3, "", style="node", r=0.55)
        ax.plot(bx.left + 0.9, yy + 0.45, "s", ms=3.8, color=col, zorder=5)
        dk.rich(ax, bx.left + 1.65, yy + 0.48,
                [(f"{lvl}: ", dict(weight="bold", color=col)), (head, dict(weight="bold"))], fs=5.25)
        dk.label(ax, bx.left + 1.65, yy - 0.52, sub, fs=5.25, color="#444444", ha="left")
    dk.box(ax, s1.cx, pcy - 5.8, 16.4, 1.6, "Freight + arterial + neighborhood",
           style="tag", fs=5.55)

    # Col 2: C1 + C6 -> S_12 -> Shift & KSI
    b_c1 = dk.box(ax, s2.cx - 5.1, pcy + 3.5, 9.3, 2.0, "Project I (C1, N–S)",
                  style="soft", fs=5.95)
    b_c6 = dk.box(ax, s2.cx + 5.1, pcy + 3.5, 9.3, 2.0, "Project II (C6, E–W)",
                  style="soft", fs=5.95)
    b_s12 = dk.box(ax, s2.cx, pcy + 0.3, 19.2, 2.2, "Cross-City Blueprint S_12 = C1 + C6",
                   style="header", fs=6.4)
    dk.merge(ax, [b_c1.b, b_c6.b], b_s12.t, bus=pcy + 1.95, head=5.8, lw=0.85)

    b_sh = dk.box(ax, s2.cx - 5.1, pcy - 2.9, 9.3, 2.0, "+508.9 pax/h shift",
                  style="node", fs=5.9)
    b_ks = dk.box(ax, s2.cx + 5.1, pcy - 2.9, 9.3, 2.0, "−21.4 risk-km KSI",
                  style="node", fs=5.9)
    dk.fork(ax, b_s12.b, [b_sh.t, b_ks.t], bus=pcy - 1.35, head=5.8, lw=0.85)

    dk.note(ax, s2.cx, pcy - 6.1, 20.2,
            "Synergy: reverses +11.3 to −7.24 vh/h ΔTSTT", h=1.75, fs=5.85)

    # Col 3: Doc icon + Mayor memo header + 3 fiscal tiers
    dk.doc_icon(ax, s3.left + 2.8, pcy + 3.1, 2.5, 3.0)
    dk.label(ax, s3.cx + 1.6, pcy + 3.1, "1-Page Memo to\nBaltimore Mayor",
             fs=6.5, weight="bold", color=P["dark"])
    for k, (txt, style) in enumerate([
        ("Tier 1 (<$55M): C1 South (CE 118)", "node"),
        ("Tier 2 (~$100M): C6 US-40 (#1 QoL)", "soft"),
        ("Tier 3 ($153.9M): S_12 Blueprint", "output"),
    ]):
        dk.box(ax, s3.cx, pcy - 0.1 - k * 2.6, 16.4, 2.05, txt,
               style=style, fs=5.7, r=0.55)

    out_dir = ROOT / "figures"
    ms.save(fig, "fig00_overall_problem_flowchart", outdir=out_dir,
            formats=("pdf", "png", "svg"), dpi=300)


if __name__ == "__main__":
    main()
