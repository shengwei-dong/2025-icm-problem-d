# Problem 1 — Baltimore Transportation Network Impact Analysis (Key Bridge Collapse & Rebuild, v5.1)

## Directory Structure

```text
Problem_1/
├── code/
│   ├── q1_model_solve.py          # v5.1 CFW-UE + Embedded Akçelik + Bi-level ODME + Freight + Sensitivity
│   └── q1_visualize.py            # Publication-grade figure generator (.svg, .pdf, .png)
├── figures/                       # Lossless vector (.svg, .pdf) + 300-DPI preview (.png)
│   ├── fig1_network_and_delta_flow.{svg,pdf,png}
│   ├── fig2_freight_detour_comparison.{svg,pdf,png}
│   ├── fig3_scenario_vc_and_delay.{svg,pdf,png}
│   ├── fig4_stakeholder_and_safety.{svg,pdf,png}
│   └── fig5_sensitivity_tornado.{svg,pdf,png}
├── results/
│   ├── q1_master_results.json     # Full structured metrics across all scenarios & sensitivity runs
│   ├── od_matrix_P1_calibrated.csv
│   ├── od_matrix_P2_reverse.csv
│   ├── table1_calibration_validation.csv
│   ├── table2_scenarios_summary.csv
│   ├── table3_stakeholders_summary.csv
│   ├── table4_sensitivity_analysis.csv
│   ├── edge_flow_diff_P1.csv
│   └── freight_paths_coords.json
└── README.md
```

## Algorithms Implemented

1. **Multi-Source Shortest Path**: SciPy Cython CSR **Dijkstra** (`scipy.sparse.csgraph.dijkstra`) over the reconstructed `motorway..tertiary` drive graph ($N = 14{,}576$ nodes, $M = 27{,}512$ directed edges; including 10 city-county highway stitches, 14 `E_KB,north` control edges, 1.60 km Key Bridge gap, `v_HP`/`v_I97` south ring closure, MD 173 industrial link, and split pure-origin/pure-destination zone centroids).
2. **Traffic Assignment (Wardrop User Equilibrium)**: **Conjugate Frank-Wolfe (CFW, Mitradjieva & Lindberg 2013)** minimizing the strictly convex Beckmann objective with:
   - Standard **BPR** congestion function ($\alpha = 0.15, \beta = 4.0$) on all links;
   - **Embedded Akçelik coordinate-transformation queue delay** ($T = 1.0\text{ h}, k_q = 0.5$) inside Beckmann UE on the 10 harbor bottleneck edges (`E_bottle`);
   - Exact analytical diagonal Hessian $H_e = \mathrm{d}t_e/\mathrm{d}x_e$ for conjugate search directions, **8-point Gauss-Legendre quadrature** for the Akçelik integral, and **24-step Golden-Section line search**.
   - Achieves relative duality gap `0.00106–0.00181` (P1) and `0.00184–0.00257` (P2).
3. **OD Matrix Estimation (ODME)**: **Bi-level Entropy-Regularized Weighted Least Squares** starting from an empirical Gravity prior ($O_i, D_j$ built from arterial capacity and bus ridership) and alternating CFW-UE link-OD proportion extraction with bounded **L-BFGS-B** optimization against 12 calibration stations (8 MDOT Counted `C` stations weighted $2\times$ + 4 Harbor `F` stations weighted $1\times$, dictionary-consistent `AADT × K` basis) plus 5 spatially held-out validation stations.
4. **Spatial, Safety & Freight Analytics**:
   - **All-or-Nothing (AON)** unguided baseline contrast (flow and $V/C$ only);
   - **Constrained Dijkstra** for Option A dual-mode restricted HazMat/oversized freight routing (Compliant I-695 West Beltway vs. Unregulated tunnel-banned surface cut-through);
   - **Vectorized exact point-to-segment distance ($\le 100\text{ m}$ buffer)** on city surface arterials (`primary`/`secondary`/`tertiary`/`trunk`, excluding motorways and 22 $>200\text{ m}$ outlier stops) for bus spatial exposure;
   - **Demand-weighted OD network efficiency** $E_{\text{OD}}$ and **Level-I trauma center emergency access** (Johns Hopkins Hospital & UMMC Shock Trauma).

## Key Verified Results (v5.1)

| Metric | Result | Notes |
|---|---|---|
| Harbor 4 Calibration MAPE | **1.79%** | `T0006` +0.69%, `T0007` −3.18%, `T0004` +1.90%, `B240006` −1.39% |
| Core Corridor Fit (10 cal + 2 I-95 val) | **Within ±3.75%** | `B240123` +0.50%, `B240124` +3.75% out-of-sample |
| Tunnel Flow Surge (`P1 s=1 vs s=0`) | **Fort McHenry +18.2%, Harbor Tunnel +22.4%** | Max $V/C$: `0.911` / `0.982` (P2: `1.070`, queue `+2.22 min`) |
| Cross-Harbor Detour (`Z1 ↔ Z2`) | **+32.43 min** | Robust across all 11 sensitivity runs: **+30.69 to +36.37 min** |
| Official 4-Lane Rebuild vs. 6-Lane (`+15%` growth) | **−2,571 veh-hr/h saved by 4L; ~0 gain from 6L** | Key Bridge $V/C = 0.700$ under 4L; bottlenecks shift to tunnels & I-695 |
| 4.5-Year Construction Cumulative Time Cost | **\$267.0M** (\$59.3M/yr) | Based on `1,068` equivalent peak hrs/yr and \$30/veh-hr |
| City Residents Port-Job Commute (`Z3 ↔ Z1`) | **+110.7% (+14.74 min)** | Hardest-hit stakeholder group |
| City Core Congested Arterial Length ($V/C > 0.85$) | **102.9 → 133.4 km (+30.5 km)** | Surface bus stops $\le 100\text{ m}$ of degraded links: **48 stops (5,730 riders)** in P1 |
| Emergency Trauma Access (`Z1 → UMMC / Nearest`) | **+4.64 min to UMMC (+2.22 min nearest)** | Shifts Z1 nearest trauma center from UMMC to JHH |
| Option A Compliant HazMat Detour (`I-695 W`) | **+57.75 km (+35.89 mi) / +43.02 min** | Matches 30–35 mi reports; **0 km city surface / 0 bus stops** vs. **46 stops / 15,718 riders** if unregulated (`Z1→Z2`) |

## Known Limitations (Transparent Audit)

- **Outer Cordon Scope**: The 10-zone cordon targets N–S harbor-competing gateways (`Z9/Z10/Z2`) without separate external gateways for I-83 North, I-795 NW, or I-70 West; accordingly, NW/N beltway and I-83 stations (`P0078`, `P0076`, `P0032`, `B1103`) are underpredicted by 36%–62%.
- **`BC044` Local Ramp Effect**: `BC044` (I-895 S Frankfurst Ave) is overpredicted (+58.6%) because local ramps between Frankfurst Ave and the tunnel portal are aggregated onto Z3/Z10 connectors.
- **Macro Static Queue Lower Bound**: Single-hour macroscopic UE with embedded Akçelik produces conservative point-queue delays (+0.27 min in P1, +2.22 min in P2) compared to real-world 15–25 min toll-plaza shockwaves, and should be interpreted as a lower-bound equilibrium estimate.

## Reproducing Results & Vector Figures

```bash
python Problem_1/code/q1_model_solve.py
python Problem_1/code/q1_visualize.py
```

## Figures Preview

| Figure | Preview | Vector Files |
|---|---|---|
| Fig 1 — Network & Flow Redistribution | ![](figures/fig1_network_and_delta_flow.png) | [SVG](figures/fig1_network_and_delta_flow.svg) · [PDF](figures/fig1_network_and_delta_flow.pdf) |
| Fig 2 — Option A Freight Detour vs. Safety | ![](figures/fig2_freight_detour_comparison.png) | [SVG](figures/fig2_freight_detour_comparison.svg) · [PDF](figures/fig2_freight_detour_comparison.pdf) |
| Fig 3 — Corridor Saturation & 4L vs. 6L Rebuild | ![](figures/fig3_scenario_vc_and_delay.png) | [SVG](figures/fig3_scenario_vc_and_delay.svg) · [PDF](figures/fig3_scenario_vc_and_delay.pdf) |
| Fig 4 — Stakeholder Burden & Safety Metrics | ![](figures/fig4_stakeholder_and_safety.png) | [SVG](figures/fig4_stakeholder_and_safety.svg) · [PDF](figures/fig4_stakeholder_and_safety.pdf) |
| Fig 5 — Calibration Fit & 7-Factor Sensitivity | ![](figures/fig5_sensitivity_tornado.png) | [SVG](figures/fig5_sensitivity_tornado.svg) · [PDF](figures/fig5_sensitivity_tornado.pdf) |
