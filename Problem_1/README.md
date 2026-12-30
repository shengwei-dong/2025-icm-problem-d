# Problem 1 — Key Bridge Collapse & Rebuild Analysis (v5.2 Final)

## Directory Structure

```text
Problem_1/
├── code/
│   ├── q1_model_solve.py          # v5.2 13-zone BFW-UE + Embedded Akçelik + ODME + Freight + Sensitivity
│   ├── q1_visualize_oprize.py     # Primary O-Prize / Nature-style vector figure generator (.svg, .pdf, .png)
│   └── q1_visualize.py            # Preserved standard unified vector figure generator
├── figures/                       # Lossless vector (.svg, .pdf) + 300-DPI preview (.png)
│   ├── fig1_network_delta_flow_chord.{svg,pdf,png}
│   ├── fig2_freight_detour_safety.{svg,pdf,png}
│   ├── fig3_scenarios_ablation_cost.{svg,pdf,png}
│   ├── fig4_stakeholder_safety.{svg,pdf,png}
│   └── fig5_calibration_sensitivity.{svg,pdf,png}
├── results/
│   ├── tables_index.md            # Short official table titles & file index
│   ├── q1_master_results.json     # Full structured metrics across all scenarios & sensitivity runs
│   ├── od_matrix_P1_calibrated.csv / od_matrix_P2_reverse.csv  # 13×13 OD matrices
│   ├── table1_calibration_validation.csv
│   ├── table2_scenarios_summary.csv
│   ├── table3_stakeholders_summary.csv
│   ├── table4_sensitivity_analysis.csv
│   ├── edge_flow_diff_P1.csv
│   └── freight_paths_coords.json
└── README.md
```

## Algorithms & Model Upgrades (v5.2)

1. **Complete 13-Zone Regional Cordon** (`N = 14,582` nodes, `M = 27,518` directed edges open):
   - **7 internal zones** (`Z1, Z3–Z8`) + **6 radial interstate gateways** (`Z2` I-97 South, `Z9` I-95/I-695 NE, `Z10` I-95/I-895 SW, `Z11` I-83 North, `Z12` I-795 NW, `Z13` I-70 West), all using verified directional split origin/destination centroids.
   - Retains the 10 city–county boundary stitches, 14 `E_KB,north` closed control edges, 1.60 km Key Bridge gap, `v_HP`/`v_I97` south ring closure, and capped MD 173 link.
2. **Bi-Conjugate Frank-Wolfe (BFW, Mitradjieva & Lindberg 2013)**:
   - Solves the exact 2×2 `H`-conjugate system over `(y_k, s_{k-1}, s_{k-2}^shift)` using analytical diagonal Hessian `dt_e/dx_e`, 8-point Gauss–Legendre quadrature for the embedded **Akçelik** bottleneck queue integral, and 24-step golden-section line search.
   - All 10 core scenarios converge to **`rel_gap = 0.000083–0.000100` in 82–167 iterations**.
3. **Bi-Level Entropy-Regularized WLS ODME**:
   - Empirical Gravity prior (`O_i, D_j` from arterial capacity & bus ridership) refined via alternating BFW-UE link-OD proportion extraction and bounded **L-BFGS-B** against 12 calibration stations (8 Counted `C` weighted 2× + 4 Harbor `F` weighted 1×, `AADT × K` basis) plus 5 held-out validation stations.
4. **Safety, Bus Exposure & Freight Sub-Scenario**:
   - **Constrained Dijkstra** for Option A restricted HazMat/oversized routing (compliant I-695 West Beltway vs. unregulated tunnel-banned surface cut-through).
   - **Vectorized point-to-segment distance (`≤ 100 m` buffer)** against city surface arterials (excluding motorways and 22 `> 200 m` outlier stops).
   - **Level-I trauma emergency access** (Johns Hopkins Hospital & UMMC Shock Trauma) and **AON** unguided contrast.

## Key Verified Results (v5.2)

| Metric | v5.2 Result | v5.1 Comparison / Notes |
|---|---|---|
| Harbor 4 Calibration MAPE | **1.56%** | Improved from 1.79% (`T0006` +0.67%, `T0007` +0.65%, `T0004` −3.17%, `B240006` −1.77%) |
| All 12 Calibration MAPE | **1.08%** | Improved ~9× from 9.32% (all 12 within ±3.17%) |
| Held-Out Validation MAPE (5 / 4 mainline) | **18.27% / 8.21%** | `B1103`: −59.5% → **−4.16%**; `P0032`: −35.9% → **+16.57%**; `B240124`: **+3.20%**; `B240123`: **−8.92%** |
| Core Scenario Convergence (`rel_gap`) | **0.000083–0.000100** | 12–30× tighter than v5.1; zero 4L/6L numerical flip |
| Tunnel Flow Surge (`P1 s=1 vs s=0`) | **FMT +11.45%, HT +21.45%** | FMT lands squarely in reported +11% to +15% band; max `V/C`: `0.774` / `0.930` (`+15%` no-rebuild HT: `1.019`) |
| Cross-Harbor Detour (`Z1 ↔ Z2`) | **+31.81 min** | All 11 sensitivity cases: **+30.14 to +35.73 min** |
| 4-Lane vs. 6-Lane Rebuild (`+15%` growth) | **−2,262 veh-hr/h (4L); −3.1 veh-hr/h extra (6L)** | Strictly monotone; 6L adds only `−0.007%` (P2: `−4.8 veh-hr/h`, `−0.011%`) |
| 4.5-Year Construction Time Cost | **\$210.8M** (\$46.8M/yr) | Based on `1,068` eq. peak hrs/yr and \$30/veh-hr |
| City Residents Port Jobs (`Z3 ↔ Z1`) | **+104.0% (+13.87 min)** | Hardest-hit stakeholder group |
| City Core Congested Arterials (`V/C > 0.85`) | **104.8 → 119.7 km (+14.8 km)** | Bus stops `≤ 100 m` of degraded links: **93 stops (21,065 daily riders)** |
| Option A Compliant HazMat Detour (`I-695 W`) | **+57.75 km (+35.89 mi) / +45.80 min** | Matches 30–35 mi reports; **0 bus stops** vs. **44 stops / 9.42 km city surface** if unregulated (`Z1→Z2`) |

## Known Limitations (Transparent Audit)

- **`BC044` Local Ramp Effect**: `BC044` (I-895 S Frankfurst Ave) remains overpredicted (+58.5%) due to local industrial ramps between Frankfurst Ave and the Harbor Tunnel portal aggregated onto `Z3`/`Z10` connectors.
- **Static Macro Queue Lower Bound**: Single-hour macroscopic UE yields conservative point-queue delays (+0.10 min at `V/C = 0.930`, +0.84 min at `V/C = 1.019`) relative to multi-hour toll-plaza shockwaves (15–25 min reports), serving as a rigorous equilibrium lower bound.
- **Estimated OD & Exposure-Only Transit**: OD flows are inferred from link counts (validated out-of-sample on `B1103`, `P0032`, `B240123`, `B240124`); transit impact reports spatial exposure rather than simulated headway delay.

## Tables & Figures Gallery

See [`results/tables_index.md`](results/tables_index.md) for concise official table titles.

| Figure | Preview | Vector Files |
|---|---|---|
| **Fig. 1** — Spatial Flow Shift, Harbor Zoom & 13-Zone OD | ![](figures/fig1_network_delta_flow_chord.png) | [SVG](figures/fig1_network_delta_flow_chord.svg) · [PDF](figures/fig1_network_delta_flow_chord.pdf) |
| **Fig. 2** — Freight Detour, Safety Exposure & Annual Cost | ![](figures/fig2_freight_detour_safety.png) | [SVG](figures/fig2_freight_detour_safety.svg) · [PDF](figures/fig2_freight_detour_safety.pdf) |
| **Fig. 3** — Corridor Saturation, Ablation & Rebuild Cost | ![](figures/fig3_scenarios_ablation_cost.png) | [SVG](figures/fig3_scenarios_ablation_cost.svg) · [PDF](figures/fig3_scenarios_ablation_cost.pdf) |
| **Fig. 4** — Stakeholder Equity & Urban Safety Impacts | ![](figures/fig4_stakeholder_safety.png) | [SVG](figures/fig4_stakeholder_safety.svg) · [PDF](figures/fig4_stakeholder_safety.pdf) |
| **Fig. 5** — Calibration Validation & 7-Factor Sensitivity | ![](figures/fig5_calibration_sensitivity.png) | [SVG](figures/fig5_calibration_sensitivity.svg) · [PDF](figures/fig5_calibration_sensitivity.pdf) |

## Reproducing Results & Vector Figures

```bash
python Problem_1/code/q1_model_solve.py
python Problem_1/code/q1_visualize_oprize.py
```
