# Problem 2 — Project I: South Baltimore–Hanover–Downtown Bus Priority & 500 m Safe Pedestrian Corridor

Completed deliverables for **2025 ICM Problem D, Question 2 (v2.1)**. Project I directly addresses the secondary urban arterial spillover discovered in [Problem 1](../Problem_1/README.md) (`119.65 km` city `V/C > 0.85`, `93` degraded bus stops serving `21,065` riders, South Baltimore ↔ Port East car commute `+104.01%`), while preserving **zero spatial overlap** with West Baltimore `US-40` (strictly west of `-76.630°W`, reserved for Question 3).

---

## Directory & File Inventory

| Path | Description |
|---|---|
| `code/q2_model_solve.py` | End-to-end 4-module coupled solver (`Module 1` 58-route reconstruction → `Module 2` `2.0 km` walk-catchment contraction & 3-layer transit supergraph → `Module 3` `2×2` bridge policy & `BFW+Akçelik` damped fixed-point → `Module 4` ablation, night test, equity Gini, costs & sensitivity). |
| `code/q2_visualize_oprize.py` | Unified O-Prize / *Nature*-style vector figure generator (synced with Problem 1 palette, typography, and Baltimore vector water polygons). |
| `results/audit_58_routes.csv` | Route-by-route reconstruction audit for 58 active urban bus routes (hops, discontinuities, detours `>3×`, reconstructed km). |
| `results/b1_corridor_edges.csv` | Exact `169` directed Q1 road edges traversed by South 10 routes along `Hanover/Potee/Patapsco/Light/Charles` (`B1-a`, `B1-b`, `B1-c`), with `B1-b(1)` vs `B1-b(2)` treatments. |
| `results/table1_corridor_ablation.csv` | `S0–S4` ablation summary (`Δq=0` primary + `FP` coupled columns, costs, Gini, 30/45-min capture, cost-effectiveness). |
| `results/table2_bridge_bfw_feedback.csv` | Controlled `2×2` Hanover Bridge policy comparison (`B1-b(1)` vs `B1-b(2)` × `Δq=0` vs Fixed-Point). |
| `results/table3_stakeholders_night.csv` | 5 stakeholder groups + hypothetical post-game night stress test (`M&T Bank Stadium → Brooklyn`). |
| `results/table4_equity_sensitivity.csv` | `±30%` 7-factor sensitivity + `d_w ∈ {1.5, 2.0, 3.0} km` walk-cutoff radius checks. |
| `results/lorenz_accessibility_2649.csv` | Citywide `2,649` stop coordinates, `A_i(S0/S3/S4)`, `%ΔA_i`, `W1` shelter flag, and 7-zone assignment. |
| `results/edge_vc_diff_bridge.json` | Corridor link `Δ(V/C)` diffs around Hanover Bridge (`B1-b(1)` & `B1-b(2)`). |
| `results/w1_walk_edges_coords.json` | Coordinates of all `2,061` upgraded `W1` unprotected arterial walk edges (`40.84 cl-km`). |
| `results/q2_master_results.json` | Full structured output bundle (metadata, params, unit costs, transfer hubs, convergence logs, Lorenz curves). |
| `figures/fig1_corridor_blueprint.{svg,pdf,png}` | Corridor blueprint, `US-40` exclusion box, `73` new shelters, `B2` arc & Hanover Bridge zoom. |
| `figures/fig2_ablation_stakeholders.{svg,pdf,png}` | `S0–S4` stacked travel-time decomposition & stakeholder / night dumbbell chart. |
| `figures/fig3_bridge_bfw_feedback.{svg,pdf,png}` | `2×2` bridge `V/C` & Akçelik queue delay, damped fixed-point convergence & `Δ(V/C)` spillover map. |
| `figures/fig4_equity_cost_tornado.{svg,pdf,png}` | `2,649`-stop `ΔA_i` spatial map, `O_i`-weighted Lorenz curves & `±30%` Tornado sensitivity chart. |

---

## Compact Mathematical Formulation

All symbols follow concise 1–2 letter notation (`w`=walk, `b`=bus, `c`=car; `e`=link, `r`=route, `s`=stop):

1. **Safety-Perceived Walk Impedance** (`t_e^w = walk_time_sec_e / 60`, empirical dataset median `v_w = 1.35 m/s`; strictly zero penalty on `88,933` deduplicated low-speed residential/service streets):
   $$c_e^w = t_e^w \left[1 + \lambda_s \, I_a(e)\, I_u(e)\, \rho_e \right]$$
2. **Bus Running Time & Unreliable Wait Penalty** (`t_e^c` from Q1 `BFW+Akçelik`, `S0` reproduces Q1 `s=1`):
   $$t_e^b = \begin{cases} \eta_m t_e^c + \tau_d, & e \notin E_p \\ \gamma_p \max(t_e^{0,b}, \eta_p t_e^{0,c}) + \tau_d, & e \in E_p^{\ge 2} \\ \gamma_q t_e^c + \tau_d, & e \in E_p^{<2} \cup E_q \end{cases}, \qquad w_{r,s} = \frac{H_r}{2}(1 + \theta_b \bar{\rho}_r)(1 + \theta_u I_n(s))$$
3. **Capacity Reduction & Dual-Regime Road Feedback** (`C_e = 2,200 veh/h` inherited from Q1 `HAN` override):
   $$C_e' = C_e \frac{\ell_e - 1}{\ell_e}, \quad q_{od}^{(k+1)} = (1 - \omega) q_{od}^{(k)} + \omega \hat{q}_{od}(\mathbf{t}^{(k)}), \quad \omega = 0.50$$
4. **Rule-of-Half Welfare & Destination-Alighting-Weighted Accessibility** (`2,649` city stops → `2,654` stops):
   $$A_i = \sum_{j \in \mathcal{S}} D_j e^{-\beta_a T_{ij}}, \qquad G = \frac{\sum_{i,k \in \mathcal{S}_c} O_i O_k |A_i - A_k|}{2 \left(\sum_i O_i\right)\left(\sum_i O_i A_i\right)}$$

---

## Core Algorithms

1. **Backbone Tangent Inner-Product Route Reconstruction** (`58` urban routes, excluding `7` regional Commuter Buses & `1`-stop Route `62`): diameter terminals `T_1, T_2` → undirected road backbone → local tangent dot-product directional assignment (`d_s · u(τ)`) solving turning routes (e.g., `CityLink Silver`: `nb=46, sb=43, eb=16, wb=16, untagged=13`) → min-detour interior assignment + adjacent 2-opt → arterial-preferred `G_bus` shortest-path stitching.
   - Result: `4,177` hops, `38` discontinuities (`0.9%`), `83` detours `>3×` (`1.99%`). South 10 routes: `705` hops, `5` discontinuities (`0.7%`), `20` detours `>3×` (`2.84%`).
2. **Physical-Distance Walk-Catchment Contraction (`d_w ≤ 2.0 km`) + Exact 3-Layer Supergraph (`W`, `R`, `E`)**: locks reachable stop pairs strictly to physical road distance (`354,641` pairs invariant across `S0–S4`), applies congestion-aware walk cost `c_e^w` on the exact `E`-layer formulation so pure walking and 0-transfer bus trips pay `0` transfer penalty.
3. **Bi-Conjugate Frank-Wolfe (`BFW`) + Embedded Akçelik Queue Delay**: imported directly from Q1 v5.2 (`rel_gap ≤ 1e-4`), reproducing `S0` `TSTT = 36,795.4 veh-hr` (`0.009%` vs Q1's `36,791.9`) and `HAN_MaxVC = 0.740` (vs `0.743`).
4. **Damped Fixed-Point (`ω = 0.50`) Incremental Logit ↔ `BFW-UE`**: doubly-constrained Furness `7×7` internal-zone transit OD (`15,604.9 pax/h` total: `6,324.8` intra + `9,280.2` inter vs `17,694.0 pax/h` car inter = `34.4%` implied inter-zonal share); converges geometrically to `‖Δq‖∞ < 0.5 pax/h` in `5–7` outer iterations.

---

## Verified Key Results

### Geographic Boxes & Empirical Transfer Diagnosis
- **South Baltimore City Box** (`Baltimore City`, `Y < 39.256`): `126` stops, `12,871` riders, `14` base shelters (`11.1%` stop / `28.6%` rider coverage), `10` routes `{26, 29, 67, 69, 70, 71, 73, 75, SV, YW}`. County stop `4951` (Route `73`, `31` riders) is retained only for physical topology.
- **Dundalk / Tradepoint East Port Box** (`X > -76.548`, `39.225 ≤ Y < 39.285`): `31` stops, `4` routes `{63, 65, 163, NV}`. Intersection with South 10 routes is **empty**.
- **`S0` Empirical Transfer Hubs (SB → East Port)**: `CHARLES ST & PRATT ST nb` (`stop 121`, **`79.6%`**), `CALVERT ST btwn Pratt/Lombard nb` (`1604`, `7.6%`), `PRATT & CALVERT eb` (`1268`, `6.6%`). Top route pairs: **`SV → NV` (`40.9%`)**, **`SV → 65` (`37.6%`)**.
- **`W1` Upgrades** (`X ≥ -76.630`, `Y ≤ 39.305`): **`73` new shelters** (`60` in SB City → `74/126` stops, `93.0%` rider coverage; `13` on `B1` spine north of Middle Branch) + `2,061` unprotected arterial walk edges (`81.68 dir-km` / `40.84 cl-km`).

### Ablation Summary (`S0–S4`, `Δq = 0` Primary & `FP` Coupled)
| Scenario | Cost (\$M) | SB→CBD (min) | SB→Hosp (min) | SB→EP (min) | Gini `G` | `HAN` V/C (`Δq=0`) | Net Saved (`Δq=0`, pm/h) | CE (pm/\$M) | `FP` Shift (pax/h) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0_Baseline` | 0.00 | 36.43 | 45.51 | 69.09 | 0.2123 | 0.740 | 0.0 | 0.0 | 0.0 |
| `S1_W1_Only` | 36.54 | 34.80 | 44.37 | 67.71 | 0.2132 | 0.740 | +2,647.2 | +72.4 | +64.5 |
| `S2_B1_Only` | 12.81 | 34.74 | 44.36 | 67.43 | 0.2116 | 0.651 | +637.7 | +49.8 | +74.6 |
| **`S3_W1_B1`** | **49.35** | **33.09** | **43.08** | **66.02** | **0.2125** | **0.651** | **+3,488.4** | **+70.7** | **+146.2** |
| `S4_W1_B1_B2` | 53.85 | 30.77 | 41.65 | **52.53** | **0.2111** | 0.651 | **+5,431.2** | **+100.9** | **+205.0** |

### Controlled `2×2` Hanover Bridge Comparison
| Policy | Regime | `HAN` V/C | `HAN` Q-Delay (min) | `Appr` V/C | SB Cong (km) | `ΔTSTT` (veh-hr) | Net Saved (pm/h) | CE (pm/\$M) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`B1-b(1)` Preserve 2,200 + QJ** | `Δq=0` | **0.651** | **0.025** | 0.651 | 10.62 | +17.9 | **+3,488.4** | **+70.7** |
| **`B1-b(1)` Preserve 2,200 + QJ** | `FP` (6 it) | **0.653** | **0.026** | 0.653 | 10.62 | **−8.1** | **+4,147.0** | **+84.0** |
| `B1-b(2)` Hard drop (`1,320`) | `Δq=0` | 0.932 | **0.276** | 0.365 | 11.31 | +18.3 | +3,419.7 | +68.5 |
| `B1-b(2)` Hard drop (`1,320`) | `FP` (6 it) | 0.923 | **0.247** | 0.366 | 11.31 | −7.9 | +4,009.1 | +80.4 |

### Hypothetical Post-Game Night Stress Test (`M&T Bank Stadium → Brooklyn`)
Under assumed low-frequency night headways (`H_CL=30`, `H_LL=45`, `θ_u=0.80`): `S0 = 48.24 min` → `S1 = 45.12 min` → `S2 = 46.94 min` → `S3 = 44.00 min (−8.8%)` → `S4 = 43.98 min`.

---

## Honest Scientific Audit & Limitations

1. **`ΔTSTT = −8.1 veh-hr` vs `Car_PaxMin_Added = +788.9 pax-min` under `B1-b(1) FP`**: Total network vehicle-hours fall because `~127.1` cars leave the road (switching to transit), yet remaining drivers on corridor detours still experience a small net generalized delay — `36%` smaller than `+1,233.0 pax-min` under `Δq = 0`.
2. **Flat Citywide Gini under `S3` (`0.2123 → 0.2125`)**: Because `B1-c` (`Light/Charles St`) also boosts already well-served Downtown CBD stops, `S3` leaves citywide inequality essentially flat. Adding `B2` Cross-Harbor Express (`S4`) directly lifts underserved South Baltimore and Dundalk East Port, reducing Gini to **`0.2111`**.
3. **Why `B1-b(2)` Still Passes `V/C ≤ 1.05`**: Naive fixed-flow scaling predicted `V/C ≈ 1.24`, but Wardrop user equilibrium diverts `~465 veh/h` away from Hanover Bridge. Even post-rerouting, `B1-b(2)` drives bridge `V/C` up to **`0.932`**, spikes Akçelik queue delay **`11×` (`0.025 → 0.276 min`)**, and expands South Baltimore upstream congestion by `+0.69 km` (`10.62 → 11.31 km`). `B1-b(1)` wins cleanly on Criteria 2 & 3.
4. **Capital Cost Dominance in Tornado Chart**: `W1`'s `500 m` network hull over all `126` SB + `B1` spine stops spans `40.84 cl-km` (`\$34.7M` of `\$49.35M` `S3` cost using external FHWA/FTA/NACTO benchmark unit prices), making capital cost the largest driver of `CE` (`54.4–101.0 pax-min/\$M`).
5. **`β_m ±30%` FP Noise vs Monotonic Shift**: Under `FP`, inner `BFW-UE` (`rel_gap = 1e-4`) introduces ~`±0.015 min` link-time noise (`±250 pax-min` across `2.14M` system veh-min), while shifted ridership scales monotonically (`101.7 / 146.2 / 191.9 pax/h`).
6. **Night Stress Test `S1` Wait Uptick (`15.30 → 15.83 min`)**: Lowering walking stress shifts some stadium-to-Brooklyn shortest paths from a farther `CityLink` stop to a closer `LocalLink` stop — raising wait slightly while cutting walk stress (`20.81 → 18.54 min`) and net generalized time (`48.24 → 45.12 min`).
7. **Walk-Cutoff & External Parameter Caveats**: `d_w = 1.5 / 2.0 / 3.0 km` yields `ΔCBD = 3.34 min` (invariant) and `G(S3) = 0.2129 / 0.2125 / 0.2124`. `table3_stakeholders_night.csv` Auto row stores `veh-hr` (`36,795.4 → 36,813.3`) in the `S0_Min` column (flagged in `Key_Metric`). All transit headways, behavioral weights, night parameters, and unit capital costs are external assumptions — NOT official MTA/Baltimore figures.
