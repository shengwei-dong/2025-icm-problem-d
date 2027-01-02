# Problem 3 — Project II: West Baltimore US-40 Boulevard Transformation, Multimodal East–West BRT & Citywide QoL Evaluation

Completed deliverables for **2025 ICM Problem D, Question 3 (v3.2)**. Building directly on [Problem 1](../Problem_1/README.md) (`13`-zone `BFW+Akçelik` highway-freight equilibrium) and [Problem 2](../Problem_2/README.md) (`58`-route 3-layer multimodal transit supergraph & South Baltimore Project I), Question 3 designs **Project II** to heal West Baltimore's `2.06 km` depressed `US-40` *"Highway to Nowhere"* divide, constructs an unbiased **`M = 6` × `14`-indicator citywide Quality-of-Life (QoL) evaluation architecture**, quantifies **3a–3c** stakeholder benefits and construction/operational disruptions, and tests **Cross-City Orthogonal Synergy (`S_12 = C1 + C6`)** for the Mayor's Memo.

---

## 队友快速导读（论文写作与代码阅读指南）

1. **看建模思路与公式参数**：直接读 [`第三问建模思路.md`](第三问建模思路.md)（v3.2 定稿，已逐条落实 [`问题三v3.1模型审查与修改建议.md`](问题三v3.1模型审查与修改建议.md) 中的对称 `1,921` 支路基线 `P0`、设施分级安全系数 $f_{\text{fac}}$、`200 m` 联合走廊固定声学网格、去 `C5` 诱饵稳健性检验等全部修正）。
2. **看建模与求解代码（`code/q3_model_solve.py`）**：脚本顶部按 7 个清晰模块分段，且全部采用相对路径复用 Q1/Q2 引擎：
   - `Section 1–2`：走廊几何边界、`US-40` 凹槽 `6` 条拆除边与 `7` 条缝合边定义、对称西/南居住支路挂载与 `Q3RoadNetwork`（含施工期半幅/全封闭拓扑切换）。
   - `Section 3`：`Q3TransitEngine`（在 Q2 三层公交超图上扩展 `S1–S7` 步行缝合、西区 `100` 座新候车亭、`22.09 cl-km` 慢行改造、`30 mph` 中央 BRT 与 `B3` 东西快线）。
   - `Section 4–5`：`ω = 0.50` 阻尼不动点多模式均衡、Shapley 正交福利拆分（消除公交/步行重复计数）、`200 m` 声学网格、设施分级 `SRI`、夜间暴露与 `35%` CLT 防迫迁指数 `DPI`。
   - `Section 6–7`：`Shrinkage-CRITIC × KL` 组合赋权、`VIKOR`（`14 / 13 / 11` 嵌套消融 + `M = 5` 去 `C5` 检验）、`10,000` 次 Dirichlet 蒙特卡洛与 CSV/JSON 审计表导出。
3. **插论文配图（优先选用 `figures/mcm_paper/`）**：
   - 由 `code/q3_visualize_mcm.py` 调用内置 `code/plot_lib/{mcm_style,diagram_kit}.py` 生成，**宽度严格锁定 `6.5 in`（LaTeX `\includegraphics[width=\textwidth]` 零字号缩放）**，去除图内冗余标题，包含 **2 张纯矢量流程框架图（`01–02`）+ 7 张核心数据/空间图（`03–09`）**，文末附可直接复制的 LaTeX `\caption{}`。
   - 若组内讨论或 PPT 需要带顶部结论大标题的独立单图，可使用 `figures/single_clean/`（由 `code/q3_visualize_clean.py` 生成）。
4. **插论文三线表（直接读 `results/*.csv`）**：
   - 表 1 方案总览：`results/table1_citywide_candidates.csv`
   - 表 2 利益相关者（3a/3b）：`results/table2_stakeholders_3ab.csv`
   - 表 3 施工与运营扰动安全（3c）：`results/table3_disruptions_safety_3c.csv`
   - 表 4 多准则排名与蒙特卡洛稳健性：`results/table4_evaluation_ranking.csv`
   - 表 5 市长备忘录南北×东西协同增益：`results/table5_mayor_memo_synergy.csv`

---

## Directory & File Inventory

| Path | Description |
|---|---|
| `第三问建模思路.md` | Complete v3.2 mathematical modeling blueprint incorporating all collaborator technical review items (`P1-1` to `P1-4`, `P2-1` to `P2-4`). |
| `问题三v3.1模型审查与修改建议.md` | Collaborator technical audit of v3.1 (facility-differentiated `SRI`, `200 m` union acoustic grid, symmetric residential subgraph, Leave-`C5`-Out check). |
| `code/q3_model_solve.py` | Unified symmetric `P0` + `C1–C6` + `S_12` coupled solver (`BFW+Akçelik` ↔ 3-layer transit supergraph ↔ damped fixed-point mode shift ↔ 3c work-zone & calming shock ↔ Shrinkage-CRITIC + KL-entropy + VIKOR + `10,000`-draw Monte Carlo). |
| `code/q3_visualize_mcm.py` | **Primary `mcm-figures` publication suite** (`plot_lib/mcm_style.py` + `diagram_kit.py`, locked `ocean` theme, exact `6.5 in` physical page width, zero internal title clutter, 2 vector flowcharts + 7 data/spatial figures). |
| `code/q3_visualize_clean.py` | Companion single-chart preview generator (`figures/single_clean/`). |
| `code/plot_lib/{mcm_style,diagram_kit}.py` | Vendored `mcm-figures` style & vector schematic engines for standalone team reproducibility. |
| `results/htn_graph_surgery_audit.csv` | Exact `6` removed `US-40` trench edges (`P0` flows & MDOT `B240040` / Exit 4 ramp validation) + `5` drive/walk N–S stitches (`S1–S5`) + `2` pedestrian greenways (`S6–S7`). |
| `results/table1_citywide_candidates.csv` | Master physical & economic comparison across `P0`, `C1–C6`, and `S_12` (CapEx, reclaimed land, `ΔA`, bus/walk welfare, mode shift, key OD times, `PDR`, Gini, `CE`, `ΔTSTT`). |
| `results/table2_stakeholders_3ab.csv` | `9` stakeholder metrics covering West/South transit riders, cross-trench pedestrians, night exposure, hospital workers (`JHH/UMMC`), EMS trauma response, suburban auto drivers, MARC rail commuters, and stadium night visitors. |
| `results/table3_disruptions_safety_3c.csv` | Construction staging (`C-Full` vs `C-Phased` work-zone BFW shock), residential cut-through VKT, `200 m` fixed union-grid noise drop, `SRI` link + intersection KSI safety, `PSI` CPTED & `DPI` CLT displacement audit. |
| `results/table4_evaluation_ranking.csv` | Unbiased `M = 6` citywide VIKOR (`S, R, Q`), nested ablations (`14-Ind`, `13-Ind No-Land`, `11-Ind Pure-Transport`), `M = 5` Leave-`C5`-Out decoy test, Tier-2 `CE`, and `10,000`-draw Dirichlet win rates. |
| `results/table5_mayor_memo_synergy.csv` | Additive (`C1 + C6`) vs coupled (`S_12`) cross-city synergy audit for the Mayor's Policy Memo. |
| `results/lorenz_q3_2649.csv` | Citywide `2,649` Baltimore City bus stops with `Rider_On` weights and `A_i(P0, C1, C4, C6, S_12)` accessibility trajectories. |
| `results/q3_master_results.json` | Complete structured output archive (weights, raw `6 × 14` indicator matrix, sensitivity sweeps, convergence logs, construction shocks, and scenario dictionaries). |
| `figures/single_clean/fig_q3_single_01_corridor_map.{svg,pdf,png}` | Single-chart spatial blueprint of West Baltimore `US-40` surgery, `30 mph` median BRT, `B3` spine, `5` N–S stitches, `14.24 ha` green/CLT land & `100` new shelters. |
| `figures/single_clean/fig_q3_single_02_vikor_frontier.{svg,pdf,png}` | VIKOR compromise frontier (`S_m` vs `R_m`) across `C1–C6` with iso-`Q` contours and ablation box. |
| `figures/single_clean/fig_q3_single_03_stakeholders_dumbbell.{svg,pdf,png}` | `3a/3b` multi-stakeholder door-to-door travel-time dumbbell chart (`P0` → `C6` → `S_12`). |
| `figures/single_clean/fig_q3_single_04_disruption_mitigation.{svg,pdf,png}` | `3c` construction staging (`C-Full` vs `C-Phased` Braess funnel discovery) & operational calming/CLT mitigation. |
| `figures/single_clean/fig_q3_single_05_mc_robustness.{svg,pdf,png}` | `10,000`-draw Policy-Centered & Uniform-Simplex Dirichlet Monte Carlo Rank-1 win probabilities. |
| `figures/single_clean/fig_q3_single_06_mayor_lorenz_synergy.{svg,pdf,png}` | Signed Lorenz accessibility shift (`ΔL(p) × 10³`) comparing `C1`, `C6`, and orthogonal `S_12`. |

---

## v3.2 Mathematical Formulation & Technical Safeguards

1. **Symmetric Unified Baseline Network (`P0`)**:
   - Augments Problem 1's `27,501`-edge arterial graph symmetrically with **`1,921` corridor residential edges** (`1,038` in West Baltimore `WB_FULL` [`102.54 dir-km`] + `883` within `500 m` of South Baltimore `B1` [`87.96 dir-km`]) so residential cut-through spillover `ΔVKT_res` (`I11`) is measured without geographic bias across `C1–C6`.
   - Applies documented `2,200 veh/h` (`2`-lane) capacity correction to two `150 m` `1`-lane OSM stub tags on `W Franklin` (`49502979→49502982`) and `W Mulberry` (`49519849→49508533`). Reproduces `TSTT(P0) = 36,765.1 veh-hr/h` (`rel_gap = 9.2×10⁻⁵`).

2. **Empirical `US-40` Graph Surgery & Project II (`C6`) Design**:
   - **Trench Removal**: `US-40` depressed trench (`2.06 km`, `6` directed edges) carries only `1,325.1–1,410.1 veh/h` in `P0` (`V/C = 0.221–0.353`; MDOT `B240040` `AADT = 26,582`, directional peak `1,116 veh/h`; I-95 Exit 4 ramps `650 / 568 veh/h`), severing Harlem Park / Sandtown from Poppleton / Franklin Square (`PDR = 1.4186`).
   - **Reconnection & Multimodal Spine**: Replaces trench with a `30 mph` urban boulevard + **center-running dedicated Median BRT** (`30 mph` cruise + `0.05 min/int` residual TSP across `13` signalized crossings), **`5` at-grade N–S road/walk stitches (`S1–S5`) + `2` pedestrian greenways (`S6–S7`)**, **`B3` East–West Express** (`MARC West Baltimore → Poppleton → Charles Center → Johns Hopkins Hospital`, `H = 10 min` peak), **`100` new lit shelters** in `WB_FULL` (including `0 → 5` shelters at `MARC_WB`, `5,397 riders/day`), **`22.09 cl-km` Complete Streets**, **`13.99 cl-km` residential traffic calming** (`+0.58 min/km`), and **`14.24 ha` reclaimed parkway & `35%` Community Land Trust (CLT) affordable housing land**.

3. **Facility-Differentiated Safety Risk Index (`SRI`, `I9`) & `200 m` Union Acoustic Grid (`I12`)**:
   $$\text{SRI}(C_m) = \sum_{e \in E_d(C_m)} f_{\text{fac}}(e)\, q_e L_e \left(\frac{v_e}{v_{\text{ref}}}\right)^{2.5} \phi_{\text{prot}}(e) + \eta_{\text{int}} \sum_{k \in \mathcal{V}_{\text{new}}(C_m)} \frac{\sqrt{Q_{\text{maj},k}\, Q_{\text{min},k}}}{1000}$$
   $$\Delta \bar{L}_{\text{eq}}(C_m) = \frac{1}{|\mathcal{G}|} \sum_{g \in \mathcal{G}} 10 \log_{10}\!\left(\frac{E_g(C_m) + E_{\text{bg}}}{E_g(P_0) + E_{\text{bg}}}\right), \qquad |\mathcal{G}| = 226\text{ cells }(200\text{ m}\times 200\text{ m}), \; E_{\text{bg}} = 30{,}000\text{ veh}\cdot\text{m/h}$$
   where $f_{\text{fac}}(e) \in \{0.45\text{ (motorway)},\, 1.00\text{ (arterial)},\, 0.85\text{ (local)}\}$ reflects access-controlled grade separation while charging $\eta_{\text{int}} = 0.25$ for newly created at-grade signalized crossings.

4. **3-Tier Citywide QoL Decision Framework (`M = 6` Unbiased Candidates × `14` Physical Indicators)**:
   - **Shrinkage-CRITIC** ($\Sigma_{\text{shr}} = 0.5\,\Sigma_{\text{sample}} + 0.5\,I_{14}$ to regularize small-sample $M=6 < K=14$ rank deficiency) fused via **minimum-KL-divergence** (`α = 0.50`) with balanced `4`-dimension (`0.25` each) policy priors, feeding **VIKOR** ($\nu = 0.50$, verified over `[0.3, 0.7]`), **Tier-2 Capital Efficiency (`CE`)**, **`10,000`-draw Dirichlet Monte Carlo**, and **Tier-3 `S_12` Synergy**.

---

## Verified Quantitative Results

### 1. Citywide Candidate Matrix (`C1–C6`) & Cross-City Synergy (`S_12`)

| Scenario | Description | CapEx (\$M) | Land (ha) | Bus Saved (pm/h) | Walk Saved (pm/h) | Shift (pax/h) | WB→CBD (min) | WB→JHH (min) | SB→EP (min) | `PDR` | `-ΔGini (×10⁻³)` | Net Welfare (pm/h) | `CE` (pm/\$M) | `ΔTSTT` (vh/h) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P0` | Symmetric Unified Baseline | 0.00 | 0.00 | 0.0 | 0.0 | 0.0 | 28.69 | 33.84 | 70.30 | 1.4186 | 0.00 | 0.0 | 0.0 | 0.00 |
| `C1` | **Project I**: South Balt. `W1+B1+B2` | 53.85 | 0.00 | +6,504.6 | **+812.4** | +213.4 | 28.58 | 33.84 | **52.57** | 1.4186 | **+1.38** | +6,361.1 | +118.1 | **−22.30** |
| `C2` | `US-40` Full Boulevard Only (No BRT) | 55.50 | **16.42** | −1,682.4 | −40.6 | −19.4 | 29.11 | 34.36 | 70.24 | **1.3744** | +0.36 | −4,872.4 | −87.8 | +47.73 |
| `C3` | `US-40` East Partial Infill Only | 19.78 | 6.09 | +471.5 | −75.2 | +14.8 | 28.72 | 33.57 | 70.21 | 1.3921 | −0.44 | −371.3 | −18.8 | +10.09 |
| `C4` | Surface EW-BRT Only (`US-40` Intact) | **17.16** | 0.00 | +4,992.3 | −193.2 | +119.0 | 28.00 | 30.49 | 70.13 | 1.4186 | −1.87 | +3,354.0 | **+195.5** | +8.80 |
| `C5` | `US-40` Structural Highway Lid Cap | 183.31 | 5.14 | +666.1 | +18.4 | +14.9 | 28.58 | 33.40 | 70.30 | 1.3864 | −0.73 | +615.0 | +3.4 | −0.51 |
| **`C6`** | **Project II**: `US-40` Blvd + Median BRT | **100.06** | **14.24** | **+12,232.5** | −101.0 | **+299.7** | **27.31** | **29.90** | 68.36 | **1.3744** | **+0.72** | **+8,831.6** | **+88.3** | +11.25 |
| **`S_12`** | **Cross-City Blueprint (`C1 + C6`)** | **153.91** | **14.24** | **+18,541.7** | **+807.4** | **+508.9** | **27.16** | **29.89** | **51.94** | **1.3744** | **+1.89** | **+14,931.5** | **+97.0** | **−7.24** |

### 2. Multi-Criteria VIKOR Evaluation, Nested Ablations & `10,000`-Draw Monte Carlo

| Candidate | CapEx (\$M) | Tier-2 `CE` | `S_m` (14-Ind) | `R_m` (14-Ind) | `Q_m` (14-Ind) | Rank (14-Ind) | Rank (13-Ind No Land) | Rank (11-Ind Pure Trans) | Rank (`M=5` No `C5`) | MC Uniform Win % | MC Policy-Centered Win % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C6` (Project II)** | 100.06 | +88.3 | 0.3845 | 0.0753 | **0.0842** | **#1** | **#2** | #3 | **#1** | **36.48%** | **40.20%** |
| **`C1` (Project I)** | 53.85 | +118.1 | **0.3457** | 0.0935 | 0.5000 | #4 | **#1** | **#1** | #3 | **53.73%** | **47.23%** |
| `C3` (East Infill) | 19.78 | −18.8 | 0.5900 | 0.0749 | 0.3899 | #2 | #3 | #4 | #2 | 5.93% | 6.31% |
| `C5` (Highway Lid) | 183.31 | +3.4 | 0.6361 | **0.0743** | 0.4456 | #3 | #4 | #2 | *excl.* | 1.83% | 2.04% |
| `C2` (Blvd Only) | 55.50 | −87.8 | 0.6116 | 0.0791 | 0.5315 | #5 | #5 | #6 | #4 | 2.03% | 4.22% |
| `C4` (Surface BRT) | **17.16** | **+195.5** | 0.6716 | 0.0935 | 1.0000 | #6 | #6 | #5 | #5 | 0.00% | 0.00% |

- **Strict VIKOR Compromise Dominance (`14-Ind`)**: **`C6`** achieves `Q = 0.0842` with acceptable advantage `ΔQ = 0.3057 ≥ DQ = 0.200` and #2 in `S_m`, passing **both VIKOR C1 and C2** conditions. Removing high-cost `C5` (`M = 5` Leave-`C5`-Out decoy test) preserves **`C6` at #1** (`Q = 0.1328`, `ΔQ = 0.2563 ≥ DQ = 0.250`).
- **3-Tier Budget Guidance**:
  - *Comprehensive Urban Healing & QoL (`14-Ind`)*: **`C6` (`\$100.06M`)** is the unique compromise winner (`+8,831.6 pm/h` net welfare, `14.24 ha` green/CLT land, `-0.289 dB(A)` union-grid noise drop).
  - *Pure Transport Budget (`13-Ind / 11-Ind`, `≤ \$55M`)*: **`C1` (`\$53.85M`)** ranks **#1** when land reclamation (`I5`) is excluded (`CE = 118.1 pm/\$M`, `ΔTSTT = -22.3 veh-hr/h`, `-17.20 risk-km` KSI); **`C1` + `C6` capture `87.43%–90.21%`** of all `10,000` Monte Carlo weight draws. Under ultra-lean fiscal triage (`< \$20M`), `C4` (`\$17.16M`) yields the highest marginal `CE = 195.5 pm/\$M` but leaves the `US-40` divide untouched (`Q = 1.000`).
  - *Mayor's Cross-City Blueprint (`S_12 = C1 + C6`, `\$153.91M`)*: Orthogonal pairing of South–North `C1` and West–East `C6` at Charles Center shifts **`508.9 pax/h`** from cars to transit, **reversing `C6`'s standalone `+11.25 veh-hr/h` road delay into a net citywide congestion drop (`ΔTSTT = -7.24 veh-hr/h`)**, delivering **super-additive KSI crash reduction (`-21.40 > 17.20 + 3.76 = -20.95 risk-km`)**, cutting citywide Gini by **`-1.89 × 10⁻³`** (`0.21439 → 0.21250`), and cutting West Baltimore → East Port job travel time from `62.99 → 54.98 min (-12.7%)`.

### 3. `3a–3c` Stakeholder Impacts & Disruption Mitigation

- **Stakeholder Gains (`P0 → C6`)**: West Baltimore → `JHH / UMMC` essential hospital workers **`29.39 → 26.52 min (-9.75%)`**; `MARC West Baltimore → CBD` multimodal rail commuters **`19.74 → 18.49 min (-6.33%)`**; West Baltimore `307` stops → CBD **`28.69 → 27.31 min (-4.81%)`**; cross-trench pedestrian detour `PDR` **`1.4186 → 1.3744 (-3.12%)`**; night unsheltered/arterial exposure saved **`+2,746.0 pax-min/h`**; West suburban auto commuters (`I-70 / Arbutus → CBD`) virtually unchanged (**`24.08 → 24.05 min`**); citywide Level-I Trauma EMS peak auto response **`5.601 → 5.589 min (-0.22%)`**.
- **3c Disruption Discoveries**:
  1. **Mid-Trench Braess Construction Funnel (`C2 / C6`)**: While half-width work-zone staging slashes peak construction delay on surface corridors (`C1: 9.14 → 0.99 vh/h [-89%]`, `C4: 16.85 → 8.32 vh/h [-51%]`), keeping half of the `50 mph` `US-40` trench open creates a **mid-trench Braess funnel (`32.43 vs 26.34 vh/h`, `+23%`)** by funneling vehicles into a single-lane mid-trench transition ramp. Clean full-trench closure up front with `2`-lane `W Franklin / W Mulberry` rim routing is strictly optimal.
  2. **Neighborhood Cut-Through Elimination**: `13.99 cl-km` traffic calming (`+0.58 min/km`) eliminates **`100%` of West Baltimore residential cut-through VKT (`86.19 → 0.00 veh-km/h` in `C6`)**.
  3. **Anti-Displacement CLT Lock**: Locking `35%` of reclaimed `US-40` land into Community Land Trust affordable housing cuts West Baltimore's Displacement Pressure Index (`DPI`) from **`0.0788 → 0.0512 (-35.0%)`**, while CPTED lit shelters raise `PSI` from `0.411 → 0.610 (+48.4%)`.

---

## Honest Scientific Audit & Limitations

1. **Why `C6` Has `I4_walk = -101.0 pax-min/h` Standalone (`+807.4` under `S_12`)**: Dedicating surface east–west bus priority lanes east of Fremont (`E1/E2` Downtown `Franklin/Mulberry/Lombard/Pratt/Fayette`, east of `WB_FULL`'s `-76.624°W` boundary) slightly raises `V/C` on Downtown arterials where `W2` Complete Streets were not installed, producing a small net daytime walk-stress dip (`-101.0 pm/h`) despite strong walk improvements inside West Baltimore (`PDR -3.1%`, night exposure `+2,746.0 pm/h`). Pairing `C6` with `C1` (`S_12`) adds Downtown/South `W1` protection and mode shift, restoring **`+807.4 pax-min/h`** net walk savings.
2. **Residual `33.51 veh-km/h` Residential Spillover East of `-76.624°W`**: Traffic calming eliminates `100%` of cut-through inside `WB_FULL` (`0.00 veh-km/h`), but `33.51 veh-km/h` spillover appears on uncalmed Mount Vernon / Downtown edge residential links (`SB/Central` subgraph), motivating Phase-2 calming extension east to MLK Blvd / N Greene St.
3. **Why `C2` (Boulevard Without BRT) Fails (`Net Welfare = -4,872.4 pm/h`, `ΔTSTT = +47.73 vh/h`)**: Removing `US-40` *without* high-capacity Median BRT & `B3` Express shifts zero drivers to transit (`-19.4 pax/h` reverse shift from slower mixed-traffic buses) while adding `+0.634 risk-km` intersection conflict penalty (`ΔSRI = -2.41` net safety worsening). Multimodal transit replacement (`C6`) is physically indispensable for highway-to-boulevard removal.
4. **External Parameter Caveat**: All MTA headways, behavioral logit/stress elasticities, night service headways, `200 m` acoustic energy floor (`E_bg`), and FHWA/FTA/NACTO unit capital costs are transparent literature benchmarks rather than official Baltimore DOT / MDOT engineering estimates.

---

## Publication Figure Suite (`mcm-figures` Skill — `figures/mcm_paper/`)

All primary paper figures are built at exact physical page width (`ms.FULL_W = 6.5 in`, `8 pt` Arial + `STIX` math, locked `ocean` palette, zero internal title clutter) in `.pdf` (Type-42 vector), `.svg`, and `300-DPI .png`:

1. **`fig_q3_mcm_01_overview_hub`** (*Diagram — `diagram_kit`*): Multi-source Baltimore network inputs → Bi-level `BFW+Akçelik` ↔ 3-layer transit equilibrium hub → `3a / 3b / 3c` sub-tasks → Mayor's Policy Memo.
2. **`fig_q3_mcm_02_eval_pipeline`** (*Diagram — `diagram_kit`*): Two-tier citywide QoL evaluation pipeline (`14` orthogonal indicators across `D1–D4` → Shrinkage-CRITIC × KL weight fusion → VIKOR, `10,000`-draw MC & 3-tier decisions).
3. **`fig_q3_mcm_03_corridor_map`** (*Spatial GIS — `mcm_style`*): West Baltimore `US-40` trench removal (`6` edges), `30 mph` center-running Median BRT, `B3` Express spine, `5` N–S stitches, `14.24 ha` green/CLT land & `100` new lit shelters.
4. **`fig_q3_mcm_04_decision_heatmap`** (*Annotated Matrix — `mcm_style`*): Ranked `6 × 14` normalized QoL utility matrix $Z_{mk} \in [0, 1]$ paired with top-axis KL fused weights $w_k^*$ (`%`).
5. **`fig_q3_mcm_05_vikor_frontier`** (*Compromise Frontier — `mcm_style`*): VIKOR group utility loss $S_m$ vs maximum individual regret $R_m$ across `C1–C6` with iso-$Q$ contours and Utopia star.
6. **`fig_q3_mcm_06_mc_ridgeline`** (*Ridgeline KDE + Forest — `mcm_style`*): **(a)** `10,000`-draw Policy-Centered Dirichlet Monte Carlo kernel density ridges of $Q_m$; **(b)** `14-Ind` nominal vs `5–95%` interval vs `11-Ind` pure-transport ablation & win rates.
7. **`fig_q3_mcm_07_stakeholders`** (*Dumbbell — `mcm_style`*): `3a & 3b` door-to-door generalized travel-time shifts across `6` stakeholder groups (`P0` → `C6` → `S_12`).
8. **`fig_q3_mcm_08_construction_braess`** (*Dumbbell — `mcm_style`*): `3c` construction work-zone peak network delay (`C-Full` vs `C-Phased`), revealing the `+23%` mid-trench Braess funnel on `C2/C6`.
9. **`fig_q3_mcm_09_mayor_lorenz`** (*Curve — `mcm_style`*): Mayor's Memo `2,649`-stop signed Lorenz accessibility shift $[L(p)-L_0(p)]\times 10^3$ comparing `C1`, `C6`, and orthogonal `S_12`.

*(Companion preview figures with embedded slide-style headers are also preserved in `figures/single_clean/`.)*

### Ready-to-Use LaTeX Figure Captions (`\includegraphics[width=\textwidth]`)

```latex
% Fig 01 — Bi-level Hub Overview
\caption{\textbf{Bi-level coupled simulation and Question 3 evaluation architecture.} Multi-source Baltimore network inputs drive a damped fixed-point equilibrium coupling BFW+Ak\c{c}elik road assignment with the 3-layer transit supergraph across Project II surgery (3a), 14-indicator VIKOR ranking (3b), disruption mitigation (3c), and the Mayor's Policy Memo.}

% Fig 02 — Two-Tier Evaluation Pipeline
\caption{\textbf{Two-tier orthogonal Quality-of-Life (QoL) evaluation pipeline.} Fourteen non-overlapping physical metrics across four dimensions are fused via Shrinkage-CRITIC and policy priors under minimum KL divergence, feeding VIKOR compromise ranking, 10,000-draw Dirichlet Monte Carlo, and 3-tier budget decisions.}

% Fig 03 — Project II Spatial Blueprint
\caption{\textbf{Project II (\texttt{C6}) spatial surgery across West Baltimore's \texttt{US-40} corridor.} Six underutilized depressed freeway edges ($V/C=0.11\text{--}0.35$) are replaced by a $30\text{ mph}$ boulevard with center-running Median BRT, the \texttt{B3} East--West Express spine to Charles Center and Johns Hopkins Hospital, five at-grade N--S stitches (\texttt{S1--S5}), $14.24\text{ ha}$ of reclaimed green/CLT land, and 100 new lit shelters.}

% Fig 04 — 6x14 Decision Heatmap
\caption{\textbf{Normalized $6\times 14$ QoL utility matrix $Z_{mk}\in[0,1]$ and fused KL weights $w_k^*$.} Candidates are ordered by VIKOR compromise rank (\#1 \texttt{C6} to \#6 \texttt{C4}); vertical white dividers separate mobility, urban healing/safety, equity/noise, and cost/disruption dimensions.}

% Fig 05 — VIKOR Compromise Frontier
\caption{\textbf{VIKOR group utility loss $S_m$ versus maximum individual regret $R_m$ across $M=6$ citywide candidates.} Dotted contours denote constant $Q_m$ ($\nu=0.50$); Project II (\texttt{C6}, $Q=0.084$) achieves strict compromise dominance ($\Delta Q=0.306\ge DQ=0.200$) and remains \#1 under Leave-\texttt{C5}-Out ($M=5$).}

% Fig 06 — Monte Carlo Ridgeline + Forest Ablation
\caption{\textbf{Weight uncertainty propagation and nested indicator ablation.} \textbf{(a)} Kernel density ridges and 5--95\% intervals of $Q_m$ across $N=10{,}000$ policy-centered Dirichlet draws. \textbf{(b)} Nominal 14-indicator full-QoL scores versus 11-indicator pure-transport ablation and Rank-1 win shares.}

% Fig 07 — Stakeholder Door-to-Door Shifts
\caption{\textbf{Multi-stakeholder generalized door-to-door travel-time shifts (\texttt{P0} $\rightarrow$ \texttt{C6} $\rightarrow$ \texttt{S\_12}).} Hospital workers ($-9.7\%$), MARC rail commuters ($-6.3\%$), and West Baltimore transit riders ($-4.8\%$) gain substantially while West suburban auto drivers face negligible change ($-0.1\%$).}

% Fig 08 — 3c Construction Braess Funnel
\caption{\textbf{Construction work-zone peak network delay ($\Delta\mathrm{TSTT}_{\mathrm{con}}$) under full closure versus half-width staging ($\zeta=0.75$).} Half-width staging cuts surface-corridor delay by $51\%\text{--}89\%$ (\texttt{C4}, \texttt{C1}), whereas leaving half of the $50\text{ mph}$ \texttt{US-40} trench open in \texttt{C2/C6} triggers a $+23\%$ mid-trench Braess funnel ($26.3\rightarrow 32.4\text{ veh-h/h}$).}

% Fig 09 — Mayor's Memo Signed Lorenz Synergy
\caption{\textbf{Signed boarding-weighted Lorenz accessibility shift $[L(p)-L_0(p)]\times 10^3$ across all 2,649 Baltimore City bus stops.} Combining South--North \texttt{C1} and West--East \texttt{C6} (\texttt{S\_12}) delivers progressive citywide equity gains ($\Delta G=-1.89\times 10^{-3}$), reverses \texttt{C6}'s standalone auto delay into net congestion relief ($-7.2\text{ veh-h/h}$), and yields super-additive KSI crash risk reduction ($-21.40\text{ risk-km}$).}
```

---

## Reproducibility

```bash
python Problem_3/code/q3_model_solve.py
python Problem_3/code/q3_visualize_mcm.py
python Problem_3/code/q3_visualize_clean.py
```
