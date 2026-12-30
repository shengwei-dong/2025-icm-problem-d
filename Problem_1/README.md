# Problem 1 — Key Bridge Collapse & Rebuild Analysis (v5.2 Final)

## Directory Structure & File Annotations

```text
Problem_1/
├── code/
│   ├── q1_model_solve.py          # [求解代码] v5.2 主求解器：13小区路网重构 + 双共轭 Frank-Wolfe (BFW) + 嵌入式 Akçelik 排队 + 双层熵正则 ODME + Option A 货运 + 7因素敏感性
│   ├── q1_visualize_oprize.py     # [生图代码 · O奖顶刊版] 生成 5 张 O 奖/Nature 风格图（含 13 小区 OD 和弦图、跨港放大插图、哑铃图、多指标热力矩）→ figures/oprize/
│   └── q1_visualize.py            # [生图代码 · 标准科研版] 生成 5 张标准统一配色科研对比图 → figures/standard/
├── figures/
│   ├── oprize/                    # O 奖顶刊风格全套矢量图（.svg + .pdf + 300-DPI .png，共 15 文件）
│   └── standard/                  # 标准科研风格全套矢量图（.svg + .pdf + 300-DPI .png，共 15 文件）
├── results/
│   ├── tables_index.md            # 表格编号与官方简短标题索引
│   ├── q1_master_results.json     # 全量结构化指标（情景、AON、公交暴露、创伤可达性、货运、敏感性）
│   ├── od_matrix_P1_calibrated.csv / od_matrix_P2_reverse.csv  # 13×13 校准/反向高峰 OD 矩阵
│   ├── table1_calibration_validation.csv   # 17 站校准与样本外验证拟合表
│   ├── table2_scenarios_summary.csv        # 10 核心情景汇总表
│   ├── table3_stakeholders_summary.csv     # 5 类利益相关者与安全指标表
│   ├── table4_sensitivity_analysis.csv     # 7 因素 11 组敏感性分析表
│   ├── edge_flow_diff_P1.csv               # 路段流量变化 ΔV 明细（Fig. 1 绘图数据）
│   └── freight_paths_coords.json           # Option A 货运绕行轨迹坐标
└── README.md
```

## Algorithms & Model Summary (v5.2)

1. **Complete 13-Zone Regional Cordon** (`N = 14,582` nodes, `M = 27,518` directed edges open): 7 internal zones (`Z1, Z3–Z8`) + 6 radial interstate gateways (`Z2` I-97 South, `Z9` I-95/I-695 NE, `Z10` I-95/I-895 SW, `Z11` I-83 North, `Z12` I-795 NW, `Z13` I-70 West), plus 10 city–county boundary stitches, 14 `E_KB,north` closed control edges, 1.60 km Key Bridge gap, `v_HP`/`v_I97` south ring closure, and capped MD 173 link.
2. **Bi-Conjugate Frank-Wolfe (BFW, Mitradjieva & Lindberg 2013)**: Solves Beckmann UE with BPR + embedded Akçelik queue delay (`rel_gap = 0.000083–0.000100` in 82–167 iterations).
3. **Bi-Level Entropy-Regularized WLS ODME**: Gravity prior refined via alternating BFW-UE and bounded **L-BFGS-B** against 12 calibration stations (`1.08%` MAPE; Harbor 4 `1.56%`) and 5 held-out validation stations (`8.21%` on 4 mainline stations).
4. **Safety, Bus Exposure & Option A Freight**: Constrained Dijkstra for restricted HazMat/oversized routing (`+35.89 mi / +45.80 min` on I-695 W, 0 bus stops vs. 44 stops if unregulated), vectorized `≤ 100 m` surface arterial bus exposure (`93` degraded stops / `21,065` riders in P1), and Level-I trauma center access.

## Reproducing Results & Both Figure Sets

```bash
python Problem_1/code/q1_model_solve.py          # 求解 v5.2 全部结果 → Problem_1/results/
python Problem_1/code/q1_visualize_oprize.py     # 生成 O 奖风格矢量图 → Problem_1/figures/oprize/
python Problem_1/code/q1_visualize.py            # 生成标准科研矢量图 → Problem_1/figures/standard/
```

## Figures Gallery

### Set A: O-Prize / Journal Style (`figures/oprize/`, by `q1_visualize_oprize.py`)

| Figure | Preview | Vector Files |
|---|---|---|
| **Fig. 1** — Spatial Flow Shift, Harbor Zoom & 13-Zone OD | ![](figures/oprize/fig1_network_delta_flow_chord.png) | [SVG](figures/oprize/fig1_network_delta_flow_chord.svg) · [PDF](figures/oprize/fig1_network_delta_flow_chord.pdf) |
| **Fig. 2** — Freight Detour, Safety Exposure & Annual Cost | ![](figures/oprize/fig2_freight_detour_safety.png) | [SVG](figures/oprize/fig2_freight_detour_safety.svg) · [PDF](figures/oprize/fig2_freight_detour_safety.pdf) |
| **Fig. 3** — Corridor Saturation, Ablation & Rebuild Cost | ![](figures/oprize/fig3_scenarios_ablation_cost.png) | [SVG](figures/oprize/fig3_scenarios_ablation_cost.svg) · [PDF](figures/oprize/fig3_scenarios_ablation_cost.pdf) |
| **Fig. 4** — Stakeholder Equity & Urban Safety Impacts | ![](figures/oprize/fig4_stakeholder_safety.png) | [SVG](figures/oprize/fig4_stakeholder_safety.svg) · [PDF](figures/oprize/fig4_stakeholder_safety.pdf) |
| **Fig. 5** — Calibration Validation & 7-Factor Sensitivity | ![](figures/oprize/fig5_calibration_sensitivity.png) | [SVG](figures/oprize/fig5_calibration_sensitivity.svg) · [PDF](figures/oprize/fig5_calibration_sensitivity.pdf) |

### Set B: Standard Unified Scientific Style (`figures/standard/`, by `q1_visualize.py`)

| Figure | Preview | Vector Files |
|---|---|---|
| **Fig. 1** — Baltimore 13-Zone Network and Collapse Flow Shift | ![](figures/standard/fig1_network_and_delta_flow.png) | [SVG](figures/standard/fig1_network_and_delta_flow.svg) · [PDF](figures/standard/fig1_network_and_delta_flow.pdf) |
| **Fig. 2** — Cross-Harbor Freight Detours and Exposure | ![](figures/standard/fig2_freight_detour_comparison.png) | [SVG](figures/standard/fig2_freight_detour_comparison.svg) · [PDF](figures/standard/fig2_freight_detour_comparison.pdf) |
| **Fig. 3** — Corridor Saturation and Rebuild Benefit | ![](figures/standard/fig3_scenario_vc_and_delay.png) | [SVG](figures/standard/fig3_scenario_vc_and_delay.svg) · [PDF](figures/standard/fig3_scenario_vc_and_delay.pdf) |
| **Fig. 4** — Stakeholder Burden and Safety Impact | ![](figures/standard/fig4_stakeholder_and_safety.png) | [SVG](figures/standard/fig4_stakeholder_and_safety.svg) · [PDF](figures/standard/fig4_stakeholder_and_safety.pdf) |
| **Fig. 5** — Model Validation and Sensitivity Analysis | ![](figures/standard/fig5_sensitivity_tornado.png) | [SVG](figures/standard/fig5_sensitivity_tornado.svg) · [PDF](figures/standard/fig5_sensitivity_tornado.pdf) |
