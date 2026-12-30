# Problem 1 — Tables Index (v5.2)

Concise official table titles and file mapping for **2025 ICM Problem D — Question 1**.

| Table | Official Short Title | File | Rows × Key Scope |
|---|---|---|---|
| **Table 1** | Station Fit (12 Cal + 5 Val) | [`table1_calibration_validation.csv`](table1_calibration_validation.csv) | 17 MDOT stations (`AADT×K` basis, Counted `C` & Factored `F`) |
| **Table 2** | Scenario Summary (P1 & P2) | [`table2_scenarios_summary.csv`](table2_scenarios_summary.csv) | 10 UE scenarios (`s=0`, `s=1`, Pure BPR, `+15%` 4L vs. 6L) |
| **Table 3** | Stakeholder Burden Summary | [`table3_stakeholders_summary.csv`](table3_stakeholders_summary.csv) | 5 stakeholder groups (`P1` & `P2` travel-time changes + safety notes) |
| **Table 4** | 7-Factor Sensitivity Results | [`table4_sensitivity_analysis.csv`](table4_sensitivity_analysis.csv) | Baseline + 11 perturbations (demand basis, cap, BPR, prior, ring, elasticity) |
| **Table A1** | Calibrated P1 OD Matrix | [`od_matrix_P1_calibrated.csv`](od_matrix_P1_calibrated.csv) | 13×13 peak-hour OD matrix (veh/h, total `101,709.3`) |
| **Table A2** | Reverse-Peak P2 OD Matrix | [`od_matrix_P2_reverse.csv`](od_matrix_P2_reverse.csv) | 13×13 reverse-tidal OD matrix (commute pairs swapped) |
| **Data** | Link Flow Shift (`s=1 − s=0`) | [`edge_flow_diff_P1.csv`](edge_flow_diff_P1.csv) | Directed link coordinates, flows, `ΔV`, and `V/C` for Fig. 1(b) |
| **Data** | Master Metrics & Freight JSON | [`q1_master_results.json`](q1_master_results.json) | Full structured results incl. AON, bus exposure, trauma access, Option A freight |
