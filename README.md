# 2025 ICM Problem D — A Roadmap to a Better City (Baltimore)

Workspace and modeling deliverables for **2025 ICM Problem D**, organized cleanly by problem module (`code/`, `figures/`, `results/`). All publication figures follow a unified O-Award / *Nature* scientific palette and are exported as **lossless vector graphics (`.svg` and `.pdf`)** alongside 300-DPI `.png` previews.

## Repository Structure

```text
2025-icm-problem-d/
├── 2025_ICM_Problem_D.pdf               # Official COMAP problem statement
├── 2025_ICM_Problem_D_中文翻译.md        # Chinese translation of problem statement
├── 2025_Problem_D_Data.zip              # Untouched raw dataset archive
├── clean_data.py                        # Data cleaning & validation pipeline
├── cleaned_data/                        # Cleaned drive/walk/AADT/bus tables & summary JSON
├── Problem_1/                           # Question 1: Key Bridge Collapse & Rebuild (v5.2 13-Zone BFW-UE)
│   ├── code/                            # Solver (q1_model_solve.py) & 2 visualizers (q1_visualize_oprize.py, q1_visualize.py)
│   ├── figures/
│   │   ├── oprize/                      # O-Prize journal-style Figs. 1–5 (.svg, .pdf, .png)
│   │   └── standard/                    # Standard unified-style Figs. 1–5 (.svg, .pdf, .png)
│   ├── results/                         # Tables 1–4, 13×13 OD matrices, master JSON & tables_index.md
│   └── README.md                        # Q1 algorithms, key metrics, audit notes & figure gallery
├── verify_v3_claims.py                  # Topology & corridor verification scripts
├── verify_v3_network.py
├── verify_v3_final.py
└── README.md
```

## Quick Start

1. **Data Cleaning** (reads `2025_Problem_D_Data.zip` → writes `cleaned_data/`):
   ```bash
   python clean_data.py
   ```
2. **Problem 1 — Solve & Generate Vector Figures** (reads `cleaned_data/` → writes `Problem_1/results/` & `Problem_1/figures/{oprize,standard}/`):
   ```bash
   python Problem_1/code/q1_model_solve.py
   python Problem_1/code/q1_visualize_oprize.py
   python Problem_1/code/q1_visualize.py
   ```

See [`Problem_1/README.md`](Problem_1/README.md) for detailed Problem 1 v5.2 methodology, algorithms, results, and audit findings.
