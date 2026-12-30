# 2025 ICM Problem D — A Roadmap to a Better City (Baltimore)

Workspace outputs for **2025 ICM Problem D**, including the problem statement and Chinese translation, raw dataset, data cleaning pipeline, cleaned transportation network tables, and network verification scripts.

## Repository Contents

- `2025_ICM_Problem_D.pdf` — Original COMAP problem statement.
- `2025_ICM_Problem_D_中文翻译.md` — Chinese translation of the problem statement.
- `2025_Problem_D_Data.zip` — Raw dataset archive.
- `clean_data.py` — Data cleaning and filtering pipeline (reads `2025_Problem_D_Data.zip` and outputs to `cleaned_data/`).
- `cleaned_data/` — Cleaned, modeling-ready tables and summary statistics:
  - `nodes_drive_clean.csv` / `edges_drive_clean.csv` — Drive network (37,162 nodes, 90,297 edges; 64 closed-access edges flagged).
  - `nodes_walk_city_clean.csv` / `edges_walk_city_clean.csv` — Baltimore city walk network (82,626 nodes, 206,871 edges).
  - `aadt_clean.csv` / `aadt_stations_unique.csv` — AADT traffic counts (2,221 unique stations: 1,445 mainline, 776 ramp).
  - `bus_routes_clean.csv` / `bus_stops_clean.csv` — Transit data (66 bus routes, 2,654 bus stops).
  - `edge_names_clean.csv` — Cleaned edge street names (11,843 rows).
  - `cleaning_summary.json` — Summary metrics produced by `clean_data.py`.
- `verify_v3_claims.py`, `verify_v3_network.py`, `verify_v3_final.py` — Verification scripts for the v3 network reconstruction, freeway stitches, zone connectors, and closed I-695 corridor checks.
- `_verify_out.txt`, `_verify_out2.txt` — Captured verification outputs.

## Usage

Re-run the data cleaning pipeline from the repository root:

```bash
python clean_data.py
```

> Note: `verify_v3_claims.py`, `verify_v3_network.py`, and `verify_v3_final.py` currently reference a local `BASE` path to `cleaned_data/`; update `BASE` if running from a different directory.
