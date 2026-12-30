"""
2025 ICM Problem D — Data Cleaning & Filtering Pipeline
Reads raw CSVs directly from 2025_Problem_D_Data.zip (without modifying raw files)
and writes cleaned, modeling-ready CSV tables into ./cleaned_data/.
"""

import ast
import json
import os
import re
import zipfile
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ZIP_PATH = os.path.join(BASE_DIR, "2025_Problem_D_Data.zip")
OUT_DIR = os.path.join(BASE_DIR, "cleaned_data")
os.makedirs(OUT_DIR, exist_ok=True)

# Baltimore City + ~2km buffer bounding box (aligned with Bus_Stops coverage)
CITY_BBOX = dict(x_min=-76.74, x_max=-76.50, y_min=39.19, y_max=39.39)

HIGHWAY_PRIORITY = [
    "motorway", "motorway_link", "trunk", "trunk_link",
    "primary", "primary_link", "secondary", "secondary_link",
    "tertiary", "tertiary_link", "residential", "living_street",
    "unclassified", "pedestrian", "footway", "cycleway", "path",
    "steps", "track", "service"
]
HW_RANK = {h: i for i, h in enumerate(HIGHWAY_PRIORITY)}

CITYLINK_MAP = {
    "CityLink BLUE": "BL",
    "CityLink BROWN": "BR",
    "CityLink GOLD": "GD",
    "CityLink GREEN": "GR",
    "CityLink LIME": "LM",
    "CityLink NAVY": "NV",
    "CityLink ORANGE": "OR",
    "CityLink PINK": "PK",
    "CityLink PURPLE": "PR",
    "CityLink RED": "RD",
    "CityLink SILVER": "SV",
    "CityLink YELLOW": "YW",
}
CITYLINK_CODES = set(CITYLINK_MAP.values())

DEFAULT_SPEED_MPH = {
    "motorway": 55.0, "motorway_link": 40.0,
    "trunk": 45.0, "trunk_link": 35.0,
    "primary": 35.0, "primary_link": 30.0,
    "secondary": 30.0, "secondary_link": 25.0,
    "tertiary": 25.0, "tertiary_link": 25.0,
    "residential": 25.0, "living_street": 15.0,
    "unclassified": 25.0, "service": 15.0,
}

DEFAULT_LANES_ONEWAY = {
    "motorway": 3.0, "motorway_link": 1.0,
    "trunk": 2.0, "trunk_link": 1.0,
    "primary": 2.0, "primary_link": 1.0,
    "secondary": 1.5, "secondary_link": 1.0,
    "tertiary": 1.0, "tertiary_link": 1.0,
    "residential": 1.0, "living_street": 1.0,
    "unclassified": 1.0, "service": 1.0,
}

DEFAULT_LANES_TWOWAY = {
    "motorway": 4.0, "motorway_link": 2.0,
    "trunk": 4.0, "trunk_link": 2.0,
    "primary": 4.0, "primary_link": 2.0,
    "secondary": 2.0, "secondary_link": 2.0,
    "tertiary": 2.0, "tertiary_link": 2.0,
    "residential": 2.0, "living_street": 2.0,
    "unclassified": 2.0, "service": 2.0,
}

# Approximate per-lane hourly capacity (veh/hr/lane, HCM reference)
PER_LANE_CAP = {
    "motorway": 2000, "motorway_link": 1600,
    "trunk": 1500, "trunk_link": 1200,
    "primary": 1100, "primary_link": 900,
    "secondary": 900, "secondary_link": 800,
    "tertiary": 750, "tertiary_link": 700,
    "residential": 500, "living_street": 300,
    "unclassified": 500, "service": 300,
}


def parse_maybe_list(val):
    """Parse a string that might represent a Python list, or return [val]."""
    if pd.isna(val):
        return []
    s = str(val).strip()
    if not s:
        return []
    if s.startswith("[") and s.endswith("]"):
        try:
            obj = ast.literal_eval(s)
            if isinstance(obj, list):
                return [str(x).strip() for x in obj if pd.notna(x) and str(x).strip()]
        except Exception:
            pass
    return [s]


def clean_highway(val):
    items = parse_maybe_list(val)
    if not items:
        return "unclassified"
    items_sorted = sorted(items, key=lambda x: HW_RANK.get(x, 999))
    return items_sorted[0]


def clean_lanes(val):
    items = parse_maybe_list(val)
    nums = []
    for it in items:
        m = re.search(r"\d+(?:\.\d+)?", it)
        if m:
            v = float(m.group())
            if 0 < v <= 12:
                nums.append(v)
    return float(np.mean(nums)) if nums else np.nan


def clean_maxspeed(val):
    items = parse_maybe_list(val)
    nums = []
    for it in items:
        low = it.lower()
        if "unposted" in low or "none" in low:
            continue
        m = re.search(r"\d+(?:\.\d+)?", it)
        if m:
            v = float(m.group())
            if "km/h" in low or "kph" in low:
                v *= 0.621371
            if 5 <= v <= 80:
                nums.append(v)
    return float(np.mean(nums)) if nums else np.nan


def clean_text_join(val):
    items = parse_maybe_list(val)
    if not items:
        return np.nan
    seen = []
    for it in items:
        if it not in seen:
            seen.append(it)
    return " / ".join(seen)


def clean_flag_yes(val):
    if pd.isna(val):
        return False
    s = str(val).strip().lower()
    if s in ("", "no", "false", "0", "nan"):
        return False
    return True


def parse_node_set_str(val):
    """Parse '{123, 456}' or '[{123, 456}]' into sorted list of ints."""
    if pd.isna(val):
        return []
    s = str(val).strip()
    if not s or s in ("[]", "{}"):
        return []
    try:
        obj = ast.literal_eval(s)
    except Exception:
        return []
    ids = set()
    if isinstance(obj, list):
        for it in obj:
            if isinstance(it, (set, list, tuple)):
                ids.update(int(x) for x in it)
            else:
                ids.add(int(it))
    elif isinstance(obj, (set, tuple)):
        ids.update(int(x) for x in obj)
    else:
        ids.add(int(obj))
    return sorted(ids)


def nearest_node_match(stop_x, stop_y, node_ids, node_x, node_y):
    """Vectorized approximate metric nearest-neighbor search (equirectangular projection at Baltimore lat 39.29)."""
    lat0 = np.deg2rad(39.29)
    m_per_deg_lat = 111132.0
    m_per_deg_lon = 111320.0 * np.cos(lat0)

    sx = stop_x * m_per_deg_lon
    sy = stop_y * m_per_deg_lat
    nx = node_x * m_per_deg_lon
    ny = node_y * m_per_deg_lat

    n_stops = len(sx)
    best_idx = np.empty(n_stops, dtype=np.int64)
    best_dist = np.empty(n_stops, dtype=np.float64)

    chunk = 256
    for i in range(0, n_stops, chunk):
        dx = sx[i:i+chunk, None] - nx[None, :]
        dy = sy[i:i+chunk, None] - ny[None, :]
        d2 = dx * dx + dy * dy
        idx = np.argmin(d2, axis=1)
        best_idx[i:i+chunk] = idx
        best_dist[i:i+chunk] = np.sqrt(d2[np.arange(len(idx)), idx])

    return node_ids[best_idx], np.round(best_dist, 1)


def main():
    report = {}
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        def load_csv(name, encoding="utf-8"):
            with zf.open(f"2025_Problem_D_Data/{name}") as f:
                return pd.read_csv(f, low_memory=False, encoding=encoding)

        # =====================================================================
        # 1. CLEAN DRIVE NETWORK (nodes_drive & edges_drive)
        # =====================================================================
        nd_raw = load_csv("nodes_drive.csv")
        ed_raw = load_csv("edges_drive.csv")

        nd = nd_raw.drop_duplicates(subset=["osmid"], keep="first").copy()
        nd["in_city_core"] = (
            nd["x"].between(CITY_BBOX["x_min"], CITY_BBOX["x_max"])
            & nd["y"].between(CITY_BBOX["y_min"], CITY_BBOX["y_max"])
        )
        nd = nd[["osmid", "x", "y", "street_count", "highway", "ref", "junction", "in_city_core"]]

        ed = ed_raw.copy()
        n_ed_raw = len(ed)
        # Remove self-loops and emergency-only links
        n_self_ed = int((ed["u"] == ed["v"]).sum())
        ed = ed[ed["u"] != ed["v"]].copy()
        n_emerg_ed = int((ed["access"] == "emergency").sum())
        ed = ed[ed["access"] != "emergency"].copy()

        ed["highway_clean"] = ed["highway"].map(clean_highway)
        ed["name_clean"] = ed["name"].map(clean_text_join)
        ed["ref_clean"] = ed["ref"].map(clean_text_join)
        ed["lanes_raw_num"] = ed["lanes"].map(clean_lanes)
        ed["lanes_imputed"] = ed["lanes_raw_num"].isna()
        # Median lanes by (highway_clean, oneway) from observed data, respecting OSM two-way total-lane convention
        med_lanes_grp = ed.groupby(["highway_clean", "oneway"])["lanes_raw_num"].median().to_dict()
        def _impute_lanes(row):
            if pd.notna(row["lanes_raw_num"]):
                return row["lanes_raw_num"]
            h, ow = row["highway_clean"], bool(row["oneway"])
            v = med_lanes_grp.get((h, ow), np.nan)
            if pd.notna(v):
                return v
            return (DEFAULT_LANES_ONEWAY if ow else DEFAULT_LANES_TWOWAY).get(h, 1.0 if ow else 2.0)
        ed["lanes_num"] = ed.apply(_impute_lanes, axis=1).round(1)
        # Directional effective lanes: OSM oneway=False stores total two-way lanes -> halve per directed edge
        ed["lanes_dir"] = np.where(
            ed["oneway"],
            np.maximum(1.0, ed["lanes_num"]),
            np.maximum(1.0, np.round(ed["lanes_num"] / 2.0, 2))
        )

        ed["maxspeed_raw_mph"] = ed["maxspeed"].map(clean_maxspeed)
        ed["maxspeed_imputed"] = ed["maxspeed_raw_mph"].isna()
        med_spd = ed.groupby("highway_clean")["maxspeed_raw_mph"].median().to_dict()
        ed["maxspeed_mph"] = ed["maxspeed_raw_mph"].fillna(
            ed["highway_clean"].map(lambda h: med_spd.get(h, np.nan) if pd.notna(med_spd.get(h, np.nan)) else DEFAULT_SPEED_MPH.get(h, 25.0))
        ).round(1)

        # Free-flow travel time (sec) & directional estimated capacity (veh/hr) using lanes_dir
        ed["free_flow_time_sec"] = (ed["length"] / (ed["maxspeed_mph"] * 0.44704)).round(2)
        ed["est_capacity_veh_hr"] = (
            ed["lanes_dir"] * ed["highway_clean"].map(lambda h: PER_LANE_CAP.get(h, 500))
        ).round(0).astype(int)

        ed["is_bridge"] = ed["bridge"].map(clean_flag_yes)
        ed["is_tunnel"] = ed["tunnel"].map(clean_flag_yes)
        ed["is_closed_access"] = ed["access"].fillna("").astype(str).str.lower().isin(["no"])
        ed["reversed_clean"] = ed["reversed"].astype(str).str.strip().str.upper()

        # Keep only nodes referenced by cleaned edges
        active_nd = set(ed["u"]).union(set(ed["v"]))
        n_isolated_nd = int((~nd["osmid"].isin(active_nd)).sum())
        nd = nd[nd["osmid"].isin(active_nd)].copy()

        # Add in_city_core flag to edges
        city_nd_set = set(nd.loc[nd["in_city_core"], "osmid"])
        ed["in_city_core"] = ed["u"].isin(city_nd_set) & ed["v"].isin(city_nd_set)

        ed_cols = [
            "u", "v", "key", "length", "oneway", "reversed_clean",
            "highway_clean", "name_clean", "ref_clean",
            "lanes_num", "lanes_dir", "lanes_imputed", "maxspeed_mph", "maxspeed_imputed",
            "free_flow_time_sec", "est_capacity_veh_hr",
            "is_bridge", "is_tunnel", "is_closed_access", "in_city_core", "geometry"
        ]
        ed = ed[ed_cols]

        nd.to_csv(os.path.join(OUT_DIR, "nodes_drive_clean.csv"), index=False)
        ed.to_csv(os.path.join(OUT_DIR, "edges_drive_clean.csv"), index=False)

        report["drive_network"] = {
            "nodes_raw": len(nd_raw),
            "nodes_dup_removed": len(nd_raw) - len(nd_raw.drop_duplicates("osmid")),
            "nodes_isolated_removed": n_isolated_nd,
            "nodes_clean": len(nd),
            "nodes_in_city_core": int(nd["in_city_core"].sum()),
            "edges_raw": n_ed_raw,
            "edges_self_loops_removed": n_self_ed,
            "edges_emergency_removed": n_emerg_ed,
            "edges_clean": len(ed),
            "edges_in_city_core": int(ed["in_city_core"].sum()),
            "edges_closed_access_flagged": int(ed["is_closed_access"].sum()),
            "lanes_imputed_pct": round(ed["lanes_imputed"].mean() * 100, 1),
            "maxspeed_imputed_pct": round(ed["maxspeed_imputed"].mean() * 100, 1),
        }

        # =====================================================================
        # 2. CLEAN & FILTER WALK / PEDESTRIAN NETWORK (from nodes_all & edges_all)
        # =====================================================================
        na_raw = load_csv("nodes_all.csv")
        ea_raw = load_csv("edges_all.csv")

        na = na_raw.drop_duplicates(subset=["osmid"], keep="first").copy()
        na["in_city_core"] = (
            na["x"].between(CITY_BBOX["x_min"], CITY_BBOX["x_max"])
            & na["y"].between(CITY_BBOX["y_min"], CITY_BBOX["y_max"])
        )
        city_na_set = set(na.loc[na["in_city_core"], "osmid"])

        ea = ea_raw.copy()
        n_ea_raw = len(ea)

        # Step A: remove self-loops
        m_self = ea["u"] == ea["v"]
        n_ea_self = int(m_self.sum())
        ea = ea[~m_self].copy()

        # Step B: restrict to Baltimore City + buffer first (aligned with Bus_Stops & urban walking study)
        m_city = ea["u"].isin(city_na_set) & ea["v"].isin(city_na_set)
        n_ea_outside_city = int((~m_city).sum())
        ea = ea[m_city].copy()

        # Step C: parse highway & exclude non-pedestrian motorways
        ea["highway_clean"] = ea["highway"].map(clean_highway)
        m_motorway = ea["highway_clean"].isin(["motorway", "motorway_link"])
        n_ea_motorway = int(m_motorway.sum())
        ea = ea[~m_motorway].copy()

        # Step D: exclude private/no-public-access ways
        acc_low = ea["access"].fillna("").astype(str).str.lower()
        bad_access = acc_low.str.contains(r"private|customers|permit|official|delivery|\bno\b", regex=True)
        n_ea_bad_access = int(bad_access.sum())
        ea = ea[~bad_access].copy()

        # Step E: exclude private driveways / parking aisles / drive-through / generic service-only ways
        srv_low = ea["service"].fillna("").astype(str).str.lower()
        bad_service = srv_low.str.contains(r"driveway|parking_aisle|drive-through|emergency_access|pipestem", regex=True)
        pure_service = (ea["highway_clean"] == "service") & (~srv_low.str.contains("alley", regex=False))
        m_bad_srv = bad_service | pure_service
        n_ea_bad_srv = int(m_bad_srv.sum())
        ea = ea[~m_bad_srv].copy()

        ea["name_clean"] = ea["name"].map(clean_text_join)
        ea["is_dedicated_walkway"] = ea["highway_clean"].isin(["footway", "pedestrian", "path", "steps", "cycleway", "living_street"])
        ea["is_bridge"] = ea["bridge"].map(clean_flag_yes)
        ea["is_tunnel"] = ea["tunnel"].map(clean_flag_yes)
        # Standard adult walking speed 1.35 m/s (~4.86 km/h)
        ea["walk_time_sec"] = (ea["length"] / 1.35).round(2)

        active_walk_nodes = set(ea["u"]).union(set(ea["v"]))
        nw = na[na["osmid"].isin(active_walk_nodes)][["osmid", "x", "y", "street_count", "highway", "railway"]].copy()
        ew = ea[[
            "u", "v", "key", "length", "walk_time_sec",
            "highway_clean", "name_clean", "is_dedicated_walkway",
            "is_bridge", "is_tunnel", "geometry"
        ]].copy()

        nw.to_csv(os.path.join(OUT_DIR, "nodes_walk_city_clean.csv"), index=False)
        ew.to_csv(os.path.join(OUT_DIR, "edges_walk_city_clean.csv"), index=False)

        report["walk_network_city"] = {
            "nodes_all_raw": len(na_raw),
            "nodes_all_dup_removed": len(na_raw) - len(na_raw.drop_duplicates("osmid")),
            "edges_all_raw": n_ea_raw,
            "removed_self_loops": n_ea_self,
            "removed_outside_city_buffer": n_ea_outside_city,
            "removed_motorways": n_ea_motorway,
            "removed_private_or_no_access": n_ea_bad_access,
            "removed_driveways_parking_service": n_ea_bad_srv,
            "nodes_walk_city_clean": len(nw),
            "edges_walk_city_clean": len(ew),
            "dedicated_walkway_edges": int(ew["is_dedicated_walkway"].sum()),
        }

        # =====================================================================
        # 3. CLEAN AADT TRAFFIC VOLUME (aadt_clean & aadt_stations_unique)
        # =====================================================================
        aadt_raw = load_csv("MDOT_SHA_Annual_Average_Daily_Traffic_Baltimore.csv")
        aadt = aadt_raw.copy()

        # Drop 100% null column and exact duplicate length column
        drop_cols = [c for c in ["Location Error", "GIS Shape Length"] if c in aadt.columns]
        aadt = aadt.drop(columns=drop_cols)

        # Strip whitespace on text columns
        for c in ["Station ID", "County Name", "Municipality Name", "Road Name", "Route Prefix",
                  "Route Suffix", "Station Description", "Road Section", "Rural / Urban",
                  "Functional Class", "Counted / Factored"]:
            if c in aadt.columns:
                aadt[c] = aadt[c].astype(str).str.strip().replace({"nan": np.nan, "None": np.nan})

        # Parse node sets
        start_lists = aadt["node start"].map(parse_node_set_str)
        end_lists = aadt["node(s) end"].map(parse_node_set_str)
        aadt["node_start_ids"] = start_lists.map(lambda lst: ",".join(map(str, lst)) if lst else np.nan)
        aadt["node_end_ids"] = end_lists.map(lambda lst: ",".join(map(str, lst)) if lst else np.nan)
        aadt["node_match_status"] = np.where(
            aadt["node_start_ids"].notna() & aadt["node_end_ids"].notna(), "both",
            np.where(aadt["node_start_ids"].notna() | aadt["node_end_ids"].notna(), "partial", "none")
        )
        aadt = aadt.drop(columns=["node start", "node(s) end"])

        # Add clean helper indicators
        aadt["is_ramp"] = (aadt["Route Prefix"] == "RP") | (aadt["Mainline"] == 2)
        aadt["is_dup_station_row"] = aadt.duplicated(subset=["Station ID"], keep=False)
        aadt["truck_aadt"] = aadt["AADT Single-Unit Truck"] + aadt["AADT Combination-Unit Truck"]
        aadt["truck_share"] = (aadt["truck_aadt"] / aadt["AADT (Current)"]).round(4)
        aadt["aadt_change_2019_to_cur_pct"] = (
            (aadt["AADT (Current)"] - aadt["AADT 2019"]) / aadt["AADT 2019"] * 100
        ).round(2)

        aadt.to_csv(os.path.join(OUT_DIR, "aadt_clean.csv"), index=False)

        # Build deduplicated station-level table (1 row per unique Station ID, no double-counting)
        def merge_str_col(s):
            vals = sorted(set(str(x).strip() for x in s.dropna() if str(x).strip()))
            return " | ".join(vals) if vals else np.nan

        def merge_id_col(s):
            ids = set()
            for x in s.dropna():
                for tok in str(x).split(","):
                    if tok.strip():
                        ids.add(int(tok.strip()))
            return ",".join(map(str, sorted(ids))) if ids else np.nan

        agg_spec = {
            "County Name": merge_str_col,
            "Municipality Name": merge_str_col,
            "Road Name": "first",
            "Route Prefix": "first",
            "Route Number": "first",
            "Station Description": "first",
            "Road Section": merge_str_col,
            "Rural / Urban": "first",
            "Functional Class Code": "first",
            "Functional Class": "first",
            "Mainline": "min",
            "is_ramp": "first",
            "Peak Hour Direction": "first",
            "Milepoint": "first",
            "Begin Section": "min",
            "End Section": "max",
            "Number of Lanes": "max",
            "Counted / Factored": "first",
            "K-Factor": "mean",
            "D-Factor": "mean",
            "North-East Split": "mean",
            "South-West Split": "mean",
            "Average Vehicle Miles Traveled (AVMT)": "sum",
            "Shape__Length0": "sum",
            "AADT 2014": "first", "AADT 2015": "first", "AADT 2016": "first",
            "AADT 2017": "first", "AADT 2018": "first", "AADT 2019": "first",
            "AADT 2020": "first", "AADT 2021": "first", "AADT 2022": "first",
            "AADT (Current)": "first",
            "AAWDT 2019": "first", "AAWDT 2022": "first", "AAWDT (Current)": "first",
            "AADT Motorcycle": "first", "AADT Car": "first", "AADT Light Truck": "first",
            "AADT Bus": "first", "AADT Single-Unit Truck": "first", "AADT Combination-Unit Truck": "first",
            "truck_aadt": "first", "truck_share": "first", "aadt_change_2019_to_cur_pct": "first",
            "node_start_ids": merge_id_col,
            "node_end_ids": merge_id_col,
            "GIS Object ID": "count",
        }
        aadt_uniq = aadt.groupby("Station ID", as_index=False).agg(agg_spec)
        aadt_uniq = aadt_uniq.rename(columns={"GIS Object ID": "Merged_Row_Count", "Shape__Length0": "Total_Shape_Length_m"})
        aadt_uniq["node_match_status"] = np.where(
            aadt_uniq["node_start_ids"].notna() & aadt_uniq["node_end_ids"].notna(), "both",
            np.where(aadt_uniq["node_start_ids"].notna() | aadt_uniq["node_end_ids"].notna(), "partial", "none")
        )
        aadt_uniq.to_csv(os.path.join(OUT_DIR, "aadt_stations_unique.csv"), index=False)

        report["aadt"] = {
            "rows_raw": len(aadt_raw),
            "dropped_useless_cols": drop_cols,
            "duplicate_station_ids_merged": int(aadt_raw.duplicated("Station ID").sum()),
            "unique_stations": len(aadt_uniq),
            "mainline_stations": int((~aadt_uniq["is_ramp"]).sum()),
            "ramp_stations": int(aadt_uniq["is_ramp"].sum()),
            "stations_with_vehicle_class": int(aadt_uniq["AADT Car"].notna().sum()),
            "node_match_status_unique": aadt_uniq["node_match_status"].value_counts().to_dict(),
        }

        # =====================================================================
        # 4. CLEAN BUS STOPS & BUS ROUTES (and spatially link stops to networks)
        # =====================================================================
        br_raw = load_csv("Bus_Routes.csv")
        bs_raw = load_csv("Bus_Stops.csv")

        bs = bs_raw.drop(columns=["Distributi"]).copy()
        bs = bs.rename(columns={"Stop_Rider": "Ridership_Rank"})

        # Clean Routes_Ser: unify separators, dedup per stop, remove invalid '000'
        cleaned_routes_list = []
        dup_fixed = 0
        invalid_000_removed = 0
        for r in bs["Routes_Ser"].fillna("").astype(str):
            raw_toks = [t.strip() for t in re.split(r"[,;]+", r) if t.strip()]
            seen = []
            for t in raw_toks:
                if t == "000":
                    invalid_000_removed += 1
                    continue
                if t not in seen:
                    seen.append(t)
                else:
                    dup_fixed += 1
            cleaned_routes_list.append(seen)

        bs["Routes_Clean"] = [",".join(lst) for lst in cleaned_routes_list]
        bs["Num_Routes"] = [len(lst) for lst in cleaned_routes_list]
        bs["Serves_CityLink"] = [any(t in CITYLINK_CODES for t in lst) for lst in cleaned_routes_list]
        bs["Has_Shelter"] = (bs["Shelter"].str.strip().str.lower() == "yes").astype(int)
        # Recompute exact sum check
        bs["Rider_Sum_Check"] = bs["Rider_On"] + bs["Rider_Off"]

        # Spatially link each bus stop to nearest drive node & nearest walk node
        nd_ids_arr = nd["osmid"].to_numpy()
        nd_x_arr = nd["x"].to_numpy()
        nd_y_arr = nd["y"].to_numpy()
        nw_ids_arr = nw["osmid"].to_numpy()
        nw_x_arr = nw["x"].to_numpy()
        nw_y_arr = nw["y"].to_numpy()

        bs_x = bs["X"].to_numpy()
        bs_y = bs["Y"].to_numpy()
        bs["nearest_drive_node"], bs["dist_to_drive_node_m"] = nearest_node_match(bs_x, bs_y, nd_ids_arr, nd_x_arr, nd_y_arr)
        bs["nearest_walk_node"], bs["dist_to_walk_node_m"] = nearest_node_match(bs_x, bs_y, nw_ids_arr, nw_x_arr, nw_y_arr)

        bs = bs[[
            "stop_id", "stop_name", "X", "Y", "County", "Mode",
            "Rider_On", "Rider_Off", "Rider_Tota", "Ridership_Rank",
            "Has_Shelter", "Routes_Clean", "Num_Routes", "Serves_CityLink",
            "nearest_drive_node", "dist_to_drive_node_m",
            "nearest_walk_node", "dist_to_walk_node_m"
        ]]
        bs.to_csv(os.path.join(OUT_DIR, "bus_stops_clean.csv"), index=False)

        # Clean Bus_Routes & enrich with route-level stop & ridership stats
        br = br_raw.drop(columns=["Distributi"]).copy()
        br["Route_Code"] = br["Route_Numb"].astype(str).str.strip().map(lambda x: CITYLINK_MAP.get(x, x))

        # Aggregate stops per Route_Code
        route_stats = {}
        for idx, lst in enumerate(cleaned_routes_list):
            tot_r = int(bs.iloc[idx]["Rider_Tota"])
            sh = int(bs.iloc[idx]["Has_Shelter"])
            for code in lst:
                st = route_stats.setdefault(code, [0, 0, 0])
                st[0] += 1
                st[1] += tot_r
                st[2] += sh

        br["Matched_Stops"] = br["Route_Code"].map(lambda c: route_stats.get(c, [0, 0, 0])[0])
        br["Sum_Stop_Ridership"] = br["Route_Code"].map(lambda c: route_stats.get(c, [0, 0, 0])[1])
        br["Shelter_Stop_Count"] = br["Route_Code"].map(lambda c: route_stats.get(c, [0, 0, 0])[2])
        br["Shelter_Rate"] = np.where(
            br["Matched_Stops"] > 0, (br["Shelter_Stop_Count"] / br["Matched_Stops"]).round(3), np.nan
        )
        br = br[[
            "Route_Code", "Route_Numb", "Route_Name", "Route_Type",
            "Shape__Length", "Matched_Stops", "Sum_Stop_Ridership", "Shelter_Stop_Count", "Shelter_Rate"
        ]]
        br.to_csv(os.path.join(OUT_DIR, "bus_routes_clean.csv"), index=False)

        report["bus"] = {
            "routes_clean": len(br),
            "routes_matched_to_stops": int((br["Matched_Stops"] > 0).sum()),
            "citylink_codes_standardized": len(CITYLINK_MAP),
            "stops_clean": len(bs),
            "duplicate_route_tokens_removed": dup_fixed,
            "invalid_000_tokens_removed": invalid_000_removed,
            "stops_with_shelter": int(bs["Has_Shelter"].sum()),
            "shelter_rate_pct": round(bs["Has_Shelter"].mean() * 100, 1),
            "median_dist_to_walk_node_m": float(bs["dist_to_walk_node_m"].median()),
            "median_dist_to_drive_node_m": float(bs["dist_to_drive_node_m"].median()),
        }

        # =====================================================================
        # 5. CLEAN EDGE NAMES WITH NODES
        # =====================================================================
        en_raw = load_csv("Edge_Names_With_Nodes.csv")
        en = en_raw.dropna(subset=["Street_Name"]).copy()
        en["Street_Name_Clean"] = en["Street_Name"].map(clean_text_join).str.upper()
        parsed_en = en["Nodes"].map(parse_node_set_str)
        en["Node_Count"] = parsed_en.map(len)
        en["Node_IDs"] = parsed_en.map(lambda lst: ",".join(map(str, lst)))
        en = en[en["Node_Count"] > 0][["Street_Name_Clean", "Node_Count", "Node_IDs"]].copy()
        en.to_csv(os.path.join(OUT_DIR, "edge_names_clean.csv"), index=False)

        report["edge_names"] = {
            "rows_raw": len(en_raw),
            "null_name_or_empty_removed": len(en_raw) - len(en),
            "rows_clean": len(en),
        }

    with open(os.path.join(OUT_DIR, "cleaning_summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
