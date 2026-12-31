# -*- coding: utf-8 -*-
"""
2025 ICM Problem D — Question 2 Coupled Solver (v2.1)
=====================================================
Project I: South Baltimore - Hanover - Downtown Bus Priority & 500 m Safe Pedestrian Corridor
Zero spatial overlap with West Baltimore US-40 (reserved for Question 3: X < -76.630).

Compact mathematical notation used throughout:
  t_e^w  : baseline walk edge time (min) = walk_time_sec_e / 60 (empirical median v_w = 1.35 m/s)
  c_e^w  : safety-perceived walk edge cost = t_e^w * (1 + lam_s * I_a(e) * I_u(e) * rho_e)
  rho_e  : link volume-to-capacity ratio (V/C) from Q1-consistent BFW + Akcelik equilibrium
  t_e^b  : bus link running time using (eta_m, eta_p, tau_d, gam_p, gam_q)
  w_{r,s}: boarding wait penalty = (H_r / 2) * (1 + th_b * rho_r) * (1 + th_u * I_n(s))
  del_t  : transfer penalty (min) applied only when transferring between routes
  ell_e  : directional effective lane count (lanes_dir)
  O_i,D_j: daily stop boardings (Rider_On) and alightings (Rider_Off)
  A_i, G : destination-alighting-weighted accessibility & Rider_On-weighted Gini
  omega  : damping factor for Logit <-> BFW-UE fixed-point iteration
  bet_a  : accessibility decay parameter (min^-1)
  bet_m  : incremental Logit sensitivity parameter (min^-1)
  d_w    : physical walk-network catchment cutoff radius (m)

Outputs in Problem_2/results/:
  - audit_58_routes.csv
  - b1_corridor_edges.csv
  - table1_corridor_ablation.csv
  - table2_bridge_bfw_feedback.csv
  - table3_stakeholders_night.csv
  - table4_equity_sensitivity.csv
  - lorenz_accessibility_2649.csv
  - q2_master_results.json
"""

import json
import math
import os
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Portable Paths & Q1 Import
# ---------------------------------------------------------------------------
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROB_DIR = os.path.dirname(CODE_DIR)
ROOT_DIR = os.path.dirname(PROB_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "cleaned_data")
RES_DIR  = os.path.join(PROB_DIR, "results")
Q1_CODE  = os.path.join(ROOT_DIR, "Problem_1", "code")
Q1_RES   = os.path.join(ROOT_DIR, "Problem_1", "results")
os.makedirs(RES_DIR, exist_ok=True)

sys.path.insert(0, Q1_CODE)
import q1_model_solve as q1

# ---------------------------------------------------------------------------
# Locked Geographic Boxes & Anchor Nodes
# ---------------------------------------------------------------------------
SB_MAX_LAT = 39.256
EP_MIN_LON, EP_MIN_LAT, EP_MAX_LAT = -76.548, 39.225, 39.285
COR_MIN_LON, COR_MAX_LAT = -76.630, 39.305   # Strict east/south of West Balt. US-40 (Q3)

HAN_BRIDGE_UV = [(49438222, 1921377315), (1921377315, 49438222)]  # 694.0 m, Q1 cap=2200
HAN_APPR_SB_UV = (49399033, 49438222)                             # 235.6 m, lanes_dir=3.0, cap=3300

# Anchors (exact verified OSM IDs)
JHH_NODE   = 49464574    # Z6 Johns Hopkins Hospital (shared drive & walk)
UMMC_NODE  = 1234772876  # Z4 UMMC Shock Trauma (shared drive & walk)
STAD_DRV   = 49401512    # Z4 south gateway: Russell St Service Dr (158.6 m; skips motorway_junction 1929710823 at 154.1 m)
STAD_WALK  = 1074589146  # M&T Bank Stadium nearest walk node (102.6 m)
CBD_DRV    = 49480794    # Z4 Q1 anchor
WB_DRV     = 49466562    # Z5 Q1 anchor

INTERNAL_ZONES = ["Z1", "Z3", "Z4", "Z5", "Z6", "Z7", "Z8"]
INTERNAL_Z_IDX = [q1.ZONE_NAMES.index(z) for z in INTERNAL_ZONES]

SOUTH_ROUTES = {"26", "29", "67", "69", "70", "71", "73", "75", "SV", "YW"}
EAST_ROUTES  = {"63", "65", "163", "NV"}

ART_HW = {
    "trunk", "trunk_link", "primary", "primary_link",
    "secondary", "secondary_link", "tertiary", "tertiary_link"
}
BUS_ART_HW = ART_HW | {"motorway", "motorway_link"}

DIR_VEC = {"nb": (0.0, 1.0), "sb": (0.0, -1.0), "eb": (1.0, 0.0), "wb": (-1.0, 0.0)}
LAT_REF = 39.29
COS_LAT = math.cos(math.radians(LAT_REF))

# Default Model Parameters (all external assumptions documented & tested in sensitivity)
PARAMS = {
    "H_CL": 12.0,     # CityLink headway (min)
    "H_EX": 15.0,     # Express BusLink headway (min)
    "H_B2": 12.0,     # Proposed B2 Cross-Harbor Express headway (min)
    "H_LL": 22.0,     # LocalLink headway (min)
    "eta_m": 1.25,    # Mixed-traffic bus/car time ratio
    "eta_p": 1.10,    # Dedicated-lane free-flow bus/car ratio
    "tau_d": 0.35,    # Stop dwell penalty (min/stop)
    "gam_p": 0.88,    # Dedicated lane + TSP signal factor
    "gam_q": 0.90,    # TSP-only / bridge queue-jump signal factor
    "th_b": 0.45,     # Bus bunching wait sensitivity to route mean V/C
    "th_u": 0.40,     # Unsheltered stop perceived wait penalty
    "lam_s": 0.85,    # Arterial pedestrian traffic-stress penalty
    "del_t": 4.0,     # Transfer penalty (min)
    "bet_a": 0.045,   # Accessibility decay (min^-1)
    "bet_m": 0.06,    # Incremental Logit sensitivity (min^-1)
    "omega": 0.50,    # Fixed-point damping factor
    "K_b": 0.11,      # Transit peak-hour share of daily ridership
    "eta_tr": 1.22,   # Avg boardings per linked transit trip (transfer factor)
    "phi_occ": 1.15,  # Car average occupancy (persons/veh)
    "d_w": 2000.0,    # Physical walk-network contraction cutoff (m)
    "d_w1": 500.0,    # W1 arterial sidewalk upgrade network radius (m)
    "night_H_CL": 30.0,
    "night_H_EX": 35.0,
    "night_H_B2": 30.0,
    "night_H_LL": 45.0,
    "night_th_u": 0.80,
}

# Benchmark Order-of-Magnitude Unit Capital Costs (FHWA/FTA/NACTO, external assumptions)
UNIT_COSTS = {
    "ded_lane_per_dir_km": 0.65,     # $M per directional km (paint/flex-posts/TSP)
    "tsp_only_per_dir_km": 0.15,     # $M per directional km (signal priority only)
    "queue_jump_approach": 0.45,     # $M south approach 235.6 m queue-jump + signal
    "bridge_ded_retrofit": 1.20,     # $M bridge deck barrier/signage retrofit (B1-b2)
    "shelter_each": 0.025,           # $M per standard transit shelter ($25k)
    "sidewalk_per_cl_km": 0.85,      # $M per centerline km arterial sidewalk/crosswalk buffer
    "b2_express_startup": 4.50,      # $M B2 fleet/branding/stop startup
}


def to_local_xy(lon, lat):
    return np.column_stack([(np.asarray(lon) + 76.61) * 111320.0 * COS_LAT,
                            (np.asarray(lat) - 39.29) * 110540.0])


def weighted_gini(vals, wts):
    vals = np.asarray(vals, dtype=np.float64)
    wts = np.asarray(wts, dtype=np.float64)
    m = (wts > 0) & np.isfinite(vals)
    v, w = vals[m], wts[m]
    order = np.argsort(v)
    v, w = v[order], w[order]
    cw = np.cumsum(w) / w.sum()
    cv = np.cumsum(w * v) / np.maximum(np.sum(w * v), 1e-12)
    # Exact trapezoidal Lorenz area
    cw0 = np.concatenate([[0.0], cw])
    cv0 = np.concatenate([[0.0], cv])
    area = float(np.trapezoid(cv0, cw0)) if hasattr(np, "trapezoid") else float(np.trapz(cv0, cw0))
    g = 1.0 - 2.0 * area
    return max(0.0, min(1.0, g)), cw0, cv0


def route_headway(route_type, route_code, p, night=False):
    if route_code == "B2":
        return p["night_H_B2"] if night else p["H_B2"]
    if "CityLink" in route_type:
        return p["night_H_CL"] if night else p["H_CL"]
    if "Express" in route_type:
        return p["night_H_EX"] if night else p["H_EX"]
    return p["night_H_LL"] if night else p["H_LL"]


# =============================================================================
# MODULE 1: 58-ROUTE TOPOLOGY RECONSTRUCTION & B1 CORRIDOR EDGE DERIVATION
# =============================================================================
def reconstruct_routes_and_b1(nd_df, ed_df, bs_df, br_df, net_s1):
    print("[Module 1] Reconstructing 58 active urban bus routes...")
    ed_open = ed_df[~ed_df["is_closed_access"]].copy()
    d_nodes = np.unique(np.concatenate([ed_open["u"].to_numpy(np.int64), ed_open["v"].to_numpy(np.int64)]))
    d_map = {int(n): i for i, n in enumerate(d_nodes)}
    nd_xy_df = nd_df.set_index("osmid")[["x", "y"]]
    d_lon = nd_xy_df.loc[d_nodes, "x"].to_numpy(np.float64)
    d_lat = nd_xy_df.loc[d_nodes, "y"].to_numpy(np.float64)

    u_i = np.array([d_map[int(x)] for x in ed_open["u"].to_numpy()], dtype=np.int32)
    v_i = np.array([d_map[int(x)] for x in ed_open["v"].to_numpy()], dtype=np.int32)
    hw_arr = ed_open["highway_clean"].to_numpy()
    len_m = ed_open["length"].to_numpy(np.float64)
    ff_min = ed_open["free_flow_time_sec"].to_numpy(np.float64) / 60.0
    pen = np.where(np.isin(hw_arr, list(BUS_ART_HW)), 1.0, 1.35)
    w_route = ff_min * pen

    # Deduplicate (u, v) keeping minimum routing weight
    uv_best = {}
    u_osm_arr = ed_open["u"].to_numpy(np.int64)
    v_osm_arr = ed_open["v"].to_numpy(np.int64)
    for ui, vi, wr, lm, fm, uo, vo in zip(u_i, v_i, w_route, len_m, ff_min, u_osm_arr, v_osm_arr):
        k = (int(ui), int(vi))
        if k not in uv_best or wr < uv_best[k][0]:
            uv_best[k] = (float(wr), float(lm), float(fm), int(uo), int(vo))

    bkeys = list(uv_best.keys())
    bu = np.array([k[0] for k in bkeys], dtype=np.int32)
    bv = np.array([k[1] for k in bkeys], dtype=np.int32)
    bw = np.array([uv_best[k][0] for k in bkeys], dtype=np.float64)
    G_bus = csr_matrix((bw, (bu, bv)), shape=(len(d_nodes), len(d_nodes)))
    G_und = csr_matrix(
        (np.concatenate([len_m, len_m]), (np.concatenate([u_i, v_i]), np.concatenate([v_i, u_i]))),
        shape=(len(d_nodes), len(d_nodes))
    )

    # Direction tag audit counts
    s_strict = bs_df["stop_name"].fillna("").str.lower().str.extract(r"\s(nb|sb|eb|wb)$", expand=False)
    s_loose = bs_df["stop_name"].fillna("").str.lower().str.extract(r"\b(nb|sb|eb|wb)\b", expand=False)
    dir_stats = {
        "strict_matched": int(s_strict.notna().sum()),
        "strict_pct": round(float(s_strict.notna().mean() * 100.0), 2),
        "loose_matched": int(s_loose.notna().sum()),
        "loose_pct": round(float(s_loose.notna().mean() * 100.0), 2),
    }

    bs_work = bs_df.copy()
    bs_work["dir_tag"] = s_loose
    bs_work["r_set"] = bs_work["Routes_Clean"].fillna("").apply(lambda s: {x.strip() for x in s.split(",") if x.strip()})
    bs_work["d_idx"] = [d_map.get(int(x), -1) for x in bs_work["nearest_drive_node"].to_numpy()]
    stop_id_to_row = {int(sid): idx for idx, sid in enumerate(bs_work["stop_id"].to_numpy())}

    urban_br = br_df[(br_df["Route_Type"] != "MTA Commuter Bus") & (br_df["Matched_Stops"] >= 2)].copy()
    urban_br["Route_Code"] = urban_br["Route_Code"].astype(str)

    audit_rows = []
    # route_hops[route_code][dir_sign] = list of dicts: {s_a, s_b, edges_uv, len_m, ff_min}
    route_hops = {}
    south_trav_uv = set()
    route_types = {}

    def hop_cost_quick(na, nb):
        if na == nb:
            return 0.0
        da = dijkstra(G_bus, directed=True, indices=na, limit=15.0)
        return float(da[nb]) if np.isfinite(da[nb]) else 1e6

    for r_row in urban_br.itertuples():
        rc = str(r_row.Route_Code)
        rt = str(r_row.Route_Type)
        route_types[rc] = rt
        sub_mask = bs_work["r_set"].apply(lambda s: rc in s)
        sub = bs_work[sub_mask].reset_index()  # preserves original 'index' into bs_df
        if len(sub) < 2:
            continue

        pts = to_local_xy(sub["X"].to_numpy(), sub["Y"].to_numpy())
        diff = pts[:, None, :] - pts[None, :, :]
        dmat = np.hypot(diff[:, :, 0], diff[:, :, 1])
        i1, i2 = np.unravel_index(np.argmax(dmat), dmat.shape)
        if pts[i1, 1] > pts[i2, 1] or (abs(pts[i1, 1] - pts[i2, 1]) < 200.0 and pts[i1, 0] > pts[i2, 0]):
            i1, i2 = i2, i1

        s_nodes = sub["d_idx"].to_numpy(np.int32)
        s_rows = sub["index"].to_numpy(np.int32)
        t1_n, t2_n = int(s_nodes[i1]), int(s_nodes[i2])

        # Backbone shortest path on undirected road graph
        _, pred_t1 = dijkstra(G_und, directed=False, indices=t1_n, return_predecessors=True)
        path_nodes = []
        cur = t2_n
        if pred_t1[cur] >= 0 or cur == t1_n:
            while cur != t1_n and cur >= 0:
                path_nodes.append(cur)
                cur = int(pred_t1[cur])
            path_nodes.append(t1_n)
            path_nodes.reverse()

        if len(path_nodes) >= 2:
            bb_pts = to_local_xy(d_lon[path_nodes], d_lat[path_nodes])
        else:
            bb_pts = np.vstack([pts[i1], pts[i2]])

        seg_v = np.diff(bb_pts, axis=0)
        seg_l = np.hypot(seg_v[:, 0], seg_v[:, 1])
        keep_s = seg_l > 1e-3
        if not np.any(keep_s):
            bb_pts = np.vstack([pts[i1], pts[i2]])
            seg_v = np.diff(bb_pts, axis=0)
            seg_l = np.hypot(seg_v[:, 0], seg_v[:, 1])
        else:
            keep_mask = np.concatenate([[True], keep_s])
            bb_pts = bb_pts[keep_mask]
            seg_v = np.diff(bb_pts, axis=0)
            seg_l = np.hypot(seg_v[:, 0], seg_v[:, 1])

        bb_cum = np.concatenate([[0.0], np.cumsum(seg_l)])
        bb_tot = max(float(bb_cum[-1]), 1.0)

        taus = np.zeros(len(sub), dtype=np.float64)
        tangents = np.zeros((len(sub), 2), dtype=np.float64)
        for k in range(len(sub)):
            p = pts[k]
            # Vectorized segment projection
            v_len2 = np.maximum(seg_l ** 2, 1e-9)
            t = np.clip(np.sum((p[None, :] - bb_pts[:-1]) * seg_v, axis=1) / v_len2, 0.0, 1.0)
            proj = bb_pts[:-1] + t[:, None] * seg_v
            d2 = np.sum((p[None, :] - proj) ** 2, axis=1)
            m = int(np.argmin(d2))
            taus[k] = (bb_cum[m] + t[m] * seg_l[m]) / bb_tot
            tangents[k] = seg_v[m] / max(seg_l[m], 1e-9)

        # Tangent inner-product directional assignment
        dir0, dir1, ambig = [], [], []
        tags = sub["dir_tag"].to_numpy()
        for k in range(len(sub)):
            tg = tags[k]
            if isinstance(tg, str) and tg in DIR_VEC:
                dot = float(np.dot(DIR_VEC[tg], tangents[k]))
                if dot >= 0.15:
                    dir0.append(k)
                elif dot <= -0.15:
                    dir1.append(k)
                else:
                    ambig.append(k)
            else:
                ambig.append(k)

        # Assign ambiguous stops: terminals go to both; interior picks single min-detour direction
        s0_sorted = sorted(dir0, key=lambda k: taus[k])
        s1_sorted = sorted(dir1, key=lambda k: -taus[k])
        for k in ambig:
            if taus[k] <= 0.05 or taus[k] >= 0.95:
                dir0.append(k)
                dir1.append(k)
            else:
                # Local insertion detour in Euclidean metric (fast & exact for directional street side)
                def ins_detour(seq_k, asc=True):
                    if not seq_k:
                        return 1e9
                    seq_t = [taus[x] for x in seq_k]
                    if asc:
                        pos = int(np.searchsorted(seq_t, taus[k]))
                    else:
                        pos = int(np.searchsorted([-x for x in seq_t], -taus[k]))
                    if pos == 0:
                        return float(dmat[k, seq_k[0]])
                    if pos >= len(seq_k):
                        return float(dmat[seq_k[-1], k])
                    a, b = seq_k[pos - 1], seq_k[pos]
                    return float(dmat[a, k] + dmat[k, b] - dmat[a, b])

                if ins_detour(s0_sorted, True) <= ins_detour(s1_sorted, False):
                    dir0.append(k)
                else:
                    dir1.append(k)

        route_hops[rc] = {0: [], 1: []}
        n_hops, n_disc, n_detour, tot_len_km = 0, 0, 0, 0.0

        for d_sign, raw_idxs in ((0, sorted(set(dir0), key=lambda k: taus[k])),
                                 (1, sorted(set(dir1), key=lambda k: -taus[k]))):
            if len(raw_idxs) < 2:
                continue
            # Local adjacent-pair 2-opt cleanup on Euclidean distance
            seq = list(raw_idxs)
            for _ in range(2):
                changed = False
                for p_i in range(1, len(seq) - 2):
                    a, b, c, d = seq[p_i - 1], seq[p_i], seq[p_i + 1], seq[p_i + 2]
                    if dmat[a, c] + dmat[c, b] + dmat[b, d] + 15.0 < dmat[a, b] + dmat[b, c] + dmat[c, d]:
                        seq[p_i], seq[p_i + 1] = c, b
                        changed = True
                if not changed:
                    break

            # Stitch consecutive stops via G_bus (skip identical drive nodes only for pathing; keep 0-cost link for stop connectivity)
            for a, b in zip(seq[:-1], seq[1:]):
                na, nb = int(s_nodes[a]), int(s_nodes[b])
                ra, rb = int(s_rows[a]), int(s_rows[b])
                if na == nb:
                    route_hops[rc][d_sign].append({
                        "sa": ra, "sb": rb, "edges_uv": [], "len_m": 0.0, "ff_min": 0.0
                    })
                    continue
                euc = float(dmat[a, b])
                if euc > 3500.0:
                    n_disc += 1
                    continue
                d_arr, pr = dijkstra(G_bus, directed=True, indices=na, return_predecessors=True, limit=15.0)
                if not np.isfinite(d_arr[nb]) or pr[nb] < 0:
                    n_disc += 1
                    continue
                cur = nb
                hop_len, hop_ff = 0.0, 0.0
                hop_uvs = []
                while cur != na and cur >= 0:
                    prv = int(pr[cur])
                    rec = uv_best[(prv, cur)]
                    hop_len += rec[1]
                    hop_ff += rec[2]
                    hop_uvs.append((rec[3], rec[4]))
                    cur = prv
                hop_uvs.reverse()
                n_hops += 1
                tot_len_km += hop_len / 1000.0
                if euc > 100.0 and (hop_len / euc) > 3.0:
                    n_detour += 1
                if rc in SOUTH_ROUTES:
                    south_trav_uv.update(hop_uvs)
                route_hops[rc][d_sign].append({
                    "sa": ra, "sb": rb, "edges_uv": hop_uvs, "len_m": hop_len, "ff_min": hop_ff
                })

        audit_rows.append({
            "Route_Code": rc,
            "Route_Type": rt,
            "Matched_Stops": int(len(sub)),
            "Dir0_Stops": int(len(set(dir0))),
            "Dir1_Stops": int(len(set(dir1))),
            "Hops": n_hops,
            "Discontinuities": n_disc,
            "Detours_gt3x": n_detour,
            "Detour_Pct": round(100.0 * n_detour / max(n_hops, 1), 2),
            "Reconstructed_km": round(tot_len_km, 2),
        })

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(os.path.join(RES_DIR, "audit_58_routes.csv"), index=False)

    # Derive B1 Corridor Edge Set strictly from (South 10 traversed edges) ∩ (Q1 city core named spine)
    ed_c = ed_df[(ed_df["in_city_core"] == True) & (~ed_df["is_closed_access"])].copy()
    ed_c["ux"] = nd_xy_df.loc[ed_c["u"].to_numpy(), "x"].to_numpy()
    ed_c["uy"] = nd_xy_df.loc[ed_c["u"].to_numpy(), "y"].to_numpy()
    ed_c["vx"] = nd_xy_df.loc[ed_c["v"].to_numpy(), "x"].to_numpy()
    ed_c["vy"] = nd_xy_df.loc[ed_c["v"].to_numpy(), "y"].to_numpy()
    ed_c["mx"] = 0.5 * (ed_c["ux"] + ed_c["vx"])
    ed_c["my"] = 0.5 * (ed_c["uy"] + ed_c["vy"])

    spine_re = r"Hanover|Potee|Patapsco Avenue|\bLight Street\b|\b(?:North |South )?Charles Street\b"
    ed_c["uv"] = list(zip(ed_c["u"].astype(int), ed_c["v"].astype(int)))
    mask_spine = (
        ed_c["name_clean"].fillna("").str.contains(spine_re, case=False, regex=True)
        & (ed_c["mx"] >= COR_MIN_LON)
        & (ed_c["my"] <= COR_MAX_LAT)
        & ed_c["uv"].isin(south_trav_uv)
        & ed_c["uv"].isin(net_s1.uv_to_eidx)
    )
    b1_df = ed_c[mask_spine].drop_duplicates(subset=["u", "v"]).copy()

    # Ensure Hanover Bridge (both dirs) and South Approach are always explicitly tagged
    br_set = set(HAN_BRIDGE_UV)
    must_add = []
    for uv in list(br_set) + [HAN_APPR_SB_UV]:
        if uv not in set(b1_df["uv"]):
            r_match = ed_c[ed_c["uv"] == uv].head(1)
            if len(r_match) > 0:
                must_add.append(r_match)
    if must_add:
        b1_df = pd.concat([b1_df] + must_add, ignore_index=True).drop_duplicates(subset=["u", "v"])

    segs, q1_caps, t_b1, t_b2 = [], [], [], []
    for r in b1_df.itertuples():
        uv = (int(r.u), int(r.v))
        eidx = net_s1.uv_to_eidx[uv]
        qc = float(net_s1.cap[eidx])
        q1_caps.append(qc)
        nm = str(r.name_clean) if pd.notna(r.name_clean) else ""
        if uv in br_set:
            segs.append("B1-b_bridge")
            t_b1.append("TSP_preserve_2200")
            t_b2.append("DedLane_cap_1320")
        elif uv == HAN_APPR_SB_UV:
            segs.append("B1-b_approach")
            t_b1.append("QueueJump_cap_2200")
            t_b2.append("Untouched_cap_3300")
        elif re.search(r"Light Street|Charles Street", nm, re.I):
            segs.append("B1-c_cbd")
            tr = "DedLane_TSP" if float(r.lanes_dir) >= 2.0 else "TSP_only"
            t_b1.append(tr); t_b2.append(tr)
        else:
            segs.append("B1-a_south")
            tr = "DedLane_TSP" if float(r.lanes_dir) >= 2.0 else "TSP_only"
            t_b1.append(tr); t_b2.append(tr)

    b1_df["segment"] = segs
    b1_df["q1_cap"] = q1_caps
    b1_df["treatment_b1b1"] = t_b1
    b1_df["treatment_b1b2"] = t_b2

    keep_cols = [
        "u", "v", "segment", "name_clean", "highway_clean", "length",
        "lanes_dir", "lanes_imputed", "q1_cap", "treatment_b1b1", "treatment_b1b2"
    ]
    b1_out = b1_df[keep_cols].rename(columns={"length": "length_m"}).sort_values(["segment", "u", "v"]).reset_index(drop=True)
    b1_out.to_csv(os.path.join(RES_DIR, "b1_corridor_edges.csv"), index=False)

    # Also build B2 Cross-Harbor Express route (S4): Brooklyn/Curtis Bay -> Hanover Br -> Pratt & Light -> Dundalk/East Port
    def build_b2_hops():
        # Pick ordered stops spanning Z3 South Baltimore -> CBD South -> Z1 East Port
        sb_c = bs_work[(bs_work["County"] == "Baltimore City") & (bs_work["Y"] < SB_MAX_LAT)]
        ep_c = bs_work[(bs_work["X"] > EP_MIN_LON) & (bs_work["Y"] >= EP_MIN_LAT) & (bs_work["Y"] < EP_MAX_LAT)]
        s_start = int(sb_c.sort_values("Rider_Tota", ascending=False).iloc[0].name)
        s_han   = int(sb_c[sb_c["stop_name"].str.contains("HANOVER|POTEE|PATAPSCO", case=False, na=False)].sort_values("Rider_Tota", ascending=False).iloc[0].name)
        s_curt  = int(sb_c[sb_c["X"] > -76.595].sort_values("Rider_Tota", ascending=False).iloc[0].name)
        # Pratt & Light transfer hub
        s_cbd   = int(bs_work[bs_work["stop_id"] == 1267].index[0])
        # East Port anchor stops (2-3 top stops spanning W->E in Dundalk/Port box)
        ep_top  = list(ep_c.sort_values("Rider_Tota", ascending=False).head(3).index)
        ep_top  = sorted(ep_top, key=lambda idx: bs_work.at[idx, "X"])
        ordered_in = [s_curt, s_start, s_han, s_cbd] + ep_top
        # deduplicate preserving order
        seen = set(); seq0 = []
        for x in ordered_in:
            if x not in seen:
                seq0.append(x); seen.add(x)
        seq1 = list(reversed(seq0))
        b2_hops = {0: [], 1: []}
        b2_km = 0.0
        for d_sign, seq in ((0, seq0), (1, seq1)):
            for a, b in zip(seq[:-1], seq[1:]):
                na, nb = int(bs_work.at[a, "d_idx"]), int(bs_work.at[b, "d_idx"])
                if na == nb or na < 0 or nb < 0:
                    continue
                d_arr, pr = dijkstra(G_bus, directed=True, indices=na, return_predecessors=True, limit=40.0)
                if not np.isfinite(d_arr[nb]) or pr[nb] < 0:
                    continue
                cur = nb; hop_len = 0.0; hop_ff = 0.0; hop_uvs = []
                while cur != na and cur >= 0:
                    prv = int(pr[cur])
                    rec = uv_best[(prv, cur)]
                    hop_len += rec[1]; hop_ff += rec[2]; hop_uvs.append((rec[3], rec[4]))
                    cur = prv
                hop_uvs.reverse()
                b2_km += hop_len / 1000.0
                b2_hops[d_sign].append({"sa": a, "sb": b, "edges_uv": hop_uvs, "len_m": hop_len, "ff_min": hop_ff})
        b2_stops_info = [{"stop_id": int(bs_work.at[i, "stop_id"]), "stop_name": str(bs_work.at[i, "stop_name"]),
                          "X": float(bs_work.at[i, "X"]), "Y": float(bs_work.at[i, "Y"])} for i in seq0]
        return b2_hops, b2_stops_info, round(b2_km, 2)

    b2_hops, b2_stops_info, b2_km = build_b2_hops()
    sb_sub = audit_df[audit_df["Route_Code"].isin(SOUTH_ROUTES)]
    print(f"  58 routes: total hops={audit_df['Hops'].sum()}, disc={audit_df['Discontinuities'].sum()}, "
          f"detour>3x={audit_df['Detours_gt3x'].sum()} ({100*audit_df['Detours_gt3x'].sum()/audit_df['Hops'].sum():.2f}%)")
    print(f"  South 10 routes: hops={sb_sub['Hops'].sum()}, disc={sb_sub['Discontinuities'].sum()}, "
          f"detour>3x={sb_sub['Detours_gt3x'].sum()} ({100*sb_sub['Detours_gt3x'].sum()/sb_sub['Hops'].sum():.2f}%)")
    print(f"  B1 corridor edges derived from reconstruction: {len(b1_out)} "
          f"(segments={b1_out['segment'].value_counts().to_dict()})")
    print(f"  Hanover Bridge traversed: {(49438222,1921377315) in south_trav_uv} / {(1921377315,49438222) in south_trav_uv}; "
          f"South approach: {HAN_APPR_SB_UV in south_trav_uv}")
    print(f"  B2 Express total bidirectional length: {b2_km} km across {len(b2_stops_info)} anchor stops")

    return {
        "audit_df": audit_df,
        "route_hops": route_hops,
        "route_types": route_types,
        "b1_df": b1_out,
        "b2_hops": b2_hops,
        "b2_stops_info": b2_stops_info,
        "b2_km": b2_km,
        "dir_stats": dir_stats,
        "south_trav_uv": south_trav_uv,
        "G_und": G_und,
        "d_map": d_map,
        "d_nodes": d_nodes,
    }


# =============================================================================
# MODULE 2: WALK-CATCHMENT CONTRACTION & EXACT 3-LAYER TRANSIT SUPERGRAPH
# =============================================================================
class WalkTransitEngine:
    def __init__(self, nd_df, nw_df, ew_df, bs_df, net_s1, m1, params=None):
        self.p = dict(PARAMS if params is None else params)
        self.bs = bs_df.copy().reset_index(drop=True)
        self.Ns = len(self.bs)
        self.city_mask = (self.bs["County"] == "Baltimore City").to_numpy()
        self.sb_mask = self.city_mask & (self.bs["Y"].to_numpy() < SB_MAX_LAT)
        self.ep_mask = (
            (self.bs["X"].to_numpy() > EP_MIN_LON)
            & (self.bs["Y"].to_numpy() >= EP_MIN_LAT)
            & (self.bs["Y"].to_numpy() < EP_MAX_LAT)
        )
        self.Rider_On = self.bs["Rider_On"].fillna(0.0).to_numpy(np.float64)
        self.Rider_Off = self.bs["Rider_Off"].fillna(0.0).to_numpy(np.float64)
        self.Rider_Tot = self.bs["Rider_Tota"].fillna(0.0).to_numpy(np.float64)
        self.base_noshelter = (self.bs["Has_Shelter"].fillna(0).to_numpy(np.int32) == 0)

        # Anchor walk nodes (append as virtual terminal indices Ns .. Ns+Na-1 for pure evaluation)
        self.anchor_names = ["JHH", "UMMC", "STADIUM", "CBD", "WEST_BALT"]
        self.anchor_wn = []
        nw_lon = nw_df["x"].to_numpy(np.float64)
        nw_lat = nw_df["y"].to_numpy(np.float64)
        nw_ids = nw_df["osmid"].to_numpy(np.int64)
        nw_map = {int(n): i for i, n in enumerate(nw_ids)}
        nd_xy = nd_df.set_index("osmid")[["x", "y"]]
        for aname, did, forced_wn in [
            ("JHH", JHH_NODE, JHH_NODE),
            ("UMMC", UMMC_NODE, UMMC_NODE),
            ("STADIUM", STAD_DRV, STAD_WALK),
            ("CBD", CBD_DRV, None),
            ("WEST_BALT", WB_DRV, None),
        ]:
            if forced_wn is not None and forced_wn in nw_map:
                self.anchor_wn.append(nw_map[forced_wn])
            else:
                lon, lat = float(nd_xy.at[did, "x"]), float(nd_xy.at[did, "y"])
                d2 = ((nw_lon - lon) * COS_LAT) ** 2 + (nw_lat - lat) ** 2
                self.anchor_wn.append(int(np.argmin(d2)))
        self.Na = len(self.anchor_names)
        self.Nt = self.Ns + self.Na  # total physical W-layer nodes

        # Walk graph arrays (deduplicate parallel multigraph edges keeping shortest length)
        self.w_nodes = nw_ids
        self.w_map = nw_map
        self.Nw = len(nw_ids)
        wu_raw = np.array([nw_map[int(x)] for x in ew_df["u"].to_numpy()], dtype=np.int32)
        wv_raw = np.array([nw_map[int(x)] for x in ew_df["v"].to_numpy()], dtype=np.int32)
        wlen_raw = ew_df["length"].to_numpy(np.float64)
        # STRICT FORMULA CONSISTENCY: t_e^w = walk_time_sec / 60 directly (no L_e / v_w recomputation)
        tw_raw = ew_df["walk_time_sec"].to_numpy(np.float64) / 60.0
        ia_raw = ((~ew_df["is_dedicated_walkway"].to_numpy(bool)) & (ew_df["highway_clean"].isin(ART_HW).to_numpy(bool)))
        self.emp_v_w = float(np.median(wlen_raw / np.maximum(ew_df["walk_time_sec"].to_numpy(np.float64), 1e-6)))
        self.nw_lon = nw_lon
        self.nw_lat = nw_lat

        uv_w_best = {}
        for idx_e, (u0, v0, l0) in enumerate(zip(wu_raw, wv_raw, wlen_raw)):
            k = (int(u0), int(v0))
            if k not in uv_w_best or l0 < uv_w_best[k][0]:
                uv_w_best[k] = (float(l0), idx_e)
        keep_w_idx = np.array([v[1] for v in uv_w_best.values()], dtype=np.int32)
        self.wu = wu_raw[keep_w_idx]
        self.wv = wv_raw[keep_w_idx]
        self.w_len = wlen_raw[keep_w_idx]
        self.t_w = tw_raw[keep_w_idx]
        self.I_a = ia_raw[keep_w_idx]
        ew_hw_unp = (~ew_df["is_dedicated_walkway"].to_numpy(bool))[keep_w_idx]

        # Empirical walk-edge midpoint & Q1 arterial mapping (for rho_e inheritance)
        self.w_e_mx = 0.5 * (nw_lon[self.wu] + nw_lon[self.wv])
        self.w_e_my = 0.5 * (nw_lat[self.wu] + nw_lat[self.wv])
        self.q1_map = np.full(len(self.wu), -1, dtype=np.int32)
        q1_city_idx = np.where((net_s1.in_city_core) & (~net_s1.is_conn))[0]
        q1_mx = np.array([0.5 * (net_s1.xy[int(net_s1.u_osm[e])][0] + net_s1.xy[int(net_s1.v_osm[e])][0]) for e in q1_city_idx])
        q1_my = np.array([0.5 * (net_s1.xy[int(net_s1.u_osm[e])][1] + net_s1.xy[int(net_s1.v_osm[e])][1]) for e in q1_city_idx])
        tree = cKDTree(to_local_xy(q1_mx, q1_my))

        art_idx = np.where(self.I_a)[0]
        exact_cnt, kdt_cnt, fb_cnt = 0, 0, 0
        art_mxy = to_local_xy(self.w_e_mx[art_idx], self.w_e_my[art_idx])
        kdt_d, kdt_pos = tree.query(art_mxy)
        for pos, we in enumerate(art_idx):
            uo, vo = int(self.w_nodes[self.wu[we]]), int(self.w_nodes[self.wv[we]])
            if (uo, vo) in net_s1.uv_to_eidx:
                self.q1_map[we] = net_s1.uv_to_eidx[(uo, vo)]
                exact_cnt += 1
            elif (vo, uo) in net_s1.uv_to_eidx:
                self.q1_map[we] = net_s1.uv_to_eidx[(vo, uo)]
                exact_cnt += 1
            elif kdt_d[pos] <= 100.0:
                self.q1_map[we] = int(q1_city_idx[kdt_pos[pos]])
                kdt_cnt += 1
            else:
                fb_cnt += 1
        self.walk_q1_stats = {
            "raw_walk_edges": int(len(wu_raw)),
            "dedup_walk_edges": int(len(self.wu)),
            "arterial_unprotected_edges": int(len(art_idx)),
            "residential_exempt_edges": int((ew_hw_unp & ~self.I_a).sum()),
            "exact_uv_matched": exact_cnt,
            "kdtree_100m_matched": kdt_cnt,
            "fallback_rho030": fb_cnt,
            "empirical_median_vw_mps": round(self.emp_v_w, 3),
        }

        # Precompute CSR topology of G_wlen for fast walk-catchment contraction
        self.G_wlen = csr_matrix((self.w_len, (self.wu, self.wv)), shape=(self.Nw, self.Nw))
        tmp_w = csr_matrix((np.arange(1, len(self.wu) + 1, dtype=np.int32), (self.wu, self.wv)), shape=(self.Nw, self.Nw))
        self._w_indptr = tmp_w.indptr
        self._w_indices = tmp_w.indices
        self._w_eorder = tmp_w.data - 1

        # Map each stop + anchor to walk node index
        self.term_wn = np.array(
            [nw_map.get(int(x), -1) for x in self.bs["nearest_walk_node"].to_numpy()] + self.anchor_wn,
            dtype=np.int32
        )
        # Reverse index: walk_node -> list of terminal indices
        self.wn_to_terms = {}
        for ti, wn in enumerate(self.term_wn):
            if wn >= 0:
                self.wn_to_terms.setdefault(int(wn), []).append(ti)

        # W1 Upgrade Sets (strictly X >= -76.630, Y <= 39.305, ZERO US-40 overlap)
        b1_spine_stop_mask = (
            self.city_mask
            & (self.bs["X"].to_numpy() >= COR_MIN_LON)
            & (self.bs["Y"].to_numpy() <= COR_MAX_LAT)
            & self.bs["stop_name"].fillna("").str.contains(r"HANOVER|POTEE|PATAPSCO|LIGHT ST|CHARLES ST", case=False, regex=True).to_numpy()
        )
        self.w1_shelter_mask = (
            (self.sb_mask & self.base_noshelter & (self.Rider_Tot >= 50.0))
            | (b1_spine_stop_mask & self.base_noshelter & (self.Rider_Tot >= 100.0))
        )
        w1_seed_terms = np.where(self.sb_mask | b1_spine_stop_mask)[0]
        w1_nodes = set()
        for ti in w1_seed_terms:
            wn = int(self.term_wn[ti])
            if wn >= 0:
                d = dijkstra(self.G_wlen, directed=True, indices=wn, limit=self.p["d_w1"])
                w1_nodes.update(np.where(np.isfinite(d))[0].tolist())
        in_w1_hull = np.array([(int(u) in w1_nodes and int(v) in w1_nodes) for u, v in zip(self.wu, self.wv)])
        in_w1_box = (self.w_e_mx >= COR_MIN_LON) & (self.w_e_my <= COR_MAX_LAT)
        self.w1_edge_mask = self.I_a & in_w1_hull & in_w1_box
        self.w1_dir_km = float(self.w_len[self.w1_edge_mask].sum() / 1000.0)
        self.w1_cl_km = self.w1_dir_km / 2.0  # centerline km approx (two-sided/two-way directed edges)

        # Precompute physical walk-catchment neighbor table at default d_w (and helper for sensitivity radii)
        self.catch_cache = {}
        self.get_physical_catchment(self.p["d_w"])

        # Build route hop references against Q1 road network
        self.m1 = m1
        self.net_s1 = net_s1
        self.route_types = dict(m1["route_types"])
        self.route_types["B2"] = "MTA Local Bus - Express BusLink"

        # Pre-index hop edges into Q1 road edge IDs (or free-flow fallback if outside Q1 skeleton)
        self.ed_ff_map = {}  # will be filled from caller via set_drive_ff
        self.b1_df = m1["b1_df"]
        self.b1_ded_std = set()      # B1-a + B1-c lanes_dir >= 2.0
        self.b1_tsp_std = set()      # B1-a + B1-c lanes_dir < 2.0
        self.b1_bridge_set = set(HAN_BRIDGE_UV)
        self.b1_appr_set = {HAN_APPR_SB_UV}
        for r in self.b1_df.itertuples():
            uv = (int(r.u), int(r.v))
            if r.segment in ("B1-a_south", "B1-c_cbd"):
                if float(r.lanes_dir) >= 2.0:
                    self.b1_ded_std.add(uv)
                else:
                    self.b1_tsp_std.add(uv)

        # Store hop list templates
        self.hop_records_base = []
        self.hop_records_b2 = []
        self.rs_to_node = {}  # (route, dir, stop_row) -> local R index
        self.route_edge_q1_sets = {}

        # Pre-index drive free-flow lookup from Q1 network + full drive table
        self._build_hop_templates(m1["route_hops"], self.hop_records_base, include_b2=False)
        self._build_hop_templates({"B2": m1["b2_hops"]}, self.hop_records_b2, include_b2=True)

        # Cache of per-terminal contracted walk dicts for fast fixed-point updates
        self._last_rho = None
        self._last_w1 = None
        self._last_lam = None
        self._last_dw = None
        self._walk_adj_cache = None

    def set_drive_ff_map(self, ed_df):
        m = {}
        for u, v, ff in zip(ed_df["u"].to_numpy(np.int64), ed_df["v"].to_numpy(np.int64),
                            ed_df["free_flow_time_sec"].to_numpy(np.float64)):
            uv = (int(u), int(v))
            fm = float(ff) / 60.0
            if uv not in m or fm < m[uv]:
                m[uv] = fm
        self.ed_ff_map = m

    def _build_hop_templates(self, hops_dict, out_list, include_b2=False):
        for rc, ddict in hops_dict.items():
            q1_edges_r = set()
            for d_sign in (0, 1):
                for h in ddict[d_sign]:
                    sa, sb = int(h["sa"]), int(h["sb"])
                    for s_i in (sa, sb):
                        key = (rc, d_sign, s_i)
                        if key not in self.rs_to_node:
                            self.rs_to_node[key] = len(self.rs_to_node)
                    uv_list = h["edges_uv"]
                    q1_idx = []
                    non_q1_ff = 0.0
                    for uv in uv_list:
                        ei = self.net_s1.uv_to_eidx.get(uv, -1)
                        if ei >= 0:
                            q1_idx.append((uv, ei))
                            q1_edges_r.add(ei)
                        else:
                            # Fallback local street free-flow
                            non_q1_ff += 0.0  # accounted in h['ff_min'] proportionally below
                    out_list.append((rc, d_sign, sa, sb, q1_idx, uv_list, float(h["ff_min"]), float(h["len_m"])))
            self.route_edge_q1_sets[rc] = sorted(q1_edges_r)

    def get_physical_catchment(self, d_w):
        if d_w in self.catch_cache:
            return self.catch_cache[d_w]
        adj = []
        tot_pairs = 0
        for ti in range(self.Nt):
            wn = int(self.term_wn[ti])
            if wn < 0:
                adj.append({})
                continue
            d = dijkstra(self.G_wlen, directed=True, indices=wn, limit=d_w)
            reach = np.where(np.isfinite(d))[0]
            nb_dict = {}
            for rn in reach:
                tlist = self.wn_to_terms.get(int(rn))
                if tlist:
                    for tj in tlist:
                        if tj != ti:
                            nb_dict[tj] = float(d[rn])
            adj.append(nb_dict)
            tot_pairs += len(nb_dict)
        # Also compute stop-to-stop reachable fraction over 2,654 stops
        stop_reach_pairs = sum(sum(1 for tj in adj[i] if tj < self.Ns) for i in range(self.Ns))
        unreach_pct = 100.0 * (1.0 - stop_reach_pairs / (self.Ns * (self.Ns - 1)))
        res = {"adj": adj, "tot_pairs": tot_pairs, "stop_unreach_pct": round(unreach_pct, 2)}
        self.catch_cache[d_w] = res
        return res

    def compute_contracted_walk_edges(self, rho_vec, use_w1=False, lam_s=None, d_w=None):
        if lam_s is None:
            lam_s = self.p["lam_s"]
        if d_w is None:
            d_w = self.p["d_w"]
        phys = self.get_physical_catchment(d_w)
        phys_adj = phys["adj"]

        # Generalized walk edge cost c_e^w = t_e^w * (1 + lam_s * I_a * I_u * rho_e)
        rho_w = np.where(self.q1_map >= 0, rho_vec[np.maximum(self.q1_map, 0)], 0.30)
        I_u = (~self.w1_edge_mask) if use_w1 else np.ones(len(self.wu), dtype=bool)
        c_w = self.t_w * (1.0 + lam_s * self.I_a.astype(np.float64) * I_u.astype(np.float64) * rho_w)
        G_wc = csr_matrix((c_w[self._w_eorder], self._w_indices, self._w_indptr), shape=(self.Nw, self.Nw))

        # Incremental caching check during fixed-point iterations
        can_inc = (
            self._walk_adj_cache is not None
            and self._last_w1 == use_w1
            and self._last_lam == lam_s
            and self._last_dw == d_w
            and self._last_rho is not None
        )
        # Safety upper time bound for Dijkstra so all physical d_w edges are covered even at max stress
        max_lim = (d_w / max(self.emp_v_w, 0.8) / 60.0) * (1.0 + lam_s * 2.5) + 2.0

        changed_nodes = None
        if can_inc:
            ch_e = np.where((self.I_a) & (I_u) & (self.q1_map >= 0) &
                            (np.abs(rho_vec[np.maximum(self.q1_map, 0)] - self._last_rho[np.maximum(self.q1_map, 0)]) > 5e-4))[0]
            if len(ch_e) == 0:
                return self._walk_adj_cache, phys["tot_pairs"], phys["stop_unreach_pct"], 0
            # Flag terminals within d_w box of changed edges (conservative Euclidean filter)
            ch_mx = self.w_e_mx[ch_e]; ch_my = self.w_e_my[ch_e]
            t_tree = cKDTree(to_local_xy(ch_mx, ch_my))
            t_lon = self.nw_lon[np.maximum(self.term_wn, 0)]
            t_lat = self.nw_lat[np.maximum(self.term_wn, 0)]
            d_near, _ = t_tree.query(to_local_xy(t_lon, t_lat))
            changed_nodes = set(np.where(d_near <= d_w + 150.0)[0].tolist())
            new_cache = list(self._walk_adj_cache)
        else:
            new_cache = [{} for _ in range(self.Nt)]

        # Also decompose pure walk time vs stress increment along shortest generalized path
        recomp = 0
        for ti in range(self.Nt):
            if can_inc and ti not in changed_nodes:
                continue
            recomp += 1
            wn = int(self.term_wn[ti])
            if wn < 0 or not phys_adj[ti]:
                new_cache[ti] = {}
                continue
            d_c = dijkstra(G_wc, directed=True, indices=wn, limit=max_lim)
            # Filter strictly to physically reachable d_w pairs (domain lock!)
            nb_out = {}
            for tj in phys_adj[ti].keys():
                rj = int(self.term_wn[tj])
                if rj >= 0 and np.isfinite(d_c[rj]):
                    nb_out[tj] = float(d_c[rj])
            new_cache[ti] = nb_out

        self._walk_adj_cache = new_cache
        self._last_rho = rho_vec.copy()
        self._last_w1 = use_w1
        self._last_lam = lam_s
        self._last_dw = d_w
        return new_cache, phys["tot_pairs"], phys["stop_unreach_pct"], recomp

    def build_supergraph(self, t_car, rho_vec, use_w1=False, use_b1=False, bridge_mode="none",
                         use_b2=False, night=False, p_override=None):
        """
        Exact 3-layer transit supergraph:
          W layer: [0 .. Nt-1]              (boarding / transfer / origin)
          R layer: [Nt .. Nt+Nr-1]          (in-vehicle directed route-stop nodes)
          E layer: [Nt+Nr .. 2*Nt+Nr-1]     (final egress / destination; avoids first-boarding transfer penalty)
        Returns CSR graph + metadata dict for component tracing.
        """
        p = dict(self.p if p_override is None else p_override)
        walk_adj, tot_wpairs, unreach_pct, recomp_cnt = self.compute_contracted_walk_edges(
            rho_vec, use_w1=use_w1, lam_s=p["lam_s"], d_w=p["d_w"]
        )
        Nt = self.Nt
        Nr = len(self.rs_to_node)
        Ntot = 2 * Nt + Nr
        E_off = Nt + Nr

        rows, cols, data = [], [], []
        edge_comp = {}  # optional tag only for component breakdown

        # 1. Walk edges in W layer & E layer + zero-cost W(s)->E(s)
        for ti in range(Nt):
            # zero-cost exit to E layer
            rows.append(ti); cols.append(E_off + ti); data.append(0.0)
            for tj, wc in walk_adj[ti].items():
                rows.append(ti); cols.append(tj); data.append(wc)
                rows.append(E_off + ti); cols.append(E_off + tj); data.append(wc)

        # 2. Compute route mean V/C for bus bunching wait formula
        route_vc = {}
        for rc, eidxs in self.route_edge_q1_sets.items():
            if eidxs:
                vc_vals = rho_vec[eidxs]
                # Dedicated B1 priority reduces bunching sensitivity on covered corridor edges
                route_vc[rc] = float(np.clip(np.mean(vc_vals), 0.0, 1.8))
            else:
                route_vc[rc] = 0.35
        if use_b1:
            for rc in SOUTH_ROUTES:
                route_vc[rc] = route_vc.get(rc, 0.5) * 0.72
        if use_b2:
            route_vc["B2"] = 0.35

        # 3. Active route hops
        active_hops = self.hop_records_base + (self.hop_records_b2 if use_b2 else [])
        noshelter = self.base_noshelter & (~self.w1_shelter_mask) if use_w1 else self.base_noshelter
        th_u_val = p["night_th_u"] if night else p["th_u"]
        del_t = p["del_t"]
        tau_d = p["tau_d"]
        eta_m, eta_p = p["eta_m"], p["eta_p"]
        gam_p, gam_q = p["gam_p"], p["gam_q"]
        th_b = p["th_b"]

        seen_board = set()
        seen_alight = set()
        seen_routes = set()

        for (rc, d_sign, sa, sb, q1_idx, uv_list, ff_tot, len_m) in active_hops:
            ra = Nt + self.rs_to_node[(rc, d_sign, sa)]
            rb = Nt + self.rs_to_node[(rc, d_sign, sb)]
            seen_routes.add(rc)

            # Boarding edge W(s) -> R(r, d, s) and Alighting edges R->W (transfer) & R->E (final)
            for s_i, r_nid in ((sa, ra), (sb, rb)):
                bkey = (s_i, r_nid)
                if bkey not in seen_board:
                    seen_board.add(bkey)
                    H_r = route_headway(self.route_types[rc], rc, p, night=night)
                    I_n = 1.0 if noshelter[s_i] else 0.0
                    w_rs = 0.5 * H_r * (1.0 + th_b * route_vc.get(rc, 0.4)) * (1.0 + th_u_val * I_n)
                    rows.append(s_i); cols.append(r_nid); data.append(w_rs)
                if r_nid not in seen_alight:
                    seen_alight.add(r_nid)
                    rows.append(r_nid); cols.append(s_i); data.append(del_t)
                    rows.append(r_nid); cols.append(E_off + s_i); data.append(0.0)

            # In-vehicle hop running time
            if not uv_list:
                t_hop = 0.0
            else:
                q1_dict = {uv: ei for uv, ei in q1_idx}
                t_hop = 0.0
                n_q1 = len(q1_idx)
                n_tot = len(uv_list)
                for uv in uv_list:
                    ei = q1_dict.get(uv, -1)
                    if ei >= 0:
                        t_c = float(t_car[ei])
                        t0_c = float(self.net_s1.t0_min[ei])
                        t0_b = eta_p * t0_c
                        if use_b1 and uv in self.b1_ded_std:
                            t_hop += gam_p * max(t0_b, eta_p * t0_c)
                        elif use_b1 and uv in self.b1_tsp_std:
                            t_hop += gam_q * t_c
                        elif use_b1 and uv in self.b1_bridge_set:
                            if bridge_mode == "b1b2":
                                t_hop += gam_p * max(t0_b, eta_p * t0_c)
                            elif bridge_mode == "b1b1":
                                t_hop += gam_q * t_c
                            else:
                                t_hop += eta_m * t_c
                        elif use_b1 and uv in self.b1_appr_set and bridge_mode == "b1b1":
                            # Dedicated queue-jump lane on 235.6 m south approach
                            t_hop += gam_p * max(t0_b, eta_p * t0_c)
                        else:
                            t_hop += eta_m * t_c
                    else:
                        # Local street segment outside Q1 skeleton
                        ff_seg = self.ed_ff_map.get(uv, ff_tot / max(n_tot, 1))
                        t_hop += eta_m * ff_seg
                t_hop += tau_d

            rows.append(ra); cols.append(rb); data.append(max(t_hop, 0.0))

        G_pt = csr_matrix((np.array(data, np.float64), (np.array(rows, np.int32), np.array(cols, np.int32))),
                          shape=(Ntot, Ntot))
        meta = {
            "Ntot": Ntot, "Nt": Nt, "Nr": Nr, "E_off": E_off,
            "tot_wpairs": tot_wpairs, "stop_unreach_pct": unreach_pct,
            "walk_recomp": recomp_cnt,
            "walk_adj": walk_adj,
        }
        return G_pt, meta

    def eval_transit_matrix(self, G_pt, meta):
        """Returns full (Nt x Nt) transit generalized travel-time matrix using exact 3-layer graph."""
        E_off = meta["E_off"]
        T = np.full((self.Nt, self.Nt), np.inf, dtype=np.float32)
        e_idx = np.arange(E_off, E_off + self.Nt, dtype=np.int32)
        G_csr = G_pt.tocsr()
        for i in range(self.Nt):
            d = dijkstra(G_csr, directed=True, indices=i)
            T[i, :] = d[e_idx]
        return T

    def decompose_od_components(self, G_pt, meta, orig_indices, dest_indices, orig_w, dest_w):
        """Exact additive path decomposition into (walk, wait, in_veh, transfer) via predecessor trace."""
        E_off = meta["E_off"]
        Nt = meta["Nt"]
        Nr = meta["Nr"]
        # Build lookup (u, v) -> edge type (0=walk, 1=wait, 2=in_veh, 3=transfer)
        # Fast rule from node layer indices:
        #   W->W or E->E: walk (0)
        #   W->R: wait (1)
        #   R->R: in_veh (2)
        #   R->W: transfer (3)
        #   W->E or R->E: zero-cost exit
        sums = np.zeros(4, dtype=np.float64)
        tot_t, tot_w = 0.0, 0.0
        n_trans_sum = 0.0
        G_csr = G_pt.tocsr()

        # Pre-aggregate weights for dest_indices
        dw_arr = np.asarray(dest_w, dtype=np.float64)
        ow_arr = np.asarray(orig_w, dtype=np.float64)

        for ii, oi in enumerate(orig_indices):
            w_o = ow_arr[ii]
            if w_o <= 0:
                continue
            d_arr, pr = dijkstra(G_csr, directed=True, indices=int(oi), return_predecessors=True)
            for jj, dj in enumerate(dest_indices):
                w_d = dw_arr[jj]
                if w_d <= 0 or oi == dj:
                    continue
                end_n = E_off + int(dj)
                val = float(d_arr[end_n])
                if not np.isfinite(val):
                    continue
                w = w_o * w_d
                # Trace predecessor path
                cur = end_n
                c_vec = [0.0, 0.0, 0.0, 0.0]
                nt_k = 0
                while cur != oi and cur >= 0:
                    prv = int(pr[cur])
                    if prv < 0:
                        break
                    edge_c = float(d_arr[cur] - d_arr[prv])
                    if prv < Nt and cur < Nt:
                        c_vec[0] += edge_c
                    elif prv >= E_off and cur >= E_off:
                        c_vec[0] += edge_c
                    elif prv < Nt and Nt <= cur < E_off:
                        c_vec[1] += edge_c
                    elif Nt <= prv < E_off and Nt <= cur < E_off:
                        c_vec[2] += edge_c
                    elif Nt <= prv < E_off and cur < Nt:
                        c_vec[3] += edge_c
                        nt_k += 1
                    cur = prv
                sums += w * np.array(c_vec)
                tot_t += w * val
                tot_w += w
                n_trans_sum += w * nt_k

        if tot_w <= 0:
            return {"total": np.nan, "walk": np.nan, "wait": np.nan, "in_veh": np.nan, "transfer": np.nan, "avg_transfers": np.nan}
        return {
            "total": round(tot_t / tot_w, 2),
            "walk": round(sums[0] / tot_w, 2),
            "wait": round(sums[1] / tot_w, 2),
            "in_veh": round(sums[2] / tot_w, 2),
            "transfer": round(sums[3] / tot_w, 2),
            "avg_transfers": round(n_trans_sum / tot_w, 3),
        }

    def trace_sb_to_ep_transfers(self, G_pt, meta):
        """Empirically identify S0 optimal transfer stop(s) between South Baltimore (126) and Dundalk/East Port (31)."""
        E_off = meta["E_off"]
        Nt = meta["Nt"]
        sb_idx = np.where(self.sb_mask)[0]
        ep_idx = np.where(self.ep_mask)[0]
        # Build inverse rs_to_node -> (rc, d_sign, stop_row)
        node_to_rs = {v: k for k, v in self.rs_to_node.items()}
        hub_weights = {}
        route_pair_weights = {}
        for si in sb_idx:
            wo = max(self.Rider_On[si], 1.0)
            d_arr, pr = dijkstra(G_pt, directed=True, indices=int(si), return_predecessors=True)
            for ej in ep_idx:
                wd = max(self.Rider_Off[ej], 1.0)
                cur = E_off + int(ej)
                if not np.isfinite(d_arr[cur]):
                    continue
                prev_r = None
                path_transfers = []
                while cur != si and cur >= 0:
                    prv = int(pr[cur])
                    if Nt <= prv < E_off and cur < Nt:
                        # alighting for transfer at stop cur
                        r_from = node_to_rs[prv - Nt][0]
                        path_transfers.append((int(cur), r_from, prev_r))
                    elif prv < Nt and Nt <= cur < E_off:
                        prev_r = node_to_rs[cur - Nt][0]
                    cur = prv
                for st_i, r_from, r_to in path_transfers:
                    sid = int(self.bs.at[st_i, "stop_id"])
                    hub_weights[sid] = hub_weights.get(sid, 0.0) + wo * wd
                    if r_to:
                        pair = f"{r_from} -> {r_to}"
                        route_pair_weights[pair] = route_pair_weights.get(pair, 0.0) + wo * wd

        top_hubs = []
        tot_hw = max(sum(hub_weights.values()), 1.0)
        sid_to_row = {int(s): i for i, s in enumerate(self.bs["stop_id"].to_numpy())}
        for sid, w in sorted(hub_weights.items(), key=lambda x: -x[1])[:8]:
            ri = sid_to_row[sid]
            top_hubs.append({
                "stop_id": sid,
                "stop_name": str(self.bs.at[ri, "stop_name"]),
                "X": round(float(self.bs.at[ri, "X"]), 5),
                "Y": round(float(self.bs.at[ri, "Y"]), 5),
                "share_pct": round(100.0 * w / tot_hw, 1),
            })
        top_pairs = [
            {"routes": k, "share_pct": round(100.0 * v / tot_hw, 1)}
            for k, v in sorted(route_pair_weights.items(), key=lambda x: -x[1])[:8]
        ]
        return {"top_transfer_hubs": top_hubs, "top_route_pairs": top_pairs}


# =============================================================================
# MODULE 3: 7-ZONE TRANSIT OD, BRIDGE 2x2 CONTROLLED EXPERIMENT & BFW FEEDBACK
# =============================================================================
def map_city_stops_to_7zones(engine, m1):
    """Explicit box assignments for Z1 (31 East Port) and Z3 (126 SB city); min road dist for Z4-Z8."""
    d_map = m1["d_map"]
    G_und = m1["G_und"]
    rem_zones = ["Z4", "Z5", "Z6", "Z7", "Z8"]
    z_dists = {}
    for z in rem_zones:
        zi = q1.ZONE_NAMES.index(z)
        anchors = [d_map[n] for n in q1.ZONES[zi][2] if n in d_map]
        d = dijkstra(G_und, directed=False, indices=anchors)
        z_dists[z] = d.min(axis=0)

    bs = engine.bs
    stop_zone = np.array([""] * engine.Ns, dtype=object)
    for i in range(engine.Ns):
        if not engine.city_mask[i]:
            continue
        if engine.ep_mask[i]:
            stop_zone[i] = "Z1"
        elif engine.sb_mask[i]:
            stop_zone[i] = "Z3"
        else:
            dn = int(bs.at[i, "nearest_drive_node"])
            di = d_map.get(dn, -1)
            if di < 0:
                stop_zone[i] = "Z4"
            else:
                stop_zone[i] = min(rem_zones, key=lambda z: z_dists[z][di])
    return stop_zone


def zone_transit_time_7x7(T_mat, engine, stop_zone):
    nz = len(INTERNAL_ZONES)
    U = np.zeros((nz, nz), dtype=np.float64)
    z_masks = [stop_zone == z for z in INTERNAL_ZONES]
    for i in range(nz):
        si = np.where(z_masks[i])[0]
        wo = np.maximum(engine.Rider_On[si], 1e-3)
        for j in range(nz):
            sj = np.where(z_masks[j])[0]
            wd = np.maximum(engine.Rider_Off[sj], 1e-3)
            sub = T_mat[np.ix_(si, sj)].astype(np.float64)
            ok = np.isfinite(sub)
            if i == j:
                ok &= (si[:, None] != sj[None, :])
            W = wo[:, None] * wd[None, :] * ok
            if W.sum() > 0:
                sub_safe = np.where(ok, sub, 0.0)
                U[i, j] = float(np.sum(sub_safe * W) / W.sum())
            else:
                U[i, j] = 45.0
    return U


def furness_gravity_7x7(P_vec, A_vec, U_mat, bet_g=0.05, max_iter=200):
    """Doubly-constrained Furness IPF returning 7x7 baseline transit OD (person-trips/h)."""
    F = np.exp(-bet_g * np.maximum(U_mat, 0.5))
    Q = (P_vec[:, None] * A_vec[None, :]) * F
    for _ in range(max_iter):
        rs = Q.sum(axis=1)
        Q *= np.where(rs > 1e-12, P_vec / np.maximum(rs, 1e-12), 0.0)[:, None]
        cs = Q.sum(axis=0)
        Q *= np.where(cs > 1e-12, A_vec / np.maximum(cs, 1e-12), 0.0)[None, :]
        if max(np.max(np.abs(Q.sum(axis=1) - P_vec)), np.max(np.abs(Q.sum(axis=0) - A_vec))) < 1e-6:
            break
    return Q


def apply_b1_road_capacity(net, b1_df, bridge_mode):
    """Mutates a fresh RoadNetwork cap array for B1-a, B1-b (b1b1 or b1b2), and B1-c."""
    cap = net.cap.copy()
    is_bottle = net.is_bottle.copy()
    for r in b1_df.itertuples():
        uv = (int(r.u), int(r.v))
        ei = net.uv_to_eidx.get(uv, -1)
        if ei < 0:
            continue
        ell = float(r.lanes_dir)
        seg = str(r.segment)
        if seg in ("B1-a_south", "B1-c_cbd"):
            if ell >= 2.0:
                cap[ei] = net.cap[ei] * ((ell - 1.0) / ell)
        elif seg == "B1-b_bridge":
            if bridge_mode == "b1b2":
                # Hard lane drop on Q1 override 2200 -> 2200 * 1.5/2.5 = 1320 veh/h
                cap[ei] = net.cap[ei] * ((ell - 1.0) / ell)
            # b1b1 keeps exact Q1 override 2200 veh/h
        elif seg == "B1-b_approach":
            if bridge_mode == "b1b1":
                # South inbound approach 235.6 m queue-jump: 3300 * 2/3 = 2200 veh/h
                cap[ei] = net.cap[ei] * ((ell - 1.0) / ell)
                is_bottle[ei] = True  # track queue delay on approach too
    net.cap = cap
    net.is_bottle = is_bottle


def compute_core_kpis(engine, T_mat, U_b_7, od_b_7, G_pt, meta, sol_ue, net, sol_s0_ue,
                      use_w1=False, use_b1=False, use_b2=False, bridge_mode="none",
                      stop_zone=None, p=None):
    if p is None:
        p = engine.p
    sb_idx = np.where(engine.sb_mask)[0]
    ep_idx = np.where(engine.ep_mask)[0]
    city_idx = np.where(engine.city_mask)[0]
    all_s_idx = np.arange(engine.Ns)
    jhh_t = engine.Ns + engine.anchor_names.index("JHH")
    ummc_t = engine.Ns + engine.anchor_names.index("UMMC")
    cbd_t = engine.Ns + engine.anchor_names.index("CBD")
    wb_t = engine.Ns + engine.anchor_names.index("WEST_BALT")

    wo_sb = np.maximum(engine.Rider_On[sb_idx], 0.0)
    wo_sb_eq = np.where(wo_sb > 0, wo_sb, 1.0)
    wd_ep = np.maximum(engine.Rider_Off[ep_idx], 1.0)
    wd_all = np.maximum(engine.Rider_Off[all_s_idx], 0.0)

    def wmean_sub(origins, dests, dw):
        sub = T_mat[np.ix_(origins, dests)].astype(np.float64)
        ok = np.isfinite(sub)
        w = wo_sb_eq[:, None] * dw[None, :] * ok
        sub_safe = np.where(ok, sub, 0.0)
        return float(np.sum(sub_safe * w) / max(w.sum(), 1e-9))

    t_sb_cbd = wmean_sub(sb_idx, [cbd_t], np.array([1.0]))
    t_sb_jhh = wmean_sub(sb_idx, [jhh_t], np.array([1.0]))
    t_sb_ummc = wmean_sub(sb_idx, [ummc_t], np.array([1.0]))
    t_sb_hosp = 0.5 * (t_sb_jhh + t_sb_ummc)
    t_sb_ep = wmean_sub(sb_idx, ep_idx, wd_ep)
    t_sb_wb = wmean_sub(sb_idx, [wb_t], np.array([1.0]))
    t_sb_all = wmean_sub(sb_idx, all_s_idx, wd_all)

    # Accessibility A_i across 2,649 city stops -> 2,654 destinations weighted by Rider_Off
    bet_a = p["bet_a"]
    T_city = T_mat[np.ix_(city_idx, all_s_idx)].astype(np.float64)
    fin = np.isfinite(T_city)
    exp_t = np.where(fin, np.exp(-bet_a * np.where(fin, T_city, 0.0)), 0.0)
    A_city = exp_t @ wd_all
    O_city = engine.Rider_On[city_idx]
    G_val, lorenz_x, lorenz_y = weighted_gini(A_city, O_city)
    # South Baltimore mean A_i
    sb_in_city = engine.sb_mask[city_idx]
    A_sb_mean = float(np.average(A_city[sb_in_city], weights=np.maximum(O_city[sb_in_city], 1.0)))
    A_city_mean = float(np.average(A_city, weights=np.maximum(O_city, 1.0)))

    # 30-min & 45-min Rider_Off capture share (weighted by Rider_On at origins)
    tot_D = float(wd_all.sum())
    cap30_city = float(np.average((np.where(fin & (T_city <= 30.0), 1.0, 0.0) @ wd_all) / tot_D * 100.0, weights=np.maximum(O_city, 1.0)))
    cap45_city = float(np.average((np.where(fin & (T_city <= 45.0), 1.0, 0.0) @ wd_all) / tot_D * 100.0, weights=np.maximum(O_city, 1.0)))
    cap30_sb = float(np.average((np.where(fin[sb_in_city] & (T_city[sb_in_city] <= 30.0), 1.0, 0.0) @ wd_all) / tot_D * 100.0, weights=np.maximum(O_city[sb_in_city], 1.0)))
    cap45_sb = float(np.average((np.where(fin[sb_in_city] & (T_city[sb_in_city] <= 45.0), 1.0, 0.0) @ wd_all) / tot_D * 100.0, weights=np.maximum(O_city[sb_in_city], 1.0)))

    # Peak-hour system total transit passenger-minutes (using 7x7 transit OD)
    pt_pax_min = float(np.sum(od_b_7 * U_b_7))

    # Road / Hanover Bridge metrics
    han_e0 = net.uv_to_eidx[HAN_BRIDGE_UV[0]]
    han_e1 = net.uv_to_eidx[HAN_BRIDGE_UV[1]]
    appr_e = net.uv_to_eidx[HAN_APPR_SB_UV]
    x_ue = sol_ue["x"]
    t_ue = sol_ue["t"]
    vc = x_ue / net.cap
    dq_all = net.queue_delay_only(x_ue)
    tstt_veh_hr = float(np.dot(x_ue, t_ue) / 60.0)
    han_vc_max = float(max(vc[han_e0], vc[han_e1]))
    han_vc_nb = float(vc[han_e0])   # 49438222 -> 1921377315
    han_vc_sb = float(vc[han_e1])
    han_flow = float(x_ue[han_e0] + x_ue[han_e1])
    han_q_min = float(max(dq_all[han_e0], dq_all[han_e1]))
    appr_vc = float(vc[appr_e])
    appr_q_min = float(dq_all[appr_e])
    city_cong_km = float(net.length_m[net.in_city_core & (~net.is_conn) & (vc > 0.85)].sum() / 1000.0)
    # Upstream South Baltimore V/C check (city edges inside Y < 39.256 & X >= -76.630)
    sb_edges = []
    for e in range(net.M):
        if net.is_conn[e] or not net.in_city_core[e]:
            continue
        ux, uy = net.xy[int(net.u_osm[e])]
        if uy < SB_MAX_LAT and ux >= COR_MIN_LON:
            sb_edges.append(e)
    sb_cong_km = float(net.length_m[sb_edges][vc[sb_edges] > 0.85].sum() / 1000.0) if sb_edges else 0.0
    sb_max_vc = float(np.max(vc[sb_edges])) if sb_edges else 0.0

    # Exact path component decompositions for SB->CBD, SB->Hosp, SB->EP
    dec_cbd = engine.decompose_od_components(G_pt, meta, sb_idx, [cbd_t], wo_sb_eq, [1.0])
    dec_hosp = engine.decompose_od_components(G_pt, meta, sb_idx, [jhh_t, ummc_t], wo_sb_eq, [0.5, 0.5])
    dec_ep = engine.decompose_od_components(G_pt, meta, sb_idx, ep_idx, wo_sb_eq, wd_ep)

    return {
        "t_sb_cbd": round(t_sb_cbd, 2),
        "t_sb_jhh": round(t_sb_jhh, 2),
        "t_sb_ummc": round(t_sb_ummc, 2),
        "t_sb_hosp": round(t_sb_hosp, 2),
        "t_sb_ep": round(t_sb_ep, 2),
        "t_sb_wb": round(t_sb_wb, 2),
        "t_sb_all": round(t_sb_all, 2),
        "A_sb_mean": round(A_sb_mean, 1),
        "A_city_mean": round(A_city_mean, 1),
        "Gini": round(G_val, 4),
        "cap30_city_pct": round(cap30_city, 2),
        "cap45_city_pct": round(cap45_city, 2),
        "cap30_sb_pct": round(cap30_sb, 2),
        "cap45_sb_pct": round(cap45_sb, 2),
        "pt_pax_min": round(pt_pax_min, 1),
        "TSTT_veh_hr": round(tstt_veh_hr, 1),
        "HAN_Flow": round(han_flow, 1),
        "HAN_MaxVC": round(han_vc_max, 3),
        "HAN_NB_VC": round(han_vc_nb, 3),
        "HAN_SB_VC": round(han_vc_sb, 3),
        "HAN_QDelay_Min": round(han_q_min, 3),
        "HAN_Appr_VC": round(appr_vc, 3),
        "HAN_Appr_QDelay_Min": round(appr_q_min, 3),
        "City_Cong_km": round(city_cong_km, 2),
        "SB_Cong_km": round(sb_cong_km, 2),
        "SB_MaxVC": round(sb_max_vc, 3),
        "ue_rel_gap": round(float(sol_ue["rel_gap"]), 6),
        "ue_iters": int(sol_ue["iters"]),
        "stop_unreach_pct": meta["stop_unreach_pct"],
        "tot_wpairs": meta["tot_wpairs"],
        "decomp_cbd": dec_cbd,
        "decomp_hosp": dec_hosp,
        "decomp_ep": dec_ep,
        "_A_city": A_city,
        "_lorenz_x": lorenz_x,
        "_lorenz_y": lorenz_y,
    }


def compute_capital_cost(engine, use_w1=False, use_b1=False, bridge_mode="none", use_b2=False, uc=None):
    if uc is None:
        uc = UNIT_COSTS
    b1_df = engine.b1_df
    c_ded, c_tsp, c_br, c_sh, c_sw, c_b2 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    if use_b1:
        ded_km = float(b1_df[(b1_df["segment"].isin(["B1-a_south", "B1-c_cbd"])) & (b1_df["lanes_dir"] >= 2.0)]["length_m"].sum() / 1000.0)
        tsp_km = float(b1_df[(b1_df["segment"].isin(["B1-a_south", "B1-c_cbd"])) & (b1_df["lanes_dir"] < 2.0)]["length_m"].sum() / 1000.0)
        c_ded = ded_km * uc["ded_lane_per_dir_km"]
        c_tsp = tsp_km * uc["tsp_only_per_dir_km"]
        if bridge_mode == "b1b1":
            # South approach queue-jump + north/bridge TSP
            br_km = float(b1_df[b1_df["segment"] == "B1-b_bridge"]["length_m"].sum() / 1000.0)
            c_br = uc["queue_jump_approach"] + br_km * uc["tsp_only_per_dir_km"]
        elif bridge_mode == "b1b2":
            c_br = uc["bridge_ded_retrofit"]
    if use_w1:
        c_sh = float(engine.w1_shelter_mask.sum()) * uc["shelter_each"]
        c_sw = engine.w1_cl_km * uc["sidewalk_per_cl_km"]
    if use_b2:
        c_b2 = uc["b2_express_startup"]
    tot = c_ded + c_tsp + c_br + c_sh + c_sw + c_b2
    return {
        "total_M": round(tot, 2),
        "ded_lane_M": round(c_ded, 2),
        "tsp_M": round(c_tsp, 2),
        "bridge_M": round(c_br, 2),
        "shelters_M": round(c_sh, 2),
        "sidewalks_M": round(c_sw, 2),
        "b2_express_M": round(c_b2, 2),
    }


def solve_scenario(label, nd_df, ed_df, engine, od_c0, od_b0, U_c0, U_b0, stop_zone,
                   sol_s0_ue, net_s0, use_w1=False, use_b1=False, bridge_mode="none",
                   use_b2=False, coupled=False, p_override=None, pre_ue=None, pre_net=None):
    p = dict(engine.p if p_override is None else p_override)
    # Build road network for this scenario (reuse pre_net/pre_ue when unchanged under dq=0)
    if pre_net is not None and not coupled:
        net = pre_net
    else:
        net = q1.RoadNetwork(nd_df, ed_df, kb_mode="closed")
        if use_b1:
            apply_b1_road_capacity(net, engine.b1_df, bridge_mode)

    if not coupled:
        # Regime A: Zero mode shift (Delta q = 0) — conservative upper bound on car delay
        if pre_ue is not None:
            sol_ue = pre_ue
        elif not use_b1:
            sol_ue = sol_s0_ue
            net = net_s0
        else:
            sol_ue = net.solve_ue(od_c0, tol=1e-4, max_iter=500)
        rho = sol_ue["x"] / net.cap
        G_pt, meta = engine.build_supergraph(
            sol_ue["t"], rho, use_w1=use_w1, use_b1=use_b1, bridge_mode=bridge_mode,
            use_b2=use_b2, night=False, p_override=p
        )
        T_mat = engine.eval_transit_matrix(G_pt, meta)
        U_b = zone_transit_time_7x7(T_mat, engine, stop_zone)
        kpis = compute_core_kpis(engine, T_mat, U_b, od_b0, G_pt, meta, sol_ue, net, sol_s0_ue,
                                 use_w1=use_w1, use_b1=use_b1, use_b2=use_b2,
                                 bridge_mode=bridge_mode, stop_zone=stop_zone, p=p)
        kpis["shifted_pax_hr"] = 0.0
        kpis["shifted_veh_hr"] = 0.0
        kpis["fp_iters"] = 0
        kpis["fp_residual"] = 0.0
        kpis["fp_history"] = []
        cost = compute_capital_cost(engine, use_w1, use_b1, bridge_mode, use_b2)
        kpis["cost"] = cost
        return kpis, sol_ue, net, T_mat, U_b, od_b0

    # Regime B: Damped Fixed-Point Incremental Logit <-> BFW-UE (7 internal zones only)
    omega = p["omega"]
    bet_m = p["bet_m"]
    phi_occ = p["phi_occ"]
    nz = len(INTERNAL_ZONES)
    od_c_int0 = od_c0[np.ix_(INTERNAL_Z_IDX, INTERNAL_Z_IDX)]
    N_pax = phi_occ * od_c_int0 + od_b0
    p_b0 = np.where(N_pax > 1e-9, od_b0 / np.maximum(N_pax, 1e-9), 0.0)

    od_c_cur = od_c0.copy()
    od_b_cur = od_b0.copy()
    t_prev = sol_s0_ue["t"].copy()
    fp_hist = []
    sol_ue = None
    G_pt = meta = T_mat = U_b = None

    for it in range(1, 11):
        sol_ue = net.solve_ue(od_c_cur, tol=1e-4, max_iter=500)
        rho = sol_ue["x"] / net.cap
        t_cur = sol_ue["t"]
        res_t = float(np.max(np.abs(t_cur - t_prev)))

        G_pt, meta = engine.build_supergraph(
            t_cur, rho, use_w1=use_w1, use_b1=use_b1, bridge_mode=bridge_mode,
            use_b2=use_b2, night=False, p_override=p
        )
        T_mat = engine.eval_transit_matrix(G_pt, meta)
        U_b = zone_transit_time_7x7(T_mat, engine, stop_zone)
        U_c = sol_ue["od_time"][np.ix_(INTERNAL_Z_IDX, INTERNAL_Z_IDX)]

        # Incremental Logit on inter-zonal pairs (i != j) with positive demand
        dU_b = U_b - U_b0
        dU_c = U_c - U_c0
        # Utility delta: positive when transit improves relative to car
        e_b = np.exp(np.clip(-bet_m * dU_b, -15.0, 15.0))
        e_c = np.exp(np.clip(-bet_m * dU_c, -15.0, 15.0))
        p_b_hat = (p_b0 * e_b) / np.maximum(p_b0 * e_b + (1.0 - p_b0) * e_c, 1e-12)
        np.fill_diagonal(p_b_hat, np.diag(p_b0))

        od_b_hat = np.where(N_pax > 0, N_pax * p_b_hat, 0.0)
        np.fill_diagonal(od_b_hat, np.diag(od_b0))
        od_c_int_hat = np.maximum(0.0, (N_pax - od_b_hat) / phi_occ)
        np.fill_diagonal(od_c_int_hat, np.diag(od_c_int0))

        od_c_hat = od_c0.copy()
        od_c_hat[np.ix_(INTERNAL_Z_IDX, INTERNAL_Z_IDX)] = od_c_int_hat

        # Damped update
        od_b_next = (1.0 - omega) * od_b_cur + omega * od_b_hat
        od_c_next = (1.0 - omega) * od_c_cur + omega * od_c_hat
        res_q = float(np.max(np.abs(od_b_next - od_b_cur)))

        han_e0 = net.uv_to_eidx[HAN_BRIDGE_UV[0]]
        han_e1 = net.uv_to_eidx[HAN_BRIDGE_UV[1]]
        shift_pax = float(np.sum(od_b_next - od_b0))
        fp_hist.append({
            "iter": it,
            "res_t_inf": round(res_t, 5),
            "res_q_inf": round(res_q, 4),
            "shifted_pax_hr": round(shift_pax, 1),
            "han_max_vc": round(float(max(rho[han_e0], rho[han_e1])), 4),
        })
        print(f"    [{label}] FP it={it}: res_q={res_q:.3f} pax/h, res_t={res_t:.4f} min, shift={shift_pax:+.1f} pax/h, HAN_VC={max(rho[han_e0], rho[han_e1]):.4f}", flush=True)

        t_prev = t_cur.copy()
        od_b_cur = od_b_next
        od_c_cur = od_c_next
        if it >= 2 and (res_q < 0.5 or res_t < 0.01):
            break

    # Final consistent transit eval at converged road state
    kpis = compute_core_kpis(engine, T_mat, U_b, od_b_cur, G_pt, meta, sol_ue, net, sol_s0_ue,
                             use_w1=use_w1, use_b1=use_b1, use_b2=use_b2,
                             bridge_mode=bridge_mode, stop_zone=stop_zone, p=p)
    shift_pax_fin = float(np.sum(od_b_cur - od_b0))
    shift_veh_fin = float(np.sum(od_c0 - od_c_cur))
    kpis["shifted_pax_hr"] = round(shift_pax_fin, 1)
    kpis["shifted_veh_hr"] = round(shift_veh_fin, 1)
    kpis["fp_iters"] = len(fp_hist)
    kpis["fp_residual"] = fp_hist[-1]["res_t_inf"]
    kpis["fp_res_q"] = fp_hist[-1]["res_q_inf"]
    kpis["fp_history"] = fp_hist
    kpis["cost"] = compute_capital_cost(engine, use_w1, use_b1, bridge_mode, use_b2)
    return kpis, sol_ue, net, T_mat, U_b, od_b_cur


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main():
    t_start = time.time()
    print("=" * 72)
    print("2025 ICM Problem D — Question 2 v2.1 Solver (Project I: South Baltimore)")
    print("=" * 72)

    nd_df = pd.read_csv(os.path.join(DATA_DIR, "nodes_drive_clean.csv"), low_memory=False)
    ed_df = pd.read_csv(os.path.join(DATA_DIR, "edges_drive_clean.csv"), low_memory=False)
    nw_df = pd.read_csv(os.path.join(DATA_DIR, "nodes_walk_city_clean.csv"), low_memory=False)
    ew_df = pd.read_csv(os.path.join(DATA_DIR, "edges_walk_city_clean.csv"), low_memory=False)
    bs_df = pd.read_csv(os.path.join(DATA_DIR, "bus_stops_clean.csv"), low_memory=False)
    br_df = pd.read_csv(os.path.join(DATA_DIR, "bus_routes_clean.csv"), low_memory=False)
    od_df = pd.read_csv(os.path.join(Q1_RES, "od_matrix_P1_calibrated.csv"), index_col=0)
    od_c0 = od_df.loc[q1.ZONE_NAMES, q1.ZONE_NAMES].to_numpy(np.float64)

    # Verify Q1 s=1 baseline reproduction
    print("[Gate 0] Reproducing Q1 P1_s1_Collapsed baseline...")
    net_s0 = q1.RoadNetwork(nd_df, ed_df, kb_mode="closed")
    sol_s0 = net_s0.solve_ue(od_c0, tol=1e-4, max_iter=500)
    tstt_s0 = float(np.dot(sol_s0["x"], sol_s0["t"]) / 60.0)
    han0 = net_s0.uv_to_eidx[HAN_BRIDGE_UV[0]]
    han1 = net_s0.uv_to_eidx[HAN_BRIDGE_UV[1]]
    han_vc_s0 = float(max(sol_s0["x"][han0] / net_s0.cap[han0], sol_s0["x"][han1] / net_s0.cap[han1]))
    print(f"  Q1 s=1 check: TSTT={tstt_s0:.1f} veh-hr (ref 36791.9), HAN_MaxVC={han_vc_s0:.3f} (ref 0.743), rel_gap={sol_s0['rel_gap']:.6f}")

    # Module 1: 58-route reconstruction & empirical B1 corridor derivation
    m1 = reconstruct_routes_and_b1(nd_df, ed_df, bs_df, br_df, net_s0)

    # Module 2: Walk-catchment contraction & 3-layer transit engine
    print("[Module 2] Initializing walk-catchment contraction (d_w=2.0 km) & W1 (500 m network)...")
    engine = WalkTransitEngine(nd_df, nw_df, ew_df, bs_df, net_s0, m1, PARAMS)
    engine.set_drive_ff_map(ed_df)
    print(f"  Walk->Q1 stats: {engine.walk_q1_stats}")
    print(f"  W1 upgrades: {int(engine.w1_shelter_mask.sum())} shelters, "
          f"{int(engine.w1_edge_mask.sum())} arterial walk edges ({engine.w1_dir_km:.2f} dir-km / {engine.w1_cl_km:.2f} cl-km)")

    # Map city stops to 7 internal zones
    stop_zone = map_city_stops_to_7zones(engine, m1)
    z_counts = {z: int((stop_zone == z).sum()) for z in INTERNAL_ZONES}
    print(f"  7-internal-zone city stops: {z_counts} (sum={sum(z_counts.values())})")

    # Solve S0 transit baseline
    rho_s0 = sol_s0["x"] / net_s0.cap
    G_pt0, meta0 = engine.build_supergraph(sol_s0["t"], rho_s0, use_w1=False, use_b1=False, use_b2=False)
    T_mat0 = engine.eval_transit_matrix(G_pt0, meta0)
    U_b0 = zone_transit_time_7x7(T_mat0, engine, stop_zone)
    U_c0 = sol_s0["od_time"][np.ix_(INTERNAL_Z_IDX, INTERNAL_Z_IDX)]

    # Trace S0 optimal transfer hubs from South Baltimore (126) to Dundalk / East Port (31)
    tr_diag = engine.trace_sb_to_ep_transfers(G_pt0, meta0)
    print(f"  S0 SB->East Port top transfer hubs: {tr_diag['top_transfer_hubs'][:3]}")
    print(f"  S0 SB->East Port top route pairs:   {tr_diag['top_route_pairs'][:4]}")

    # Build unit-consistent 7x7 transit baseline OD via Doubly-Constrained Furness Gravity
    K_b, eta_tr, phi_occ = PARAMS["K_b"], PARAMS["eta_tr"], PARAMS["phi_occ"]
    P_vec = np.array([engine.Rider_On[stop_zone == z].sum() * K_b / eta_tr for z in INTERNAL_ZONES])
    A_raw = np.array([engine.Rider_Off[stop_zone == z].sum() * K_b / eta_tr for z in INTERNAL_ZONES])
    A_vec = A_raw * (P_vec.sum() / max(A_raw.sum(), 1e-9))
    od_b0 = furness_gravity_7x7(P_vec, A_vec, U_b0, bet_g=0.05)

    od_c_int0 = od_c0[np.ix_(INTERNAL_Z_IDX, INTERNAL_Z_IDX)]
    off_mask = ~np.eye(len(INTERNAL_ZONES), dtype=bool)
    b_inter = float(od_b0[off_mask].sum())
    b_intra = float(np.diag(od_b0).sum())
    c_inter_pax = float((phi_occ * od_c_int0)[off_mask].sum())
    city_share = 100.0 * b_inter / (b_inter + c_inter_pax)
    print(f"  7x7 Transit OD (pax/h): total={od_b0.sum():.1f}, intra={b_intra:.1f}, inter={b_inter:.1f}; "
          f"Car inter (pax/h)={c_inter_pax:.1f}; Implied inter-zonal transit share={city_share:.1f}%")

    # S0 KPIs
    s0_kpis = compute_core_kpis(engine, T_mat0, U_b0, od_b0, G_pt0, meta0, sol_s0, net_s0, sol_s0,
                                stop_zone=stop_zone)
    s0_kpis["shifted_pax_hr"] = 0.0
    s0_kpis["shifted_veh_hr"] = 0.0
    s0_kpis["fp_iters"] = 0
    s0_kpis["fp_residual"] = 0.0
    s0_kpis["fp_history"] = []
    s0_kpis["cost"] = compute_capital_cost(engine)
    print(f"  S0 KPIs: SB->CBD={s0_kpis['t_sb_cbd']} min, SB->Hosp={s0_kpis['t_sb_hosp']} min, "
          f"SB->EP={s0_kpis['t_sb_ep']} min, Gini={s0_kpis['Gini']}, unreach={s0_kpis['stop_unreach_pct']}%")

    # Exact Rule-of-Half Welfare (prevents mode-shift volume distortion on transit pax-min)
    def calc_roh_welfare(U_b_cur, od_b_cur, sol_u_cur, od_c_cur=None):
        if od_c_cur is None:
            # Recover consistent car OD from transit shift on internal 7x7 pairs
            od_c_cur = od_c0.copy()
            od_c_cur[np.ix_(INTERNAL_Z_IDX, INTERNAL_Z_IDX)] = np.maximum(
                0.0, od_c0[np.ix_(INTERNAL_Z_IDX, INTERNAL_Z_IDX)] - (od_b_cur - od_b0) / phi_occ
            )
            np.fill_diagonal(od_c_cur, np.diag(od_c0))
        pt_sav = float(np.sum(0.5 * (od_b0 + od_b_cur) * (U_b0 - U_b_cur)))
        car_add = float(phi_occ * np.sum(0.5 * (od_c0 + od_c_cur) * (sol_u_cur["od_time"] - sol_s0["od_time"])))
        # Note: when dq=0, car_add equals exact (TSTT - TSTT_0)*60*phi_occ!
        if np.max(np.abs(od_c_cur - od_c0)) < 1e-9:
            car_add = (float(np.dot(sol_u_cur["x"], sol_u_cur["t"]) / 60.0) - s0_kpis["TSTT_veh_hr"]) * 60.0 * phi_occ
        return pt_sav, car_add, pt_sav - car_add

    # Module 3: Controlled 2x2 Bridge Policy Experiment (B1-b1 vs B1-b2 x Delta_q=0 vs Fixed-Point)
    print("[Module 3] Running controlled 2x2 Bridge Policy (B1-b1 vs B1-b2 x dq=0 vs Fixed-Point)...")
    br_res = {}
    br_ues = {}
    br_nets = {}
    for bmode in ("b1b1", "b1b2"):
        for cpl in (False, True):
            tag = f"{bmode}_{'FP' if cpl else 'dq0'}"
            k, sol_u, net_u, _, U_b_u, od_b_u = solve_scenario(
                tag, nd_df, ed_df, engine, od_c0, od_b0, U_c0, U_b0, stop_zone,
                sol_s0, net_s0, use_w1=True, use_b1=True, bridge_mode=bmode,
                use_b2=False, coupled=cpl
            )
            pt_saved, car_delta_min, net_saved = calc_roh_welfare(U_b_u, od_b_u, sol_u)
            ce_val = net_saved / max(k["cost"]["total_M"], 0.01)
            k["pt_pax_min_saved"] = round(pt_saved, 1)
            k["car_pax_min_added"] = round(car_delta_min, 1)
            k["net_pax_min_saved"] = round(net_saved, 1)
            k["net_saved_per_M"] = round(ce_val, 1)
            k["pt_saved_per_M"] = round(pt_saved / max(k["cost"]["total_M"], 0.01), 1)
            k["passes_vc105"] = bool(k["HAN_MaxVC"] <= 1.05 and k["HAN_Appr_VC"] <= 1.05)
            br_res[tag] = k
            br_ues[tag] = sol_u
            br_nets[tag] = net_u
            print(f"  {tag:10s}: HAN_VC={k['HAN_MaxVC']:.3f} (Q={k['HAN_QDelay_Min']:.3f}m), "
                  f"Appr_VC={k['HAN_Appr_VC']:.3f}, dTSTT={k['TSTT_veh_hr']-s0_kpis['TSTT_veh_hr']:+.1f} vh, "
                  f"pt_sav={pt_saved:+.0f}, car_add={car_delta_min:+.0f}, net_sav={net_saved:+.0f} pm, CE={ce_val:+.1f}/$M, "
                  f"fp_it={k['fp_iters']}, res_q={k.get('fp_res_q',0):.3f}, res_t={k['fp_residual']:.4f}, shift={k['shifted_pax_hr']:+.1f} pax/h")

    # Pre-declared selection rule: dq=0 hard gate V/C <= 1.05 -> net benefit -> CE
    pass_b1 = br_res["b1b1_dq0"]["passes_vc105"]
    pass_b2 = br_res["b1b2_dq0"]["passes_vc105"]
    if pass_b1 and not pass_b2:
        sel_bridge = "b1b1"
    elif pass_b2 and not pass_b1:
        sel_bridge = "b1b2"
    else:
        sel_bridge = "b1b1" if br_res["b1b1_dq0"]["net_pax_min_saved"] >= br_res["b1b2_dq0"]["net_pax_min_saved"] else "b1b2"
    print(f"  Selected Bridge Policy by pre-declared gate: {sel_bridge} (b1b1 pass={pass_b1}, b1b2 pass={pass_b2})")

    # Module 4: Full Ablation Sequence (S0 - S4) under primary dq=0 & coupled FP
    print("[Module 4] Running S0-S4 ablation (dq=0 primary & Fixed-Point coupled)...")
    scenarios_cfg = [
        ("S0_Baseline", False, False, "none",     False),
        ("S1_W1_Only",  True,  False, "none",     False),
        ("S2_B1_Only",  False, True,  sel_bridge, False),
        ("S3_W1_B1",    True,  True,  sel_bridge, False),
        ("S4_W1_B1_B2", True,  True,  sel_bridge, True),
    ]
    abl_dq0 = {"S0_Baseline": s0_kpis}
    abl_fp = {"S0_Baseline": s0_kpis}
    for sname, uw1, ub1, bm, ub2 in scenarios_cfg[1:]:
        if sname == "S3_W1_B1":
            abl_dq0[sname] = br_res[f"{sel_bridge}_dq0"]
            abl_fp[sname] = br_res[f"{sel_bridge}_FP"]
            continue
        p_ue = br_ues[f"{sel_bridge}_dq0"] if ub1 else sol_s0
        p_net = br_nets[f"{sel_bridge}_dq0"] if ub1 else net_s0
        k_d, su_d, _, _, Ub_d, ob_d = solve_scenario(
            sname + "_dq0", nd_df, ed_df, engine, od_c0, od_b0, U_c0, U_b0, stop_zone,
            sol_s0, net_s0, use_w1=uw1, use_b1=ub1, bridge_mode=bm, use_b2=ub2, coupled=False,
            pre_ue=p_ue, pre_net=p_net
        )
        k_f, su_f, _, _, Ub_f, ob_f = solve_scenario(
            sname + "_FP", nd_df, ed_df, engine, od_c0, od_b0, U_c0, U_b0, stop_zone,
            sol_s0, net_s0, use_w1=uw1, use_b1=ub1, bridge_mode=bm, use_b2=ub2, coupled=True
        )
        for kk, Ubu, obu, suu in ((k_d, Ub_d, ob_d, su_d), (k_f, Ub_f, ob_f, su_f)):
            pt_sv, car_ad, net_sv = calc_roh_welfare(Ubu, obu, suu)
            kk["pt_pax_min_saved"] = round(pt_sv, 1)
            kk["car_pax_min_added"] = round(car_ad, 1)
            kk["net_pax_min_saved"] = round(net_sv, 1)
            kk["pt_saved_per_M"] = round(pt_sv / max(kk["cost"]["total_M"], 0.01), 1)
            kk["net_saved_per_M"] = round(net_sv / max(kk["cost"]["total_M"], 0.01), 1)
        abl_dq0[sname] = k_d
        abl_fp[sname] = k_f
        print(f"  {sname:12s}: dq0 pt_sav={k_d['pt_pax_min_saved']:+.0f}, net={k_d['net_pax_min_saved']:+.0f} pm (CE={k_d['net_saved_per_M']:+.1f}); "
              f"FP it={k_f['fp_iters']}, shift={k_f['shifted_pax_hr']:+.1f}, net={k_f['net_pax_min_saved']:+.0f} pm")

    # Verify walk-catchment reachable stop-pair invariance across S0..S4
    pair_counts = {sn: abl_dq0[sn]["tot_wpairs"] for sn in abl_dq0}
    print(f"  Walk-catchment d_w=2.0 km reachable pairs invariant across S0-S4?: {len(set(pair_counts.values())) == 1} ({pair_counts})")

    # Hypothetical Post-Game Night Stress Test: M&T Bank Stadium -> South Baltimore (126 stops)
    print("  Running hypothetical post-game night stress test (M&T Bank Stadium -> Brooklyn)...")
    stad_t = engine.Ns + engine.anchor_names.index("STADIUM")
    sb_idx = np.where(engine.sb_mask)[0]
    wd_sb = np.maximum(engine.Rider_Off[sb_idx], 1.0)
    night_res = {}
    for sname, uw1, ub1, bm, ub2 in scenarios_cfg:
        # Night uses free-flow-like low road congestion (0.35 * s1 flow -> ~t0)
        x_night = sol_s0["x"] * 0.35
        t_night = net_s0.link_time(x_night)
        rho_night = x_night / net_s0.cap
        Gn, mn = engine.build_supergraph(
            t_night, rho_night, use_w1=uw1, use_b1=ub1, bridge_mode=bm, use_b2=ub2, night=True
        )
        d_st = dijkstra(Gn, directed=True, indices=stad_t)
        E_off = mn["E_off"]
        t_arr = d_st[E_off + sb_idx]
        ok = np.isfinite(t_arr)
        mean_n = float(np.average(t_arr[ok], weights=wd_sb[ok]))
        dec_n = engine.decompose_od_components(Gn, mn, [stad_t], sb_idx, [1.0], wd_sb)
        night_res[sname] = {"mean_min": round(mean_n, 2), "decomp": dec_n}
        print(f"    Night {sname:12s}: {mean_n:.2f} min (walk={dec_n['walk']}, wait={dec_n['wait']}, in_veh={dec_n['in_veh']}, tr={dec_n['transfer']})")

    # Sensitivity Analysis on S3_W1_B1 (6 operational/behavioral factors ±30% + Cost ±30% + d_w in {1.5, 2.0, 3.0 km})
    print("  Running 7-factor ±30% sensitivity + walk cutoff radius {1.5, 2.0, 3.0 km} on S3...")
    base_s3_dq0 = abl_dq0["S3_W1_B1"]
    base_s3_fp = abl_fp["S3_W1_B1"]
    base_gain_cbd = s0_kpis["t_sb_cbd"] - base_s3_dq0["t_sb_cbd"]
    base_gain_ep = s0_kpis["t_sb_ep"] - base_s3_dq0["t_sb_ep"]
    base_ce = base_s3_dq0["net_saved_per_M"]
    base_shift = base_s3_fp["shifted_pax_hr"]

    sens_rows = []
    # Wait: for S1_W1_Only, night stress test etc., also store walk_adj dict keyed by (w1, lam, dw) for baseline rho_s0!
    # For sensitivity, pre-run exact cache for S0 baseline when factor doesn't change S0 (bet_m)
    def eval_s3_factor(factor_name, mult, mod_p, is_fp=False, cost_mult=1.0):
        # Baseline S0 under same preference params for fair savings delta
        if is_fp:
            k0_m = s0_kpis
            U0_m = U_b0
        else:
            G0_m, m0_m = engine.build_supergraph(sol_s0["t"], rho_s0, use_w1=False, use_b1=False, p_override=mod_p)
            T0_m = engine.eval_transit_matrix(G0_m, m0_m)
            U0_m = zone_transit_time_7x7(T0_m, engine, stop_zone)
            k0_m = compute_core_kpis(engine, T0_m, U0_m, od_b0, G0_m, m0_m, sol_s0, net_s0, sol_s0,
                                     stop_zone=stop_zone, p=mod_p)
        k3_m, su3_m, _, _, Ub3_m, ob3_m = solve_scenario(
            f"sens_{factor_name}_{mult}", nd_df, ed_df, engine, od_c0, od_b0, U_c0, U0_m,
            stop_zone, sol_s0, net_s0, use_w1=True, use_b1=True, bridge_mode=sel_bridge,
            use_b2=False, coupled=is_fp, p_override=mod_p,
            pre_ue=br_ues[f"{sel_bridge}_dq0"], pre_net=br_nets[f"{sel_bridge}_dq0"]
        )
        if not is_fp:
            pt_sv = float(np.sum(od_b0 * (U0_m - Ub3_m)))
            car_ad = (k3_m["TSTT_veh_hr"] - k0_m["TSTT_veh_hr"]) * 60.0 * phi_occ
        else:
            pt_sv = float(np.sum(0.5 * (od_b0 + ob3_m) * (U0_m - Ub3_m)))
            od_c_m = od_c0.copy()
            od_c_m[np.ix_(INTERNAL_Z_IDX, INTERNAL_Z_IDX)] = np.maximum(
                0.0, od_c0[np.ix_(INTERNAL_Z_IDX, INTERNAL_Z_IDX)] - (ob3_m - od_b0) / phi_occ
            )
            np.fill_diagonal(od_c_m, np.diag(od_c0))
            car_ad = float(phi_occ * np.sum(0.5 * (od_c0 + od_c_m) * (su3_m["od_time"] - sol_s0["od_time"])))
        net_sv = pt_sv - car_ad
        tot_cost = k3_m["cost"]["total_M"] * cost_mult
        ce_m = net_sv / max(tot_cost, 0.01)
        return {
            "Factor": factor_name,
            "Level": f"{int((mult-1)*100):+d}%",
            "SB_CBD_Saving_Min": round(k0_m["t_sb_cbd"] - k3_m["t_sb_cbd"], 2),
            "SB_EP_Saving_Min": round(k0_m["t_sb_ep"] - k3_m["t_sb_ep"], 2),
            "Net_PaxMin_Saved": round(net_sv, 1),
            "CE_per_M": round(ce_m, 1),
            "Gini_S3": k3_m["Gini"],
            "Unreach_Pct": k3_m["stop_unreach_pct"],
            "Shifted_Pax_Hr": k3_m["shifted_pax_hr"],
        }

    # 6 operational/behavioral factors (use dq=0 except bet_m uses FP)
    factor_specs = [
        ("Walk Stress (lam_s)",       lambda m: dict(PARAMS, lam_s=PARAMS["lam_s"] * m), False, 1.0),
        ("No-Shelter Penalty (th_u)", lambda m: dict(PARAMS, th_u=PARAMS["th_u"] * m),   False, 1.0),
        ("Bunching Factor (th_b)",    lambda m: dict(PARAMS, th_b=PARAMS["th_b"] * m),   False, 1.0),
        ("Headways (H_r)",            lambda m: dict(PARAMS, H_CL=PARAMS["H_CL"]*m, H_EX=PARAMS["H_EX"]*m, H_LL=PARAMS["H_LL"]*m), False, 1.0),
        ("Priority Gain (1-gam)",     lambda m: dict(PARAMS, gam_p=1.0-(1.0-PARAMS["gam_p"])*m, gam_q=1.0-(1.0-PARAMS["gam_q"])*m), False, 1.0),
        ("Logit Sens. (bet_m)",       lambda m: dict(PARAMS, bet_m=PARAMS["bet_m"] * m), True,  1.0),
    ]
    for fname, fn_p, is_fp, _ in factor_specs:
        for mult in (0.7, 1.3):
            sens_rows.append(eval_s3_factor(fname, mult, fn_p(mult), is_fp=is_fp))
    # Capital cost ±30%
    for mult in (0.7, 1.3):
        sens_rows.append({
            "Factor": "Capital Cost ($M)",
            "Level": f"{int((mult-1)*100):+d}%",
            "SB_CBD_Saving_Min": round(base_gain_cbd, 2),
            "SB_EP_Saving_Min": round(base_gain_ep, 2),
            "Net_PaxMin_Saved": base_s3_dq0["net_pax_min_saved"],
            "CE_per_M": round(base_s3_dq0["net_pax_min_saved"] / (base_s3_dq0["cost"]["total_M"] * mult), 1),
            "Gini_S3": base_s3_dq0["Gini"],
            "Unreach_Pct": base_s3_dq0["stop_unreach_pct"],
            "Shifted_Pax_Hr": base_s3_fp["shifted_pax_hr"],
        })

    # 3 physical walk-catchment cutoff radii d_w in {1.5, 2.0, 3.0 km}
    dw_rows = []
    for dw in (1500.0, 2000.0, 3000.0):
        mod_p = dict(PARAMS, d_w=dw)
        G0_d, m0_d = engine.build_supergraph(sol_s0["t"], rho_s0, use_w1=False, use_b1=False, p_override=mod_p)
        T0_d = engine.eval_transit_matrix(G0_d, m0_d)
        U0_d = zone_transit_time_7x7(T0_d, engine, stop_zone)
        k0_d = compute_core_kpis(engine, T0_d, U0_d, od_b0, G0_d, m0_d, sol_s0, net_s0, sol_s0, stop_zone=stop_zone, p=mod_p)
        k3_d, su3_d, _, _, Ub3_d, _ = solve_scenario(
            f"dw_{int(dw)}", nd_df, ed_df, engine, od_c0, od_b0, U_c0, U0_d,
            stop_zone, sol_s0, net_s0, use_w1=True, use_b1=True, bridge_mode=sel_bridge,
            use_b2=False, coupled=False, p_override=mod_p,
            pre_ue=br_ues[f"{sel_bridge}_dq0"], pre_net=br_nets[f"{sel_bridge}_dq0"]
        )
        pt_sv_d = float(np.sum(od_b0 * (U0_d - Ub3_d)))
        car_ad_d = (k3_d["TSTT_veh_hr"] - k0_d["TSTT_veh_hr"]) * 60.0 * phi_occ
        net_sv_d = pt_sv_d - car_ad_d
        dw_rows.append({
            "Factor": f"Walk Cutoff d_w={dw/1000:.1f} km",
            "Level": "radius",
            "SB_CBD_Saving_Min": round(k0_d["t_sb_cbd"] - k3_d["t_sb_cbd"], 2),
            "SB_EP_Saving_Min": round(k0_d["t_sb_ep"] - k3_d["t_sb_ep"], 2),
            "Net_PaxMin_Saved": round(net_sv_d, 1),
            "CE_per_M": round(net_sv_d / max(k3_d["cost"]["total_M"], 0.01), 1),
            "Gini_S3": k3_d["Gini"],
            "Unreach_Pct": k3_d["stop_unreach_pct"],
            "Shifted_Pax_Hr": 0.0,
        })
        print(f"    d_w={dw/1000:.1f} km: unreach={k3_d['stop_unreach_pct']}%, Gini(S0->S3)={k0_d['Gini']}->{k3_d['Gini']}, dCBD={k0_d['t_sb_cbd']-k3_d['t_sb_cbd']:+.2f}m")

    sens_df = pd.DataFrame(sens_rows + dw_rows)
    sens_df.to_csv(os.path.join(RES_DIR, "table4_equity_sensitivity.csv"), index=False)

    # Save Table 1: S0-S4 Corridor Ablation (dq=0 primary + FP columns)
    t1_rows = []
    for sname, _, _, _, _ in scenarios_cfg:
        kd = abl_dq0[sname]
        kf = abl_fp[sname]
        t1_rows.append({
            "Scenario": sname,
            "Cost_M": kd["cost"]["total_M"],
            "SB_CBD_Min": kd["t_sb_cbd"],
            "SB_Hosp_Min": kd["t_sb_hosp"],
            "SB_EP_Min": kd["t_sb_ep"],
            "SB_All_Min": kd["t_sb_all"],
            "Gini": kd["Gini"],
            "Cap30_City_Pct": kd["cap30_city_pct"],
            "Cap45_City_Pct": kd["cap45_city_pct"],
            "Cap30_SB_Pct": kd["cap30_sb_pct"],
            "HAN_VC_dq0": kd["HAN_MaxVC"],
            "dTSTT_dq0_vh": round(kd["TSTT_veh_hr"] - s0_kpis["TSTT_veh_hr"], 1),
            "Net_PaxMin_dq0": kd.get("net_pax_min_saved", 0.0),
            "CE_per_M_dq0": kd.get("net_saved_per_M", 0.0),
            "HAN_VC_FP": kf["HAN_MaxVC"],
            "Shift_Pax_Hr_FP": kf["shifted_pax_hr"],
            "Net_PaxMin_FP": kf.get("net_pax_min_saved", 0.0),
        })
    pd.DataFrame(t1_rows).to_csv(os.path.join(RES_DIR, "table1_corridor_ablation.csv"), index=False)

    # Save Table 2: Controlled 2x2 Bridge Policy Comparison
    t2_rows = []
    for bmode, desc in (("b1b1", "B1-b1: Preserve 2200 + South Approach QJ"),
                        ("b1b2", "B1-b2: Hard Bridge Lane Drop (1320)")):
        for cpl, rname in ((False, "dq0 (Fixed Car OD)"), (True, "Fixed-Point Logit")):
            k = br_res[f"{bmode}_{'FP' if cpl else 'dq0'}"]
            t2_rows.append({
                "Bridge_Policy": desc,
                "Regime": rname,
                "Cost_M": k["cost"]["total_M"],
                "HAN_VC_Max": k["HAN_MaxVC"],
                "HAN_VC_NB": k["HAN_NB_VC"],
                "HAN_VC_SB": k["HAN_SB_VC"],
                "HAN_QDelay_Min": k["HAN_QDelay_Min"],
                "Appr_VC": k["HAN_Appr_VC"],
                "Appr_QDelay_Min": k["HAN_Appr_QDelay_Min"],
                "SB_Cong_km": k["SB_Cong_km"],
                "dTSTT_vh": round(k["TSTT_veh_hr"] - s0_kpis["TSTT_veh_hr"], 1),
                "SB_CBD_Min": k["t_sb_cbd"],
                "PT_PaxMin_Saved": k["pt_pax_min_saved"],
                "Car_PaxMin_Added": k["car_pax_min_added"],
                "Net_PaxMin_Saved": k["net_pax_min_saved"],
                "CE_per_M": k["net_saved_per_M"],
                "Shift_Pax_Hr": k["shifted_pax_hr"],
                "FP_Iters": k["fp_iters"],
                "FP_Res_Min": k["fp_residual"],
                "Pass_Gate_105": k["passes_vc105"],
            })
    pd.DataFrame(t2_rows).to_csv(os.path.join(RES_DIR, "table2_bridge_bfw_feedback.csv"), index=False)

    # Save Table 3: 5 Stakeholder Groups + Hypothetical Post-Game Night Stress Test
    s3d = abl_dq0["S3_W1_B1"]
    s3f = abl_fp["S3_W1_B1"]
    s4d = abl_dq0["S4_W1_B1_B2"]
    t3_rows = [
        {
            "Group": "South Baltimore Transit Riders (126 stops)",
            "S0_Min": s0_kpis["t_sb_all"],
            "S3_dq0_Min": s3d["t_sb_all"],
            "Delta_S3_Min": round(s3d["t_sb_all"] - s0_kpis["t_sb_all"], 2),
            "Delta_S3_Pct": round(100.0 * (s3d["t_sb_all"] - s0_kpis["t_sb_all"]) / s0_kpis["t_sb_all"], 2),
            "S4_Min": s4d["t_sb_all"],
            "Key_Metric": f"Shelter rider cov 28.6% -> 93.0%; Cap30 {s0_kpis['cap30_sb_pct']}% -> {s3d['cap30_sb_pct']}%",
        },
        {
            "Group": "Pedestrians & Unsheltered Stop Users (W1)",
            "S0_Min": s0_kpis["decomp_cbd"]["walk"],
            "S3_dq0_Min": s3d["decomp_cbd"]["walk"],
            "Delta_S3_Min": round(s3d["decomp_cbd"]["walk"] - s0_kpis["decomp_cbd"]["walk"], 2),
            "Delta_S3_Pct": round(100.0 * (s3d["decomp_cbd"]["walk"] - s0_kpis["decomp_cbd"]["walk"]) / max(s0_kpis["decomp_cbd"]["walk"], 0.1), 2),
            "S4_Min": s4d["decomp_cbd"]["walk"],
            "Key_Metric": f"{int(engine.w1_shelter_mask.sum())} shelters + {engine.w1_cl_km:.2f} cl-km arterial sidewalks (500 m net)",
        },
        {
            "Group": "Hospital & Port Essential Workers (SB->Hosp)",
            "S0_Min": s0_kpis["t_sb_hosp"],
            "S3_dq0_Min": s3d["t_sb_hosp"],
            "Delta_S3_Min": round(s3d["t_sb_hosp"] - s0_kpis["t_sb_hosp"], 2),
            "Delta_S3_Pct": round(100.0 * (s3d["t_sb_hosp"] - s0_kpis["t_sb_hosp"]) / s0_kpis["t_sb_hosp"], 2),
            "S4_Min": s4d["t_sb_hosp"],
            "Key_Metric": f"JHH {s0_kpis['t_sb_jhh']}->{s3d['t_sb_jhh']}m; UMMC {s0_kpis['t_sb_ummc']}->{s3d['t_sb_ummc']}m",
        },
        {
            "Group": "Port Commuters (SB->East Port, S4 B2 focus)",
            "S0_Min": s0_kpis["t_sb_ep"],
            "S3_dq0_Min": s3d["t_sb_ep"],
            "Delta_S3_Min": round(s3d["t_sb_ep"] - s0_kpis["t_sb_ep"], 2),
            "Delta_S3_Pct": round(100.0 * (s3d["t_sb_ep"] - s0_kpis["t_sb_ep"]) / s0_kpis["t_sb_ep"], 2),
            "S4_Min": s4d["t_sb_ep"],
            "Key_Metric": f"S4 B2 Express removes transfer: {s0_kpis['t_sb_ep']}->{s4d['t_sb_ep']}m",
        },
        {
            "Group": "Auto Commuters & Freight (Road TSTT/Bridge)",
            "S0_Min": round(s0_kpis["TSTT_veh_hr"], 1),
            "S3_dq0_Min": round(s3d["TSTT_veh_hr"], 1),
            "Delta_S3_Min": round(s3d["TSTT_veh_hr"] - s0_kpis["TSTT_veh_hr"], 1),
            "Delta_S3_Pct": round(100.0 * (s3d["TSTT_veh_hr"] - s0_kpis["TSTT_veh_hr"]) / s0_kpis["TSTT_veh_hr"], 2),
            "S4_Min": round(s4d["TSTT_veh_hr"], 1),
            "Key_Metric": f"veh-hr units! HAN V/C {s0_kpis['HAN_MaxVC']}->{s3d['HAN_MaxVC']} (dq=0) / {s3f['HAN_MaxVC']} (FP)",
        },
        {
            "Group": "Night Stadium Attendees (Hypothetical Stress Test)",
            "S0_Min": night_res["S0_Baseline"]["mean_min"],
            "S3_dq0_Min": night_res["S3_W1_B1"]["mean_min"],
            "Delta_S3_Min": round(night_res["S3_W1_B1"]["mean_min"] - night_res["S0_Baseline"]["mean_min"], 2),
            "Delta_S3_Pct": round(100.0 * (night_res["S3_W1_B1"]["mean_min"] - night_res["S0_Baseline"]["mean_min"]) / night_res["S0_Baseline"]["mean_min"], 2),
            "S4_Min": night_res["S4_W1_B1_B2"]["mean_min"],
            "Key_Metric": "M&T Bank (1074589146) -> Brooklyn; H_CL=30, H_LL=45, th_u=0.80",
        },
    ]
    pd.DataFrame(t3_rows).to_csv(os.path.join(RES_DIR, "table3_stakeholders_night.csv"), index=False)

    # Save citywide 2,649-stop accessibility table for Fig 4 spatial map
    city_idx = np.where(engine.city_mask)[0]
    acc_df = pd.DataFrame({
        "stop_id": engine.bs.loc[city_idx, "stop_id"].to_numpy(),
        "X": engine.bs.loc[city_idx, "X"].to_numpy(),
        "Y": engine.bs.loc[city_idx, "Y"].to_numpy(),
        "Rider_On": engine.Rider_On[city_idx],
        "Rider_Off": engine.Rider_Off[city_idx],
        "Zone": stop_zone[city_idx],
        "Is_SB": engine.sb_mask[city_idx],
        "W1_Shelter": engine.w1_shelter_mask[city_idx],
        "A_S0": np.round(s0_kpis["_A_city"], 2),
        "A_S3": np.round(s3d["_A_city"], 2),
        "A_S4": np.round(s4d["_A_city"], 2),
        "dA_S3_pct": np.round(100.0 * (s3d["_A_city"] - s0_kpis["_A_city"]) / np.maximum(s0_kpis["_A_city"], 1.0), 2),
    })
    acc_df.to_csv(os.path.join(RES_DIR, "lorenz_accessibility_2649.csv"), index=False)

    # Save edge V/C diff around Hanover Bridge & South Baltimore for Fig 3c map
    def extract_edge_vc_diff(tag):
        net_u = br_nets[tag]
        vc_u = br_ues[tag]["x"] / net_u.cap
        vc_0 = sol_s0["x"] / net_s0.cap
        recs = []
        for e in range(net_s0.M):
            if net_s0.is_conn[e] or not net_s0.in_city_core[e]:
                continue
            ux, uy = net_s0.xy[int(net_s0.u_osm[e])]
            vx, vy = net_s0.xy[int(net_s0.v_osm[e])]
            if -76.64 <= 0.5*(ux+vx) <= -76.57 and 39.21 <= 0.5*(uy+vy) <= 39.305:
                recs.append({
                    "u": int(net_s0.u_osm[e]), "v": int(net_s0.v_osm[e]),
                    "ux": ux, "uy": uy, "vx": vx, "vy": vy,
                    "vc_s0": round(float(vc_0[e]), 4),
                    "vc_new": round(float(vc_u[e]), 4),
                    "dvc": round(float(vc_u[e] - vc_0[e]), 4),
                    "cap_s0": float(net_s0.cap[e]),
                    "cap_new": float(net_u.cap[e]),
                })
        return recs

    edge_vc_cmp = {
        "b1b1_dq0": extract_edge_vc_diff("b1b1_dq0"),
        "b1b2_dq0": extract_edge_vc_diff("b1b2_dq0"),
    }
    with open(os.path.join(RES_DIR, "edge_vc_diff_bridge.json"), "w", encoding="utf-8") as f:
        json.dump(edge_vc_cmp, f)

    # Save W1 upgraded edge coords for Fig 1 map
    w1_e_idx = np.where(engine.w1_edge_mask)[0]
    w1_coords = [
        [round(float(engine.nw_lon[engine.wu[i]]), 5), round(float(engine.nw_lat[engine.wu[i]]), 5),
         round(float(engine.nw_lon[engine.wv[i]]), 5), round(float(engine.nw_lat[engine.wv[i]]), 5)]
        for i in w1_e_idx
    ]
    with open(os.path.join(RES_DIR, "w1_walk_edges_coords.json"), "w", encoding="utf-8") as f:
        json.dump(w1_coords, f)

    # Strip internal numpy arrays before JSON dump
    def strip_priv(d):
        return {k: v for k, v in d.items() if not k.startswith("_")}

    master = {
        "meta": {
            "version": "Q2 v2.1",
            "runtime_sec": round(time.time() - t_start, 2),
            "selected_bridge_policy": sel_bridge,
            "dir_tag_stats": m1["dir_stats"],
            "walk_q1_stats": engine.walk_q1_stats,
            "w1_shelters_added": int(engine.w1_shelter_mask.sum()),
            "w1_arterial_walk_edges": int(engine.w1_edge_mask.sum()),
            "w1_dir_km": round(engine.w1_dir_km, 2),
            "w1_cl_km": round(engine.w1_cl_km, 2),
            "sb_city_stops": int(engine.sb_mask.sum()),
            "sb_city_riders": int(engine.Rider_Tot[engine.sb_mask].sum()),
            "sb_base_shelters": int((engine.sb_mask & (~engine.base_noshelter)).sum()),
            "sb_s1_shelters": int((engine.sb_mask & ((~engine.base_noshelter) | engine.w1_shelter_mask)).sum()),
            "ep_box_stops": int(engine.ep_mask.sum()),
            "zone_stop_counts": z_counts,
            "walk_catchment_pairs_invariant": len(set(pair_counts.values())) == 1,
            "walk_catchment_pairs_by_scenario": pair_counts,
            "b2_stops_info": m1["b2_stops_info"],
            "b2_km": m1["b2_km"],
            "stadium_drive_node": STAD_DRV,
            "stadium_skipped_junction": 1929710823,
            "stadium_walk_node": STAD_WALK,
            "jhh_node": JHH_NODE,
            "ummc_node": UMMC_NODE,
            "transit_od_summary": {
                "total_pax_hr": round(float(od_b0.sum()), 1),
                "intra_pax_hr": round(b_intra, 1),
                "inter_pax_hr": round(b_inter, 1),
                "car_inter_pax_hr": round(c_inter_pax, 1),
                "implied_inter_share_pct": round(city_share, 2),
            },
        },
        "params": PARAMS,
        "unit_costs": UNIT_COSTS,
        "s0_sb_ep_transfer_diag": tr_diag,
        "bridge_2x2": {k: strip_priv(v) for k, v in br_res.items()},
        "ablation_dq0": {k: strip_priv(v) for k, v in abl_dq0.items()},
        "ablation_fp": {k: strip_priv(v) for k, v in abl_fp.items()},
        "night_stress_test": night_res,
        "lorenz_curves": {
            sn: {
                "x": [round(float(v), 4) for v in abl_dq0[sn]["_lorenz_x"][::max(1, len(abl_dq0[sn]["_lorenz_x"]) // 120)]] + [1.0],
                "y": [round(float(v), 4) for v in abl_dq0[sn]["_lorenz_y"][::max(1, len(abl_dq0[sn]["_lorenz_y"]) // 120)]] + [1.0],
                "gini": abl_dq0[sn]["Gini"],
            }
            for sn in ("S0_Baseline", "S3_W1_B1", "S4_W1_B1_B2")
        },
        "sensitivity": sens_rows + dw_rows,
    }
    with open(os.path.join(RES_DIR, "q2_master_results.json"), "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)

    print("=" * 72)
    print(f"DONE Q2 v2.1 in {time.time() - t_start:.2f} s! Selected bridge={sel_bridge}")
    print(f"  S0 -> S3 (dq=0): SB->CBD {s0_kpis['t_sb_cbd']}->{s3d['t_sb_cbd']}m, "
          f"SB->Hosp {s0_kpis['t_sb_hosp']}->{s3d['t_sb_hosp']}m, "
          f"SB->EP {s0_kpis['t_sb_ep']}->{s3d['t_sb_ep']}m (S4: {s4d['t_sb_ep']}m)")
    print(f"  Cost S3=${s3d['cost']['total_M']}M, Net Saved={s3d['net_pax_min_saved']:+.0f} pm/hr, CE={s3d['net_saved_per_M']:+.1f} pm/$M")
    print(f"  Gini: S0={s0_kpis['Gini']} -> S3={s3d['Gini']} -> S4={s4d['Gini']}")
    print("=" * 72)


if __name__ == "__main__":
    main()
