# -*- coding: utf-8 -*-
"""
2025 ICM Problem D — Question 3 Complete Coupled Solver (v3.2 Final)
====================================================================
Unbiased Citywide Evaluation Pool (M = 6 Single Projects + P0 Baseline + S_12 Synergy):
  P0   : Status Quo (Q1 s=1 Key Bridge collapsed + symmetric 1,921 WB & SB residential edges)
  C1   : Project I (South Baltimore - Hanover - Downtown Bus Priority + W1 + B2, re-solved on P0)
  C2   : WB-Blvd (US-40 Full Trench Removal & 30 mph Boulevard + 13 At-Grade Signalized Ints + Calming)
  C3   : WB-Partial (Official-style East Trench Partial Infill 783.2m + 4 Ints + TSP + 5 MARC Shelters)
  C4   : EW-BRT (Surface-only East-West BRT 12.96 dir-km + B3 Express + MARC Hub + 50 Shelters)
  C5   : WB-Cap (620m x 82.9m Structural Highway Lid + Tunnel Jet-Fan/NFPA 502 + 3 Lid Ints)
  C6   : WB-Int (Full Boulevard + 4.12 dir-km Center-Running 30 mph Median BRT + 8.85 dir-km Ext
                 + B3 Express + MARC Hub + 100 Shelters + 22.09 cl-km 500m Spine Sidewalks + Calming)
  S_12 : Citywide Orthogonal Cross-Corridor Synergy (C1 + Top West Project) for Mayor's Memo

Includes all Collaborator v3.2 P1 & P2 Upgrades:
  - P1-1: Facility-class base exposure f_fac(e) in HSM-Elvik KSI SRI + intersection conflict penalty
  - P1-2: Fixed 200 m union-corridor spatial grid acoustic energy superposition with ambient floor E_bg
  - P1-3: Spatially symmetric residential subgraph (1,038 WB + 883 SB B1 <=500m = 1,921 edges)
  - P1-4: Leave-C5-Out (M=5, DQ=0.250) decoy-effect robustness test alongside M=6 (DQ=0.200)
  - Exact 2-player Shapley orthogonal split of non-auto welfare into I2 (Bus-only) + I4 (Walk-only)
  - 14 / 13 / 11 nested indicator ablations + 10,000-draw Dirichlet Monte Carlo + s=0 bridge-rebuilt check
"""

import json
import math
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROB_DIR = os.path.dirname(CODE_DIR)
ROOT_DIR = os.path.dirname(PROB_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "cleaned_data")
RES_DIR  = os.path.join(PROB_DIR, "results")
Q1_CODE  = os.path.join(ROOT_DIR, "Problem_1", "code")
Q1_RES   = os.path.join(ROOT_DIR, "Problem_1", "results")
Q2_CODE  = os.path.join(ROOT_DIR, "Problem_2", "code")
os.makedirs(RES_DIR, exist_ok=True)

sys.path.insert(0, Q1_CODE)
sys.path.insert(0, Q2_CODE)
import q1_model_solve as q1
import q2_model_solve as q2

MPH_TO_MPM = q1.MPH_TO_MPM
COS_LAT = q2.COS_LAT

# =============================================================================
# 1. LOCKED TOPOLOGY, CORRIDOR CONSTANTS & V3.2 PARAMETER DICTIONARIES
# =============================================================================
WB_BOX_LON = (-76.680, -76.624)
WB_BOX_LAT = (39.282, 39.310)
WB_RES_LON = (-76.660, -76.620)
WB_RES_LAT = (39.285, 39.303)
WB_SPINE_LON = (-76.656, -76.624)
WB_SPINE_LAT = (39.290, 39.298)

MARC_STOPS = {14107, 14108, 14109, 14110, 14152}
MARC_DRV_NODE = 49519861

# 6 Directed Edges of US-40 "Highway to Nowhere" (Franklin-Mulberry Expressway)
E_HTN_WB_E    = (49408685, 49396087)  # 778.3 m, 50 mph, cap 4000
E_HTN_WB_W    = (49396087, 49502982)  # 1292.4 m, 40 mph, cap 6000
E_HTN_WB_RAMP = (49396094, 49396087)  # 323.9 m, 25 mph, cap 3200
E_HTN_EB_W    = (49519849, 49408709)  # 1309.2 m, 50 mph, cap 5000
E_HTN_EB_E    = (49408709, 49408689)  # 741.1 m, 40 mph, cap 4000
E_HTN_EB_RAMP = (49408709, 49419432)  # 332.2 m, 25 mph, cap 3200

E_HTN_ALL = {
    E_HTN_WB_E, E_HTN_WB_W, E_HTN_WB_RAMP,
    E_HTN_EB_W, E_HTN_EB_E, E_HTN_EB_RAMP,
}
E_HTN_EAST_ONLY = {E_HTN_WB_E, E_HTN_EB_E}
E_HTN_MID_RAMPS = {E_HTN_WB_RAMP, E_HTN_EB_RAMP}

# 7 Verified Severed North-South Stitch Pairs: (code, label, u_N, v_S, is_drive)
STITCH_PAIRS = [
    ("S1", "N Stricker St",                  49448074,   49448080,  True),
    ("S2", "N Carrollton Ave",               49502965,   49519824,  True),
    ("S3", "N Fremont Ave",                  49482351,   49482347,  True),
    ("S4", "W Cherry Blossom / Poppleton",   49396094,   49423815,  True),
    ("S5", "East Portal (PA Ave / N Arch)",  49408685,   49408689,  True),
    ("S6", "N Vincent St Greenway",          2610340418, 49564778,  False),
    ("S7", "N Woodyear St Greenway",         49502968,   992820333, False),
]

# 8 Existing Vehicle Overpass Bridges across the US-40 trench [-76.6490, -76.6250]
EXISTING_BRIDGES = [
    ("B_Monroe",    "N Monroe St",     49502979, 49508533, True),
    ("B_Fulton",    "N Fulton Ave",    49519841, 49502977, True),
    ("B_Mount",     "N Mount St",      49502973, 49519838, False),
    ("B_Gilmor",    "N Gilmor St",     49466164, 49466159, False),
    ("B_Calhoun",   "N Calhoun St",    49502969, 49506449, False),
    ("B_Carey",     "N Carey St",      49502966, 49507103, False),
    ("B_Arlington", "N Arlington Ave", 49500992, 49500987, False),
    ("B_Schroeder", "N Schroeder St",  49499601, 49499596, False),
]

EW_CORRIDOR_ROUTES = {"BL", "NV", "OR", "PK", "PR", "150", "163", "76", "78", "80", "GD", "77"}
B3_STOP_IDS = [14108, 4442, 3223, 14086, 66, 4463, 13797]

Q3_PARAMS = dict(q2.PARAMS)
Q3_PARAMS.update({
    "v_blvd_mph": 30.0,
    "C_blvd_dir": 2200.0,
    "v_stitch_mph": 25.0,
    "C_stitch_dir": 900.0,
    "tau_sig": 0.18,         # min per signalized major intersection on boulevard
    "tau_sig_brt": 0.05,     # residual TSP intersection delay on median BRT (min/int)
    "gam_brt": 0.82,
    "tau_brt": 0.22,
    "H_B3": 10.0,
    "night_H_B3": 25.0,
    "delta_calm": 0.58,      # min/km exact 25 -> 18 mph residential traffic calming
    "v_calm_mph": 18.0,
    "zeta_phased": 0.75,     # active work-zone half-corridor capacity retention
    "kappa_day": 6.5,        # peak-equiv hours/workday (urban all-day work zone)
    "N_wd": 22.0,            # workdays/month
    "r_month": 0.0025,       # 3.0%/yr real social discount rate
    "q1_peak_hr_mo": 89.0,   # Q1 1,068/12 reference factor for audit comparison
    "kappa_h": 8.0,          # heavy-vehicle acoustic equivalence
    "beta_v_noise": 20.0,    # planning-level speed acoustic scaling
    "dL_veg": 2.5,           # dB(A) greenbelt vs retaining-wall reverberation attenuation
    "p_h_hwy": 0.08,
    "p_h_art": 0.04,
    "p_h_blvd": 0.03,
    "E_bg": 30000.0,         # ambient urban acoustic energy floor (veh*m/h at 30 mph)
    "alpha_c": 0.75,
    "gamma_c": 3.50,         # author midpoint interpolation between Elvik v^3 and v^4
    "v_ref_mph": 30.0,
    "f_fac_mw": 0.45,        # P1-1 facility-class KSI base exposure factor (motorway)
    "f_fac_art": 1.00,       # trunk / primary / secondary
    "f_fac_loc": 0.85,       # tertiary / residential
    "CMF_ramp": 1.35,
    "CMF_comp": 0.65,
    "eta_int": 0.25,         # P1-1 intersection conflict weight (sensitivity [0.12, 0.50])
    "CMF_int_base": 1.00,
    "CMF_int_lpi": 0.80,
    "phi_0_psi": 50.0,
    "eta_lit": 0.35,
    "w_ref_night": 15.0,
    "eps_A_dpi": 0.35,
    "eps_g_dpi": 0.25,
    "d_g_dpi": 400.0,
    "lam_shr": 0.20,         # fixed linear correlation shrinkage
    "eps_w_kl": 1e-4,        # strictly positive floor before KL geometric projection
    "theta_obj": 0.50,
    "nu_vikor": 0.50,
    "mc_draws": 10000,
    "seed": 2025,
})

T_CON_MONTHS = {"C1": 14, "C2": 18, "C3": 12, "C4": 10, "C5": 42, "C6": 24, "S_12": 24}
THETA_AFF = {"P0": 0.0, "C1": 0.0, "C2": 0.15, "C3": 0.15, "C4": 0.0, "C5": 0.15, "C6": 0.35, "S_12": 0.35}
S_LAND_HA = {"P0": 0.0, "C1": 0.0, "C2": 16.42, "C3": 6.09, "C4": 0.0, "C5": 5.14, "C6": 14.24, "S_12": 14.24}

UNIT_COSTS_Q3 = dict(q2.UNIT_COSTS)
UNIT_COSTS_Q3.update({
    "trench_fill_blvd_per_cl_km": 18.50,
    "bridge_demolish_atgrade_each": 0.95,
    "ns_atgrade_stitch_each": 1.20,
    "ns_greenway_stitch_each": 0.35,
    "ew_brt_median_per_dir_km": 2.40,
    "marc_hub_upgrade": 3.50,
    "b3_express_startup": 4.50,
    "traffic_calming_per_cl_km": 0.22,
    "deck_cap_struct_per_sqm": 0.0032,
    "deck_tunnel_mep_lumpsum": 14.50,
})


def haversine_m(p1, p2):
    lo1, la1 = p1
    lo2, la2 = p2
    R = 6371000.0
    a = (math.sin(math.radians(la2 - la1) / 2.0) ** 2
         + math.cos(math.radians(la1)) * math.cos(math.radians(la2))
         * math.sin(math.radians(lo2 - lo1) / 2.0) ** 2)
    return 2.0 * R * math.asin(math.sqrt(a))


def y_trench_centerline(lon_arr):
    x = np.asarray(lon_arr, dtype=np.float64)
    return 39.2933 + (39.2942 - 39.2933) * (x - (-76.6490)) / (-76.6251 - (-76.6490))


# =============================================================================
# 2. SYMMETRIC ROAD NETWORK BUILDER & GRAPH SURGERY ENGINE
# =============================================================================
def prepare_corridor_metadata(nd_df, ed_df, nw_df, ew_df, bs_df, br_df):
    """Derives symmetric WB+SB residential subgraph, EW BRT corridor edges, and audit records."""
    dxy = {int(r.osmid): (float(r.x), float(r.y)) for r in nd_df.itertuples()}
    wxy = {int(r.osmid): (float(r.x), float(r.y)) for r in nw_df.itertuples()}

    # Build Q1 s=1 reference network purely to run Q2's exact 58-route reconstruction
    net_q1_ref = q1.RoadNetwork(nd_df, ed_df, kb_mode="closed")
    m1 = q2.reconstruct_routes_and_b1(nd_df, ed_df, bs_df, br_df, net_q1_ref)
    b1_df = m1["b1_df"]

    ed_work = ed_df.copy()
    ed_work["u_int"] = ed_work["u"].astype(np.int64)
    ed_work["v_int"] = ed_work["v"].astype(np.int64)
    ed_work["mx"] = 0.5 * (ed_work["u_int"].map(lambda n: dxy[n][0]) + ed_work["v_int"].map(lambda n: dxy[n][0]))
    ed_work["my"] = 0.5 * (ed_work["u_int"].map(lambda n: dxy[n][1]) + ed_work["v_int"].map(lambda n: dxy[n][1]))

    is_res_open = (~ed_work["is_closed_access"]) & (ed_work["highway_clean"] == "residential")
    wb_res_mask = (
        is_res_open
        & ed_work["mx"].between(WB_RES_LON[0], WB_RES_LON[1])
        & ed_work["my"].between(WB_RES_LAT[0], WB_RES_LAT[1])
    )

    b1_mids = np.array([
        [0.5 * (dxy[int(r.u)][0] + dxy[int(r.v)][0]), 0.5 * (dxy[int(r.u)][1] + dxy[int(r.v)][1])]
        for r in b1_df.itertuples() if int(r.u) in dxy and int(r.v) in dxy
    ])
    tree_b1 = cKDTree(q2.to_local_xy(b1_mids[:, 0], b1_mids[:, 1]))
    d_b1, _ = tree_b1.query(q2.to_local_xy(ed_work["mx"].to_numpy(), ed_work["my"].to_numpy()))
    sb_res_mask = is_res_open & (d_b1 <= 500.0) & (~wb_res_mask)

    ed_work["is_wb_res"] = wb_res_mask
    ed_work["is_sb_res"] = sb_res_mask
    ed_work["is_corridor_res"] = wb_res_mask | sb_res_mask

    # Identify W Franklin (WB) & W Mulberry (EB) rim edges across trench span [-76.6495, -76.6248]
    rim_full_uv = set()
    rim_east_uv = set()
    for r in ed_work.itertuples():
        if r.name_clean in ("West Franklin Street", "West Mulberry Street"):
            if -76.6498 <= r.mx <= -76.6248 and 39.2925 <= r.my <= 39.2952:
                uv = (int(r.u_int), int(r.v_int))
                rim_full_uv.add(uv)
                if r.mx >= -76.6342:
                    rim_east_uv.add(uv)

    # Identify WB traffic calming residential edges (<= 400 m of trench centerline)
    calm_uv = set()
    calm_pairs = {}
    for r in ed_work[wb_res_mask].itertuples():
        if -76.6495 <= r.mx <= -76.6248:
            if abs(r.my - float(y_trench_centerline(r.mx))) * 111019.0 <= 400.0:
                uv = (int(r.u_int), int(r.v_int))
                calm_uv.add(uv)
                pk = tuple(sorted(uv))
                calm_pairs.setdefault(pk, []).append(float(r.length))
    calm_cl_km = sum(np.mean(v) for v in calm_pairs.values()) / 1000.0

    # Build P0 surface drive graph (excluding motorway/motorway_link) to extract exact EW BRT paths
    keep_hw = {
        "motorway", "motorway_link", "trunk", "trunk_link",
        "primary", "primary_link", "secondary", "secondary_link",
        "tertiary", "tertiary_link"
    }
    p0_surf_df = ed_work[
        (~ed_work["is_closed_access"])
        & (ed_work["highway_clean"].isin(keep_hw) | ed_work["is_corridor_res"])
        & (~ed_work["highway_clean"].isin(["motorway", "motorway_link"]))
    ].copy()

    s_nodes = sorted(set(p0_surf_df["u_int"]) | set(p0_surf_df["v_int"]))
    sn2i = {n: i for i, n in enumerate(s_nodes)}
    best_surf = {}
    for r in p0_surf_df.itertuples():
        k = (sn2i[int(r.u_int)], sn2i[int(r.v_int)])
        if k not in best_surf or float(r.length) < best_surf[k][0]:
            best_surf[k] = (float(r.length), float(r.lanes_dir), int(r.u_int), int(r.v_int))
    Gs_dir = csr_matrix(
        ([v[0] for v in best_surf.values()], ([k[0] for k in best_surf], [k[1] for k in best_surf])),
        shape=(len(s_nodes), len(s_nodes))
    )

    def trace_segment_edges(src_osm, dst_osm):
        dist, pred = dijkstra(Gs_dir, directed=True, indices=sn2i[src_osm], return_predecessors=True)
        cur = sn2i[dst_osm]
        edges_out = []
        L_ge2, L_lt2 = 0.0, 0.0
        while cur != sn2i[src_osm] and cur >= 0:
            prv = int(pred[cur])
            L, ln, uo, vo = best_surf[(prv, cur)]
            edges_out.append((uo, vo, L, ln))
            if ln >= 2.0 - 1e-6:
                L_ge2 += L
            else:
                L_lt2 += L
            cur = prv
        edges_out.reverse()
        return edges_out, (L_ge2 + L_lt2) / 1000.0, L_ge2 / 1000.0, L_lt2 / 1000.0

    seg_w_eb, lw_eb, lw2_eb, lw1_eb = trace_segment_edges(MARC_DRV_NODE, 49519849)
    seg_w_wb, lw_wb, lw2_wb, lw1_wb = trace_segment_edges(49502982, MARC_DRV_NODE)
    seg_m_eb, lm_eb, lm2_eb, lm1_eb = trace_segment_edges(49519849, 49408689)
    seg_m_wb, lm_wb, lm2_wb, lm1_wb = trace_segment_edges(49408685, 49502982)
    seg_e1_eb, le1_eb, le12_eb, le11_eb = trace_segment_edges(49408689, q2.CBD_DRV)
    seg_e1_wb, le1_wb, le12_wb, le11_wb = trace_segment_edges(q2.CBD_DRV, 49408685)
    seg_e2_eb, le2_eb, le22_eb, le21_eb = trace_segment_edges(q2.CBD_DRV, q2.JHH_NODE)
    seg_e2_wb, le2_wb, le22_wb, le21_wb = trace_segment_edges(q2.JHH_NODE, q2.CBD_DRV)

    ext_edges = seg_w_eb + seg_w_wb + seg_e1_eb + seg_e1_wb + seg_e2_eb + seg_e2_wb
    rim_brt_edges = seg_m_eb + seg_m_wb

    ew_ext_ded = {(u, v): ln for (u, v, _, ln) in ext_edges if ln >= 2.0 - 1e-6}
    ew_ext_tsp = {(u, v) for (u, v, _, ln) in ext_edges if ln < 2.0 - 1e-6}
    ew_rim_ded = {(u, v): ln for (u, v, _, ln) in rim_brt_edges if ln >= 2.0 - 1e-6}
    ew_rim_tsp = {(u, v) for (u, v, _, ln) in rim_brt_edges if ln < 2.0 - 1e-6}

    # Build B3 East-West Express hop templates between the 7 verified stops
    sid_to_row = {int(s): idx for idx, s in enumerate(bs_df["stop_id"].to_numpy())}
    b3_rows = [sid_to_row[s] for s in B3_STOP_IDS]
    b3_dnodes = [int(bs_df.at[r, "nearest_drive_node"]) for r in b3_rows]
    b3_hops = {0: [], 1: []}
    for d_sign, seq_idx in ((0, range(len(b3_rows) - 1)), (1, range(len(b3_rows) - 1, 0, -1))):
        idx_list = list(seq_idx)
        for pos in range(len(b3_rows) - 1):
            ia = pos if d_sign == 0 else len(b3_rows) - 1 - pos
            ib = ia + 1 if d_sign == 0 else ia - 1
            sa_row, sb_row = b3_rows[ia], b3_rows[ib]
            na, nb = b3_dnodes[ia], b3_dnodes[ib]
            e_list, l_km, _, _ = trace_segment_edges(na, nb)
            uvs = [(u, v) for (u, v, _, _) in e_list]
            ff_m = (l_km * 1000.0) / (30.0 * MPH_TO_MPM)
            b3_hops[d_sign].append({
                "sa": sa_row, "sb": sb_row, "edges_uv": uvs,
                "len_m": l_km * 1000.0, "ff_min": ff_m
            })

    # Fixed 200 m x 200 m Union-Corridor Acoustic Grid (P1-2: South B1/W1 U West WB_FULL U East E1-E2)
    corridor_pts = []
    for (u, v) in (set(ew_ext_ded) | ew_ext_tsp | set(ew_rim_ded) | ew_rim_tsp | rim_full_uv | E_HTN_ALL):
        if u in dxy and v in dxy:
            corridor_pts.append([0.5 * (dxy[u][0] + dxy[v][0]), 0.5 * (dxy[u][1] + dxy[v][1])])
    for r in b1_df.itertuples():
        u, v = int(r.u), int(r.v)
        if u in dxy and v in dxy:
            corridor_pts.append([0.5 * (dxy[u][0] + dxy[v][0]), 0.5 * (dxy[u][1] + dxy[v][1])])
    corridor_xy = q2.to_local_xy(np.array(corridor_pts)[:, 0], np.array(corridor_pts)[:, 1])
    corr_tree = cKDTree(corridor_xy)

    return {
        "dxy": dxy,
        "wxy": wxy,
        "m1": m1,
        "b1_df": b1_df,
        "ed_work": ed_work,
        "Gs_dir": Gs_dir,
        "sn2i": sn2i,
        "rim_full_uv": rim_full_uv,
        "rim_east_uv": rim_east_uv,
        "calm_uv": calm_uv,
        "calm_cl_km": round(calm_cl_km, 2),
        "ew_ext_ded": ew_ext_ded,
        "ew_ext_tsp": ew_ext_tsp,
        "ew_rim_ded": ew_rim_ded,
        "ew_rim_tsp": ew_rim_tsp,
        "b3_hops": b3_hops,
        "corr_tree": corr_tree,
        "brt_seg_stats": {
            "Seg_W": (round(lw_eb, 3), round(lw_wb, 3), round(lw2_eb + lw2_wb, 2), round(lw1_eb + lw1_wb, 2)),
            "Seg_M_rim": (round(lm_eb, 3), round(lm_wb, 3), round(lm2_eb + lm2_wb, 2), round(lm1_eb + lm1_wb, 2)),
            "Seg_E1": (round(le1_eb, 3), round(le1_wb, 3), round(le12_eb + le12_wb, 2), round(le11_eb + le11_wb, 2)),
            "Seg_E2": (round(le2_eb, 3), round(le2_wb, 3), round(le22_eb + le22_wb, 2), round(le21_eb + le21_wb, 2)),
        },
    }


class Q3RoadNetwork(q1.RoadNetwork):
    """Extends Q1 v5.2 RoadNetwork with symmetric WB+SB residential subgraphs & Q3 graph surgery."""
    def __init__(self, nd_df, meta, scenario="P0", kb_mode="closed",
                 enable_calming=True, con_mode=None, p=None):
        self.p = Q3_PARAMS if p is None else p
        self.kb_mode = kb_mode
        self.scenario = scenario
        ed_work = meta["ed_work"]
        dxy = meta["dxy"]

        keep_hw = {
            "motorway", "motorway_link", "trunk", "trunk_link",
            "primary", "primary_link", "secondary", "secondary_link",
            "tertiary", "tertiary_link"
        }
        ed_sub = ed_work[ed_work["highway_clean"].isin(keep_hw) | ed_work["is_corridor_res"]].copy()

        # Determine which HTN edges are removed (respecting sequential phased construction P2-3!)
        remove_htn = set()
        if con_mode == "phased_west" and scenario in ("C2", "C6", "S_12"):
            remove_htn = {E_HTN_WB_W, E_HTN_EB_W}
        elif scenario in ("C2", "C6", "S_12"):
            remove_htn = set(E_HTN_ALL)
        elif scenario == "C3":
            remove_htn = set(E_HTN_EAST_ONLY)

        rows = []
        # Extended record tuple:
        # (u, v, L, t0_min, cap, is_bottle, b_tag, in_city, hw, name, ref, is_conn,
        #  v_mph, lanes_dir, is_wb_res, is_sb_res, is_green_blvd, is_stitch)
        for r in ed_sub.itertuples():
            uv = (int(r.u_int), int(r.v_int))
            if r.is_closed_access:
                if kb_mode == "closed" or uv not in q1.E_KB_NORTH:
                    continue
            if uv in remove_htn:
                continue

            cap = float(r.est_capacity_veh_hr)
            L = float(r.length)
            v_mph = float(r.maxspeed_mph) if pd.notna(r.maxspeed_mph) and float(r.maxspeed_mph) > 0 else 25.0
            t0_min = float(r.free_flow_time_sec) / 60.0
            ln_dir = float(r.lanes_dir) if pd.notna(r.lanes_dir) and float(r.lanes_dir) > 0 else 1.0
            is_bottle = False
            b_tag = ""
            hw = str(r.highway_clean)
            is_green = False

            if uv in q1.BOTTLE_CAP_OVERRIDES:
                b_tag, cap_std, _ = q1.BOTTLE_CAP_OVERRIDES[uv]
                cap = cap_std
                is_bottle = True

            # P2-2 Safeguard: C3 (or phased_west temporary east-half operation) mid-trench portal transition
            if ((scenario == "C3" and con_mode is None)
                    or (con_mode == "phased_west" and scenario in ("C2", "C6", "S_12"))) and uv in E_HTN_MID_RAMPS:
                cap = 3600.0 if con_mode == "phased_west" else 4000.0
                v_mph = 35.0
                t0_min = L / (35.0 * MPH_TO_MPM)

            # During phased_east, newly completed western boulevard (< -76.6342) is already open at 2,200 veh/h!
            if con_mode == "phased_east" and scenario in ("C2", "C6", "S_12") and (uv in meta["rim_full_uv"]) and (uv not in meta["rim_east_uv"]):
                cap = self.p["C_blvd_dir"]
                v_mph = self.p["v_blvd_mph"]
                ln_dir = 2.0
                t0_min = L / (v_mph * MPH_TO_MPM) + (7.0 * self.p["tau_sig"]) * (L / 1277.3)

            # P2-2 Safeguard: Boulevard conversion overrides ALL rim edges (incl. 150m 1-lane stubs!)
            if con_mode is None:
                if scenario in ("C2", "C6", "S_12") and uv in meta["rim_full_uv"]:
                    cap = self.p["C_blvd_dir"]
                    v_mph = self.p["v_blvd_mph"]
                    ln_dir = 2.0
                    # Distribute 13 signalized cross-street progression delays proportionally along 2.06 km rim
                    sig_add = (13.0 * self.p["tau_sig"]) * (L / 2060.5)
                    t0_min = L / (v_mph * MPH_TO_MPM) + sig_add
                    is_green = True
                elif scenario == "C3" and uv in meta["rim_east_uv"]:
                    cap = self.p["C_blvd_dir"]
                    v_mph = self.p["v_blvd_mph"]
                    ln_dir = 2.0
                    sig_add = (4.0 * self.p["tau_sig"]) * (L / 783.2)
                    t0_min = L / (v_mph * MPH_TO_MPM) + sig_add
                    is_green = True
                elif scenario == "C5" and uv in meta["rim_east_uv"]:
                    # P2-2 Safeguard: C5 lid adds signal delay ONLY on surface rim at S2-S4, NEVER bottom motorway!
                    sig_add = (3.0 * self.p["tau_sig"]) * (L / 783.2)
                    t0_min = t0_min + sig_add

                # Residential traffic calming (25 -> 18 mph, +0.58 min/km)
                if enable_calming and scenario in ("C2", "C6", "S_12") and uv in meta["calm_uv"]:
                    t0_min = t0_min + self.p["delta_calm"] * (L / 1000.0)
                    v_mph = min(v_mph, self.p["v_calm_mph"])

            rows.append([
                uv[0], uv[1], L, t0_min, cap, is_bottle, b_tag, bool(r.in_city_core),
                hw, str(r.name_clean) if pd.notna(r.name_clean) else "",
                str(r.ref_clean) if pd.notna(r.ref_clean) else "", False,
                v_mph, ln_dir, bool(r.is_wb_res), bool(r.is_sb_res), is_green, False
            ])

        # Inject newly stitched N-S at-grade cross-streets (post-construction, or completed west half in phased_east)
        if con_mode is None or (con_mode == "phased_east" and scenario in ("C2", "C6", "S_12")):
            active_stitches = set()
            if con_mode == "phased_east":
                active_stitches = {"S1", "S2"}
            elif scenario in ("C2", "C6", "S_12"):
                active_stitches = {"S1", "S2", "S3", "S4", "S5"}
            elif scenario == "C3":
                active_stitches = {"S3", "S4", "S5"}
            elif scenario == "C5":
                active_stitches = {"S2", "S3", "S4"}
            for scode, slbl, u_n, v_s, is_drv in STITCH_PAIRS:
                if is_drv and scode in active_stitches:
                    L_st = haversine_m(dxy[u_n], dxy[v_s])
                    t0_st = L_st / (self.p["v_stitch_mph"] * MPH_TO_MPM) + 0.5 * self.p["tau_sig"]
                    for a, b in ((u_n, v_s), (v_s, u_n)):
                        rows.append([
                            a, b, L_st, t0_st, self.p["C_stitch_dir"], False, "", True,
                            "tertiary", slbl + " (Stitch)", "", False,
                            self.p["v_stitch_mph"], 1.0, False, False, True, True
                        ])

        # Standard Q1 regional boundary stitches, virtual ring & Key Bridge
        for u, v, L, spd, lanes, cap, lbl in q1.CITY_COUNTY_STITCHES:
            rows.append([u, v, L, L / (spd * MPH_TO_MPM), cap, False, "", False,
                         "motorway", lbl, lbl.split("_")[0], False, spd, lanes, False, False, False, False])

        if kb_mode != "closed":
            kb_cap = 6000.0 if kb_mode == "rebuild_6lane" else 4000.0
            for u, v in [(11763173297, q1.V_HP_ID), (q1.V_HP_ID, 11763173296)]:
                rows.append([u, v, 1600.0, 1600.0 / q1.V55_MPM, kb_cap, True, "KB", False,
                             "motorway", "Key Bridge Span", "I 695", False, 55.0, 2.0, False, False, False, False])

        for u, v in [(q1.V_HP_ID, q1.V_I97_ID), (q1.V_I97_ID, q1.V_HP_ID)]:
            rows.append([u, v, 9690.0, 9690.0 / q1.V55_MPM, 4000.0, False, "", False,
                         "motorway", "I-695 South East", "I 695", False, 55.0, 2.0, False, False, False, False])
        rows.append([37384740, q1.V_I97_ID, 5040.0, 5040.0 / q1.V55_MPM, 6000.0, False, "", False,
                     "motorway", "I-695 SW SB", "I 695", False, 55.0, 3.0, False, False, False, False])
        rows.append([q1.V_I97_ID, 1930984860, 5290.0, 5290.0 / q1.V55_MPM, 6000.0, False, "", False,
                     "motorway", "I-695 SW NB", "I 695", False, 55.0, 3.0, False, False, False, False])
        for u, v in [(q1.V_HP_ID, 49506791), (49506791, q1.V_HP_ID)]:
            rows.append([u, v, 5100.0, 5100.0 / q1.V35_MPM, 900.0, False, "", False,
                         "secondary", "MD 173 Virtual", "MD 173", False, 35.0, 1.0, False, False, False, False])

        self.origin_ids = [-100 - i for i in range(len(q1.ZONES))]
        self.dest_ids = [-200 - i for i in range(len(q1.ZONES))]
        for i, (zcode, _, out_nodes, in_nodes, _) in enumerate(q1.ZONES):
            oid, did = self.origin_ids[i], self.dest_ids[i]
            for n in out_nodes:
                rows.append([oid, n, 1.0, 0.001, 1e8, False, "", False, "centroid", f"orig_{zcode}", "", True, 30.0, 1.0, False, False, False, False])
            for n in in_nodes:
                rows.append([n, did, 1.0, 0.001, 1e8, False, "", False, "centroid", f"dest_{zcode}", "", True, 30.0, 1.0, False, False, False, False])

        dedup = {}
        for rec in rows:
            uv = (rec[0], rec[1])
            if uv not in dedup:
                dedup[uv] = rec
            else:
                dedup[uv][4] += rec[4]
                if rec[3] < dedup[uv][3]:
                    dedup[uv][2] = rec[2]
                    dedup[uv][3] = rec[3]
                    dedup[uv][12] = rec[12]
                dedup[uv][5] = dedup[uv][5] or rec[5]
                dedup[uv][14] = dedup[uv][14] or rec[14]
                dedup[uv][15] = dedup[uv][15] or rec[15]
                dedup[uv][16] = dedup[uv][16] or rec[16]

        final_rows = list(dedup.values())
        node_set = {r[0] for r in final_rows} | {r[1] for r in final_rows}
        self.nodes = sorted(node_set)
        self.node_to_idx = {n: i for i, n in enumerate(self.nodes)}
        self.N = len(self.nodes)
        self.M = len(final_rows)

        self.xy = dict(dxy)
        self.xy[q1.V_HP_ID] = q1.V_HP_XY
        self.xy[q1.V_I97_ID] = q1.V_I97_XY
        for i, z in enumerate(q1.ZONES):
            self.xy[self.origin_ids[i]] = z[4]
            self.xy[self.dest_ids[i]] = z[4]

        self.u_osm = np.array([r[0] for r in final_rows], dtype=np.int64)
        self.v_osm = np.array([r[1] for r in final_rows], dtype=np.int64)
        self.u_idx = np.array([self.node_to_idx[r[0]] for r in final_rows], dtype=np.int32)
        self.v_idx = np.array([self.node_to_idx[r[1]] for r in final_rows], dtype=np.int32)
        self.length_m = np.array([r[2] for r in final_rows], dtype=np.float64)
        self.t0_min = np.array([r[3] for r in final_rows], dtype=np.float64)
        self.cap = np.array([r[4] for r in final_rows], dtype=np.float64)
        self.is_bottle = np.array([r[5] for r in final_rows], dtype=bool)
        self.b_tag = np.array([r[6] for r in final_rows], dtype=object)
        self.in_city_core = np.array([r[7] for r in final_rows], dtype=bool)
        self.highway = np.array([r[8] for r in final_rows], dtype=object)
        self.name = np.array([r[9] for r in final_rows], dtype=object)
        self.ref = np.array([r[10] for r in final_rows], dtype=object)
        self.is_conn = np.array([r[11] for r in final_rows], dtype=bool)
        self.v_mph = np.array([r[12] for r in final_rows], dtype=np.float64)
        self.lanes_dir = np.array([r[13] for r in final_rows], dtype=np.float64)
        self.is_wb_res = np.array([r[14] for r in final_rows], dtype=bool)
        self.is_sb_res = np.array([r[15] for r in final_rows], dtype=bool)
        self.is_res_all = self.is_wb_res | self.is_sb_res
        self.is_green_blvd = np.array([r[16] for r in final_rows], dtype=bool)
        self.is_stitch = np.array([r[17] for r in final_rows], dtype=bool)

        self.uv_to_eidx = {(int(self.u_osm[e]), int(self.v_osm[e])): e for e in range(self.M)}
        self.origin_idx = np.array([self.node_to_idx[o] for o in self.origin_ids], dtype=np.int32)
        self.dest_idx = np.array([self.node_to_idx[d] for d in self.dest_ids], dtype=np.int32)

        tmp = csr_matrix((np.arange(1, self.M + 1, dtype=np.int32), (self.u_idx, self.v_idx)), shape=(self.N, self.N))
        self._csr_indptr = tmp.indptr
        self._csr_indices = tmp.indices
        self._csr_eorder = tmp.data - 1

        # Operational dedicated bus-lane road capacity reductions
        if con_mode is None:
            if scenario in ("C1", "S_12"):
                q2.apply_b1_road_capacity(self, meta["b1_df"], "b1b1")
            if scenario in ("C4", "C6", "S_12"):
                for uv, ell in meta["ew_ext_ded"].items():
                    ei = self.uv_to_eidx.get(uv, -1)
                    if ei >= 0 and ell >= 2.0:
                        self.cap[ei] = self.cap[ei] * ((ell - 1.0) / ell)
            if scenario == "C4":
                for uv, ell in meta["ew_rim_ded"].items():
                    ei = self.uv_to_eidx.get(uv, -1)
                    if ei >= 0 and ell >= 2.0:
                        self.cap[ei] = self.cap[ei] * ((ell - 1.0) / ell)

        # Construction-phase capacity adjustments (3c: C-Full vs Staged C-Phased P2-3)
        if con_mode is not None:
            self._apply_construction_workzone(meta, scenario, con_mode)

    def _apply_construction_workzone(self, meta, scenario, con_mode):
        zeta = self.p["zeta_phased"]
        if scenario in ("C2", "C5", "C6", "S_12"):
            # Rim roadways narrowed during excavation/fill/cap construction
            for uv in meta["rim_full_uv"]:
                ei = self.uv_to_eidx.get(uv, -1)
                if ei < 0:
                    continue
                mx = 0.5 * (self.xy[uv[0]][0] + self.xy[uv[1]][0])
                if con_mode == "full":
                    if scenario == "C5":
                        # Lid construction closes bottom trench too during heavy crane/deck erection
                        pass
                    self.cap[ei] *= max(1.0, self.lanes_dir[ei] - 1.0) / max(self.lanes_dir[ei], 1.0)
                elif con_mode == "phased_west":
                    if mx < -76.637:
                        self.cap[ei] *= zeta
                elif con_mode == "phased_east":
                    if mx >= -76.637:
                        self.cap[ei] *= zeta
            if scenario == "C5":
                for uv in E_HTN_ALL:
                    ei = self.uv_to_eidx.get(uv, -1)
                    if ei >= 0:
                        self.cap[ei] *= (0.35 if con_mode == "full" else 0.65)
        elif scenario == "C3":
            for uv in meta["rim_east_uv"]:
                ei = self.uv_to_eidx.get(uv, -1)
                if ei >= 0:
                    self.cap[ei] *= (0.55 if con_mode == "full" else zeta)
        elif scenario == "C4":
            all_c4 = set(meta["ew_ext_ded"]) | set(meta["ew_rim_ded"])
            for uv in all_c4:
                ei = self.uv_to_eidx.get(uv, -1)
                if ei >= 0:
                    mx = 0.5 * (self.xy[uv[0]][0] + self.xy[uv[1]][0])
                    if con_mode == "full" or (con_mode == "phased_west" and mx < -76.620) or (con_mode == "phased_east" and mx >= -76.620):
                        self.cap[ei] *= (0.70 if con_mode == "full" else 0.85)
        if scenario in ("C1", "S_12"):
            for r in meta["b1_df"].itertuples():
                ei = self.uv_to_eidx.get((int(r.u), int(r.v)), -1)
                if ei >= 0:
                    my = 0.5 * (self.xy[int(r.u)][1] + self.xy[int(r.v)][1])
                    if con_mode == "full" or (con_mode == "phased_west" and my < 39.268) or (con_mode == "phased_east" and my >= 39.268):
                        self.cap[ei] *= (0.70 if con_mode == "full" else 0.82)


# =============================================================================
# 3. FAST VECTORIZED WALK + 3-LAYER TRANSIT SUPERGRAPH ENGINE FOR Q3
# =============================================================================
class Q3TransitEngine(q2.WalkTransitEngine):
    """Extends Q2 WalkTransitEngine with stitch topologies, WB shelters/500m sidewalks, EW BRT & B3."""
    def __init__(self, nd_df, nw_df, ew_df, bs_df, net_p0, meta, params=None):
        super().__init__(nd_df, nw_df, ew_df, bs_df, net_p0, meta["m1"], params=params)
        self.meta_q3 = meta
        self.set_drive_ff_map(meta["ed_work"])
        self.route_types["B3"] = "MTA Local Bus - Express BusLink"

        # Append 14 candidate walk-stitch directed edges (S1-S7) to walk arrays
        add_u, add_v, add_len, add_tw, add_codes = [], [], [], [], []
        for scode, _, u_n, v_s, _ in STITCH_PAIRS:
            ui, vi = self.w_map[int(u_n)], self.w_map[int(v_s)]
            L_st = haversine_m(meta["wxy"][int(u_n)], meta["wxy"][int(v_s)])
            tw_st = L_st / (1.35 * 60.0)
            for a, b in ((ui, vi), (vi, ui)):
                add_u.append(a); add_v.append(b); add_len.append(L_st); add_tw.append(tw_st); add_codes.append(scode)

        self.n_base_w = len(self.wu)
        self.wu = np.concatenate([self.wu, np.array(add_u, dtype=np.int32)])
        self.wv = np.concatenate([self.wv, np.array(add_v, dtype=np.int32)])
        self.w_len = np.concatenate([self.w_len, np.array(add_len, dtype=np.float64)])
        self.t_w = np.concatenate([self.t_w, np.array(add_tw, dtype=np.float64)])
        self.I_a = np.concatenate([self.I_a, np.zeros(len(add_u), dtype=bool)])
        self.q1_map = np.concatenate([self.q1_map, np.full(len(add_u), -1, dtype=np.int32)])
        self.stitch_codes = np.array([""] * self.n_base_w + add_codes, dtype=object)

        # Re-map arterial walk edges to unified net_p0 indices
        p0_city_idx = np.where((net_p0.in_city_core) & (~net_p0.is_conn))[0]
        p0_mx = np.array([0.5 * (net_p0.xy[int(net_p0.u_osm[e])][0] + net_p0.xy[int(net_p0.v_osm[e])][0]) for e in p0_city_idx])
        p0_my = np.array([0.5 * (net_p0.xy[int(net_p0.u_osm[e])][1] + net_p0.xy[int(net_p0.v_osm[e])][1]) for e in p0_city_idx])
        tree = cKDTree(q2.to_local_xy(p0_mx, p0_my))
        art_idx = np.where(self.I_a[:self.n_base_w])[0]
        kdt_d, kdt_pos = tree.query(q2.to_local_xy(self.w_e_mx[art_idx], self.w_e_my[art_idx]))
        self.q1_map[:self.n_base_w] = -1
        for pos, we in enumerate(art_idx):
            uo, vo = int(self.w_nodes[self.wu[we]]), int(self.w_nodes[self.wv[we]])
            if (uo, vo) in net_p0.uv_to_eidx:
                self.q1_map[we] = net_p0.uv_to_eidx[(uo, vo)]
            elif (vo, uo) in net_p0.uv_to_eidx:
                self.q1_map[we] = net_p0.uv_to_eidx[(vo, uo)]
            elif kdt_d[pos] <= 100.0:
                self.q1_map[we] = int(p0_city_idx[kdt_pos[pos]])

        tmp_w = csr_matrix((np.arange(1, len(self.wu) + 1, dtype=np.int32), (self.wu, self.wv)), shape=(self.Nw, self.Nw))
        self._w_indptr = tmp_w.indptr
        self._w_indices = tmp_w.indices
        self._w_eorder = tmp_w.data - 1

        # West Baltimore Box Masks & Deterministic Shelter / 500m Spine Sidewalk Sets
        bx = self.bs["X"].to_numpy(np.float64)
        by = self.bs["Y"].to_numpy(np.float64)
        self.wb_full_mask = (
            self.city_mask
            & (bx >= WB_BOX_LON[0]) & (bx <= WB_BOX_LON[1])
            & (by >= WB_BOX_LAT[0]) & (by <= WB_BOX_LAT[1])
        )
        self.marc_mask = self.bs["stop_id"].isin(MARC_STOPS).to_numpy(bool)

        unshel_wb_idx = np.where(self.wb_full_mask & self.base_noshelter)[0]
        order_wb = unshel_wb_idx[np.argsort(-self.Rider_Tot[unshel_wb_idx])]
        self.wb_sh50_mask = np.zeros(self.Ns, dtype=bool)
        self.wb_sh50_mask[order_wb[:50]] = True
        self.wb_sh100_mask = np.zeros(self.Ns, dtype=bool)
        self.wb_sh100_mask[order_wb[:100]] = True

        # C6 500 m Spine Arterial Sidewalk Upgrade Set (around 71 MARC+Trench spine stops, 22.09 cl-km)
        wb_spine_stops = (
            self.city_mask
            & (bx >= WB_SPINE_LON[0]) & (bx <= WB_SPINE_LON[1])
            & (by >= WB_SPINE_LAT[0]) & (by <= WB_SPINE_LAT[1])
        )
        seed_wn = sorted({int(self.term_wn[i]) for i in np.where(wb_spine_stops)[0] if self.term_wn[i] >= 0})
        G_base_len = csr_matrix(
            (np.where(self.stitch_codes == "", self.w_len, 1e9)[self._w_eorder], self._w_indices, self._w_indptr),
            shape=(self.Nw, self.Nw)
        )
        d_sp = dijkstra(G_base_len, directed=True, indices=seed_wn, limit=self.p["d_w1"]).min(axis=0)
        w_mx_all = 0.5 * (self.nw_lon[self.wu] + self.nw_lon[self.wv])
        w_my_all = 0.5 * (self.nw_lat[self.wu] + self.nw_lat[self.wv])
        in_wb_walk = (
            (w_mx_all >= WB_BOX_LON[0]) & (w_mx_all <= WB_BOX_LON[1])
            & (w_my_all >= WB_BOX_LAT[0]) & (w_my_all <= WB_BOX_LAT[1])
        )
        self.wb_w_edge_mask = (
            self.I_a & in_wb_walk & (self.stitch_codes == "")
            & (d_sp[self.wu] <= self.p["d_w1"]) & (d_sp[self.wv] <= self.p["d_w1"])
        )
        self.wb_w_dir_km = float(self.w_len[self.wb_w_edge_mask].sum() / 1000.0)
        self.wb_w_cl_km = self.wb_w_dir_km / 2.0

        # Extend w1_edge_mask length to match appended 14 stitch edges
        self.w1_edge_mask_ext = np.concatenate([self.w1_edge_mask, np.zeros(len(add_u), dtype=bool)])

        # Build B3 hop templates & remap all base/B2/B3 hops onto net_p0 indices
        self.net_s1 = net_p0
        self.hop_records_base = []
        self.hop_records_b2 = []
        self.hop_records_b3 = []
        self.rs_to_node = {}
        self.route_edge_q1_sets = {}
        self._build_hop_templates(meta["m1"]["route_hops"], self.hop_records_base, include_b2=False)
        self._build_hop_templates({"B2": meta["m1"]["b2_hops"]}, self.hop_records_b2, include_b2=True)
        self._build_hop_templates({"B3": meta["b3_hops"]}, self.hop_records_b3, include_b2=True)

        # Pre-cache physical 2.0 km reachable pairs & incremental walk caches for each stitch topology
        self.topo_phys_cache = {}
        self.q3_walk_cache = {}
        self.w_e_mx_all = 0.5 * (self.nw_lon[self.wu] + self.nw_lon[self.wv])
        self.w_e_my_all = 0.5 * (self.nw_lat[self.wu] + self.nw_lat[self.wv])
        # Pre-select North-South cross-trench PDR node pairs (40-450 m bands, d_Euc <= 800 m)
        self._init_pdr_pairs()

    def _init_pdr_pairs(self):
        in_lon = (self.nw_lon >= -76.6495) & (self.nw_lon <= -76.6248)
        dy_m = (self.nw_lat - y_trench_centerline(self.nw_lon)) * 111019.0
        n_cand = np.where(in_lon & (dy_m >= 40.0) & (dy_m <= 450.0))[0]
        s_cand = np.where(in_lon & (dy_m <= -40.0) & (dy_m >= -450.0))[0]
        # Deterministic spatial subsample (~220 N nodes x nearby S nodes <= 800 m) for exact, fast PDR
        rng = np.random.default_rng(2025)
        n_sel = np.sort(rng.choice(n_cand, size=min(240, len(n_cand)), replace=False))
        s_sel = np.sort(rng.choice(s_cand, size=min(240, len(s_cand)), replace=False))
        self.pdr_n_nodes = n_sel
        self.pdr_pairs = []
        for idx_i, un in enumerate(n_sel):
            p_n = (float(self.nw_lon[un]), float(self.nw_lat[un]))
            for vs in s_sel:
                d_euc = haversine_m(p_n, (float(self.nw_lon[vs]), float(self.nw_lat[vs])))
                if d_euc <= 800.0:
                    self.pdr_pairs.append((idx_i, int(vs), d_euc))

    def compute_pdr(self, active_stitches):
        w_l = np.where(
            (self.stitch_codes == "") | np.isin(self.stitch_codes, list(active_stitches)),
            self.w_len, 1e9
        )
        G_l = csr_matrix((w_l[self._w_eorder], self._w_indices, self._w_indptr), shape=(self.Nw, self.Nw))
        d_mat = dijkstra(G_l, directed=True, indices=self.pdr_n_nodes, limit=3500.0)
        ratios = []
        for idx_i, vs, d_euc in self.pdr_pairs:
            dw = float(d_mat[idx_i, vs])
            if np.isfinite(dw) and dw < 1e7:
                ratios.append(dw / max(d_euc, 1.0))
        arr = np.array(ratios, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 4),
            "median": round(float(np.median(arr)), 4),
            "p90": round(float(np.percentile(arr, 90)), 4),
            "n_pairs": int(len(arr)),
        }

    @staticmethod
    def scenario_flags(scenario):
        return {
            "stitches": (
                {"S1", "S2", "S3", "S4", "S5", "S6", "S7"} if scenario in ("C2", "C6", "S_12")
                else ({"S3", "S4", "S5"} if scenario == "C3"
                      else ({"S2", "S3", "S4"} if scenario == "C5" else set()))
            ),
            "use_w1": scenario in ("C1", "S_12"),
            "use_wb_walk": scenario in ("C6", "S_12"),
            "sh_mode": (
                "S_12" if scenario == "S_12"
                else ("C1" if scenario == "C1"
                      else ("C6" if scenario == "C6"
                            else ("C4" if scenario == "C4"
                                  else ("MARC5" if scenario in ("C3", "C5") else "NONE"))))
            ),
            "use_b1": scenario in ("C1", "S_12"),
            "use_b2": scenario in ("C1", "S_12"),
            "use_b3": scenario in ("C4", "C6", "S_12"),
            "ew_mode": (
                "MED_BRT" if scenario in ("C6", "S_12")
                else ("SURF_BRT" if scenario == "C4"
                      else ("TSP_ONLY" if scenario in ("C3", "C5") else "NONE"))
            ),
        }

    def get_physical_catchment(self, d_w):
        # Replaced in Q3 by chunked Cython get_topo_catchment per stitch topology
        return {"adj": [{} for _ in range(self.Nt)], "tot_pairs": 0, "stop_unreach_pct": 0.0}

    def get_topo_catchment(self, stitches_set):
        key = tuple(sorted(stitches_set))
        if key in self.topo_phys_cache:
            return self.topo_phys_cache[key]
        w_l = np.where(
            (self.stitch_codes == "") | np.isin(self.stitch_codes, list(stitches_set)),
            self.w_len, 1e9
        )
        G_l = csr_matrix((w_l[self._w_eorder], self._w_indices, self._w_indptr), shape=(self.Nw, self.Nw))
        valid_terms = [ti for ti in range(self.Nt) if self.term_wn[ti] >= 0]
        src_nodes = [int(self.term_wn[ti]) for ti in valid_terms]
        adj = [{} for _ in range(self.Nt)]
        # Fast Cython chunked multi-source Dijkstra
        for s0 in range(0, len(valid_terms), 128):
            sub_t = valid_terms[s0:s0 + 128]
            sub_w = src_nodes[s0:s0 + 128]
            d_chunk = dijkstra(G_l, directed=True, indices=sub_w, limit=self.p["d_w"])
            for row_k, ti in enumerate(sub_t):
                d_row = d_chunk[row_k]
                reach = np.where(np.isfinite(d_row))[0]
                nb = {}
                for rn in reach:
                    tlist = self.wn_to_terms.get(int(rn))
                    if tlist:
                        val = float(d_row[rn])
                        for tj in tlist:
                            if tj != ti:
                                nb[tj] = val
                adj[ti] = nb
        self.topo_phys_cache[key] = adj
        return adj

    def compute_walk_adj_q3(self, rho_p0_aligned, stitches_set, use_w1, use_wb_walk, lam_s=None, rho_tol=5e-4):
        """Computes contracted generalized walk edges with STRICT zero-free-guardrail rule (M3) & exact Q2 incremental cache."""
        if lam_s is None:
            lam_s = self.p["lam_s"]
        phys_adj = self.get_topo_catchment(stitches_set)
        rho_w = np.where(self.q1_map >= 0, rho_p0_aligned[np.maximum(self.q1_map, 0)], 0.30)

        # M3 Strict Paid-Guardrail Rule: only paid W1 (C1) and paid WB Spine 500m (C6) get I_u = 0 on arterials!
        paid_prot = np.zeros(len(self.wu), dtype=bool)
        if use_w1:
            paid_prot |= self.w1_edge_mask_ext
        if use_wb_walk:
            paid_prot |= self.wb_w_edge_mask
        I_u = ~paid_prot

        active_mask = (self.stitch_codes == "") | np.isin(self.stitch_codes, list(stitches_set))
        c_w = np.where(
            active_mask,
            self.t_w * (1.0 + lam_s * self.I_a.astype(np.float64) * I_u.astype(np.float64) * rho_w),
            1e9
        )
        G_wc = csr_matrix((c_w[self._w_eorder], self._w_indices, self._w_indptr), shape=(self.Nw, self.Nw))
        max_lim = (self.p["d_w"] / max(self.emp_v_w, 0.8) / 60.0) * (1.0 + lam_s * 2.8) + 3.0

        ckey = (tuple(sorted(stitches_set)), bool(use_w1), bool(use_wb_walk), float(lam_s))
        if ckey in self.q3_walk_cache:
            prev_rho, prev_adj = self.q3_walk_cache[ckey]
            ch_e = np.where(
                self.I_a & I_u & active_mask & (self.q1_map >= 0)
                & (np.abs(rho_p0_aligned[np.maximum(self.q1_map, 0)] - prev_rho[np.maximum(self.q1_map, 0)]) > rho_tol)
            )[0]
            if len(ch_e) == 0:
                return prev_adj
            t_tree = cKDTree(q2.to_local_xy(self.w_e_mx_all[ch_e], self.w_e_my_all[ch_e]))
            t_lon = self.nw_lon[np.maximum(self.term_wn, 0)]
            t_lat = self.nw_lat[np.maximum(self.term_wn, 0)]
            d_near, _ = t_tree.query(q2.to_local_xy(t_lon, t_lat))
            valid_terms = [ti for ti in np.where(d_near <= self.p["d_w"] + 150.0)[0]
                           if self.term_wn[ti] >= 0 and phys_adj[ti]]
            out_adj = list(prev_adj)
        else:
            valid_terms = [ti for ti in range(self.Nt) if self.term_wn[ti] >= 0 and phys_adj[ti]]
            out_adj = [{} for _ in range(self.Nt)]

        src_nodes = [int(self.term_wn[ti]) for ti in valid_terms]
        for s0 in range(0, len(valid_terms), 128):
            sub_t = valid_terms[s0:s0 + 128]
            sub_w = src_nodes[s0:s0 + 128]
            d_chunk = dijkstra(G_wc, directed=True, indices=sub_w, limit=max_lim)
            for row_k, ti in enumerate(sub_t):
                d_row = d_chunk[row_k]
                nb = {}
                for tj in phys_adj[ti].keys():
                    rj = int(self.term_wn[tj])
                    if rj >= 0 and np.isfinite(d_row[rj]) and d_row[rj] < 1e6:
                        nb[tj] = float(d_row[rj])
                out_adj[ti] = nb

        self.q3_walk_cache[ckey] = (rho_p0_aligned.copy(), out_adj)
        return out_adj

    def shelter_mask_for_mode(self, sh_mode):
        noshel = self.base_noshelter.copy()
        if sh_mode in ("C1", "S_12"):
            noshel &= (~self.w1_shelter_mask)
        if sh_mode in ("C6", "S_12"):
            noshel &= (~self.wb_sh100_mask)
        elif sh_mode == "C4":
            noshel &= (~self.wb_sh50_mask)
        elif sh_mode == "MARC5":
            noshel &= (~self.marc_mask)
        return noshel

    def build_supergraph_q3(self, net_cur, sol_ue, walk_adj, flags, night=False, p_override=None):
        p = dict(self.p if p_override is None else p_override)
        Nt = self.Nt
        Nr = len(self.rs_to_node)
        Ntot = 2 * Nt + Nr
        E_off = Nt + Nr

        rows, cols, data = [], [], []
        for ti in range(Nt):
            rows.append(ti); cols.append(E_off + ti); data.append(0.0)
            for tj, wc in walk_adj[ti].items():
                rows.append(ti); cols.append(tj); data.append(wc)
                rows.append(E_off + ti); cols.append(E_off + tj); data.append(wc)

        # Map current network link times & V/C by (u, v)
        vc_cur = sol_ue["x"] / net_cur.cap
        uv_t = {(int(net_cur.u_osm[e]), int(net_cur.v_osm[e])): (float(sol_ue["t"][e]), float(net_cur.t0_min[e]), float(vc_cur[e]), float(net_cur.length_m[e]))
                for e in range(net_cur.M)}

        route_vc = {}
        for rc, eidxs in self.route_edge_q1_sets.items():
            vals = []
            for e0 in eidxs:
                uv0 = (int(self.net_s1.u_osm[e0]), int(self.net_s1.v_osm[e0]))
                if uv0 in uv_t:
                    vals.append(uv_t[uv0][2])
            route_vc[rc] = float(np.clip(np.mean(vals), 0.0, 1.8)) if vals else 0.35

        if flags["use_b1"]:
            for rc in q2.SOUTH_ROUTES:
                route_vc[rc] = route_vc.get(rc, 0.45) * 0.72
        if flags["ew_mode"] == "MED_BRT":
            for rc in EW_CORRIDOR_ROUTES:
                route_vc[rc] = route_vc.get(rc, 0.45) * 0.68
        elif flags["ew_mode"] == "SURF_BRT":
            for rc in EW_CORRIDOR_ROUTES:
                route_vc[rc] = route_vc.get(rc, 0.45) * 0.75
        if flags["use_b2"]:
            route_vc["B2"] = 0.35
        if flags["use_b3"]:
            route_vc["B3"] = 0.28 if flags["ew_mode"] == "MED_BRT" else 0.34

        active_hops = list(self.hop_records_base)
        if flags["use_b2"]:
            active_hops += self.hop_records_b2
        if flags["use_b3"]:
            active_hops += self.hop_records_b3

        noshelter = self.shelter_mask_for_mode(flags["sh_mode"])
        th_u_val = p["night_th_u"] if night else p["th_u"]
        del_t, tau_d = p["del_t"], p["tau_d"]
        eta_m, eta_p = p["eta_m"], p["eta_p"]
        gam_p, gam_q, gam_brt = p["gam_p"], p["gam_q"], p["gam_brt"]
        th_b = p["th_b"]

        rim_full = self.meta_q3["rim_full_uv"]
        rim_east = self.meta_q3["rim_east_uv"]
        ew_ext_ded = self.meta_q3["ew_ext_ded"]
        ew_ext_tsp = self.meta_q3["ew_ext_tsp"]
        ew_rim_ded = self.meta_q3["ew_rim_ded"]
        ew_rim_tsp = self.meta_q3["ew_rim_tsp"]

        seen_board, seen_alight = set(), set()
        for (rc, d_sign, sa, sb, _, uv_list, ff_tot, _) in active_hops:
            ra = Nt + self.rs_to_node[(rc, d_sign, sa)]
            rb = Nt + self.rs_to_node[(rc, d_sign, sb)]

            for s_i, r_nid in ((sa, ra), (sb, rb)):
                bkey = (s_i, r_nid)
                if bkey not in seen_board:
                    seen_board.add(bkey)
                    if rc == "B3":
                        H_r = p["night_H_B3"] if night else p["H_B3"]
                    else:
                        H_r = q2.route_headway(self.route_types[rc], rc, p, night=night)
                    I_n = 1.0 if noshelter[s_i] else 0.0
                    w_rs = 0.5 * H_r * (1.0 + th_b * route_vc.get(rc, 0.4)) * (1.0 + th_u_val * I_n)
                    rows.append(s_i); cols.append(r_nid); data.append(w_rs)
                if r_nid not in seen_alight:
                    seen_alight.add(r_nid)
                    rows.append(r_nid); cols.append(s_i); data.append(del_t)
                    rows.append(r_nid); cols.append(E_off + s_i); data.append(0.0)

            t_hop = 0.0
            used_med = False
            n_tot = max(len(uv_list), 1)
            for uv in uv_list:
                rec = uv_t.get(uv)
                if rec is not None:
                    t_c, t0_c, _, L_seg = rec
                    t0_b = eta_p * t0_c
                    # 1) C6/S_12 Center-Running 30 mph Median BRT (P2-2 Safeguard: strictly 30 mph + residual TSP!)
                    if flags["ew_mode"] == "MED_BRT" and (uv in rim_full or uv in E_HTN_ALL):
                        t0_30 = L_seg / (p["v_blvd_mph"] * MPH_TO_MPM)
                        sig_res = (13.0 * p["tau_sig_brt"]) * (L_seg / 2060.5)
                        t_hop += gam_brt * eta_p * t0_30 + sig_res
                        used_med = True
                    # 2) EW surface dedicated lane / TSP
                    elif flags["ew_mode"] in ("MED_BRT", "SURF_BRT") and uv in ew_ext_ded:
                        t_hop += gam_p * max(t0_b, eta_p * t0_c)
                    elif flags["ew_mode"] in ("MED_BRT", "SURF_BRT") and uv in ew_ext_tsp:
                        t_hop += gam_q * t_c
                    elif flags["ew_mode"] == "SURF_BRT" and uv in ew_rim_ded:
                        t_hop += gam_p * max(t0_b, eta_p * t0_c)
                    elif flags["ew_mode"] == "SURF_BRT" and uv in ew_rim_tsp:
                        t_hop += gam_q * t_c
                    elif flags["ew_mode"] == "TSP_ONLY" and (uv in rim_full or uv in rim_east):
                        t_hop += gam_q * t_c
                    # 3) Q2 South Baltimore B1 priority
                    elif flags["use_b1"] and uv in self.b1_ded_std:
                        t_hop += gam_p * max(t0_b, eta_p * t0_c)
                    elif flags["use_b1"] and uv in self.b1_tsp_std:
                        t_hop += gam_q * t_c
                    elif flags["use_b1"] and uv in self.b1_bridge_set:
                        t_hop += gam_q * t_c
                    elif flags["use_b1"] and uv in self.b1_appr_set:
                        t_hop += gam_p * max(t0_b, eta_p * t0_c)
                    else:
                        t_hop += eta_m * t_c
                else:
                    # Deleted HTN edge traversed by an express hop -> route along 30 mph surface/median
                    ff_seg = self.ed_ff_map.get(uv, ff_tot / n_tot)
                    if flags["ew_mode"] == "MED_BRT":
                        t_hop += gam_brt * eta_p * ff_seg * 1.35
                        used_med = True
                    else:
                        t_hop += eta_m * ff_seg * 1.35

            t_hop += (p["tau_brt"] if used_med else tau_d)
            rows.append(ra); cols.append(rb); data.append(max(t_hop, 0.0))

        G_pt = csr_matrix((np.array(data, np.float64), (np.array(rows, np.int32), np.array(cols, np.int32))), shape=(Ntot, Ntot))
        return G_pt, {"Ntot": Ntot, "Nt": Nt, "Nr": Nr, "E_off": E_off}

    def eval_transit_matrix_fast(self, G_pt, E_off):
        """Chunked Cython multi-source Dijkstra: ~6x faster than 2,659 scalar calls, bit-identical."""
        T = np.full((self.Nt, self.Nt), np.inf, dtype=np.float32)
        e_idx = np.arange(E_off, E_off + self.Nt, dtype=np.int32)
        G_csr = G_pt.tocsr()
        for s0 in range(0, self.Nt, 512):
            s1 = min(s0 + 512, self.Nt)
            d_chunk = dijkstra(G_csr, directed=True, indices=np.arange(s0, s1, dtype=np.int32))
            T[s0:s1, :] = d_chunk[:, e_idx]
        return T


# =============================================================================
# 4. SAFETY (P1-1), GRID ACOUSTICS (P1-2), NIGHT EXPOSURE, TRAUMA & DPI/PSI
# =============================================================================
def compute_sri_safety(net, sol_ue, engine, scenario, p=None):
    """P1-1 Facility-weighted KSI Link SRI + Signalized At-Grade Intersection Conflict Penalty."""
    if p is None:
        p = Q3_PARAMS
    x = sol_ue["x"]
    f_fac = np.full(net.M, p["f_fac_art"], dtype=np.float64)
    for e in range(net.M):
        hw = net.highway[e]
        if hw in ("motorway", "motorway_link"):
            f_fac[e] = p["f_fac_mw"]
        elif hw in ("tertiary", "tertiary_link", "residential"):
            f_fac[e] = p["f_fac_loc"]

    # Strict paid-upgrade CMF domain (N5 / M3)
    cmf = np.ones(net.M, dtype=np.float64)
    for e in range(net.M):
        if net.is_conn[e] or not net.in_city_core[e]:
            continue
        uv = (int(net.u_osm[e]), int(net.v_osm[e]))
        if uv in E_HTN_ALL and net.highway[e] == "motorway_link":
            cmf[e] *= p["CMF_ramp"]
        if scenario in ("C6", "S_12") and (net.is_green_blvd[e] or uv in engine.meta_q3["rim_full_uv"]):
            cmf[e] *= p["CMF_comp"]

    # Paid W1 / WB Spine 500 m arterial walk upgrades mapped to city road links
    if scenario in ("C1", "S_12"):
        w1_e = np.unique(engine.q1_map[:engine.n_base_w][engine.w1_edge_mask])
        for e0 in w1_e:
            if e0 >= 0:
                uv0 = (int(engine.net_s1.u_osm[e0]), int(engine.net_s1.v_osm[e0]))
                ei = net.uv_to_eidx.get(uv0, -1)
                if ei >= 0:
                    cmf[ei] = min(cmf[ei], p["CMF_comp"])
    if scenario in ("C6", "S_12"):
        wb_e = np.unique(engine.q1_map[engine.wb_w_edge_mask])
        for e0 in wb_e:
            if e0 >= 0:
                uv0 = (int(engine.net_s1.u_osm[e0]), int(engine.net_s1.v_osm[e0]))
                ei = net.uv_to_eidx.get(uv0, -1)
                if ei >= 0:
                    cmf[ei] = min(cmf[ei], p["CMF_comp"])

    city_mask = net.in_city_core & (~net.is_conn)
    sri_links = float(np.sum(
        f_fac[city_mask]
        * (net.length_m[city_mask] / 1000.0)
        * np.power(np.maximum(x[city_mask], 0.0) / 1000.0, p["alpha_c"])
        * np.power(net.v_mph[city_mask] / p["v_ref_mph"], p["gamma_c"])
        * cmf[city_mask]
    ))

    # Bridge-to-At-Grade Signalized Intersection Conflict Penalty (13 / 4 / 3 / 0 intersections)
    int_nodes = []
    if scenario in ("C2", "C6", "S_12"):
        int_nodes = [b[2] for b in EXISTING_BRIDGES] + [s[2] for s in STITCH_PAIRS if s[4]]
    elif scenario == "C3":
        int_nodes = [49499601] + [s[2] for s in STITCH_PAIRS if s[0] in ("S3", "S4", "S5")]
    elif scenario == "C5":
        int_nodes = [s[2] for s in STITCH_PAIRS if s[0] in ("S2", "S3", "S4")]

    cmf_int = p["CMF_int_lpi"] if scenario in ("C6", "S_12") else p["CMF_int_base"]
    sri_int = 0.0
    for nid in int_nodes:
        inc_e = np.where((net.u_osm == nid) | (net.v_osm == nid))[0]
        ew_v, ns_v = 0.0, 0.0
        for ei in inc_e:
            if net.is_conn[ei]:
                continue
            u0, v0 = int(net.u_osm[ei]), int(net.v_osm[ei])
            dx = abs(net.xy[u0][0] - net.xy[v0][0]) * COS_LAT
            dy = abs(net.xy[u0][1] - net.xy[v0][1])
            if dx >= dy:
                ew_v += 0.5 * float(x[ei])
            else:
                ns_v += 0.5 * float(x[ei])
        vmaj = max(ew_v, ns_v, 120.0)
        vmin = max(min(ew_v, ns_v), 60.0)
        sri_int += p["eta_int"] * ((vmaj / 1000.0) ** 0.60) * ((vmin / 1000.0) ** 0.25) * cmf_int

    return {
        "sri_total": round(sri_links + sri_int, 3),
        "sri_links": round(sri_links, 3),
        "sri_int": round(sri_int, 3),
        "n_new_ints": len(int_nodes),
    }


def build_fixed_acoustic_grid(net_p0, corr_tree):
    """Assigns city road midpoints within 250 m of union corridors to fixed 200m x 200m cells G (P1-2)."""
    mids = []
    e_valid = []
    for e in range(net_p0.M):
        if net_p0.is_conn[e] or not net_p0.in_city_core[e]:
            continue
        u0, v0 = int(net_p0.u_osm[e]), int(net_p0.v_osm[e])
        mids.append([0.5 * (net_p0.xy[u0][0] + net_p0.xy[v0][0]), 0.5 * (net_p0.xy[u0][1] + net_p0.xy[v0][1])])
        e_valid.append(e)
    xy_loc = q2.to_local_xy(np.array(mids)[:, 0], np.array(mids)[:, 1])
    d_c, _ = corr_tree.query(xy_loc)
    cells = set()
    for pos, dval in enumerate(d_c):
        if dval <= 250.0:
            gx = int(math.floor(xy_loc[pos, 0] / 200.0))
            gy = int(math.floor(xy_loc[pos, 1] / 200.0))
            cells.add((gx, gy))
    return sorted(cells)


def eval_grid_acoustics(net, sol_ue, fixed_cells, p=None):
    if p is None:
        p = Q3_PARAMS
    cell_map = {c: idx for idx, c in enumerate(fixed_cells)}
    E_g = np.zeros(len(fixed_cells), dtype=np.float64)
    x = sol_ue["x"]
    kh = p["kappa_h"]
    bv10 = p["beta_v_noise"] / 10.0
    atten_green = 10.0 ** (-p["dL_veg"] / 10.0)

    for e in range(net.M):
        if net.is_conn[e] or not net.in_city_core[e]:
            continue
        u0, v0 = int(net.u_osm[e]), int(net.v_osm[e])
        mx = 0.5 * (net.xy[u0][0] + net.xy[v0][0])
        my = 0.5 * (net.xy[u0][1] + net.xy[v0][1])
        lx = (mx + 76.61) * 111320.0 * COS_LAT
        ly = (my - 39.29) * 110540.0
        gi = cell_map.get((int(math.floor(lx / 200.0)), int(math.floor(ly / 200.0))), -1)
        if gi < 0:
            continue
        if net.highway[e] in ("motorway", "motorway_link"):
            ph = p["p_h_hwy"]
        elif net.is_green_blvd[e]:
            ph = p["p_h_blvd"]
        else:
            ph = p["p_h_art"]
        veg_f = atten_green if net.is_green_blvd[e] else 1.0
        E_g[gi] += (
            net.length_m[e]
            * max(float(x[e]), 0.0)
            * (1.0 + (kh - 1.0) * ph)
            * ((net.v_mph[e] / 30.0) ** bv10)
            * veg_f
        )
    return E_g


def compute_trauma_access(net, sol_ue, bs_df):
    """Unclipped signed Rider_Tota-weighted peak auto/EMS response time to nearest Level-I trauma center (P2-4)."""
    # Reverse graph Dijkstra from JHH & UMMC to all drive nodes in 1 call!
    G_rev = csr_matrix((sol_ue["t"], (net.v_idx, net.u_idx)), shape=(net.N, net.N))
    hosp_idx = [net.node_to_idx[h] for h in q1.HOSPITAL_NODES if h in net.node_to_idx]
    d_hosp = dijkstra(G_rev, directed=True, indices=hosp_idx).min(axis=0)

    city_bs = bs_df[bs_df["County"] == "Baltimore City"]
    dnodes = city_bs["nearest_drive_node"].to_numpy(np.int64)
    wts = np.maximum(city_bs["Rider_Tota"].fillna(1.0).to_numpy(np.float64), 1.0)
    wb_m = (
        (city_bs["X"].to_numpy() >= WB_BOX_LON[0]) & (city_bs["X"].to_numpy() <= WB_BOX_LON[1])
        & (city_bs["Y"].to_numpy() >= WB_BOX_LAT[0]) & (city_bs["Y"].to_numpy() <= WB_BOX_LAT[1])
    )
    times = np.array([d_hosp[net.node_to_idx[n]] if n in net.node_to_idx else np.nan for n in dnodes])
    ok = np.isfinite(times)
    city_mean = float(np.average(times[ok], weights=wts[ok]))
    wb_mean = float(np.average(times[ok & wb_m], weights=wts[ok & wb_m]))
    return round(city_mean, 4), round(wb_mean, 4)


def compute_night_and_psi_dpi(engine, net_cur, sol_ue, walk_nt, flags, A_city, A_city0, od_b_cur, stop_zone, scenario):
    """Computes night transit generalized burden E_night (for I7) plus CPTED PSI & Gentrification DPI."""
    p = engine.p
    G_nt, m_nt = engine.build_supergraph_q3(net_cur, sol_ue, walk_nt, flags, night=True)
    T_nt = engine.eval_transit_matrix_fast(G_nt, m_nt["E_off"])
    U_nt = q2.zone_transit_time_7x7(T_nt, engine, stop_zone)
    # Night scaled transit demand (~18% of daytime peak hour)
    E_night_pm = float(np.sum((0.18 * od_b_cur) * U_nt))

    # Post-game Stadium -> Brooklyn & Stadium -> West Baltimore MARC night check
    stad_t = engine.Ns + engine.anchor_names.index("STADIUM")
    sb_idx = np.where(engine.sb_mask)[0]
    wb_idx = np.where(engine.wb_full_mask)[0]
    t_stad_sb = float(np.average(T_nt[stad_t, sb_idx], weights=np.maximum(engine.Rider_Off[sb_idx], 1.0)))
    t_stad_wb = float(np.average(T_nt[stad_t, wb_idx], weights=np.maximum(engine.Rider_Off[wb_idx], 1.0)))

    # CPTED Street-Eye Personal Security Index PSI (Scenario Diagnostic on WB_FULL 307 stops)
    noshel = engine.shelter_mask_for_mode(flags["sh_mode"])
    city_idx = np.where(engine.city_mask)[0]
    wb_in_city = engine.wb_full_mask[city_idx]
    A_ratio = (A_city[wb_in_city] + p["phi_0_psi"]) / np.maximum(A_city0[wb_in_city] + p["phi_0_psi"], 1.0)
    lit_term = 1.0 + p["eta_lit"] * (1.0 - noshel[wb_idx].astype(np.float64))
    w_nt_est = 0.5 * 32.0 * (1.0 + p["night_th_u"] * noshel[wb_idx].astype(np.float64))
    psi_arr = np.power(np.maximum(A_ratio, 0.2), 0.4) * lit_term / (1.0 + w_nt_est / p["w_ref_night"])
    psi_mean = float(np.average(psi_arr, weights=np.maximum(engine.Rider_Tot[wb_idx], 1.0)))

    # Gentrification Displacement Pressure Index DPI (Scenario Diagnostic on WB_FULL 307 stops)
    th_aff = THETA_AFF[scenario]
    wb_x = engine.bs.loc[wb_idx, "X"].to_numpy(np.float64)
    wb_y = engine.bs.loc[wb_idx, "Y"].to_numpy(np.float64)
    if S_LAND_HA[scenario] > 0:
        x_cl = np.clip(wb_x, -76.6490 if scenario != "C3" else -76.6341, -76.6250)
        if scenario == "C5":
            x_cl = np.clip(wb_x, -76.6371, -76.6303)
        y_cl = y_trench_centerline(x_cl)
        d_park = np.hypot((wb_x - x_cl) * 86160.0, (wb_y - y_cl) * 111019.0)
        g_term = p["eps_g_dpi"] * np.exp(-d_park / p["d_g_dpi"])
    else:
        g_term = np.zeros(len(wb_idx), dtype=np.float64)
    rel_dA = np.maximum(0.0, A_city[wb_in_city] - A_city0[wb_in_city]) / np.maximum(A_city0[wb_in_city], 1e-6)
    dpi_raw = p["eps_A_dpi"] * rel_dA + g_term
    dpi_mit = (1.0 - th_aff) * dpi_raw
    dpi_raw_mean = float(np.average(dpi_raw, weights=np.maximum(engine.Rider_Tot[wb_idx], 1.0)))
    dpi_mit_mean = float(np.average(dpi_mit, weights=np.maximum(engine.Rider_Tot[wb_idx], 1.0)))

    return {
        "E_night_pm": E_night_pm,
        "U_nt": U_nt,
        "t_stad_sb_night": round(t_stad_sb, 2),
        "t_stad_wb_night": round(t_stad_wb, 2),
        "PSI_wb": round(psi_mean, 4),
        "DPI_unmitigated": round(dpi_raw_mean, 4),
        "DPI_clt_mitigated": round(dpi_mit_mean, 4),
    }


# =============================================================================
# 5. COUPLED SCENARIO SOLVER + EXACT 2-PLAYER SHAPLEY ORTHOGONAL SPLIT (I2 & I4)
# =============================================================================
def compute_closed_capex(scenario, engine, meta, uc=None):
    if uc is None:
        uc = UNIT_COSTS_Q3
    if scenario == "P0":
        return {"total_M": 0.0, "civil_M": 0.0, "ints_M": 0.0, "transit_M": 0.0, "walk_sh_M": 0.0}
    if scenario == "C1":
        c_q2 = q2.compute_capital_cost(engine, use_w1=True, use_b1=True, bridge_mode="b1b1", use_b2=True, uc=uc)
        return {
            "total_M": c_q2["total_M"],
            "civil_M": 0.0,
            "ints_M": 0.0,
            "transit_M": round(c_q2["ded_lane_M"] + c_q2["tsp_M"] + c_q2["bridge_M"] + c_q2["b2_express_M"], 2),
            "walk_sh_M": round(c_q2["shelters_M"] + c_q2["sidewalks_M"], 2),
        }

    st = meta["brt_seg_stats"]
    ext_ge2 = st["Seg_W"][2] + st["Seg_E1"][2] + st["Seg_E2"][2]  # 8.11 km
    ext_lt2 = st["Seg_W"][3] + st["Seg_E1"][3] + st["Seg_E2"][3]  # 0.73 km
    rim_ge2, rim_lt2 = st["Seg_M_rim"][2], st["Seg_M_rim"][3]     # 3.81 / 0.30 km
    rim_tot = st["Seg_M_rim"][0] + st["Seg_M_rim"][1]             # 4.11 km

    civil, ints, trans, wsh = 0.0, 0.0, 0.0, 0.0
    if scenario == "C2":
        civil = 2.0605 * uc["trench_fill_blvd_per_cl_km"]
        ints = 8 * uc["bridge_demolish_atgrade_each"] + 5 * uc["ns_atgrade_stitch_each"] + 2 * uc["ns_greenway_stitch_each"]
        wsh = meta["calm_cl_km"] * uc["traffic_calming_per_cl_km"]
    elif scenario == "C3":
        civil = 0.7832 * uc["trench_fill_blvd_per_cl_km"]
        ints = 1 * uc["bridge_demolish_atgrade_each"] + 3 * uc["ns_atgrade_stitch_each"]
        trans = rim_tot * uc["tsp_only_per_dir_km"]
        wsh = 5 * uc["shelter_each"]
    elif scenario == "C4":
        trans = ((ext_ge2 + rim_ge2) * uc["ded_lane_per_dir_km"]
                 + (ext_lt2 + rim_lt2) * uc["tsp_only_per_dir_km"]
                 + uc["marc_hub_upgrade"] + uc["b3_express_startup"])
        wsh = 50 * uc["shelter_each"]
    elif scenario == "C5":
        civil = (620.0 * 82.9) * uc["deck_cap_struct_per_sqm"] + uc["deck_tunnel_mep_lumpsum"]
        ints = 3 * uc["ns_atgrade_stitch_each"]
        trans = rim_tot * uc["tsp_only_per_dir_km"]
        wsh = 5 * uc["shelter_each"]
    elif scenario == "C6":
        civil = 2.0605 * uc["trench_fill_blvd_per_cl_km"]
        ints = 8 * uc["bridge_demolish_atgrade_each"] + 5 * uc["ns_atgrade_stitch_each"] + 2 * uc["ns_greenway_stitch_each"]
        trans = (4.121 * uc["ew_brt_median_per_dir_km"]
                 + ext_ge2 * uc["ded_lane_per_dir_km"] + ext_lt2 * uc["tsp_only_per_dir_km"]
                 + uc["marc_hub_upgrade"] + uc["b3_express_startup"])
        wsh = (100 * uc["shelter_each"]
               + engine.wb_w_cl_km * uc["sidewalk_per_cl_km"]
               + meta["calm_cl_km"] * uc["traffic_calming_per_cl_km"])
    elif scenario == "S_12":
        c1 = compute_closed_capex("C1", engine, meta, uc)
        c6 = compute_closed_capex("C6", engine, meta, uc)
        return {k: round(c1[k] + c6[k], 2) for k in c1}

    tot = round(civil, 2) + round(ints, 2) + round(trans, 2) + round(wsh, 2)
    return {
        "total_M": round(tot, 2),
        "civil_M": round(civil, 2),
        "ints_M": round(ints, 2),
        "transit_M": round(trans, 2),
        "walk_sh_M": round(wsh, 2),
    }


def solve_q3_candidate(scenario, nd_df, bs_df, meta, engine, net_p0, sol_p0,
                       walk_adj_0, U_b0, U_c0, od_c0, od_b0, stop_zone,
                       A_city0, E_g0, fixed_cells, sri_0, trauma_0, night_0, pdr_0,
                       kb_mode="closed", coupled=True):
    p = engine.p
    flags = engine.scenario_flags(scenario)
    net = Q3RoadNetwork(nd_df, meta, scenario=scenario, kb_mode=kb_mode, enable_calming=True, p=p)

    def align_rho_to_p0(sol_u):
        rho_out = np.full(net_p0.M, 0.30, dtype=np.float64)
        vc_u = sol_u["x"] / net.cap
        for e0 in range(net_p0.M):
            uv0 = (int(net_p0.u_osm[e0]), int(net_p0.v_osm[e0]))
            ei = net.uv_to_eidx.get(uv0, -1)
            if ei >= 0:
                rho_out[e0] = float(vc_u[ei])
        return rho_out

    if scenario == "P0" or not coupled:
        sol_ue = sol_p0 if (scenario == "P0" and kb_mode == net_p0.kb_mode) else net.solve_ue(od_c0, tol=1e-4, max_iter=500)
        rho_p0 = align_rho_to_p0(sol_ue)
        walk_m = walk_adj_0 if scenario == "P0" else engine.compute_walk_adj_q3(
            rho_p0, flags["stitches"], flags["use_w1"], flags["use_wb_walk"]
        )
        G_pt, m_pt = engine.build_supergraph_q3(net, sol_ue, walk_m, flags, night=False)
        T_mat = engine.eval_transit_matrix_fast(G_pt, m_pt["E_off"])
        U_b = q2.zone_transit_time_7x7(T_mat, engine, stop_zone)
        od_c_cur, od_b_cur = od_c0.copy(), od_b0.copy()
        fp_iters, res_q = 0, 0.0
    else:
        omega, bet_m, phi_occ = p["omega"], p["bet_m"], p["phi_occ"]
        od_c_int0 = od_c0[np.ix_(q2.INTERNAL_Z_IDX, q2.INTERNAL_Z_IDX)]
        N_pax = phi_occ * od_c_int0 + od_b0
        p_b0 = np.where(N_pax > 1e-9, od_b0 / np.maximum(N_pax, 1e-9), 0.0)

        od_c_cur, od_b_cur = od_c0.copy(), od_b0.copy()
        sol_ue = walk_m = G_pt = m_pt = T_mat = U_b = None
        fp_iters, res_q = 0, 0.0

        for it in range(1, 10):
            fp_iters = it
            sol_ue = net.solve_ue(od_c_cur, tol=1e-4, max_iter=500)
            rho_p0 = align_rho_to_p0(sol_ue)
            walk_m = engine.compute_walk_adj_q3(rho_p0, flags["stitches"], flags["use_w1"], flags["use_wb_walk"], rho_tol=0.03)
            G_pt, m_pt = engine.build_supergraph_q3(net, sol_ue, walk_m, flags, night=False)
            T_mat = engine.eval_transit_matrix_fast(G_pt, m_pt["E_off"])
            U_b = q2.zone_transit_time_7x7(T_mat, engine, stop_zone)
            U_c = sol_ue["od_time"][np.ix_(q2.INTERNAL_Z_IDX, q2.INTERNAL_Z_IDX)]

            e_b = np.exp(np.clip(-bet_m * (U_b - U_b0), -15.0, 15.0))
            e_c = np.exp(np.clip(-bet_m * (U_c - U_c0), -15.0, 15.0))
            p_b_hat = (p_b0 * e_b) / np.maximum(p_b0 * e_b + (1.0 - p_b0) * e_c, 1e-12)
            np.fill_diagonal(p_b_hat, np.diag(p_b0))

            od_b_hat = np.where(N_pax > 0, N_pax * p_b_hat, 0.0)
            np.fill_diagonal(od_b_hat, np.diag(od_b0))
            od_c_int_hat = np.maximum(0.0, (N_pax - od_b_hat) / phi_occ)
            np.fill_diagonal(od_c_int_hat, np.diag(od_c_int0))

            od_c_hat = od_c0.copy()
            od_c_hat[np.ix_(q2.INTERNAL_Z_IDX, q2.INTERNAL_Z_IDX)] = od_c_int_hat

            od_b_next = (1.0 - omega) * od_b_cur + omega * od_b_hat
            od_c_next = (1.0 - omega) * od_c_cur + omega * od_c_hat
            res_q = float(np.max(np.abs(od_b_next - od_b_cur)))
            od_b_cur, od_c_cur = od_b_next, od_c_next
            print(f"    [{scenario}] FP it={it}: res_q={res_q:.3f} pax/h, shift={float(np.sum(od_b_cur - od_b0)):+.1f} pax/h", flush=True)
            if it >= 2 and res_q < 0.5:
                break
        # Final exact walk pass at tight 5e-4 tolerance on converged road state
        walk_m = engine.compute_walk_adj_q3(rho_p0, flags["stitches"], flags["use_w1"], flags["use_wb_walk"], rho_tol=5e-4)
        G_pt, m_pt = engine.build_supergraph_q3(net, sol_ue, walk_m, flags, night=False)
        T_mat = engine.eval_transit_matrix_fast(G_pt, m_pt["E_off"])
        U_b = q2.zone_transit_time_7x7(T_mat, engine, stop_zone)

    # Exact 2-Player Shapley Orthogonal Welfare Decomposition: I2 (Bus-only) + I4 (Walk-only) == Total Transit RoH!
    q_bar = 0.5 * (od_b0 + od_b_cur)
    tot_pt_sav = float(np.sum(q_bar * (U_b0 - U_b)))
    if scenario == "P0":
        i2_bus_sav, i4_walk_sav = 0.0, 0.0
    else:
        flags_0 = engine.scenario_flags("P0")
        # Hybrid (w_m, b_0): scenario m walk network + P0 bus network
        G_wm_b0, m_hb1 = engine.build_supergraph_q3(net_p0, sol_p0, walk_m, flags_0, night=False)
        U_wm_b0 = q2.zone_transit_time_7x7(engine.eval_transit_matrix_fast(G_wm_b0, m_hb1["E_off"]), engine, stop_zone)
        # Hybrid (w_0, b_m): P0 walk network + scenario m bus network
        G_w0_bm, m_hb2 = engine.build_supergraph_q3(net, sol_ue, walk_adj_0, flags, night=False)
        U_w0_bm = q2.zone_transit_time_7x7(engine.eval_transit_matrix_fast(G_w0_bm, m_hb2["E_off"]), engine, stop_zone)

        W_wm_b0 = float(np.sum(q_bar * (U_b0 - U_wm_b0)))
        W_w0_bm = float(np.sum(q_bar * (U_b0 - U_w0_bm)))
        i4_walk_sav = 0.5 * (W_wm_b0 + (tot_pt_sav - W_w0_bm))
        i2_bus_sav  = 0.5 * (W_w0_bm + (tot_pt_sav - W_wm_b0))

    # Car Rule-of-Half delay & TSTT
    phi_occ = p["phi_occ"]
    tstt_vh = float(np.dot(sol_ue["x"], sol_ue["t"]) / 60.0)
    tstt_0_vh = float(np.dot(sol_p0["x"], sol_p0["t"]) / 60.0)
    dtstt_vh = tstt_vh - tstt_0_vh
    car_roh_add = float(phi_occ * np.sum(0.5 * (od_c0 + od_c_cur) * (sol_ue["od_time"] - sol_p0["od_time"])))
    net_welfare_pm = tot_pt_sav - car_roh_add

    # Citywide & Regional Accessibility + Gini
    city_idx = np.where(engine.city_mask)[0]
    all_s_idx = np.arange(engine.Ns)
    wd_all = np.maximum(engine.Rider_Off[all_s_idx], 0.0)
    T_city = T_mat[np.ix_(city_idx, all_s_idx)].astype(np.float64)
    fin = np.isfinite(T_city)
    A_city = np.where(fin, np.exp(-p["bet_a"] * np.where(fin, T_city, 0.0)), 0.0) @ wd_all
    O_city = engine.Rider_On[city_idx]
    G_val, lx, ly = q2.weighted_gini(A_city, O_city)
    A_city_mean = float(np.average(A_city, weights=np.maximum(O_city, 1.0)))
    A_city0_mean = float(np.average(A_city0, weights=np.maximum(O_city, 1.0)))
    wb_in_city = engine.wb_full_mask[city_idx]
    sb_in_city = engine.sb_mask[city_idx]
    A_wb_mean = float(np.average(A_city[wb_in_city], weights=np.maximum(O_city[wb_in_city], 1.0)))
    A_sb_mean = float(np.average(A_city[sb_in_city], weights=np.maximum(O_city[sb_in_city], 1.0)))

    # Key OD pair door-to-door transit times (West Balt & South Balt -> CBD, JHH, UMMC, East Port)
    wb_idx = np.where(engine.wb_full_mask)[0]
    sb_idx = np.where(engine.sb_mask)[0]
    ep_idx = np.where(engine.ep_mask)[0]
    jhh_t = engine.Ns + engine.anchor_names.index("JHH")
    ummc_t = engine.Ns + engine.anchor_names.index("UMMC")
    cbd_t = engine.Ns + engine.anchor_names.index("CBD")

    def od_mean(origs, dests, dw):
        sub = T_mat[np.ix_(origs, dests)].astype(np.float64)
        ok = np.isfinite(sub)
        wo = np.maximum(engine.Rider_On[origs], 1.0)
        W = wo[:, None] * dw[None, :] * ok
        return float(np.sum(np.where(ok, sub, 0.0) * W) / max(W.sum(), 1e-9))

    wd_ep = np.maximum(engine.Rider_Off[ep_idx], 1.0)
    t_wb_cbd  = od_mean(wb_idx, [cbd_t], np.array([1.0]))
    t_wb_jhh  = od_mean(wb_idx, [jhh_t], np.array([1.0]))
    t_wb_ummc = od_mean(wb_idx, [ummc_t], np.array([1.0]))
    t_wb_ep   = od_mean(wb_idx, ep_idx, wd_ep)
    t_sb_cbd  = od_mean(sb_idx, [cbd_t], np.array([1.0]))
    t_sb_ep   = od_mean(sb_idx, ep_idx, wd_ep)
    t_marc_cbd = od_mean(np.where(engine.marc_mask)[0], [cbd_t], np.array([1.0]))

    # Symmetric Residential Cut-Through Spillover (P1-3: WB + SB 1,921 residential edges!)
    p0_flow_map = {(int(net_p0.u_osm[e]), int(net_p0.v_osm[e])): float(sol_p0["x"][e]) for e in range(net_p0.M)}
    dvkt_res_all, dvkt_res_wb, dvkt_res_sb = 0.0, 0.0, 0.0
    for e in range(net.M):
        if net.is_res_all[e]:
            uv = (int(net.u_osm[e]), int(net.v_osm[e]))
            dv = max(0.0, float(sol_ue["x"][e]) - p0_flow_map.get(uv, 0.0))
            val = (net.length_m[e] / 1000.0) * dv
            dvkt_res_all += val
            if net.is_wb_res[e]:
                dvkt_res_wb += val
            if net.is_sb_res[e]:
                dvkt_res_sb += val

    # Fixed 200m Union-Grid Acoustics (P1-2)
    E_gm = eval_grid_acoustics(net, sol_ue, fixed_cells, p)
    dL_cells = 10.0 * np.log10((E_gm + p["E_bg"]) / (E_g0 + p["E_bg"]))
    i10_noise_drop = float(-np.mean(dL_cells))

    # Facility-Weighted KSI SRI + Intersection Conflict (P1-1)
    sri_m = compute_sri_safety(net, sol_ue, engine, scenario, p)
    i6_sri_drop = sri_0["sri_total"] - sri_m["sri_total"]

    # Signed Unclipped Trauma Center Response Time (P2-4)
    tr_city, tr_wb = compute_trauma_access(net, sol_ue, bs_df)
    i8_trauma_gain = trauma_0[0] - tr_city

    # Night Exposure & CPTED PSI / Gentrification DPI (Rule-of-Half consistent demand weighting!)
    nt_m = compute_night_and_psi_dpi(engine, net, sol_ue, walk_m, flags, A_city, A_city0, od_b_cur, stop_zone, scenario)
    i7_night_drop = float(np.sum(0.18 * 0.5 * (od_b0 + od_b_cur) * (night_0["U_nt"] - nt_m["U_nt"])))

    # PDR diagnostic
    pdr_m = pdr_0 if not flags["stitches"] else engine.compute_pdr(flags["stitches"])

    # Construction-phase Two-Stage Staged Half-Width vs Full Closure (P2-3)
    if scenario == "P0":
        dtstt_con_full, dtstt_con_phased, d_con_urban, d_con_q1 = 0.0, 0.0, 0.0, 0.0
    else:
        net_cf = Q3RoadNetwork(nd_df, meta, scenario=scenario, kb_mode=kb_mode, con_mode="full", p=p)
        sol_cf = net_cf.solve_ue(od_c0, tol=1e-4, max_iter=400)
        dtstt_con_full = max(0.0, float(np.dot(sol_cf["x"], sol_cf["t"]) / 60.0) - tstt_0_vh)

        net_pw = Q3RoadNetwork(nd_df, meta, scenario=scenario, kb_mode=kb_mode, con_mode="phased_west", p=p)
        net_pe = Q3RoadNetwork(nd_df, meta, scenario=scenario, kb_mode=kb_mode, con_mode="phased_east", p=p)
        sol_pw = net_pw.solve_ue(od_c0, tol=1e-4, max_iter=400)
        sol_pe = net_pe.solve_ue(od_c0, tol=1e-4, max_iter=400)
        d_pw = max(0.0, float(np.dot(sol_pw["x"], sol_pw["t"]) / 60.0) - tstt_0_vh)
        d_pe = max(0.0, float(np.dot(sol_pe["x"], sol_pe["t"]) / 60.0) - tstt_0_vh)
        dtstt_con_phased = 0.5 * (d_pw + d_pe)

        T_mo = T_CON_MONTHS[scenario]
        disc_sum = sum((1.0 + p["r_month"]) ** (-t) for t in range(1, T_mo + 1))
        d_con_urban = 1e-3 * dtstt_con_phased * (p["kappa_day"] * p["N_wd"]) * disc_sum
        d_con_q1    = 1e-3 * dtstt_con_phased * p["q1_peak_hr_mo"] * disc_sum

    capex = compute_closed_capex(scenario, engine, meta)
    ce_val = net_welfare_pm / max(capex["total_M"], 0.01) if capex["total_M"] > 0 else 0.0

    # Suburban West Auto Commuters (Z8 Arbutus + Z13 I-70 W -> Z4 Downtown CBD) & Z4 Tourist access
    z4_i = q1.ZONE_NAMES.index("Z4")
    z5_i = q1.ZONE_NAMES.index("Z5")
    z8_i = q1.ZONE_NAMES.index("Z8")
    z13_i = q1.ZONE_NAMES.index("Z13")
    t_suburb_west_car = float(
        (od_c0[z13_i, z4_i] * sol_ue["od_time"][z13_i, z4_i] + od_c0[z8_i, z4_i] * sol_ue["od_time"][z8_i, z4_i])
        / max(od_c0[z13_i, z4_i] + od_c0[z8_i, z4_i], 1.0)
    )
    t_wb_z5_cbd_car = float(sol_ue["od_time"][z5_i, z4_i])

    return {
        "scenario": scenario,
        "capex": capex,
        "S_land_ha": S_LAND_HA[scenario],
        "shift_pax_hr": round(float(np.sum(od_b_cur - od_b0)), 2),
        "fp_iters": fp_iters,
        "fp_res_q": round(res_q, 4),
        "A_city_mean": round(A_city_mean, 2),
        "dA_city": round(A_city_mean - A_city0_mean, 3),
        "A_wb_mean": round(A_wb_mean, 2),
        "A_sb_mean": round(A_sb_mean, 2),
        "Gini": round(G_val, 5),
        "dGini_1e3": round((q2.weighted_gini(A_city0, O_city)[0] - G_val) * 1000.0, 4),
        "tot_pt_sav_pm": round(tot_pt_sav, 2),
        "I2_bus_sav_pm": round(i2_bus_sav, 2),
        "I4_walk_sav_pm": round(i4_walk_sav, 2),
        "car_roh_add_pm": round(car_roh_add, 2),
        "net_welfare_pm": round(net_welfare_pm, 2),
        "CE_pm_per_M": round(ce_val, 2),
        "TSTT_vh": round(tstt_vh, 2),
        "dTSTT_vh": round(dtstt_vh, 3),
        "dVKT_res_all": round(dvkt_res_all, 2),
        "dVKT_res_wb": round(dvkt_res_wb, 2),
        "dVKT_res_sb": round(dvkt_res_sb, 2),
        "dNoise_drop_dB": round(i10_noise_drop, 4),
        "sri": sri_m,
        "dSRI_drop": round(i6_sri_drop, 3),
        "trauma_city_min": tr_city,
        "trauma_wb_min": tr_wb,
        "dTrauma_gain_min": round(i8_trauma_gain, 4),
        "night": nt_m,
        "dNight_drop_pm": round(i7_night_drop, 2),
        "pdr": pdr_m,
        "dPDR_drop": round(pdr_0["mean"] - pdr_m["mean"], 4),
        "t_wb_cbd": round(t_wb_cbd, 2),
        "t_wb_jhh": round(t_wb_jhh, 2),
        "t_wb_ummc": round(t_wb_ummc, 2),
        "t_wb_ep": round(t_wb_ep, 2),
        "t_sb_cbd": round(t_sb_cbd, 2),
        "t_sb_ep": round(t_sb_ep, 2),
        "t_marc_cbd": round(t_marc_cbd, 2),
        "t_suburb_west_car": round(t_suburb_west_car, 2),
        "t_wb_z5_cbd_car": round(t_wb_z5_cbd_car, 2),
        "con_full_peak_vh": round(dtstt_con_full, 2),
        "con_phased_peak_vh": round(dtstt_con_phased, 2),
        "D_con_1e3_vh": round(d_con_urban, 3),
        "D_con_q1ref_1e3_vh": round(d_con_q1, 3),
        # Exact 14 Atomic Indicators Vector
        "indicators": {
            "I1": A_city_mean - A_city0_mean,
            "I2": i2_bus_sav,
            "I3": float(np.sum(od_b_cur - od_b0)),
            "I4": i4_walk_sav,
            "I5": S_LAND_HA[scenario],
            "I6": i6_sri_drop,
            "I7": i7_night_drop,
            "I8": i8_trauma_gain,
            "I9": (q2.weighted_gini(A_city0, O_city)[0] - G_val) * 1000.0,
            "I10": i10_noise_drop,
            "I11": capex["total_M"],
            "I12": dtstt_vh,
            "I13": dvkt_res_all,
            "I14": d_con_urban,
        },
        "_A_city": A_city,
        "_lorenz_x": lx,
        "_lorenz_y": ly,
        "_net": net,
        "_sol_ue": sol_ue,
    }


# =============================================================================
# 6. SHRINKAGE-CRITIC + BOUNDED KL CROSS-ENTROPY + VIKOR + MONTE CARLO ENGINE
# =============================================================================
IND_META = [
    ("I1",  "dA_city",          "+", 0.10),
    ("I2",  "Bus_Saved_pm",     "+", 0.08),
    ("I3",  "ModeShift_pax",    "+", 0.06),
    ("I4",  "Walk_Saved_pm",    "+", 0.11),
    ("I5",  "Land_ha",          "+", 0.09),
    ("I6",  "dSRI_KSI_drop",    "+", 0.09),
    ("I7",  "dNight_Exp_drop",  "+", 0.08),
    ("I8",  "dTrauma_min",      "+", 0.05),
    ("I9",  "dGini_1e3",        "+", 0.08),
    ("I10", "dNoise_dB",        "+", 0.06),
    ("I11", "CapEx_M",          "-", 0.05),
    ("I12", "dTSTT_car_vh",     "-", 0.05),
    ("I13", "dVKT_res_km",      "-", 0.05),
    ("I14", "D_con_1e3_vh",     "-", 0.05),
]

# 5 Stakeholder-Specific Preference Weight Profiles (D1..D5 emphasis)
STAKEHOLDER_PROFILES = {
    "Resident_Default":   np.array([m[3] for m in IND_META], dtype=np.float64),
    "G1_Transit_Riders":  np.array([0.18, 0.18, 0.09, 0.10, 0.03, 0.06, 0.10, 0.03, 0.11, 0.02, 0.03, 0.02, 0.02, 0.03]),
    "G2_Walk_Safety":     np.array([0.07, 0.05, 0.04, 0.20, 0.10, 0.16, 0.16, 0.06, 0.06, 0.04, 0.02, 0.01, 0.02, 0.01]),
    "G4_Auto_Freight":    np.array([0.04, 0.04, 0.05, 0.03, 0.02, 0.08, 0.02, 0.08, 0.02, 0.02, 0.12, 0.24, 0.08, 0.16]),
    "City_Fiscal_Mayor":  np.array([0.10, 0.08, 0.06, 0.09, 0.09, 0.09, 0.07, 0.05, 0.08, 0.04, 0.11, 0.05, 0.04, 0.05]),
}


def run_vikor_evaluation(cand_list, res_dict, keep_codes=None, lam_shr=0.20, theta_obj=0.50,
                         nu=0.50, eps_w=1e-4, mc_draws=10000, seed=2025):
    if keep_codes is None:
        keep_codes = [m[0] for m in IND_META]
    sub_meta = [m for m in IND_META if m[0] in keep_codes]
    M = len(cand_list)
    J = len(sub_meta)
    DQ = 1.0 / max(M - 1, 1)

    X = np.zeros((M, J), dtype=np.float64)
    for i, cname in enumerate(cand_list):
        for j, (icode, _, _, _) in enumerate(sub_meta):
            X[i, j] = float(res_dict[cname]["indicators"][icode])

    # Min-Max normalization strictly over M candidates
    Z = np.zeros_like(X)
    for j, (_, _, pol, _) in enumerate(sub_meta):
        xmin, xmax = float(np.min(X[:, j])), float(np.max(X[:, j]))
        span = xmax - xmin
        if span < 1e-12:
            Z[:, j] = 1.0
        elif pol == "+":
            Z[:, j] = (X[:, j] - xmin) / span
        else:
            Z[:, j] = (xmax - X[:, j]) / span

    # Policy weights normalized to exact 1.0
    w_pol = np.array([m[3] for m in sub_meta], dtype=np.float64)
    w_pol /= w_pol.sum()

    # Fixed-Parameter Linear Correlation Shrinkage CRITIC
    sig = np.std(Z, axis=0, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        R_raw = np.corrcoef(Z, rowvar=False)
    R_raw = np.nan_to_num(R_raw, nan=0.0)
    np.fill_diagonal(R_raw, 1.0)
    R_shr = (1.0 - lam_shr) * R_raw + lam_shr * np.eye(J)
    C_info = sig * np.sum(1.0 - R_shr, axis=0)
    w_critic = C_info / max(float(np.sum(C_info)), 1e-12)

    # Shannon Entropy cross-check weights
    P_ent = (Z + 1e-6) / np.sum(Z + 1e-6, axis=0, keepdims=True)
    E_ent = -np.sum(P_ent * np.log(P_ent), axis=0) / math.log(M)
    d_ent = np.maximum(1.0 - E_ent, 1e-6)
    w_ent = d_ent / np.sum(d_ent)

    # Strictly positive floor + Minimum Cross-Entropy (KL Projection) geometric combination
    w_obj_safe = np.maximum(w_critic, eps_w)
    w_obj_safe /= w_obj_safe.sum()
    w_kl = np.power(w_obj_safe, theta_obj) * np.power(w_pol, 1.0 - theta_obj)
    w_kl /= w_kl.sum()

    def vikor_scores(w_vec, nu_val):
        regret_mat = (1.0 - Z) * w_vec[None, :]
        S = np.sum(regret_mat, axis=1)
        R = np.max(regret_mat, axis=1)
        s_star, s_minus = float(np.min(S)), float(np.max(S))
        r_star, r_minus = float(np.min(R)), float(np.max(R))
        qs = (S - s_star) / max(s_minus - s_star, 1e-12)
        qr = (R - r_star) / max(r_minus - r_star, 1e-12)
        Q = nu_val * qs + (1.0 - nu_val) * qr
        order = np.argsort(Q)
        ranks = np.empty(M, dtype=int)
        ranks[order] = np.arange(1, M + 1)
        adv = float(Q[order[1]] - Q[order[0]]) if M >= 2 else 1.0
        c1_ok = bool(adv >= DQ)
        c2_ok = bool(order[0] == int(np.argmin(S)) or order[0] == int(np.argmin(R)))
        comp_set = [cand_list[order[0]]]
        if not c1_ok:
            for k in range(1, M):
                if float(Q[order[k]] - Q[order[0]]) < DQ:
                    comp_set.append(cand_list[order[k]])
        elif not c2_ok and M >= 2:
            comp_set.append(cand_list[order[1]])
        return {"S": S, "R": R, "Q": Q, "ranks": ranks, "order": order,
                "adv": round(adv, 4), "DQ": round(DQ, 4), "C1_ok": c1_ok, "C2_ok": c2_ok,
                "winner": cand_list[order[0]], "compromise_set": comp_set}

    vk_kl  = vikor_scores(w_kl, nu)
    vk_pol = vikor_scores(w_pol, nu)
    vk_cri = vikor_scores(w_critic, nu)
    vk_ent = vikor_scores(w_ent, nu)

    # 10,000-draw Dirichlet Monte Carlo (Uniform Simplex & Policy-Centered Simplex)
    rng = np.random.default_rng(seed)
    W_unif = rng.dirichlet(np.ones(J), size=mc_draws)
    W_cent = rng.dirichlet(10.0 * w_kl, size=mc_draws)

    def batch_mc_win_rates(W_draws):
        D_mat = 1.0 - Z  # (M, J)
        S_all = W_draws @ D_mat.T  # (N, M)
        R_all = np.max(W_draws[:, None, :] * D_mat[None, :, :], axis=2)  # (N, M)
        s_min = np.min(S_all, axis=1, keepdims=True)
        s_max = np.max(S_all, axis=1, keepdims=True)
        r_min = np.min(R_all, axis=1, keepdims=True)
        r_max = np.max(R_all, axis=1, keepdims=True)
        Q_all = (nu * (S_all - s_min) / np.maximum(s_max - s_min, 1e-12)
                 + (1.0 - nu) * (R_all - r_min) / np.maximum(r_max - r_min, 1e-12))
        winners = np.argmin(Q_all, axis=1)
        top2 = np.argsort(Q_all, axis=1)[:, :2]
        win_pct = {cand_list[m]: round(100.0 * float(np.mean(winners == m)), 2) for m in range(M)}
        top2_pct = {cand_list[m]: round(100.0 * float(np.mean(np.any(top2 == m, axis=1))), 2) for m in range(M)}
        q_med = {cand_list[m]: round(float(np.median(Q_all[:, m])), 4) for m in range(M)}
        q_iqr = {cand_list[m]: [round(float(np.percentile(Q_all[:, m], 25)), 4),
                                round(float(np.percentile(Q_all[:, m], 75)), 4)] for m in range(M)}
        return win_pct, top2_pct, q_med, q_iqr

    unif_win, unif_top2, q_med_u, q_iqr_u = batch_mc_win_rates(W_unif)
    cent_win, cent_top2, q_med_c, q_iqr_c = batch_mc_win_rates(W_cent)

    # Nu sweep [0.0 .. 1.0]
    nu_grid = [round(0.05 * k, 2) for k in range(21)]
    nu_curves = {c: [] for c in cand_list}
    for nv in nu_grid:
        sc = vikor_scores(w_kl, nv)
        for idx_c, cname in enumerate(cand_list):
            nu_curves[cname].append(round(float(sc["Q"][idx_c]), 4))

    return {
        "candidates": cand_list,
        "indicators": [m[0] for m in sub_meta],
        "X": X, "Z": Z,
        "weights": {
            "policy": np.round(w_pol, 5).tolist(),
            "critic_shr": np.round(w_critic, 5).tolist(),
            "entropy": np.round(w_ent, 5).tolist(),
            "kl_combined": np.round(w_kl, 5).tolist(),
        },
        "vikor_kl": vk_kl,
        "vikor_policy": vk_pol,
        "vikor_critic": vk_cri,
        "vikor_entropy": vk_ent,
        "mc_uniform_win_pct": unif_win,
        "mc_uniform_top2_pct": unif_top2,
        "mc_centered_win_pct": cent_win,
        "mc_centered_top2_pct": cent_top2,
        "mc_centered_q_median": q_med_c,
        "mc_centered_q_iqr": q_iqr_c,
        "nu_grid": nu_grid,
        "nu_curves": nu_curves,
    }


# =============================================================================
# 7. MAIN EXECUTION & AUDIT TABLE EXPORT
# =============================================================================
def main():
    t_start = time.time()
    print("=" * 78)
    print("2025 ICM Problem D — Question 3 v3.2 Solver (Unbiased M=6 Citywide Pool)")
    print("=" * 78)

    nd_df = pd.read_csv(os.path.join(DATA_DIR, "nodes_drive_clean.csv"), low_memory=False)
    ed_df = pd.read_csv(os.path.join(DATA_DIR, "edges_drive_clean.csv"), low_memory=False)
    nw_df = pd.read_csv(os.path.join(DATA_DIR, "nodes_walk_city_clean.csv"), low_memory=False)
    ew_df = pd.read_csv(os.path.join(DATA_DIR, "edges_walk_city_clean.csv"), low_memory=False)
    bs_df = pd.read_csv(os.path.join(DATA_DIR, "bus_stops_clean.csv"), low_memory=False)
    br_df = pd.read_csv(os.path.join(DATA_DIR, "bus_routes_clean.csv"), low_memory=False)
    od_df = pd.read_csv(os.path.join(Q1_RES, "od_matrix_P1_calibrated.csv"), index_col=0)
    od_c0 = od_df.loc[q1.ZONE_NAMES, q1.ZONE_NAMES].to_numpy(np.float64)

    print("[Step 1] Preparing symmetric WB+SB residential subgraphs & corridor geometry...")
    meta = prepare_corridor_metadata(nd_df, ed_df, nw_df, ew_df, bs_df, br_df)
    wb_res_cnt = int(meta["ed_work"]["is_wb_res"].sum())
    sb_res_cnt = int(meta["ed_work"]["is_sb_res"].sum())
    print(f"  Added symmetric residential edges: WB={wb_res_cnt}, SB={sb_res_cnt}, Total={wb_res_cnt+sb_res_cnt}")
    print(f"  BRT segment stats (EB_km, WB_km, ge2_km, lt2_km): {meta['brt_seg_stats']}")

    print("[Step 2] Solving unified P0 baseline (Key Bridge s=1 collapsed + 1,921 residential edges)...")
    net_p0 = Q3RoadNetwork(nd_df, meta, scenario="P0", kb_mode="closed")
    sol_p0 = net_p0.solve_ue(od_c0, tol=1e-4, max_iter=500)
    print(f"  P0 Road UE: N={net_p0.N}, M={net_p0.M}, TSTT={np.dot(sol_p0['x'], sol_p0['t'])/60.0:.1f} veh-hr, rel_gap={sol_p0['rel_gap']:.6f}")

    engine = Q3TransitEngine(nd_df, nw_df, ew_df, bs_df, net_p0, meta, Q3_PARAMS)
    print(f"  C6 WB Spine 500m sidewalks: {int(engine.wb_w_edge_mask.sum())} edges ({engine.wb_w_cl_km:.2f} cl-km)")

    stop_zone = q2.map_city_stops_to_7zones(engine, meta["m1"])
    rho_p0 = sol_p0["x"] / net_p0.cap
    flags_p0 = engine.scenario_flags("P0")
    walk_adj_0 = engine.compute_walk_adj_q3(rho_p0, flags_p0["stitches"], False, False)
    G_pt0, m_pt0 = engine.build_supergraph_q3(net_p0, sol_p0, walk_adj_0, flags_p0, night=False)
    T_mat0 = engine.eval_transit_matrix_fast(G_pt0, m_pt0["E_off"])
    U_b0 = q2.zone_transit_time_7x7(T_mat0, engine, stop_zone)
    U_c0 = sol_p0["od_time"][np.ix_(q2.INTERNAL_Z_IDX, q2.INTERNAL_Z_IDX)]

    K_b, eta_tr = Q3_PARAMS["K_b"], Q3_PARAMS["eta_tr"]
    P_vec = np.array([engine.Rider_On[stop_zone == z].sum() * K_b / eta_tr for z in q2.INTERNAL_ZONES])
    A_raw = np.array([engine.Rider_Off[stop_zone == z].sum() * K_b / eta_tr for z in q2.INTERNAL_ZONES])
    A_vec = A_raw * (P_vec.sum() / max(A_raw.sum(), 1e-9))
    od_b0 = q2.furness_gravity_7x7(P_vec, A_vec, U_b0, bet_g=0.05)

    city_idx = np.where(engine.city_mask)[0]
    wd_all = np.maximum(engine.Rider_Off, 0.0)
    T_c0 = T_mat0[np.ix_(city_idx, np.arange(engine.Ns))].astype(np.float64)
    fin0 = np.isfinite(T_c0)
    A_city0 = np.where(fin0, np.exp(-Q3_PARAMS["bet_a"] * np.where(fin0, T_c0, 0.0)), 0.0) @ wd_all

    fixed_cells = build_fixed_acoustic_grid(net_p0, meta["corr_tree"])
    E_g0 = eval_grid_acoustics(net_p0, sol_p0, fixed_cells, Q3_PARAMS)
    sri_0 = compute_sri_safety(net_p0, sol_p0, engine, "P0", Q3_PARAMS)
    trauma_0 = compute_trauma_access(net_p0, sol_p0, bs_df)
    night_0 = compute_night_and_psi_dpi(engine, net_p0, sol_p0, walk_adj_0, flags_p0, A_city0, A_city0, od_b0, stop_zone, "P0")
    pdr_0 = engine.compute_pdr(set())
    print(f"  P0 Baselines: Acoustic cells |G|={len(fixed_cells)}, SRI_0={sri_0['sri_total']}, "
          f"Trauma_0={trauma_0[0]:.3f}m, PDR_0={pdr_0['mean']:.4f}")

    # Solve P0 + M=6 Candidates (C1..C6)
    cand_pool = ["C1", "C2", "C3", "C4", "C5", "C6"]
    res_all = {}
    for sc in ["P0"] + cand_pool:
        print(f"[Step 3] Solving {sc} (coupled Logit <-> BFW-UE + Shapley I2/I4 + 3c + Safety)...")
        res_all[sc] = solve_q3_candidate(
            sc, nd_df, bs_df, meta, engine, net_p0, sol_p0, walk_adj_0,
            U_b0, U_c0, od_c0, od_b0, stop_zone, A_city0, E_g0, fixed_cells,
            sri_0, trauma_0, night_0, pdr_0, kb_mode="closed", coupled=True
        )
        r = res_all[sc]
        print(f"  -> {sc}: CapEx=${r['capex']['total_M']:.2f}M, I2_Bus={r['I2_bus_sav_pm']:+.1f}, "
              f"I4_Walk={r['I4_walk_sav_pm']:+.1f}, NetWelf={r['net_welfare_pm']:+.1f} (CE={r['CE_pm_per_M']:.1f}), "
              f"dSRI={r['dSRI_drop']:+.2f}, dVKT_res={r['dVKT_res_all']:.1f}, dGini_1e3={r['dGini_1e3']:+.3f}")

    # Also test C2 & C6 WITHOUT residential traffic calming to prove calming efficacy for 3c!
    print("[Step 3b] Auditing residential cut-through spillover WITHOUT traffic calming...")
    no_calm_vkt = {}
    p0_fmap = {(int(net_p0.u_osm[e]), int(net_p0.v_osm[e])): float(sol_p0["x"][e]) for e in range(net_p0.M)}
    for sc_nc in ("C2", "C6"):
        net_nc = Q3RoadNetwork(nd_df, meta, scenario=sc_nc, kb_mode="closed", enable_calming=False)
        sol_nc = net_nc.solve_ue(od_c0, tol=1e-4, max_iter=400)
        vkt_nc = sum(
            (net_nc.length_m[e] / 1000.0) * max(0.0, float(sol_nc["x"][e]) - p0_fmap.get((int(net_nc.u_osm[e]), int(net_nc.v_osm[e])), 0.0))
            for e in range(net_nc.M) if net_nc.is_wb_res[e]
        )
        no_calm_vkt[sc_nc] = round(float(vkt_nc), 2)
    print(f"  WB residential cut-through without vs with calming: C2 {no_calm_vkt['C2']} -> {res_all['C2']['dVKT_res_wb']} veh-km/h; "
          f"C6 {no_calm_vkt['C6']} -> {res_all['C6']['dVKT_res_wb']} veh-km/h")

    # Step 4: Multi-Criteria Evaluation (14 / 13 / 11 Nested Ablations x M=6 Full & M=5 Leave-C5-Out)
    print("[Step 4] Running Shrinkage-CRITIC + KL Cross-Entropy + VIKOR + 10,000-draw Dirichlet...")
    codes_14 = [m[0] for m in IND_META]
    codes_13 = [c for c in codes_14 if c != "I5"]
    codes_11 = [c for c in codes_14 if c not in ("I5", "I10", "I13")]

    ev_14_m6 = run_vikor_evaluation(cand_pool, res_all, keep_codes=codes_14)
    ev_13_m6 = run_vikor_evaluation(cand_pool, res_all, keep_codes=codes_13)
    ev_11_m6 = run_vikor_evaluation(cand_pool, res_all, keep_codes=codes_11)
    cand_m5  = ["C1", "C2", "C3", "C4", "C6"]  # P1-4 Leave-C5-Out decoy-effect check
    ev_14_m5 = run_vikor_evaluation(cand_m5, res_all, keep_codes=codes_14, lam_shr=0.25)
    ev_11_m5 = run_vikor_evaluation(cand_m5, res_all, keep_codes=codes_11, lam_shr=0.25)

    print(f"  [14-Ind M=6] Winner={ev_14_m6['vikor_kl']['winner']} (Q={np.round(ev_14_m6['vikor_kl']['Q'],3).tolist()}), "
          f"adv={ev_14_m6['vikor_kl']['adv']} vs DQ={ev_14_m6['vikor_kl']['DQ']}, C1_ok={ev_14_m6['vikor_kl']['C1_ok']}, "
          f"MC_Unif_Win%={ev_14_m6['mc_uniform_win_pct']}")
    print(f"  [13-Ind M=6] Winner={ev_13_m6['vikor_kl']['winner']} (Q={np.round(ev_13_m6['vikor_kl']['Q'],3).tolist()})")
    print(f"  [11-Ind M=6] Winner={ev_11_m6['vikor_kl']['winner']} (Q={np.round(ev_11_m6['vikor_kl']['Q'],3).tolist()})")
    print(f"  [14-Ind M=5 Leave-C5-Out] Winner={ev_14_m5['vikor_kl']['winner']} (Q={np.round(ev_14_m5['vikor_kl']['Q'],3).tolist()}), "
          f"adv={ev_14_m5['vikor_kl']['adv']} vs DQ={ev_14_m5['vikor_kl']['DQ']}")

    # Stakeholder-specific VIKOR rankings
    sh_rankings = {}
    Z_14 = ev_14_m6["Z"]
    for pname, w_prof in STAKEHOLDER_PROFILES.items():
        w_p = w_prof / w_prof.sum()
        reg = (1.0 - Z_14) * w_p[None, :]
        S_p = np.sum(reg, axis=1)
        R_p = np.max(reg, axis=1)
        Q_p = (0.5 * (S_p - S_p.min()) / max(S_p.max() - S_p.min(), 1e-12)
               + 0.5 * (R_p - R_p.min()) / max(R_p.max() - R_p.min(), 1e-12))
        ord_p = np.argsort(Q_p)
        sh_rankings[pname] = {
            "ranking": [cand_pool[i] for i in ord_p],
            "Q": {cand_pool[i]: round(float(Q_p[i]), 4) for i in range(len(cand_pool))},
        }

    # Sensitivity sweeps on eta_int in [0.12, 0.50] (P1-1) & gamma_c in [2.5, 4.0]
    sens_records = []
    for eta_test in (0.12, 0.25, 0.38, 0.50):
        p_t = dict(Q3_PARAMS); p_t["eta_int"] = eta_test
        s0_t = compute_sri_safety(net_p0, sol_p0, engine, "P0", p_t)["sri_total"]
        tmp_res = {c: {"indicators": dict(res_all[c]["indicators"])} for c in cand_pool}
        for c in cand_pool:
            sm_t = compute_sri_safety(res_all[c]["_net"], res_all[c]["_sol_ue"], engine, c, p_t)["sri_total"]
            tmp_res[c]["indicators"]["I6"] = s0_t - sm_t
        ev_t = run_vikor_evaluation(cand_pool, tmp_res, keep_codes=codes_14, mc_draws=1000)
        sens_records.append({
            "Factor": f"eta_int={eta_test:.2f}",
            "Top1": ev_t["vikor_kl"]["winner"],
            "Adv_dQ": ev_t["vikor_kl"]["adv"],
            "C6_dSRI": round(tmp_res["C6"]["indicators"]["I6"], 2),
            "C1_dSRI": round(tmp_res["C1"]["indicators"]["I6"], 2),
            "Q_C6": round(float(ev_t["vikor_kl"]["Q"][cand_pool.index("C6")]), 4),
            "Q_C1": round(float(ev_t["vikor_kl"]["Q"][cand_pool.index("C1")]), 4),
        })
    for gam_test in (2.5, 3.0, 3.5, 4.0):
        p_t = dict(Q3_PARAMS); p_t["gamma_c"] = gam_test
        s0_t = compute_sri_safety(net_p0, sol_p0, engine, "P0", p_t)["sri_total"]
        tmp_res = {c: {"indicators": dict(res_all[c]["indicators"])} for c in cand_pool}
        for c in cand_pool:
            sm_t = compute_sri_safety(res_all[c]["_net"], res_all[c]["_sol_ue"], engine, c, p_t)["sri_total"]
            tmp_res[c]["indicators"]["I6"] = s0_t - sm_t
        ev_t = run_vikor_evaluation(cand_pool, tmp_res, keep_codes=codes_14, mc_draws=1000)
        sens_records.append({
            "Factor": f"gamma_c={gam_test:.1f}",
            "Top1": ev_t["vikor_kl"]["winner"],
            "Adv_dQ": ev_t["vikor_kl"]["adv"],
            "C6_dSRI": round(tmp_res["C6"]["indicators"]["I6"], 2),
            "C1_dSRI": round(tmp_res["C1"]["indicators"]["I6"], 2),
            "Q_C6": round(float(ev_t["vikor_kl"]["Q"][cand_pool.index("C6")]), 4),
            "Q_C1": round(float(ev_t["vikor_kl"]["Q"][cand_pool.index("C1")]), 4),
        })

    # Step 5: Solve Citywide Orthogonal Synergy S_12 (C1 + Top West Project C6)
    print("[Step 5] Solving S_12 Citywide Cross-Corridor Synergy (Project I + Project II)...")
    res_all["S_12"] = solve_q3_candidate(
        "S_12", nd_df, bs_df, meta, engine, net_p0, sol_p0, walk_adj_0,
        U_b0, U_c0, od_c0, od_b0, stop_zone, A_city0, E_g0, fixed_cells,
        sri_0, trauma_0, night_0, pdr_0, kb_mode="closed", coupled=True
    )
    rs12 = res_all["S_12"]
    print(f"  -> S_12: CapEx=${rs12['capex']['total_M']:.2f}M, NetWelf={rs12['net_welfare_pm']:+.1f} pm/h "
          f"(vs C1+C6 sum {res_all['C1']['net_welfare_pm']+res_all['C6']['net_welfare_pm']:+.1f}), Gini={rs12['Gini']:.5f}")

    # Step 6: Key Bridge Rebuilt (s=0, kb_mode="open") Cross-Check on P0 vs Top Contenders
    print("[Step 6] Cross-checking Key Bridge Rebuilt (s=0) stability...")
    net_p0_s0 = Q3RoadNetwork(nd_df, meta, scenario="P0", kb_mode="open")
    sol_p0_s0 = net_p0_s0.solve_ue(od_c0, tol=1e-4, max_iter=400)
    s0_check = {}
    for sc_chk in ("C1", "C4", "C6"):
        net_ck = Q3RoadNetwork(nd_df, meta, scenario=sc_chk, kb_mode="open")
        sol_ck = net_ck.solve_ue(od_c0, tol=1e-4, max_iter=400)
        dtstt_s0 = float(np.dot(sol_ck["x"], sol_ck["t"]) - np.dot(sol_p0_s0["x"], sol_p0_s0["t"])) / 60.0
        s0_check[sc_chk] = {"dTSTT_s0_vh": round(dtstt_s0, 3)}
    print(f"  Key Bridge Rebuilt (s=0) road dTSTT check: {s0_check}")

    # =========================================================================
    # EXPORT CSV AUDIT TABLES & MASTER JSON
    # =========================================================================
    # 0. htn_graph_surgery_audit.csv
    surg_rows = []
    for uv, lbl in [
        (E_HTN_WB_E, "HTN_WB_East"), (E_HTN_WB_W, "HTN_WB_West"), (E_HTN_WB_RAMP, "HTN_WB_OnRamp"),
        (E_HTN_EB_W, "HTN_EB_West"), (E_HTN_EB_E, "HTN_EB_East"), (E_HTN_EB_RAMP, "HTN_EB_OffRamp"),
    ]:
        ei = net_p0.uv_to_eidx[uv]
        fl = float(sol_p0["x"][ei])
        surg_rows.append({
            "Category": "Removed_HTN_Edge", "ID": lbl, "u": uv[0], "v": uv[1],
            "Length_m": round(float(net_p0.length_m[ei]), 1),
            "Cap_P0": float(net_p0.cap[ei]), "P0_Flow_vehh": round(fl, 1),
            "P0_VC": round(fl / net_p0.cap[ei], 3),
            "Audit_Note": "MDOT B240040 peak dir=1,116 veh/h; Exit4 ramps S2009240049/50=650/568 veh/h"
        })
    for scode, slbl, un, vs, is_d in STITCH_PAIRS:
        surg_rows.append({
            "Category": "Drive_Walk_Stitch" if is_d else "Walk_Greenway_Stitch",
            "ID": scode, "u": un, "v": vs,
            "Length_m": round(haversine_m(meta["wxy"][un], meta["wxy"][vs]), 1),
            "Cap_P0": 0.0, "P0_Flow_vehh": 0.0, "P0_VC": 0.0, "Audit_Note": slbl
        })
    pd.DataFrame(surg_rows).to_csv(os.path.join(RES_DIR, "htn_graph_surgery_audit.csv"), index=False)

    # 1. table1_citywide_candidates.csv
    t1_rows = []
    for sc in ["P0"] + cand_pool + ["S_12"]:
        r = res_all[sc]
        t1_rows.append({
            "Scenario": sc,
            "CapEx_M": r["capex"]["total_M"],
            "Land_ha": r["S_land_ha"],
            "dA_city": r["dA_city"],
            "I2_Bus_Saved_pm": r["I2_bus_sav_pm"],
            "I4_Walk_Saved_pm": r["I4_walk_sav_pm"],
            "Shift_Pax_Hr": r["shift_pax_hr"],
            "WB_CBD_Min": r["t_wb_cbd"],
            "WB_JHH_Min": r["t_wb_jhh"],
            "WB_EP_Min": r["t_wb_ep"],
            "SB_EP_Min": r["t_sb_ep"],
            "PDR_HTN": r["pdr"]["mean"],
            "Gini": r["Gini"],
            "dGini_1e3": r["dGini_1e3"],
            "Net_Welfare_pm": r["net_welfare_pm"],
            "CE_pm_per_M": r["CE_pm_per_M"],
            "dTSTT_Car_vh": r["dTSTT_vh"],
        })
    pd.DataFrame(t1_rows).to_csv(os.path.join(RES_DIR, "table1_citywide_candidates.csv"), index=False)

    # 2. table2_stakeholders_3ab.csv (Explicit G1-G5 + Suburban Commuters & Tourists P2-4)
    p0 = res_all["P0"]
    west_best = ev_14_m6["vikor_kl"]["winner"] if ev_14_m6["vikor_kl"]["winner"] != "C1" else "C6"
    rw = res_all[west_best]
    rc1 = res_all["C1"]
    t2_rows = [
        {"Group": "G1a West Balt. Transit Residents (307 stops -> CBD)", "Unit": "min",
         "P0_Base": p0["t_wb_cbd"], "C1_South": rc1["t_wb_cbd"], f"{west_best}_West": rw["t_wb_cbd"],
         "S_12_Synergy": rs12["t_wb_cbd"], "Delta_West_Pct": round(100.0 * (rw["t_wb_cbd"] - p0["t_wb_cbd"]) / p0["t_wb_cbd"], 2)},
        {"Group": "G1b South Balt. Transit Residents (126 stops -> East Port)", "Unit": "min",
         "P0_Base": p0["t_sb_ep"], "C1_South": rc1["t_sb_ep"], f"{west_best}_West": rw["t_sb_ep"],
         "S_12_Synergy": rs12["t_sb_ep"], "Delta_West_Pct": round(100.0 * (rw["t_sb_ep"] - p0["t_sb_ep"]) / p0["t_sb_ep"], 2)},
        {"Group": "G2a Cross-Trench Pedestrians (Walk Detour Ratio PDR)", "Unit": "ratio",
         "P0_Base": p0["pdr"]["mean"], "C1_South": rc1["pdr"]["mean"], f"{west_best}_West": rw["pdr"]["mean"],
         "S_12_Synergy": rs12["pdr"]["mean"], "Delta_West_Pct": round(100.0 * (rw["pdr"]["mean"] - p0["pdr"]["mean"]) / p0["pdr"]["mean"], 2)},
        {"Group": "G2b Night Unsheltered & Arterial Exposure Saved (RoH)", "Unit": "pax-min/h",
         "P0_Base": 0.0, "C1_South": rc1["dNight_drop_pm"],
         f"{west_best}_West": rw["dNight_drop_pm"], "S_12_Synergy": rs12["dNight_drop_pm"],
         "Delta_West_Pct": round(100.0 * rw["dNight_drop_pm"] / max(p0["night"]["E_night_pm"], 1.0), 2)},
        {"Group": "G3a Hospital Workers (West Balt. -> JHH / UMMC avg)", "Unit": "min",
         "P0_Base": round(0.5 * (p0["t_wb_jhh"] + p0["t_wb_ummc"]), 2),
         "C1_South": round(0.5 * (rc1["t_wb_jhh"] + rc1["t_wb_ummc"]), 2),
         f"{west_best}_West": round(0.5 * (rw["t_wb_jhh"] + rw["t_wb_ummc"]), 2),
         "S_12_Synergy": round(0.5 * (rs12["t_wb_jhh"] + rs12["t_wb_ummc"]), 2),
         "Delta_West_Pct": round(100.0 * (0.5 * (rw["t_wb_jhh"] + rw["t_wb_ummc"]) - 0.5 * (p0["t_wb_jhh"] + p0["t_wb_ummc"])) / (0.5 * (p0["t_wb_jhh"] + p0["t_wb_ummc"])), 2)},
        {"Group": "G3b EMS Level-I Trauma Peak Auto Response (Citywide Signed)", "Unit": "min",
         "P0_Base": p0["trauma_city_min"], "C1_South": rc1["trauma_city_min"],
         f"{west_best}_West": rw["trauma_city_min"], "S_12_Synergy": rs12["trauma_city_min"],
         "Delta_West_Pct": round(100.0 * (rw["trauma_city_min"] - p0["trauma_city_min"]) / p0["trauma_city_min"], 2)},
        {"Group": "G4a West Suburban Auto Commuters (I-70/Arbutus Z8,Z13 -> CBD)", "Unit": "min",
         "P0_Base": p0["t_suburb_west_car"], "C1_South": rc1["t_suburb_west_car"],
         f"{west_best}_West": rw["t_suburb_west_car"], "S_12_Synergy": rs12["t_suburb_west_car"],
         "Delta_West_Pct": round(100.0 * (rw["t_suburb_west_car"] - p0["t_suburb_west_car"]) / p0["t_suburb_west_car"], 2)},
        {"Group": "G4b Suburban MARC Rail-to-CBD Multimodal Commuters (MARC_WB -> CBD)", "Unit": "min",
         "P0_Base": p0["t_marc_cbd"], "C1_South": rc1["t_marc_cbd"],
         f"{west_best}_West": rw["t_marc_cbd"], "S_12_Synergy": rs12["t_marc_cbd"],
         "Delta_West_Pct": round(100.0 * (rw["t_marc_cbd"] - p0["t_marc_cbd"]) / p0["t_marc_cbd"], 2)},
        {"Group": "G5 Downtown Visitors & Night Event Riders (Stadium -> West Balt.)", "Unit": "min",
         "P0_Base": p0["night"]["t_stad_wb_night"], "C1_South": rc1["night"]["t_stad_wb_night"],
         f"{west_best}_West": rw["night"]["t_stad_wb_night"], "S_12_Synergy": rs12["night"]["t_stad_wb_night"],
         "Delta_West_Pct": round(100.0 * (rw["night"]["t_stad_wb_night"] - p0["night"]["t_stad_wb_night"]) / p0["night"]["t_stad_wb_night"], 2)},
    ]
    pd.DataFrame(t2_rows).to_csv(os.path.join(RES_DIR, "table2_stakeholders_3ab.csv"), index=False)

    # 3. table3_disruptions_safety_3c.csv
    t3_rows = []
    for sc in ["P0"] + cand_pool + ["S_12"]:
        r = res_all[sc]
        t3_rows.append({
            "Scenario": sc,
            "T_con_mo": T_CON_MONTHS.get(sc, 0),
            "Con_Full_Peak_vh": r["con_full_peak_vh"],
            "Con_Phased_Peak_vh": r["con_phased_peak_vh"],
            "D_con_Urban_1e3vh": r["D_con_1e3_vh"],
            "D_con_Q1Ref_1e3vh": r["D_con_q1ref_1e3_vh"],
            "dVKT_res_All_km": r["dVKT_res_all"],
            "dVKT_res_WB_km": r["dVKT_res_wb"],
            "dVKT_res_SB_km": r["dVKT_res_sb"],
            "dNoise_Grid_Drop_dB": r["dNoise_drop_dB"],
            "SRI_Links": r["sri"]["sri_links"],
            "SRI_NewInts": r["sri"]["sri_int"],
            "SRI_Total": r["sri"]["sri_total"],
            "dSRI_Net_Drop": r["dSRI_drop"],
            "PSI_CPTED_Diag": r["night"]["PSI_wb"],
            "DPI_Raw_Diag": r["night"]["DPI_unmitigated"],
            "DPI_CLT_Mitigated": r["night"]["DPI_clt_mitigated"],
        })
    pd.DataFrame(t3_rows).to_csv(os.path.join(RES_DIR, "table3_disruptions_safety_3c.csv"), index=False)

    # 4. table4_evaluation_ranking.csv
    t4_rows = []
    for idx_c, sc in enumerate(cand_pool):
        idx_m5 = cand_m5.index(sc) if sc in cand_m5 else -1
        t4_rows.append({
            "Candidate": sc,
            "CapEx_M": res_all[sc]["capex"]["total_M"],
            "CE_Tier2_pm_per_M": res_all[sc]["CE_pm_per_M"],
            "S_14_KL": round(float(ev_14_m6["vikor_kl"]["S"][idx_c]), 4),
            "R_14_KL": round(float(ev_14_m6["vikor_kl"]["R"][idx_c]), 4),
            "Q_14_KL": round(float(ev_14_m6["vikor_kl"]["Q"][idx_c]), 4),
            "Rank_14_M6": int(ev_14_m6["vikor_kl"]["ranks"][idx_c]),
            "Rank_13_NoLand": int(ev_13_m6["vikor_kl"]["ranks"][idx_c]),
            "Q_11_PureTrans": round(float(ev_11_m6["vikor_kl"]["Q"][idx_c]), 4),
            "Rank_11_PureTrans": int(ev_11_m6["vikor_kl"]["ranks"][idx_c]),
            "Rank_14_M5_NoC5": int(ev_14_m5["vikor_kl"]["ranks"][idx_m5]) if idx_m5 >= 0 else -1,
            "Rank_11_M5_NoC5": int(ev_11_m5["vikor_kl"]["ranks"][idx_m5]) if idx_m5 >= 0 else -1,
            "MC_Unif_Win_Pct": ev_14_m6["mc_uniform_win_pct"][sc],
            "MC_Unif_Top2_Pct": ev_14_m6["mc_uniform_top2_pct"][sc],
            "MC_Cent_Win_Pct": ev_14_m6["mc_centered_win_pct"][sc],
        })
    pd.DataFrame(t4_rows).to_csv(os.path.join(RES_DIR, "table4_evaluation_ranking.csv"), index=False)

    # 5. table5_mayor_memo_synergy.csv
    c1, c6 = res_all["C1"], res_all["C6"]
    t5_rows = [
        {"Metric": "Capital Investment (M USD)", "C1_Project_I": c1["capex"]["total_M"], "C6_Project_II": c6["capex"]["total_M"],
         "Additive_Sum": round(c1["capex"]["total_M"] + c6["capex"]["total_M"], 2), "S_12_Coupled": rs12["capex"]["total_M"], "Synergy_Delta": 0.0},
        {"Metric": "Net System Welfare Saved (pax-min/h)", "C1_Project_I": c1["net_welfare_pm"], "C6_Project_II": c6["net_welfare_pm"],
         "Additive_Sum": round(c1["net_welfare_pm"] + c6["net_welfare_pm"], 2), "S_12_Coupled": rs12["net_welfare_pm"],
         "Synergy_Delta": round(rs12["net_welfare_pm"] - (c1["net_welfare_pm"] + c6["net_welfare_pm"]), 2)},
        {"Metric": "Car-to-Transit Modal Shift (pax/h)", "C1_Project_I": c1["shift_pax_hr"], "C6_Project_II": c6["shift_pax_hr"],
         "Additive_Sum": round(c1["shift_pax_hr"] + c6["shift_pax_hr"], 2), "S_12_Coupled": rs12["shift_pax_hr"],
         "Synergy_Delta": round(rs12["shift_pax_hr"] - (c1["shift_pax_hr"] + c6["shift_pax_hr"]), 2)},
        {"Metric": "Citywide Gini Reduction (-dG x 10^3)", "C1_Project_I": c1["dGini_1e3"], "C6_Project_II": c6["dGini_1e3"],
         "Additive_Sum": round(c1["dGini_1e3"] + c6["dGini_1e3"], 4), "S_12_Coupled": rs12["dGini_1e3"],
         "Synergy_Delta": round(rs12["dGini_1e3"] - (c1["dGini_1e3"] + c6["dGini_1e3"]), 4)},
        {"Metric": "KSI Crash Risk Reduction (-dSRI risk-km)", "C1_Project_I": c1["dSRI_drop"], "C6_Project_II": c6["dSRI_drop"],
         "Additive_Sum": round(c1["dSRI_drop"] + c6["dSRI_drop"], 3), "S_12_Coupled": rs12["dSRI_drop"],
         "Synergy_Delta": round(rs12["dSRI_drop"] - (c1["dSRI_drop"] + c6["dSRI_drop"]), 3)},
        {"Metric": "Night Exposure Reduction (-dE_night pm/h)", "C1_Project_I": c1["dNight_drop_pm"], "C6_Project_II": c6["dNight_drop_pm"],
         "Additive_Sum": round(c1["dNight_drop_pm"] + c6["dNight_drop_pm"], 2), "S_12_Coupled": rs12["dNight_drop_pm"],
         "Synergy_Delta": round(rs12["dNight_drop_pm"] - (c1["dNight_drop_pm"] + c6["dNight_drop_pm"]), 2)},
        {"Metric": "Reclaimed Public Green & CLT Housing Land (ha)", "C1_Project_I": 0.0, "C6_Project_II": c6["S_land_ha"],
         "Additive_Sum": c6["S_land_ha"], "S_12_Coupled": rs12["S_land_ha"], "Synergy_Delta": 0.0},
    ]
    pd.DataFrame(t5_rows).to_csv(os.path.join(RES_DIR, "table5_mayor_memo_synergy.csv"), index=False)

    # Save Lorenz curve data for 2,649 city stops (P0, C1, C6, S_12)
    lorenz_df = pd.DataFrame({
        "stop_id": engine.bs.loc[city_idx, "stop_id"].to_numpy(int),
        "X": engine.bs.loc[city_idx, "X"].to_numpy(float),
        "Y": engine.bs.loc[city_idx, "Y"].to_numpy(float),
        "Rider_On": engine.Rider_On[city_idx],
        "Zone": stop_zone[city_idx],
        "A_P0": A_city0,
        "A_C1": res_all["C1"]["_A_city"],
        "A_C6": res_all["C6"]["_A_city"],
        "A_S12": res_all["S_12"]["_A_city"],
    })
    lorenz_df.to_csv(os.path.join(RES_DIR, "lorenz_q3_2649.csv"), index=False)

    elapsed = round(time.time() - t_start, 2)
    # Strip heavy private arrays before JSON serialization
    clean_res = {}
    for k, v in res_all.items():
        d_item = {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
        if "night" in d_item and isinstance(d_item["night"], dict):
            d_item["night"] = {nk: nv for nk, nv in d_item["night"].items() if nk != "U_nt"}
        clean_res[k] = d_item

    def serialize_ev(ev):
        return {
            "candidates": ev["candidates"],
            "indicators": ev["indicators"],
            "X": np.round(ev["X"], 4).tolist(),
            "Z": np.round(ev["Z"], 4).tolist(),
            "weights": ev["weights"],
            "vikor_kl": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in ev["vikor_kl"].items()},
            "vikor_policy": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in ev["vikor_policy"].items()},
            "vikor_critic": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in ev["vikor_critic"].items()},
            "vikor_entropy": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in ev["vikor_entropy"].items()},
            "mc_uniform_win_pct": ev["mc_uniform_win_pct"],
            "mc_uniform_top2_pct": ev["mc_uniform_top2_pct"],
            "mc_centered_win_pct": ev["mc_centered_win_pct"],
            "mc_centered_top2_pct": ev["mc_centered_top2_pct"],
            "mc_centered_q_median": ev["mc_centered_q_median"],
            "mc_centered_q_iqr": ev["mc_centered_q_iqr"],
            "nu_grid": ev["nu_grid"],
            "nu_curves": ev["nu_curves"],
        }

    master = {
        "version": "v3.2_collaborator_reviewed",
        "runtime_sec": elapsed,
        "network_stats": {
            "N_p0": net_p0.N, "M_p0": net_p0.M,
            "wb_res_edges": wb_res_cnt, "sb_res_edges": sb_res_cnt,
            "total_res_edges": wb_res_cnt + sb_res_cnt,
            "acoustic_grid_cells": len(fixed_cells),
            "wb_spine_500m_cl_km": round(engine.wb_w_cl_km, 2),
            "wb_calming_cl_km": meta["calm_cl_km"],
            "brt_seg_stats": meta["brt_seg_stats"],
        },
        "no_calming_wb_res_vkt": no_calm_vkt,
        "key_bridge_s0_rebuilt_check": s0_check,
        "scenarios": clean_res,
        "eval_14_M6": serialize_ev(ev_14_m6),
        "eval_13_NoLand_M6": serialize_ev(ev_13_m6),
        "eval_11_PureTrans_M6": serialize_ev(ev_11_m6),
        "eval_14_M5_NoC5": serialize_ev(ev_14_m5),
        "eval_11_M5_NoC5": serialize_ev(ev_11_m5),
        "stakeholder_profile_rankings": sh_rankings,
        "safety_sensitivity": sens_records,
    }
    with open(os.path.join(RES_DIR, "q3_master_results.json"), "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2, ensure_ascii=False)

    print("=" * 78)
    print(f"[DONE] Question 3 v3.2 complete in {elapsed:.1f} s. Results saved to {RES_DIR}")
    print("=" * 78)


if __name__ == "__main__":
    main()
