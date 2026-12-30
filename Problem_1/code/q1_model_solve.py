# -*- coding: utf-8 -*-
"""
2025 ICM Problem D — Question 1 Complete Solver (v5.2 Final: 13-Zone + BFW)
===========================================================================
Algorithms:
1. Bi-Conjugate Frank-Wolfe (BFW, Mitradjieva & Lindberg 2013) solving the exact
   2x2 H-conjugate system over (y_k, s_{k-1}, s_{k-2}^shift) with exact golden-section
   line search & 8-point Gauss-Legendre integral for strictly convex Beckmann UE
   embedding the Akcelik oversaturation queue delay on point bottlenecks (rel_gap < 1e-4).
2. Complete 13-Zone Regional Cordon (7 internal zones + 6 radial interstate gateways:
   I-95/I-695 NE, I-95/I-895 SW, I-97 South, I-83 North, I-795 NW, I-70 West).
3. Bi-level Entropy-Regularized Weighted Least Squares OD Matrix Estimation (ODME)
   via alternating BFW-UE and bounded L-BFGS-B against 12 calibration stations
   (8 Counted 'C' weighted 2.0 + 4 Harbor 'F' weighted 1.0) and 5 held-out validation stations.
4. Exact point-to-segment (<=100 m buffer) Bus Spatial Exposure on city surface arterials
   + 3 Quantitative Safety Indicators + 5 Stakeholder KPIs + Option A Freight Sub-scenario
   + 7-Factor (11-case) Sensitivity Analysis.

Directory layout:
  Reads:  ../../cleaned_data/
  Writes: ../results/
"""

import json
import math
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

warnings.filterwarnings("ignore")

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROB_DIR = os.path.dirname(CODE_DIR)
ROOT_DIR = os.path.dirname(PROB_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "cleaned_data")
OUT_DIR = os.path.join(PROB_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)

# 8-point Gauss-Legendre nodes/weights on [0, 1] for exact smooth Akcelik integral
_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)
GL_T = 0.5 * (_GL_X + 1.0)
GL_W = 0.5 * _GL_W

MPH_TO_MPM = 0.44704 * 60.0  # meters per minute per mph
V55_MPM = 55.0 * MPH_TO_MPM
V35_MPM = 35.0 * MPH_TO_MPM

# =============================================================================
# 1. EXACT V5.2 SPECIFICATION CONSTANTS
# =============================================================================
V_HP_ID = -1
V_I97_ID = -2
V_HP_XY = (-76.532, 39.209)
V_I97_XY = (-76.632, 39.202)

# 10 City-County Boundary Highway Stitches
CITY_COUNTY_STITCHES = [
    (2700205168, 49473041,   2130.0, 55.0, 4.0, 8000.0, "I95_SW_NB"),
    (268094742,  37707505,    350.0, 55.0, 4.0, 8000.0, "I95_SW_SB"),
    (3219333344, 649805776,  1230.0, 55.0, 4.0, 8000.0, "I95_NE_NB"),
    (649805924,  2723685986, 1720.0, 55.0, 4.0, 8000.0, "I95_NE_SB"),
    (37850982,   1931024008, 3640.0, 55.0, 2.0, 4000.0, "I895_SW_NB"),
    (49452282,   37355413,   3560.0, 55.0, 2.0, 4000.0, "I895_SW_SB"),
    (4453501435, 649805776,  1460.0, 55.0, 2.0, 4000.0, "I895_to_I95_NE_NB"),
    (649805924,  49394161,   1730.0, 55.0, 2.0, 4000.0, "I95_to_I895_NE_SB"),
    (37558356,   49431788,   4300.0, 55.0, 3.0, 6000.0, "I83_SB_in"),
    (49540946,   968161630,  4030.0, 55.0, 3.0, 6000.0, "I83_NB_out"),
]

# 14 Key Bridge North Closed Control Edges E_KB,north
E_KB_NORTH = {
    (11763173296, 10053084035), (11735704183, 11763173297),
    (10053084035, 775383839),   (775383890,   11735704183),
    (27029857,    775383890),   (37577875,    37577918),
    (37574728,    1334544861),  (37574794,    37574728),
    (775383785,   11735704183), (10053084035, 10053084038),
    (9334050693,  775383890),   (37574728,    37454866),
    (37454866,    683046514),   (37454866,    683046426),
}

# Explicit Bottleneck Edge Capacity Overrides & Embedded Akcelik Set E_bottle
BOTTLE_CAP_OVERRIDES = {
    (V_HP_ID, 11763173296):    ("KB",  4000.0, 3800.0),
    (11763173297, V_HP_ID):    ("KB",  4000.0, 3800.0),
    (248799809, 2719002559):   ("FMT", 4000.0, 3700.0),
    (631344883, 3650910172):   ("FMT", 4000.0, 3700.0),
    (49400692,  631343507):    ("FMT", 4000.0, 3700.0),
    (49473262,  49473153):     ("FMT", 4000.0, 3700.0),
    (49451594,  49404636):     ("HT",  4000.0, 3500.0),
    (9660093703, 1690031522):  ("HT",  4000.0, 3500.0),
    (49438222,  1921377315):   ("HAN", 2200.0, 2000.0),
    (1921377315, 49438222):    ("HAN", 2200.0, 2000.0),
}

TUNNEL_BANNED_EDGES = {
    (248799809, 2719002559), (631344883, 3650910172),
    (49400692,  631343507),  (49473262,  49473153),
    (49451594,  49404636),   (9660093703, 1690031522),
}

# 13 Zones: 7 internal zones + 6 complete radial interstate gateways
ZONES = [
    ("Z1",  "Dundalk / Port East",      [37582148, 37677132, 1030356845], [37582148, 37677132, 1030356845], (-76.500, 39.255)),
    ("Z2",  "South / I-97 Gateway",     [V_HP_ID, V_I97_ID],              [V_HP_ID, V_I97_ID],              (-76.582, 39.205)),
    ("Z3",  "Brooklyn / Curtis Bay",    [49521022, 49469237, 49437729],   [49521022, 49469237, 49437729],   (-76.602, 39.233)),
    ("Z4",  "Downtown CBD / Harbor",    [288278897, 49480794, 49514159],  [288278897, 49480794, 49514159],  (-76.615, 39.291)),
    ("Z5",  "West Baltimore",           [49466562, 49457784, 49462180],   [49466562, 49457784, 49462180],   (-76.654, 39.297)),
    ("Z6",  "East Baltimore",           [49488617, 2389081131, 49414092], [49488617, 2389081131, 49414092], (-76.577, 39.294)),
    ("Z7",  "North / Towson",           [37622659, 49563379, 49537541],   [37622659, 49563379, 49537541],   (-76.604, 39.375)),
    ("Z8",  "West Suburb / Arbutus",    [37756260, 9265750727, 960965847],[37756260, 9265750727, 960965847],(-76.716, 39.272)),
    ("Z9",  "NE Gateway (I-95/I-695)",  [37407258, 12018670784],          [37708474, 387550137],            (-76.480, 39.370)),
    ("Z10", "SW Gateway (I-95/I-895)",  [37707799, 37390446],             [37362344, 37851056],             (-76.705, 39.228)),
    ("Z11", "North Gateway (I-83 N)",   [671741557],                      [244516861],                      (-76.642, 39.452)),
    ("Z12", "NW Gateway (I-795 NW)",    [37454519],                       [669225194],                      (-76.819, 39.437)),
    ("Z13", "West Gateway (I-70 W)",    [668393222],                      [699534380],                      (-76.753, 39.307)),
]
ZONE_NAMES = [z[0] for z in ZONES]
HOSPITAL_NODES = [49464574, 1234772876]  # Johns Hopkins Hospital, UMMC Shock Trauma

STATION_MAP = [
    ("T0006",   "cal", "Key Bridge (MD 695)",          [(V_HP_ID, 11763173296)],                           [(11763173297, V_HP_ID)]),
    ("T0007",   "cal", "Fort McHenry Tunnel (I-95)",   [(248799809, 2719002559), (631344883, 3650910172)], [(49400692, 631343507), (49473262, 49473153)]),
    ("T0004",   "cal", "Harbor Tunnel (I-895)",        [(9660093703, 1690031522)],                         [(49451594, 49404636)]),
    ("B240006", "cal", "Hanover St Bridge (MD 2)",     [(49438222, 1921377315)],                           [(1921377315, 49438222)]),
    ("P0074",   "cal", "MD 695 E Trappe Rd (C)",       [(1334544954, 37040420)],                           [(37574794, 37574728)]),
    ("B1097",   "cal", "I-695 E US 40 (C)",            [(1334545119, 37575437)],                           [(37314337, 37578460)]),
    ("P0054",   "cal", "I-695 NE Cromwell Br (C)",     [(37576583, 621518857)],                            [(37341268, 37548402)]),
    ("P0078",   "cal", "I-695 NW S of I-795 (C)",      [(105790881, 37574561)],                            [(37577137, 37508094)]),
    ("B1113",   "cal", "I-695 SW Arbutus (C)",         [(37575698, 37575629)],                             [(266721638, 9265750741)]),
    ("P0051",   "cal", "I-95 SW Howard Co (C)",        [(37707799, 37707783)],                             [(37034407, 37362344)]),
    ("B030064", "cal", "I-95 NE Kenwood Ave (C)",      [(649818781, 649879827)],                           [(1858985998, 1858985973)]),
    ("P0076",   "cal", "I-83 City Line Old Pimlico (C)",[(49540946, 968161630)],                           [(37558356, 49431788)]),
    ("P0032",   "val", "I-695 W Ingleside Ave (C)",    [(1930984907, 105999644)],                          [(37486614, 37577347)]),
    ("B1103",   "val", "I-695 N MD 45 York Rd (C)",    [(37576760, 37423532)],                             [(1930984972, 37030029)]),
    ("BC044",   "val", "I-895 S Frankfurst Ave (F)",   [(49385641, 49452282)],                             [(1931024008, 632729167)]),
    ("B240123", "val", "I-95 Washington Blvd (F)",     [(49472928, 49407881)],                             [(267904216, 27033798)]),
    ("B240124", "val", "I-95 S of MD 150 (F)",         [(27033900, 27033915)],                             [(2719719021, 49473282)]),
]

COMMUTE_ZONES = {0, 1, 2, 6, 7, 10, 11, 12}
CITY_CORE_ZONES = {3, 4, 5}
EXT_GATEWAYS = {8, 9, 10, 11, 12}


# =============================================================================
# 2. NETWORK BUILDER & BI-CONJUGATE FRANK-WOLFE (BFW) SOLVER
# =============================================================================
class RoadNetwork:
    def __init__(self, nd_df, ed_df,
                 kb_mode="open",
                 south_scale=1.0,
                 use_tunnel_reduction=False,
                 city_primary_cap=None,
                 ban_tunnels=False):
        self.kb_mode = kb_mode
        keep_hw = {
            "motorway", "motorway_link", "trunk", "trunk_link",
            "primary", "primary_link", "secondary", "secondary_link",
            "tertiary", "tertiary_link"
        }
        ed_sub = ed_df[ed_df["highway_clean"].isin(keep_hw)].copy()

        rows = []
        for r in ed_sub.itertuples():
            uv = (int(r.u), int(r.v))
            if r.is_closed_access:
                if kb_mode == "closed" or uv not in E_KB_NORTH:
                    continue
            if ban_tunnels and uv in TUNNEL_BANNED_EDGES:
                continue

            cap = float(r.est_capacity_veh_hr)
            t0_min = float(r.free_flow_time_sec) / 60.0
            is_bottle = False
            b_tag = ""

            if city_primary_cap is not None and r.in_city_core and r.highway_clean == "primary" and uv not in BOTTLE_CAP_OVERRIDES:
                cap = float(r.lanes_dir) * float(city_primary_cap)

            if uv in BOTTLE_CAP_OVERRIDES:
                b_tag, cap_std, cap_red = BOTTLE_CAP_OVERRIDES[uv]
                cap = cap_red if use_tunnel_reduction else cap_std
                is_bottle = True

            if kb_mode == "rebuild_6lane" and uv in E_KB_NORTH and r.highway_clean == "motorway":
                cap = 6000.0

            rows.append((
                uv[0], uv[1], float(r.length), t0_min, cap,
                is_bottle, b_tag, bool(r.in_city_core), str(r.highway_clean),
                str(r.name_clean) if pd.notna(r.name_clean) else "",
                str(r.ref_clean) if pd.notna(r.ref_clean) else "",
                False
            ))

        for u, v, L, spd, lanes, cap, lbl in CITY_COUNTY_STITCHES:
            rows.append((u, v, L, L / (spd * MPH_TO_MPM), cap, False, "", False, "motorway", lbl, lbl.split("_")[0], False))

        if kb_mode != "closed":
            kb_cap = 6000.0 if kb_mode == "rebuild_6lane" else (3800.0 if use_tunnel_reduction else 4000.0)
            for u, v in [(11763173297, V_HP_ID), (V_HP_ID, 11763173296)]:
                rows.append((u, v, 1600.0, 1600.0 / V55_MPM, kb_cap, True, "KB", False, "motorway", "Key Bridge Span", "I 695", False))

        south_east_cap = 6000.0 if kb_mode == "rebuild_6lane" else 4000.0
        L_se = 9690.0 * south_scale
        for u, v in [(V_HP_ID, V_I97_ID), (V_I97_ID, V_HP_ID)]:
            rows.append((u, v, L_se, L_se / V55_MPM, south_east_cap, False, "", False, "motorway", "I-695 South East (Virtual)", "I 695", False))

        L_sw_s = 5040.0 * south_scale
        L_sw_n = 5290.0 * south_scale
        rows.append((37384740, V_I97_ID, L_sw_s, L_sw_s / V55_MPM, 6000.0, False, "", False, "motorway", "I-695 South West SB (Virtual)", "I 695", False))
        rows.append((V_I97_ID, 1930984860, L_sw_n, L_sw_n / V55_MPM, 6000.0, False, "", False, "motorway", "I-695 South West NB (Virtual)", "I 695", False))

        L_md173 = 5100.0 * south_scale
        for u, v in [(V_HP_ID, 49506791), (49506791, V_HP_ID)]:
            rows.append((u, v, L_md173, L_md173 / V35_MPM, 900.0, False, "", False, "secondary", "MD 173 Quarantine Rd (Virtual)", "MD 173", False))

        self.origin_ids = [-100 - i for i in range(len(ZONES))]
        self.dest_ids = [-200 - i for i in range(len(ZONES))]
        for i, (zcode, zlbl, out_nodes, in_nodes, zxy) in enumerate(ZONES):
            oid = self.origin_ids[i]
            did = self.dest_ids[i]
            for n in out_nodes:
                rows.append((oid, n, 1.0, 0.001, 1e8, False, "", False, "centroid", f"orig_{zcode}", "", True))
            for n in in_nodes:
                rows.append((n, did, 1.0, 0.001, 1e8, False, "", False, "centroid", f"dest_{zcode}", "", True))

        dedup = {}
        for rec in rows:
            uv = (rec[0], rec[1])
            if uv not in dedup:
                dedup[uv] = list(rec)
            else:
                dedup[uv][4] += rec[4]
                if rec[3] < dedup[uv][3]:
                    dedup[uv][2] = rec[2]; dedup[uv][3] = rec[3]
                dedup[uv][5] = dedup[uv][5] or rec[5]

        final_rows = list(dedup.values())
        node_set = set()
        for r in final_rows:
            node_set.add(r[0]); node_set.add(r[1])
        self.nodes = sorted(node_set)
        self.node_to_idx = {n: i for i, n in enumerate(self.nodes)}
        self.N = len(self.nodes)
        self.M = len(final_rows)

        self.xy = {int(r.osmid): (float(r.x), float(r.y)) for r in nd_df.itertuples()}
        self.xy[V_HP_ID] = V_HP_XY
        self.xy[V_I97_ID] = V_I97_XY
        for i, z in enumerate(ZONES):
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

        self.uv_to_eidx = {(int(self.u_osm[e]), int(self.v_osm[e])): e for e in range(self.M)}
        self.origin_idx = np.array([self.node_to_idx[o] for o in self.origin_ids], dtype=np.int32)
        self.dest_idx = np.array([self.node_to_idx[d] for d in self.dest_ids], dtype=np.int32)

        tmp = csr_matrix((np.arange(1, self.M + 1, dtype=np.int32), (self.u_idx, self.v_idx)), shape=(self.N, self.N))
        self._csr_indptr = tmp.indptr
        self._csr_indices = tmp.indices
        self._csr_eorder = tmp.data - 1

    def make_csr(self, weights):
        return csr_matrix((weights[self._csr_eorder], self._csr_indices, self._csr_indptr), shape=(self.N, self.N))

    def link_time(self, x, alpha=0.15, beta=4.0, T_hr=1.0, k_q=0.5, embed_akcelik=True):
        vc = x / self.cap
        t = self.t0_min * (1.0 + alpha * np.power(vc, beta))
        if embed_akcelik:
            mb = self.is_bottle
            xb = vc[mb]; cb = self.cap[mb]
            gamma = (8.0 * k_q) / (cb * T_hr)
            t[mb] += (60.0 * T_hr / 4.0) * ((xb - 1.0) + np.sqrt((xb - 1.0) ** 2 + gamma * xb))
        return t

    def link_time_deriv(self, x, alpha=0.15, beta=4.0, T_hr=1.0, k_q=0.5, embed_akcelik=True):
        """Exact analytical diagonal Hessian H_e = dt_e / dx_e > 0 for Bi-Conjugate Frank-Wolfe."""
        vc = x / self.cap
        dt = self.t0_min * alpha * beta * np.power(np.maximum(vc, 1e-12), beta - 1.0) / self.cap
        if embed_akcelik:
            mb = self.is_bottle
            xb = vc[mb]; cb = self.cap[mb]
            gamma = (8.0 * k_q) / (cb * T_hr)
            rad = np.sqrt((xb - 1.0) ** 2 + gamma * xb)
            dt[mb] += (60.0 * T_hr / (4.0 * cb)) * (1.0 + ((xb - 1.0) + 0.5 * gamma) / np.maximum(rad, 1e-12))
        return np.maximum(dt, 1e-15)

    def link_time_pure_bpr(self, x, alpha=0.15, beta=4.0):
        return self.t0_min * (1.0 + alpha * np.power(x / self.cap, beta))

    def queue_delay_only(self, x, T_hr=1.0, k_q=0.5):
        dq_all = np.zeros(self.M, dtype=np.float64)
        mb = self.is_bottle
        xb = x[mb] / self.cap[mb]; cb = self.cap[mb]
        gamma = (8.0 * k_q) / (cb * T_hr)
        dq_all[mb] = (60.0 * T_hr / 4.0) * ((xb - 1.0) + np.sqrt((xb - 1.0) ** 2 + gamma * xb))
        return dq_all

    def beckmann_obj(self, x, alpha=0.15, beta=4.0, T_hr=1.0, k_q=0.5, embed_akcelik=True):
        vc = x / self.cap
        val = np.sum(self.t0_min * (x + (alpha * self.cap / (beta + 1.0)) * np.power(vc, beta + 1.0)))
        if embed_akcelik:
            mb = self.is_bottle
            xe = x[mb]; ce = self.cap[mb]
            gamma = (8.0 * k_q) / (ce * T_hr)
            w_pts = xe[:, None] * GL_T[None, :]
            X_pts = w_pts / ce[:, None]
            f_pts = (60.0 * T_hr / 4.0) * ((X_pts - 1.0) + np.sqrt((X_pts - 1.0) ** 2 + gamma[:, None] * X_pts))
            val += float(np.sum(xe * np.sum(f_pts * GL_W[None, :], axis=1)))
        return float(val)

    def aon_assign(self, weights, od_mat, track_edges=None):
        G = self.make_csr(weights)
        dist, pred = dijkstra(G, directed=True, indices=self.origin_idx, return_predecessors=True)
        y = np.zeros(self.M, dtype=np.float64)
        nz = len(ZONES)
        od_time = np.zeros((nz, nz), dtype=np.float64)
        usage = None
        if track_edges is not None:
            usage = np.zeros((len(track_edges), nz * nz), dtype=np.float64)
            edge_pos = {e: idx for idx, e in enumerate(track_edges)}

        for i in range(nz):
            oi = self.origin_idx[i]
            pi = pred[i]
            for j in range(nz):
                if i == j:
                    continue
                dj = self.dest_idx[j]
                od_time[i, j] = dist[i, dj]
                q = od_mat[i, j]
                if q <= 0 and track_edges is None:
                    continue
                if pi[dj] < 0:
                    raise RuntimeError(f"Unreachable OD pair {ZONE_NAMES[i]} -> {ZONE_NAMES[j]}")
                cur = dj
                while cur != oi:
                    prv = pi[cur]
                    e = self.uv_to_eidx[(int(self.nodes[prv]), int(self.nodes[cur]))]
                    y[e] += q
                    if usage is not None and e in edge_pos:
                        usage[edge_pos[e], i * nz + j] = 1.0
                    cur = prv
        return y, od_time, usage

    def solve_ue(self, od_mat, alpha=0.15, beta=4.0, T_hr=1.0, k_q=0.5,
                 embed_akcelik=True, max_iter=500, tol=1e-4, track_edges=None):
        """
        Bi-Conjugate Frank-Wolfe (BFW, Mitradjieva & Lindberg 2013) solving the exact
        2x2 H-conjugate system over (y_k, s_{k-1}, s_{k-2}^shift) with CFW/FW fallback.
        Strictly preserves feasible flow polytope & exact tracked link-OD proportion matrix P.
        """
        t0 = self.link_time(np.zeros(self.M), alpha, beta, T_hr, k_q, embed_akcelik)
        x, od_t, P_acc = self.aon_assign(t0, od_mat, track_edges=track_edges)
        s1 = None; s2 = None
        P_s1 = None; P_s2 = None
        lam1 = 1.0; lam2 = 1.0
        rel_gap = 1.0

        for it in range(1, max_iter + 1):
            t_cur = self.link_time(x, alpha, beta, T_hr, k_q, embed_akcelik)
            y, od_t, U_cur = self.aon_assign(t_cur, od_mat, track_edges=track_edges)

            tstt_cur = float(np.dot(x, t_cur))
            sp_cost = float(np.dot(y, t_cur))
            rel_gap = (tstt_cur - sp_cost) / max(sp_cost, 1e-9)
            if rel_gap < tol and it >= 8:
                break

            s_cur = y
            P_s_cur = U_cur

            if s1 is not None and lam1 < 0.995:
                H = self.link_time_deriv(x, alpha, beta, T_hr, k_q, embed_akcelik)
                v0 = y - x
                v1 = s1 - x
                bfw_ok = False

                if s2 is not None and lam2 < 0.995:
                    s2_shift = (1.0 - lam1) * s2 + lam1 * s1
                    v2 = s2_shift - x
                    Hv1 = H * v1; Hv2 = H * v2
                    a11 = float(np.dot(v1, Hv1))
                    a12 = float(np.dot(v1, Hv2))
                    a22 = float(np.dot(v2, Hv2))
                    b1  = -float(np.dot(v0, Hv1))
                    b2  = -float(np.dot(v0, Hv2))
                    det = a11 * a22 - a12 * a12
                    if det > 1e-18 and a11 > 1e-12 and a22 > 1e-12:
                        mu = max((a22 * b1 - a12 * b2) / det, 0.0)
                        nu = max((a11 * b2 - a12 * b1) / det, 0.0)
                        if mu + nu > 99.0:
                            sc = 99.0 / (mu + nu); mu *= sc; nu *= sc
                        if (mu + nu) > 1e-6:
                            b0 = 1.0 / (1.0 + mu + nu)
                            b1w = mu * b0; b2w = nu * b0
                            s_try = b0 * y + b1w * s1 + b2w * s2_shift
                            if float(np.dot(t_cur, s_try - x)) < -1e-9:
                                s_cur = s_try
                                if track_edges is not None:
                                    P_s2_shift = (1.0 - lam1) * P_s2 + lam1 * P_s1
                                    P_s_cur = b0 * U_cur + b1w * P_s1 + b2w * P_s2_shift
                                bfw_ok = True

                if not bfw_ok:
                    num = -float(np.dot(v1 * H, v0))
                    den = float(np.dot(v1 * H, s1 - y))
                    if den > 1e-12 and num > 0.0:
                        a_cfw = min(num / den, 0.99)
                        s_try = a_cfw * s1 + (1.0 - a_cfw) * y
                        if float(np.dot(t_cur, s_try - x)) < -1e-9:
                            s_cur = s_try
                            if track_edges is not None:
                                P_s_cur = a_cfw * P_s1 + (1.0 - a_cfw) * U_cur

            diff = s_cur - x
            a_lo, b_hi = 0.0, 1.0
            gr = (math.sqrt(5.0) - 1.0) / 2.0
            c1 = b_hi - gr * (b_hi - a_lo)
            c2 = a_lo + gr * (b_hi - a_lo)
            f1 = self.beckmann_obj(x + c1 * diff, alpha, beta, T_hr, k_q, embed_akcelik)
            f2 = self.beckmann_obj(x + c2 * diff, alpha, beta, T_hr, k_q, embed_akcelik)
            for _ in range(24):
                if f1 < f2:
                    b_hi = c2; c2 = c1; f2 = f1
                    c1 = b_hi - gr * (b_hi - a_lo)
                    f1 = self.beckmann_obj(x + c1 * diff, alpha, beta, T_hr, k_q, embed_akcelik)
                else:
                    a_lo = c1; c1 = c2; f1 = f2
                    c2 = a_lo + gr * (b_hi - a_lo)
                    f2 = self.beckmann_obj(x + c2 * diff, alpha, beta, T_hr, k_q, embed_akcelik)
            lam = 0.5 * (a_lo + b_hi)
            x = x + lam * diff
            if track_edges is not None:
                P_acc = (1.0 - lam) * P_acc + lam * P_s_cur

            s2 = s1; P_s2 = P_s1; lam2 = lam1
            s1 = s_cur; P_s1 = P_s_cur; lam1 = lam

        t_fin = self.link_time(x, alpha, beta, T_hr, k_q, embed_akcelik)
        _, od_t_fin, _ = self.aon_assign(t_fin, od_mat, track_edges=None)
        return {"x": x, "t": t_fin, "od_time": od_t_fin, "rel_gap": rel_gap, "iters": it, "P_track": P_acc}


# =============================================================================
# 3. PRIOR GRAVITY OD & BI-LEVEL ENTROPY-REGULARIZED ODME
# =============================================================================
def build_zone_proxies(nd_df, ed_df, bs_df):
    internal_idx = [0, 2, 3, 4, 5, 6, 7]
    z_xy = np.array([ZONES[i][4] for i in internal_idx])

    nm = nd_df.set_index("osmid")[["x", "y"]].to_dict("index")
    art = ed_df[(~ed_df["is_closed_access"]) & ed_df["highway_clean"].isin(["trunk", "primary", "secondary"])].copy()
    ex = art["u"].map(lambda i: nm[i]["x"]).to_numpy()
    ey = art["u"].map(lambda i: nm[i]["y"]).to_numpy()
    ecap = art["est_capacity_veh_hr"].to_numpy()

    d2 = (ex[:, None] - z_xy[None, :, 0]) ** 2 + (ey[:, None] - z_xy[None, :, 1]) ** 2
    nearest = np.argmin(d2, axis=1)
    cap_sum = np.zeros(len(ZONES))
    for k, zi in enumerate(internal_idx):
        cap_sum[zi] = ecap[nearest == k].sum()

    bs_ok = bs_df[bs_df["dist_to_drive_node_m"] <= 200.0]
    bx = bs_ok["X"].to_numpy(); by = bs_ok["Y"].to_numpy(); br = bs_ok["Rider_Tota"].to_numpy()
    bd2 = (bx[:, None] - z_xy[None, :, 0]) ** 2 + (by[:, None] - z_xy[None, :, 1]) ** 2
    b_near = np.argmin(bd2, axis=1)
    bus_sum = np.zeros(len(ZONES))
    for k, zi in enumerate(internal_idx):
        bus_sum[zi] = br[b_near == k].sum()

    cap_norm = cap_sum / np.mean(cap_sum[internal_idx])
    bus_norm = bus_sum / max(np.mean(bus_sum[internal_idx]), 1.0)

    O = np.ones(len(ZONES)); D = np.ones(len(ZONES))
    for zi in internal_idx:
        O[zi] = 0.75 * cap_norm[zi] + 0.25 * bus_norm[zi]
        D[zi] = 0.70 * cap_norm[zi] + 0.30 * bus_norm[zi]

    D[3] *= 1.35
    O[1] = 1.15; D[1] = 1.15    # Z2  South / I-97
    O[8] = 2.60; D[8] = 2.60    # Z9  NE I-95/I-695
    O[9] = 2.80; D[9] = 2.80    # Z10 SW I-95/I-895
    O[10] = 2.00; D[10] = 2.00  # Z11 North I-83
    O[11] = 2.10; D[11] = 2.10  # Z12 NW I-795
    O[12] = 2.10; D[12] = 2.10  # Z13 West I-70
    return O, D


def build_prior_od(net0, O, D, beta_grav=0.055, target_total_trips=90000.0):
    nz = len(ZONES)
    dummy = np.ones((nz, nz)) - np.eye(nz)
    _, t0_od, _ = net0.aon_assign(net0.t0_min, dummy)
    q0 = np.zeros((nz, nz), dtype=np.float64)
    for i in range(nz):
        for j in range(nz):
            if i == j: continue
            q0[i, j] = O[i] * D[j] * math.exp(-beta_grav * t0_od[i, j])
    for a, b, fac in [(8, 9, 2.5), (10, 9, 1.5), (11, 9, 1.5), (12, 8, 1.5), (10, 8, 1.4), (11, 8, 1.5)]:
        q0[a, b] *= fac; q0[b, a] *= fac
    q0 = q0 * (target_total_trips / q0.sum())
    return q0, t0_od


def load_station_targets(au_df, base_col="AADT (Current)"):
    au_idx = au_df.set_index("Station ID")
    targets = []
    for sid, grp, desc, e_maj, e_min in STATION_MAP:
        row = au_idx.loc[sid]
        base = float(row[base_col])
        k = float(row["K-Factor"]) / 100.0
        d = float(row["D-Factor"]) / 100.0
        bi = base * k
        cf = str(row["Counted / Factored"]).strip()
        targets.append({
            "sid": sid, "group": grp, "desc": desc, "cf": cf,
            "weight": 2.0 if cf == "C" else 1.0,
            "edges_maj": e_maj, "edges_min": e_min,
            "obs_bi": bi, "obs_maj": bi * d, "obs_min": bi * (1.0 - d),
            "peak_dir": row["Peak Hour Direction"],
        })
    return targets


def calibrate_od_odme(net0, q_prior, targets, alpha=0.15, beta=4.0, T_hr=1.0, k_q=0.5,
                      lam_ent=0.00015, outer_iters=14):
    cal_targets = [t for t in targets if t["group"] == "cal"]
    track_edge_set = []
    for t in cal_targets:
        for uv in t["edges_maj"] + t["edges_min"]:
            eidx = net0.uv_to_eidx[uv]
            if eidx not in track_edge_set:
                track_edge_set.append(eidx)
    eidx_to_pos = {e: idx for idx, e in enumerate(track_edge_set)}

    st_rows = []
    for t in cal_targets:
        pos_maj = [eidx_to_pos[net0.uv_to_eidx[uv]] for uv in t["edges_maj"]]
        pos_min = [eidx_to_pos[net0.uv_to_eidx[uv]] for uv in t["edges_min"]]
        st_rows.append((pos_maj, pos_min, t["obs_bi"], t["obs_maj"], t["obs_min"], t["weight"], t["sid"]))

    nz = len(ZONES)
    off_diag = [i * nz + j for i in range(nz) for j in range(nz) if i != j]
    q0_vec = q_prior.flatten()[off_diag]
    q_cur = q0_vec.copy()

    history = []
    for oit in range(1, outer_iters + 1):
        od_mat = np.zeros((nz, nz))
        for idx, flat_k in enumerate(off_diag):
            od_mat[flat_k // nz, flat_k % nz] = q_cur[idx]

        res = net0.solve_ue(od_mat, alpha=alpha, beta=beta, T_hr=T_hr, k_q=k_q,
                            embed_akcelik=True, max_iter=100, tol=2e-4, track_edges=track_edge_set)
        P_all = res["P_track"][:, off_diag]

        A_list, y_list, w_list = [], [], []
        for pos_maj, pos_min, obs_bi, obs_maj, obs_min, w, sid in st_rows:
            row_maj = P_all[pos_maj, :].sum(axis=0)
            row_min = P_all[pos_min, :].sum(axis=0)
            row_bi = row_maj + row_min
            w_eff = w * (2.5 if sid in {"T0006", "T0007", "T0004", "B240006"} else 1.0)
            A_list.append(row_bi); y_list.append(obs_bi); w_list.append(w_eff)
            A_list.append(row_maj); y_list.append(obs_maj); w_list.append(0.06 * w)

        A_mat = np.vstack(A_list)
        y_vec = np.array(y_list)
        w_vec = np.array(w_list)
        q_scale = float(np.mean(q0_vec))

        def obj_and_grad(qv):
            pred = A_mat @ qv
            rel = (pred - y_vec) / y_vec
            loss_fit = float(np.sum(w_vec * rel * rel))
            grad_fit = (2.0 * (w_vec * rel / y_vec)) @ A_mat
            ratio = np.clip(qv / q0_vec, 1e-9, 1e9)
            loss_ent = lam_ent * float(np.sum(qv * (np.log(ratio) - 1.0) + q0_vec)) / q_scale
            grad_ent = (lam_ent / q_scale) * np.log(ratio)
            return loss_fit + loss_ent, grad_fit + grad_ent

        bounds = [(0.05 * q0_vec[k], 12.0 * q0_vec[k]) for k in range(len(q0_vec))]
        opt = minimize(obj_and_grad, q_cur, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 300})
        step = 0.65 if oit <= 6 else 0.45
        q_cur = (1.0 - step) * q_cur + step * opt.x

        rel_errs = []
        for pos_maj, pos_min, obs_bi, _, _, _, sid in st_rows:
            mod_bi = float(res["x"][[track_edge_set[p] for p in pos_maj + pos_min]].sum())
            rel_errs.append(abs(mod_bi - obs_bi) / obs_bi)
        mape = float(np.mean(rel_errs)) * 100.0
        history.append((oit, mape, float(opt.fun)))
        if oit >= 8 and mape < 2.0:
            break

    od_final = np.zeros((nz, nz))
    for idx, flat_k in enumerate(off_diag):
        od_final[flat_k // nz, flat_k % nz] = q_cur[idx]
    return od_final, history


def make_p2_od(od_p1):
    od_p2 = od_p1.copy()
    nz = len(ZONES)
    swapped = set()
    for i in range(nz):
        for j in range(nz):
            if i == j or (i, j) in swapped or (i in EXT_GATEWAYS and j in EXT_GATEWAYS):
                continue
            if (i in COMMUTE_ZONES and j in CITY_CORE_ZONES) or (j in COMMUTE_ZONES and i in CITY_CORE_ZONES) or (i in {0, 1, 2} and j in {0, 1, 2}):
                od_p2[i, j] = od_p1[j, i]
                od_p2[j, i] = od_p1[i, j]
                swapped.add((i, j)); swapped.add((j, i))
    return od_p2


# =============================================================================
# 4. METRICS, 100m POINT-TO-SEGMENT BUS EXPOSURE, STAKEHOLDERS & FREIGHT
# =============================================================================
def evaluate_stations(net, x, targets):
    rows = []
    for t in targets:
        f_maj = sum(float(x[net.uv_to_eidx[uv]]) for uv in t["edges_maj"] if uv in net.uv_to_eidx)
        f_min = sum(float(x[net.uv_to_eidx[uv]]) for uv in t["edges_min"] if uv in net.uv_to_eidx)
        f_bi = f_maj + f_min
        rows.append({
            "Station_ID": t["sid"], "Group": t["group"], "C_or_F": t["cf"], "Description": t["desc"],
            "Obs_Bi": round(t["obs_bi"], 1), "Mod_Bi": round(f_bi, 1),
            "Err_Bi_Pct": round((f_bi - t["obs_bi"]) / t["obs_bi"] * 100.0, 2),
            "Obs_Maj": round(t["obs_maj"], 1), "Mod_Maj": round(f_maj, 1),
            "Err_Maj_Pct": round((f_maj - t["obs_maj"]) / t["obs_maj"] * 100.0, 2),
            "Obs_Min": round(t["obs_min"], 1), "Mod_Min": round(f_min, 1),
        })
    return pd.DataFrame(rows)


def extract_corridor_metrics(net, x, t_tot, t_bpr, dq, od_mat, od_time):
    corridors = {
        "Key_Bridge":   ([(V_HP_ID, 11763173296)], [(11763173297, V_HP_ID)]),
        "Fort_McHenry": ([(248799809, 2719002559), (631344883, 3650910172)], [(49400692, 631343507), (49473262, 49473153)]),
        "Harbor_Tunnel":([(9660093703, 1690031522)], [(49451594, 49404636)]),
        "Hanover_St":   ([(49438222, 1921377315)], [(1921377315, 49438222)]),
        "I695_SW_Ring": ([(37575698, 37575629)], [(266721638, 9265750741)]),
        "I695_E_Ring":  ([(1334545119, 37575437)], [(37314337, 37578460)]),
    }
    out = {}
    for cname, (emaj, emin) in corridors.items():
        def dir_stats(elist):
            present = [net.uv_to_eidx[uv] for uv in elist if uv in net.uv_to_eidx]
            if not present:
                return 0.0, 0.0, 0.0, 0.0, 0.0
            flw = float(np.sum(x[present]))
            cap = float(np.sum(net.cap[present]))
            wt = x[present] if flw > 0 else np.ones(len(present))
            return flw, (flw / cap if cap > 0 else 0.0), float(np.average(t_tot[present], weights=wt)), float(np.average(t_bpr[present], weights=wt)), float(np.average(dq[present], weights=wt))

        fm, vcm, ttm, tbm, qdm = dir_stats(emaj)
        fs, vcs, tts, tbs, qds = dir_stats(emin)
        out[cname] = {
            "flow_bi": round(fm + fs, 1),
            "flow_dir1": round(fm, 1), "vc_dir1": round(vcm, 3), "t_tot_dir1_min": round(ttm, 2), "t_bpr_dir1_min": round(tbm, 2), "q_delay_dir1_min": round(qdm, 2),
            "flow_dir2": round(fs, 1), "vc_dir2": round(vcs, 3), "t_tot_dir2_min": round(tts, 2), "t_bpr_dir2_min": round(tbs, 2), "q_delay_dir2_min": round(qds, 2),
        }

    real_m = ~net.is_conn
    tstt_hr = float(np.sum(x[real_m] * t_tot[real_m])) / 60.0
    tstt_bpr_hr = float(np.sum(x[real_m] * t_bpr[real_m])) / 60.0
    vc_real = x[real_m] / net.cap[real_m]
    cong_km_85 = float(np.sum(net.length_m[real_m][vc_real > 0.85])) / 1000.0
    m_cc = real_m & net.in_city_core
    cong_city_km_85 = float(np.sum(net.length_m[m_cc][(x[m_cc] / net.cap[m_cc]) > 0.85])) / 1000.0

    nz = len(ZONES)
    num, den, w_time = 0.0, 0.0, 0.0
    for i in range(nz):
        for j in range(nz):
            if i != j and od_mat[i, j] > 0 and od_time[i, j] > 0:
                num += od_mat[i, j] / od_time[i, j]
                den += od_mat[i, j]
                w_time += od_mat[i, j] * od_time[i, j]

    out["_global"] = {
        "TSTT_veh_hr": round(tstt_hr, 1),
        "TSTT_pure_BPR_veh_hr": round(tstt_bpr_hr, 1),
        "Avg_Trip_Min": round(w_time / den if den > 0 else 0.0, 2),
        "E_OD_per_min": round(num / den if den > 0 else 0.0, 5),
        "Congested_km_gt085": round(cong_km_85, 2),
        "CityCore_Congested_km_gt085": round(cong_city_km_85, 2),
    }
    return out


def compute_bus_exposure(net, x, t_tot, x_base_map, t_base_map, bs_df, buffer_m=100.0):
    bs_clean = bs_df[bs_df["dist_to_drive_node_m"] <= 200.0].copy()
    lat0 = math.radians(39.29)
    mx = 111320.0 * math.cos(lat0)
    my = 111132.0
    px = bs_clean["X"].to_numpy() * mx
    py = bs_clean["Y"].to_numpy() * my

    surface_hw = {"primary", "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link", "trunk", "trunk_link"}
    surf_idx = [e for e in range(net.M) if (not net.is_conn[e]) and net.in_city_core[e] and (net.highway[e] in surface_hw)]

    cong_edges = []
    deg_edges = []
    for e in surf_idx:
        vc = float(x[e] / net.cap[e])
        if vc > 0.85:
            cong_edges.append(e)
        if x_base_map is not None and t_base_map is not None:
            uv = (int(net.u_osm[e]), int(net.v_osm[e]))
            x0 = x_base_map.get(uv, 0.0)
            t0 = t_base_map.get(uv, 0.0)
            if t0 > 0 and (float(x[e]) - x0) > 50.0 and (float(t_tot[e]) / t0 > 1.05 or vc > 0.85):
                deg_edges.append(e)

    def stops_within_buffer(edge_list):
        if not edge_list:
            return np.zeros(len(bs_clean), dtype=bool)
        ax = np.array([net.xy[int(net.u_osm[e])][0] * mx for e in edge_list])
        ay = np.array([net.xy[int(net.u_osm[e])][1] * my for e in edge_list])
        bx = np.array([net.xy[int(net.v_osm[e])][0] * mx for e in edge_list])
        by = np.array([net.xy[int(net.v_osm[e])][1] * my for e in edge_list])
        abx = bx - ax; aby = by - ay
        ab2 = np.maximum(abx * abx + aby * aby, 1e-6)
        hit = np.zeros(len(bs_clean), dtype=bool)
        b2 = buffer_m * buffer_m
        for i in range(0, len(edge_list), 128):
            sl = slice(i, i + 128)
            t = np.clip(((px[:, None] - ax[None, sl]) * abx[None, sl] + (py[:, None] - ay[None, sl]) * aby[None, sl]) / ab2[None, sl], 0.0, 1.0)
            dx = px[:, None] - (ax[None, sl] + t * abx[None, sl])
            dy = py[:, None] - (ay[None, sl] + t * aby[None, sl])
            hit |= (np.min(dx * dx + dy * dy, axis=1) <= b2)
        return hit

    m_cong = stops_within_buffer(cong_edges)
    m_deg = stops_within_buffer(deg_edges)

    def count_routes(mask):
        rs_set = set()
        for rs in bs_clean.loc[mask, "Routes_Clean"].dropna():
            rs_set.update([r.strip() for r in str(rs).split(",") if r.strip()])
        return len(rs_set)

    return {
        "valid_stops_le200m": int(len(bs_clean)),
        "outliers_gt200m_filtered": int(len(bs_df) - len(bs_clean)),
        "buffer_m": buffer_m,
        "city_surface_cong_edges_vc_gt085": int(len(cong_edges)),
        "stops_within_100m_vc_gt085": int(m_cong.sum()),
        "ridership_within_100m_vc_gt085": int(bs_clean.loc[m_cong, "Rider_Tota"].sum()),
        "routes_within_100m_vc_gt085": count_routes(m_cong),
        "city_surface_degraded_edges": int(len(deg_edges)),
        "stops_within_100m_degraded": int(m_deg.sum()),
        "ridership_within_100m_degraded": int(bs_clean.loc[m_deg, "Rider_Tota"].sum()),
        "routes_within_100m_degraded": count_routes(m_deg),
    }


def compute_emergency_access(net, t_tot):
    G = net.make_csr(t_tot)
    origs = [net.origin_idx[0], net.origin_idx[1], net.origin_idx[2]]
    hosp_idx = [net.node_to_idx[h] for h in HOSPITAL_NODES]
    dist = dijkstra(G, directed=True, indices=origs)
    out = {}
    for k, zc in enumerate(["Z1", "Z2", "Z3"]):
        t_jhh = float(dist[k, hosp_idx[0]])
        t_ummc = float(dist[k, hosp_idx[1]])
        out[zc] = {"to_JHH_min": round(t_jhh, 2), "to_UMMC_min": round(t_ummc, 2), "nearest_trauma_min": round(min(t_jhh, t_ummc), 2)}
    out["avg_Z1_Z2_Z3_nearest_min"] = round(np.mean([out[z]["nearest_trauma_min"] for z in ["Z1", "Z2", "Z3"]]), 2)
    return out


def compute_stakeholder_kpis(od_mat, od_t_cur, od_t_base, bus_cur, bus_base, emg_cur, emg_base):
    def w_avg(pairs, t_mat):
        num = sum(od_mat[i, j] * t_mat[i, j] for i, j in pairs)
        den = sum(od_mat[i, j] for i, j in pairs)
        return num / den if den > 0 else 0.0

    t_pj_cur, t_pj_base = w_avg([(2, 0), (0, 2)], od_t_cur), w_avg([(2, 0), (0, 2)], od_t_base)
    t_ci_cur, t_ci_base = w_avg([(2,3),(3,2),(4,3),(3,4),(5,3),(3,5)], od_t_cur), w_avg([(2,3),(3,2),(4,3),(3,4),(5,3),(3,5)], od_t_base)
    t_pb_cur, t_pb_base = w_avg([(0,1),(1,0),(0,9),(9,0),(0,8),(8,0),(1,8),(8,1),(0,3),(3,0)], od_t_cur), w_avg([(0,1),(1,0),(0,9),(9,0),(0,8),(8,0),(1,8),(8,1),(0,3),(3,0)], od_t_base)
    t_sub_cur, t_sub_base = w_avg([(3,6),(6,3),(3,7),(7,3),(1,0),(0,1),(1,5),(5,1),(1,6),(6,1),(3,10),(10,3),(3,11),(11,3),(3,12),(12,3)], od_t_cur), w_avg([(3,6),(6,3),(3,7),(7,3),(1,0),(0,1),(1,5),(5,1),(1,6),(6,1),(3,10),(10,3),(3,11),(11,3),(3,12),(12,3)], od_t_base)
    t_pas_cur, t_pas_base = w_avg([(8,9),(9,8)], od_t_cur), w_avg([(8,9),(9,8)], od_t_base)
    t_tou_cur, t_tou_base = w_avg([(8,3),(3,8),(9,3),(3,9),(1,3),(3,1),(10,3),(3,10),(12,3),(3,12)], od_t_cur), w_avg([(8,3),(3,8),(9,3),(3,9),(1,3),(3,1),(10,3),(3,10),(12,3),(3,12)], od_t_base)

    return {
        "City_Residents": {
            "Z3_Z1_port_job_min": round(t_pj_cur, 2),
            "Z3_Z1_delta_min": round(t_pj_cur - t_pj_base, 2),
            "Z3_Z1_delta_pct": round((t_pj_cur - t_pj_base) / max(t_pj_base, 1e-6) * 100.0, 2),
            "city_internal_delta_min": round(t_ci_cur - t_ci_base, 2),
            "bus_stops_100m_degraded": bus_cur["stops_within_100m_degraded"],
            "bus_ridership_100m_degraded": bus_cur["ridership_within_100m_degraded"],
            "bus_stops_100m_vc_gt085": bus_cur["stops_within_100m_vc_gt085"],
            "bus_stops_100m_vc_gt085_delta": bus_cur["stops_within_100m_vc_gt085"] - bus_base["stops_within_100m_vc_gt085"],
            "emergency_Z123_delta_min": round(emg_cur["avg_Z1_Z2_Z3_nearest_min"] - emg_base["avg_Z1_Z2_Z3_nearest_min"], 2),
        },
        "Port_Shipping_Local_Biz": {
            "avg_port_corridor_min": round(t_pb_cur, 2),
            "delta_min": round(t_pb_cur - t_pb_base, 2),
            "delta_pct": round((t_pb_cur - t_pb_base) / max(t_pb_base, 1e-6) * 100.0, 2),
        },
        "Suburban_Commuters": {
            "avg_commute_min": round(t_sub_cur, 2),
            "delta_min": round(t_sub_cur - t_sub_base, 2),
            "delta_pct": round((t_sub_cur - t_sub_base) / max(t_sub_base, 1e-6) * 100.0, 2),
        },
        "Passthrough_Travelers": {
            "Z9_Z10_avg_min": round(t_pas_cur, 2),
            "delta_min": round(t_pas_cur - t_pas_base, 2),
            "delta_pct": round((t_pas_cur - t_pas_base) / max(t_pas_base, 1e-6) * 100.0, 2),
        },
        "Tourists": {
            "gateway_to_CBD_min": round(t_tou_cur, 2),
            "delta_min": round(t_tou_cur - t_tou_base, 2),
            "delta_pct": round((t_tou_cur - t_tou_base) / max(t_tou_base, 1e-6) * 100.0, 2),
        },
    }


def run_freight_subscenario(net0, res0, net1, res1, bs_df):
    bs_ok = bs_df[bs_df["dist_to_drive_node_m"] <= 200.0]
    bus_by_node = bs_ok.groupby("nearest_drive_node")["Rider_Tota"].agg(["count", "sum"]).to_dict("index")

    def trace_path(net, weights, o_z, d_z, ban_set=None, ban_city_surface=False):
        w_mod = weights.copy()
        if ban_set:
            for uv in ban_set:
                if uv in net.uv_to_eidx:
                    w_mod[net.uv_to_eidx[uv]] = 1e9
        if ban_city_surface:
            m_ban = (~net.is_conn) & net.in_city_core & (~np.isin(net.highway, ["motorway", "motorway_link"]))
            w_mod[m_ban] = 1e9
            for uv in [(V_HP_ID, 49506791), (49506791, V_HP_ID)]:
                if uv in net.uv_to_eidx:
                    w_mod[net.uv_to_eidx[uv]] = 1e9

        G = net.make_csr(w_mod)
        oi = net.origin_idx[o_z]; dj = net.dest_idx[d_z]
        _, pred = dijkstra(G, directed=True, indices=[oi], return_predecessors=True)
        p = pred[0]; cur = dj; edges = []
        while cur != oi:
            prv = p[cur]
            edges.append(net.uv_to_eidx[(int(net.nodes[prv]), int(net.nodes[cur]))])
            cur = prv
        edges.reverse()
        real_e = [e for e in edges if not net.is_conn[e]]
        tot_km = float(np.sum(net.length_m[real_e])) / 1000.0
        tot_min = float(np.sum(weights[real_e]))
        used_tunnel = any((int(net.u_osm[e]), int(net.v_osm[e])) in TUNNEL_BANNED_EDGES for e in real_e)
        city_km = float(np.sum(net.length_m[real_e][net.in_city_core[real_e] & (~np.isin(net.highway[real_e], ["motorway", "motorway_link"]))])) / 1000.0
        path_nodes = {int(net.u_osm[e]) for e in real_e} | {int(net.v_osm[e]) for e in real_e}
        exp_stops = sum(bus_by_node[n]["count"] for n in path_nodes if n in bus_by_node)
        exp_riders = sum(bus_by_node[n]["sum"] for n in path_nodes if n in bus_by_node)
        coords = [(net.xy[int(net.u_osm[e])], net.xy[int(net.v_osm[e])]) for e in real_e]
        return {
            "dist_km": round(tot_km, 2), "dist_mi": round(tot_km * 0.621371, 2), "time_min": round(tot_min, 2),
            "used_tunnel": used_tunnel, "city_surface_km": round(city_km, 2),
            "exposed_bus_stops": int(exp_stops), "exposed_bus_ridership": int(exp_riders), "coords": coords,
        }

    base_12 = trace_path(net0, res0["t"], 0, 1); base_21 = trace_path(net0, res0["t"], 1, 0)
    car_12  = trace_path(net1, res1["t"], 0, 1)
    unreg_12 = trace_path(net1, res1["t"], 0, 1, ban_set=TUNNEL_BANNED_EDGES, ban_city_surface=False)
    unreg_21 = trace_path(net1, res1["t"], 1, 0, ban_set=TUNNEL_BANNED_EDGES, ban_city_surface=False)
    comp_12  = trace_path(net1, res1["t"], 0, 1, ban_set=TUNNEL_BANNED_EDGES, ban_city_surface=True)
    comp_21  = trace_path(net1, res1["t"], 1, 0, ban_set=TUNNEL_BANNED_EDGES, ban_city_surface=True)

    assert not unreg_12["used_tunnel"] and not unreg_21["used_tunnel"]
    assert not comp_12["used_tunnel"] and not comp_21["used_tunnel"]

    kb_aadt = 34121.0
    avg_base_km = 0.5 * (base_12["dist_km"] + base_21["dist_km"])
    avg_base_min = 0.5 * (base_12["time_min"] + base_21["time_min"])
    avg_comp_km = 0.5 * (comp_12["dist_km"] + comp_21["dist_km"])
    avg_comp_min = 0.5 * (comp_12["time_min"] + comp_21["time_min"])
    avg_unreg_km = 0.5 * (unreg_12["dist_km"] + unreg_21["dist_km"])
    avg_unreg_min = 0.5 * (unreg_12["time_min"] + unreg_21["time_min"])

    d_km = avg_comp_km - avg_base_km
    d_mi = d_km * 0.621371
    d_min = avg_comp_min - avg_base_min

    theta_table = []
    for theta in [0.01, 0.02, 0.03, 0.1173]:
        daily_veh = kb_aadt * theta
        daily_hr = daily_veh * (d_min / 60.0)
        annual_musd = daily_hr * 90.0 * 300.0 / 1e6
        theta_table.append({
            "theta_pct": round(theta * 100, 2), "daily_trucks": round(daily_veh, 0),
            "pce_equiv_range": f"{daily_veh*2.0:.0f}-{daily_veh*2.5:.0f}",
            "extra_km_per_trip": round(d_km, 2), "extra_mi_per_trip": round(d_mi, 2),
            "extra_min_per_trip": round(d_min, 2), "daily_extra_truck_hr": round(daily_hr, 1),
            "annual_cost_MUSD": round(annual_musd, 2),
        })

    return {
        "base_Z1_to_Z2": {k: v for k, v in base_12.items() if k != "coords"},
        "base_Z2_to_Z1": {k: v for k, v in base_21.items() if k != "coords"},
        "normal_car_detour_Z1_to_Z2": {k: v for k, v in car_12.items() if k != "coords"},
        "unregulated_tunnel_banned_Z1_to_Z2": {k: v for k, v in unreg_12.items() if k != "coords"},
        "unregulated_tunnel_banned_Z2_to_Z1": {k: v for k, v in unreg_21.items() if k != "coords"},
        "compliant_I695W_Z1_to_Z2": {k: v for k, v in comp_12.items() if k != "coords"},
        "compliant_I695W_Z2_to_Z1": {k: v for k, v in comp_21.items() if k != "coords"},
        "summary_avg": {
            "base_km": round(avg_base_km, 2), "base_min": round(avg_base_min, 2),
            "unreg_km": round(avg_unreg_km, 2), "unreg_min": round(avg_unreg_min, 2),
            "unreg_city_surface_km_avg": round(0.5*(unreg_12["city_surface_km"]+unreg_21["city_surface_km"]), 2),
            "unreg_exposed_bus_stops_avg": round(0.5*(unreg_12["exposed_bus_stops"]+unreg_21["exposed_bus_stops"]), 1),
            "compliant_km": round(avg_comp_km, 2), "compliant_min": round(avg_comp_min, 2),
            "compliant_extra_km": round(d_km, 2), "compliant_extra_mi": round(d_mi, 2), "compliant_extra_min": round(d_min, 2),
            "compliant_city_surface_km_avg": round(0.5*(comp_12["city_surface_km"]+comp_21["city_surface_km"]), 2),
            "compliant_exposed_bus_stops_avg": round(0.5*(comp_12["exposed_bus_stops"]+comp_21["exposed_bus_stops"]), 1),
        },
        "theta_sensitivity": theta_table,
        "paths_coords": {"base_12": base_12["coords"], "car_12": car_12["coords"], "unreg_12": unreg_12["coords"], "comp_12": comp_12["coords"]},
    }


# =============================================================================
# 5. MAIN EXECUTION
# =============================================================================
def main():
    t_start = time.time()
    print("Loading cleaned_data/...", flush=True)
    nd = pd.read_csv(os.path.join(DATA_DIR, "nodes_drive_clean.csv"))
    ed = pd.read_csv(os.path.join(DATA_DIR, "edges_drive_clean.csv"), low_memory=False)
    au = pd.read_csv(os.path.join(DATA_DIR, "aadt_stations_unique.csv"))
    bs = pd.read_csv(os.path.join(DATA_DIR, "bus_stops_clean.csv"))

    net0 = RoadNetwork(nd, ed, kb_mode="open")
    net1 = RoadNetwork(nd, ed, kb_mode="closed")
    net2b = RoadNetwork(nd, ed, kb_mode="rebuild_6lane")

    targets_aadt = load_station_targets(au, base_col="AADT (Current)")
    targets_aawdt = load_station_targets(au, base_col="AAWDT (Current)")

    O, D = build_zone_proxies(nd, ed, bs)
    q_prior, _ = build_prior_od(net0, O, D, beta_grav=0.055, target_total_trips=90000.0)
    print("Running 13-Zone Bi-Level Entropy-Regularized ODME (BFW inner solver)...", flush=True)
    od_p1, odme_hist = calibrate_od_odme(net0, q_prior, targets_aadt, outer_iters=14)
    od_p2 = make_p2_od(od_p1)

    pd.DataFrame(od_p1, index=ZONE_NAMES, columns=ZONE_NAMES).round(1).to_csv(os.path.join(OUT_DIR, "od_matrix_P1_calibrated.csv"))
    pd.DataFrame(od_p2, index=ZONE_NAMES, columns=ZONE_NAMES).round(1).to_csv(os.path.join(OUT_DIR, "od_matrix_P2_reverse.csv"))

    print("Solving Core Scenarios with Bi-Conjugate Frank-Wolfe (tol=1e-4, max_iter=500)...", flush=True)
    r_p1_s0      = net0.solve_ue(od_p1, max_iter=500, tol=1e-4)
    r_p1_s1      = net1.solve_ue(od_p1, max_iter=500, tol=1e-4)
    r_p1_s1_bpr  = net1.solve_ue(od_p1, embed_akcelik=False, max_iter=500, tol=1e-4)
    y_aon, _, _  = net1.aon_assign(net1.t0_min, od_p1)
    r_p1_s2_g15  = net0.solve_ue(od_p1 * 1.15, max_iter=500, tol=1e-4)
    r_p1_s1_g15  = net1.solve_ue(od_p1 * 1.15, max_iter=500, tol=1e-4)
    r_p1_s2b_g15 = net2b.solve_ue(od_p1 * 1.15, max_iter=500, tol=1e-4)

    r_p2_s0      = net0.solve_ue(od_p2, max_iter=500, tol=1e-4)
    r_p2_s1      = net1.solve_ue(od_p2, max_iter=500, tol=1e-4)
    r_p2_s2_g15  = net0.solve_ue(od_p2 * 1.15, max_iter=500, tol=1e-4)
    r_p2_s2b_g15 = net2b.solve_ue(od_p2 * 1.15, max_iter=500, tol=1e-4)

    st_eval_df = evaluate_stations(net0, r_p1_s0["x"], targets_aadt)
    st_eval_df.to_csv(os.path.join(OUT_DIR, "table1_calibration_validation.csv"), index=False)

    scenarios = {}
    scen_specs = [
        ("P1_s0_Baseline",      net0,  r_p1_s0,      od_p1,        True),
        ("P1_s1_Collapsed",     net1,  r_p1_s1,      od_p1,        True),
        ("P1_s1_PureBPR_Abl",   net1,  r_p1_s1_bpr,  od_p1,        False),
        ("P1_s2_Rebuild4L_g15", net0,  r_p1_s2_g15,  od_p1 * 1.15, True),
        ("P1_s1_NoReb_g15",     net1,  r_p1_s1_g15,  od_p1 * 1.15, True),
        ("P1_s2B_Exp6L_g15",    net2b, r_p1_s2b_g15, od_p1 * 1.15, True),
        ("P2_s0_Baseline",      net0,  r_p2_s0,      od_p2,        True),
        ("P2_s1_Collapsed",     net1,  r_p2_s1,      od_p2,        True),
        ("P2_s2_Rebuild4L_g15", net0,  r_p2_s2_g15,  od_p2 * 1.15, True),
        ("P2_s2B_Exp6L_g15",    net2b, r_p2_s2b_g15, od_p2 * 1.15, True),
    ]
    for sname, net_cur, r_cur, od_cur, use_ak in scen_specs:
        t_bpr = net_cur.link_time_pure_bpr(r_cur["x"])
        dq = net_cur.queue_delay_only(r_cur["x"]) if use_ak else np.zeros(net_cur.M)
        m = extract_corridor_metrics(net_cur, r_cur["x"], r_cur["t"], t_bpr, dq, od_cur, r_cur["od_time"])
        m["_meta"] = {"rel_gap": round(r_cur["rel_gap"], 6), "iters": r_cur["iters"]}
        scenarios[sname] = m
        print(f"  {sname:22s}: iters={r_cur['iters']:3d}, rel_gap={r_cur['rel_gap']:.6f}, TSTT={m['_global']['TSTT_veh_hr']:,.1f}", flush=True)

    aon_summary = {}
    for cname, e1, e2 in [
        ("Fort_McHenry", [(248799809, 2719002559), (631344883, 3650910172)], [(49400692, 631343507), (49473262, 49473153)]),
        ("Harbor_Tunnel", [(9660093703, 1690031522)], [(49451594, 49404636)]),
        ("Hanover_St", [(49438222, 1921377315)], [(1921377315, 49438222)]),
    ]:
        p1 = [net1.uv_to_eidx[uv] for uv in e1]; p2 = [net1.uv_to_eidx[uv] for uv in e2]
        f1 = float(np.sum(y_aon[p1])); c1 = float(np.sum(net1.cap[p1]))
        f2 = float(np.sum(y_aon[p2])); c2 = float(np.sum(net1.cap[p2]))
        aon_summary[cname] = {"flow_bi": round(f1+f2, 1), "flow_dir1": round(f1, 1), "vc_dir1": round(f1/c1, 3), "flow_dir2": round(f2, 1), "vc_dir2": round(f2/c2, 3)}

    x0_map_p1 = {(int(net0.u_osm[e]), int(net0.v_osm[e])): float(r_p1_s0["x"][e]) for e in range(net0.M)}
    t0_map_p1 = {(int(net0.u_osm[e]), int(net0.v_osm[e])): float(r_p1_s0["t"][e]) for e in range(net0.M)}
    bus_p1_s0 = compute_bus_exposure(net0, r_p1_s0["x"], r_p1_s0["t"], None, None, bs)
    bus_p1_s1 = compute_bus_exposure(net1, r_p1_s1["x"], r_p1_s1["t"], x0_map_p1, t0_map_p1, bs)
    emg_p1_s0 = compute_emergency_access(net0, r_p1_s0["t"])
    emg_p1_s1 = compute_emergency_access(net1, r_p1_s1["t"])
    emg_p1_s2_g15 = compute_emergency_access(net0, r_p1_s2_g15["t"])
    emg_p1_s2b_g15 = compute_emergency_access(net2b, r_p1_s2b_g15["t"])
    stake_p1_s1 = compute_stakeholder_kpis(od_p1, r_p1_s1["od_time"], r_p1_s0["od_time"], bus_p1_s1, bus_p1_s0, emg_p1_s1, emg_p1_s0)

    x0_map_p2 = {(int(net0.u_osm[e]), int(net0.v_osm[e])): float(r_p2_s0["x"][e]) for e in range(net0.M)}
    t0_map_p2 = {(int(net0.u_osm[e]), int(net0.v_osm[e])): float(r_p2_s0["t"][e]) for e in range(net0.M)}
    bus_p2_s0 = compute_bus_exposure(net0, r_p2_s0["x"], r_p2_s0["t"], None, None, bs)
    bus_p2_s1 = compute_bus_exposure(net1, r_p2_s1["x"], r_p2_s1["t"], x0_map_p2, t0_map_p2, bs)
    emg_p2_s0 = compute_emergency_access(net0, r_p2_s0["t"])
    emg_p2_s1 = compute_emergency_access(net1, r_p2_s1["t"])
    stake_p2_s1 = compute_stakeholder_kpis(od_p2, r_p2_s1["od_time"], r_p2_s0["od_time"], bus_p2_s1, bus_p2_s0, emg_p2_s1, emg_p2_s0)

    delta_tstt_p1 = scenarios["P1_s1_Collapsed"]["_global"]["TSTT_veh_hr"] - scenarios["P1_s0_Baseline"]["_global"]["TSTT_veh_hr"]
    delta_tstt_p2 = scenarios["P2_s1_Collapsed"]["_global"]["TSTT_veh_hr"] - scenarios["P2_s0_Baseline"]["_global"]["TSTT_veh_hr"]
    avg_dtstt = 0.5 * (delta_tstt_p1 + delta_tstt_p2)
    annual_delay = avg_dtstt * 1068.0
    annual_musd = annual_delay * 30.0 / 1e6
    construction_impact = {
        "peak_hr_delta_TSTT_P1_veh_hr": round(delta_tstt_p1, 1),
        "peak_hr_delta_TSTT_P2_veh_hr": round(delta_tstt_p2, 1),
        "annual_extra_delay_M_veh_hr": round(annual_delay / 1e6, 3),
        "annual_time_cost_MUSD": round(annual_musd, 1),
        "cumulative_4_5yr_cost_MUSD": round(annual_musd * 4.5, 1),
        "saving_per_1yr_faster_rebuild_MUSD": round(annual_musd, 1),
    }

    freight_res = run_freight_subscenario(net0, r_p1_s0, net1, r_p1_s1, bs)

    print("Running 7-Factor Sensitivity Analysis (BFW)...", flush=True)
    sens_rows = []
    def record_sens(name, r0_s, r1_s, n0_s, n1_s, od_s, alpha=0.15, beta=4.0, T_hr=1.0):
        m0 = extract_corridor_metrics(n0_s, r0_s["x"], r0_s["t"], n0_s.link_time_pure_bpr(r0_s["x"], alpha, beta), n0_s.queue_delay_only(r0_s["x"], T_hr), od_s, r0_s["od_time"])
        m1 = extract_corridor_metrics(n1_s, r1_s["x"], r1_s["t"], n1_s.link_time_pure_bpr(r1_s["x"], alpha, beta), n1_s.queue_delay_only(r1_s["x"], T_hr), od_s, r1_s["od_time"])
        dtstt = m1["_global"]["TSTT_veh_hr"] - m0["_global"]["TSTT_veh_hr"]
        z12_dt = 0.5 * ((r1_s["od_time"][0, 1] - r0_s["od_time"][0, 1]) + (r1_s["od_time"][1, 0] - r0_s["od_time"][1, 0]))
        sens_rows.append({
            "Case": name, "Delta_TSTT_veh_hr": round(dtstt, 1),
            "Delta_TSTT_pct": round(dtstt / m0["_global"]["TSTT_veh_hr"] * 100.0, 2),
            "FMT_Flow_Chg_pct": round((m1["Fort_McHenry"]["flow_bi"] - m0["Fort_McHenry"]["flow_bi"]) / m0["Fort_McHenry"]["flow_bi"] * 100.0, 2),
            "HT_Flow_Chg_pct": round((m1["Harbor_Tunnel"]["flow_bi"] - m0["Harbor_Tunnel"]["flow_bi"]) / m0["Harbor_Tunnel"]["flow_bi"] * 100.0, 2),
            "FMT_Max_VC": round(max(m1["Fort_McHenry"]["vc_dir1"], m1["Fort_McHenry"]["vc_dir2"]), 3),
            "HT_Max_VC": round(max(m1["Harbor_Tunnel"]["vc_dir1"], m1["Harbor_Tunnel"]["vc_dir2"]), 3),
            "Z1_Z2_Delta_Min": round(z12_dt, 2),
        })

    record_sens("0. Baseline (v5.2 Main)", r_p1_s0, r_p1_s1, net0, net1, od_p1)
    od_aawdt, _ = calibrate_od_odme(net0, q_prior * 1.06, targets_aawdt, outer_iters=10)
    record_sens("1. AAWDT×K Weekday Basis", net0.solve_ue(od_aawdt, max_iter=250, tol=2e-4), net1.solve_ue(od_aawdt, max_iter=250, tol=2e-4), net0, net1, od_aawdt)

    n0_r = RoadNetwork(nd, ed, kb_mode="open", use_tunnel_reduction=True)
    n1_r = RoadNetwork(nd, ed, kb_mode="closed", use_tunnel_reduction=True)
    record_sens("2a. Tunnel Cap (7400/3500)", n0_r.solve_ue(od_p1, max_iter=250, tol=2e-4), n1_r.solve_ue(od_p1, max_iter=250, tol=2e-4), n0_r, n1_r, od_p1)

    n0_s = RoadNetwork(nd, ed, kb_mode="open", city_primary_cap=850.0)
    n1_s = RoadNetwork(nd, ed, kb_mode="closed", city_primary_cap=850.0)
    record_sens("2b. City Primary Cap 850", n0_s.solve_ue(od_p1, max_iter=250, tol=2e-4), n1_s.solve_ue(od_p1, max_iter=250, tol=2e-4), n0_s, n1_s, od_p1)

    record_sens("3a. Queue Window T=0.5 h", net0.solve_ue(od_p1, T_hr=0.5, max_iter=250, tol=2e-4), net1.solve_ue(od_p1, T_hr=0.5, max_iter=250, tol=2e-4), net0, net1, od_p1, T_hr=0.5)
    record_sens("3b. Stiffer BPR (α=0.25, β=5)", net0.solve_ue(od_p1, alpha=0.25, beta=5.0, max_iter=250, tol=2e-4), net1.solve_ue(od_p1, alpha=0.25, beta=5.0, max_iter=250, tol=2e-4), net0, net1, od_p1, alpha=0.25, beta=5.0)

    for bg, lbl in [(0.035, "4a. Gravity Prior β=0.035"), (0.080, "4b. Gravity Prior β=0.080")]:
        qp_b, _ = build_prior_od(net0, O, D, beta_grav=bg, target_total_trips=90000.0)
        od_b, _ = calibrate_od_odme(net0, qp_b, targets_aadt, outer_iters=10)
        record_sens(lbl, net0.solve_ue(od_b, max_iter=250, tol=2e-4), net1.solve_ue(od_b, max_iter=250, tol=2e-4), net0, net1, od_b)

    for sc, lbl in [(0.85, "5a. South Ring Length −15%"), (1.15, "5b. South Ring Length +15%")]:
        n0_l = RoadNetwork(nd, ed, kb_mode="open", south_scale=sc)
        n1_l = RoadNetwork(nd, ed, kb_mode="closed", south_scale=sc)
        record_sens(lbl, n0_l.solve_ue(od_p1, max_iter=250, tol=2e-4), n1_l.solve_ue(od_p1, max_iter=250, tol=2e-4), n0_l, n1_l, od_p1)

    for el, lbl in [(0.95, "6a. Post-Collapse Demand −5%"), (0.90, "6b. Post-Collapse Demand −10%")]:
        r1_el = net1.solve_ue(od_p1 * el, max_iter=250, tol=2e-4)
        m0 = scenarios["P1_s0_Baseline"]
        m1 = extract_corridor_metrics(net1, r1_el["x"], r1_el["t"], net1.link_time_pure_bpr(r1_el["x"]), net1.queue_delay_only(r1_el["x"]), od_p1 * el, r1_el["od_time"])
        dtstt = m1["_global"]["TSTT_veh_hr"] - m0["_global"]["TSTT_veh_hr"]
        z12_dt = 0.5 * ((r1_el["od_time"][0, 1] - r_p1_s0["od_time"][0, 1]) + (r1_el["od_time"][1, 0] - r_p1_s0["od_time"][1, 0]))
        sens_rows.append({
            "Case": lbl, "Delta_TSTT_veh_hr": round(dtstt, 1),
            "Delta_TSTT_pct": round(dtstt / m0["_global"]["TSTT_veh_hr"] * 100.0, 2),
            "FMT_Flow_Chg_pct": round((m1["Fort_McHenry"]["flow_bi"] - m0["Fort_McHenry"]["flow_bi"]) / m0["Fort_McHenry"]["flow_bi"] * 100.0, 2),
            "HT_Flow_Chg_pct": round((m1["Harbor_Tunnel"]["flow_bi"] - m0["Harbor_Tunnel"]["flow_bi"]) / m0["Harbor_Tunnel"]["flow_bi"] * 100.0, 2),
            "FMT_Max_VC": round(max(m1["Fort_McHenry"]["vc_dir1"], m1["Fort_McHenry"]["vc_dir2"]), 3),
            "HT_Max_VC": round(max(m1["Harbor_Tunnel"]["vc_dir1"], m1["Harbor_Tunnel"]["vc_dir2"]), 3),
            "Z1_Z2_Delta_Min": round(z12_dt, 2),
        })

    pd.DataFrame(sens_rows).to_csv(os.path.join(OUT_DIR, "table4_sensitivity_analysis.csv"), index=False, encoding="utf-8")

    # Edge flow diff
    f0_map = {(int(net0.u_osm[e]), int(net0.v_osm[e])): (float(r_p1_s0["x"][e]), float(r_p1_s0["x"][e]/net0.cap[e]), float(r_p1_s0["t"][e])) for e in range(net0.M) if not net0.is_conn[e]}
    f1_map = {(int(net1.u_osm[e]), int(net1.v_osm[e])): (float(r_p1_s1["x"][e]), float(r_p1_s1["x"][e]/net1.cap[e]), float(r_p1_s1["t"][e])) for e in range(net1.M) if not net1.is_conn[e]}
    edge_diff_rows = []
    for uv in sorted(set(f0_map.keys()) | set(f1_map.keys())):
        u, v = uv
        if u not in net0.xy or v not in net0.xy: continue
        x0, vc0, _ = f0_map.get(uv, (0.0, 0.0, 0.0))
        x1, vc1, _ = f1_map.get(uv, (0.0, 0.0, 0.0))
        if x0 < 1.0 and x1 < 1.0: continue
        net_ref = net0 if uv in net0.uv_to_eidx else net1
        er = net_ref.uv_to_eidx[uv]
        edge_diff_rows.append({
            "u": u, "v": v, "x_u": net0.xy[u][0], "y_u": net0.xy[u][1], "x_v": net0.xy[v][0], "y_v": net0.xy[v][1],
            "highway": net_ref.highway[er], "in_city_core": bool(net_ref.in_city_core[er]),
            "flow_s0": round(x0, 1), "flow_s1": round(x1, 1), "delta_flow": round(x1 - x0, 1),
            "vc_s0": round(vc0, 3), "vc_s1": round(vc1, 3),
        })
    pd.DataFrame(edge_diff_rows).to_csv(os.path.join(OUT_DIR, "edge_flow_diff_P1.csv"), index=False)

    t2_rows = []
    for sname, m in scenarios.items():
        g = m["_global"]
        t2_rows.append({
            "Scenario": sname,
            "Rel_Gap": m["_meta"]["rel_gap"], "Iters": m["_meta"]["iters"],
            "KB_Flow": m["Key_Bridge"]["flow_bi"], "KB_MaxVC": max(m["Key_Bridge"]["vc_dir1"], m["Key_Bridge"]["vc_dir2"]),
            "FMT_Flow": m["Fort_McHenry"]["flow_bi"], "FMT_MaxVC": max(m["Fort_McHenry"]["vc_dir1"], m["Fort_McHenry"]["vc_dir2"]),
            "FMT_TotMin_Dir1": m["Fort_McHenry"]["t_tot_dir1_min"], "FMT_QDelay_Dir1": m["Fort_McHenry"]["q_delay_dir1_min"],
            "HT_Flow": m["Harbor_Tunnel"]["flow_bi"], "HT_MaxVC": max(m["Harbor_Tunnel"]["vc_dir1"], m["Harbor_Tunnel"]["vc_dir2"]),
            "HT_TotMin_Dir1": m["Harbor_Tunnel"]["t_tot_dir1_min"], "HT_QDelay_Dir1": m["Harbor_Tunnel"]["q_delay_dir1_min"],
            "HAN_Flow": m["Hanover_St"]["flow_bi"], "HAN_MaxVC": max(m["Hanover_St"]["vc_dir1"], m["Hanover_St"]["vc_dir2"]),
            "I695_SW_Flow": m["I695_SW_Ring"]["flow_bi"],
            "TSTT_veh_hr": g["TSTT_veh_hr"], "Avg_Trip_Min": g["Avg_Trip_Min"],
            "E_OD": g["E_OD_per_min"], "Cong_km_gt085": g["Congested_km_gt085"], "City_Cong_km": g["CityCore_Congested_km_gt085"],
        })
    pd.DataFrame(t2_rows).to_csv(os.path.join(OUT_DIR, "table2_scenarios_summary.csv"), index=False)

    t3_rows = [
        {"Group": "City Residents (Port Jobs Z3<->Z1)", "P1_Delta_Min": stake_p1_s1["City_Residents"]["Z3_Z1_delta_min"], "P1_Delta_Pct": stake_p1_s1["City_Residents"]["Z3_Z1_delta_pct"], "P2_Delta_Min": stake_p2_s1["City_Residents"]["Z3_Z1_delta_min"], "P2_Delta_Pct": stake_p2_s1["City_Residents"]["Z3_Z1_delta_pct"], "Key_Note": f"100m degraded surface bus exposure: {bus_p1_s1['stops_within_100m_degraded']} stops ({bus_p1_s1['ridership_within_100m_degraded']} riders); {bus_p1_s1['stops_within_100m_vc_gt085']} stops near V/C>0.85"},
        {"Group": "Port Shipping & Local Businesses", "P1_Delta_Min": stake_p1_s1["Port_Shipping_Local_Biz"]["delta_min"], "P1_Delta_Pct": stake_p1_s1["Port_Shipping_Local_Biz"]["delta_pct"], "P2_Delta_Min": stake_p2_s1["Port_Shipping_Local_Biz"]["delta_min"], "P2_Delta_Pct": stake_p2_s1["Port_Shipping_Local_Biz"]["delta_pct"], "Key_Note": f"Compliant HazMat I-695W detour: +{freight_res['summary_avg']['compliant_extra_mi']} mi (+{freight_res['summary_avg']['compliant_extra_min']} min)"},
        {"Group": "Suburban Commuters", "P1_Delta_Min": stake_p1_s1["Suburban_Commuters"]["delta_min"], "P1_Delta_Pct": stake_p1_s1["Suburban_Commuters"]["delta_pct"], "P2_Delta_Min": stake_p2_s1["Suburban_Commuters"]["delta_min"], "P2_Delta_Pct": stake_p2_s1["Suburban_Commuters"]["delta_pct"], "Key_Note": f"Cross-harbor Z1<->Z2 subset: +{sens_rows[0]['Z1_Z2_Delta_Min']} min"},
        {"Group": "Passthrough Travelers (Z9<->Z10)", "P1_Delta_Min": stake_p1_s1["Passthrough_Travelers"]["delta_min"], "P1_Delta_Pct": stake_p1_s1["Passthrough_Travelers"]["delta_pct"], "P2_Delta_Min": stake_p2_s1["Passthrough_Travelers"]["delta_min"], "P2_Delta_Pct": stake_p2_s1["Passthrough_Travelers"]["delta_pct"], "Key_Note": "I-95/I-895 N-S interstate corridor surge"},
        {"Group": "Tourists (Gateways<->CBD)", "P1_Delta_Min": stake_p1_s1["Tourists"]["delta_min"], "P1_Delta_Pct": stake_p1_s1["Tourists"]["delta_pct"], "P2_Delta_Min": stake_p2_s1["Tourists"]["delta_min"], "P2_Delta_Pct": stake_p2_s1["Tourists"]["delta_pct"], "Key_Note": "Inner Harbor gateway access delay"},
    ]
    pd.DataFrame(t3_rows).to_csv(os.path.join(OUT_DIR, "table3_stakeholders_summary.csv"), index=False)

    freight_coords = freight_res.pop("paths_coords")
    with open(os.path.join(OUT_DIR, "freight_paths_coords.json"), "w", encoding="utf-8") as f:
        json.dump(freight_coords, f)

    val_main = st_eval_df[(st_eval_df["Group"] == "val") & (st_eval_df["Station_ID"] != "BC044")]
    master = {
        "version": "v5.2",
        "runtime_sec": round(time.time() - t_start, 2),
        "algorithm": "Bi-Conjugate Frank-Wolfe (BFW) + Embedded Akcelik Queue Delay + 13-Zone Bi-level Entropy-Regularized WLS ODME (L-BFGS-B)",
        "network_stats": {
            "zones": len(ZONES),
            "N_open": net0.N, "M_open": net0.M, "N_closed": net1.N, "M_closed": net1.M,
            "total_trips_P1": round(float(od_p1.sum()), 1),
            "cal_mape_pct": round(float(st_eval_df[st_eval_df["Group"] == "cal"]["Err_Bi_Pct"].abs().mean()), 2),
            "cal_harbor4_mape_pct": round(float(st_eval_df[st_eval_df["Station_ID"].isin(["T0006","T0007","T0004","B240006"])]["Err_Bi_Pct"].abs().mean()), 2),
            "val_mape_pct": round(float(st_eval_df[st_eval_df["Group"] == "val"]["Err_Bi_Pct"].abs().mean()), 2),
            "val_mainline4_mape_pct": round(float(val_main["Err_Bi_Pct"].abs().mean()), 2),
        },
        "scenarios": scenarios,
        "aon_flow_vc_only": aon_summary,
        "bus_exposure_P1": {"s0": bus_p1_s0, "s1": bus_p1_s1},
        "bus_exposure_P2": {"s0": bus_p2_s0, "s1": bus_p2_s1},
        "emergency_access_P1": {"s0": emg_p1_s0, "s1": emg_p1_s1, "s2_g15": emg_p1_s2_g15, "s2B_g15": emg_p1_s2b_g15},
        "stakeholder_kpis_P1_s1_vs_s0": stake_p1_s1,
        "stakeholder_kpis_P2_s1_vs_s0": stake_p2_s1,
        "construction_4_5yr_impact": construction_impact,
        "freight_option_A": freight_res,
        "sensitivity_summary": sens_rows,
    }
    with open(os.path.join(OUT_DIR, "q1_master_results.json"), "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2, ensure_ascii=False)

    print(f"\nDONE v5.2 in {master['runtime_sec']} s! Cal MAPE={master['network_stats']['cal_mape_pct']}%, Harbor4={master['network_stats']['cal_harbor4_mape_pct']}%, Val(5)={master['network_stats']['val_mape_pct']}%, Val(4 mainline)={master['network_stats']['val_mainline4_mape_pct']}%.", flush=True)
    print(f"Bus 100m degraded (P1): {bus_p1_s1['stops_within_100m_degraded']} stops / {bus_p1_s1['ridership_within_100m_degraded']} riders; near V/C>0.85: {bus_p1_s1['stops_within_100m_vc_gt085']} stops / {bus_p1_s1['ridership_within_100m_vc_gt085']} riders.", flush=True)


if __name__ == "__main__":
    main()
