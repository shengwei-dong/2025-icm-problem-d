# -*- coding: utf-8 -*-
"""Two targeted checks: Z10 I-95 connector direction; E_KB membership gap risk."""
import heapq
from collections import defaultdict
import pandas as pd

BASE = r"C:\Users\32651\Desktop\D题\cleaned_data"
ed = pd.read_csv(BASE + r"\edges_drive_clean.csv", dtype={"u": str, "v": str})
nd = pd.read_csv(BASE + r"\nodes_drive_clean.csv", dtype={"osmid": str})
xy = {r.osmid: (r.x, r.y) for r in nd.itertuples()}
xy["v_HP"] = (-76.532, 39.209)
xy["v_I97"] = (-76.632, 39.202)
inc = defaultdict(list)
for r in ed.itertuples():
    inc[r.u].append(("out", r))
    inc[r.v].append(("in", r))

print("=" * 78)
print("1. Z9/Z10 FREEWAY CONNECTORS: which way do the incident edges actually run?")
for n in ["37707799", "37362344", "37390446", "37851056", "37407258", "37708474", "387550137"]:
    print(f"-- {n} ({xy[n][0]:.4f},{xy[n][1]:.4f})")
    for k, r in inc[n]:
        if r.highway_clean != "motorway":
            continue
        other = r.v if k == "out" else r.u
        dlat = xy[other][1] - xy[n][1]
        dlon = xy[other][0] - xy[n][0]
        direction = ("N" if dlat > 0 else "S") + ("E" if dlon > 0 else "W")
        print(f"   {k:3s} {r.u}->{r.v} len={r.length:6.0f}m other={other}"
              f"({xy[other][0]:.4f},{xy[other][1]:.4f}) heading={direction}")

print("=" * 78)
print("2. E_KB MEMBERSHIP: is the closed I-695 corridor contiguous from the bridge end?")
closed = ed[ed.is_closed_access]
chain = closed[closed.ref_clean.fillna("").str.contains("695")]
for r in chain.itertuples():
    d1 = abs(xy[r.u][0] - (-76.5227)) + abs(xy[r.u][1] - 39.2213)
    near = "BRIDGE-END" if (r.u in ("11763173296", "11763173297") or r.v in ("11763173296", "11763173297")) else "mid-corridor"
    print(f"   {r.u}->{r.v} len={r.length:5.0f}m  {near}")

bridge_end_edges = {(r.u, r.v) for r in chain.itertuples()
                    if r.u in ("11763173296", "11763173297") or r.v in ("11763173296", "11763173297")}
all_chain = {(r.u, r.v) for r in chain.itertuples()}
ramps = closed[(closed.highway_clean == "motorway_link") & (
    closed.u.isin(set(chain.u) | set(chain.v)) | closed.v.isin(set(chain.u) | set(chain.v)))]
ramp_set = {(r.u, r.v) for r in ramps.itertuples()}
print(f"   bridge-end-adjacent closed edges: {len(bridge_end_edges)}")
print(f"   all named closed I-695 edges: {len(all_chain)}  (+{len(ramp_set)} unnamed ramps = {len(all_chain)+len(ramp_set)})")

V55 = 55 * 0.44704
stitches = [("2700205168", "49473041", 2130), ("268094742", "37707505", 350),
            ("3219333344", "649805776", 1230), ("649805924", "2723685986", 1720),
            ("37850982", "1931024008", 3640), ("49452282", "37355413", 3560),
            ("4453501435", "649805776", 1460), ("649805924", "49394161", 1730)]
virtual = [("11763173297", "v_HP", 1600), ("v_HP", "11763173296", 1600),
           ("v_HP", "v_I97", 9690), ("v_I97", "v_HP", 9690),
           ("37384740", "v_I97", 5040), ("v_I97", "1930984860", 5040),
           ("v_HP", "49506791", 5100), ("49506791", "v_HP", 5100)]


def build(open_set):
    adj = defaultdict(list)
    for r in ed.itertuples():
        if r.is_closed_access and (r.u, r.v) not in open_set:
            continue
        adj[r.u].append((r.v, float(r.free_flow_time_sec)))
    for u, v, L in stitches:
        adj[u].append((v, L / V55))
    for u, v, L in virtual:
        adj[u].append((v, L / V55))
    return adj


def sp(adj, src, dst):
    dist = {src: 0.0}
    pq = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == dst:
            return d
        if d > dist.get(u, 1e18):
            continue
        for v, t in adj.get(u, []):
            nd_ = d + t
            if nd_ < dist.get(v, 1e18):
                dist[v] = nd_
                heapq.heappush(pq, (nd_, v))
    return None


variants = {
    "open ALL closed I-695 + ramps": all_chain | ramp_set,
    "open ONLY bridge-end-adjacent": bridge_end_edges,
}
probes = [("open beltway 37283075 -> v_HP", "37283075", "v_HP"),
          ("v_HP -> open beltway 37283075", "v_HP", "37283075"),
          ("open beltway 1334544861 -> v_HP", "1334544861", "v_HP"),
          ("v_HP -> open beltway 1334544861", "v_HP", "1334544861"),
          ("v_I97 -> bridge north end 11763173296", "v_I97", "11763173296")]
for name, oset in variants.items():
    adj = build(oset)
    print(f"-- {name} ({len(oset)} edges opened)")
    for label, s, t in probes:
        a = sp(adj, s, t)
        print(f"     {label:42s} {'%.2f min' % (a/60) if a is not None else 'UNREACHABLE'}")
