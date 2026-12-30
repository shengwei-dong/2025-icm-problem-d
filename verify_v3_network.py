# -*- coding: utf-8 -*-
"""End-to-end test of the v3 network reconstruction + zone connector sanity."""
import math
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

V = {"55": 55 * 0.44704, "35": 35 * 0.44704}


def hav(a, b):
    (lo1, la1), (lo2, la2) = a, b
    R = 6371000.0
    p1, p2 = math.radians(la1), math.radians(la2)
    h = (math.sin(math.radians(la2 - la1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2)
    return 2 * R * math.asin(math.sqrt(h))


print("=" * 78)
print("A. ZONE CONNECTORS: position, degree, in/out edges, dead-end check")
zones = {
    "Z1 Dundalk/port": ["37582148", "37677132", "1030356845"],
    "Z2 south external": ["v_HP", "v_I97"],
    "Z3 S Baltimore": ["49521022", "49469237", "49437729"],
    "Z4 CBD": ["288278897", "49480794", "49514159"],
    "Z5 W Baltimore": ["49466562", "49457784", "49462180"],
    "Z6 E Baltimore": ["49488617", "2389081131", "49414092"],
    "Z7 N/Towson": ["37622659", "49563379", "49537541"],
    "Z8 W suburb": ["37756260", "9265750727", "960965847"],
    "Z9 NE gateway": ["37407258", "37708474", "387550137"],
    "Z10 SW gateway": ["37707799", "37362344", "37390446", "37851056"],
}
for z, nodes in zones.items():
    print(f"-- {z}")
    for n in nodes:
        if n not in xy:
            print(f"   {n} MISSING")
            continue
        outs = [r for k, r in inc[n] if k == "out" and not r.is_closed_access]
        ins = [r for k, r in inc[n] if k == "in" and not r.is_closed_access]
        otags = sorted({f"{r.name_clean or '-'}|{r.ref_clean or '-'}|{r.highway_clean}|{r.length:.0f}m" for r in outs})[:3]
        itags = sorted({f"{r.name_clean or '-'}|{r.ref_clean or '-'}|{r.highway_clean}|{r.length:.0f}m" for r in ins})[:3]
        flag = "  <-- DEAD END" if (len(outs) + len(ins)) <= 1 else ""
        print(f"   {n} ({xy[n][0]:.4f},{xy[n][1]:.4f}) out={len(outs)} in={len(ins)}{flag}")
        if otags:
            print(f"       OUT: {'; '.join(otags)}")
        if itags:
            print(f"       IN : {'; '.join(itags)}")

print("=" * 78)
print("B. CLOSED I-695 CHAIN: does it connect to the open beltway?")
closed = ed[ed.is_closed_access]
chain = closed[closed.ref_clean.fillna("").str.contains("695")]
chain_nodes = set(chain.u) | set(chain.v)
open695 = ed[(~ed.is_closed_access) & (ed.ref_clean.fillna("").str.contains("695"))]
for n in sorted(chain_nodes):
    o = open695[(open695.u == n) | (open695.v == n)]
    if len(o):
        print(f"   node {n} ({xy[n][0]:.4f},{xy[n][1]:.4f}) has {len(o)} OPEN I-695 edge(s): "
              + "; ".join(f"{r.u}->{r.v} {r.length:.0f}m lanes={r.lanes_num}" for r in o.itertuples()))
    else:
        print(f"   node {n} ({xy[n][0]:.4f},{xy[n][1]:.4f}) has NO open I-695 edge")
print("   closed edges incident to the chain (incl. unnamed ramps):")
for r in closed.itertuples():
    if (r.u in chain_nodes or r.v in chain_nodes) and r.ref_clean != "I 695" and not (
            isinstance(r.ref_clean, float) and math.isnan(r.ref_clean)):
        pass
ramps = closed[(closed.highway_clean == "motorway_link") & (closed.u.isin(chain_nodes) | closed.v.isin(chain_nodes))]
print(f"   unnamed closed motorway_link touching the chain: {len(ramps)}")
for r in ramps.itertuples():
    print(f"      {r.u}->{r.v} len={r.length:.0f}m lanes={r.lanes_num}")

print("=" * 78)
print("C. RECONSTRUCTED NETWORK: does the Key Bridge corridor work end to end?")
stitches = [("2700205168", "49473041", 2130), ("268094742", "37707505", 350),
            ("3219333344", "649805776", 1230), ("649805924", "2723685986", 1720),
            ("37850982", "1931024008", 3640), ("49452282", "37355413", 3560),
            ("4453501435", "649805776", 1460), ("649805924", "49394161", 1730)]
virtual = [("11763173297", "v_HP", 1600, "55"), ("v_HP", "11763173296", 1600, "55"),
           ("v_HP", "v_I97", 9690, "55"), ("v_I97", "v_HP", 9690, "55"),
           ("37384740", "v_I97", 5040, "55"), ("v_I97", "1930984860", 5040, "55"),
           ("v_HP", "49506791", 5100, "35"), ("49506791", "v_HP", 5100, "35")]
span = {("11763173297", "v_HP"), ("v_HP", "11763173296")}

open_closed_695 = set()
for r in chain.itertuples():
    open_closed_695.add((r.u, r.v))
for r in ramps.itertuples():
    open_closed_695.add((r.u, r.v))


def build(with_bridge=True, with_virtual=True):
    adj = defaultdict(list)
    for r in ed.itertuples():
        if r.is_closed_access and (r.u, r.v) not in open_closed_695:
            continue
        adj[r.u].append((r.v, float(r.free_flow_time_sec)))
    for u, v, L in stitches:
        adj[u].append((v, L / V["55"]))
    if with_virtual:
        for u, v, L, sp in virtual:
            if not with_bridge and (u, v) in span:
                continue
            adj[u].append((v, L / V[sp]))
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


adj_open = build(True, True)
adj_closed = build(False, True)

pairs = [
    ("I-97 (v_I97) -> Dundalk Z1 node 37582148", "v_I97", "37582148"),
    ("Dundalk Z1 node 37582148 -> I-97 (v_I97)", "37582148", "v_I97"),
    ("MD173 node 49506791 -> Dundalk 37582148", "49506791", "37582148"),
    ("Dundalk 37582148 -> MD173 node 49506791", "37582148", "49506791"),
    ("I-97 (v_I97) -> CBD Z4 node 288278897", "v_I97", "288278897"),
    ("I-97 (v_I97) -> Harbor tunnel entry 49451594", "v_I97", "49451594"),
    ("bridge north end 11763173296 -> v_HP", "11763173296", "v_HP"),
    ("v_HP -> bridge north end 11763173296", "v_HP", "11763173296"),
]
for label, s, t in pairs:
    a = sp(adj_open, s, t)
    b = sp(adj_closed, s, t)
    fa = f"{a/60:6.2f} min" if a is not None else "UNREACHABLE"
    fb = f"{b/60:6.2f} min" if b is not None else "UNREACHABLE"
    print(f"{label}\n     bridge OPEN: {fa}   bridge CLOSED: {fb}")

print("=" * 78)
print("D. IS THE RESTORED BRIDGE ACTUALLY USED? (path via span vs via tunnels)")
# shortest path from v_I97 to 37582148 with bridge open: does it cross the span?
def path(adj, src, dst):
    dist = {src: 0.0}
    prev = {}
    pq = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == dst:
            break
        if d > dist.get(u, 1e18):
            continue
        for v, t in adj.get(u, []):
            nd_ = d + t
            if nd_ < dist.get(v, 1e18):
                dist[v] = nd_
                prev[v] = u
                heapq.heappush(pq, (nd_, v))
    out = []
    cur = dst
    while cur in prev:
        out.append(cur)
        cur = prev[cur]
    out.append(src)
    return out[::-1]


for label, s, t in [("v_I97 -> 37582148", "v_I97", "37582148"),
                    ("49506791 -> 37582148", "49506791", "37582148")]:
    p = path(adj_open, s, t)
    uses_span = any((p[i], p[i + 1]) in span for i in range(len(p) - 1))
    print(f"{label}: hops={len(p)} uses_bridge_span={uses_span}")
    print(f"   {' -> '.join(p[:6])} ... {' -> '.join(p[-4:])}")

print("=" * 78)
print("E. GEOMETRY SANITY of the invented links")
for u, v, L, sp_ in virtual:
    d = hav(xy[u], xy[v])
    print(f"   {u}->{v}: straight={d:6.0f} m  claimed={L:5d} m  ratio={L/d:4.2f}  speed={sp_}mph"
          f"  fft={L/V[sp_]/60:5.2f} min")
print("   south arc v_HP<->v_I97 real-world check: I-695 Hawkins Point -> I-97 interchange")
print("   v_HP", xy["v_HP"], " v_I97", xy["v_I97"])
