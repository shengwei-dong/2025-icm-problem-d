# -*- coding: utf-8 -*-
"""Verify the factual claims in the v3 modelling draft (first question).
Read-only: reads cleaned_data/, writes nothing except stdout.
"""
import math
import heapq
from collections import defaultdict
import pandas as pd

BASE = r"C:\Users\32651\Desktop\D题\cleaned_data"
ed = pd.read_csv(BASE + r"\edges_drive_clean.csv", dtype={"u": str, "v": str})
nd = pd.read_csv(BASE + r"\nodes_drive_clean.csv", dtype={"osmid": str})
st = pd.read_csv(BASE + r"\aadt_stations_unique.csv", dtype={"Station ID": str})

xy = {r.osmid: (r.x, r.y) for r in nd.itertuples()}
edge_index = {(r.u, r.v): r for r in ed.itertuples()}
inc = defaultdict(list)
for r in ed.itertuples():
    inc[r.u].append(("out", r))
    inc[r.v].append(("in", r))


def hav(a, b):
    (lo1, la1), (lo2, la2) = a, b
    R = 6371000.0
    p1, p2 = math.radians(la1), math.radians(la2)
    h = (math.sin(math.radians(la2 - la1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2)
    return 2 * R * math.asin(math.sqrt(h))


def show(n):
    return f"{n}({xy[n][0]:.4f},{xy[n][1]:.4f})" if n in xy else f"{n}(MISSING)"


print("=" * 78)
print("1. CITED NODES EXIST?")
cited = ["2700205168", "49473041", "268094742", "37707505", "3219333344", "649805776",
         "649805924", "2723685986", "37850982", "1931024008", "49452282", "37355413",
         "4453501435", "49394161", "11763173296", "11763173297", "49506791", "49413815",
         "37384740", "1930984860", "37707799", "37362344", "37390446", "37851056",
         "37407258", "37708474", "387550137", "960965847", "37756260", "9265750727",
         "248799809", "2719002559", "631344883", "3650910172", "49400692", "631343507",
         "49473262", "49473153", "49451594", "49404636", "9660093703", "1690031522",
         "49438222", "1921377315", "49385641", "632729167", "49472928", "49407881",
         "267904216", "27033798", "27033900", "27033915", "2719719021", "49473282",
         "1334545119", "37575437", "37314337", "37578460", "37575698", "37575629",
         "266721638", "9265750741", "37582148", "37677132", "1030356845", "49521022",
         "49469237", "49437729", "288278897", "49480794", "49514159", "49466562",
         "49457784", "49462180", "49488617", "2389081131", "49414092", "37622659",
         "49563379", "49537541"]
miss = [n for n in cited if n not in xy]
print(f"cited={len(cited)} missing={len(miss)} {miss}")

print("=" * 78)
print("2. STITCH PAIRS: straight-line distance vs claimed length, direction sanity")
stitches = [
    ("I-95 SW NB", "2700205168", "49473041", 2130, "N"),
    ("I-95 SW SB", "268094742", "37707505", 350, "S"),
    ("I-95 NE NB", "3219333344", "649805776", 1230, "N"),
    ("I-95 NE SB", "649805924", "2723685986", 1720, "S"),
    ("I-895 SW NB", "37850982", "1931024008", 3640, "N"),
    ("I-895 SW SB", "49452282", "37355413", 3560, "S"),
    ("I-895 NE NB", "4453501435", "649805776", 1460, "N"),
    ("I-895 NE SB", "649805924", "49394161", 1730, "S"),
]
for name, u, v, claimed, d in stitches:
    if u not in xy or v not in xy:
        print(f"{name}: node missing")
        continue
    dist = hav(xy[u], xy[v])
    dy = xy[v][1] - xy[u][1]
    ok = (dy > 0) if d == "N" else (dy < 0)
    print(f"{name:12s} {show(u)} -> {show(v)}")
    print(f"{'':12s} straight={dist:7.0f} m  claimed={claimed:5d} m  ratio={claimed/dist:4.2f}"
          f"  dlat={dy:+.4f} dir={'OK' if ok else 'WRONG'}")

print("=" * 78)
print("3. DO THE STITCH ENDPOINTS LOOK LIKE FREEWAY ENDS? (incident edges, closed excluded)")
for n in ["2700205168", "49473041", "268094742", "37707505", "3219333344", "649805776",
          "649805924", "2723685986", "37850982", "1931024008", "49452282", "37355413",
          "4453501435", "49394161", "37384740", "1930984860", "49506791"]:
    if n not in xy:
        print(f"{n}: MISSING")
        continue
    outs = [r for k, r in inc[n] if k == "out" and not r.is_closed_access]
    ins = [r for k, r in inc[n] if k == "in" and not r.is_closed_access]
    def desc(rs):
        return "; ".join(sorted({f"{r.name_clean or '-'}|{r.ref_clean or '-'}|{r.highway_clean}|{r.length:.0f}m" for r in rs})[:3])
    print(f"{show(n)} out={len(outs)} in={len(ins)}")
    print(f"    OUT: {desc(outs)}")
    print(f"    IN : {desc(ins)}")

print("=" * 78)
print("4. SHORTEST PATH: is the city-county break real? (free-flow time, closed edges excluded)")
def build(extra=()):
    adj = defaultdict(list)
    for r in ed.itertuples():
        if r.is_closed_access:
            continue
        adj[r.u].append((r.v, float(r.free_flow_time_sec)))
    for (u, v, t) in extra:
        adj[u].append((v, t))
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

V55 = 55 * 0.44704
extra = [(u, v, L / V55) for _, u, v, L, _ in stitches]
base_adj = build()
stitch_adj = build(extra)

tests = [
    ("I-95 SW gateway 37707799 -> Fort McHenry tunnel entry 248799809", "37707799", "248799809"),
    ("I-95 SW gateway 37707799 -> tunnel exit 2719002559", "37707799", "2719002559"),
    ("I-895 SW gateway 37390446 -> Harbor tunnel entry 49451594", "37390446", "49451594"),
    ("I-895 SW gateway 37390446 -> Harbor tunnel exit 49404636", "37390446", "49404636"),
]
for label, s, t in tests:
    a = sp(base_adj, s, t)
    b = sp(stitch_adj, s, t)
    fa = f"{a/60:.2f} min" if a is not None else "UNREACHABLE"
    fb = f"{b/60:.2f} min" if b is not None else "UNREACHABLE"
    print(f"{label}\n    no stitch: {fa}   with stitch: {fb}")

print("=" * 78)
print("5. STATION -> EDGE MAPPING TABLE: do the claimed edges exist?")
mapping = [
    ("T0007", "I-95 Fort McHenry", [("248799809", "2719002559"), ("631344883", "3650910172"),
                                     ("49400692", "631343507"), ("49473262", "49473153")]),
    ("T0004", "I-895 Harbor Tunnel", [("49451594", "49404636"), ("9660093703", "1690031522")]),
    ("B240006", "MD 2 Hanover St", [("49438222", "1921377315"), ("1921377315", "49438222")]),
    ("BC044", "I-895 Frankfurst", [("49385641", "49452282"), ("1931024008", "632729167")]),
    ("B240123", "I-95 Washington Blvd", [("49472928", "49407881"), ("267904216", "27033798")]),
    ("B240124", "I-95 MD 150", [("27033900", "27033915"), ("2719719021", "49473282")]),
    ("B1097", "I-695 US 40 east beltway", [("1334545119", "37575437"), ("37314337", "37578460")]),
    ("B1113", "I-695 Arbutus", [("37575698", "37575629"), ("266721638", "9265750741")]),
]
for sid, label, pairs in mapping:
    print(f"-- {sid} {label}")
    for u, v in pairs:
        r = edge_index.get((u, v))
        if r is None:
            print(f"   ({u}->{v}) NOT AN EDGE")
        else:
            print(f"   ({u}->{v}) {r.name_clean or '-'}|{r.ref_clean or '-'}|{r.highway_clean}"
                  f"|len={r.length:.0f}m|lanes={r.lanes_num}|cap={r.est_capacity_veh_hr}"
                  f"|tunnel={r.is_tunnel}|bridge={r.is_bridge}|oneway={r.oneway}"
                  f"|imputed_lanes={r.lanes_imputed}")

print("=" * 78)
print("6. STATION ARITHMETIC (two-way peak = base*K, main/secondary = base*K*D)")
want = {"T0006": (4737, 2700, 2037), "T0007": (11017, 6280, 4737), "T0004": (6330, 3418, 2912),
        "B240006": (3263, 1938, 1325), "BC044": (5027, 2721, 2306), "B240123": (13269, 6806, 6463),
        "B240124": (10024, 6051, 3973), "B1097": (8484, 4572, 3912), "B1113": (13318, 7089, 6229)}
for _, row in st.iterrows():
    sid = row["Station ID"]
    if sid not in want:
        continue
    aadt = float(row["AADT (Current)"]); aawdt = float(row["AAWDT (Current)"])
    k = float(row["K-Factor"]) / 100; d = float(row["D-Factor"]) / 100
    lanes = row["Number of Lanes"]
    tw_aawdt = aawdt * k; tw_aadt = aadt * k
    print(f"{sid:8s} AADT={aadt:8.0f} AAWDT={aawdt:8.0f} K={k*100:5.2f} D={d*100:5.2f} "
          f"lanes={lanes} C/F={row['Counted / Factored']} NE={row['North-East Split']} SW={row['South-West Split']}")
    print(f"{'':8s} 2way(AAWDT)={tw_aawdt:7.0f} (claim {want[sid][0]})  "
          f"2way(AADT)={tw_aadt:7.0f}  main={tw_aawdt*d:6.0f} (claim {want[sid][1]})  "
          f"sec={tw_aawdt*(1-d):6.0f} (claim {want[sid][2]})  main(AADT base)={tw_aadt*d:6.0f}")
    print(f"{'':8s} desc={row['Station Description']} | section={row['Road Section']}")

print("=" * 78)
print("7. CLOSED-ACCESS EDGES: are 14 of them the I-695 north approach?")
closed = ed[ed.is_closed_access]
print(f"closed total={len(closed)}")
c695 = closed[closed.ref_clean.fillna("").str.contains("695") | closed.name_clean.fillna("").str.contains("695", case=False)]
print(f"closed with 695 in ref/name = {len(c695)}")
for r in c695.itertuples():
    print(f"   {r.u}->{r.v} {r.name_clean or '-'}|{r.ref_clean or '-'}|{r.highway_clean}"
          f"|len={r.length:.0f}m|lanes={r.lanes_num}|cap={r.est_capacity_veh_hr}")
print("-- all closed edges grouped by name/ref --")
for key, g in closed.groupby([closed.name_clean.fillna("-"), closed.ref_clean.fillna("-"), closed.highway_clean]):
    print(f"   {key} n={len(g)} total_len={g.length.sum():.0f}m")

print("=" * 78)
print("8. ARE THE VIRTUAL NODES REALLY OUTSIDE THE GRAPH?")
for label, (lon, lat) in [("v_HP Hawkins Point", (-76.532, 39.209)),
                          ("v_I97 I-695/I-97", (-76.632, 39.202)),
                          ("MD173 point claimed (-76.5861,39.2111)", (-76.5861, 39.2111))]:
    best = None
    for r in nd.itertuples():
        dd = hav((lon, lat), (r.x, r.y))
        if best is None or dd < best[0]:
            best = (dd, r.osmid, r.x, r.y)
    print(f"{label}: nearest node {best[1]} at ({best[2]:.4f},{best[3]:.4f}) dist={best[0]:.0f} m")
print("network bbox: lon", nd.x.min(), nd.x.max(), " lat", nd.y.min(), nd.y.max())
print("node 49506791 coords:", show("49506791"), " 49413815:", show("49413815"))

print("=" * 78)
print("9. ZONE CONNECTOR NODES: which road are they on?")
for n in ["37707799", "37362344", "37390446", "37851056", "37407258", "37708474",
          "387550137", "960965847", "37756260", "9265750727"]:
    if n not in xy:
        print(f"{n}: MISSING")
        continue
    rs = [r for _, r in inc[n]]
    tags = sorted({f"{r.name_clean or '-'}|{r.ref_clean or '-'}|{r.highway_clean}|oneway={r.oneway}|lanes={r.lanes_num}" for r in rs})
    print(f"{show(n)} deg={len(rs)}")
    for t in tags[:6]:
        print(f"     {t}")
