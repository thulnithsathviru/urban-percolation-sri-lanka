"""Step 05 - Network-distance (network) percolation, d_c(N).

Graph = road nodes + one node where each building meets its road (inserted
into the road piece in order along it) + one node per building joined to its
road point by the access distance. Network distance between two buildings is
therefore access + along-road path + access.

Network MST (Mehlhorn 1988): one multi-source Dijkstra from all buildings gives
every road node its nearest building. Each graph edge whose two ends belong to
different buildings s, t gives a candidate link dist(x) + w(x,y) + dist(y).
The MST of these candidates is an MST of the full building-to-building
network-distance graph, so the network-distance clusters are exact.

Outputs: <work>/05_network/mst_N_<version>.parquet, labels/, clusters/;
         results curve_N_<version>.csv, jumps_N_<version>.csv, figure.
"""
import pandas as pd

from isrp.config import Run, Timer
from isrp.network import build_graph, network_candidates
from isrp.percolation import mst_edges, read_buildings, save_outputs

run = Run("05_network_percolation")
cfg, log = run.cfg, run.log
d_max = float(cfg["sweep"]["d_max_m"])

b = read_buildings(run)
n = len(b)
n_road = len(pd.read_parquet(run.work / "02_roads" / "nodes.parquet", columns=["node"]))
out = run.wdir("05_network")
summary = []

for ver in run.versions():
    log.info(f"--- version: {ver}")
    s = pd.read_parquet(run.work / "02_roads" / f"segments_{ver}.parquet", columns=["u", "v", "length_m"])
    sn = pd.read_parquet(run.work / "04_snap" / f"snap_{ver}.parquet")
    k = len(sn)
    with Timer(log, "build graph"):
        r, c, w, n_nodes, b_node, b_bid = build_graph(
            n_road, s["u"].to_numpy(), s["v"].to_numpy(), s["length_m"].to_numpy(),
            sn["seg"].to_numpy(), sn["t"].to_numpy(), sn["access_m"].to_numpy(), sn["bid"].to_numpy())
        del s, sn
    log.info(f"graph: {n_nodes:,} nodes, {len(r):,} edges ({k:,} of {n:,} buildings snapped)")
    with Timer(log, "multi-source Dijkstra + candidate links"):
        ci, cj, cw = network_candidates(r, c, w, n_nodes, b_node, b_bid, d_max)
        del r, c, w
    log.info(f"{len(ci):,} candidate links")
    with Timer(log, "MST"):
        ei, ej, ew = mst_edges(n, ci, cj, cw)
    log.info(f"MST: {len(ei):,} edges <= {d_max:.0f} m")
    tag = run.ntag(ver)
    pd.DataFrame({"i": ei, "j": ej, "w": ew}).to_parquet(out / f"mst_{tag}.parquet", index=False)
    with Timer(log, "sweep + outputs"):
        curve, jumps, dc = save_outputs(run, tag, n, ei, ej, ew, b, f"network distance, {ver} roads")
    for kk, vv in dc.items():
        log.info(f"d_c(N, {ver}) by {kk}: {vv:.1f} m")
    summary.append({"version": ver, "snapped": k, "unsnapped": n - k,
                    **{f"d_c_{kk}_m": vv for kk, vv in dc.items()}})
pd.DataFrame(summary).to_csv(run.wtables / "05_network_summary.csv", index=False)
run.done()
