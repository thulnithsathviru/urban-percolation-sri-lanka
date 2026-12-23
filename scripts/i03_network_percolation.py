"""Step i03 - Network-distance percolation of the road intersections, national d_c(N).

The intersections are nodes of the road graph, so the network distance between two of them is the
shortest path along the roads. Network MST as in the building run (Mehlhorn 1988): one multi-source
Dijkstra from all intersections gives every road node its nearest intersection; every road piece whose
two ends belong to different intersections gives a candidate link. The MST of these links is exactly
the MST of the full intersection-to-intersection network-distance graph.
Outputs: _working files/05_network/mst_N.parquet, labels/labels_N.parquet;
         Clusters/N_before_dc.gpkg, N_at_dc.gpkg; Figures/N_percolation_curve.png
"""
import numpy as np
import pandas as pd

from isrp.config import Run, Timer
from isrp.icn import Out, analyse, read_points
from isrp.network import network_candidates
from isrp.percolation import EPS, mst_edges

run = Run("i03_network_percolation")
cfg, log = run.cfg, run.log
d_max = float(cfg["sweep"]["d_max_m"])
G = run.resolve(cfg["paths"]["road_graph"])
p = read_points(run)
n = len(p)
n_road = len(pd.read_parquet(G / "nodes.parquet", columns=["node"]))
s = pd.read_parquet(G / f"segments_{cfg['intersections']['road_version']}.parquet", columns=["u", "v", "length_m"])
r, c, w = s.u.to_numpy(), s.v.to_numpy(), np.maximum(s.length_m.to_numpy(), EPS)
del s
log.info(f"road graph: {n_road:,} nodes, {len(r):,} pieces; {n:,} intersections")
with Timer(log, "multi-source Dijkstra + candidate links"):
    ci, cj, cw = network_candidates(r, c, w, n_road, p.node.to_numpy(), p.bid.to_numpy(), d_max)
log.info(f"{len(ci):,} candidate links")
with Timer(log, "MST"):
    ei, ej, ew = mst_edges(n, ci, cj, cw)
log.info(f"MST: {len(ei):,} edges <= {d_max:.0f} m ({n - len(ei):,} pieces remain at d_max)")
pd.DataFrame({"i": ei, "j": ej, "w": ew}).to_parquet(run.wdir("05_network") / "mst_N.parquet", index=False)
with Timer(log, "sweep, labels, outlines"):
    res = analyse(Out(run.root), cfg, log, "N", n, ei, ej, ew, p, "Road intersections",
                  cfg["sweep"]["label_distances_m"])
log.info(f"d_c(N) = {res['dc']:.1f} m\n{res['jumps'].to_string(index=False)}")
run.done()
