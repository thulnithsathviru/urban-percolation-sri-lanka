"""Step 03 - Straight-line (Euclidean) percolation, d_c(E).

1. Delaunay triangulation of building centroids, tile by tile, each tile with
   a d_max buffer (exact for every d <= d_max - see isrp/euclid.py).
2. Minimum spanning tree (MST) of those candidate edges.
3. Union-find sweep -> S(d) by building count and by floor area, d_c(E),
   cluster labels and cluster hulls.

Outputs: <work>/03_euclidean/mst_E.parquet, labels/, clusters/;
         results tables curve_E.csv, jumps_E.csv, clusters_E_*.csv; figure curve_E.png
"""
import pandas as pd

from isrp.config import Run, Timer
from isrp.euclid import euclidean_candidates
from isrp.percolation import mst_edges, read_buildings, save_outputs

run = Run("03_euclidean_percolation")
cfg, log = run.cfg, run.log
B = float(cfg["sweep"]["d_max_m"])
T = float(cfg["euclidean"]["tile_size_m"])

b = read_buildings(run)
n = len(b)
x, y = b["x"].to_numpy(), b["y"].to_numpy()
log.info(f"{n:,} buildings")

with Timer(log, "tiled Delaunay"):
    ei, ej, ew, n_tiles = euclidean_candidates(x, y, T, B, log)
log.info(f"{n_tiles} non-empty tiles, {len(ei):,} candidate edges")

with Timer(log, "MST"):
    ei, ej, ew = mst_edges(n, ei, ej, ew)
log.info(f"MST: {len(ei):,} edges <= {B:.0f} m  ({n - len(ei):,} separate pieces remain at d_max)")
out = run.wdir("03_euclidean")
pd.DataFrame({"i": ei, "j": ej, "w": ew}).to_parquet(out / "mst_E.parquet", index=False)

with Timer(log, "sweep + outputs"):
    curve, jumps, dc = save_outputs(run, "E", n, ei, ej, ew, b, "straight-line distance")
for k, v in dc.items():
    log.info(f"d_c(E) by {k}: {v:.1f} m")
run.done()
