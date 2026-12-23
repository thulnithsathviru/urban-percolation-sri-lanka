"""Step i02 - Euclidean (straight-line) percolation of the road intersections, national d_c(E).

Tiled Delaunay -> MST of the intersections (edges <= d_max) -> union-find sweep -> S(d), d_c(E),
cluster labels at the label distances and at d_c, cluster outlines before / at d_c.
Outputs: _working files/03_euclidean/mst_E.parquet, labels/labels_E.parquet;
         Clusters/E_before_dc.gpkg, E_at_dc.gpkg; Figures/E_percolation_curve.png
"""
import pandas as pd

from isrp.config import Run, Timer
from isrp.euclid import euclidean_candidates
from isrp.icn import Out, analyse, read_points
from isrp.percolation import mst_edges

run = Run("i02_euclidean_percolation")
cfg, log = run.cfg, run.log
B = float(cfg["sweep"]["d_max_m"])
T = max(float(cfg["euclidean"]["tile_size_m"]), B)
p = read_points(run)
n = len(p)
log.info(f"{n:,} intersections")
with Timer(log, "tiled Delaunay"):
    ei, ej, ew, nt = euclidean_candidates(p.x.to_numpy(), p.y.to_numpy(), T, B, log)
log.info(f"{nt} tiles, {len(ei):,} candidate edges")
with Timer(log, "MST"):
    ei, ej, ew = mst_edges(n, ei, ej, ew)
log.info(f"MST: {len(ei):,} edges <= {B:.0f} m ({n - len(ei):,} pieces remain at d_max)")
pd.DataFrame({"i": ei, "j": ej, "w": ew}).to_parquet(run.wdir("03_euclidean") / "mst_E.parquet", index=False)
with Timer(log, "sweep, labels, outlines"):
    r = analyse(Out(run.root), cfg, log, "E", n, ei, ej, ew, p, "Road intersections",
                cfg["sweep"]["label_distances_m"])
log.info(f"d_c(E) = {r['dc']:.1f} m\n{r['jumps'].to_string(index=False)}")
run.done()
