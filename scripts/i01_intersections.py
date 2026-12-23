"""Step i01 - Road intersections (iCN points).

From the road graph of the national building run (step 02: OSM 2021, expressways left out,
vertices shared within 1 cm joined, small unconnected pieces dropped), every node where
min_degree (3) or more road pieces meet is an intersection. Dead ends (1) and plain bends or
way-to-way joins (2) are not.

Outputs:
  <work>/01_points/points.parquet       bid, node (road graph node), x, y, degree
  <intersections_out>/road_intersections_2021.gpkg   (same, for QGIS)
  Tables/intersections_summary.csv
"""
import numpy as np
import pandas as pd

from isrp.config import Run, Timer

run = Run("i01_intersections")
cfg, log = run.cfg, run.log
ic = cfg["intersections"]
G = run.resolve(cfg["paths"]["road_graph"])

with Timer(log, "read road graph"):
    nodes = pd.read_parquet(G / "nodes.parquet")
    s = pd.read_parquet(G / f"segments_{ic['road_version']}.parquet", columns=["u", "v", "length_m"])
log.info(f"road graph: {len(nodes):,} nodes, {len(s):,} pieces, {s.length_m.sum() / 1000:,.0f} km")
deg = np.bincount(np.concatenate([s.u.to_numpy(), s.v.to_numpy()]), minlength=len(nodes))
keep = deg >= ic["min_degree"]
p = pd.DataFrame({"node": nodes["node"].to_numpy()[keep], "x": nodes["x"].to_numpy()[keep],
                  "y": nodes["y"].to_numpy()[keep], "degree": deg[keep]})
p.insert(0, "bid", np.arange(len(p), dtype=np.int64))
counts = pd.Series(deg[deg > 0]).value_counts().sort_index()
log.info("road nodes by degree: " + ", ".join(f"{k}: {v:,}" for k, v in counts.items()))
log.info(f"intersections (degree >= {ic['min_degree']}): {len(p):,}")

out = run.wdir("01_points")
p.to_parquet(out / "points.parquet", index=False)
dout = run.resolve(cfg["paths"]["intersections_out"]); dout.mkdir(parents=True, exist_ok=True)
import geopandas as gpd
gpkg = dout / "road_intersections_2021.gpkg"
if gpkg.exists():
    gpkg.unlink()
gpd.GeoDataFrame(p, geometry=gpd.points_from_xy(p.x, p.y), crs=f"EPSG:{cfg['crs_epsg']}").to_file(
    gpkg, driver="GPKG", layer="intersections")
(dout / "README.txt").write_text(
    "Road intersections of the OSM 2021 road network (all roads and paths except expressways), used for the\n"
    "intersection-based (iCN-style) percolation run. Intersection = road node where 3 or more road pieces meet.\n"
    f"{len(p):,} intersections. Made by scripts/i01_intersections.py.\n",
    encoding="utf-8")
pd.DataFrame([{"road_nodes": int((deg > 0).sum()), "intersections": len(p), "min_degree": ic["min_degree"],
               **{f"degree_{k}": int(v) for k, v in counts.items() if k <= 6},
               "degree_7plus": int((deg >= 7).sum())}]).to_csv(run.tables / "intersections_summary.csv", index=False)
run.done()
