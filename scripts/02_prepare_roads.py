"""Step 02 - Build the road graph.

OSM lines are broken into straight pieces between consecutive vertices. Vertices
at the same position (within coord_round_m) become one node, so roads join
wherever OSM ways share a vertex (bridges and tunnels that only cross on the
map do not join, which is correct).

For each network version (config roads.versions):
  all     = every highway class except the excluded ones (expressways)
  vehicle = 'all' without walking-only paths
Pieces in small unconnected parts of the network (total length below
min_component_length_m) are dropped.

Outputs (<work>/02_roads/):
  nodes.parquet             node id, x, y
  segments_<version>.parquet  u, v, length_m, fclass, x1, y1 (= u), x2, y2 (= v)
"""
import numpy as np
import pandas as pd
import pyogrio
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from isrp.config import Run, Timer

run = Run("02_prepare_roads")
cfg, log = run.cfg, run.log
rc = cfg["roads"]

with Timer(log, "read roads"):
    g = pyogrio.read_dataframe(run.roads_src, layer=cfg["paths"].get("roads_layer"),
                               columns=["osm_id", "fclass"], use_arrow=True)
if g.crs is not None and g.crs.to_epsg() != cfg["crs_epsg"]:
    g = g.to_crs(cfg["crs_epsg"])
log.info(f"{len(g):,} OSM ways")
g = g[~g["fclass"].isin(rc["exclude_fclass"])].reset_index(drop=True)
log.info(f"{len(g):,} ways after excluding {rc['exclude_fclass']}")

with Timer(log, "explode to segments"):
    geoms = shapely.get_parts(g.geometry.to_numpy())      # MultiLineString -> LineString
    parent = shapely.get_parts(g.geometry.to_numpy(), return_index=True)[1]
    xy, idx = shapely.get_coordinates(geoms, return_index=True)
    same = idx[1:] == idx[:-1]
    a = np.where(same)[0]
    x1, y1, x2, y2 = xy[a, 0], xy[a, 1], xy[a + 1, 0], xy[a + 1, 1]
    seg_way = parent[idx[a]]
    fclass = g["fclass"].to_numpy()[seg_way]

with Timer(log, "nodes"):
    r = rc["coord_round_m"]
    kx = np.round(xy[:, 0] / r).astype(np.int64)
    ky = np.round(xy[:, 1] / r).astype(np.int64)
    key = kx * (ky.max() + 1) + ky
    uniq, inv = np.unique(key, return_inverse=True)
    first = np.full(len(uniq), -1, np.int64)
    first[inv[::-1]] = np.arange(len(inv))[::-1]
    nodes = pd.DataFrame({"node": np.arange(len(uniq)), "x": xy[first, 0], "y": xy[first, 1]})
    u, v = inv[a], inv[a + 1]
length = np.hypot(x2 - x1, y2 - y1)
seg = pd.DataFrame({"u": u, "v": v, "length_m": length, "fclass": fclass,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2})
seg = seg[seg.u != seg.v]
log.info(f"{len(nodes):,} nodes, {len(seg):,} segments, {seg.length_m.sum() / 1000:,.0f} km")

out_dir = run.wdir("02_roads")
nodes.to_parquet(out_dir / "nodes.parquet", index=False)

rows = []
for ver in rc["versions"]:
    s = seg if ver == "all" else seg[~seg["fclass"].isin(rc["walking_only_fclass"])]
    if ver not in ("all", "vehicle"):
        raise SystemExit(f"unknown road version '{ver}' (use all / vehicle)")
    # one piece per node pair (parallel duplicates in OSM would otherwise add up)
    lo, hi = np.minimum(s.u, s.v), np.maximum(s.u, s.v)
    s = s.assign(_lo=lo, _hi=hi).sort_values(["_lo", "_hi", "length_m"])
    s = s.drop_duplicates(["_lo", "_hi"]).drop(columns=["_lo", "_hi"])
    n = len(nodes)
    gr = coo_matrix((np.ones(len(s)), (s.u.to_numpy(), s.v.to_numpy())), shape=(n, n))
    ncomp, comp = connected_components(gr, directed=False)
    seg_comp = comp[s.u.to_numpy()]
    comp_len = np.bincount(seg_comp, weights=s.length_m.to_numpy(), minlength=ncomp)
    keep = comp_len[seg_comp] >= rc["min_component_length_m"]
    used = np.unique(seg_comp)
    big = comp_len[used]
    rows.append({
        "version": ver,
        "segments": int(keep.sum()),
        "length_km": float(s.length_m.to_numpy()[keep].sum() / 1000),
        "components_before": int(len(used)),
        "components_kept": int((big >= rc["min_component_length_m"]).sum()),
        "dropped_segments": int((~keep).sum()),
        "dropped_km": float(s.length_m.to_numpy()[~keep].sum() / 1000),
        "largest_component_share_of_length": float(big.max() / big.sum()),
    })
    s = s[keep].reset_index(drop=True)
    s.to_parquet(out_dir / f"segments_{ver}.parquet", index=False)
    log.info(f"  {ver:<8} {len(s):>10,} segments  {s.length_m.sum() / 1000:>9,.0f} km  "
             f"largest component {rows[-1]['largest_component_share_of_length']:.1%} of length")
    fc = s.groupby("fclass")["length_m"].sum().div(1000).rename("km").sort_values(ascending=False)
    fc.to_csv(run.wtables / f"02_road_km_by_class_{ver}.csv")

pd.DataFrame(rows).to_csv(run.wtables / "02_road_summary.csv", index=False)
run.done()
