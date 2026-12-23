"""Intersection-based clustering (iCN-style) - shared code.

The points are ROAD INTERSECTIONS instead of buildings (iCN model, Jayasinghe et al. 2021).
Everything else follows the building runs exactly:
  * single-linkage clusters at distance d = the pieces of the minimum spanning tree (MST) after
    removing every MST edge longer than d ("before d" = edges strictly shorter than d);
  * E = Euclidean (straight-line) distance, N = network distance along the roads;
  * S(d) = share of all intersections in the largest cluster;
  * d_c = the single merge that makes S(d) jump the most;
  * outlines = circles of radius d/2 round every intersection, merged per cluster (display only).
No fractal step (the paper used fractal dimension to choose one boundary; here d_c comes from S(d)).
There is no floor area for intersections, so only the count curve is made.

Output folders and file names are the same as in the building runs (Clusters/E_before_dc.gpkg,
Tables/1_thresholds.csv, ...), with "intersections" in place of "buildings" in the field names.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .percolation import Sweep, labels_at, mst_edges

UNIT = "intersections"
FIELD = "n_intersections"


# ---------------------------------------------------------------------------
# folders
# ---------------------------------------------------------------------------
class Out:
    """Folders of one run (national, regional, sub-regional or nested), like isrp.config.Run."""

    def __init__(self, root):
        self.root = Path(root)
        self.clusters = self.root / "Clusters"
        self.figures = self.root / "Figures"
        self.tables = self.root / "Tables"
        self.work = self.root / "_working files"
        self.wtables = self.work / "tables"
        for d in (self.clusters, self.figures, self.tables, self.wtables):
            d.mkdir(parents=True, exist_ok=True)

    def wdir(self, name):
        d = self.work / name
        d.mkdir(parents=True, exist_ok=True)
        return d


def read_points(run):
    """Intersections from step i01 (row order = bid)."""
    return pd.read_parquet(run.work / "01_points" / "points.parquet")


def sort_edges(e):
    """MST edge table (i, j, w) -> arrays sorted by length."""
    o = np.argsort(e["w"].to_numpy(), kind="stable")
    return (e["i"].to_numpy()[o].astype(np.int64), e["j"].to_numpy()[o].astype(np.int64),
            e["w"].to_numpy()[o].astype(np.float64))


# ---------------------------------------------------------------------------
# MSTs of a subset of the intersections
# ---------------------------------------------------------------------------
def restrict(ei, ej, ew, members):
    """National MST edges inside `members` (global ids), renumbered 0..len(members)-1.
    For a single-linkage cluster this is exactly the MST of that cluster (cut property)."""
    pos = np.full(int(max(ei.max(), ej.max())) + 1, -1, np.int64)
    pos[members] = np.arange(len(members))
    a, b = pos[ei], pos[ej]
    k = (a >= 0) & (b >= 0)
    return a[k], b[k], ew[k]


def mst_euclid(x, y, d_max, tile=25000.0, log=None):
    """Straight-line MST (edges <= d_max) of points x, y: tiled Delaunay candidates + Kruskal."""
    from .euclid import euclidean_candidates
    if len(x) < 2:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    if len(x) < 4:                                    # too few for Delaunay: all pairs
        i, j = np.triu_indices(len(x), 1)
        w = np.hypot(x[i] - x[j], y[i] - y[j])
        k = w <= d_max
        return mst_edges(len(x), i[k].astype(np.int64), j[k].astype(np.int64), w[k])
    T = max(float(tile), float(d_max))
    ci, cj, cw, _ = euclidean_candidates(x, y, T, float(d_max), None)
    return mst_edges(len(x), ci, cj, cw)


# ---------------------------------------------------------------------------
# cluster tables and outlines
# ---------------------------------------------------------------------------
def cluster_table(lab, x, y, min_n, crs_epsg, n_total):
    """One row per cluster with at least min_n intersections (cluster 0 = largest)."""
    from pyproj import Transformer
    df = pd.DataFrame({"cluster": lab, "x": x, "y": y})
    g = df.groupby("cluster", sort=True)
    t = pd.DataFrame({FIELD: g.size(), "mean_x": g["x"].mean(), "mean_y": g["y"].mean()}).reset_index()
    t = t[t[FIELD] >= min_n].reset_index(drop=True)
    t["share_intersections_pct"] = 100 * t[FIELD] / n_total
    lon, lat = Transformer.from_crs(crs_epsg, 4326, always_xy=True).transform(
        t["mean_x"].to_numpy(), t["mean_y"].to_numpy())
    t["centre_lat"], t["centre_lon"] = np.round(lat, 5), np.round(lon, 5)
    return t


def write_outlines(path, lab, x, y, d, cfg, n_total, log=None, layer=None):
    """Cluster outlines (circles of radius d/2, merged) of the clusters with min_cluster_points+."""
    import geopandas as gpd
    from .outlines import cluster_outlines
    oc = cfg.get("outlines", {})
    crs = cfg["crs_epsg"]
    min_n = int(cfg["sweep"]["min_cluster_points"])
    t = cluster_table(lab, x, y, min_n, crs, n_total)
    r = oc.get("radius_m") or d / 2
    geoms = cluster_outlines(lab, x, y, t["cluster"].to_numpy(), r, oc.get("cell_m", 10),
                             oc.get("max_cells", 40e6), log) if len(t) else []
    g = gpd.GeoDataFrame(t.drop(columns=["mean_x", "mean_y"]), geometry=list(geoms), crs=f"EPSG:{crs}")
    g["outline_km2"] = g.geometry.area / 1e6
    g["intersections_per_km2"] = g[FIELD] / g["outline_km2"].where(g["outline_km2"] > 0)
    g.insert(1, "d_m", round(d, 2))
    g.insert(2, "circle_radius_m", round(r, 2))
    path = Path(path)
    tmp = path.with_suffix(".tmp.gpkg")
    for q in (tmp, path):
        if q.exists():
            q.unlink()
    g.to_file(tmp, driver="GPKG", layer=layer or path.stem)
    tmp.replace(path)
    return g


# ---------------------------------------------------------------------------
# one network of one run: S(d), d_c, labels, outlines
# ---------------------------------------------------------------------------
def analyse(out, cfg, log, tag, n, ei, ej, ew, p, title="", label_distances=(), plot=True):
    """tag 'E' or 'N'. p = the run's intersections (local order) with x, y (node, bid optional).
    Writes Clusters/<tag>_{before,at}_dc.gpkg, Figures/<tag>_percolation_curve.png, working tables
    and labels. Returns a dict with curve, jumps, d_c and the summary row."""
    from . import plotting
    plotting.set_unit(UNIT)
    plotting.ZOOM_MAX = cfg["sweep"]["d_max_m"] / 1000
    sw = cfg["sweep"]
    min_n = int(sw["min_cluster_points"])
    x, y = p["x"].to_numpy(), p["y"].to_numpy()
    s = Sweep(n, ei, ej, ew, np.ones(n))
    curve = s.curve(sw["d_max_m"], sw["d_step_m"]).drop(columns=["S_floor"])
    jumps = s.jumps(curve, "S_count", sw["jump_window_m"], sw["n_top_jumps"])
    if not len(jumps):                                     # a single point / no merge at all
        return None
    jumps.insert(0, "network", tag)
    dc = float(jumps.iloc[0]["d_c_m"])
    curve.to_csv(out.wtables / f"curve_{tag}.csv", index=False)
    jumps.to_csv(out.wtables / f"jumps_{tag}.csv", index=False)
    if log:
        log.info(f"  {tag}: d_c = {dc:.1f} m  (S {100 * jumps.iloc[0].S_before:.1f}% -> "
                 f"{100 * jumps.iloc[0].S_after:.1f}%)")
    if plot:
        plotting.TITLE_PREFIX = f"{title} - " if title else ""
        plotting.plot_curve(curve, jumps, tag, out.figures / f"{tag}_percolation_curve.png")

    labs = {"pid": np.arange(n, dtype=np.int64)}
    if "bid" in p:
        labs["bid"] = p["bid"].to_numpy()
    targets = [(f"d{int(d)}", float(d), False) for d in label_distances]
    targets += [("before_dc", dc, True), ("at_dc", dc, False)]
    summary = []
    for name, d, strict in targets:
        lab = labels_at(n, ei, ej, ew, d, strict=strict)
        labs[name] = lab
        cnt = np.bincount(lab)
        summary.append({"network": tag, "labels": name, "d_m": d, "n_clusters_total": len(cnt),
                        f"n_clusters_ge_{min_n}": int((cnt >= min_n).sum()),
                        "n_clusters_ge_100": int((cnt >= 100).sum()),
                        "n_clusters_ge_1000": int((cnt >= 1000).sum()),
                        "largest_n": int(cnt[0]), "largest_share_pct": float(100 * cnt[0] / n),
                        "second_n": int(cnt[1]) if len(cnt) > 1 else 0})
        if name in ("before_dc", "at_dc"):
            write_outlines(out.clusters / f"{tag}_{name}.gpkg", lab, x, y, d, cfg, n, None)
    pd.DataFrame(labs).to_parquet(out.wdir("labels") / f"labels_{tag}.parquet", index=False)
    summ = pd.DataFrame(summary)
    summ.to_csv(out.wtables / f"labels_{tag}_summary.csv", index=False)
    return {"curve": curve, "jumps": jumps, "dc": dc, "summary": summ, "labels": labs, "n": n}


def write_tables(out, res, extra=None):
    """Tables/1_thresholds.csv, 2_largest_jumps.csv, 3_percolation_curves.csv in the building-run
    format (weighted_by = intersections). res = {"E": analyse(...), "N": analyse(...)}."""
    E, N = res.get("E"), res.get("N")
    row = {"weighted_by": UNIT, "road_network": "all"}
    row["d_c_E_m"] = round(E["dc"], 1) if E else None
    row["d_c_N_m"] = round(N["dc"], 1) if N else None
    row["ribbon_index_RI"] = round(N["dc"] / E["dc"], 3) if E and N else None
    for tag, r in (("E", E), ("N", N)):
        j = r["jumps"].iloc[0] if r else None
        row[f"{tag}_largest_cluster_before_pct"] = round(100 * j.S_before, 1) if r else None
        row[f"{tag}_largest_cluster_after_pct"] = round(100 * j.S_after, 1) if r else None
    for tag, r in (("E", E), ("N", N)):
        if r:
            b = r["summary"][r["summary"].labels == "before_dc"].iloc[0]
            row[f"{tag}_clusters_ge_100_before_dc"] = int(b["n_clusters_ge_100"])
            row[f"{tag}_largest_before_n"] = int(b["largest_n"])
    row["n_intersections"] = (E or N)["n"]
    row.update(extra or {})
    pd.DataFrame([row]).to_csv(out.tables / "1_thresholds.csv", index=False)
    rows = []
    for tag, r in (("E", E), ("N", N)):
        if not r:
            continue
        for _, j in r["jumps"].iterrows():
            rows.append({"network": tag, "weighted_by": UNIT, "rank": int(j["rank"]), "d_m": round(j.d_c_m, 1),
                         "largest_cluster_before_pct": round(100 * j.S_before, 2),
                         "largest_cluster_after_pct": round(100 * j.S_after, 2),
                         "rise_in_10m_window_pct": round(100 * j.rise_in_window, 2),
                         "rise_from_single_merge_pct": round(100 * j.rise_single_merge, 2)})
    pd.DataFrame(rows).to_csv(out.tables / "2_largest_jumps.csv", index=False)
    cv = None
    for tag, r in (("E", E), ("N", N)):
        if r:
            c = r["curve"][["d_m", "S_count"]].rename(columns={"S_count": f"S_{tag}"})
            cv = c if cv is None else cv.merge(c, on="d_m", how="outer")
    if cv is not None:
        cv.sort_values("d_m").to_csv(out.tables / "3_percolation_curves.csv", index=False)
    return row
