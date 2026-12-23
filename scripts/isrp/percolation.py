"""Core percolation tools shared by the straight-line (E) and road (N) runs.

Idea: single-linkage clusters at distance d are the connected pieces of the
minimum spanning tree (MST) after removing edges longer than d. So once the MST
is known, adding its edges from shortest to longest (union-find) gives the
whole percolation curve S(d) in one pass.
"""
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree

try:
    from numba import njit
except ImportError:  # works without numba, only slower
    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

EPS = 1e-6  # scipy sparse graphs ignore zero-weight edges, so lengths are kept above this


def read_buildings(run):
    """Buildings from step 01 (row order = bid)."""
    import pyarrow.parquet as pq
    path = run.work / "01_buildings" / "buildings.parquet"
    names = pq.read_schema(path).names
    cols = [c for c in ["bid", "gba_id", "x", "y", "floor_area"] if c in names]
    return pd.read_parquet(path, columns=cols)


# ---------------------------------------------------------------------------
# MST
# ---------------------------------------------------------------------------
def dedupe_min(i, j, w):
    """Keep one edge per unordered pair (the shortest). Needed because scipy
    sparse matrices ADD duplicate entries instead of keeping the minimum."""
    a = np.minimum(i, j).astype(np.int64)
    b = np.maximum(i, j).astype(np.int64)
    keep = a != b
    a, b, w = a[keep], b[keep], w[keep]
    key = a * (np.int64(b.max()) + 1 if len(b) else 1) + b
    order = np.lexsort((w, key))
    key, a, b, w = key[order], a[order], b[order], w[order]
    first = np.ones(len(key), bool)
    first[1:] = key[1:] != key[:-1]
    return a[first], b[first], w[first]


def mst_edges(n, i, j, w):
    """MST (forest) of a candidate edge list. Returns edges sorted by length."""
    i, j, w = dedupe_min(i, j, w)
    w = np.maximum(w, EPS)
    g = coo_matrix((w, (i, j)), shape=(n, n)).tocsr()
    t = minimum_spanning_tree(g).tocoo()
    order = np.argsort(t.data, kind="stable")
    return (t.row[order].astype(np.int64), t.col[order].astype(np.int64),
            t.data[order].astype(np.float64))


# ---------------------------------------------------------------------------
# Union-find sweep
# ---------------------------------------------------------------------------
@njit(cache=True)
def _find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


@njit(cache=True)
def _sweep(n, ei, ej, mass):
    parent = np.arange(n)
    size = np.ones(n, np.int64)
    m = mass.copy()
    L = 1 if n > 0 else 0
    M = m.max() if n > 0 else 0.0
    ss = np.int64(n)
    ncl = n
    k = len(ei)
    outL = np.empty(k, np.int64)
    outM = np.empty(k, np.float64)
    outSS = np.empty(k, np.int64)
    outN = np.empty(k, np.int64)
    for e in range(k):
        a = _find(parent, ei[e])
        b = _find(parent, ej[e])
        if a != b:
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            ss += 2 * size[a] * size[b]
            size[a] += size[b]
            m[a] += m[b]
            ncl -= 1
            if size[a] > L:
                L = size[a]
            if m[a] > M:
                M = m[a]
        outL[e] = L
        outM[e] = M
        outSS[e] = ss
        outN[e] = ncl
    return outL, outM, outSS, outN


class Sweep:
    """Percolation sweep over sorted MST edges.

    n      : number of buildings (all of them - unconnected ones stay single)
    mass   : weight per building (floor area) for the weighted curve
    """

    def __init__(self, n, ei, ej, ew, mass):
        self.n = int(n)
        self.ew = ew
        self.mass = np.asarray(mass, np.float64)
        self.total_mass = float(self.mass.sum())
        self.L, self.M, self.SS, self.NCL = _sweep(self.n, ei, ej, self.mass)
        self.L0, self.M0 = 1, float(self.mass.max())

    def _state(self, d):
        idx = np.searchsorted(self.ew, d, side="right") - 1
        L = np.where(idx >= 0, self.L[np.maximum(idx, 0)], self.L0).astype(np.float64)
        M = np.where(idx >= 0, self.M[np.maximum(idx, 0)], self.M0)
        SS = np.where(idx >= 0, self.SS[np.maximum(idx, 0)], self.n).astype(np.float64)
        NCL = np.where(idx >= 0, self.NCL[np.maximum(idx, 0)], self.n)
        return L, M, SS, NCL

    def curve(self, d_max, step):
        d = np.round(np.arange(0, d_max + step / 2, step), 6)
        L, M, SS, NCL = self._state(d)
        return pd.DataFrame({
            "d_m": d,
            "S_count": L / self.n,                 # largest-cluster share of buildings
            "S_floor": M / self.total_mass,        # largest-cluster share of floor area
            "largest_n": L.astype(np.int64),
            "n_clusters": NCL,
            "chi": (SS - L * L) / self.n,          # mean size of the other clusters (peaks at the transition)
        })

    def jumps(self, curve, col, window, ntop):
        """Largest single jumps of S(d), biggest first; the first one is d_c.

        Rule: d_c = the distance of the single merge that makes the largest-cluster
        share S(d) rise the most.
        `window` is only used for the information column rise_in_window:
        the total rise of S over the `window` metres up to the jump.
        """
        big = (self.L if col == "S_count" else self.M).astype(np.float64)
        tot = self.n if col == "S_count" else self.total_mass
        start = float(self.L0 if col == "S_count" else self.M0)
        before = np.concatenate([[start], big[:-1]])
        rows = []
        if len(self.ew) == 0:
            return pd.DataFrame(rows)
        s_lo = before / tot                   # S just before each MST edge (= merge)
        s_hi = big / tot                      # S just after it
        gain = s_hi - s_lo
        for rank, k in enumerate(np.argsort(-gain, kind="stable")[:ntop], start=1):
            if gain[k] <= 0:
                break
            dc = float(self.ew[k])
            i = np.searchsorted(self.ew, dc - window, side="right") - 1
            s_win = (big[i] if i >= 0 else start) / tot          # S at dc - window
            rows.append({
                "rank": rank, "measure": col, "d_c_m": dc,
                "window_from_m": dc - window, "window_to_m": dc,
                "rise_in_window": float(s_hi[k] - s_win),
                "rise_single_merge": float(gain[k]),
                "S_before": float(s_lo[k]), "S_after": float(s_hi[k]),
            })
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Cluster labels and summaries
# ---------------------------------------------------------------------------
def labels_at(n, ei, ej, ew, d, strict=False):
    """Cluster label per building at distance d (0 = largest cluster).
    strict=True uses edges < d (the state just before a merge at exactly d)."""
    keep = ew < d if strict else ew <= d
    g = coo_matrix((np.ones(int(keep.sum())), (ei[keep], ej[keep])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    counts = np.bincount(lab)
    order = np.argsort(-counts, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank[lab].astype(np.int32)




def cluster_table(lab, x, y, mass, min_n, crs_epsg):
    """One row per cluster with at least min_n buildings (cluster 0 = largest)."""
    from pyproj import Transformer
    df = pd.DataFrame({"cluster": lab, "x": x, "y": y, "floor": mass})
    g = df.groupby("cluster", sort=True)
    t = pd.DataFrame({
        "n_buildings": g.size(),
        "floor_area_m2": g["floor"].sum(),
        "mean_x": g["x"].mean(), "mean_y": g["y"].mean(),
    }).reset_index()
    t = t[t["n_buildings"] >= min_n].reset_index(drop=True)
    t["share_buildings_pct"] = 100 * t["n_buildings"] / len(lab)
    t["share_floor_pct"] = 100 * t["floor_area_m2"] / mass.sum()
    lon, lat = Transformer.from_crs(crs_epsg, 4326, always_xy=True).transform(
        t["mean_x"].to_numpy(), t["mean_y"].to_numpy())
    t["centre_lat"], t["centre_lon"] = np.round(lat, 5), np.round(lon, 5)
    return t


def save_outputs(run, tag, n, ei, ej, ew, b, label_note):
    """Shared output writer for the E and N runs.

    tag : 'E' or 'N'
    b   : buildings DataFrame (bid order) with x, y, floor_area, gba_id
    Writes: Figures/<tag>_percolation_curve.png, Clusters/<tag>_{before,at}_dc[_floor].gpkg,
            working tables (curve, jumps, cluster counts) and labels.
    """
    import geopandas as gpd
    from . import plotting
    from .outlines import cluster_outlines

    cfg, log = run.cfg, run.log
    sw, oc = cfg["sweep"], cfg.get("outlines", {})
    crs = cfg["crs_epsg"]
    x, y = b["x"].to_numpy(), b["y"].to_numpy()
    mass = b["floor_area"].to_numpy()
    s = Sweep(n, ei, ej, ew, mass)
    curve = s.curve(sw["d_max_m"], sw["d_step_m"])
    curve.to_csv(run.wtables / f"curve_{tag}.csv", index=False)
    jumps = pd.concat([s.jumps(curve, "S_count", sw["jump_window_m"], sw["n_top_jumps"]),
                       s.jumps(curve, "S_floor", sw["jump_window_m"], sw["n_top_jumps"])],
                      ignore_index=True)
    jumps.insert(0, "network", tag)
    jumps.to_csv(run.wtables / f"jumps_{tag}.csv", index=False)
    log.info(f"  sharpest jumps ({tag}):\n{jumps.to_string(index=False)}")

    dc = {}
    for col in ("S_count", "S_floor"):
        j = jumps[jumps.measure == col]          # rows are in order of jump size
        if len(j):
            dc[col] = float(j.iloc[0]["d_c_m"])
    plotting.plot_curve(curve, jumps, tag, run.figures / f"{tag}_percolation_curve.png", label_note)

    # ---- cluster labels: fixed distances (counts only) and around d_c (drawn) ----
    labs = {"bid": np.arange(n, dtype=np.int64)}
    if "gba_id" in b:
        labs["gba_id"] = b["gba_id"].to_numpy()
    targets = [(f"d{int(d)}", float(d), False) for d in sw["label_distances_m"]]
    if "S_count" in dc:
        targets += [("before_dc", dc["S_count"], True), ("at_dc", dc["S_count"], False)]
    if "S_floor" in dc:
        targets += [("before_dc_floor", dc["S_floor"], True), ("at_dc_floor", dc["S_floor"], False)]
    summary, drawn = [], {}
    for name, d, strict in targets:
        lab = labels_at(n, ei, ej, ew, d, strict=strict)
        labs[name] = lab
        summary.append({"network": tag, "labels": name, "d_m": d,
                        "n_clusters_total": int(lab.max()) + 1,
                        f"n_clusters_ge_{sw['min_cluster_buildings']}":
                            int((np.bincount(lab) >= sw["min_cluster_buildings"]).sum()),
                        "largest_share_pct": float(100 * (lab == 0).mean())})
        if not name.startswith(("before_dc", "at_dc")):
            continue
        out = run.clusters / f"{tag}_{name}.gpkg"
        key = (d, strict)
        if key not in drawn:          # count and floor-area d_c are often the same -> draw once
            t = cluster_table(lab, x, y, mass, sw["min_cluster_buildings"], crs)
            r = oc.get("radius_m") or d / 2
            log.info(f"  drawing {len(t):,} cluster outlines for {tag}_{name} (circle radius {r:.1f} m)")
            geoms = cluster_outlines(lab, x, y, t["cluster"].to_numpy(), r,
                                     oc.get("cell_m", 10), oc.get("max_cells", 40e6), log)
            g = gpd.GeoDataFrame(t.drop(columns=["mean_x", "mean_y"]), geometry=geoms, crs=f"EPSG:{crs}")
            g["outline_km2"] = g.geometry.area / 1e6
            g["buildings_per_km2"] = g["n_buildings"] / g["outline_km2"]
            g.insert(1, "d_m", round(d, 2))
            g.insert(2, "circle_radius_m", round(r, 2))
            drawn[key] = g
        if out.exists():
            out.unlink()
        drawn[key].to_file(out, driver="GPKG", layer=f"{tag}_{name}")
    pd.DataFrame(labs).to_parquet(run.wdir("labels") / f"labels_{tag}.parquet", index=False)
    pd.DataFrame(summary).to_csv(run.wtables / f"labels_{tag}_summary.csv", index=False)
    return curve, jumps, dc
