"""Correctness check: compares the fast methods with brute force on small samples.

  E: tiled Delaunay MST  vs  MST of ALL pairwise straight-line distances
  N: Mehlhorn road MST   vs  MST of ALL pairwise network distances (one Dijkstra per building)

Two MSTs of the same graph always have the same sorted edge lengths, so the
check compares those. Needs steps 01, 02 and 04 to have run.

    python tests/check_against_bruteforce.py [--config ...] [--samples 5] [--box 1500]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from isrp.config import Run  # noqa: E402
from isrp.euclid import euclidean_candidates  # noqa: E402
from isrp.network import build_graph, network_candidates  # noqa: E402
from isrp.percolation import mst_edges  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--samples", type=int, default=5)
ap.add_argument("--box", type=float, default=1500, help="side of each sample square (m)")
ap.add_argument("--max_buildings", type=int, default=600)
args, rest = ap.parse_known_args()
run = Run("check_against_bruteforce", rest)
log, cfg = run.log, run.cfg
d_max = float(cfg["sweep"]["d_max_m"])
ver = run.versions()[0]

b = pd.read_parquet(run.work / "01_buildings" / "buildings.parquet", columns=["bid", "x", "y"])
nodes = pd.read_parquet(run.work / "02_roads" / "nodes.parquet")
seg = pd.read_parquet(run.work / "02_roads" / f"segments_{ver}.parquet", columns=["u", "v", "length_m"])
snap = pd.read_parquet(run.work / "04_snap" / f"snap_{ver}.parquet")
rng = np.random.default_rng(42)


def sorted_mst_weights(D):
    D = np.where(np.isfinite(D) & (D <= d_max), np.maximum(D, 1e-6), 0)
    np.fill_diagonal(D, 0)
    return np.sort(minimum_spanning_tree(D).data)


results = []
tries = 0
while len(results) < args.samples and tries < 200:
    tries += 1
    c = b.iloc[rng.integers(len(b))]
    m = (np.abs(b.x - c.x) < args.box / 2) & (np.abs(b.y - c.y) < args.box / 2)
    sub = b[m]
    if len(sub) < 30:
        continue
    if len(sub) > args.max_buildings:
        sub = sub.sample(args.max_buildings, random_state=1)
    ids = sub["bid"].to_numpy()
    x, y = sub["x"].to_numpy(), sub["y"].to_numpy()
    nb = len(ids)

    # ---- E: tiny tiles so the tiling logic is really exercised ----
    tile = d_max  # smallest allowed tile, so a large --box spans several tiles
    ei, ej, ew, _ = euclidean_candidates(x, y, tile, d_max)
    fast_E = np.sort(mst_edges(nb, ei, ej, ew)[2])
    brute_E = sorted_mst_weights(squareform(pdist(np.column_stack([x, y]))))
    okE = len(fast_E) == len(brute_E) and np.allclose(fast_E, brute_E, atol=1e-6)

    # ---- N: the whole national road graph, sample buildings attached ----
    sn = snap[snap.bid.isin(ids)].copy()
    local = {g: i for i, g in enumerate(ids)}
    sn["lid"] = sn["bid"].map(local)
    r, cc, w, n_nodes, b_node, b_bid = build_graph(
        len(nodes), seg.u.to_numpy(), seg.v.to_numpy(), seg.length_m.to_numpy(),
        sn.seg.to_numpy(), sn.t.to_numpy(), sn.access_m.to_numpy(), sn.lid.to_numpy())
    ci, cj, cw = network_candidates(r, cc, w, n_nodes, b_node, b_bid, d_max)
    fast_N = np.sort(mst_edges(nb, ci, cj, cw)[2])
    G = coo_matrix((w, (r, cc)), shape=(n_nodes, n_nodes)).tocsr()
    # keep only nodes within d_max of some sample building (no path <= d_max leaves them)
    reach = np.isfinite(dijkstra(G, directed=False, indices=b_node, min_only=True, limit=d_max))
    keep = np.where(reach)[0]
    G = G[keep][:, keep]
    pos = np.full(n_nodes, -1, np.int64); pos[keep] = np.arange(len(keep))
    Dn = dijkstra(G, directed=False, indices=pos[b_node], limit=d_max)[:, pos[b_node]]
    full = np.full((nb, nb), np.inf)
    full[np.ix_(b_bid, b_bid)] = Dn
    brute_N = sorted_mst_weights(full)
    okN = len(fast_N) == len(brute_N) and np.allclose(fast_N, brute_N, atol=1e-6)
    # network distance can never be shorter than the straight line
    ratio = fast_N.sum() / fast_E.sum() if fast_E.sum() else np.nan
    results.append({"sample": len(results) + 1, "buildings": nb, "snapped": len(sn),
                    "E_edges": len(fast_E), "E_match": okE,
                    "N_edges": len(fast_N), "N_match": okN,
                    "N_over_E_total_length": ratio})
    log.info(results[-1])

res = pd.DataFrame(results)
res.to_csv(run.wtables / "check_against_bruteforce.csv", index=False)
log.info("\n" + res.to_string(index=False))
log.info("ALL CHECKS PASSED" if res.E_match.all() and res.N_match.all() else "SOME CHECKS FAILED")
run.done()
