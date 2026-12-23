"""Candidate edges for the straight-line MST (tiled Delaunay)."""
import numpy as np
from scipy.spatial import Delaunay, QhullError


def tri_edges(px, py):
    """Edges of the Delaunay triangulation of a point set (local ids)."""
    m = len(px)
    if m < 2:
        return np.empty((0, 2), np.int64)
    if m <= 3:
        a, c = np.triu_indices(m, 1)
        return np.stack([a, c], 1)
    pts = np.column_stack([px - px.mean(), py - py.mean()])
    try:
        tri = Delaunay(pts)
    except QhullError:  # all points on one line, etc.
        rng = np.random.default_rng(0)
        tri = Delaunay(pts + rng.normal(0, 1e-3, pts.shape))
    s = tri.simplices
    e = np.concatenate([s[:, [0, 1]], s[:, [1, 2]], s[:, [2, 0]]])
    if len(tri.coplanar):  # points Qhull left out (near-duplicates): link to nearest vertex
        e = np.concatenate([e, tri.coplanar[:, [0, 2]]])
    e.sort(axis=1)
    return np.unique(e, axis=0)


def euclidean_candidates(x, y, tile, buffer, log=None):
    """All Delaunay edges <= buffer, built tile by tile.

    Each tile is triangulated together with points up to `buffer` outside it.
    An MST edge is a Gabriel edge (no other point inside the circle on it), so
    an MST edge of length <= buffer is also a Delaunay edge of any point
    subset holding both ends - it is found in the tile of either end. Each
    edge is kept only by the lower of its two end tiles, so none repeat.
    """
    if buffer > tile:
        raise ValueError("tile size must be at least the buffer (d_max)")
    x0, y0 = x.min(), y.min()
    tx = np.floor((x - x0) / tile).astype(np.int64)
    ty = np.floor((y - y0) / tile).astype(np.int64)
    ntx, nty = int(tx.max()) + 1, int(ty.max()) + 1
    tile_id = tx * nty + ty
    ox = np.argsort(x, kind="stable")
    xs = x[ox]
    EI, EJ, EW = [], [], []
    n_tiles = 0
    for ix in range(ntx):
        lo = np.searchsorted(xs, x0 + ix * tile - buffer, "left")
        hi = np.searchsorted(xs, x0 + (ix + 1) * tile + buffer, "right")
        col = ox[lo:hi]
        ycol = y[col]
        for iy in range(nty):
            t = ix * nty + iy
            sub = col[(ycol >= y0 + iy * tile - buffer) & (ycol <= y0 + (iy + 1) * tile + buffer)]
            if not np.any(tile_id[sub] == t):
                continue
            e = tri_edges(x[sub], y[sub])
            if len(e) == 0:
                continue
            gi, gj = sub[e[:, 0]], sub[e[:, 1]]
            w = np.hypot(x[gi] - x[gj], y[gi] - y[gj])
            keep = (np.minimum(tile_id[gi], tile_id[gj]) == t) & (w <= buffer)
            EI.append(gi[keep]); EJ.append(gj[keep]); EW.append(w[keep])
            n_tiles += 1
            if log and n_tiles % 25 == 0:
                log.info(f"    {n_tiles} tiles done, {sum(len(a) for a in EI):,} edges so far")
    if not EI:
        z = np.empty(0, np.int64)
        return z, z, np.empty(0), 0
    return np.concatenate(EI), np.concatenate(EJ), np.concatenate(EW), n_tiles
