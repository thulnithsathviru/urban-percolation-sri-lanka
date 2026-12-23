"""Organic cluster outlines (buffer-and-dissolve, traced on a grid).

Each building gets a circle of radius r; the circles of one cluster are merged.
With r = d/2 the circles of two buildings linked at distance <= d always touch,
so every cluster is a single shape that follows the built-up area (with holes
where there are large gaps inside it).

To stay fast for clusters of millions of buildings, the merge is done on a
grid: a distance-to-nearest-building surface is computed (scipy EDT) and the
line where that distance equals r is traced as a smooth contour (contourpy,
installed with matplotlib). Accuracy is about one grid cell.
"""
import numpy as np
import shapely
from contourpy import FillType, contour_generator
from scipy.ndimage import distance_transform_edt


def outline(x, y, r, cell_min=10.0, max_cells=40e6):
    """Union of circles of radius r around points (x, y). Returns (geometry, cell size)."""
    pad = r + 3 * cell_min
    x0, y0 = x.min() - pad, y.min() - pad
    W, H = x.max() + pad - x0, y.max() + pad - y0
    c = max(cell_min, float(np.sqrt(W * H / max_cells)))
    pad += 2 * c
    x0, y0 = x.min() - pad, y.min() - pad
    W, H = x.max() + pad - x0, y.max() + pad - y0
    nx, ny = int(np.ceil(W / c)) + 1, int(np.ceil(H / c)) + 1
    free = np.ones((ny, nx), bool)
    free[np.rint((y - y0) / c).astype(np.int64), np.rint((x - x0) / c).astype(np.int64)] = False
    dist = distance_transform_edt(free, sampling=c).astype(np.float32)
    del free
    gx = x0 + np.arange(nx) * c
    gy = y0 + np.arange(ny) * c
    gen = contour_generator(gx, gy, dist, fill_type=FillType.OuterOffset)
    # + 0.75 cell so two circles that just touch are not split by the grid
    pts, offs = gen.filled(-1.0, r + 0.75 * c)
    polys = []
    for p, o in zip(pts, offs):
        rings = [p[o[i]:o[i + 1]] for i in range(len(o) - 1)]
        polys.append(shapely.Polygon(rings[0], rings[1:]))
    if not polys:
        return shapely.Point(float(x.mean()), float(y.mean())).buffer(r), c
    g = polys[0] if len(polys) == 1 else shapely.MultiPolygon(polys)
    return shapely.make_valid(g), c


def cluster_outlines(lab, x, y, clusters, r, cell_min, max_cells, log=None):
    """One outline per cluster id in `clusters` (sorted ids). Returns list of geometries."""
    keep = np.isin(lab, clusters)
    l, xs, ys = lab[keep], x[keep], y[keep]
    order = np.argsort(l, kind="stable")
    l, xs, ys = l[order], xs[order], ys[order]
    ids, start = np.unique(l, return_index=True)
    end = np.append(start[1:], len(l))
    geoms = {}
    for k, (cid, a, b) in enumerate(zip(ids, start, end)):
        geoms[cid], _ = outline(xs[a:b], ys[a:b], r, cell_min, max_cells)
        if log and (k + 1) % 500 == 0:
            log.info(f"      {k + 1:,} / {len(ids):,} outlines")
    return [geoms[c] for c in clusters]
