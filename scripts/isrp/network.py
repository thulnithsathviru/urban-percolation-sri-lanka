"""Road graph with buildings attached, and candidate links for the road MST."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .percolation import EPS


def build_graph(n_road, su, sv, sl, snap_seg, snap_t, snap_access, snap_bid):
    """Road nodes + a road point per snapped building (inserted in order along
    its road piece) + a node per building linked to its road point.

    Returns (r, c, w, n_nodes, b_node, b_bid): edge list, node count, the
    graph node of each snapped building and that building's bid.
    """
    order = np.lexsort((snap_t, snap_seg))
    seg, t = snap_seg[order], snap_t[order]
    acc, bid = snap_access[order], snap_bid[order]
    k = len(seg)
    p_id = n_road + np.arange(k)
    b_id = n_road + k + np.arange(k)
    first = np.ones(k, bool); first[1:] = seg[1:] != seg[:-1]
    last = np.ones(k, bool); last[:-1] = seg[1:] != seg[:-1]
    prev_node = np.where(first, su[seg], np.roll(p_id, 1))
    prev_t = np.where(first, 0.0, np.roll(t, 1))
    used = np.zeros(len(su), bool); used[seg] = True
    r = np.concatenate([su[~used], prev_node, p_id[last], p_id])
    c = np.concatenate([sv[~used], p_id, sv[seg[last]], b_id])
    w = np.concatenate([sl[~used], t - prev_t, sl[seg[last]] - t[last], acc])
    return r, c, np.maximum(w, EPS), n_road + 2 * k, b_id, bid


def network_candidates(r, c, w, n_nodes, b_node, b_bid, d_max):
    """Mehlhorn (1988) candidate links between buildings, each <= d_max."""
    G = coo_matrix((w, (r, c)), shape=(n_nodes, n_nodes)).tocsr()
    dist, _, src = dijkstra(G, directed=False, indices=b_node, min_only=True,
                            limit=d_max, return_predecessors=True)
    del G
    sr, sc = src[r], src[c]
    ok = (sr >= 0) & (sc >= 0) & (sr != sc)
    cw = dist[r[ok]] + w[ok] + dist[c[ok]]
    keep = cw <= d_max
    lookup = np.full(n_nodes, -1, np.int64)
    lookup[b_node] = b_bid
    return lookup[sr[ok][keep]], lookup[sc[ok][keep]], cw[keep]
