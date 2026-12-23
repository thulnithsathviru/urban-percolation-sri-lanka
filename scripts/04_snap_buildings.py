"""Step 04 - Snap every building to its nearest road piece.

For each building: the nearest road segment (exact point-to-line distance),
the position along it (t, metres from the segment's u end) and the access
distance (building centroid -> road). Buildings further than max_access_m
from every road are left unsnapped and stay unconnected in the road run.

Output: <work>/04_snap/snap_<version>.parquet  (bid, seg, t, access_m)
"""
import numpy as np
import pandas as pd
import shapely

from isrp.config import Run, Timer

run = Run("04_snap_buildings")
cfg, log = run.cfg, run.log
sc = cfg["snap"]

b = pd.read_parquet(run.work / "01_buildings" / "buildings.parquet", columns=["bid", "x", "y"])
n = len(b)
bx, by = b["x"].to_numpy(), b["y"].to_numpy()
out_dir = run.wdir("04_snap")
rows = []
for ver in run.versions():
    log.info(f"--- version: {ver}")
    s = pd.read_parquet(run.work / "02_roads" / f"segments_{ver}.parquet",
                        columns=["x1", "y1", "x2", "y2", "length_m"])
    with Timer(log, f"index {len(s):,} segments"):
        coords = np.stack([s[["x1", "y1"]].to_numpy(), s[["x2", "y2"]].to_numpy()], axis=1)
        lines = shapely.linestrings(coords)
        tree = shapely.STRtree(lines)
    parts = []
    cs = int(sc["chunk_size"])
    with Timer(log, "nearest road for all buildings"):
        for start in range(0, n, cs):
            end = min(n, start + cs)
            pts = shapely.points(bx[start:end], by[start:end])
            (pi, si), dist = tree.query_nearest(pts, max_distance=sc["max_access_m"],
                                                return_distance=True, all_matches=False)
            t = shapely.line_locate_point(lines[si], pts[pi])
            parts.append(pd.DataFrame({"bid": pi + start, "seg": si.astype(np.int64),
                                       "t": t, "access_m": dist}))
            log.info(f"    {end:,} / {n:,}")
    snap = pd.concat(parts, ignore_index=True)
    snap["t"] = np.clip(snap["t"].to_numpy(), 0, s["length_m"].to_numpy()[snap["seg"].to_numpy()])
    snap.to_parquet(out_dir / f"snap_{ver}.parquet", index=False)
    a = snap["access_m"].to_numpy()
    q = np.quantile(a, [0.5, 0.9, 0.99]) if len(a) else [np.nan] * 3
    rows.append({
        "version": ver, "buildings": n, "snapped": len(snap),
        "share_snapped": len(snap) / n,
        f"share_access_gt_{sc['far_flag_m']}m": float((a > sc["far_flag_m"]).sum() / n),
        "access_median_m": q[0], "access_p90_m": q[1], "access_p99_m": q[2],
    })
    log.info(f"  {rows[-1]}")
pd.DataFrame(rows).to_csv(run.wtables / "04_snap_summary.csv", index=False)
run.done()
