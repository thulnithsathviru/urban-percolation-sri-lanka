"""Step 00 - Cut clusters out of a finished run, so each can be analysed on its own.

This is how the study moves down a scale: national -> regional -> sub-regional.
A cluster can name its own source_run (a run folder); otherwise national_run is used.

For each network in the config (E = straight-line, N = network-distance) and each cluster
listed there (rank 0 = largest cluster of that network's layer, e.g. N before d_c):

  boundary   the cluster's organic outline from the national run   -> <N>_<C1>_boundary.gpkg
             + the area within road_buffer_m of it                    -> <N>_<C1>_road_extent.gpkg
  buildings  EXACT cluster members, not a clip: every building whose national cluster label
             is this cluster (matched on gba_id). A clip would also pick up small clusters
             lying inside the outline.
             -> <N>_<C1>_buildings_points.gpkg      (GBA centroid points, all attributes)
             -> <N>_<C1>_buildings_footprints.gpkg  (GBA footprint polygons, all attributes)
  roads      OSM roads clipped to the road extent (all attributes) -> <N>_<C1>_roads.gpkg

Folders:  <data_out>/<N>_based_clusters/<N>_<folder>/   (+ README.txt)
          <results_out>/<N>_<folder>/                    (empty, for the cluster runs)
Resumable: a finished buildings file (right building count, no leftover -journal file) is kept.

Run:  python scripts/00_extract_clusters.py --config configs/regions.yaml [--network N] [--only C1]
"""
import argparse
import sys
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio
import shapely
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from isrp.outlines import outline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(ROOT / "configs" / "regions.yaml"))
ap.add_argument("--network", default=None, help="only this network: E or N")
ap.add_argument("--only", default=None, help="only these cluster ids, comma-separated, e.g. C1 or C4,C5")
args = ap.parse_args()
cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
for _k in ("national_run", "gba_points", "gba_footprints", "roads", "data_out", "results_out"):
    if cfg.get(_k):
        cfg[_k] = str(ROOT / cfg[_k])          # relative paths start at the repository root
for _c in cfg["clusters"]:
    if _c.get("source_run"):
        _c["source_run"] = str(ROOT / _c["source_run"])
T0 = time.time()
KIND = {"E": "straight-line", "N": "network-distance"}


def log(msg):
    print(f"{time.strftime('%H:%M:%S')}  {msg}", flush=True)


nat = Path(cfg["national_run"])
col = cfg["labels_column"]
data_root, res_root = Path(cfg["data_out"]), Path(cfg["results_out"])
networks = [args.network] if args.network else list(cfg["networks"])
only = set(args.only.split(",")) if args.only else None            # e.g. C3 or C4,C5,C6
base_clusters = [c for c in cfg["clusters"] if not only or c["id"] in only]
chunk = int(cfg.get("chunk_size", 250000))
log(f"networks {networks}, clusters {[c['id'] for c in base_clusters]}")

roads_all = None
xy_all = None


def extract_members(src, kind, clusters, id_of, dirs):
    ids = pyogrio.read_dataframe(src, columns=["gba_id"], read_geometry=False, fid_as_index=True)
    log(f"  {kind}: scanned {len(ids):,} features in {Path(src).name}")
    who = ids["gba_id"].astype(str).map(id_of)
    del ids
    written = {}
    for c in clusters:
        cid = c["cid"]
        out = dirs[cid] / f"{cid}_buildings_{kind}.gpkg"
        journal = Path(str(out) + "-journal")
        fids = who.index[who.to_numpy() == cid].to_numpy()
        if out.exists() and not journal.exists():
            try:
                have = pyogrio.read_info(out)["features"]
            except Exception:
                have = -1
            if have == len(fids):
                log(f"    {cid} {kind}: already complete ({have:,}) - kept")
                written[cid] = have
                continue
        for f in (out, journal):
            if f.exists():
                f.unlink()
        written[cid] = 0
        for a in range(0, len(fids), chunk):
            part = pyogrio.read_dataframe(src, fids=fids[a:a + chunk])
            pyogrio.write_dataframe(part, out, layer=f"{cid}_buildings_{kind}", driver="GPKG",
                                    append=a > 0)
            written[cid] += len(part)
            log(f"    {cid} {kind}: {written[cid]:,} / {len(fids):,}")
    return written


for net in networks:
    clusters = [dict(c, cid=f"{net}_{c['id']}", dname=f"{net}_{c['folder']}") for c in base_clusters
                if net in c.get("networks", cfg["networks"])]       # a cluster can be limited to N or E
    if not clusters:
        continue
    log(f"===== {net}-based clusters ({KIND[net]}) =====")
    data_out = data_root / f"{net}_based_clusters"

    # ---- 1. members of each cluster from its source run's labels ---------------------------
    members, member_xy, id_of = {}, {}, {}
    for srcdir in sorted({c.get("source_run", str(nat)) for c in clusters}):
        src = Path(srcdir)
        lab = pd.read_parquet(src / "_working files" / "labels" / f"labels_{net}.parquet",
                              columns=["bid", "gba_id", col])
        xy_src = pd.read_parquet(src / "_working files" / "01_buildings" / "buildings.parquet",
                                 columns=["bid", "x", "y"]).set_index("bid")
        for c in clusters:
            if c.get("source_run", str(nat)) != srcdir:
                continue
            m = (lab[col] == c["rank"]).to_numpy()
            members[c["cid"]] = lab.loc[m, "gba_id"].astype(str).tolist()
            member_xy[c["cid"]] = xy_src.loc[lab.loc[m, "bid"], ["x", "y"]].to_numpy()
            for g in members[c["cid"]]:
                id_of[g] = c["cid"]
            log(f"  {c['cid']} {c['name']}: {len(members[c['cid']]):,} buildings "
                f"({src.name} {net} rank {c['rank']})")
        del lab, xy_src

    # ---- 2. boundaries and road extents ----------------------------------------------------
    dirs, extents, rows, bnd_cache = {}, {}, {}, {}
    for c in clusters:
        cid = c["cid"]
        bnd_src = Path(c.get("source_run", str(nat))) / "Clusters" / f"{net}_{col}.gpkg"
        if bnd_src not in bnd_cache:
            bnd_cache[bnd_src] = gpd.read_file(bnd_src)
        bnd = bnd_cache[bnd_src]
        d = data_out / c["dname"]
        d.mkdir(parents=True, exist_ok=True)
        dirs[cid] = d
        b = bnd[bnd["cluster"] == c["rank"]].copy()
        if len(b) != 1:
            sys.exit(f"cluster rank {c['rank']} not found in {bnd_src}")
        rows[cid] = b.iloc[0]
        b.insert(0, "cluster_id", cid)
        b.insert(1, "cluster_name", c["name"])
        b.insert(2, "network", KIND[net])
        b.insert(3, "source_region", c.get("region", ""))
        b.to_file(d / f"{cid}_boundary.gpkg", layer=f"{cid}_boundary", driver="GPKG")
        pxy = member_xy[cid]
        ext, _ = outline(pxy[:, 0], pxy[:, 1], cfg["road_buffer_m"] + float(b["circle_radius_m"].iloc[0]),
                         cell_min=25.0, max_cells=40e6)
        extents[cid] = ext
        gpd.GeoDataFrame({"cluster_id": [cid], "buffer_m": [cfg["road_buffer_m"]]}, geometry=[ext],
                         crs=bnd.crs).to_file(d / f"{cid}_road_extent.gpkg", layer=f"{cid}_road_extent",
                                              driver="GPKG")
        log(f"  {cid} boundary + road extent written ({rows[cid]['outline_km2']:,.0f} km2)")
    del member_xy

    # ---- 3. buildings ----------------------------------------------------------------------
    pts = extract_members(cfg["gba_points"], "points", clusters, id_of, dirs)
    fps = extract_members(cfg["gba_footprints"], "footprints", clusters, id_of, dirs)
    del id_of

    # ---- 4. roads (fast clip: roads fully inside kept whole, only edge-crossing roads cut) ----
    if roads_all is None:
        roads_all = pyogrio.read_dataframe(cfg["roads"], layer=cfg.get("roads_layer"))
        if roads_all.crs is not None and roads_all.crs.to_epsg() != bnd.crs.to_epsg():
            roads_all = roads_all.to_crs(bnd.crs)
    road_stats = {}
    for c in clusters:
        cid, ext = c["cid"], extents[c["cid"]]
        cand = roads_all.iloc[roads_all.sindex.query(ext, predicate="intersects")].copy()
        shapely.prepare(ext)
        g = cand.geometry.to_numpy()
        inside = shapely.contains_properly(ext, g)
        g[~inside] = shapely.intersection(g[~inside], ext)
        cand = cand.set_geometry(g)
        cand = cand[~cand.geometry.is_empty].explode(index_parts=False).reset_index(drop=True)
        cand = cand[cand.geom_type == "LineString"]
        out = dirs[cid] / f"{cid}_roads.gpkg"
        if out.exists():
            out.unlink()
        cand.to_file(out, layer=f"{cid}_roads", driver="GPKG")
        road_stats[cid] = (len(cand), cand.length.sum() / 1000)
        log(f"  {cid} roads: {len(cand):,} lines, {road_stats[cid][1]:,.0f} km")

    # ---- 5. README per cluster + results folders -------------------------------------------
    for c in clusters:
        cid, r = c["cid"], rows[c["cid"]]
        minx, miny, maxx, maxy = r.geometry.bounds
        txt = f"""Cluster {cid} - {c['name']}  ({net}-based = {KIND[net]} cluster)
Extracted {time.strftime('%Y-%m-%d %H:%M')} by {ROOT.name}/scripts/00_extract_clusters.py

Source: {c.get('region', '')}
        run {Path(c.get('source_run', str(nat))).name}, layer {net}_{col} ({KIND[net]} clusters just before that run's d_c), rank {c['rank']}
Cluster distance d = {r['d_m']} m ({KIND[net]}); outline = circles of {r['circle_radius_m']} m around each building, merged
Buildings (members): {len(members[cid]):,}   share of the source run: {r['share_buildings_pct']:.1f}%
Floor area: {r['floor_area_m2'] / 1e6:,.1f} km2   share of the source run: {r['share_floor_pct']:.1f}%
Outline area: {r['outline_km2']:,.0f} km2   centre: {r['centre_lat']:.3f} N, {r['centre_lon']:.3f} E
Extent: {(maxx - minx) / 1000:,.0f} km (E-W) x {(maxy - miny) / 1000:,.0f} km (N-S)

Files
  {cid}_boundary.gpkg              cluster outline from the source run
  {cid}_road_extent.gpkg           area within {cfg['road_buffer_m']} m of the outline (used to clip roads)
  {cid}_buildings_points.gpkg      {pts[cid]:,} GBA centroid points (exact members, all attributes)
  {cid}_buildings_footprints.gpkg  {fps[cid]:,} GBA footprint polygons (exact members, all attributes)
  {cid}_roads.gpkg                 {road_stats[cid][0]:,} OSM road lines, {road_stats[cid][1]:,.0f} km (clipped to road extent)

Buildings are the cluster's members (by cluster label), not a clip: small clusters inside
the outline are not included. CRS: EPSG:5235 (SLD99 / Sri Lanka Grid 1999).
"""
        (dirs[cid] / "README.txt").write_text(txt, encoding="utf-8")
        rd = res_root / c["dname"]
        rd.mkdir(parents=True, exist_ok=True)
        (rd / "README.txt").write_text(
            f"Results of the percolation run for {cid} - {c['name']} ({KIND[net]} cluster).\n"
            f"From: {c.get('region', '')}\n"
            f"Created by {ROOT.name}. Data: {dirs[cid]}\n", encoding="utf-8")
    del members
log(f"done in {(time.time() - T0) / 60:.1f} min")
