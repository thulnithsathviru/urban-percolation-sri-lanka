"""Makes a small MADE-UP dataset (not real places) so the pipeline can be tried in a minute.

Three towns with street grids, joined by two main roads. Houses fill the towns and thin out
along the main roads as ribbons. Written in the same format the real run expects:
  demo/data/buildings.gpkg    centroids: gba_id, height, area_m2, cx, cy
  demo/data/footprints.gpkg   square footprints with the same gba_id
  demo/data/roads.gpkg        layer "roads": osm_id, fclass
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely

OUT = Path(__file__).resolve().parent / "data"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(7)
CRS = "EPSG:5235"
X0, Y0 = 500_000.0, 500_000.0

towns = [(2000, 2600, 9, 110), (6200, 3300, 7, 120), (8700, 1200, 5, 120)]   # x, y, blocks each way, block size
roads, xy = [], []


def street(p, q, fclass):
    """Straight road with a vertex every ~10 m, so crossing streets can share a vertex."""
    roads.append((shapely.LineString([p, q]).segmentize(10.0), fclass))


centres = []
for cx, cy, k, s in towns:
    half = k * s / 2
    ticks = [round(-half + i * s) for i in range(k + 1)]
    for a in ticks:                                   # grid lines cut at every crossing = shared vertices
        for u, v in zip(ticks[:-1], ticks[1:]):
            street((cx + u, cy + a), (cx + v, cy + a), "residential")
            street((cx + a, cy + u), (cx + a, cy + v), "residential")
    centres.append((cx + ticks[k // 2], cy + ticks[k // 2], half, cx, cy, ticks))
    n = int(26 * k * k)
    r = rng.normal(0, half * 0.62, (n, 2))
    r = r[np.abs(r).max(axis=1) < half + 45]
    xy.append(r + [cx, cy])

for (ax, ay, *_), (bx, by, *_), n in ((centres[0], centres[1], 170), (centres[1], centres[2], 95)):
    mid = ((ax + bx) / 2, (ay + by) / 2 + 260)
    street((ax, ay), mid, "primary")
    street(mid, (bx, by), "primary")
    line = shapely.LineString([(ax, ay), mid, (bx, by)])
    t = np.sort(rng.uniform(0, line.length, n))
    pts = shapely.get_coordinates(shapely.line_interpolate_point(line, t))
    side = rng.choice([-1, 1], n) * rng.uniform(12, 45, n)
    d = np.array([bx - ax, by - ay]) / np.hypot(bx - ax, by - ay)
    xy.append(pts + side[:, None] * np.array([-d[1], d[0]]))
xy.append(np.column_stack([rng.uniform(300, 9800, 220), rng.uniform(200, 4400, 220)]))   # scattered houses

p = np.vstack(xy) + [X0, Y0]
area = np.clip(rng.lognormal(4.4, 0.5, len(p)), 12, 900)
df = gpd.GeoDataFrame({"gba_id": [f"demo{i}" for i in range(len(p))], "height": rng.choice([3, 4, 6, 9, 15], len(p), p=[.45, .25, .2, .07, .03]).astype(float),
                       "area_m2": area.round(1), "cx": p[:, 0], "cy": p[:, 1]},
                      geometry=gpd.points_from_xy(p[:, 0], p[:, 1]), crs=CRS)
df.to_file(OUT / "buildings.gpkg", layer="buildings", driver="GPKG")
h = np.sqrt(area) / 2
foot = df.set_geometry(gpd.GeoSeries(shapely.box(p[:, 0] - h, p[:, 1] - h, p[:, 0] + h, p[:, 1] + h), crs=CRS))
foot.to_file(OUT / "footprints.gpkg", layer="footprints", driver="GPKG")
g = gpd.GeoDataFrame({"osm_id": [str(i) for i in range(len(roads))], "fclass": [f for _, f in roads]},
                     geometry=[shapely.transform(r, lambda c: c + [X0, Y0]) for r, _ in roads], crs=CRS)
g.to_file(OUT / "roads.gpkg", layer="roads", driver="GPKG")
print(f"{len(df):,} made-up buildings and {len(g):,} road pieces in {OUT}")
