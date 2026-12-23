"""Step 01 - Prepare building points.

Reads GBA_SriLanka_points.gpkg (attributes only, no geometry needed because
cx/cy centroids are stored), then:
  1. drops footprints < min_area_m2
  2. merges duplicate centroids (closer than dedupe_tolerance_m)
  3. turns height into storeys and floor area (the building weight):
       storeys = round(height / storey_height), at least 1;
       height < min_height_m or missing -> 1 storey
       floor_area = footprint area x storeys
Output: <work>/01_buildings/buildings.parquet  (bid = row number, used by every later step)
"""
import numpy as np
import pandas as pd
import pyogrio

from isrp.config import Run, Timer
from isrp import plotting

run = Run("01_prepare_buildings")
cfg, log = run.cfg, run.log
bc = cfg["buildings"]
src = run.buildings_src
layer = cfg["paths"].get("buildings_layer")

layers = pyogrio.list_layers(src)
log.info(f"layers in {src.name}: {[l[0] for l in layers]}")
if layer is None:
    layer = layers[0][0]
info = pyogrio.read_info(src, layer=layer)
fields = list(info["fields"])
log.info(f"layer '{layer}': {info['features']:,} features, fields {fields}, CRS {info['crs']}")

want = [c for c in ["gba_id", "source", "height", "height_sd", "area_m2", "cx", "cy"] if c in fields]
has_xy = "cx" in fields and "cy" in fields
if "area_m2" not in fields:
    raise SystemExit("area_m2 field not found - this step expects the processed GBA file.")

with Timer(log, "read"):
    df = pyogrio.read_dataframe(src, layer=layer, columns=want, read_geometry=not has_xy,
                                use_arrow=True)
if has_xy:
    df = df.rename(columns={"cx": "x", "cy": "y"})
else:
    import geopandas as gpd
    g = gpd.GeoDataFrame(df)
    if g.crs is not None and g.crs.to_epsg() != cfg["crs_epsg"]:
        g = g.to_crs(cfg["crs_epsg"])
    cen = g.geometry.centroid
    df = pd.DataFrame(g.drop(columns="geometry"))
    df["x"], df["y"] = cen.x.to_numpy(), cen.y.to_numpy()

steps = [("read", len(df))]
df = df[np.isfinite(df["x"]) & np.isfinite(df["y"])]
steps.append(("valid centroid", len(df)))
df = df[df["area_m2"] >= bc["min_area_m2"]]
steps.append((f"area >= {bc['min_area_m2']} m2", len(df)))

# duplicates: same centroid within tolerance -> keep the larger footprint
tol = bc["dedupe_tolerance_m"]
kx = np.round(df["x"].to_numpy() / tol).astype(np.int64)
ky = np.round(df["y"].to_numpy() / tol).astype(np.int64)
df = df.assign(_k=kx * 100_000_000 + ky).sort_values(["_k", "area_m2"], ascending=[True, False])
df = df.drop_duplicates("_k").drop(columns="_k")
steps.append((f"duplicates removed (< {tol} m)", len(df)))
df = df.sort_values(["x", "y"]).reset_index(drop=True)   # spatial-ish order helps later steps

h = df["height"].to_numpy(dtype=float) if "height" in df else np.full(len(df), np.nan)
low = ~np.isfinite(h) | (h < bc["min_height_m"])
storeys = np.where(low, 1, np.maximum(1, np.round(h / bc["storey_height_m"]))).astype(np.int16)
df["storeys"] = storeys
df["height_low"] = low
df["floor_area"] = df["area_m2"].to_numpy() * storeys
df.insert(0, "bid", np.arange(len(df), dtype=np.int64))

out = run.wdir("01_buildings") / "buildings.parquet"
with Timer(log, "write"):
    df.to_parquet(out, index=False)
log.info(f"wrote {out}  ({len(df):,} buildings)")

# ---- summary tables and figures ----
pd.DataFrame(steps, columns=["step", "buildings"]).to_csv(run.wtables / "01_filter_steps.csv", index=False)
q = [0, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1]
stats = pd.DataFrame({
    "quantile": q,
    "area_m2": np.quantile(df["area_m2"], q),
    "height_m": np.nanquantile(h, q) if np.isfinite(h).any() else np.nan,
    "storeys": np.quantile(storeys, q),
    "floor_area_m2": np.quantile(df["floor_area"], q),
})
stats.to_csv(run.wtables / "01_building_stats.csv", index=False)
st = pd.Series(storeys).value_counts().sort_index().rename("buildings").rename_axis("storeys")
st.to_csv(run.wtables / "01_storeys.csv")
if "source" in df:
    df["source"].value_counts().rename_axis("source").rename("buildings").to_csv(run.wtables / "01_sources.csv")
summary = {
    "buildings_kept": len(df),
    "share_height_below_min_or_missing": float(low.mean()),
    "total_footprint_km2": float(df["area_m2"].sum() / 1e6),
    "total_floor_area_km2": float(df["floor_area"].sum() / 1e6),
}
pd.Series(summary).to_csv(run.wtables / "01_summary.csv", header=["value"])
for s_, n_ in steps:
    log.info(f"  {s_:<32} {n_:>12,}")
for k, v in summary.items():
    log.info(f"  {k:<32} {v:>12,.3f}" if isinstance(v, float) else f"  {k:<32} {v:>12,}")
if np.isfinite(h).any():
    plotting.plot_hist(np.clip(h[np.isfinite(h) & (h >= 0)], 0, 60), run.figures / "data_check_building_heights.png",
                       "GBA height (m, clipped at 60)", "Building heights", log=True)
run.done()
