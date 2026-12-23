"""Step 06 - Compare straight-line and road percolation, and write the clean Tables folder.

Reads the working tables written by steps 01-05 (and the correctness check, if run)
and writes a few readable tables to <run>/Tables:
  1_thresholds.csv            d_c(E), d_c(N), ribbon index RI = d_c(N) / d_c(E)
  2_largest_jumps.csv         the five largest jumps of S(d) for E and N
  3_percolation_curves.csv    S(d) for E and N, by buildings and floor area, d = 0..d_max
  4_clusters_by_distance.csv  number of clusters and largest-cluster share at set distances
  5_data_checks.csv           filters, heights, roads, snapping - one value per row
  6_storeys.csv               buildings per storey count
  7_correctness_check.csv     brute-force check (if tests/check_against_bruteforce.py was run)
and Figures/E_vs_N_buildings.png, E_vs_N_floor_area.png, E_vs_N_all_four_curves.png
(it also redraws E_percolation_curve.png and N_percolation_curve.png - rerun this step alone to refresh figures).
"""
import pandas as pd

from isrp import plotting
from isrp.config import Run

run = Run("06_compare_E_N")
cfg, log = run.cfg, run.log
W, T = run.wtables, run.tables
MEAS = {"S_count": "buildings", "S_floor": "floor area"}

tags = ["E"] + [run.ntag(v) for v in run.versions()]
curves, jumps = {}, {}
for tag in tags:
    if not (W / f"curve_{tag}.csv").exists():
        log.info(f"missing results for {tag} - run the earlier steps first; skipped")
        continue
    curves[tag] = pd.read_csv(W / f"curve_{tag}.csv")
    jumps[tag] = pd.read_csv(W / f"jumps_{tag}.csv")

# 1 thresholds and ribbon index
rows = []
for col, mname in MEAS.items():
    if "E" not in jumps or not len(jumps["E"][jumps["E"].measure == col]):
        continue
    e = jumps["E"][jumps["E"].measure == col].iloc[0]
    for tag in tags[1:]:
        if tag not in jumps or not len(jumps[tag][jumps[tag].measure == col]):
            continue
        nn = jumps[tag][jumps[tag].measure == col].iloc[0]
        rows.append({
            "weighted_by": mname, "road_network": tag,
            "d_c_E_m": round(e.d_c_m, 1), "d_c_N_m": round(nn.d_c_m, 1),
            "ribbon_index_RI": round(nn.d_c_m / e.d_c_m, 3),
            "E_largest_cluster_before_pct": round(100 * e.S_before, 1),
            "E_largest_cluster_after_pct": round(100 * e.S_after, 1),
            "N_largest_cluster_before_pct": round(100 * nn.S_before, 1),
            "N_largest_cluster_after_pct": round(100 * nn.S_after, 1),
        })
thr = pd.DataFrame(rows)
thr.to_csv(T / "1_thresholds.csv", index=False)
log.info("\n" + thr.to_string(index=False))

# 2 jumps
if jumps:
    j = pd.concat(jumps.values(), ignore_index=True)
    j = pd.DataFrame({
        "network": j["network"], "weighted_by": j["measure"].map(MEAS), "rank": j["rank"],
        "d_m": j["d_c_m"].round(1),
        "largest_cluster_before_pct": (100 * j["S_before"]).round(2),
        "largest_cluster_after_pct": (100 * j["S_after"]).round(2),
        "rise_in_10m_window_pct": (100 * j["rise_in_window"]).round(2),
        "rise_from_single_merge_pct": (100 * j["rise_single_merge"]).round(2),
    })
    j.to_csv(T / "2_largest_jumps.csv", index=False)

# 3 curves side by side
if curves:
    out = None
    for tag, c in curves.items():
        c = pd.DataFrame({"d_m": c["d_m"],
                          f"{tag}_largest_cluster_buildings_pct": (100 * c["S_count"]).round(3),
                          f"{tag}_largest_cluster_floor_pct": (100 * c["S_floor"]).round(3),
                          f"{tag}_n_clusters": c["n_clusters"]})
        out = c if out is None else out.merge(c, on="d_m")
    out.to_csv(T / "3_percolation_curves.csv", index=False)
    for col, fname in (("S_count", "E_vs_N_buildings.png"), ("S_floor", "E_vs_N_floor_area.png")):
        plotting.plot_compare(curves, run.figures / fname, col)
    for tag in curves:                     # redraw the per-network figures with the current design
        plotting.plot_curve(curves[tag], jumps[tag], tag, run.figures / f"{tag}_percolation_curve.png")
    plotting.plot_all(curves, jumps, run.figures / "E_vs_N_all_four_curves.png")

# 4 clusters at set distances
parts = [pd.read_csv(W / f"labels_{t}_summary.csv") for t in tags if (W / f"labels_{t}_summary.csv").exists()]
if parts:
    pd.concat(parts, ignore_index=True).round(3).to_csv(T / "4_clusters_by_distance.csv", index=False)

# 5 data checks (item / value)
chk = []


def add(section, item, value):
    value = float(value)
    value = str(int(value)) if value.is_integer() else str(round(value, 4))
    chk.append({"section": section, "item": item, "value": value})


if (W / "01_filter_steps.csv").exists():
    for _, r in pd.read_csv(W / "01_filter_steps.csv").iterrows():
        add("buildings", f"buildings kept after step: {r['step']}", int(r["buildings"]))
if (W / "01_summary.csv").exists():
    s = pd.read_csv(W / "01_summary.csv", index_col=0)["value"]
    for k, v in s.items():
        add("buildings", k, round(float(v), 4))
if (W / "02_road_summary.csv").exists():
    rs = pd.read_csv(W / "02_road_summary.csv")
    for _, r in rs[rs["version"].isin(run.versions())].iterrows():
        for k in rs.columns[1:]:
            add(f"roads ({r['version']})", k, round(float(r[k]), 4))
if (W / "04_snap_summary.csv").exists():
    ss = pd.read_csv(W / "04_snap_summary.csv")
    for _, r in ss[ss["version"].isin(run.versions())].iterrows():
        for k in ss.columns[1:]:
            add(f"snapping ({r['version']})", k, round(float(r[k]), 4))
if chk:
    pd.DataFrame(chk).to_csv(T / "5_data_checks.csv", index=False)

# 6 storeys, 7 correctness check
if (W / "01_storeys.csv").exists():
    st = pd.read_csv(W / "01_storeys.csv")
    st["share_pct"] = (100 * st["buildings"] / st["buildings"].sum()).round(2)
    st.to_csv(T / "6_storeys.csv", index=False)
if (W / "check_against_bruteforce.csv").exists():
    pd.read_csv(W / "check_against_bruteforce.csv").to_csv(T / "7_correctness_check.csv", index=False)
run.done()
