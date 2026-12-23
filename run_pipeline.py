"""Runs the building percolation pipeline from start to finish.

    python run_pipeline.py                                 national run (config.yaml)
    python run_pipeline.py --config configs/N_S1_Colombo.yaml
    python run_pipeline.py --demo                          small made-up dataset, about a minute
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["scripts/01_prepare_buildings.py", "scripts/02_prepare_roads.py", "scripts/03_euclidean_percolation.py",
         "scripts/04_snap_buildings.py", "scripts/05_network_percolation.py",
         "tests/check_against_bruteforce.py", "scripts/06_compare_E_N.py"]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--demo", action="store_true")
args = ap.parse_args()


def step(script, config=None):
    print(f"\n===== {script}", flush=True)
    cmd = [sys.executable, str(ROOT / script)] + (["--config", str((ROOT / config).resolve())] if config else [])
    if subprocess.run(cmd, cwd=ROOT).returncode:
        sys.exit(f"{script} failed")


if args.demo:
    step("demo/make_demo_data.py")
    args.config = "demo/config.yaml"
for s in STEPS:
    step(s, args.config)
if args.demo:
    step("scripts/00_extract_clusters.py", "demo/clusters.yaml")
    for s in ("i01_intersections", "i02_euclidean_percolation", "i03_network_percolation"):
        step(f"scripts/{s}.py", "demo/intersections.yaml")
print("\nAll steps finished.")
