"""Config loading, output folders and logging.

Output layout (one folder per run):
    <output_dir>/<run_name>/
        Clusters/          cluster outlines (GeoPackage) - E_before_dc.gpkg ... N_at_dc_floor.gpkg
        Figures/           charts (png)
        Tables/            a few clean summary tables (csv)
        _working files/    everything the steps pass to each other, plus logs - not for reading
"""
import argparse
import logging
import sys
import time
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Run:
    """Everything a step needs: settings, folders and a logger."""

    def __init__(self, step_name, argv=None):
        ap = argparse.ArgumentParser(description=step_name)
        ap.add_argument("--config", default=str(PROJECT_ROOT / "config.yaml"),
                        help="path to config.yaml")
        ap.add_argument("--version", default=None,
                        help="road network version (steps 04-05); default = versions in config")
        self.args = ap.parse_args(argv)
        cfg_path = Path(self.args.config).resolve()
        with open(cfg_path, encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        p = self.cfg["paths"]
        self.buildings_src = self.resolve(p["buildings"])
        self.roads_src = self.resolve(p["roads"])
        self.root = self.resolve(p["output_dir"]) / self.cfg.get("run_name", "run")
        self.clusters = self.root / "Clusters"
        self.figures = self.root / "Figures"
        self.tables = self.root / "Tables"
        self.work = self.root / "_working files"
        self.wtables = self.work / "tables"
        self.logs = self.work / "logs"
        for d in (self.clusters, self.figures, self.tables, self.wtables, self.logs):
            d.mkdir(parents=True, exist_ok=True)

        self.log = logging.getLogger(step_name)
        self.log.setLevel(logging.INFO)
        self.log.handlers.clear()
        fmt = logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S")
        for h in (logging.StreamHandler(sys.stdout),
                  logging.FileHandler(self.logs / f"{step_name}.log", mode="w", encoding="utf-8")):
            h.setFormatter(fmt)
            self.log.addHandler(h)
        self._t0 = time.time()
        self.log.info(f"=== {step_name} ===")
        self.log.info(f"config : {cfg_path}")
        self.log.info(f"output : {self.root}")

    @staticmethod
    def resolve(p):
        """Relative paths in a config file start at the repository root."""
        q = Path(p)
        return q if q.is_absolute() else (PROJECT_ROOT / q)

    def wdir(self, name):
        d = self.work / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def versions(self):
        if self.args.version:
            return [self.args.version]
        return list(self.cfg["roads"]["versions"])

    @staticmethod
    def ntag(version):
        """File tag for a road run: 'N' for all roads, 'N_<version>' otherwise."""
        return "N" if version == "all" else f"N_{version}"

    def done(self):
        self.log.info(f"finished in {(time.time() - self._t0) / 60:.1f} min")


class Timer:
    def __init__(self, log, label):
        self.log, self.label = log, label

    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        self.log.info(f"  {self.label}: {time.time() - self.t:.1f} s")
