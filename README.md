# Why Cities Connect When They Do

[![Check](https://github.com/thulnithsathviru/urban-percolation-sri-lanka/actions/workflows/check.yml/badge.svg)](https://github.com/thulnithsathviru/urban-percolation-sri-lanka/actions/workflows/check.yml)

**Building-level percolation of Sri Lanka, on straight-line and road-network distance**

By Thulnith Sathviru, BSc (Hons) Urban Informatics and Planning, University of Moratuwa. Final-year Individually Supervised Research Project (PL 4702), 2026.

A town's administrative boundary rarely shows where the built-up area ends. This project lets the buildings decide. Every building in Sri Lanka starts alone. A connection distance *d* then grows metre by metre, and buildings closer than *d* join into clusters. At one critical distance, scattered settlements suddenly merge into one connected system. That distance, and the clusters just before it, describe how the settlement is really put together.

## Main results, circa 2020

| | |
|---|---|
| Buildings analysed | 8,650,978 |
| National critical distance, straight line, d_c(E) | 151.2 m |
| National critical distance, along roads, d_c(N) | 254.8 m |
| Ribbon index, d_c(N) / d_c(E) | 1.69 |
| Largest cluster before d_c(N) | Western Region, 2,968,002 buildings |

At the national critical distance, the southern settlement system joins the western one.

## Method

1. **Points.** One point per building from GlobalBuildingAtlas. Footprints under 20 m² are dropped.
2. **Two distances.** E is the straight line between buildings. N is the shortest path along OpenStreetMap roads, including the walk from each building to its road.
3. **Clusters.** Single linkage, read from a minimum spanning tree. The straight-line tree comes from a tiled Delaunay triangulation. The network tree uses one multi-source Dijkstra search and Mehlhorn's (1988) construction. Both are exact up to the largest distance studied.
4. **Critical distance d_c.** The single merge that raises the largest cluster's share of all buildings the most.
5. **Ribbon index.** d_c(N) divided by d_c(E).
6. **Scales.** National, then 25 regions, then sub-regions. Each is cut from its parent just before the parent's d_c(N), then analysed again.
7. **Comparison.** The same rule applied to road intersections, following the points used in the iCN model (Jayasinghe et al., 2021).

Cluster outlines are circles of radius d/2 around each building, merged. They are for display only and never change which buildings belong together.

## Try it in a minute

You need [Miniforge](https://github.com/conda-forge/miniforge) or another conda.

```
conda env create -f environment.yml
conda activate isrp
python run_pipeline.py --demo
```

The demo builds a small **made-up** dataset of three towns joined by ribbon roads and runs every step on it. Results go to `demo/results/`.

![Percolation curves from the made-up demo data](docs/demo_curves.png)

*Demo output on made-up data, not a result about Sri Lanka.*

## Run it on real data

The input data is not in this repository, because of its size. Put these two layers in `data/`, or change the paths in `config.yaml`:

| Input | Source | Needs |
|---|---|---|
| Building points | [GlobalBuildingAtlas](https://github.com/zhu-xlab/GlobalBuildingAtlas) | `gba_id`, `height`, `area_m2`, and optionally `cx`, `cy` |
| Roads | [OpenStreetMap extract](https://download.geofabrik.de/asia/sri-lanka.html), roads as of 1 January 2021 | `osm_id`, `fclass` |

```
python run_pipeline.py                                        # all of Sri Lanka, about an hour on a laptop
python scripts/00_extract_clusters.py --config configs/regions.yaml
python run_pipeline.py --config configs/N_C1_Western_Colombo.yaml
```

For another region, copy one of the two example configs and change the paths and `run_name`.

## What is where

| Path | What it does |
|---|---|
| `scripts/01` to `06` | Prepare buildings and roads, run both percolations, compare them |
| `scripts/00_extract_clusters.py` | Cuts clusters out of a finished run for the next scale down |
| `scripts/i01` to `i03` | The intersection-based run |
| `scripts/isrp/` | Shared code: Delaunay, road graph, percolation sweep, outlines, charts |
| `tests/check_against_bruteforce.py` | Compares both fast methods with every possible pair on small samples |
| `config.yaml`, `configs/` | Every rule and number used in the analysis |

## Limits

- One snapshot, circa 2020. It does not show change over time.
- Results depend on how completely buildings and roads are mapped.
- d_c depends on the study area, so it is calculated separately at each scale.

## How to cite

Use the **Cite this repository** button on GitHub, or the details in [CITATION.cff](CITATION.cff).

## References

- Jayasinghe, A., Kalpana, L. D. C. H. N., Abenayake, C. C., & Mahanama, P. K. S. (2021). Urban Boundary Demarcation: An iCN Model Approach. *Social Sciences*, 10(12), 448. https://doi.org/10.3390/socsci10120448
- Mehlhorn, K. (1988). A faster approximation algorithm for the Steiner problem in graphs. *Information Processing Letters*, 27(3), 125–128.
