"""Figures.

Design rules used throughout:
- distance on a linear km axis; a zoom panel shows the range where the jumps happen
- colour = network (E blue, N orange); line style = measure (solid = buildings, dashed = floor area)
- the largest jumps are numbered on the curve and listed in a small table on the chart
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e5e4e0", "#fcfcfb"
COLOR = {"E": "#2a78d6", "N": "#eb6834"}
NAMES = {"E": "Euclidean distance (E)", "N": "Network distance (N)"}
UNIT = "buildings"        # what is counted; the intersection run sets plotting.UNIT = "intersections"
MEASURE = {"S_count": ("share of buildings", "-"), "S_floor": ("share of floor area", "--")}


def set_unit(unit):
    """Intersection runs: count 'intersections' and have no floor-area measure."""
    global UNIT, MEASURE
    UNIT = unit
    MEASURE = {"S_count": (f"share of {unit}", "-")}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "legend.frameon": False,
})


def _style(ax, ylabel=None, pct=True):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if pct:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    if ylabel:
        ax.set_ylabel(ylabel)


def _km_axis(ax, xmax):
    ax.set_xlim(0, xmax)
    step = 0.05 if xmax <= 0.4 else 0.1 if xmax <= 1.0 else 0.25 if xmax <= 2 else 0.5
    ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def zoom_limit(jumps, col="S_count"):
    """Upper end of the zoom panel (km): about twice the main d_c, at least 0.5 km."""
    j = jumps[jumps.measure == col]
    dc = float(j.iloc[0].d_c_m) if len(j) else 300.0
    z = max(0.5, np.ceil(2.2 * dc / 100) / 10)
    return min(z, ZOOM_MAX) if ZOOM_MAX else z


TITLE_PREFIX = ""  # e.g. "C1 Colombo Region - " for the sub-runs
ZOOM_MAX = None   # km; the intersection run caps the zoom at d_max


def _mark_jumps(ax, curve, jumps, col, color, xmax_km, size=7):
    d = curve["d_m"].to_numpy() / 1000
    S = curve[col].to_numpy()
    j = jumps[jumps.measure == col].reset_index(drop=True)
    for k, r in j.iterrows():
        x = r.d_c_m / 1000
        if x > xmax_km:
            continue
        y = (r.S_before + r.S_after) / 2 if "S_before" in r else np.interp(x, d, S)
        ax.plot([x], [y], "o", ms=size + 4, mfc=SURFACE, mec=color, mew=1.6, zorder=5)
        ax.text(x, y, str(k + 1), ha="center", va="center", fontsize=size - 0.5, color=INK,
                fontweight="bold", zorder=6)


JUMP_TABLE_LOC = (0.985, 0.04)


def _jump_table(ax, jumps, loc=(0.985, 0.04)):
    rows = []
    for col, label in (("S_count", UNIT), ("S_floor", "floor area")):
        j = jumps[jumps.measure == col].reset_index(drop=True)
        if not len(j):
            continue
        rows.append(f"Largest jumps - {label}")
        for k, r in j.iterrows():
            rows.append(f"  {k + 1}  {r.d_c_m:>6.0f} m   +{100 * r.rise_single_merge:4.1f} pts")
    ax.text(*loc, "\n".join(rows), transform=ax.transAxes, ha="right", va="bottom",
            family="DejaVu Sans Mono", fontsize=7.2, color=INK2, linespacing=1.35,
            bbox=dict(boxstyle="round,pad=0.5", fc=SURFACE, ec=GRID, lw=0.8))


def plot_curve(curve, jumps, tag, out, note=""):
    """One network: full range (top), zoom with numbered jumps (middle), chi in zoom (bottom)."""
    color = COLOR.get(tag, INK2)
    d = curve["d_m"].to_numpy() / 1000
    z = zoom_limit(jumps)
    dc = jumps[jumps.measure == "S_count"]
    dc_m = float(dc.iloc[0].d_c_m) if len(dc) else np.nan

    fig = plt.figure(figsize=(9.5, 9))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.1, 2.3, 1.1], hspace=0.42)
    a0, a1, a2 = (fig.add_subplot(gs[i]) for i in range(3))

    for col, (lab, ls) in MEASURE.items():
        for a in (a0, a1):
            a.plot(d, curve[col], ls=ls, lw=2, color=color, label=lab, solid_capstyle="round")
    # (a) full range
    if z < float(d.max()) - 1e-9:
        a0.axvspan(0, z, color=GRID, alpha=0.55, lw=0)
        a0.text(z, 0.04, f"  zoomed below (0-{z:g} km)", color=MUTED, fontsize=8, va="bottom")
    _km_axis(a0, float(d.max()))
    a0.set_ylim(0, 1)
    _style(a0, "Largest cluster")
    _mark_jumps(a0, curve, jumps, "S_count", color, d.max(), size=6)
    a0.set_title(f"(a) Whole range, 0-{d.max():g} km", loc="left", fontsize=9.5)
    a0.legend(loc="lower right", fontsize=8)

    # (b) zoom with numbered jumps
    _km_axis(a1, z)
    a1.set_ylim(0, 1)
    _style(a1, "Largest cluster  S(d)")
    _mark_jumps(a1, curve, jumps, "S_count", color, z)
    if np.isfinite(dc_m):
        a1.axvline(dc_m / 1000, color=INK2, lw=0.9, ls=":")
        a1.text(dc_m / 1000, 0.985, f" d_c = {dc_m:.0f} m ", color=INK, fontsize=9, va="top",
                fontweight="bold", ha="right" if dc_m / 1000 > 0.6 * z else "left",
                bbox=dict(fc=SURFACE, ec="none", pad=1.5), zorder=7)
    _jump_table(a1, jumps, loc=JUMP_TABLE_LOC)
    a1.set_title(f"(b) Where the jumps happen, 0-{z:g} km  (numbers = jump rank by {UNIT})",
                 loc="left", fontsize=9.5)

    # (c) chi
    a2.plot(d, curve["chi"], lw=2, color=MUTED)
    _km_axis(a2, z)
    a2.set_ylim(bottom=0)
    _style(a2, "Mean size of the\nother clusters", pct=False)
    a2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    if np.isfinite(dc_m):
        a2.axvline(dc_m / 1000, color=INK2, lw=0.9, ls=":")
    a2.set_xlabel("Connection distance d (km)")
    a2.set_title(f"(c) Peaks just before big clusters merge ({UNIT} per cluster, largest left out)",
                 loc="left", fontsize=9.5)

    fig.suptitle(f"{TITLE_PREFIX}Percolation curve - {NAMES.get(tag, tag)}", x=0.08, ha="left", fontsize=13,
                 color=INK, fontweight="bold", y=0.975)
    fig.text(0.08, 0.935, (f"Share of all {UNIT} in the largest cluster, as the connection distance grows"
                           if "S_floor" not in MEASURE else
                           "Share of all buildings (solid) and of all floor area (dashed) in the "
                           "largest cluster, as the connection distance grows"), color=INK2, fontsize=9)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_all(curves, jumps, out):
    """All four curves (E/N x buildings/floor area) on one figure: whole range + zoom."""
    zs = [zoom_limit(j) for j in jumps.values()]
    z = max(zs) if zs else 0.6
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
    for tag, c in curves.items():
        d = c["d_m"].to_numpy() / 1000
        for col, (lab, ls) in MEASURE.items():
            for a in (a0, a1):
                a.plot(d, c[col], ls=ls, lw=2, color=COLOR.get(tag, INK2),
                       label=f"{tag} - {lab}", solid_capstyle="round")
    _km_axis(a0, max(float(c["d_m"].max()) for c in curves.values()) / 1000)
    a0.axvspan(0, z, color=GRID, alpha=0.55, lw=0)
    a0.text(z, 0.04, "  zoomed right", color=MUTED, fontsize=8)
    _km_axis(a1, z)
    for a in (a0, a1):
        a.set_ylim(0, 1)
        _style(a, "Largest cluster  S(d)")
        a.set_xlabel("Connection distance d (km)")
    dcs = {}
    for k_tag, (tag, j) in enumerate(jumps.items()):
        jj = j[j.measure == "S_count"]
        if not len(jj):
            continue
        dcs[tag] = float(jj.iloc[0].d_c_m)
        x = dcs[tag] / 1000
        a1.axvline(x, color=COLOR.get(tag, INK2), lw=1, ls=":")
        a1.text(x, 0.985 - 0.065 * k_tag, f" d_c({tag}) = {dcs[tag]:.0f} m", color=INK, fontsize=9,
                va="top", fontweight="bold")
        _mark_jumps(a1, curves[tag], j, "S_count", COLOR.get(tag, INK2), z, size=6)
    if "E" in dcs and "N" in dcs:
        a1.text(0.985, 0.04, f"Ribbon index  RI = d_c(N) / d_c(E) = {dcs['N'] / dcs['E']:.2f}",
                transform=a1.transAxes, ha="right", fontsize=9, color=INK,
                bbox=dict(boxstyle="round,pad=0.45", fc=SURFACE, ec=GRID, lw=0.8))
    a0.set_title(f"(a) Whole range, 0-{a0.get_xlim()[1]:g} km", loc="left", fontsize=9.5)
    a1.set_title(f"(b) Zoom 0-{z:g} km  (numbers = jump rank by buildings)", loc="left", fontsize=9.5)
    h, l = a1.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.legend(h, l, loc="upper left", ncol=4, bbox_to_anchor=(0.05, 0.935), fontsize=8.5)
    fig.suptitle("Straight-line (E) vs road (N) percolation - buildings and floor area",
                 x=0.055, ha="left", fontsize=13, color=INK, fontweight="bold", y=0.995)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_compare(curves, out, col="S_count"):
    """E vs N for one measure (kept for the separate buildings / floor-area figures)."""
    z = 0.6
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for tag, c in curves.items():
        d = c["d_m"].to_numpy() / 1000
        ax.plot(d, c[col], lw=2, ls=MEASURE[col][1], color=COLOR.get(tag, INK2),
                label=NAMES.get(tag, tag))
    _km_axis(ax, max(float(c["d_m"].max()) for c in curves.values()) / 1000)
    ax.set_ylim(0, 1)
    _style(ax, "Largest cluster - " + MEASURE[col][0])
    ax.set_xlabel("Connection distance d (km)")
    ax.legend(loc="lower right")
    ax.set_title(f"E vs N - {MEASURE[col][0]}", loc="left", fontsize=11, fontweight="bold")
    ax.axvspan(0, z, color=GRID, alpha=0.35, lw=0)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_hist(values, out, xlabel, title, bins=60, log=False):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(values, bins=bins, color=COLOR["E"], log=log, rwidth=0.9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("buildings")
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    _style(ax, pct=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
