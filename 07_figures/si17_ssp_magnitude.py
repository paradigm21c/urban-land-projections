"""
Supplementary Fig. 17 — Magnitude of 2050 SSP-range exceedance by income
group, urbanization stage and climate zone.

Two rows over the same three groupings (columns: income, urbanization stage,
climate; main analysis set, E_Polar (n = 2) dropped from the climate block):
  a  Physical scale: gap = (obs_2050 - range top) x 100, in percentage
     points. Kruskal-Wallis tests show no significant gradient by income
     group or urbanization stage; the run log prints the P values and the
     range of group medians.
  b  Ratio scale: R_c = obs_2050 / range top, log2 axis (range top = maximum
     over SSP1-SSP5). The urbanization gradient of the median ratio appears
     only on this scale, where the denominator (the range top) is near zero
     for low-urban countries.

Climate groups are ordered by their share of countries above the range
(printed in the run log). Group medians and tests: Supplementary Table 21.

Output: 07_figures/supplementary/si17_ssp_magnitude.{png,pdf}
"""
import matplotlib
matplotlib.use("Agg")

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import kruskal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from urban_land_projections.figstyle._style import (apply_nature_style, nature_axes, DPI, DPI_ED,
                    INCOME_COLORS)
from urban_land_projections.paths import _OUT, ensure_dir, fig_dir

# Width 180 mm, within the 183 mm double-column maximum.
FIG_W = 180 / 25.4

CSV = os.path.join(_OUT, "06_country_table", "country_table.csv")

# Colour of the above-range band: as in Fig 2 and Fig 5.
C_BEYOND = "#b71c1c"
# Group fills = Wong income palette (low → high), consistent with main Fig 3.
TINTS = [INCOME_COLORS["Low"], INCOME_COLORS["LowerMiddle"],
         INCOME_COLORS["UpperMiddle"], INCOME_COLORS["High"]]

URBAN_ORDER = ["Low_urban", "LowerMid_urban", "UpperMid_urban", "High_urban"]
INCOME_ORDER = ["Low_income", "LowerMiddle_income",
                "UpperMiddle_income", "High_income"]
CLIMATE_SET = ["A_Tropical", "B_Arid", "C_Temperate", "D_Cold"]  # E_Polar dropped
NICE = {"Low_urban": "Low", "LowerMid_urban": "Lower-mid",
        "UpperMid_urban": "Upper-mid", "High_urban": "High",
        "Low_income": "Low", "LowerMiddle_income": "Lower-mid",
        "UpperMiddle_income": "Upper-mid", "High_income": "High",
        "A_Tropical": "Tropical", "B_Arid": "Arid",
        "C_Temperate": "Temperate", "D_Cold": "Cold"}

# Row b (ratio) axis: log2 ratio, tick-labelled in linear-ratio units
LR_LO, LR_HI = -2.4, 4.0

# Row a (pp) axis: physical percentage-point gap
PP_LO, PP_HI = -7.0, 7.5

# The default limits widen to this far past any country beyond them (the top
# also holds the median labels), so every violin is drawn whole rather than
# cut at the frame.
LR_PAD, PP_PAD = 0.7, 1.2


def _load(flag: str = "in_main_set") -> pd.DataFrame:
    """Main-set countries with a defined range top (ssp_max>0)."""
    df = pd.read_csv(CSV)
    d = df[(df[flag] == True) & (df["ssp_max"] > 0)].copy()
    d["ratio"] = d["obs_2050"] / d["ssp_max"]
    d["lr"] = np.log2(d["ratio"])
    d["pp"] = (d["obs_2050"] - d["ssp_max"]) * 100.0
    d["status"] = np.where(
        d["obs_2050"] > d["ssp_max"], "beyond",
        np.where(d["obs_2050"] < d["ssp_min"], "below", "within"))
    return d


def _kw(d: pd.DataFrame, col: str, order, val: str):
    groups = [d.loc[d[col] == g, val].values for g in order]
    groups = [g for g in groups if len(g) > 0]
    if len(groups) < 2:
        return float("nan"), float("nan")
    return kruskal(*groups)


def _group_median_range(d: pd.DataFrame, blocks) -> tuple[float, float]:
    """(min, max) of the row-a group medians of the pp gap over every block.

    `blocks` = [(column, group order), ...]; empty groups and NaN medians
    are skipped. The run log prints this range.
    """
    meds = [d.loc[d[col] == g, "pp"].median()
            for col, order in blocks for g in order
            if (d[col] == g).any()]
    return float(np.nanmin(meds)), float(np.nanmax(meds))


def _whole_range(values, lo: float, hi: float, pad: float) -> tuple[float, float]:
    """(lo, hi) widened to `pad` past any value beyond them."""
    v = np.asarray(values, dtype=float)
    return min(lo, float(np.nanmin(v)) - pad), max(hi, float(np.nanmax(v)) + pad)


def _ticks(lo: float, hi: float, step: int) -> list[int]:
    """Multiples of `step` inside (lo, hi), clear of the median-label row."""
    return list(range(int(np.ceil(lo / step)) * step, int(np.floor(hi - 0.5)) + 1, step))


def _p_txt(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-3:
        return f"P={p:.0e}".replace("e-0", "e-")
    return f"P={p:.3f}"


# ── Row b: ratio scale (log2 R_c) ──────────────────────────────────────

def _violins(ax, d, col, order, first, lim):
    lo, hi = lim
    nature_axes(ax)
    ax.axhspan(0, hi, color=C_BEYOND, alpha=0.045, zorder=0)
    ax.axhline(0, color="#222", lw=0.8, zorder=4)
    rng = np.random.default_rng(0)
    data = [d.loc[d[col] == g, "lr"].values for g in order]
    pos = np.arange(len(order))
    parts = ax.violinplot(data, positions=pos, widths=0.8,
                          showextrema=False, showmedians=False)
    for body, c in zip(parts["bodies"], TINTS):
        body.set_facecolor(c)
        body.set_alpha(0.30)
        body.set_edgecolor(c)
        body.set_linewidth(0.5)
    for i, (g, c) in enumerate(zip(order, TINTS)):
        vals = d.loc[d[col] == g, "lr"].values
        rr = d.loc[d[col] == g, "ratio"].values
        ax.scatter(i + rng.uniform(-0.13, 0.13, len(vals)),
                   vals, s=1.6, color=c, alpha=0.5,
                   edgecolors="none", zorder=3)
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        ax.plot([i, i], [q25, q75], color="#222", lw=1.0, zorder=5)
        ax.plot(i, med, "o", ms=3.0, color="#222", mec="white", mew=0.5,
                zorder=6)
        ax.text(i, hi - 0.1, f"{np.median(rr):.2f}×", fontsize=5.0,
                color="#222", ha="center", va="top", fontweight="bold")
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylim(lo, hi)
    ax.set_xticks(pos)
    # row b is the bottom row -> carry the group (x) labels
    ax.set_xticklabels([NICE[g] for g in order], rotation=0, ha="center",
                       fontsize=6)
    ax.tick_params(axis="x", length=0)
    ticks = _ticks(lo, hi, 1)
    if first:
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{2.0 ** t:g}×" for t in ticks])
        ax.set_ylabel(r"$R_\mathrm{c}$", fontsize=7)
    else:
        ax.set_yticks(ticks)
        ax.tick_params(axis="y", labelleft=False)  # hide; keep shared formatter


# ── Row a: physical scale (pp) ────────────────────────────────────────────

def _pp_violins(ax, d, col, order, first, lim):
    lo, hi = lim
    nature_axes(ax)
    ax.axhspan(0, hi, color=C_BEYOND, alpha=0.045, zorder=0)
    ax.axhline(0, color="#222", lw=0.8, zorder=4)
    rng = np.random.default_rng(1)
    data = [d.loc[d[col] == g, "pp"].values for g in order]
    pos = np.arange(len(order))
    parts = ax.violinplot(data, positions=pos, widths=0.8,
                          showextrema=False, showmedians=False)
    for body, c in zip(parts["bodies"], TINTS):
        body.set_facecolor(c)
        body.set_alpha(0.30)
        body.set_edgecolor(c)
        body.set_linewidth(0.5)
    for i, (g, c) in enumerate(zip(order, TINTS)):
        vals = d.loc[d[col] == g, "pp"].values
        ax.scatter(i + rng.uniform(-0.13, 0.13, len(vals)),
                   vals, s=1.6, color=c, alpha=0.5,
                   edgecolors="none", zorder=3)
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        ax.plot([i, i], [q25, q75], color="#222", lw=1.0, zorder=5)
        ax.plot(i, med, "o", ms=3.0, color="#222", mec="white", mew=0.5,
                zorder=6)
        ax.text(i, hi - 0.2, f"{np.median(vals):+.2f}", fontsize=5.0,
                color="#222", ha="center", va="top", fontweight="bold")
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylim(lo, hi)
    ax.set_xticks(pos)
    # row a is the top row -> group (x) labels live on the bottom row (ratio)
    ax.set_xticklabels([])
    ax.tick_params(axis="x", length=0)
    ticks = _ticks(lo, hi, 2)
    if first:
        ax.set_yticks(ticks)
        ax.set_yticklabels([str(t) for t in ticks])
        ax.set_ylabel("Gap (pp)", fontsize=7)
    else:
        ax.set_yticks(ticks)
        ax.tick_params(axis="y", labelleft=False)  # hide; keep shared formatter


def main(country_set: str = "B") -> None:
    apply_nature_style()
    flag = "in_main_set" if country_set == "B" else "in_full_coverage_set"
    nlbl = "177" if country_set == "B" else "196"
    d = _load(flag)

    overall = (d.status == "beyond").mean() * 100

    # Climate ordered by share-above (descending); E_Polar already excluded
    cl_share = {g: (d[d.climate_zone == g].status == "beyond").mean() * 100
                for g in CLIMATE_SET}
    climate_order = sorted(CLIMATE_SET, key=lambda g: cl_share[g], reverse=True)

    # ── Statistics printed to the run log (the caption and Supplementary
    # Table 21 quote them) ──
    _, p_urb_lr = _kw(d, "urban_group", URBAN_ORDER, "lr")
    _, p_urb_pp = _kw(d, "urban_group", URBAN_ORDER, "pp")
    _, p_inc_lr = _kw(d, "income_group", INCOME_ORDER, "lr")
    _, p_inc_pp = _kw(d, "income_group", INCOME_ORDER, "pp")
    r_lo = d.loc[d.urban_group == "Low_urban", "ratio"].median()
    r_hi = d.loc[d.urban_group == "High_urban", "ratio"].median()
    pp_lo, pp_hi = _group_median_range(
        d, [("income_group", INCOME_ORDER), ("urban_group", URBAN_ORDER),
            ("climate_zone", climate_order)])

    print("=" * 70)
    set_name = "main analysis set" if country_set == "B" else "full coverage set"
    print(f"Supplementary Fig. 17 --- SSP-range exceedance by group, {set_name} "
          f"N={len(d)}")
    print(f"  overall above range top: {overall:.1f}%")
    print("  Physical pp scale (row a):")
    print(f"    income pp KW P={p_inc_pp:.3f} | "
          f"urban pp KW P={p_urb_pp:.3f}")
    print(f"    all group medians: {pp_lo:+.2f} to {pp_hi:+.2f} pp across every block")
    print("  Ratio scale (row b):")
    print(f"    urban median ratio {r_lo:.3f}× -> {r_hi:.3f}×, "
          f"log2-ratio KW P={p_urb_lr:.3e}")
    print(f"    income log2-ratio KW P={p_inc_lr:.3f}")
    print("  Climate share above range top:")
    for g in climate_order:
        print(f"    {g:14s} n={int((d.climate_zone==g).sum()):3d}  "
              f"{cl_share[g]:.1f}%")
    print("=" * 70, flush=True)

    # Stratifier columns
    blocks = [("Income", "income_group", INCOME_ORDER),
              ("Urbanization stage", "urban_group", URBAN_ORDER),
              ("Climate", "climate_zone", climate_order)]
    # Shared row limits that hold every country
    pp_lim = _whole_range(d["pp"], PP_LO, PP_HI, PP_PAD)
    lr_lim = _whole_range(d["lr"], LR_LO, LR_HI, LR_PAD)

    fig = plt.figure(figsize=(FIG_W, FIG_W * 0.62))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0],
                          hspace=0.16, wspace=0.10,
                          left=0.095, right=0.985, top=0.880, bottom=0.105)
    # Row a (top) = physical pp scale; row b (bottom) = ratio scale.
    aA = aB = None
    col_axes = []
    for j, (header, col, order) in enumerate(blocks):
        axA = fig.add_subplot(gs[0, j], sharey=aA)   # pp
        axB = fig.add_subplot(gs[1, j], sharey=aB)   # ratio
        if aA is None:
            aA, aB = axA, axB
        _pp_violins(axA, d, col, order, first=(j == 0), lim=pp_lim)
        _violins(axB, d, col, order, first=(j == 0), lim=lr_lim)
        col_axes.append((axA, header))
        if j == 0:
            # row panel labels: a = physical (pp), b = ratio
            axA.text(-0.22, 1.06, "a", transform=axA.transAxes, fontsize=8,
                     fontweight="bold", ha="left", va="bottom")
            axB.text(-0.22, 1.06, "b", transform=axB.transAxes, fontsize=8,
                     fontweight="bold", ha="left", va="bottom")

    # Column group headers as a header bar (rule + label) spanning each block,
    # so they read as block headers, not per-panel titles.
    for axA, header in col_axes:
        bb = axA.get_position()
        yl = bb.y1 + 0.030
        fig.add_artist(Line2D([bb.x0, bb.x1], [yl, yl], color="#222",
                              lw=0.9, transform=fig.transFigure))
        fig.text((bb.x0 + bb.x1) / 2.0, yl + 0.012, header, ha="center",
                 va="bottom", fontsize=7.5, fontweight="bold")

    out_dir = fig_dir("si")
    ensure_dir(out_dir)
    base = "si17_ssp_magnitude" + ("" if country_set == "B" else f"_n{nlbl}")
    for ext in ("png", "pdf"):
        p = os.path.join(out_dir, f"{base}.{ext}")
        fig.savefig(p, dpi=DPI, facecolor="white")  # SI standard 450 dpi (not ED 300)
        print(f"  saved -> {p}")
    plt.close(fig)
    print("Done.")


if __name__ == "__main__":
    main("B")
