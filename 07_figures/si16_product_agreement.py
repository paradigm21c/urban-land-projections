"""
Supplementary Fig. 16 — Projection-observation gaps relative to satellite-product spread.

  (a) Baseline-level gap vs the inter-product standard deviation of
      satellite urban land fraction (pp).
  (b) Growth-rate gap vs the inter-product standard deviation of satellite
      growth rates (pp/yr; 2010-2020 Theil-Sen).

Each dot is a country. Above the 1:1 line the projection-observation gap
exceeds the spread among satellite products; below it the gap lies within
that spread. The share of countries above the line is printed in each panel.

Inputs:
  - Countries: the main analysis set (N=177), pinned explicitly. Codes are
    remapped with ANCHOR_TO_WB before every merge and the grouping table is
    deduplicated (it holds one row per climate polygon for a few countries).
  - Products: every CURRENT product except ESRI 10 m, whose urban estimates
    are about twice the ensemble median. NLCD
    (the CONUS-only regional reference) counts only where it covers at least
    NLCD_MIN_COVERAGE of the unit, as urban land area / covered area. 02_urban_land_by_country
    writes urban / whole land for every unit, i.e. 0 for the 234 units NLCD
    does not cover and Alaska and Hawaii counted as 0 inside the USA; those
    zeros would otherwise enter the inter-product spread as a fake product.
  - Axes in percentage points (b: per year). Countries beyond the axis range
    are drawn as triangles on the edge, on their side of the 1:1 line.
"""
import matplotlib
matplotlib.use("Agg")

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from urban_land_projections.figstyle._style import (apply_nature_style, DOUBLE_COL, DPI, nature_axes,
                    add_panel_label, save_fig,
                    bottom_legend, corner_badge,
                    NAT_BLUE, NAT_ORANGE, NAT_VERMILLION, NAT_GREEN,
                    SCATTER_S)
from urban_land_projections.paths import _FIG, _OUT, COMPARISON_DIR, ensure_dir
from urban_land_projections.country_sets import load_canonical_countries
from urban_land_projections.pipeline_config import OBS_END_YEAR, BASELINE_YEARS, remap_wb_a3
from scipy.stats import theilslopes

# Long-key income palette (matches _style.INCOME_COLORS short-key palette
# in hue but maps to the WB income_group categorical labels used upstream).
INCOME_COLORS = {
    "Low_income":          NAT_VERMILLION,
    "LowerMiddle_income":  NAT_ORANGE,
    "UpperMiddle_income":  NAT_BLUE,
    "High_income":         NAT_GREEN,
}
INCOME_SHORT = {
    "Low_income": "Low",
    "LowerMiddle_income": "Lower-mid",
    "UpperMiddle_income": "Upper-mid",
    "High_income": "High",
}

# Observed-slope window (2010-2020) and estimator (Theil-Sen) match the ADM0
# table read below, otherwise the gap/spread ratio is biased.
ADM0_CSV = "adm0_projection_vs_observation.csv"
OBS_SLOPE_WINDOW = (2010, 2020)

# NLCD (CONUS-only reference) counts only where it covers at least this share
# of the unit's land (USA: 0.84; every other unit < 0.001).
NLCD_MIN_COVERAGE = 0.5

# Left out of the spread: ESRI 10 m reports about twice the urban land area of the
# ensemble median.
EXCLUDED_PRODUCTS = ("ESRI",)

# Percentage points per unit of urban land fraction (the axes are in pp).
PP = 100.0


def _nlcd_missing_outside_coverage(cur: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the CURRENT table with NLCD missing outside its coverage.

    02_urban_land_by_country divides NLCD's urban land area by the unit's whole land area, so units
    (or parts of units) that NLCD does not cover enter as 0 instead of missing.
    NLCD rows are kept only where coverage_ratio >= NLCD_MIN_COVERAGE,
    with u_mean_area = urban land area / covered (valid) area.
    """
    need = {"coverage_ratio", "urban_area_km2", "valid_area_km2"}
    missing = need - set(cur.columns)
    if missing:
        raise KeyError(f"CURRENT trajectory table lacks {sorted(missing)}; "
                       "cannot mask NLCD outside its coverage")
    is_nlcd = cur["product"] == "NLCD"
    out = cur[~is_nlcd | (cur["coverage_ratio"] >= NLCD_MIN_COVERAGE)].copy()
    nlcd = out["product"] == "NLCD"
    out.loc[nlcd, "u_mean_area"] = (out.loc[nlcd, "urban_area_km2"]
                                    / out.loc[nlcd, "valid_area_km2"])
    return out


def _edge_points(x, y, lim):
    """(x, y, marker) of each point as drawn on the [0, lim] square.

    A point beyond the square moves along the ray from the origin to the
    square's edge, which keeps y / x and so its side of the 1:1 line; it is
    drawn as a triangle pointing off the axis (">" right edge, "^" top edge).
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):   # (0, 0) stays put
        scale = np.minimum(1.0, lim / np.maximum(x, y))
    marker = np.where(scale >= 1.0, "o", np.where(x >= y, ">", "^"))
    return x * scale, y * scale, marker


def main():
    os.environ.setdefault("PAPER_SCOPE", "ed")
    apply_nature_style()

    print("=" * 70)
    print("Supplementary Fig. 16 --- Projection-observation gaps relative to "
          "satellite-product spread")
    print("=" * 70, flush=True)

    # ── Load trajectories ────────────────────────────────
    traj_dir = os.path.join(_OUT, "03_country_series", "ADM0")
    cur_files = [f for f in os.listdir(traj_dir) if f == "urban_land_observed.csv"]
    cur = pd.read_csv(os.path.join(traj_dir, cur_files[0]))

    # Clip observed to pipeline cutoff (pipeline_config.OBS_END_YEAR)
    cur = cur[cur["year"] <= OBS_END_YEAR]
    cur = cur[~cur["product"].isin(EXCLUDED_PRODUCTS)]
    print(f"  Products: {', '.join(sorted(cur['product'].unique()))}")

    if "u_mean_area" not in cur.columns:
        cur["u_mean_area"] = cur["urban_area_km2"] / cur["land_area_km2"].clip(lower=1)

    # NLCD only where it covers the unit; one code per country
    cur = _nlcd_missing_outside_coverage(cur)
    cur = cur.assign(wb_a3=remap_wb_a3(cur["wb_a3"]))
    nlcd_units = sorted(cur.loc[cur["product"] == "NLCD", "wb_a3"].unique())
    print(f"  NLCD kept for: {', '.join(nlcd_units) or 'none'}")

    # Load the ADM0 projection-vs-observation table + grouping. Main analysis
    # set (N=177), pinned explicitly:
    # load_paper_countries() is scope-aware and returns the full coverage set
    # (196) under this script's PAPER_SCOPE="ed". Remap before every merge
    # (ANCHOR_TO_WB) and deduplicate the grouping table.
    paper = set(remap_wb_a3(pd.Series(sorted(load_canonical_countries("B")))))
    anchor = pd.read_csv(os.path.join(COMPARISON_DIR, ADM0_CSV))
    anchor = anchor.assign(wb_a3=remap_wb_a3(anchor["wb_a3"]))
    anchor = anchor[anchor["wb_a3"].isin(paper)].copy()
    if anchor["wb_a3"].duplicated().any():
        raise ValueError(f"{ADM0_CSV} has duplicate wb_a3 codes after remap")

    grp = pd.read_csv(os.path.join(
        _OUT, "02_groupings", "country_groups.csv"
    ))[["wb_a3", "income_group"]]
    grp = grp.assign(wb_a3=remap_wb_a3(grp["wb_a3"])).drop_duplicates("wb_a3")
    anchor = anchor.merge(grp, on="wb_a3", how="left")

    # ── Baseline-level spread per country (BASELINE_YEARS = 2018-2020) ──
    bl = cur[cur.year.isin(BASELINE_YEARS)].copy()
    bl_prod = bl.groupby(["wb_a3", "product"])["u_mean_area"].mean().reset_index()
    bl_stats = bl_prod.groupby("wb_a3")["u_mean_area"].agg(
        ["median", "std", "count"]).reset_index()
    bl_stats.columns = ["wb_a3", "obs_median", "obs_spread", "n_products"]

    # ── Slope spread per country (OBS_SLOPE_WINDOW, Theil-Sen) ──
    y0, y1 = OBS_SLOPE_WINDOW
    slopes = []
    for (wb, prod), grp_data in cur[
        (cur.year >= y0) & (cur.year <= y1)
    ].groupby(["wb_a3", "product"]):
        g = grp_data.sort_values("year")
        if len(g) < 3:
            continue
        x = g.year.values.astype(float)
        y = g.u_mean_area.values.astype(float)
        if np.std(x) == 0:
            continue
        slopes.append({"wb_a3": wb, "slope": theilslopes(y, x)[0]})

    sl = pd.DataFrame(slopes)
    sl_stats = sl.groupby("wb_a3")["slope"].agg(["median", "std"]).reset_index()
    sl_stats.columns = ["wb_a3", "obs_slope_med", "obs_slope_std"]

    # ── Merge everything ─────────────────────────────────
    df = anchor.merge(bl_stats, on="wb_a3", how="inner")
    df = df.merge(sl_stats, on="wb_a3", how="left")
    df["anchor_gap"] = (df.obs_baseline - df.fcast_baseline).abs()
    df["slope_gap"] = (df.slope_obs - df.slope_fut).abs()
    df = df[df.income_group.notna()].copy()

    print(f"  Countries: {len(df)}")

    # Stats: the shares the badges quote
    n = len(df)
    pct = {}
    for label, gap, spread in (("Baseline", "anchor_gap", "obs_spread"),
                               ("Growth rate", "slope_gap", "obs_slope_std")):
        k = int((df[gap] > df[spread]).sum())
        pct[label] = f"{100 * k / n:.0f}%"
        print(f"  {label + ':':<12} gap > spread in {k}/{n} countries ({pct[label]})")

    # ── Figure ───────────────────────────────────────────
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(DOUBLE_COL, DOUBLE_COL * 0.40))

    for ax_panel, x_col, y_col, panel_label, xlabel, ylabel, share in [
        (ax_a, "obs_spread", "anchor_gap", "a",
         "Inter-product standard deviation (pp)", "Baseline-level gap (pp)",
         pct["Baseline"]),
        (ax_b, "obs_slope_std", "slope_gap", "b",
         "Inter-product standard deviation (pp/yr)", "Growth-rate gap (pp/yr)",
         pct["Growth rate"]),
    ]:
        nature_axes(ax_panel)

        vals = pd.concat([df[x_col], df[y_col]]).dropna()
        lim = PP * max(vals.quantile(0.98), 1e-6)

        # Scatter by income; off-scale countries on the edge, and no marker
        # cut by the frame
        for inc, color in INCOME_COLORS.items():
            mask = df.income_group == inc
            sub = df[mask]
            if len(sub) == 0:
                continue
            xs, ys, marker = _edge_points(sub[x_col] * PP, sub[y_col] * PP, lim)
            for m in np.unique(marker):
                on = marker == m
                ax_panel.scatter(
                    xs[on], ys[on], marker=m,
                    s=SCATTER_S, c=color, alpha=0.55,
                    edgecolors="#444444", linewidths=0.15, zorder=4,
                    clip_on=False)

        # 1:1 diagonal: gap equals spread
        ax_panel.plot([0, lim], [0, lim], color="#aaaaaa",
                      linewidth=0.6, linestyle="--", zorder=2)

        # Share of countries above the 1:1 line (plain text)
        corner_badge(ax_panel,
                     f"Gap > spread:\n{share} of countries",
                     corner="se", fontsize=6,
                     color="#333333", boxed=False)

        ax_panel.set_xlabel(xlabel, fontsize=7)
        ax_panel.set_ylabel(ylabel, fontsize=7)
        ax_panel.set_xlim(0, lim)
        ax_panel.set_ylim(0, lim)

        add_panel_label(ax_panel, panel_label)

    # Shared legend
    inc_handles = [Line2D([], [], marker="o", color="none",
                          markerfacecolor=c, markeredgecolor="#444444",
                          markeredgewidth=0.2, markersize=4,
                          label=INCOME_SHORT[inc])
                   for inc, c in INCOME_COLORS.items()]
    bottom_legend(fig, inc_handles, ncol=4, y=-0.02,
                  title="Income group",
                  handletextpad=0.3, columnspacing=1.0)

    plt.tight_layout(rect=[0, 0.04, 1, 1])

    # ── Save ─────────────────────────────────────────────
    save_fig(fig, "si16_product_agreement.pdf", is_si=True)
    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
