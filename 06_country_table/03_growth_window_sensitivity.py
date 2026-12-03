"""
03_growth_window_sensitivity — Supplementary Table 15: sensitivity of
projected-to-observed growth-rate ratios (GR) to observed and projected growth
windows.
Computes four GR variants per main-set country with one aggregation rule
(median across products; on the projection side within each SSP, then across
SSPs), so the country ordering and the income × climate gradient are
comparable across variants:
  GR1_canonical : projected 2020-2050 / observed 2010-2020 (main specification)
  GR2_short     : projected 2020-2030 / observed 2010-2020
  GR3_long_obs  : projected 2020-2050 / observed 1990-2020
  GR4_endpoint  : projected slope from the 2020 and 2050 values / observed 2010-2020
Minimum points and projection families per variant. An
observed product needs >= 3 points in a Theil-Sen window (MIN_SLOPE_POINTS):
a satellite series carries year-to-year classification noise. A projection
product is a projected path without that noise, so its slope only needs the
window's start year and one more point (FORECAST_MIN_POINTS; two points give
the projected change itself). The run prints the families of each variant and
writes them per country (families_fut_* columns):
  GR1, GR3 (2020-2050):       CHEN, GAO, HE, HOU, LI
  GR2 (2020-2030):            CHEN, GAO, HE, HOU, LI (GAO and LI report
                              every 10 years: their 2020-2030 change)
  GR4 (2020 and 2050 values): CHEN, GAO, HE, HOU, LI
  HUANG (2050 only) and ZHANG (first year 2030) have no 2020 value and enter
  none of GR1-GR4, so all four variants use the same five families and the
  GR1-vs-GR2 contrast is a window contrast only.
GR5_median_then_slope (ST15 last row; not in the rank-correlation block):
per-year median series (projection: within SSP, then across SSPs), then one
Theil-Sen slope — aggregation-order sensitivity. Its per-year medians use the
products that report in that year (CHEN, HE, HOU only in 2025, 2035, 2045;
ZHANG joins in 2030 and 2050, HUANG in 2050).
Groupings come from country_table.csv after the ANCHOR_TO_WB remap (ADO, DRC,
ROM, TMP -> AND, COD, ROU, TLS); the output is keyed by the remapped codes and
every country must get a group.
Inputs: 03_country_series/ADM0/ CSVs + country_table.csv.
Output: <OUT_ROOT>/06_country_table/table_st15_growth_window_sensitivity.csv
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import theilslopes, spearmanr

_HERE = os.path.dirname(os.path.abspath(__file__))

from urban_land_projections.country_sets import load_paper_countries
from urban_land_projections.paths import _OUT
from urban_land_projections.pipeline_config import (
    BASELINE_YEARS,
    CANONICAL_CURRENT_PRODUCTS,
    EXCLUDE_CURRENT,
    MODEL_FAMILIES,
    OBS_END_YEAR,
    remap_wb_a3,
)


# ── Window definitions ────────────────────────────────────────────
OBS_WIN_CANONICAL = (2010, 2020)
OBS_WIN_LONG = (1990, 2020)
FUT_WIN_CANONICAL = (2020, 2050)
FUT_WIN_SHORT = (2020, 2030)
EXTRAP_HORIZON = 30  # years from 2020 baseline to 2050 endpoint
MIN_SLOPE_POINTS = 3  # finite points an observed product needs for a Theil-Sen slope
FORECAST_MIN_POINTS = 2  # a projection product: the window start year plus one more point
GROUP_COLS = ["income_group", "climate_zone", "urban_group", "is_africa"]

TRAJ_DIR = Path(_OUT) / "03_country_series" / "ADM0"
CUR_CSV = TRAJ_DIR / "urban_land_observed.csv"
FUT_CSV = TRAJ_DIR / "urban_land_projected.csv"

COUNTRY_TABLE_CSV = (Path(_OUT) / "06_country_table" / "country_table.csv")
OUT_CSV = Path(_OUT) / "06_country_table" / "table_st15_growth_window_sensitivity.csv"


# ── Slope helpers ─────────────────────────────────────────────────

def _ts_slope(years, values):
    """Theil-Sen slope. Returns NaN if <3 points, 0.0 if all values are equal."""
    years = np.asarray(years, dtype=float)
    values = np.asarray(values, dtype=float)
    mask = np.isfinite(years) & np.isfinite(values)
    if mask.sum() < MIN_SLOPE_POINTS:
        return np.nan
    y, v = years[mask], values[mask]
    if np.all(v == v[0]):
        return 0.0
    return float(theilslopes(v, y)[0])


def _forecast_slope(years, values, start_year):
    """Theil-Sen slope of one projection product over a window that starts at
    `start_year`. NaN unless the product reports `start_year` and has at least
    FORECAST_MIN_POINTS finite points (two points give the projected change
    itself); 0.0 if all values are equal."""
    years = np.asarray(years, dtype=float)
    values = np.asarray(values, dtype=float)
    mask = np.isfinite(years) & np.isfinite(values)
    y, v = years[mask], values[mask]
    if len(y) < FORECAST_MIN_POINTS or not np.any(y == start_year):
        return np.nan
    if np.all(v == v[0]):
        return 0.0
    return float(theilslopes(v, y)[0])


def _per_country_slope(df, year_col, val_col, key_col, win, by_ssp=False,
                       forecast=False):
    """Per (country, key) Theil-Sen slope over `win`, then median across keys.

    df must have columns {wb_a3, year_col, val_col, key_col}. With
    `forecast`, the projection rule applies (_forecast_slope), otherwise the
    observed rule (_ts_slope). Returns Series indexed by wb_a3.
    """
    sub = df[(df[year_col] >= win[0]) & (df[year_col] <= win[1])].copy()
    rows = []
    for (wb, key), g in sub.groupby(["wb_a3", key_col]):
        if forecast:
            s = _forecast_slope(g[year_col].values, g[val_col].values, win[0])
        else:
            s = _ts_slope(g[year_col].values, g[val_col].values)
        rows.append({"wb_a3": wb, key_col: key, "slope": s})
    if not rows:
        return pd.Series(dtype=float, name="slope_med")
    sl = pd.DataFrame(rows)
    return _aggregate_slopes(sl, key_col, by_ssp)


def _per_country_endpoint_diff(df, year_col, val_col, key_col,
                               y_lo, y_hi, horizon, by_ssp=False):
    """Per country: median across `key_col` of (val(y_hi) - val(y_lo)) / horizon.

    For GR4 (endpoint-based projected slope). Drops keys missing either endpoint.
    """
    rows = []
    for (wb, key), g in df.groupby(["wb_a3", key_col]):
        v_lo_arr = g.loc[g[year_col] == y_lo, val_col].values
        v_hi_arr = g.loc[g[year_col] == y_hi, val_col].values
        if len(v_lo_arr) == 0 or len(v_hi_arr) == 0:
            continue
        slope = float((v_hi_arr.mean() - v_lo_arr.mean()) / horizon)
        rows.append({"wb_a3": wb, key_col: key, "slope": slope})
    if not rows:
        return pd.Series(dtype=float, name="slope_med")
    sl = pd.DataFrame(rows)
    return _aggregate_slopes(sl, key_col, by_ssp)

def _aggregate_slopes(sl, key_col, by_ssp):
    """Median across keys per country; with by_ssp, first within each SSP then
    across SSPs (projection side; same rule as 01_projection_vs_observation slope_fut)."""
    if by_ssp:
        sl = sl.assign(_ssp=sl[key_col].str.extract(r"(SSP[1-5])")[0])
        return (sl.groupby(["wb_a3", "_ssp"])["slope"].median()
                  .groupby(level=0).median().rename("slope_med"))
    return sl.groupby("wb_a3")["slope"].median().rename("slope_med")


def _median_then_slope(df, year_col, val_col, win, by_ssp=False):
    """Per-year median across products (with by_ssp: within each SSP, then
    across SSPs), then one Theil-Sen slope over `win` per country (GR5)."""
    sub = df[(df[year_col] >= win[0]) & (df[year_col] <= win[1])]
    if by_ssp:
        med = (sub.groupby(["wb_a3", "ssp", year_col])[val_col].median()
                  .groupby(level=["wb_a3", year_col]).median())
    else:
        med = sub.groupby(["wb_a3", year_col])[val_col].median()
    med = med.reset_index()
    slopes = {wb: _ts_slope(g[year_col].values, g[val_col].values)
              for wb, g in med.groupby("wb_a3")}
    return pd.Series(slopes, dtype=float, name="slope_mts")


def _families_per_country(df, year_col, val_col, win,
                          min_points=FORECAST_MIN_POINTS, years=None):
    """Per country, the projection families that give a value for a variant.

    A family counts if at least one of its products reports the window start
    year and has >= min_points finite years in `win` (the _forecast_slope
    rule); with `years`, only those years count (GR4 endpoints: 2020 and
    2050). Returns 'CHEN;GAO;HE;HOU;LI' strings indexed by wb_a3.
    """
    sub = df[(df[year_col] >= win[0]) & (df[year_col] <= win[1])]
    if years is not None:
        sub = sub[sub[year_col].isin(years)]
    sub = sub[np.isfinite(sub[val_col].astype(float))]
    by_product = sub.groupby(["wb_a3", "product"])[year_col]
    n_years = by_product.nunique()
    has_start = by_product.agg(lambda y: bool((y == win[0]).any()))
    ok = n_years[(n_years >= min_points) & has_start].reset_index()
    family = ok["product"].str.split("_", n=1).str[0]
    return (family.groupby(ok["wb_a3"])
                  .agg(lambda s: ";".join(sorted(set(s)))).rename("families"))


def _attach_groupings(df, master):
    """country_table groupings for a wb_a3-indexed frame.

    load_paper_countries() and the trajectory CSVs use WB alternate codes
    (ADO, DRC, ROM, TMP); country_table.csv uses the remapped ISO codes. The
    index is remapped before the merge, and a country left without a group
    is an error (it would drop out of the income x climate cells).
    """
    out = df.copy()
    out.index = pd.Index(remap_wb_a3(out.index.to_series()), name="wb_a3")
    out = out.merge(master[["wb_a3"] + GROUP_COLS],
                    left_index=True, right_on="wb_a3",
                    how="left").set_index("wb_a3")
    missing = sorted(out.index[out[GROUP_COLS].isna().any(axis=1)])
    if missing:
        raise ValueError(f"no country_table grouping for {missing}")
    return out


def min_off_diagonal(rho: pd.DataFrame) -> float:
    """Smallest off-diagonal value of a square correlation table (NaN skipped)."""
    return float(rho.mask(np.eye(len(rho), dtype=bool)).min().min())



# ── Main ──────────────────────────────────────────────────────────

def main():
    main_set = load_paper_countries()
    print(f"main set N = {len(main_set)}")

    # Load CURRENT (observed) — restrict to canonical 6-product subset.
    cur = pd.read_csv(CUR_CSV)
    cur = cur[~cur["product"].isin(EXCLUDE_CURRENT)].copy()
    cur = cur[cur["product"].isin(CANONICAL_CURRENT_PRODUCTS)].copy()
    cur = cur[cur["year"] <= OBS_END_YEAR].copy()
    cur = cur[cur["wb_a3"].isin(main_set)].copy()
    print(f"CURRENT rows after canonical+main set filter: {len(cur):,}")

    # Load FUTURE — recover family from product prefix.
    fut = pd.read_csv(FUT_CSV)
    fut["family"] = fut["product"].str.split("_", n=1).str[0]
    fut["ssp"] = fut["product"].str.extract(r"(SSP[1-5])")[0]
    fut = fut[fut["family"].isin(MODEL_FAMILIES)].copy()
    fut = fut[fut["wb_a3"].isin(main_set)].copy()
    print(f"FUTURE rows after family+main set filter: {len(fut):,}")
    print(f"FUTURE families present: "
          f"{sorted(fut['family'].unique().tolist())}")

    # Families behind each projection variant: a projection product
    # needs the window start year and >= FORECAST_MIN_POINTS points, so every
    # variant keeps the five families with a 2020 value. Printed here and
    # written per country below.
    fam_long = _families_per_country(fut, "year", "u_mean_area",
                                     FUT_WIN_CANONICAL)
    fam_short = _families_per_country(fut, "year", "u_mean_area",
                                      FUT_WIN_SHORT)
    fam_end = _families_per_country(fut, "year", "u_mean_area",
                                    FUT_WIN_CANONICAL, years=(2020, 2050))
    print(f"Projection families per variant "
          f"(projection product needs the window start and >= {FORECAST_MIN_POINTS} points; "
          f"[n countries]):")
    for label, fam in (("slope_fut_long 2020-2050 (GR1, GR3)", fam_long),
                       ("slope_fut_short 2020-2030 (GR2)", fam_short),
                       ("slope_fut_endpoint 2020 & 2050 (GR4)", fam_end)):
        sets = "; ".join(f"{k.replace(';', ', ')} [{v}]"
                         for k, v in fam.value_counts().items())
        print(f"  {label}: {sets}")

    # ── Slopes ────────────────────────────────────────────────────
    print("\nFitting slopes …")
    s_obs_short = _per_country_slope(cur, "year", "u_mean_area",
                                     "product", OBS_WIN_CANONICAL)
    s_obs_long = _per_country_slope(cur, "year", "u_mean_area",
                                    "product", OBS_WIN_LONG)
    s_fut_long = _per_country_slope(fut, "year", "u_mean_area",
                                    "product", FUT_WIN_CANONICAL, by_ssp=True,
                                    forecast=True)
    s_fut_short = _per_country_slope(fut, "year", "u_mean_area",
                                     "product", FUT_WIN_SHORT, by_ssp=True,
                                     forecast=True)
    s_fut_endpoint = _per_country_endpoint_diff(
        fut, "year", "u_mean_area", "product", 2020, 2050, EXTRAP_HORIZON,
        by_ssp=True)

    print(f"  slope_obs(2010-2020)  N={s_obs_short.notna().sum()}")
    print(f"  slope_obs(1990-2020)  N={s_obs_long.notna().sum()}")
    print(f"  slope_fut(2020-2050)  N={s_fut_long.notna().sum()}")
    print(f"  slope_fut(2020-2030)  N={s_fut_short.notna().sum()}")
    print(f"  slope_fut_endpoint    N={s_fut_endpoint.notna().sum()}")

    # ── Combine into per-country DataFrame ────────────────────────
    df = pd.DataFrame({"wb_a3": sorted(main_set)}).set_index("wb_a3")
    df["slope_obs_short"] = s_obs_short
    df["slope_obs_long"] = s_obs_long
    df["slope_fut_long"] = s_fut_long
    df["slope_fut_short"] = s_fut_short
    df["slope_fut_endpoint"] = s_fut_endpoint

    def _safe_ratio(a, b):
        return np.where((b.abs() > 1e-8) & a.notna() & b.notna(), a / b, np.nan)

    df["GR1_canonical"] = _safe_ratio(df["slope_fut_long"],
                                      df["slope_obs_short"])
    df["GR2_short"] = _safe_ratio(df["slope_fut_short"],
                                  df["slope_obs_short"])
    df["GR3_long_obs"] = _safe_ratio(df["slope_fut_long"],
                                     df["slope_obs_long"])
    df["GR4_endpoint"] = _safe_ratio(df["slope_fut_endpoint"],
                                     df["slope_obs_short"])

    # Aggregation-order sensitivity (ST15 last row)
    df["slope_obs_mts"] = _median_then_slope(cur, "year", "u_mean_area",
                                             OBS_WIN_CANONICAL)
    df["slope_fut_mts"] = _median_then_slope(fut, "year", "u_mean_area",
                                             FUT_WIN_CANONICAL, by_ssp=True)
    df["GR5_median_then_slope"] = _safe_ratio(df["slope_fut_mts"],
                                              df["slope_obs_mts"])
    df["families_fut_long"] = fam_long
    df["families_fut_short"] = fam_short
    df["families_fut_endpoint"] = fam_end

    # Attach groupings from country_table (remapped codes)
    master = pd.read_csv(COUNTRY_TABLE_CSV)
    df = _attach_groupings(df, master)

    df.to_csv(OUT_CSV)
    print(f"\nwrote {OUT_CSV}  ({len(df)} rows)")

    # ── Summary stats ─────────────────────────────────────────────
    GR_COLS = ["GR1_canonical", "GR2_short", "GR3_long_obs", "GR4_endpoint"]

    print("\n=== Per-variant summary (main set N=177) ===")
    print(df[GR_COLS].describe(percentiles=[0.25, 0.5, 0.75]).round(3))

    print("\n=== Sign distribution (GR < 1 = projection undershoots) ===")
    for col in GR_COLS:
        v = df[col].dropna()
        below = (v < 1).sum()
        print(f"  {col:18s}  median={v.median():.3f}  "
              f"GR<1: {below}/{len(v)} ({below/len(v)*100:.1f}%)")

    v = df["GR5_median_then_slope"].dropna()
    q25, q50, q75 = v.quantile([0.25, 0.5, 0.75])
    below = (v < 1).sum()
    print(f"  GR5_median_then_slope (aggregation order; ST15 last row)  "
          f"median={q50:.3f}  Q25={q25:.3f}  Q75={q75:.3f}  "
          f"GR<1: {below}/{len(v)} ({below/len(v)*100:.1f}%)  mean={v.mean():.3f}")

    print("\n=== Cross-variant Spearman correlation (per-country GR) ===")
    rho_arr = np.full((len(GR_COLS), len(GR_COLS)), np.nan)
    for i, a in enumerate(GR_COLS):
        for j, b in enumerate(GR_COLS):
            if i == j:
                rho_arr[i, j] = 1.0
                continue
            mask = df[a].notna() & df[b].notna()
            if mask.sum() >= 5:
                x = np.asarray(df.loc[mask, a].values, dtype=float)
                y = np.asarray(df.loc[mask, b].values, dtype=float)
                rho_arr[i, j] = float(spearmanr(x, y).statistic)
    rho_mat = pd.DataFrame(rho_arr, index=GR_COLS, columns=GR_COLS)
    print(rho_mat.round(3))

    # ── Income × climate gradient ─────────────────────────────────
    print("\n=== Income × climate cell median GR (Fig 3d frame) ===")
    INC_ORDER = ["Low_income", "LowerMiddle_income",
                 "UpperMiddle_income", "High_income"]
    CLI_ORDER = ["A_Tropical", "B_Arid", "C_Temperate", "D_Cold"]

    for col in GR_COLS:
        print(f"\n--- {col} ---")
        piv = df.pivot_table(index="income_group", columns="climate_zone",
                             values=col, aggfunc="median")
        piv = piv.reindex(index=INC_ORDER, columns=CLI_ORDER)
        print(piv.round(3))

    # ── Gradient preservation: rank correlation by cell ──────────
    print("\n=== Cell-median rank correlation between variants ===")
    cell_rows = []
    for col in GR_COLS:
        piv = df.pivot_table(index="income_group", columns="climate_zone",
                             values=col, aggfunc="median")
        piv = piv.reindex(index=INC_ORDER, columns=CLI_ORDER)
        cell_rows.append(piv.values.flatten())
    cells = pd.DataFrame(cell_rows, index=GR_COLS).T
    rho_cell_arr = np.full((len(GR_COLS), len(GR_COLS)), np.nan)
    for i, a in enumerate(GR_COLS):
        for j, b in enumerate(GR_COLS):
            if i == j:
                rho_cell_arr[i, j] = 1.0
                continue
            mask = cells[a].notna() & cells[b].notna()
            if mask.sum() >= 5:
                x = np.asarray(cells.loc[mask, a].values, dtype=float)
                y = np.asarray(cells.loc[mask, b].values, dtype=float)
                rho_cell_arr[i, j] = float(spearmanr(x, y).statistic)
    rho_cells = pd.DataFrame(rho_cell_arr, index=GR_COLS, columns=GR_COLS)
    print(rho_cells.round(3))

    # ── Summary ───────────────────────────────────────────────────
    print("\n=== Summary ===")
    min_off = min_off_diagonal(rho_cells)
    print(f"Minimum off-diagonal cell-rank correlation: {min_off:.3f}")
    if min_off >= 0.7:
        print("Income × climate gradient preserved across the four variants.")
    elif min_off >= 0.4:
        print("Gradient qualitatively similar, with notable variant differences.")
    else:
        print("Gradient diverges across variants.")

    print(f"\nDone. Wrote per-country variants to:\n  {OUT_CSV}")


if __name__ == "__main__":
    main()
