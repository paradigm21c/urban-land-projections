#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Group trajectories of observed and projected urban land fraction (Fig. 1; Supplementary Figs 4, 7 and 8).
Aggregates country obs vs projection trajectories by Income × Urban group (4×4 matrix); classifies each cell as converged / exceeded / divergent at 2020 overlap.
Observed group baseline, product-first: each product's mean over BASELINE_YEARS (2018-2020), then the median over products, as 01_projection_vs_observation and 01_country_table do for countries; not the mean of the plotted per-year medians, whose product set changes between 2018 and 2020 (GHSL and GISD30 report 2020 only).
Default country universe B (N=177). Override COUNTRY_OPTION or pass --country-option for ED variants.
The country filter must succeed: a failure stops the run, and with set B and the 2024 grouping every country must get an income and urban group.
Projection line: in each group, the median over a fixed family set, the families with a 2020 value, at the years >= 2020 at which all of them report. SSP2: CHEN, GAO, HE, HOU and LI at 2020, 2030, ..., 2100; ZHANG and HUANG have no 2020 value and do not enter the line. Continuous-only: GAO and HE.
Inputs: ADM0 urban_land_observed.csv and urban_land_projected.csv, country_groups.csv (02_climate_zones).
Outputs (OUT_DIR): group_summary.csv (16 rows), group_trajectories.csv (long-form; n_members = products or families in each median); SSP-specific and continuous-only variants.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from urban_land_projections import pipeline_config as cfg

# MODULE-LEVEL GLOBALS (overridable by orchestrator)
OUT_DIR = str(cfg.OUT_ROOT / "05_country_comparison")
TRAJ_DIR = str(cfg.OUT_ROOT / "03_country_series")
CLIMATE_DIR = str(cfg.OUT_ROOT / "02_groupings")

# "B" = main country set, N=177; override to "A" (N=196) for ED variants.
COUNTRY_OPTION = "B"
GROUPING_VINTAGES = (2024, 2021)   # main, then the SI 4 sensitivity

# Convergence thresholds (percentage points)
CONVERGED_THR = 2.0    # |obs - projection| <= 2 pp: converged; obs - projection > 2 pp: exceeded; otherwise divergent

# Overlap year for obs vs projection comparison
OVERLAP_YEAR = 2020

# Canonical 6-product subset (C3S, GHSL, GISA, GISD30, GLCFCS, WSF_1985_2015); excludes ESRI and short-lived products.
from urban_land_projections.pipeline_config import EXCLUDE_CURRENT, BASELINE_YEARS

# Trend periods
OBS_TREND_START = 2000
OBS_TREND_END = 2019
FORECAST_TREND_START = 2020
FORECAST_TREND_END = 2050
OVERLAP_TREND_START = 2010
OVERLAP_TREND_END = 2020

# Group ordering
INCOME_ORDER = ["Low_income", "LowerMiddle_income", "UpperMiddle_income", "High_income"]
URBAN_ORDER = ["High_urban", "UpperMid_urban", "LowerMid_urban", "Low_urban"]


def _theil_sen_slope(years: np.ndarray, values: np.ndarray) -> float:
    """Theil-Sen slope from 1-D arrays."""
    n = len(years)
    if n < 2:
        return np.nan
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            if years[j] != years[i]:
                slopes.append((values[j] - values[i]) / (years[j] - years[i]))
    return float(np.median(slopes)) if slopes else np.nan


def _extract_family(product_name: str) -> str:
    """CHEN_SSP1_RCP19 → CHEN."""
    return product_name.split("_")[0].upper()


def _extract_ssp(product_name: str) -> str:
    """CHEN_SSP2_RCP45 → SSP2."""
    for part in product_name.split("_"):
        if part.startswith("SSP"):
            return part[:4]  # SSP1, SSP2, ..., SSP5
    return "UNKNOWN"


def _restrict_to_canonical(df_grp: pd.DataFrame, canonical: set, label: str,
                           require_all: bool) -> pd.DataFrame:
    """Keep the grouping rows of the countries in the selected set.

    Every country of the set that cannot be placed in an income x urban cell
    (no grouping row, or no income or urban group) is named. With
    require_all (the main analysis: set B with the 2024 grouping) that is an
    error, so Fig 1 cannot run on a different country set without notice.
    """
    if not canonical:
        raise ValueError(f"country set {label} is empty")
    out = df_grp[df_grp["wb_a3"].isin(canonical)].copy()
    placed = set(out.dropna(subset=["income_group", "urban_group"])["wb_a3"])
    unplaced = sorted(set(canonical) - placed)
    if unplaced:
        msg = (f"{len(unplaced)} of {len(canonical)} countries in set {label} "
               f"have no income/urban group: {unplaced}")
        if require_all:
            raise ValueError(msg)
        print(f"  [NOTE] {msg}; they are left out of this variant")
    return out


def _product_first_baseline(cur_agg: pd.DataFrame, grp_cols: list[str],
                            years) -> pd.DataFrame:
    """Observed group baseline, product first.

    cur_agg has one row per (product, group, year). Each product's mean over
    `years` in a group, then the median over products: the rule 01_projection_vs_observation and
    01_country_table use for the country baseline. Returns grp_cols +
    obs_baseline (percent, as u_frac_group).
    """
    bl = cur_agg[cur_agg["year"].isin(list(years))]
    per_product = bl.groupby(grp_cols + ["product"])["u_frac_group"].mean()
    return (per_product.groupby(level=grp_cols).median()
            .rename("obs_baseline").reset_index())


def _fixed_family_forecast(fut_agg: pd.DataFrame, grp_cols: list[str],
                           anchor_year: int = OVERLAP_YEAR) -> pd.DataFrame:
    """Projection rows that form a fixed-composition ensemble.

    fut_agg has one row per (family, group, year). A group's ensemble is the
    set of families with a value at anchor_year (the projected 2020 baseline).
    A group-year is kept only if it is >= anchor_year and every one of those
    families reports, and only their rows are kept, so each median of the
    projection line is taken over the same families. This drops the
    single-family years (2010 GAO, 2015 HOU), the 5-year steps that only
    CHEN/HE/HOU report (2025, 2035, ...) and the families without a 2020
    value (ZHANG, HUANG).
    """
    keys = ["family"] + grp_cols
    valid = fut_agg[np.isfinite(fut_agg["u_frac_group"].astype(float))]
    members = valid.loc[valid["year"] == anchor_year, keys].drop_duplicates()
    n_members = members.groupby(grp_cols).size().rename("n_members").reset_index()
    sub = valid[valid["year"] >= anchor_year].merge(members, on=keys, how="inner")
    n_rep = (sub.groupby(grp_cols + ["year"])["family"].nunique()
             .rename("n_rep").reset_index().merge(n_members, on=grp_cols))
    full = n_rep.loc[n_rep["n_rep"] == n_rep["n_members"], grp_cols + ["year"]]
    kept = sub.merge(full, on=grp_cols + ["year"], how="inner")
    return kept.sort_values(keys + ["year"]).reset_index(drop=True)


def _describe_forecast_ensemble(fut_all: pd.DataFrame,
                                fut_kept: pd.DataFrame) -> str:
    """One-line statement of the projection-line rule for the run log."""
    fams = sorted(fut_kept["family"].unique())
    left_out = sorted(set(fut_all["family"]) - set(fams))
    kept = sorted(int(y) for y in fut_kept["year"].unique())
    dropped = sorted(int(y) for y in set(fut_all["year"]) - set(kept))
    return (f"FUTURE line: median over the families with a {OVERLAP_YEAR} value "
            f"({', '.join(fams) or 'none'}), at the years all of them report "
            f"({', '.join(map(str, kept)) or 'none'}); dropped years: "
            f"{', '.join(map(str, dropped)) or 'none'}; families without a "
            f"{OVERLAP_YEAR} value: {', '.join(left_out) or 'none'}")


def main(
    grouping_vintage: int = 2024,
    country_option: str | None = None,
) -> None:
    """Run the group convergence diagnostic.

    grouping_vintage: 2024 (main) or 2021 (sensitivity); controls which country_groups CSV is used and output filename suffix.
    country_option: "A"/"B"/"C"/"D" or None (falls back to COUNTRY_OPTION). "B" (N=177, main set) adds no suffix; others append _n{N}.
    """
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve country option (parameter overrides module global)
    co = country_option if country_option is not None else COUNTRY_OPTION

    # Vintage-dependent file naming
    if grouping_vintage == 2024:
        grp_filename = "country_groups.csv"
        vintage_suffix = ""
    elif grouping_vintage == 2021:
        grp_filename = "country_groups_2021.csv"
        vintage_suffix = "_grouping2021"
    else:
        raise ValueError(f"Unsupported grouping_vintage: {grouping_vintage}")

    output_extra_suffix = vintage_suffix  # may be extended with _n{N} once the set size N is known

    print("=" * 70)
    print(
        f"Group trajectories and convergence diagnostic "
        f"[grouping={grouping_vintage}, country_option={co}]"
    )
    print("=" * 70, flush=True)

    # ── Load data ─────────────────────────────────────────────
    traj_dir = Path(TRAJ_DIR) / "ADM0"
    current_csv = traj_dir / "urban_land_observed.csv"
    future_csv = traj_dir / "urban_land_projected.csv"
    grouping_csv = Path(CLIMATE_DIR) / grp_filename

    for p in [current_csv, future_csv, grouping_csv]:
        if not p.exists():
            raise FileNotFoundError(f"Required input not found: {p}")

    df_cur = pd.read_csv(current_csv, usecols=[
        "product", "wb_a3", "year", "urban_area_km2", "land_area_km2",
    ])
    df_fut = pd.read_csv(future_csv, usecols=[
        "product", "wb_a3", "year", "urban_area_km2", "land_area_km2",
    ])
    df_grp = pd.read_csv(grouping_csv, usecols=[
        "wb_a3", "income_group", "urban_group",
    ])
    # Deduplicate: multi-zone countries appear multiple times
    df_grp = df_grp.drop_duplicates("wb_a3")

    # ── WB-A3 remap: align WB alternate codes (ADO, DRC, ROM, TMP, WBG) with ISO-3 grouping codes. See pipeline_config.ANCHOR_TO_WB.
    from urban_land_projections.pipeline_config import remap_wb_a3, ANCHOR_TO_WB as ANCHOR_TO_WB_LOCAL
    df_cur["wb_a3"] = remap_wb_a3(df_cur["wb_a3"])
    df_fut["wb_a3"] = remap_wb_a3(df_fut["wb_a3"])

    # ── Country-set filter ────────────────────────────────────
    # "B" (N=177) matches fig02/fig03/fig04. Override to "A" (N=196) for ED variants.
    # The run stops if the country set cannot be built, so the Fig. 1 inputs are
    # never written from the unfiltered grouping.
    from urban_land_projections.country_sets import load_canonical_countries
    canonical = set(load_canonical_countries(co))
    # Apply the same remap to the country set so post-remap codes match
    canonical = {ANCHOR_TO_WB_LOCAL.get(c, c) for c in canonical}
    n_before = len(df_grp)
    df_grp = _restrict_to_canonical(
        df_grp, canonical, co,
        require_all=(co == "B" and grouping_vintage == 2024))
    print(f"  [country set {co}, remapped] Grouping filtered: "
          f"{n_before} -> {len(df_grp)} countries")

    # Append _n{N} when not the main set "B" (e.g. _n196, combined as _grouping2021_n196).
    if co != "B":
        output_extra_suffix = f"{vintage_suffix}_n{len(canonical)}"
        print(f"  [country_option={co}] output suffix: {output_extra_suffix!r}")

    # Keep the six canonical products (drop pipeline_config.EXCLUDE_CURRENT)
    if EXCLUDE_CURRENT:
        before = len(df_cur)
        df_cur = df_cur[~df_cur["product"].isin(EXCLUDE_CURRENT)]
        print(f"  Excluded {EXCLUDE_CURRENT}: {before - len(df_cur):,} rows removed")

    # Clip CURRENT to pipeline_config.OBS_END_YEAR, the cutoff the figures use.
    from urban_land_projections.pipeline_config import OBS_END_YEAR
    before = len(df_cur)
    df_cur = df_cur[df_cur["year"] <= OBS_END_YEAR]
    print(f"  Clipped CURRENT to year <= {OBS_END_YEAR}: "
          f"{before - len(df_cur):,} rows removed")

    print(f"  CURRENT: {len(df_cur):,} rows, {df_cur['product'].nunique()} products")
    print(f"  FUTURE:  {len(df_fut):,} rows, {df_fut['product'].nunique()} products")
    print(f"  Groups:  {len(df_grp)} countries")

    # ── Compute urban land fraction ────────────────────────────────
    for df in [df_cur, df_fut]:
        df["u_frac"] = np.where(
            df["land_area_km2"] > 0,
            df["urban_area_km2"] / df["land_area_km2"] * 100.0,
            np.nan,
        )

    # Extract model family and SSP for future products
    df_fut["family"] = df_fut["product"].apply(_extract_family)
    df_fut["ssp"] = df_fut["product"].apply(_extract_ssp)
    print(f"  SSPs found: {sorted(df_fut['ssp'].unique())}")

    # ── Merge with grouping ───────────────────────────────────
    df_cur = df_cur.merge(df_grp, on="wb_a3", how="inner")
    df_fut = df_fut.merge(df_grp, on="wb_a3", how="inner")

    print(f"  After merge: CURRENT {len(df_cur):,}, FUTURE {len(df_fut):,}")

    # ── Aggregate by group ────────────────────────────────────
    # For CURRENT: aggregate across countries within group, then compute
    # median/IQR across satellite products per year.
    # Step 1: per (product, group, year) -> area-weighted mean u_frac
    def _group_weighted_mean(sub):
        total_land = sub["land_area_km2"].sum()
        if total_land <= 0:
            return np.nan
        return (sub["urban_area_km2"].sum() / total_land) * 100.0

    grp_cols = ["income_group", "urban_group"]

    # CURRENT: per (product, group, year)
    cur_agg = (
        df_cur.groupby(["product"] + grp_cols + ["year"])
        .apply(_group_weighted_mean, include_groups=False)
        .reset_index(name="u_frac_group")
    )

    # Drop group-years with fewer than 3 products (unstable median)
    MIN_PRODUCTS = 3
    prod_count = cur_agg.groupby(grp_cols + ["year"]).size().reset_index(name="n_prod")
    cur_agg = cur_agg.merge(prod_count, on=grp_cols + ["year"])
    n_dropped = (cur_agg["n_prod"] < MIN_PRODUCTS).sum()
    cur_agg = cur_agg[cur_agg["n_prod"] >= MIN_PRODUCTS].drop(columns="n_prod")
    print(f"  Dropped {n_dropped} group-year-product rows with <{MIN_PRODUCTS} products")

    # Then median + IQR across products per (group, year)
    cur_stats = (
        cur_agg.groupby(grp_cols + ["year"])["u_frac_group"]
        .agg(median="median", q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75),
             n_members="count")
        .reset_index()
    )
    cur_stats["source"] = "CURRENT"

    # Observed baseline per group, product-first
    obs_baseline = (_product_first_baseline(cur_agg, grp_cols, BASELINE_YEARS)
                    .set_index(grp_cols)["obs_baseline"])

    # ── Helper: aggregate FUTURE subset → trajectory + summary CSVs ──
    def _aggregate_future(df_fut_sub, suffix, label, verbose=True):
        fut_agg_all = (
            df_fut_sub.groupby(["family"] + grp_cols + ["year"])
            .apply(_group_weighted_mean, include_groups=False)
            .reset_index(name="u_frac_group")
        )
        # Same families in every median of the line.
        fut_agg = _fixed_family_forecast(fut_agg_all, grp_cols)
        print(f"  [{label}] "
              f"{_describe_forecast_ensemble(fut_agg_all, fut_agg)}")
        fut_stats = (
            fut_agg.groupby(grp_cols + ["year"])["u_frac_group"]
            .agg(median="median", q25=lambda x: x.quantile(0.25),
                 q75=lambda x: x.quantile(0.75), n_members="count")
            .reset_index()
        )
        fut_stats["source"] = "FUTURE"

        # Trajectory CSV
        traj_all = pd.concat([cur_stats, fut_stats], ignore_index=True)
        traj_csv = out_dir / f"group_trajectories{suffix}.csv"
        traj_all.to_csv(traj_csv, index=False)
        if verbose:
            print(f"  Saved: {traj_csv.name} ({len(traj_all)} rows)")

        # Diagnostic
        diag_rows = []
        for ig in INCOME_ORDER:
            for ug in URBAN_ORDER:
                # obs anchor = product-first BASELINE_YEARS (2018-2020) baseline,
                # as for countries in 01_projection_vs_observation and 01_country_table;
                # projection anchor = single-year 2020. Matches fig02/fig03/fig04/fig05.
                mask_fut = (
                    (fut_stats["income_group"] == ig)
                    & (fut_stats["urban_group"] == ug)
                    & (fut_stats["year"] == OVERLAP_YEAR)
                )
                obs_val = float(obs_baseline.get((ig, ug), np.nan))
                fct_val = float(fut_stats.loc[mask_fut, "median"].iloc[0]) if mask_fut.sum() > 0 else np.nan
                diff_pp = obs_val - fct_val if np.isfinite(obs_val) and np.isfinite(fct_val) else np.nan

                if np.isnan(diff_pp):
                    status = "no_data"
                elif diff_pp > CONVERGED_THR:
                    status = "exceeded"
                elif abs(diff_pp) <= CONVERGED_THR:
                    status = "converged"
                else:
                    status = "divergent"

                obs_trend_data = cur_stats[
                    (cur_stats["income_group"] == ig)
                    & (cur_stats["urban_group"] == ug)
                    & (cur_stats["year"] >= OBS_TREND_START)
                    & (cur_stats["year"] <= OBS_TREND_END)
                ].sort_values("year")
                fct_trend_data = fut_stats[
                    (fut_stats["income_group"] == ig)
                    & (fut_stats["urban_group"] == ug)
                    & (fut_stats["year"] >= FORECAST_TREND_START)
                    & (fut_stats["year"] <= FORECAST_TREND_END)
                ].sort_values("year")

                # Descriptive group trends: Theil-Sen on the per-year group
                # median series. The projection series has a fixed family set
                # (_fixed_family_forecast), so its trend is not a composition
                # artefact; 01_projection_vs_observation uses per-product projected slopes for GR.
                obs_trend = _theil_sen_slope(
                    obs_trend_data["year"].values, obs_trend_data["median"].values,
                ) if len(obs_trend_data) >= 3 else np.nan
                fct_trend = _theil_sen_slope(
                    fct_trend_data["year"].values, fct_trend_data["median"].values,
                ) if len(fct_trend_data) >= 3 else np.nan

                # Overlap-period slopes (same window for both sides).
                # The projection line starts at 2020, so the projected slope over
                # 2010-2020 is undefined (empty column).
                obs_ov_data = cur_stats[
                    (cur_stats["income_group"] == ig)
                    & (cur_stats["urban_group"] == ug)
                    & (cur_stats["year"] >= OVERLAP_TREND_START)
                    & (cur_stats["year"] <= OVERLAP_TREND_END)
                ].sort_values("year")
                fct_ov_data = fut_stats[
                    (fut_stats["income_group"] == ig)
                    & (fut_stats["urban_group"] == ug)
                    & (fut_stats["year"] >= OVERLAP_TREND_START)
                    & (fut_stats["year"] <= OVERLAP_TREND_END)
                ].sort_values("year")
                obs_ov_trend = _theil_sen_slope(
                    obs_ov_data["year"].values, obs_ov_data["median"].values,
                ) if len(obs_ov_data) >= 3 else np.nan
                fct_ov_trend = _theil_sen_slope(
                    fct_ov_data["year"].values, fct_ov_data["median"].values,
                ) if len(fct_ov_data) >= 3 else np.nan

                n_countries = int(
                    df_grp[(df_grp["income_group"] == ig) & (df_grp["urban_group"] == ug)].shape[0]
                )
                diag_rows.append({
                    "income_group": ig, "urban_group": ug,
                    "n_countries": n_countries,
                    # obs_2020_pct holds the product-first BASELINE_YEARS (2018-2020) baseline.
                    "obs_2020_pct": round(obs_val, 3) if np.isfinite(obs_val) else None,
                    "forecast_2020_pct": round(fct_val, 3) if np.isfinite(fct_val) else None,
                    "overshoot_pp": round(diff_pp, 3) if np.isfinite(diff_pp) else None,
                    "obs_trend_pp_yr": round(obs_trend, 5) if np.isfinite(obs_trend) else None,
                    "forecast_trend_pp_yr": round(fct_trend, 5) if np.isfinite(fct_trend) else None,
                    "obs_overlap_trend_pp_yr": round(obs_ov_trend, 5) if np.isfinite(obs_ov_trend) else None,
                    "fct_overlap_trend_pp_yr": round(fct_ov_trend, 5) if np.isfinite(fct_ov_trend) else None,
                    "convergence_status": status,
                })
                if verbose:
                    label = f"  {ig:25s} x {ug:18s} (n={n_countries:3d})"
                    if status == "no_data":
                        label += "  NO DATA"
                    else:
                        label += f"  {status:10s} obs={obs_val:.1f}% fct={fct_val:.1f}% ({diff_pp:+.1f}pp)"
                    print(label)

        df_diag = pd.DataFrame(diag_rows)
        diag_csv = out_dir / f"group_summary{suffix}.csv"
        df_diag.to_csv(diag_csv, index=False)
        if verbose:
            print(f"  Saved: {diag_csv.name} ({len(df_diag)} rows)")
        return df_diag

    # All outputs get `output_extra_suffix` so vintage variants (e.g., grouping2021) don't collide.
    xsfx = output_extra_suffix

    # Outputs that figures read: the SSP2 line (Fig 1; SI 4 under the 2021
    # grouping), the SSP3 line (SI 7) and the continuous-only SSP2 line (SI 8).
    # BINARY_FAMILIES resolve to {0,1} per pixel after decode_future; only GAO/HE/HUANG are continuous at 1 km.
    # The continuous line uses GAO and HE only (HUANG has no 2020 value); with two members q25/q75 interpolate between them, not an IQR.
    BINARY_FAMILIES = {"CHEN", "LI", "HOU", "ZHANG"}
    outputs = [("SSP2", False, xsfx)]
    if grouping_vintage == 2024:
        outputs += [("SSP3", False, f"_ssp3{xsfx}"),
                    ("SSP2", True, f"_continuous{xsfx}")]
    for ssp, continuous_only, suffix in outputs:
        sub = df_fut[df_fut["ssp"] == ssp]
        if continuous_only:
            sub = sub[~sub["family"].isin(BINARY_FAMILIES)]
        label = f"{ssp}, continuous-only" if continuous_only else ssp
        print(f"\n--- {label} ({len(sub):,} rows, "
              f"{sub['family'].nunique()} families) ---")
        if sub.empty:
            if suffix == xsfx:
                raise ValueError(f"no {ssp} projections in the projected urban land table")
            print("  No rows; skipped.")
            continue
        _aggregate_future(sub, suffix, label)

    # Summary
    print("\nDone.", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--grouping-vintage", type=int, default=None, choices=(2024, 2021),
        help="Income/urban classification vintage (2024 main, 2021 sensitivity); "
             "default: both, one after the other",
    )
    ap.add_argument(
        "--country-option", type=str, default=None, choices=("A", "B", "C", "D"),
        help=(
            "Country universe: B = main set (N=177, no suffix), "
            "A = N=196 ED variant, C/D = additional sensitivity. None falls "
            "back to module global COUNTRY_OPTION."
        ),
    )
    args = ap.parse_args()
    vintages = GROUPING_VINTAGES if args.grouping_vintage is None else (args.grouping_vintage,)
    for vintage in vintages:
        main(grouping_vintage=vintage, country_option=args.country_option)
