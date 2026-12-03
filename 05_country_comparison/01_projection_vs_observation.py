"""
01_projection_vs_observation — projection vs observation at ADM0, ADM1 and ADM2.

Urban land fraction is aggregated to each administrative unit first; the
baseline ratio u_norm, the bias and the growth-rate ratio GR are then computed
on the aggregated values. Observed slope: Theil-Sen over 2010-2020 per product
(at least three years), then the median across products. Projected slope:
Theil-Sen over 2020-2050 per product with at least three years in that window
(the five families with a 2020 baseline: CHEN, GAO, HE, HOU and LI; ZHANG and
HUANG have fewer), the median within each SSP, then the median across SSP1-SSP5.

Outputs (OUT_ROOT/05_country_comparison/):
    adm{0,1,2}_projection_vs_observation.csv             all seven families (main)
    adm{0,1,2}_projection_vs_observation_continuous.csv  continuous families only

ADM1/ADM2 rows carry the unit's country code (wb_a3, the code space of the
trajectory tables) next to unit_id, so consumers do not read the country from
the unit-code prefix (Taiwan units sit in CHN, Aland in FIN, the French overseas
departments in FRA, Gibraltar in GBR). Without ADM1/ADM2 urban land series (the
deposited bundle ships ADM0 only) those levels are skipped and the deposited
adm1/adm2 tables stay as they are.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from urban_land_projections.pipeline_config import DATA_ROOT, OUT_ROOT, check_one_rcp_products

# ── Paths ────────────────────────────────────────────────────────────
# Module-level so tests and 14_methods_ssp_aggregation can point them elsewhere.
OUT_DIR = str(OUT_ROOT)
TRAJ_DIR = str(OUT_ROOT / "03_country_series")

# Observed baseline years from pipeline_config (2018-2020), aligned with the
# projection anchor year.
from urban_land_projections.pipeline_config import BASELINE_YEARS
TOLERANCES = [0.02, 0.05, 0.10, 0.20, 0.30, 0.50]

# Slope configuration: most recent decade, robust regression.
OBS_SLOPE_WINDOW_MAIN = (2010, 2020)
OBS_SLOPE_METHOD_MAIN = "theil_sen"
FUT_SLOPE_WINDOW = (2020, 2050)
MIN_SLOPE_POINTS = 3
# The FUTURE table must be the one-RCP ensemble (7 families x 5 SSPs);
# 14_methods_ssp_aggregation sets False for its sensitivity rules only.
REQUIRE_ONE_RCP = True

ADM_LEVELS = ("ADM0", "ADM1", "ADM2")
# Written per run: (output suffix, continuous families only)
VARIANTS = (("", False), ("_continuous", True))


def requested_levels(levels, selection: str | None) -> list[str]:
    """`levels` restricted to the comma-separated ADM_LEVELS selection.

    Case and spaces are ignored; an unknown level stops the run instead of
    silently dropping a level. Skipped levels are printed. An
    empty or unset selection keeps all `levels`.
    """
    if not selection or not selection.strip():
        return list(levels)
    wanted = [t.strip().upper() for t in selection.split(",") if t.strip()]
    unknown = sorted(set(wanted) - set(ADM_LEVELS))
    if unknown:
        raise ValueError(f"ADM_LEVELS={selection!r}: unknown level(s) {unknown}; "
                         f"allowed: {', '.join(ADM_LEVELS)}")
    kept = [lv for lv in levels if lv in wanted]
    skipped = [lv for lv in levels if lv not in wanted]
    if skipped:
        print(f"  [ADM_LEVELS={selection!r}] skipping {', '.join(skipped)}")
    return kept


def _fit_slope(x: np.ndarray, y: np.ndarray, method: str) -> float:
    """Fit a 1-D slope. `method` ∈ {"ols", "theil_sen"}."""
    if method == "theil_sen":
        # theilslopes → (medslope, medintercept, lo_slope, up_slope)
        return theilslopes(y, x)[0]
    # Fallback: ordinary least squares
    return np.polyfit(x, y, 1)[0]


# ── Projection vs observation per administrative unit ───────────────

def _with_country_code(merged: pd.DataFrame, current: pd.DataFrame,
                       unit_col: str, level: str) -> pd.DataFrame:
    """Insert each unit's wb_a3 (from the CURRENT table) after unit_col.

    The unit-code prefix is not the country: Taiwan units sit in CHN, Aland in
    FIN, the French overseas departments in FRA. A unit with two codes stops
    the run.
    """
    codes = current[[unit_col, "wb_a3"]].drop_duplicates()
    multi = codes.loc[codes[unit_col].duplicated(keep=False), unit_col].unique()
    if len(multi):
        raise ValueError(f"{level}: units with more than one wb_a3 in the CURRENT "
                         f"table: {sorted(multi)[:10]}")
    out = merged.merge(codes, on=unit_col, how="left", validate="one_to_one")
    cols = [unit_col, "wb_a3"] + [c for c in out.columns if c not in (unit_col, "wb_a3")]
    return out[cols]


def compare_level(
    level: str = "ADM0",
    obs_window: tuple[int, int] = OBS_SLOPE_WINDOW_MAIN,
    obs_method: str = OBS_SLOPE_METHOD_MAIN,
    fut_window: tuple[int, int] = FUT_SLOPE_WINDOW,
    fut_method: str = OBS_SLOPE_METHOD_MAIN,
    continuous_only: bool = False,
):
    """Aggregate urban land fraction to ADM level, then compute anchor/slope metrics.

    Parameters
    ----------
    level           : "ADM0" | "ADM1" | "ADM2"
    obs_window      : (start_year, end_year) inclusive for obs slope
    obs_method      : "theil_sen" | "ols"
    fut_window      : (start_year, end_year) inclusive for projected slope
    fut_method      : "theil_sen" | "ols"
    continuous_only : if True, drop binary-at-1km families (CHEN, LI, HOU, ZHANG);
                      keeps {GAO, HE, HUANG} for the continuous-only SI figures.

    The projection side is the SSP median: per SSP, the median across the
    seven families' one-RCP realizations (pipeline_config.SCENARIO_RCP), then
    the median across SSP1–SSP5.
    """
    subdir = os.path.join(TRAJ_DIR, level)
    if not os.path.isdir(subdir):
        raise FileNotFoundError(f"{level} urban land series not found: {subdir}")

    # Load current (observed) trajectories
    current_files = [f for f in os.listdir(subdir) if f == "urban_land_observed.csv"]
    if not current_files:
        print(f"[WARN] No urban_land_observed.csv in {subdir}")
        return None

    current = pd.read_csv(os.path.join(subdir, current_files[0]))

    # Restrict observations to the canonical 6-product subset so all
    # adm0_projection_vs_observation.csv outputs (and every downstream figure that
    # reads them: fig02, fig03, fig04 and their ED/SI variants) share the same
    # observation basis.
    try:
        from urban_land_projections.pipeline_config import EXCLUDE_CURRENT
        n_before = len(current)
        current = current[~current["product"].isin(EXCLUDE_CURRENT)].copy()
        print(f"  [canonical 6-product] current filtered: "
              f"{n_before:,} -> {len(current):,} rows")
    except ImportError:
        pass

    # Load future (projection) trajectories
    future_files = [f for f in os.listdir(subdir) if f == "urban_land_projected.csv"]
    if not future_files:
        print(f"[WARN] No urban_land_projected.csv in {subdir}")
        return None

    future = pd.read_csv(os.path.join(subdir, future_files[0]))
    if REQUIRE_ONE_RCP:
        check_one_rcp_products(future["product"].unique(), context=f"01_projection_vs_observation {level}")

    # Continuous-only filter (the continuous-only supplementary figures): drop families that are binary
    # at the 1 km pixel level. CHEN (lulc:6), LI (binary01), HOU (lulc:13),
    # and ZHANG (lulc:4) all resolve to {0, 1} per pixel after decode —
    # continuity only emerges from spatial aggregation. Only GAO, HE, and
    # HUANG are continuous at 1 km pixel (real-valued fraction / ISA /
    # probability).
    if continuous_only:
        n_before = len(future)
        mask = ~(
            future["product"].str.startswith("CHEN")
            | future["product"].str.startswith("LI_")
            | (future["product"] == "LI")
            | future["product"].str.startswith("HOU")
            | future["product"].str.startswith("ZHANG")
        )
        future = future[mask].copy()
        print(f"  [continuous_only] dropped {n_before - len(future):,} "
              f"binary rows; {future['product'].str.split('_').str[0].nunique()} "
              f"families remain")

    # Unit ID column, resolved before aggregation so the per-SSP median groups
    # by the right key at ADM1/ADM2.
    unit_col = "wb_a3"
    if "unit_id" in current.columns and level != "ADM0":
        unit_col = "unit_id"

    # SSP median: per-SSP median across the seven families'
    # one-RCP realizations (urban_land_projected.csv keeps one RCP per SSP,
    # pipeline_config.SCENARIO_RCP; seven rows per SSP at 2050; all-RCP rows
    # live in urban_land_projected_all_rcp.csv for the aggregation-rule sensitivity of
    # Supplementary Note 1), then the
    # median across SSPs (avoids privileging any single scenario's
    # position in the SSP range).
    # Per-product rows are kept for the projected slope:
    # slopes are fitted per product and then aggregated, as on the observed
    # side, instead of fitting one slope to per-year medians whose ensemble
    # membership changes by year (2020: 5 families; 2025/35/45: CHEN/HE/HOU;
    # 2030 adds ZHANG; 2050 adds HUANG).
    future_products = future
    n_before = len(future)
    # Per-(unit, ssp, year): median across the one-RCP family realizations
    # (product rows). Carry wb_a3 along for ADM1/ADM2 so downstream
    # merges that also need the country code (country filters,
    # income joins) still work.
    group_cols = [unit_col, "_ssp", "year"]
    carry_cols = []
    if unit_col != "wb_a3" and "wb_a3" in future.columns:
        carry_cols.append("wb_a3")
    future = future.assign(
        _ssp=future["product"].str.extract(r"(SSP[1-5])")[0]
    )
    agg_dict = {"u_mean_area": "median"}
    for c in carry_cols:
        agg_dict[c] = "first"
    future = (future.groupby(group_cols)
                      .agg(agg_dict).reset_index())
    # Replace the 'product' column downstream expects
    future["product"] = future["_ssp"]
    future = future.drop(columns=["_ssp"])
    print(f"  [SSP median] collapsed {n_before:,} -> "
          f"{len(future):,} rows "
          f"(per-SSP medians across one-RCP family realizations; "
          f"downstream takes SSP median)")

    name_col = "country" if "country" in current.columns else "unit_name"

    # ── Observed baseline: per-product mean over BASELINE_YEARS (2018-2020),
    #    then the median across products ──
    obs_bl = current[current["year"].isin(BASELINE_YEARS)].copy()
    if obs_bl.empty:
        print(f"[WARN] No baseline years in {level} CURRENT data")
        return None

    # Per unit × product: mean urban land fraction over baseline years
    obs_per_prod = obs_bl.groupby([unit_col, "product"])["u_mean_area"].mean().reset_index()
    # Median across products per unit
    obs_median = obs_per_prod.groupby(unit_col)["u_mean_area"].median().reset_index()
    obs_median.columns = [unit_col, "obs_baseline"]

    # ── Projection at 2020: median across the five per-SSP medians ──
    fut_2020 = future[future["year"] == 2020].copy()
    if fut_2020.empty:
        # Fallback: earliest projected year up to 2025
        fut_2020 = future[future["year"] <= 2025].copy()
        if not fut_2020.empty:
            fut_2020 = fut_2020.loc[fut_2020.groupby(unit_col)["year"].idxmin()]

    fut_median = fut_2020.groupby(unit_col)["u_mean_area"].median().reset_index()
    fut_median.columns = [unit_col, "fcast_baseline"]

    # ── Merge and compute u_norm ──
    merged = obs_median.merge(fut_median, on=unit_col, how="inner")
    merged = merged[merged["obs_baseline"] > 0.0001].copy()  # exclude truly non-urban

    merged["u_norm"] = merged["fcast_baseline"] / merged["obs_baseline"]
    merged["bias_pp"] = (merged["fcast_baseline"] - merged["obs_baseline"]) * 100
    merged["bias_pct"] = ((merged["fcast_baseline"] - merged["obs_baseline"])
                          / merged["obs_baseline"] * 100)

    # Anchor fail at multiple tolerances
    for tol in TOLERANCES:
        tol_pct = int(tol * 100)
        merged[f"fail_{tol_pct}pct"] = (
            (merged["u_norm"] > 1 + tol) | (merged["u_norm"] < 1 - tol)
        )

    # ── Observed slope per unit ──
    obs_y0, obs_y1 = obs_window
    obs_slope_data = current[
        (current["year"] >= obs_y0) & (current["year"] <= obs_y1)
    ]
    slopes_obs = []
    for unit, grp in obs_slope_data.groupby([unit_col, "product"]):
        g = grp.sort_values("year")
        if len(g) < MIN_SLOPE_POINTS:
            continue
        x = g["year"].values.astype(float)
        y = g["u_mean_area"].values.astype(float)
        if np.std(x) == 0:
            continue
        slope = _fit_slope(x, y, obs_method)
        slopes_obs.append({unit_col: unit[0], "product": unit[1], "slope_obs": slope})

    if slopes_obs:
        s_obs = pd.DataFrame(slopes_obs)
        s_obs_med = s_obs.groupby(unit_col)["slope_obs"].median().reset_index()
    else:
        s_obs_med = pd.DataFrame(columns=[unit_col, "slope_obs"])

    # ── Projected slope per unit ──
    fut_y0, fut_y1 = fut_window
    fut_slope_data = future_products[
        (future_products["year"] >= fut_y0) & (future_products["year"] <= fut_y1)
    ]
    slopes_fut = []
    for unit, grp in fut_slope_data.groupby([unit_col, "product"]):
        g = grp.sort_values("year")
        if len(g) < MIN_SLOPE_POINTS:
            continue
        x = g["year"].values.astype(float)
        y = g["u_mean_area"].values.astype(float)
        if np.std(x) == 0:
            continue
        slope = _fit_slope(x, y, fut_method)
        slopes_fut.append({unit_col: unit[0], "product": unit[1], "slope_fut": slope})

    if slopes_fut:
        s_fut = pd.DataFrame(slopes_fut)
        # median across products within each SSP, then across SSPs
        s_fut["_ssp"] = s_fut["product"].str.extract(r"(SSP[1-5])")[0]
        s_fut_med = (s_fut.groupby([unit_col, "_ssp"])["slope_fut"].median()
                          .groupby(level=0).median()
                          .rename("slope_fut").reset_index())
    else:
        s_fut_med = pd.DataFrame(columns=[unit_col, "slope_fut"])

    # Merge slopes
    if not s_obs_med.empty and not s_fut_med.empty:
        merged = merged.merge(s_obs_med, on=unit_col, how="left")
        merged = merged.merge(s_fut_med, on=unit_col, how="left")
        # GR = slope_fut / slope_obs
        merged["GR"] = np.where(
            (merged["slope_obs"].notna()) & (merged["slope_obs"].abs() > 1e-8),
            merged["slope_fut"] / merged["slope_obs"],
            np.nan,
        )
    else:
        merged["slope_obs"] = np.nan
        merged["slope_fut"] = np.nan
        merged["GR"] = np.nan

    # Add unit names
    if name_col in current.columns:
        names = current.drop_duplicates(subset=unit_col)[[unit_col, name_col]]
        merged = merged.merge(names, on=unit_col, how="left")

    if unit_col != "wb_a3":
        merged = _with_country_code(merged, current, unit_col, level)

    merged["adm_level"] = level
    # Provenance for the slope columns (diagnostic, read by figures if needed)
    merged["obs_slope_window"] = f"{obs_window[0]}-{obs_window[1]}"
    merged["obs_slope_method"] = obs_method
    merged["fut_slope_window"] = f"{fut_window[0]}-{fut_window[1]}"
    merged["fut_slope_method"] = fut_method
    return merged


def main():
    # Check the level selection before any work
    levels = requested_levels(ADM_LEVELS, os.environ.get("ADM_LEVELS"))
    out_dir = os.path.join(OUT_DIR, "05_country_comparison")
    os.makedirs(out_dir, exist_ok=True)

    missing = [lv for lv in levels if not os.path.isdir(os.path.join(TRAJ_DIR, lv))]
    if "ADM0" in missing:
        raise FileNotFoundError(f"ADM0 urban land series not found: "
                                f"{os.path.join(TRAJ_DIR, 'ADM0')}")
    if missing:
        print(f"  {', '.join(missing)} urban land series not found; the deposited "
              f"{', '.join(lv.lower() for lv in missing)}_projection_vs_observation "
              f"tables are used as they are.")
    levels = [lv for lv in levels if lv not in missing]

    for suffix, continuous_only in VARIANTS:
        label = "continuous families only" if continuous_only else "all families"
        print(f"\n>>> {label}  (obs slope {OBS_SLOPE_WINDOW_MAIN[0]}-{OBS_SLOPE_WINDOW_MAIN[1]}, "
              f"{OBS_SLOPE_METHOD_MAIN}; projected slope "
              f"{FUT_SLOPE_WINDOW[0]}-{FUT_SLOPE_WINDOW[1]}, {OBS_SLOPE_METHOD_MAIN}; "
              f"SSP median)")
        for level in levels:
            print(f"\n--- {level} ---")
            mb = compare_level(level, continuous_only=continuous_only)
            if mb is None:
                continue
            out_path = os.path.join(
                out_dir, f"{level.lower()}_projection_vs_observation{suffix}.csv")
            mb.to_csv(out_path, index=False)
            print(f"  Saved {len(mb)} units → {out_path}")

            # Summary
            for tol in TOLERANCES:
                tol_pct = int(tol * 100)
                col = f"fail_{tol_pct}pct"
                n_fail = mb[col].sum()
                print(f"  ±{tol_pct:>2}% tolerance: "
                      f"{n_fail}/{len(mb)} fail "
                      f"({n_fail/len(mb)*100:.1f}%)")

            print(f"  u_norm median: {mb['u_norm'].median():.3f}")


if __name__ == "__main__":
    main()
