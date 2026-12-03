#!/usr/bin/env python
"""
Supplementary Table 2 — Out-of-sample back-test of the Theil-Sen linear
extrapolation that carries the manuscript's 2050 headline numbers.

Fits on an early window, predicts the held-out recent window and checks
whether the linear model is calibrated out-of-sample. If linear
extrapolation over-predicts the held-out years in the low-baseline countries
that dominate the above-range count, the headline count is inflated; if it
under-predicts, the count is conservative.

Observed series (adopted spec, mirrors fig02_ssp_range_position.py):
  canonical 6-product subset (exclude pipeline_config.EXCLUDE_CURRENT),
  per country-year cross-product median of u_mean_area, years <= OBS_END_YEAR.

Designs (all per country; pred(t) = baseline + slope * (t - t0)):
  primary    fit TS 2005-2015, baseline mean(2013-2015), t0=2014, hold 2016-2020
  secondary  fit TS 2010-2015, baseline mean(2013-2015), t0=2014, hold 2016-2020
  horizon10  fit TS 2000-2010, baseline mean(2008-2010), t0=2009, hold 2011-2020
Supplementary Table 2 reports horizon10 with median_series; the other designs
and variants are the additional back-tests (Supplementary Note 4).

Variants of the primary design (composition robustness — WSF_1985_2015 ends
2015, i.e. exits the ensemble exactly at the fit/held-out boundary):
  median_series   TS on the cross-product median series (all designs)
  per_product   adopted-aggregation mirror: per-product TS slopes -> median;
           per-product baseline means -> median (as in fig02/01_projection_vs_observation);
           compared against the cross-product median series
  matched  per-product self-comparison: each product fit, predicted and
           scored against itself; per country-year median of product errors
           (fully composition-proof)

Outputs (<OUT_ROOT>/08_tables/):
  table_st02_backtest_country.csv   one row per country x design-variant
  table_st02_backtest_strata.csv    stratified calibration metrics
  table_st02_flip_test.csv          above-range count under debiasing, per
                            design-variant (flip_test)

OUT_ROOT defaults to the repo-local data/derived/ (pipeline_config.OUT_ROOT);
override with PROJ_OUT_ROOT.

Usage:
  PYTHONPATH=src python 08_tables/02_st02_backtest.py
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, theilslopes

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
from urban_land_projections import pipeline_config as cfg  # noqa: E402
from urban_land_projections.pipeline_config import (  # noqa: E402
    EXCLUDE_CURRENT, OBS_END_YEAR, OBS_YEARS_TO_TARGET)

RUN_ROOT = Path(cfg.OUT_ROOT)
OUT_DIR = str(RUN_ROOT / "08_tables")

OBS_CSV = os.path.join(
    str(RUN_ROOT), "03_country_series", "ADM0",
    "urban_land_observed.csv")
COUNTRY_TABLE_CSV = os.path.join(
    str(RUN_ROOT), "06_country_table", "country_table.csv")

# Trajectory CSV keys countries in WB-A3; country_table keys 5 of them in
# NE/ISO form (same bridge as fig02_ssp_range_position._STRAT_REMAP).
TRAJ_TO_MASTER = {"ADO": "AND", "DRC": "COD", "ROM": "ROU",
                  "TMP": "TLS", "WBG": "PSE"}

# design -> (fit window incl., baseline years incl., anchor year t0, holdout incl.)
DESIGNS: dict[str, dict] = {
    "primary":   dict(fit=(2005, 2015), bl=(2013, 2015), t0=2014.0,
                      hold=(2016, 2020)),
    "secondary": dict(fit=(2010, 2015), bl=(2013, 2015), t0=2014.0,
                      hold=(2016, 2020)),
    "horizon10": dict(fit=(2000, 2010), bl=(2008, 2010), t0=2009.0,
                      hold=(2011, 2020)),
}
MIN_FIT_POINTS = 3          # same threshold as the adopted per-product slope
ZERO_EPS = 1e-12            # |mean signed error| below this -> "zero" (ties)
PP = 100.0                  # urban land fraction -> percentage points
# Row order of the strata and flip-test tables: design name, then this variant order.
VARIANT_ORDER = ("median_series", "per_product", "matched")


def _ts_slope(years: np.ndarray, vals: np.ndarray) -> float | None:
    """Theil-Sen slope (fraction / yr); None if < MIN_FIT_POINTS points."""
    if len(years) < MIN_FIT_POINTS:
        return None
    return float(theilslopes(vals, years.astype(float))[0])


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% score interval for a binomial share, in percent."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h) * 100, min(1.0, c + h) * 100


def load_observed() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Long per-product frame + cross-product median series (adopted spec).

    Returns (per_product, median_series); both keyed on the country-table wb_a3,
    restricted to canonical 6 products and year <= OBS_END_YEAR.
    """
    cur = pd.read_csv(OBS_CSV, usecols=["product", "wb_a3", "year",
                                        "u_mean_area"])
    cur = cur[(cur["year"] <= OBS_END_YEAR)
              & (~cur["product"].isin(EXCLUDE_CURRENT))].copy()
    cur["wb_a3"] = cur["wb_a3"].map(TRAJ_TO_MASTER).fillna(cur["wb_a3"])
    med = (cur.groupby(["wb_a3", "year"])["u_mean_area"]
              .median().reset_index())
    return cur, med


def load_master() -> pd.DataFrame:
    """country_table rows of the main analysis set, with baseline terciles attached."""
    m = pd.read_csv(COUNTRY_TABLE_CSV)
    m = m[m["in_main_set"]].copy()
    m["baseline_tercile"] = pd.qcut(
        m["obs_baseline"], 3, labels=["low", "middle", "high"])
    keep = ["wb_a3", "country_name", "income_group", "is_africa",
            "beyond_high", "within", "obs_baseline", "baseline_tercile",
            "obs_2050", "ssp_max"]
    return m[keep]


def _series_lookup(g: pd.DataFrame) -> dict[int, float]:
    return dict(zip(g["year"].astype(int), g["u_mean_area"].astype(float)))


def _slope_baseline_median_series(lk: dict[int, float], d: dict
                           ) -> tuple[float, float] | None:
    """TS slope + baseline mean on the cross-product median series."""
    fy = np.array(sorted(y for y in lk if d["fit"][0] <= y <= d["fit"][1]))
    by = [y for y in lk if d["bl"][0] <= y <= d["bl"][1]]
    if len(fy) < MIN_FIT_POINTS or not by:
        return None
    slope = _ts_slope(fy, np.array([lk[y] for y in fy]))
    if slope is None:
        return None
    return slope, float(np.mean([lk[y] for y in by]))


def _slope_baseline_per_product(grp: pd.DataFrame, d: dict
                           ) -> tuple[float, float] | None:
    """Adopted aggregation: per-product TS -> median; per-product baseline
    mean -> median (mirrors fig02_ssp_range_position / 01_projection_vs_observation)."""
    slopes, anchors = [], []
    for _, pg in grp.groupby("product"):
        sw = pg[pg["year"].between(*d["fit"])].sort_values("year")
        s = _ts_slope(sw["year"].values, sw["u_mean_area"].values)
        if s is not None:
            slopes.append(s)
        bl = pg[pg["year"].between(*d["bl"])]["u_mean_area"]
        if len(bl) > 0:
            anchors.append(float(bl.mean()))
    if not slopes or not anchors:
        return None
    return float(np.median(slopes)), float(np.median(anchors))


def _errors_matched(grp: pd.DataFrame, d: dict) -> dict[int, float]:
    """Per-product self-comparison errors, median across products per year.

    Each product is fit (TS on its own fit-window points), anchored at the
    temporal centre of its available baseline years, and scored only against
    its own held-out observations — immune to ensemble-composition shifts.
    """
    per_year: dict[int, list[float]] = {}
    for _, pg in grp.groupby("product"):
        lk = _series_lookup(pg)
        fy = np.array(sorted(y for y in lk
                             if d["fit"][0] <= y <= d["fit"][1]))
        by = [y for y in lk if d["bl"][0] <= y <= d["bl"][1]]
        if len(fy) < MIN_FIT_POINTS or not by:
            continue
        slope = _ts_slope(fy, np.array([lk[y] for y in fy]))
        if slope is None:
            continue
        baseline = float(np.mean([lk[y] for y in by]))
        t0 = float(np.mean(by))
        for t in range(d["hold"][0], d["hold"][1] + 1):
            if t in lk:
                pred = baseline + slope * (t - t0)
                per_year.setdefault(t, []).append(pred - lk[t])
    return {t: float(np.median(v)) for t, v in per_year.items()}


def _country_row(errs: dict[int, float], final_year: int,
                 slope: float | None, baseline: float | None,
                 obs_final: float | None) -> dict | None:
    """Country-level calibration metrics from per-year signed errors."""
    if not errs or final_year not in errs:
        return None
    e = np.array([errs[t] for t in sorted(errs)])
    mean_signed = float(e.mean())
    if mean_signed > ZERO_EPS:
        direction = "over"
    elif mean_signed < -ZERO_EPS:
        direction = "under"
    else:
        direction = "zero"
    row = dict(
        n_holdout=len(e),
        err_final_pp=errs[final_year] * PP,
        mae_pp=float(np.abs(e).mean()) * PP,
        mean_signed_pp=mean_signed * PP,
        direction=direction,
    )
    row["slope_pp_yr"] = slope * PP if slope is not None else np.nan
    row["baseline_pp"] = baseline * PP if baseline is not None else np.nan
    row["obs_final_pp"] = obs_final * PP if obs_final is not None else np.nan
    if obs_final is not None and obs_final > 0:
        row["rel_err_final_pct"] = errs[final_year] / obs_final * 100
    else:
        row["rel_err_final_pct"] = np.nan
    return row


def backtest_country(med_lk: dict[int, float], grp: pd.DataFrame,
                     design: str, variant: str) -> dict | None:
    """Run one design-variant for one country. Errors = pred - obs."""
    d = DESIGNS[design]
    final_year = d["hold"][1]
    obs_final = med_lk.get(final_year)
    if variant == "matched":
        errs = _errors_matched(grp, d)
        return _country_row(errs, final_year, None, None, obs_final)
    sb = (_slope_baseline_median_series(med_lk, d) if variant == "median_series"
          else _slope_baseline_per_product(grp, d))
    if sb is None:
        return None
    slope, baseline = sb
    errs = {t: baseline + slope * (t - d["t0"]) - med_lk[t]
            for t in range(d["hold"][0], d["hold"][1] + 1) if t in med_lk}
    return _country_row(errs, final_year, slope, baseline, obs_final)


def run_backtests(per_product: pd.DataFrame, med: pd.DataFrame,
                  master: pd.DataFrame) -> pd.DataFrame:
    """All design-variants x main-set countries -> tidy country frame."""
    runs = [("primary", "median_series"), ("secondary", "median_series"),
            ("horizon10", "median_series"), ("primary", "per_product"),
            ("primary", "matched")]
    main_set = set(master["wb_a3"])
    med_by_c = {c: _series_lookup(g) for c, g in med.groupby("wb_a3")
                if c in main_set}
    grp_by_c = {c: g for c, g in per_product.groupby("wb_a3") if c in main_set}
    rows = []
    for design, variant in runs:
        n_skip = 0
        for c in sorted(main_set):
            r = backtest_country(med_by_c.get(c, {}),
                                 grp_by_c.get(c, per_product.iloc[0:0]),
                                 design, variant)
            if r is None:
                n_skip += 1
                continue
            rows.append({"design": design, "variant": variant,
                         "wb_a3": c, **r})
        print(f"  [{design}/{variant}] countries scored: "
              f"{len(main_set) - n_skip}/{len(main_set)} (skipped {n_skip})")
    out = pd.DataFrame(rows).merge(master, on="wb_a3", how="left")
    return out


def _stratum_stats(sub: pd.DataFrame) -> dict:
    """Calibration stats for one stratum (sign test drops exact zeros)."""
    n = len(sub)
    n_over = int((sub["direction"] == "over").sum())
    n_under = int((sub["direction"] == "under").sum())
    n_zero = int((sub["direction"] == "zero").sum())
    n_eff = n_over + n_under
    share = n_over / n_eff * 100 if n_eff else float("nan")
    lo, hi = _wilson(n_over, n_eff)
    p = binomtest(n_over, n_eff, 0.5).pvalue if n_eff else float("nan")
    return dict(
        n=n, n_over=n_over, n_under=n_under, n_zero=n_zero,
        share_over_pct=share, wilson_lo=lo, wilson_hi=hi, binom_p=p,
        med_err_final_pp=float(sub["err_final_pp"].median()),
        med_mae_pp=float(sub["mae_pp"].median()),
        med_mean_signed_pp=float(sub["mean_signed_pp"].median()),
        med_rel_err_final_pct=float(sub["rel_err_final_pct"].median()),
    )


def _design_variant_groups(country: pd.DataFrame):
    """(design, variant) groups in table row order (design name, then VARIANT_ORDER)."""
    groups = country.groupby(["design", "variant"])
    return sorted(groups, key=lambda kv: (kv[0][0], VARIANT_ORDER.index(kv[0][1])))


def build_strata(country: pd.DataFrame) -> pd.DataFrame:
    """Stratified table: overall / income / baseline tercile / Africa /
    above-range / above-range x tercile, per design-variant."""
    rows = []
    for (design, variant), g in _design_variant_groups(country):
        strata: list[tuple[str, str, pd.DataFrame]] = [
            ("overall", "all", g)]
        for inc in ["Low_income", "LowerMiddle_income",
                    "UpperMiddle_income", "High_income"]:
            strata.append(("income", inc, g[g["income_group"] == inc]))
        for ter in ["low", "middle", "high"]:
            strata.append(("baseline_tercile", ter,
                           g[g["baseline_tercile"] == ter]))
        strata.append(("africa", "Africa", g[g["is_africa"] == True]))  # noqa: E712
        ar = g[g["beyond_high"] == True]  # noqa: E712
        strata.append(("above_range", "above_range_all", ar))
        for ter in ["low", "middle", "high"]:
            strata.append(("above_range_x_tercile", ter,
                           ar[ar["baseline_tercile"] == ter]))
        for dim, name, sub in strata:
            if len(sub) == 0:
                continue
            rows.append({"design": design, "variant": variant,
                         "stratum_dim": dim, "stratum": name,
                         **_stratum_stats(sub)})
    return pd.DataFrame(rows)


def composition_diagnostics(per_product: pd.DataFrame,
                            keys: set[str]) -> None:
    """Quantify the WSF-2015-exit / GHSL-epoch composition effects that
    contaminate the cross-product-median (median_series) back-test boundary."""
    per_product = per_product[per_product["wb_a3"].isin(keys)]
    y15 = per_product[per_product["year"] == 2015].pivot(
        index="wb_a3", columns="product", values="u_mean_area")
    # Annual products only: GISD30 holds its epoch years (2015, 2020;
    # CURRENT_PRODUCT_OBSERVED_YEARS), so with it the 2015->2016 median would
    # change membership, the composition effect this diagnostic isolates.
    annual = ["C3S", "GISA", "GLCFCS"]
    med_annual = y15[annual].median(axis=1)
    print("\n  ── Composition diagnostics (2015, vs median of C3S, GISA, "
          "GLCFCS) ──")
    for p in ["WSF_1985_2015", "GHSL"]:
        off = (y15[p] - med_annual) * PP
        print(f"    {p:>14}: median offset {off.median():+.4f} pp | "
              f"share above: {(off > 0).mean() * 100:.0f}%")
    med6 = (per_product.groupby(["wb_a3", "year"])["u_mean_area"]
            .median().unstack())
    ann = (per_product[per_product["product"].isin(annual)]
           .groupby(["wb_a3", "year"])["u_mean_area"].median().unstack())
    print(f"    2015->2016 median step: full ensemble "
          f"{((med6[2016] - med6[2015]) * PP).median():+.4f} pp | "
          f"C3S/GISA/GLCFCS only {((ann[2016] - ann[2015]) * PP).median():+.4f} pp")


def flip_test(country: pd.DataFrame) -> pd.DataFrame:
    """Stress the above-range headline count against back-test error.

    Per-country signed error at the final held-out year is scaled to the
    31-yr deployment horizon of obs_2050 (x OBS_YEARS_TO_TARGET/(t_final -
    t0): the 2018-2020 anchor is centred on 2019; conservative — level
    steps such as ensemble-composition artifacts do not actually compound)
    and subtracted from obs_2050. `flips_systematic` debiases all countries
    by the cohort median scaled error (the systematic component);
    `flips_percountry` debiases each by its own error (noise-inclusive —
    `gains_within` counts the symmetric inward flips among within-range
    countries under the same exercise).
    """
    rows = []
    for (design, variant), g in _design_variant_groups(country):
        d = DESIGNS[design]
        scale = OBS_YEARS_TO_TARGET / (d["hold"][1] - d["t0"])
        ar = g[g["beyond_high"] == True].copy()   # noqa: E712
        wi = g[g["within"] == True].copy()        # noqa: E712
        med_bias = float(ar["err_final_pp"].median()) * scale
        deb_sys = ar["obs_2050"] * PP - med_bias
        deb_pc = ar["obs_2050"] * PP - ar["err_final_pp"] * scale
        gains = wi["obs_2050"] * PP - wi["err_final_pp"] * scale
        rows.append(dict(
            design=design, variant=variant, scale=scale,
            n_above=len(ar),
            med_margin_pp=float(((ar["obs_2050"] - ar["ssp_max"]) * PP)
                                .median()),
            med_bias_horizon_pp=med_bias,     # scaled to OBS_YEARS_TO_TARGET
            flips_systematic=int((deb_sys <= ar["ssp_max"] * PP).sum()),
            flips_percountry=int((deb_pc <= ar["ssp_max"] * PP).sum()),
            n_within=len(wi),
            gains_within=int((gains > wi["ssp_max"] * PP).sum()),
        ))
    return pd.DataFrame(rows)


def main() -> None:
    print("=" * 72)
    print("Out-of-sample back-test of the Theil-Sen linear extrapolation")
    print("=" * 72)
    print(f"  OBS long CSV : {OBS_CSV}")
    print(f"  Country table: {COUNTRY_TABLE_CSV}")
    per_product, med = load_observed()
    master = load_master()
    print(f"  Canonical products: {sorted(per_product['product'].unique())}")
    print(f"  Main-set countries : {len(master)} "
          f"(above-range {int(master['beyond_high'].sum())}, "
          f"Africa {int(master['is_africa'].sum())})")
    tb = master.groupby("baseline_tercile", observed=True)["obs_baseline"]
    print("  Baseline terciles (% urban):",
          {k: f"{v.min()*100:.2f}-{v.max()*100:.2f} (n={len(v)})"
           for k, v in tb})

    country = run_backtests(per_product, med, master)
    strata = build_strata(country)

    os.makedirs(OUT_DIR, exist_ok=True)
    c_path = os.path.join(OUT_DIR, "table_st02_backtest_country.csv")
    s_path = os.path.join(OUT_DIR, "table_st02_backtest_strata.csv")
    country.to_csv(c_path, index=False, float_format="%.6g")
    strata.to_csv(s_path, index=False, float_format="%.6g")
    print(f"  Saved: {c_path}\n  Saved: {s_path}")

    print("\n  ── Headline (share of countries over-predicted, pred > obs) ──")
    cols = ["design", "variant", "stratum", "n", "share_over_pct",
            "wilson_lo", "wilson_hi", "binom_p", "med_err_final_pp",
            "med_mae_pp"]
    hd = strata[strata["stratum_dim"].isin(["overall", "above_range"])]
    with pd.option_context("display.width", 200):
        print(hd[cols].to_string(index=False,
                                 float_format=lambda x: f"{x:.3g}"))
    print("\n  ── Primary design, all strata ──")
    pr = strata[(strata["design"] == "primary")
                & (strata["variant"] == "median_series")]
    with pd.option_context("display.width", 200):
        print(pr[["stratum_dim", "stratum", "n", "share_over_pct",
                  "wilson_lo", "wilson_hi", "med_err_final_pp", "med_mae_pp",
                  "med_mean_signed_pp"]]
              .to_string(index=False, float_format=lambda x: f"{x:.3g}"))

    composition_diagnostics(per_product, set(master["wb_a3"]))
    print(f"\n  ── Flip test: above-range headline "
          f"({int(master['beyond_high'].sum())}) under "
          f"{OBS_YEARS_TO_TARGET:.0f}-yr-scaled debiasing ──")
    ft = flip_test(country)
    with pd.option_context("display.width", 200):
        print(ft.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    f_path = os.path.join(OUT_DIR, "table_st02_flip_test.csv")
    ft.to_csv(f_path, index=False, float_format="%.6g")
    print(f"  Saved: {f_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
