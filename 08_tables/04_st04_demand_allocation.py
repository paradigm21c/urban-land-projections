#!/usr/bin/env python3
"""Supplementary Table 4 — Demand-side components of the 2050 projection-observation gap.

Per projection family and SSP, compares projected with observation-based urban
land (2050 total, baseline and growth ratios) and splits each country's gap
into a global-amount (demand) term and a national-allocation term:
  (i)  demand: the projected global urban land budget is smaller than the
       observation-based one;
  (ii) allocation: the budget is distributed away from fast-urbanizing
       countries.

Exact per-country decomposition (extent space, km2), per family f x SSP s:
    F_c - O_c = (s_cF - s_cO) * F_g  +  s_cO * (F_g - O_g)
                `-- term1 allocation --'  `-- term2 demand --'
with F_g = sum_c F_c, O_g = sum_c O_c over the main analysis set (N=177),
s_cF = F_c/F_g, s_cO = O_c/O_g.

Adopted spec (mirrors 07_figures/fig02_ssp_range_position.py):
  * OBS = canonical-6 product subset, year <= OBS_END_YEAR.
  * Per-product aggregation: per-product Theil-Sen slope over
    OBS_SLOPE_WINDOW_MAIN then cross-product median; per-product mean over
    BASELINE_YEARS then cross-product median; 2050 = baseline + slope*31
    (OBS_YEARS_TO_TARGET: the 2018-2020 anchor is centred on 2019).
  * Above-range = obs_2050 > max over SSPs of the per-SSP cross-product
    median projection at 2050 (urban_land_projected.csv holds one RCP per SSP, so one
    product per family).
  * Country universe = main analysis set (country_table.in_main_set, N=177).

Validation gate: the fraction-space status counts recomputed from the raw
trajectory CSVs must reproduce pipeline_config.HEADLINE_GATE (above / within /
below on N=177) before the decomposition runs.

Baseline year y0 of the baseline and growth variants: the projection base
year (FCAST_BASE_YEAR, 2020) for every family that reports it (HOU's 2015
layer is not used). The baseline variant compares the family's y0 extent
with the observed level in y0 (the 2019-centred 2018-2020 baseline plus
(y0 - 2019) years of observed slope, observed_at_forecast_base for 2020);
the growth variant compares the family's y0-2050 growth with the
observed 2010-2020 slope.
  * ZHANG has no 2020 layer, so its y0 is 2030: its baseline variant
    compares its 2030 extent with the observed level in 2030 (the baseline
    advanced 11 years, 2019 to 2030, along the observed slope), and its
    growth variant uses its 2030-2050 growth.
  * HUANG has a 2050 layer only (no y0): it enters every 2050-level
    decomposition and the budget ratio, not the baseline or growth variants.

Outputs (<OUT_ROOT>/08_tables/):
  table_st04_family_global_budget.csv   — per family x SSP global budget
  table_st04_family_budget.csv — per family, median across SSPs (ST4)
  table_st04_counterfactual_counts.csv  — range counts for raw, total-matched and
                                          allocation-corrected projections
  table_st04_country_attribution.csv    — per country x family (+POOLED)
  table_st04_notes.md       — gate, decomposition summary, headline numbers

OUT_ROOT defaults to the repo-local data/derived/ (pipeline_config.OUT_ROOT);
override with PROJ_OUT_ROOT.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, theilslopes, wilcoxon

# ── Project package on the path ──────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
from urban_land_projections import pipeline_config as cfg  # noqa: E402
from urban_land_projections.pipeline_config import (  # noqa: E402
    BASELINE_YEARS,
    CALIB_LEAD_YEARS,
    EXCLUDE_CURRENT,
    FCAST_BASE_YEAR,
    HEADLINE_GATE,
    MODEL_FAMILIES,
    OBS_END_YEAR,
    OBS_SLOPE_WINDOW_MAIN,
    OBS_YEARS_TO_TARGET,
    check_obs_2050_horizon,
    observed_at_forecast_base,
)

# The isotonic scheme is ED 4's fit_isotonic (urban_land_projections.calibration; slope-1
# shift outside the fit support).
from urban_land_projections.calibration import fit_isotonic  # noqa: E402

OUT_ROOT = Path(cfg.OUT_ROOT)
TRAJ_DIR = OUT_ROOT / "03_country_series" / "ADM0"
COUNTRY_TABLE_CSV = OUT_ROOT / "06_country_table/country_table.csv"
# Optional cross-check against the ST3 roster (the output of
# 03_st03_calibration_survivors.py); the country set is recomputed here from the
# country table (irreducible_core()), and the CSV is only compared when present.
ROSTER_CSV = (Path(cfg.OUT_ROOT) / "08_tables"
              / "table_st03_calibration_survivors.csv")

OUT_DIR = OUT_ROOT / "08_tables"

# Master keys a handful of countries in NE/ISO form; trajectories use WB-A3.
REMAP_M2T = {"AND": "ADO", "COD": "DRC", "ROU": "ROM",
             "TLS": "TMP", "PSE": "WBG"}
SSP_COLS = ["SSP1", "SSP2", "SSP3", "SSP4", "SSP5"]

# Validation gate (pipeline_config.HEADLINE_GATE): above / within / below.
GATE_N = HEADLINE_GATE["n"]
GATE_EXPECT = (HEADLINE_GATE["above"], HEADLINE_GATE["within"],
               HEADLINE_GATE["below"])
_NUM_WORDS = ("zero", "one", "two", "three", "four", "five", "six",
              "seven", "eight", "nine", "ten")


def _num_word(k: int) -> str:
    """Spell a small count as a word for the summary prose (digits if > 10)."""
    return _NUM_WORDS[k] if 0 <= k < len(_NUM_WORDS) else str(k)


# ── Observed trajectory (per-product first, then median) ─────────────
def obs_b_style(cur: pd.DataFrame, value_col: str, clip0: bool) -> pd.DataFrame:
    """Per-country per-product-first baseline + Theil-Sen slope + 2050 extrapolation.

    Mirrors fig02_ssp_range_position.py: per-product TS slope over
    OBS_SLOPE_WINDOW_MAIN -> cross-product median; per-product mean over
    BASELINE_YEARS -> cross-product median; 2050 = baseline + slope *
    OBS_YEARS_TO_TARGET (31 years after the 2019-centred anchor).
    """
    rows = []
    for wb, grp in cur.groupby("wb_a3"):
        slopes, anchors = [], []
        for _, pg in grp.groupby("product"):
            sw = pg[pg["year"].between(*OBS_SLOPE_WINDOW_MAIN)].sort_values("year")
            if len(sw) >= 3:
                slopes.append(float(theilslopes(
                    sw[value_col].values, sw["year"].values.astype(float))[0]))
            bl = pg[pg["year"].isin(BASELINE_YEARS)][value_col]
            if len(bl) > 0:
                anchors.append(float(bl.mean()))
        if not slopes or not anchors:
            continue
        baseline = float(np.median(anchors))
        slope = float(np.median(slopes))
        y2050 = baseline + slope * OBS_YEARS_TO_TARGET
        if clip0:
            y2050 = max(0.0, y2050)
        rows.append({"wb_a3": wb, "baseline": baseline,
                     "slope": slope, "y2050": y2050})
    return pd.DataFrame(rows)


def status_from_ranges(obs: pd.Series, smin: pd.Series, smax: pd.Series) -> pd.Series:
    return pd.Series(np.where(obs > smax, "above",
                              np.where(obs < smin, "below", "within")),
                     index=obs.index)


# ── Validation gate (fraction space, adopted spec) ───────────────────
def run_gate(cur: pd.DataFrame, fut: pd.DataFrame) -> pd.DataFrame:
    obs = obs_b_style(cur, "u_mean_area", clip0=False).rename(
        columns={"y2050": "obs_2050_frac"})
    fct = (fut[fut.year == 2050]
           .groupby(["wb_a3", "ssp"])["u_mean_area"].median()
           .reset_index()
           .pivot(index="wb_a3", columns="ssp", values="u_mean_area"))
    merged = obs.merge(fct, on="wb_a3", how="inner")
    merged["ssp_min"] = merged[SSP_COLS].min(axis=1)
    merged["ssp_max"] = merged[SSP_COLS].max(axis=1)
    merged["status"] = status_from_ranges(
        merged["obs_2050_frac"], merged["ssp_min"], merged["ssp_max"])
    n = (int((merged.status == "above").sum()),
         int((merged.status == "within").sum()),
         int((merged.status == "below").sum()))
    print(f"  [GATE] fraction-space status (N={len(merged)}): "
          f"above {n[0]} / within {n[1]} / below {n[2]}")
    if len(merged) != GATE_N or n != GATE_EXPECT:
        sys.exit(f"VALIDATION GATE FAILED: expected N={GATE_N} + "
                 f"{GATE_EXPECT}, got N={len(merged)} + {n}. STOP.")
    print(f"  [GATE] PASSED — matches {'/'.join(map(str, GATE_EXPECT))} "
          f"(N={GATE_N}).")
    return merged[["wb_a3", "obs_2050_frac", "status"]]


# ── Countries above the SSP range under all three calibration schemes ──
# (Supplementary Table 3 logic on the country table)
def irreducible_core(master_b: pd.DataFrame) -> set[str]:
    """Countries above the SSP range under all three calibration schemes.

    As in ED 4 and ST3, every scheme maps forecast_2020 to the observed level
    in 2020 (observed_at_forecast_base: the 2019-centred anchor plus one year
    of slope_obs), so the calibrated SSP endpoints and obs_2050 are both 2050
    values. Stops unless the country table carries the 31-year obs_2050.
    """
    check_obs_2050_horizon(master_b)
    f = master_b["fcast_baseline"].values
    o = observed_at_forecast_base(master_b)
    A = np.column_stack([np.ones_like(f), f])
    coef, *_ = np.linalg.lstsq(A, o, rcond=None)
    cal = {}
    cal["global"] = coef[0] + coef[1] * master_b[SSP_COLS].values
    inc = np.full_like(master_b[SSP_COLS].values, np.nan, dtype=float)
    for ig in master_b["income_group"].dropna().unique():
        msk = (master_b["income_group"] == ig).values
        Ai = np.column_stack([np.ones(msk.sum()), f[msk]])
        ci, *_ = np.linalg.lstsq(Ai, o[msk], rcond=None)
        inc[msk] = ci[0] + ci[1] * master_b[SSP_COLS].values[msk]
    cal["income"] = inc
    iso = fit_isotonic(f, o)
    cal["isotonic"] = np.column_stack([iso(master_b[c].values) for c in SSP_COLS])
    obs50 = master_b["obs_2050"].values
    above_all = np.ones(len(master_b), dtype=bool)
    for s in ("global", "income", "isotonic"):
        above_all &= obs50 > np.nanmax(cal[s], axis=1)
    return set(master_b.loc[above_all, "wb_a3"])


# ── Decomposition per family x SSP ───────────────────────────────────
def decompose(fam_cty: pd.DataFrame, obs_ext: pd.DataFrame) -> pd.DataFrame:
    """Per (family, ssp, country): gap, allocation term, demand term."""
    out = []
    for (fam, ssp), g in fam_cty.groupby(["family", "ssp"]):
        d = g.merge(obs_ext[["wb_a3", "O_c"]], on="wb_a3", how="inner")
        F_g, O_g = d["F_c"].sum(), d["O_c"].sum()
        d["s_cF"], d["s_cO"] = d["F_c"] / F_g, d["O_c"] / O_g
        d["gap"] = d["F_c"] - d["O_c"]
        d["term_alloc"] = (d["s_cF"] - d["s_cO"]) * F_g
        d["term_demand"] = d["s_cO"] * (F_g - O_g)
        denom = d["term_alloc"].abs() + d["term_demand"].abs()
        d["demand_share"] = np.where(denom > 0,
                                     d["term_demand"].abs() / denom, np.nan)
        d["share_ratio"] = np.where(d["s_cO"] > 0,
                                    d["s_cF"] / d["s_cO"], np.nan)
        d["family"], d["ssp"] = fam, ssp
        d["F_g"], d["O_g"] = F_g, O_g
        out.append(d)
    return pd.concat(out, ignore_index=True)


def observed_lead(y0: int) -> float:
    """Years from the centre of the 2018-2020 observed baseline (2019) to y0:
    CALIB_LEAD_YEARS for the projection base year 2020, as in
    observed_at_forecast_base."""
    return CALIB_LEAD_YEARS + (y0 - FCAST_BASE_YEAR)


def budget_base_year(years) -> int | None:
    """Baseline year y0 of a family's baseline and growth variants.

    The projection base year (FCAST_BASE_YEAR, 2020) where the family reports
    it, so every family is set against the observed 2018-2020 baseline from
    the same year (HOU's 2015 layer is not used); otherwise the family's first
    year after it and before 2050 (ZHANG: 2030); None for a 2050-only family
    (HUANG).
    """
    yrs = sorted(int(y) for y in years)
    if FCAST_BASE_YEAR in yrs:
        return FCAST_BASE_YEAR
    return next((y for y in yrs if FCAST_BASE_YEAR < y < 2050), None)


def family_budget_table(dec: pd.DataFrame, fut: pd.DataFrame,
                        obs_ext: pd.DataFrame) -> pd.DataFrame:
    """Global budget adequacy per family x SSP (+ growth variant)."""
    rows = []
    for (fam, ssp), g in dec.groupby(["family", "ssp"]):
        F_g, O_g, n = g["F_g"].iloc[0], g["O_g"].iloc[0], len(g)
        u = set(g["wb_a3"])
        # growth variant: projected global slope (y0 -> 2050) on same universe
        fg = fut[(fut.family == fam) & (fut.ssp == ssp) & fut.wb_a3.isin(u)]
        y0 = budget_base_year(fg.year.unique())
        obs_u = obs_ext[obs_ext.wb_a3.isin(u)]
        obs_slope_g = obs_u["slope"].sum()
        if y0 is not None:
            F_y0 = (fg[fg.year == y0]
                    .groupby(["wb_a3"])["urban_area_km2"].median().sum())
            # observed level in y0: the 2019-centred baseline advanced
            # along the observed slope
            O_y0 = (obs_u["baseline"] + observed_lead(y0) * obs_u["slope"]).sum()
            fct_slope_g = (F_g - F_y0) / (2050 - y0)
            growth_ratio = fct_slope_g / obs_slope_g if obs_slope_g else np.nan
            base_ratio = F_y0 / O_y0 if O_y0 else np.nan
        else:  # HUANG: 2050-only
            F_y0 = O_y0 = fct_slope_g = growth_ratio = base_ratio = np.nan
        rows.append({
            "family": fam, "ssp": ssp, "n_countries": n,
            "F_g_2050_km2": F_g, "O_g_2050_km2": O_g,
            "budget_ratio_F_over_O": F_g / O_g,
            "y0": y0, "F_g_y0_km2": F_y0, "O_g_y0_km2": O_y0,
            "baseline_ratio_F_over_O": base_ratio,
            "fcast_global_slope_km2_yr": fct_slope_g,
            "obs_global_slope_km2_yr": obs_slope_g,
            "growth_ratio_F_over_O": growth_ratio,
        })
    return pd.DataFrame(rows).sort_values(["family", "ssp"])


BUDGET_RATIOS = ["budget_ratio_F_over_O", "baseline_ratio_F_over_O",
                 "growth_ratio_F_over_O"]


def family_budget_ssp_median(budget: pd.DataFrame) -> pd.DataFrame:
    """Supplementary Table 4: per family, each ratio's median across the SSPs.

    NaN ratios (HUANG's baseline and growth variants) stay NaN.
    """
    n_y0 = budget.groupby("family")["y0"].nunique(dropna=False)
    if (n_y0 > 1).any():
        raise ValueError("more than one y0 across SSPs for "
                         f"{sorted(n_y0[n_y0 > 1].index)}")
    return (budget.groupby("family")
            .agg(n_ssp=("ssp", "nunique"), y0=("y0", "first"),
                 **{c: (c, "median") for c in BUDGET_RATIOS})
            .reset_index())


# ── Country-level attribution (SSP-median per family, + POOLED) ──────
def country_attribution(dec: pd.DataFrame) -> pd.DataFrame:
    num = ["F_c", "O_c", "gap", "term_alloc", "term_demand",
           "demand_share", "share_ratio"]
    per_fam = (dec.groupby(["wb_a3", "family"])
               .agg(n_ssp=("ssp", "nunique"),
                    **{c: (c, "median") for c in num})
               .reset_index())
    pooled = (per_fam.groupby("wb_a3")
              .agg(n_ssp=("family", "nunique"),
                   **{c: (c, "median") for c in num})
              .reset_index())
    pooled["family"] = "POOLED"
    att = pd.concat([per_fam, pooled], ignore_index=True)
    att["alloc_share"] = 1.0 - att["demand_share"]
    att["dominant_mechanism"] = np.where(
        att["term_alloc"].abs() > att["term_demand"].abs(),
        "allocation", "demand")
    return att


def med_iqr(s: pd.Series) -> str:
    s = s.dropna()
    if len(s) == 0:
        return "n/a"
    return (f"{s.median():.3f} [{s.quantile(.25):.3f}, "
            f"{s.quantile(.75):.3f}] (n={len(s)})")


# ── Wording of the summary ───────────────────────────────────────────
COMPARABLE_TOL = 0.10   # a share within 0.5 +/- this -> "comparable" / "about half"
SHARE_GROUPS = (
    ("income_group", ("Low_income", "LowerMiddle_income",
                      "UpperMiddle_income", "High_income")),
    ("climate_zone", ("A_Tropical", "B_Arid", "C_Temperate", "D_Cold",
                      "E_Polar")),
)


def share_word(frac: float) -> str:
    """'about half' / 'most' / 'a minority' of a summed quantity."""
    if abs(frac - 0.5) <= COMPARABLE_TOL:
        return "about half"
    return "most" if frac > 0.5 else "a minority"


# ── Counterfactual re-counts (extent space, product level) ───────────
def counterfactual_counts(prod50: pd.DataFrame, dec: pd.DataFrame,
                          obs_ext: pd.DataFrame) -> dict:
    """C0 raw; C1 demand-corrected (F*O_g/F_g); C2 allocation-corrected
    (s_cO*F_g). Status = O_c vs max over SSPs of per-SSP cross-product
    medians, mirroring the adopted-spec range test in extent space.
    Returns per scenario: status Series + exceedance ratio O_c/ssp_max."""
    fac = dec.drop_duplicates(["family", "ssp"]).set_index(
        ["family", "ssp"])[["F_g", "O_g"]]
    sco = dec.set_index(["family", "ssp", "wb_a3"])["s_cO"]
    p = prod50.merge(obs_ext[["wb_a3", "O_c"]], on="wb_a3", how="inner")
    key = list(zip(p.family, p.ssp))
    p["v_c0"] = p["urban_area_km2"]
    p["v_c1"] = p["urban_area_km2"] * (
        fac.loc[key, "O_g"].values / fac.loc[key, "F_g"].values)
    p["v_c2"] = (sco.reindex(list(zip(p.family, p.ssp, p.wb_a3))).values
                 * fac.loc[key, "F_g"].values)
    res = {}
    for tag in ("c0", "c1", "c2"):
        m = (p.groupby(["wb_a3", "ssp"])[f"v_{tag}"].median()
             .reset_index()
             .pivot(index="wb_a3", columns="ssp", values=f"v_{tag}"))
        m = m.merge(obs_ext.set_index("wb_a3")[["O_c"]],
                    left_index=True, right_index=True)
        smax = m[SSP_COLS].max(axis=1)
        st = status_from_ranges(m["O_c"], m[SSP_COLS].min(axis=1), smax)
        ratio = m["O_c"] / smax.replace(0, np.nan)
        res[tag] = {"status": st, "ratio": ratio}
    return res


CF_LABELS = {"c0": "C0 raw projections",
             "c1": "C1 demand-corrected (x O_g/F_g per family x SSP)",
             "c2": "C2 allocation-corrected (s_cO x F_g)"}


def counterfactual_table(cf_n: dict, cf_persist: dict, cf_margin: dict,
                         n_above: int) -> pd.DataFrame:
    """One row per counterfactual scenario: range counts, how many of the
    n_above above-range countries stay above, and their median O/ssp_max."""
    return pd.DataFrame([{
        "scenario": k, "label": CF_LABELS[k],
        "above": cf_n[k][0], "within": cf_n[k][1], "below": cf_n[k][2],
        "n": cf_n[k][3], "n_above_main": n_above,
        "still_above": cf_persist[k],
        "median_exceedance_ratio": cf_margin[k],
    } for k in ("c0", "c1", "c2")])


# ── Exact aggregate split (identity-respecting, per family x SSP) ────
def aggregate_split(dec: pd.DataFrame, groups: dict[str, set]) -> pd.DataFrame:
    """Per family x SSP, sum terms over fixed country groups and compute
    the allocation fraction of the summed gap: A/(A+D). Exact within each
    family x SSP (no pooling distortion). >1 means the demand term is a
    surplus (F_g > O_g) that partially offsets an even larger allocation
    deficit."""
    rows = []
    for (fam, ssp), g in dec.groupby(["family", "ssp"]):
        for gname, gset in groups.items():
            sub = g[g.wb_a3.isin(gset)]
            A, D = sub["term_alloc"].sum(), sub["term_demand"].sum()
            rows.append({"family": fam, "ssp": ssp, "group": gname,
                         "sum_gap_km2": A + D, "sum_alloc_km2": A,
                         "sum_demand_km2": D,
                         "alloc_frac_of_gap": A / (A + D) if (A + D) else np.nan})
    return pd.DataFrame(rows)


# ── Main ─────────────────────────────────────────────────────────────
def main() -> None:
    print("=" * 72)
    print("Supplementary Table 4 — demand and allocation components")
    print("=" * 72)

    # Universe (main analysis set, N=177) + metadata from the country table
    master = pd.read_csv(COUNTRY_TABLE_CSV)
    mb = master[master["in_main_set"]].copy()
    mb["wb_a3_traj"] = mb["wb_a3"].map(REMAP_M2T).fillna(mb["wb_a3"])
    uni = set(mb["wb_a3_traj"])
    print(f"  main-set universe: {len(uni)} countries")

    # OBS trajectories — canonical-6 subset, <= OBS_END_YEAR
    cur = pd.read_csv(TRAJ_DIR / "urban_land_observed.csv")
    cur = cur[(cur["year"] <= OBS_END_YEAR)
              & (~cur["product"].isin(EXCLUDE_CURRENT))
              & (cur["wb_a3"].isin(uni))].copy()

    # FUTURE trajectories
    fut = pd.read_csv(TRAJ_DIR / "urban_land_projected.csv")
    fut = fut[fut["wb_a3"].isin(uni)].copy()
    fut["family"] = fut["product"].str.split("_").str[0]
    fut["ssp"] = fut["product"].str.extract(r"(SSP[1-5])")[0]
    assert sorted(fut["family"].unique()) == sorted(MODEL_FAMILIES)

    # ── Validation gate ──
    gate = run_gate(cur, fut)
    status_map = gate.set_index("wb_a3")["status"]

    # ── Countries above range under all calibrations (Supplementary Table 3 logic) ──
    # The ST3 roster CSV is only an equality cross-check; the set is recomputed
    # here from the country table.
    core_m = irreducible_core(mb)
    core = {REMAP_M2T.get(k, k) for k in core_m}
    try:
        roster_df = pd.read_csv(ROSTER_CSV)
        # 03_st03_calibration_survivors.py writes the roster with a lowercase
        # `iso3` column (== wb_a3); either casing is accepted.
        iso_col = "iso3" if "iso3" in roster_df.columns else "ISO3"
        dep = set(roster_df[iso_col])
        match = "exact match" if core_m == dep else (
            f"mismatch, CSV only={sorted(dep - core_m)}, "
            f"recomputed only={sorted(core_m - dep)}")
    except (FileNotFoundError, OSError, KeyError):
        match = f"{ROSTER_CSV.name} absent (set recomputed only)"
    core_pop = mb[mb.wb_a3.isin(core_m)]["pop_2050"].sum()
    print(f"  countries above range under all calibrations: n={len(core)} ({match}); "
          f"pop_2050={core_pop/1e9:.3f} B")

    # ── Extent-space observations (km2) ──
    obs_ext = obs_b_style(cur, "urban_area_km2", clip0=True).rename(
        columns={"y2050": "O_c"})
    print(f"  extent-space obs countries: {len(obs_ext)}")

    # ── Projected urban land areas at 2050 (one RCP per SSP in urban_land_projected.csv, so each
    #    family × SSP × country median is over a single realization) ──
    fut50 = fut[fut.year == 2050]
    fam_cty = (fut50.groupby(["family", "ssp", "wb_a3"])["urban_area_km2"]
               .median().reset_index().rename(columns={"urban_area_km2": "F_c"}))

    # ── Decomposition ──
    dec = decompose(fam_cty, obs_ext)
    budget = family_budget_table(dec, fut, obs_ext)
    att = country_attribution(dec)

    # join metadata + status + rosters
    meta = mb.set_index("wb_a3_traj")[["wb_a3", "country_name", "income_group",
                                       "climate_zone", "is_africa", "pop_2050",
                                       "urban_pct_2024"]].rename(
        columns={"wb_a3": "wb_a3_country_table"})
    att = att.merge(meta, left_on="wb_a3", right_index=True, how="left")
    att["status_frac"] = att["wb_a3"].map(status_map)
    att["in_core"] = att["wb_a3"].isin(core)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    budget.to_csv(OUT_DIR / "table_st04_family_global_budget.csv", index=False)
    family_budget_ssp_median(budget).to_csv(
        OUT_DIR / "table_st04_family_budget.csv", index=False)
    att.to_csv(OUT_DIR / "table_st04_country_attribution.csv", index=False)
    print(f"  wrote {OUT_DIR / 'table_st04_family_global_budget.csv'}")
    print(f"  wrote {OUT_DIR / 'table_st04_family_budget.csv'}")
    print(f"  wrote {OUT_DIR / 'table_st04_country_attribution.csv'}")

    # ── Counterfactual re-counts ──
    cf = counterfactual_counts(
        fut50[["product", "family", "ssp", "wb_a3", "urban_area_km2"]].copy(),
        dec, obs_ext)
    cf_n = {k: (int((v["status"] == "above").sum()),
                int((v["status"] == "within").sum()),
                int((v["status"] == "below").sum()), len(v["status"]))
            for k, v in cf.items()}
    above_set = set(status_map[status_map == "above"].index)
    idx_above = sorted(above_set)
    cf_persist = {k: int(v["status"].reindex(idx_above).eq("above").sum())
                  for k, v in cf.items()}
    cf_margin = {k: float(v["ratio"].reindex(idx_above).median())
                 for k, v in cf.items()}
    counterfactual_table(cf_n, cf_persist, cf_margin, len(idx_above)).to_csv(
        OUT_DIR / "table_st04_counterfactual_counts.csv", index=False)
    print(f"  wrote {OUT_DIR / 'table_st04_counterfactual_counts.csv'}")
    for k in ("c0", "c1", "c2"):
        print(f"  [{k.upper()}] above/within/below = {cf_n[k][:3]} "
              f"(N={cf_n[k][3]}); of the {len(idx_above)} above: "
              f"{cf_persist[k]} remain above "
              f"(median O/ssp_max = {cf_margin[k]:.2f}x)")

    # ── Exact aggregate split over fixed groups ──
    agg = aggregate_split(dec, {"core": core, "above": above_set,
                                "all": uni})

    # ── Stats for summary ──
    write_summary(budget, att, dec, cf_n, cf_persist, cf_margin, agg,
                  core_m, core_pop, match, gate, obs_ext)
    print("Done.")


def _group_attr_block(att: pd.DataFrame, fam: str) -> dict:
    a = att[att.family == fam]
    return {
        "core": med_iqr(a[a.in_core]["demand_share"]),
        "above": med_iqr(a[a.status_frac == "above"]["demand_share"]),
        "all": med_iqr(a["demand_share"]),
    }


def write_summary(budget, att, dec, cf_n, cf_persist, cf_margin, agg,
                  core_m, core_pop, roster_match, gate, obs_ext) -> None:
    L = []
    w = L.append
    w("# Supplementary Table 4 — demand-side components of the 2050 "
      "projection-observation gap (analysis note)\n")
    w("Generated by `08_tables/04_st04_demand_allocation.py`. Extent space (km2), "
      f"main analysis set (N=177), adopted specification of "
      f"`fig02_ssp_range_position.py`.\n")

    # 1 gate
    w("## 1. Validation gate\n")
    n_a = int((gate.status == "above").sum())
    n_w = int((gate.status == "within").sum())
    n_b = int((gate.status == "below").sum())
    w(f"- Fraction-space recount (adopted specification) from raw trajectories: "
      f"**{n_a} above / {n_w} within / {n_b} below (N={len(gate)})** — "
      f"matches the headline gate {'/'.join(map(str, GATE_EXPECT))} "
      f"(pipeline_config.HEADLINE_GATE). Gate passed.")
    n_core = len(core_m)
    w(f"- Countries above the SSP range under all three calibration schemes "
      f"(Supplementary Table 3): n={len(core_m)}, "
      f"pop_2050={core_pop/1e9:.2f} B; compared with "
      f"`table_st03_calibration_survivors.csv`: {roster_match}.")
    c0 = cf_n["c0"]
    w(f"- Extent-space (km2) re-statement of the range test (C0): "
      f"{c0[0]} above / {c0[1]} within / {c0[2]} below (N={c0[3]}) — "
      f"extent and fraction space agree to within "
      f"{abs(c0[0]-n_a)} country(ies).\n")

    # 2 global budget
    w("## 2. Global demand adequacy (F_g / O_g, 2050, N=177 totals)\n")
    og = dec.drop_duplicates(['family', 'ssp'])['O_g']
    O_g = float(og.median())
    og_spread = ("identical to 3 significant figures"
                 if f"{og.min():.3g}" == f"{og.max():.3g}"
                 else f"range {og.min():,.0f}-{og.max():,.0f} km2")
    w(f"Observation-based 2050 global urban land area over the 177 countries "
      f"(six canonical products, per-product trend then median, km2): **{O_g:,.0f} km2** (median across "
      f"family-universe variants; {og_spread}).\n")
    piv = budget.pivot(index="family", columns="ssp",
                       values="budget_ratio_F_over_O")
    w("F_g/O_g by family x SSP (1.00 = budget exactly adequate):\n")
    w("| family | " + " | ".join(SSP_COLS) + " | SSP-median |")
    w("|---|" + "---|" * 6)
    for fam in piv.index:
        vals = [piv.loc[fam, s] for s in SSP_COLS]
        w(f"| {fam} | " + " | ".join(f"{v:.2f}" for v in vals)
          + f" | **{np.median(vals):.2f}** |")
    med_all = budget.groupby("family")["budget_ratio_F_over_O"].median()
    w(f"\nCross-family median of SSP-median budget ratios: "
      f"**{med_all.median():.2f}** "
      f"(range {med_all.min():.2f}–{med_all.max():.2f}).\n")

    w("Growth variant (global urban land area slope to 2050 vs observed global "
      f"slope; y0 = {FCAST_BASE_YEAR}; HUANG excluded — 2050-only; "
      "ZHANG y0=2030):\n")
    gpiv = budget.pivot(index="family", columns="ssp",
                        values="growth_ratio_F_over_O")
    bpiv = budget.pivot(index="family", columns="ssp",
                        values="baseline_ratio_F_over_O")
    w("| family | baseline ratio F/O (SSP-med) | growth ratio F/O (SSP-med) |")
    w("|---|---|---|")
    for fam in gpiv.index:
        gv = gpiv.loc[fam].dropna()
        bv = bpiv.loc[fam].dropna()
        gs = "n/a (2050-only)" if gv.empty else f"{gv.median():.2f}"
        bs = "n/a" if bv.empty else f"{bv.median():.2f}"
        w(f"| {fam} | {bs} | {gs} |")
    w("")

    # 3 attribution
    w("## 3. Per-country attribution — demand share of the gap, "
      "|term2|/(|term1|+|term2|)\n")
    w("Median [IQR] across countries; per-country value = SSP-median; "
      "POOLED = median across families.\n")
    w(f"| family | {n_core}-country core | {n_a} above-range | all 177 |")
    w("|---|---|---|---|")
    for fam in list(sorted(set(att.family) - {"POOLED"})) + ["POOLED"]:
        b = _group_attr_block(att, fam)
        tag = f"**{fam}**" if fam == "POOLED" else fam
        w(f"| {tag} | {b['core']} | {b['above']} | {b['all']} |")
    w("")
    pa = att[(att.family == "POOLED")]
    for grp, msk in [(f"{n_core}-core", pa.in_core),
                     (f"{n_a} above", pa.status_frac == "above"),
                     ("all 177", pd.Series(True, index=pa.index))]:
        sub = pa[msk]
        n_dom_a = int((sub.dominant_mechanism == "allocation").sum())
        w(f"- {grp}: larger term (|term1|>|term2|, pooled) = "
          f"allocation in {n_dom_a}/{len(sub)} countries "
          f"({100*n_dom_a/max(len(sub),1):.0f}%).")
    w("")

    # exact aggregate decomposition (identity-respecting per family x SSP)
    w("Exact aggregate split — allocation fraction of the summed gap, "
      "A/(A+D), computed per family x SSP over fixed groups (identity "
      "holds exactly within each family x SSP; values >1 mean the family's "
      "demand term is a surplus partially offset by an even larger "
      "allocation deficit):\n")
    w(f"| family | {n_core}-core (SSP-med) | {n_a} above (SSP-med) |")
    w("|---|---|---|")
    for fam in sorted(agg.family.unique()):
        row = []
        for grp in ("core", "above"):
            v = agg[(agg.family == fam) & (agg.group == grp)][
                "alloc_frac_of_gap"].median()
            row.append(f"{v:.2f}")
        w(f"| {fam} | {row[0]} | {row[1]} |")
    # sign-coherent families: SSP-median global budget F_g/O_g < 1
    under = sorted(med_all[med_all < 1].index)
    for grp, lab in [("core", f"{n_core}-core"), ("above", f"{n_a} above")]:
        v = agg[agg.group == grp]["alloc_frac_of_gap"]
        v_under = agg[(agg.group == grp) & agg.family.isin(under)][
            "alloc_frac_of_gap"]
        w(f"\nMedian across all 35 family x SSP combos, {lab}: "
          f"**allocation = {v.median():.2f} of the summed gap** "
          f"[IQR {v.quantile(.25):.2f}, {v.quantile(.75):.2f}]; restricted "
          f"to the {_num_word(len(under))} under-budget families "
          f"(sign-coherent): "
          f"{v_under.median():.2f} [IQR {v_under.quantile(.25):.2f}, "
          f"{v_under.quantile(.75):.2f}].")
    w("\n(Over all 177 countries the allocation terms sum to zero within "
      "each family x SSP: allocation redistributes and the net 177-country "
      "gap is the demand term.)\n")

    # 4 direction test
    w("## 4. Allocation direction — is s_cF < s_cO among above-range "
      "countries?\n")
    pa_above = pa[pa.status_frac == "above"].dropna(subset=["share_ratio"])
    k_less = int((pa_above.share_ratio < 1).sum())
    n_t = len(pa_above)
    bt = binomtest(k_less, n_t, 0.5, alternative="two-sided")
    lr = np.log(pa_above.share_ratio.replace(0, np.nan).dropna())
    wt = wilcoxon(lr, alternative="two-sided")
    w(f"- Sign test (POOLED share_ratio = s_cF/s_cO): {k_less}/{n_t} "
      f"above-range countries have s_cF < s_cO "
      f"(p = {bt.pvalue:.2e}).")
    w(f"- Wilcoxon signed-rank on log(s_cF/s_cO): W = {wt.statistic:.0f}, "
      f"p = {wt.pvalue:.2e}; median ratio = "
      f"{pa_above.share_ratio.median():.3f}.")
    w("\nMedian share ratio s_cF/s_cO (POOLED), above-range countries:\n")
    w("| group | median s_cF/s_cO [IQR] |")
    w("|---|---|")
    for col, order in SHARE_GROUPS:
        for g in order:
            sub = pa_above[pa_above[col] == g]["share_ratio"]
            if len(sub):
                w(f"| {g} | {med_iqr(sub)} |")
    sub = pa_above[pa_above.is_africa == True]["share_ratio"]  # noqa: E712
    w(f"| Africa | {med_iqr(sub)} |")
    w("")

    # 5 counterfactuals
    w("## 5. Counterfactual re-counts (extent space)\n")
    w(f"| scenario | above | within | below | of the {n_a} above, still "
      f"above | median exceedance O/ssp_max ({n_a} set) |")
    w("|---|---|---|---|---|---|")
    for k in ("c0", "c1", "c2"):
        w(f"| {CF_LABELS[k]} | {cf_n[k][0]} | {cf_n[k][1]} | {cf_n[k][2]} | "
          f"{cf_persist[k]} | {cf_margin[k]:.2f}x |")
    pct_c1 = 100 * cf_persist["c1"] / n_a
    w("\nReading: C1 removes the entire global budget gap (a perfect "
      f"demand-side fix); {cf_persist['c1']} of the {n_a} above-range "
      f"countries ({pct_c1:.0f}%) stay above range — "
      f"{share_word(pct_c1 / 100)} of them. C2 keeps each family's budget "
      "but hands every country its "
      "observed share — the residual, uniform exceedance under C2 is the "
      "pure demand gap (every country sits at the same O_g/budget ratio "
      f"within a family x SSP): {cf_n['c2'][0]} of {cf_n['c2'][3]} "
      f"countries are above under C2, at a median margin of "
      f"{cf_margin['c2']:.2f}x.\n")

    # 6 summary (the numbers Supplementary Note 2 reports)
    n5 = int((med_all < 1).sum())
    pc = pa[pa.in_core]
    n_core_alloc = int((pc.dominant_mechanism == "allocation").sum())
    sr_lo = pa_above[pa_above["income_group"] == "Low_income"]["share_ratio"].median()
    sr_afr = pa_above[pa_above["is_africa"] == True]["share_ratio"].median()  # noqa: E712
    w("## 6. Summary\n")
    w(f"- Global budget: cross-family median F_g/O_g = {med_all.median():.2f}; "
      f"budget short in {n5} of {len(med_all)} families.")
    w(f"- Allocation direction: {k_less}/{n_t} above-range countries receive a "
      "smaller share of the global budget than observed (median s_cF/s_cO = "
      f"{pa_above.share_ratio.median():.2f}; sign-test p = {bt.pvalue:.0e}); "
      f"median s_cF/s_cO {sr_lo:.2f} in low-income countries and "
      f"{sr_afr:.2f} in Africa.")
    w(f"- After the total-matched correction (C1), {cf_persist['c1']}/{n_a} "
      "above-range countries stay above range; after the allocation "
      f"correction (C2) the median exceedance is {cf_margin['c2']:.2f}x.")
    w(f"- Allocation is the larger term in {n_core_alloc}/{len(pc)} countries "
      "that remain above range under every calibration scheme.")
    w("- The decomposition separates national shares from global amounts; it "
      "does not identify a causal mechanism for either component.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_md = OUT_DIR / "table_st04_notes.md"
    out_md.write_text("\n".join(L) + "\n")
    print(f"  wrote {out_md}")


if __name__ == "__main__":
    main()
