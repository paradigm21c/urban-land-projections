#!/usr/bin/env python3
"""
Supplementary Data workbooks (09_supplementary_data/01_build_workbooks.py).

- One builder writes every Supplementary Data workbook from
  the producers' CSVs. Each workbook starts with a README sheet (line 1
  "Supplementary Table <N> — <title>", then the caption) and a "★ Primary
  table" sheet with display column titles and the stored values,
  unrounded. Nothing is written when an input is missing or older than the
  country table, or a headline cell differs from HEADLINE_GATE.
- The ST4 workbook README states the ZHANG and HUANG base-year rules.
- The SSP aggregation-rule sensitivity is source data for Supplementary Note 1, not
  a Supplementary Table: the builder has no workbook for it, and a table
  workbook for it left in an output folder is stale.
- The producers' outputs are what the builder reads.

Scripts are imported and run on small synthetic tables in tmp_path, never
against a real run.
"""

import importlib.util
import io
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

REPO = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(REPO / "src"))

ST_TABLES = REPO / "08_tables" / "07_st07_09_17_21_country_tables.py"

ST16 = REPO / "08_tables" / "10_st16_wilson_intervals.py"

ST03 = REPO / "08_tables" / "03_st03_calibration_survivors.py"

RATIOS = REPO / "08_tables" / "05_st05_ratios_by_group.py"

CROSSTAB = REPO / "08_tables" / "08_st08_severity_vs_ssp_range.py"

ST13 = REPO / "08_tables" / "09_st13_threshold_sweep.py"

ST02 = REPO / "08_tables" / "02_st02_backtest.py"

ST04 = REPO / "08_tables" / "04_st04_demand_allocation.py"

ST22 = REPO / "08_tables" / "13_st22_effective_n_wilson.py"

BUILDER = REPO / "09_supplementary_data" / "01_build_workbooks.py"

TAG = "supp"

SSPS = ["SSP1", "SSP2", "SSP3", "SSP4", "SSP5"]

PRODUCTS = ["C3S", "GHSL", "GISA", "GISD30", "GLCFCS", "WSF_1985_2015"]


def _load(name, path):
    """Import a script by path once (registered before exec: Python 3.13)."""
    key = f"{TAG}_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return sys.modules[key]


# ── Synthetic country table (obs_2050 = baseline + 31 years) ───────────────
# Seven main-set countries (one in every income group, urbanization stage and
# climate zone) plus one outside the main set. AAA and CCC are severe in 2050
# (projected growth far below observed growth); AAA, BBB and DDD are above the
# SSP range; the first three are African.
def _st_master() -> pd.DataFrame:
    spec = [  # code, africa, base, slope, fcast, slope_fut, ssp_max, ssp_min
        ("AAA", True, 0.10, 0.010, 0.10, 0.0005, 0.20, 0.10),
        ("BBB", True, 0.20, 0.004, 0.20, 0.0030, 0.25, 0.15),
        ("CCC", True, 0.05, 0.004, 0.04, 0.0002, 0.30, 0.10),
        ("DDD", False, 0.30, 0.006, 0.32, 0.0050, 0.40, 0.30),
        ("EEE", False, 0.40, 0.002, 0.41, 0.0020, 0.60, 0.40),
        ("FFF", False, 0.15, 0.001, 0.30, 0.0001, 0.40, 0.20),
        ("GGG", False, 0.20, 0.002, 0.21, 0.0020, 0.30, 0.25),
        ("ZZZ", False, 0.15, 0.001, 0.01, 0.0000, 0.40, 0.20),
    ]
    incomes = ["Low_income", "LowerMiddle_income", "Low_income", "High_income",
               "UpperMiddle_income", "High_income", "UpperMiddle_income", "High_income"]
    stages = ["Low_urban", "LowerMid_urban", "Low_urban", "High_urban",
              "UpperMid_urban", "High_urban", "UpperMid_urban", "High_urban"]
    climates = ["A_Tropical", "B_Arid", "A_Tropical", "C_Temperate", "D_Cold",
                "B_Arid", "E_Polar", "B_Arid"]
    rows = []
    for (code, af, base, s, fc, sf, smax, smin), inc, stg, clim in zip(
            spec, incomes, stages, climates):
        obs_2050 = base + 31 * s
        ssps = np.linspace(smin, smax, 5)
        rows.append(dict(
            wb_a3=code, in_main_set=code != "ZZZ", country_name=f"Country {code}",
            income_group=inc, urban_group=stg, climate_zone=clim, is_africa=af,
            pop_2050=1e6 * (1 + ord(code[0]) - 65), obs_baseline=base, slope_obs=s,
            obs_2050=obs_2050, fcast_baseline=fc, slope_fut=sf, u_norm=fc / base,
            **dict(zip(SSPS, ssps)), ssp_min=smin, ssp_max=smax,
            beyond_high=obs_2050 > smax, beyond_low=obs_2050 < smin,
            ssp_range_status=(("beyond" if obs_2050 > smax else
                       "below" if obs_2050 < smin else "within") if af else None)))
    return pd.DataFrame(rows)


def _severe(master: pd.DataFrame) -> list[str]:
    b = master[master["in_main_set"]]
    fct = (b["fcast_baseline"] + 30 * b["slope_fut"]).clip(lower=0)
    return sorted(b.loc[fct / b["obs_2050"] < 0.5, "wb_a3"])


def _sidecar(path: Path, codes: list[str]) -> Path:
    pd.DataFrame({"iso3": codes,
                  "pop_2050": [2e6 * (i + 1) for i in range(len(codes))],
                  "urban_pop_2050_lower": [1e6 * (i + 1) for i in range(len(codes))],
                  "urban_pop_2050_upper": [1.5e6 * (i + 1) for i in range(len(codes))]}
                 ).to_csv(path, index=False)
    return path


def _fig4_frame(st, b: pd.DataFrame) -> pd.DataFrame:
    """A Fig 4 population frame (fig04_capture_class_population._stakes_frame columns)
    whose classes are the ST17 classes of b."""
    return pd.DataFrame({
        "wb_a3": b["wb_a3"].to_numpy(copy=True),   # pandas 3 str arrays are shared otherwise
        "sev_2020": pd.Categorical(b["class_2020"], categories=st.CLASS_KEYS),
        "sev_2050": pd.Categorical(b["class_2050"], categories=st.CLASS_KEYS),
        "urban_pop_2020": 1e8 * (np.arange(len(b)) + 1),
        "urban_pop_2050": 2e8 * (np.arange(len(b)) + 1)})


# ── 03_st03_calibration_survivors and 05_st05_ratios_by_group: no raw workbook ──────
def _calib_master() -> pd.DataFrame:
    """Eight countries, perfect projection, two income groups (as in the
    calibration-target tests); the SSPs end below the observation-based 2050 value for
    the odd countries, so they stay above the calibrated range."""
    level = (0.05, 0.10, 0.20, 0.30, 0.45, 0.60, 0.75, 0.90)
    slope = (0.001, 0.002, 0.003, 0.004, 0.002, 0.003, 0.001, -0.001)
    rows = []
    for i, (lv, s) in enumerate(zip(level, slope)):
        base = lv - s
        obs_2050 = base + 31 * s
        ssp = obs_2050 + (-0.01 if i % 2 else 0.01)
        rows.append(dict(wb_a3=f"C{i}", in_main_set=True, country_name=f"Country {i}",
                         income_group=("Low_income", "High_income")[i % 2],
                         climate_zone="A_Tropical", obs_baseline=base, slope_obs=s,
                         obs_2050=obs_2050, fcast_baseline=lv, slope_fut=s,
                         **{c: ssp for c in SSPS}))
    return pd.DataFrame(rows)


# ── ST2: the flip test is written ───────────────────────────────────────────
def _trajectory_master():
    codes = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    rows = []
    for i, c in enumerate(codes):
        base = 0.05 + 0.05 * i
        rows.append(dict(wb_a3=c, country_name=f"Country {c}", in_main_set=True,
                         income_group=["Low_income", "LowerMiddle_income",
                                       "UpperMiddle_income", "High_income"][i % 4],
                         is_africa=i < 3, beyond_high=i % 2 == 0, within=i % 2 == 1,
                         obs_baseline=base, obs_2050=base + 0.031, ssp_max=base + 0.02))
    return pd.DataFrame(rows)


def _trajectories(master):
    rows = []
    for i, r in master.iterrows():
        for j, p in enumerate(PRODUCTS):
            years = range(2000, 2016) if p == "WSF_1985_2015" else range(2000, 2022)
            for y in years:
                rows.append(dict(product=p, wb_a3=r["wb_a3"], year=y,
                                 u_mean_area=r["obs_baseline"] + 0.001 * (y - 2019)
                                 + 0.002 * j + 0.0001 * ((y * (i + 1)) % 3)))
    return pd.DataFrame(rows)


# ── Crosstab: ST8 next to the other table outputs ───────────────────────────
def _crosstab_inputs(tmp_path: Path) -> pd.DataFrame:
    """The crosstab's trajectory and anchor-test inputs under tmp_path."""
    adm0 = tmp_path / "03_country_series" / "ADM0"
    adm0.mkdir(parents=True)
    master = _trajectory_master()
    _trajectories(master).to_csv(
        adm0 / "urban_land_observed.csv", index=False)
    pd.DataFrame([dict(product=f"GAO_{s}", wb_a3=c, year=y, u_mean_area=v)
                  for c, v in zip(master["wb_a3"], master["obs_2050"])
                  for s in SSPS for y in (2020, 2050)]).to_csv(
        adm0 / "urban_land_projected.csv", index=False)
    anchor = tmp_path / "05_country_comparison" / "adm0_projection_vs_observation.csv"
    anchor.parent.mkdir(parents=True)
    master.assign(slope_obs=0.001, fcast_baseline=master["obs_baseline"],
                  slope_fut=0.0002).to_csv(anchor, index=False)
    return master


def _point_crosstab(mod, monkeypatch, out: Path, codes: set, n: int) -> list:
    """Point the crosstab at `out`, with country set B = `codes` and gate n = `n`;
    returns the options load_canonical_countries is called with."""
    calls = []
    monkeypatch.setattr(mod, "_OUT", str(out))
    monkeypatch.setattr(mod, "load_canonical_countries",
                        lambda option: calls.append(option) or set(codes))
    monkeypatch.setattr(mod, "HEADLINE_GATE", {**mod.HEADLINE_GATE, "n": n})
    return calls


# ── 09_st13_threshold_sweep: threshold sweep ────────────────────────────────
def _projection_vs_observation():
    """Mismatch 1 %, 3 %, 15 %, 40 % and 60 % on five units."""
    mism = {"AAA": 1, "BBB": 3, "CCC": 15, "DDD": 40, "EEE": 60}
    return pd.DataFrame([{"wb_a3": c, **{f"fail_{t}pct": m > t
                                          for t in (2, 5, 10, 20, 30, 50)}}
                         for c, m in mism.items()])


# ── Supplementary Data builder ──────────────────────────────────────────────
GATE = {"n": 4, "above": 2, "within": 1, "below": 1, "africa_above": 1, "africa_n": 2}


def _csv(text: str) -> str:
    return "\n".join(line.strip() for line in text.strip().splitlines()) + "\n"


def _frame_csv(df: pd.DataFrame) -> str:
    return df.to_csv(index=False)


def _ntl_summary() -> str:
    """ed03's long-format summary for the two country sets (all quantities)."""
    rows = []
    for name, n, r in (("full", 4, 0.459), ("led_clean", 3, 0.493)):
        stats = {"ntl_base_year": 2019, "pearson_r_urban_vs_ntl_slope": r,
                 "pearson_r_urban_vs_ntl_slope_ci95_low": r - 0.1,
                 "pearson_r_urban_vs_ntl_slope_ci95_high": r + 0.1,
                 "pearson_p_urban_vs_ntl_slope": 1e-10,
                 "spearman_r_urban_vs_ntl_slope": r + 0.01, "n_annual_vs_monthly": n,
                 "pearson_r_annual_vs_monthly_ntl_slope": 0.934,
                 "spearman_r_annual_vs_monthly_ntl_slope": 0.9,
                 "n_above": 2, "n_not_above": n - 2}
        for stem, (a, b, c) in (("rel_urban", (1.61, 1.65, 1.17)),
                                ("rel_ntl", (4.40, 5.15, 1.07)),
                                ("abs_ntl", (0.02, 0.03, 0.01))):
            for suffix in ([""] if stem != "rel_ntl" else ["", "_base2014", "_base2024"]):
                stats.update({f"median_{stem}_all{suffix}": a,
                              f"median_{stem}_above{suffix}": b,
                              f"median_{stem}_not_above{suffix}": c,
                              f"ratio_{stem}_above_vs_not_above{suffix}": b / c})
        rows += [{"set": name, "n": n, "quantity": k, "value": float(v)}
                 for k, v in stats.items()]
    return _frame_csv(pd.DataFrame(rows))


NTL_COUNTRY_COLUMNS = ["wb_a3", "country_name", "income_group", "climate_zone", "slope_obs",
                       "slope_NTL_per_yr", "slope_NTL_monthly", "mk_tau", "mk_pvalue",
                       "frac_change", "ntl_2014", "ntl_2024", "ntl_trend_2019",
                       "rel_obs_pct", "rel_NTL_pct", "beyond_high", "beyond_low", "within",
                       "env_cat", "sig_dimmer", "led_retrofit", "pop_2050"]

GR_COLUMNS = {"slope_obs_short": 0.001, "slope_obs_long": 0.001, "slope_fut_long": 0.0005,
              "slope_fut_short": 0.0005, "slope_fut_endpoint": 0.0005, "slope_fut_mts": 0.0004,
              "families_fut_long": "CHEN;GAO;HE;HOU;LI", "families_fut_short": "CHEN;GAO;HE;HOU;LI",
              "families_fut_endpoint": "CHEN;GAO;HE;HOU;LI", "income_group": "Low_income",
              "climate_zone": "A_Tropical", "urban_group": "Low_urban", "is_africa": True}

ST9_ROWS = [("African countries in the main analysis set", "2 of 4"),
            ("Above the SSP range in 2050", "1 of 2"), ("Within the SSP range in 2050", "1 of 2"),
            ("Below the SSP range in 2050", "0 of 2"),
            ("Median Rᴄ, African / non-African", "1.39× / 1.27×"),
            ("IQR ratio of log2(Rc), African ÷ non-African", "1.68×; Fligner P = 0.083, n.s."),
            ("S.D. ratio of log2(Rc), African ÷ non-African", "1.19×; Levene P = 0.187, n.s."),
            ("Above the SSP range after a single global-affine recalibration", "0 of 2")]

ST21_ROWS = ([("income", k) for k in ("Low_income", "LowerMiddle_income",
                                      "UpperMiddle_income", "High_income")]
             + [("urbanization stage", f"{k} urbanization stage")
                for k in ("low", "lower-mid", "upper-mid", "high")]
             + [("climate", k) for k in ("A_Tropical", "B_Arid", "C_Temperate", "D_Cold")])

FAMILIES = ["CHEN", "GAO", "HE", "HOU", "HUANG", "LI", "ZHANG"]

SI_FILES = {
    "table_st01_band_summary.csv": "\n".join(
        ["metric,variant,point,mean,median,p2_5,p97_5"]
        + [f"{m},{v},{p},{p},{p},{p - 1},{p + 1.025}"
           for v in ("full", "prod_only", "year_only")
           for m, p in (("n_above_global", 2.0), ("n_within_global", 1.0),
                        ("n_below_global", 1.0), ("n_above_africa", 1.0),
                        ("pop2050_above_billion", 1.234567))]
        + [f"{m},full,{v},,,," for m, v in (
            ("n_robust_above_p95", 1.0), ("n_above_p90", 1.0), ("n_boundary_unstable", 2.0),
            ("min_n_above_any_replicate", 0.0), ("frac_reps_majority_above", 0.4),
            ("n_fallback_slope_country_reps", 0.0), ("n_fallback_base_country_reps", 0.0),
            ("n_fallback_product_slope_cells", 0.0))]
        + [f"{m},loo_drop_{p},{v},,,," for p in ("C3S", "GHSL")
           for m, v in (("n_above_global", 3.0), ("n_below_global", 0.0),
                        ("n_above_africa", 1.0))]) + "\n",
    "table_st01_country_probabilities.csv": _csv("""
        wb_a3,country_name,is_africa,pop_2050,slope_obs,obs_baseline,obs_2050,ssp_min,ssp_max,status,p_above,p_within,p_below,p_above_prod_only,robust_above,boundary_unstable
        AAA,Aland,True,1000,0.001,0.1,0.131,0.1,0.12,above,0.9,0.1,0.0,0.9,False,True"""),
    "table_st01_full_spread.csv": _csv("""
        wb_a3,obs_min,obs_max,n_prod,fct_min,fct_max,n_member,strict_above,strict_below,overlap,status_baseline,obs_med,med_above_fullmax
        AAA,0.1,0.2,6,0.0,0.3,35,False,False,True,above,0.15,False"""),
    "table_st02_backtest_strata.csv": "\n".join(
        ["design,variant,stratum_dim,stratum,n,n_over,n_under,n_zero,share_over_pct,"
         "wilson_lo,wilson_hi,binom_p,med_err_final_pp,med_mae_pp,med_mean_signed_pp,"
         "med_rel_err_final_pct"]
        + [f"horizon10,median_series,{dim},{s},{n},{o},{n - o},0,{100 * o / n},10.5,90.25,0.5,"
           "0.0805184,0.06,0.001,10.6"
           for dim, s, n, o in (("overall", "all", 4, 3), ("income", "Low_income", 1, 1),
                                ("income", "LowerMiddle_income", 1, 1),
                                ("income", "UpperMiddle_income", 1, 0),
                                ("income", "High_income", 1, 1))]
        + ["primary,matched,overall,all,4,1,3,0,25.0,1,2,0.6,0.01,0.02,0.0,1.0"]) + "\n",
    "table_st02_backtest_country.csv": _csv("""
        design,variant,wb_a3,n_holdout,err_final_pp,mae_pp,mean_signed_pp,direction,slope_pp_yr,baseline_pp,obs_final_pp,rel_err_final_pct,country_name,income_group
        primary,median_series,AAA,5,0.05,0.06,-0.04,under,0.004,0.2,0.18,29.4,Aland,Low_income"""),
    "table_st02_flip_test.csv": "\n".join(
        ["design,variant,scale,n_above,med_margin_pp,med_bias_horizon_pp,flips_systematic,"
         "flips_percountry,n_within,gains_within"]
        + [f"{d},{v},5.17,2,0.434,0.0098,1,1,1,0"
           for d, v in (("primary", "median_series"), ("secondary", "median_series"), ("horizon10", "median_series"),
                        ("primary", "per_product"), ("primary", "matched"))]) + "\n",
    "table_st04_family_budget.csv": "\n".join(
        ["family,n_ssp,y0,budget_ratio_F_over_O,baseline_ratio_F_over_O,growth_ratio_F_over_O"]
        + [f"{f},5,{'' if f == 'HUANG' else 2030.0 if f == 'ZHANG' else 2020.0},"
           f"{0.6250555848813025 + i / 10},{'' if f == 'HUANG' else 0.6279692464013792},"
           f"{'' if f == 'HUANG' else 0.6396046445933328}"
           for i, f in enumerate(FAMILIES)]) + "\n",
    "table_st04_family_global_budget.csv": _csv("""
        family,ssp,n_countries,F_g_2050_km2,O_g_2050_km2,budget_ratio_F_over_O,y0,F_g_y0_km2,O_g_y0_km2,baseline_ratio_F_over_O,fcast_global_slope_km2_yr,obs_global_slope_km2_yr,growth_ratio_F_over_O
        CHEN,SSP1,4,953.2,1525.0,0.625,2020.0,647.5,1031.1,0.628,10.1,15.9,0.639"""),
    "table_st04_counterfactual_counts.csv": _csv("""
        scenario,label,above,within,below,n,n_above_main,still_above,median_exceedance_ratio
        c0,C0 raw projections,2,1,1,4,2,2,1.4
        c1,C1 demand-corrected,1,2,1,4,2,1,1.1
        c2,C2 allocation-corrected,4,0,0,4,2,2,1.2"""),
    "table_st04_country_attribution.csv": _csv("""
        wb_a3,family,n_ssp,F_c,O_c,gap,term_alloc,term_demand,demand_share,share_ratio,alloc_share,dominant_mechanism,wb_a3_country_table,country_name,income_group,climate_zone,is_africa,pop_2050,urban_pct_2024,status_frac,in_core
        AAA,POOLED,7,1.0,2.0,-1.0,-0.6,-0.4,0.4,0.5,0.6,allocation,AAA,Aland,Low_income,A_Tropical,True,1000,30.0,above,True"""),
    "table_st03_calibration_survivors.csv": _csv("""
        iso3,country_name,income_group,climate_zone,obs_2050_pp,ssp_upper_bound_global_affine_pp,ssp_upper_bound_income_affine_pp,ssp_upper_bound_isotonic_pp,gap_min_pp
        AAA,Aland,UpperMiddle_income,A_Tropical,6.58,0.68,0.58,0.62,5.9
        BBB,Bland,High_income,B_Arid,45.15,42.17,41.86,43.32,1.83"""),
    "table_st05_ratios_by_group.csv": "\n".join(
        ["group,n,larger_baseline,larger_baseline_aw,larger_2050,faster,n_faster"]
        + [f"{g},4,{1.646 + i / 1000},1.431,1.533,{2.457 + i / 1000},3"
           for i, g in enumerate(["Global", "Africa", "Non-Africa", "Low_income",
                                  "LowerMiddle_income", "UpperMiddle_income", "High_income",
                                  "A_Tropical", "B_Arid", "C_Temperate", "D_Cold", "E_Polar"])]
    ) + "\n",
    "table_st07_severe_undercapture_2050_display.csv": _csv("""
        iso3,country_name,income_group,climate_zone,pop_2050_m,urban_pop_2050_fixed_2024_m,u_norm_2050,severe_2050,above_ssp_range,urban_pop_2050_projected_share_m
        BBB,Bland,LowerMiddle_income,A_Tropical,214.66,88.51,0.2873,Yes,Yes,127.29
        AAA,Aland,Low_income,B_Arid,4.0,2.0,0.3402,Yes,No,3.0"""),
    "table_st07_severe_undercapture_2050.csv": _csv("""
        iso3,country_name,income_group,urbanization_stage,climate_zone,is_africa,obs_baseline_pp,fcast_baseline_pp,obs_2050_pp,fcast_2050_pp,u_norm_2050,pct_captured_2050,ssp_range_status
        AAA,Aland,Low_income,low urbanization stage,B_Arid,True,0.1,0.05,0.4,0.13,0.3402,34.0,within
        BBB,Bland,LowerMiddle_income,high urbanization stage,A_Tropical,False,0.2,0.05,0.4,0.11,0.2873,28.7,beyond"""),
    "table_st08_severity_vs_ssp_range.csv": _csv("""
        capture_class_2050,above,within,below,row_total
        severe,1,0,0,1
        moderate,1,1,0,2
        adequate,0,0,1,1
        column_total,2,1,1,4"""),
    "table_st08_severity_vs_ssp_range_countries.csv": _csv("""
        wb_a3,ssp_range_status,obs_2050,ssp_min,ssp_max,severity,u_norm_2050,obs_baseline,fcast_baseline
        AAA,Beyond,0.4,0.1,0.2,Severe,0.3,0.1,0.05"""),
    "table_st09_africa_dispersion_display.csv": _frame_csv(
        pd.DataFrame(ST9_ROWS, columns=["quantity", "value"])),
    "table_st09_africa_dispersion_summary.csv": _csv("""
        metric,n,median,q25,q75,iqr,min,max,mean,sd
        R_c (obs_2050 / SSP upper bound),2,1.392,1.041,2.234,1.193,0.413,53.348,2.725,7.213
        log2 R_c,2,0.477,0.057,1.159,1.102,-1.275,5.737,0.644,1.094"""),
    "table_st09_africa_dispersion_positions.csv": _csv("""
        iso3,country_name,income_group,urbanization_stage,climate_zone,obs_2050_pp,ssp_upper_bound_pp,R_c,log2_R_c,ssp_range_status
        AAA,Aland,Low_income,low urbanization stage,A_Tropical,4.0,2.0,2.0,1.0,beyond"""),
    "table_st13_threshold_sweep.csv": "\n".join(
        ["threshold_pct,main_n,main_N,main_share_pct,full_n,full_N,full_share_pct,delta_pp"]
        + [f"{t},{n},4,{25.0 * n},{n + 1},5,{20.0 * (n + 1)},{25.0 * n - 20.0 * (n + 1)}"
           for t, n in ((2, 4), (5, 3), (10, 3), (20, 2), (30, 1), (50, 1))]) + "\n",
    "table_st16_wilson_intervals.csv": _csv("""
        headline,subset,k,n,point_pct,ci_lo_pct,ci_hi_pct,source
        Beyond-SSP5 share,Main analysis set (N = 4),2,4,50.0,15.0,85.0,country_table.csv (beyond_high == True)
        Severe (projection captures < 50 % at 2050),Main analysis set (N = 4),1,4,25.0,4.6,69.9,country_table.csv (fct_2050 / obs_2050 < 0.5)
        Severe ∩ Beyond / Severe (nesting),Severe (n = 1),1,1,100.0,20.7,100.0,country_table.csv (severe & beyond_high)
        Severe ∩ Beyond / Beyond (reverse nesting),Beyond (n = 2),1,2,50.0,9.5,90.5,country_table.csv (severe & beyond_high)
        Africa beyond-SSP5,African countries (N = 2),1,2,50.0,9.5,90.5,country_table.csv (is_africa & beyond_high)"""),
    "table_st17_capture_class_transitions.csv": _csv("""
        class_2020,severe,moderate,adequate,row_total_2020
        severe,1,0,0,1
        moderate,0,2,0,2
        adequate,0,0,1,1
        col_total_2050,1,2,1,4"""),
    "table_st17_urban_population_by_class.csv": _csv("""
        capture_class,n_2020,urban_pop_2020_billion,n_2050,urban_pop_2050_billion
        severe,1,0.5514123456789012,1,0.8447
        moderate,2,2.9774,2,3.4285
        adequate,1,0.9875,1,1.017
        total,4,4.516312345678901,4,5.2902"""),
    "table_st20_leave_product_out_counts.csv": _csv("""
        variant,n,above,within,below,above_overlap_with_baseline,lost_from_baseline_above,gained_vs_baseline_above,n_status_flips,africa_above,africa_n
        baseline,4,2,1,1,2,0,0,0,1,2
        A_obs_leaveout,4,3,1,0,2,0,1,1,2,2
        B_fct_leaveout,4,2,2,0,1,1,1,2,1,2
        C_joint,4,4,0,0,2,0,2,2,2,2"""),
    "table_st20_leave_product_out_flips.csv": _csv("""
        wb_a3,country_name,is_africa,status_baseline,status_A_obs_leaveout,status_B_fct_leaveout,status_C_joint,flip_A_obs_leaveout,flip_B_fct_leaveout,flip_C_joint
        AAA,Aland,True,within,above,within,above,True,False,True"""),
    "table_st21_exceedance_by_group.csv": "\n".join(
        ["block,group,n,pp_gap_median,R_c_median,log2_R_c_median,pct_beyond,"
         "kw_p_pp_gap,kw_p_R_c"]
        + [f"{b},{g},2,{0.0745 - i / 100},{1.5523 + i / 100},0.634,76.0,"
           f"{0.17555912 + i / 1000},{0.0021453 / (i + 1)}"
           for i, (b, g) in enumerate(ST21_ROWS)]) + "\n",
    "table_st22_effective_n_wilson.csv": _csv("""
        headline,k,n,share_pct,wilson_lo_nominal,wilson_hi_nominal,n_eff,wilson_lo_effn,wilson_hi_effn,halfwidth_inflation
        Above SSP range 2050,2,4,50.0,15.0,85.0,2.8,10.0,90.0,1.2
        Severe under-capture 2050,1,4,25.0,4.6,69.9,2.8,3.0,75.0,1.2
        P(above SSP range | severe),1,1,100.0,20.7,100.0,0.7,10.0,100.0,1.24
        Africa above SSP range,1,2,50.0,9.5,90.5,1.4,5.0,95.0,1.2"""),
}

SD_FILES = {
    "country_table.csv": "wb_a3\nAAA\n",
    "ed05_driver_decomposition.csv": "\n".join(
        ["model,quantity,value"]
        + [f"A_builtup_level,{q},{v}" for q, v in (("income", 52.5), ("climate", 28.0),
                                                   ("baseline", 19.6), ("R2", 0.1715))]
        + [f"B_urban_pop_share,{q},{v}" for q, v in (("urban_pop_share", 73.1), ("income", 18.4),
                                                       ("climate", 8.5), ("R2", 0.3622))]
        + [f"separability,{q},{v}" for q, v in (("VIF_max", 4.35), ("GVIF_income_sqrt2df", 1.15),
                                                ("GVIF_climate_sqrt2df", 1.07),
                                                ("CramersV_income_climate", 0.312))]
        + [f"conditional_independence,{q},{v}" for q, v in (
            ("income_block_p_inc_clim", 0.0002), ("income_block_p_plus_level", 0.0056),
            ("income_block_p_plus_share", 0.198), ("share_p_given_inc_clim", 7.4e-11))]) + "\n",
    # shaped like the real file: text settings between the numbers
    "table_st06_driver_diagnostics.csv": "\n".join(
        ["block,quantity,value"]
        + [f"moran_resid,{q},{v}" for q, v in (("I_knn6", 0.1843), ("p_perm_two_knn6", 0.001),
                                               ("n_effective_approx", 121.9))]
        + ["refit_region_cluster,share_z_p,0.0189",
           "refit_region_cluster,p_method,wild_cluster_restricted_bootstrap_webb_B9999_seed20260930"]
        + [f"refit_spatial_filter,{q},{v}" for q, v in (
            ("share_z_p", 2.9e-10), ("shap_basis", "mem_conditional"), ("shap_share_pct", 61.6),
            ("shap_income_pct", 24.8), ("shap_climate_pct", 13.6))]
        + ["model,weights,knn6_rowstd_equalarea_largest_polygon_centroids"]) + "\n",
    "ed05_model_tests.csv": _csv("""
        model,F,df1,df2,P,R2,n
        A_builtup_level,5.0,7.0,169.0,3.6e-05,0.1715,177
        B_urban_pop_share,13.7,7.0,169.0,5.4e-14,0.3622,177"""),
    "ed03_night_lights_summary.csv": _ntl_summary(),
    "ed03_night_lights_by_country.csv": _frame_csv(pd.DataFrame(
        [dict(zip(NTL_COUNTRY_COLUMNS,
                  [c, f"Country {c}", "Low_income", "A_Tropical", 0.001 * (i + 1), 0.02, 0.021,
                   0.3, 0.04, 0.2, 2.0, 2.4, 2.2, 1.5, 4.0, i < 2, False, i >= 2,
                   "above" if i < 2 else "within", i == 3, i == 3, 1e6]))
         for i, c in enumerate(["AAA", "BBB", "CCC", "DDD"])])),
    "ed03_night_lights_li2026_comparison.csv": _csv("""
        block,item,n,quantity,value
        meta,sha256:0123456789abcdef,4,country_frame_sha256,
        coverage,all,4,n_matched,4
        agreement,all,4,pearson_r,0.887
        agreement,all,4,pearson_p,3.1e-60
        agreement,all,4,spearman_rho,0.902
        agreement,all,4,spearman_p,1.9e-63
        agreement,all,4,sign_agreement_share,0.89
        by_class,above,2,median_li_net_pct,23.9
        by_class,within,2,median_li_net_pct,1.1
        by_class,below,0,median_li_net_pct,
        by_class,not_above,2,median_li_net_pct,1.1
        by_class,above_vs_not_above,4,mannwhitney_p,1.9e-05
        dimmer,DDD,1,li_net_pct,-32.8
        dimmer,DDD,1,li_gradual_pct,-19.5
        dimmer,DDD,1,li_abrupt_pct,-13.3
        dimmer,DDD,1,gradual_rank_high_income,2
        high_income,all,1,share_gradual_negative,0.42
        high_income,all,1,median_li_gradual_pct,1.8"""),
    "ed02_extrapolation_robustness.csv": _csv("""
        anchor,slope_window,slope_method,is_canonical,above_pct,above_pop_B,africa_pct,severe_n,n_anchor_products,anchor_products
        2014-2018,2000-2020,Theil-Sen ★,False,79.66,7.81,81.13,74,5,C3S;GHSL;GISA;GISD30;GLCFCS
        2014-2018,2000-2020,OLS,False,80.23,7.81,81.13,75,5,C3S;GHSL;GISA;GISD30;GLCFCS
        2018-2020 ★,2010-2020 ★,Theil-Sen ★,True,79.10,7.94,79.25,70,5,C3S;GHSL;GISA;GISD30;GLCFCS
        2018-2020 ★,2010-2020 ★,OLS,False,80.23,7.96,83.02,71,5,C3S;GHSL;GISA;GISD30;GLCFCS"""),
    "ed02_matched_composition.csv": _csv("""
        anchor,slope_window,slope_method,above_pct,above_pop_B,africa_pct,severe_n,n_anchor_products,anchor_products
        2017-2019,2010-2020 ★,Theil-Sen ★,85.9,8.2,86.8,85,3,C3S;GISA;GLCFCS
        2018-2020 ★,2010-2020 ★,Theil-Sen ★,84.7,8.1,84.9,80,3,C3S;GISA;GLCFCS"""),
    "ed05_builtform_control.csv": "\n".join(
        ["model,quantity,value"]
        + [f"builtform_robustness,{q},{v}" for q, v in (
            ("N", 177.0), ("trop_BV_median", 0.128), ("other_BV_median", 0.212),
            ("apath_BV_MWU_p", 0.0004), ("apath_BH_MWU_p", 0.6271),
            ("R2_share_inc_clim", 0.3622), ("R2_plus_builtform", 0.3747), ("delta_R2_pp", 1.24),
            ("wald_F_hc3", 3.341), ("wald_F_hc3_df1", 1.0), ("wald_F_hc3_df2", 168.0),
            ("wald_F_hc3_p", 0.0693),
            ("partial_rho_form_unorm_given_stage", 0.219), ("partial_p", 0.0036),
            ("arid_vs_tropical_beta", 0.09), ("arid_vs_tropical_p", 0.0459),
            ("VIF_builtform", 1.48))]) + "\n",
    "table_st15_growth_window_sensitivity.csv": _frame_csv(pd.DataFrame([
        {"wb_a3": c, "GR1_canonical": g1, "GR2_short": g1, "GR3_long_obs": g1, "GR4_endpoint": g1,
         "GR5_median_then_slope": g5, "slope_obs_mts": s, **GR_COLUMNS}
        for c, g1, g5, s in (("AAA", 0.4, 0.5, 0.001), ("BBB", 0.2, -0.3, -0.001),
                             ("CCC", 1.5, 0.0, -0.002), ("DDD", np.nan, 2.0, 0.003))])),
    "ed04_baseline_calibration_by_country.csv": _csv("""
        scheme,n_above_SSP5,share_above_SSP5_pct,pop_above_SSP5_B,n_severe_2050,pop_severe_2050_B
        uncalibrated,2,50.0,1.5,1,0.5
        global,1,25.0,0.7,0,0.0
        income,1,25.0,0.6,1,0.2
        isotonic,0,0.0,0.0,0,0.0"""),
    "ed04_calibration_params.csv": _csv("""
        scheme,group,left_out,n_fit,alpha,beta,support_min,support_max,n_above,share_above_pct,pop_above_B,n_heldout,n_heldout_above,n_heldout_above_full_fit
        global,all,none,4,0.00559,1.0736,,,1,25.0,0.7,,,
        global,all,Asia,3,0.006,1.07,,,1,25.0,0.7,1,0,1
        income,Low_income,none,2,0.001,1.2,,,,,,,,
        isotonic,all,none,4,,,5.58e-05,0.4332,,,,,,"""),
}

STATIC_FILES = {
    "st10_satellite_products.csv": "#,Product,Native temporal range\n1,C3S Land Cover,1992–2023\n",
    "st11_projection_datasets.csv": "#,Family,Native urban encoding\n1,CHEN,\"7-class LULC, urban = class 6\"\n",
    "st23_ensemble_definitions.csv": "Analysis,Families,SSP treatment,Urban-land summary\n"
                                     "Fig. 3 baseline and growth,Five,SSP2,2020 projected baseline\n",
}

# Source data for Supplementary Note 1, not a Supplementary Table: a table workbook for it left
# in an output folder by an earlier build is stale.
AGGREGATION_WORKBOOK = "table_st24_ssp_aggregation.xlsx"


def _captions(keys) -> str:
    return "# Supplementary Table captions\n\nIntro.\n" + "".join(
        f"\n## {k}. Title of table {k}\n\nFirst caption paragraph of {k}.\n\n"
        f"Second paragraph of {k}.\n" for k in keys)


def _home(run: Path, name: str) -> Path:
    """Folder of a fixture input in the run tree: the stage that writes it."""
    if name == "country_table.csv" or name.startswith("table_st15_"):
        return run / "06_country_table"
    if name.startswith("ed0"):
        return run / "07_figures" / "source_data"
    return run / "08_tables"


def _write_run(run: Path, static: Path) -> tuple[Path, Path]:
    for name, text in (SD_FILES | SI_FILES).items():
        folder = _home(run, name)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8")
    static.mkdir(parents=True, exist_ok=True)
    for name, text in STATIC_FILES.items():
        (static / name).write_text(text, encoding="utf-8")
    master = _home(run, "country_table.csv") / "country_table.csv"
    os.utime(master, (master.stat().st_atime, master.stat().st_mtime - 60))
    return run / "08_tables", run / "07_figures" / "source_data"


@pytest.fixture()
def builder(tmp_path, monkeypatch):
    """The builder pointed at a complete synthetic run in tmp_path/run."""
    mod = _load("01_build_workbooks", BUILDER)
    run, static = tmp_path / "run", tmp_path / "static"
    si, _ = _write_run(run, static)
    captions = static / "st_captions.md"
    captions.write_text(_captions([s.key for s in mod.st.TABLES]), encoding="utf-8")
    monkeypatch.setattr(mod, "OUT_ROOT", run)
    monkeypatch.setattr(mod, "STATIC_DIR", static)
    monkeypatch.setattr(mod, "CAPTIONS", captions)
    monkeypatch.setattr(mod, "DEFAULT_OUT", si / "xlsx")
    monkeypatch.setattr(mod, "GATE", GATE)
    monkeypatch.setattr(mod, "MIRROR_HOMES", ())   # never the real homes in a test
    return mod


def _si(tmp_path: Path) -> Path:
    return tmp_path / "run" / "08_tables"


def _sd(tmp_path: Path) -> Path:
    return tmp_path / "run" / "07_figures" / "source_data"


def _edit(path: Path, fn) -> None:
    """Rewrite a fixture CSV through fn(frame) -> frame."""
    fn(pd.read_csv(path, float_precision="round_trip")).to_csv(path, index=False)


def _sheet(path: Path, name: str) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=name)


def _readme(path: Path) -> list:
    wb = load_workbook(path, read_only=True)
    try:
        return [r[0] for r in wb["README"].iter_rows(values_only=True)]
    finally:
        wb.close()


RAW_KEY = re.compile(r"_income\b|_urban\b|\b[A-E]_(?:Tropical|Arid|Temperate|Cold|Polar)\b")


def _nothing_written(out: Path) -> bool:
    return not out.exists() or not list(out.iterdir())


def _st12_li_frames(dimmers=("DDD",), flagged=("DDD",), n_matched=4):
    """A Li comparison and the ST12 country table it must agree with."""
    codes = ["AAA", "BBB", "CCC", "DDD"]
    countries = pd.DataFrame({"wb_a3": codes, "country_name": [f"Country {c}" for c in codes],
                              "sig_dimmer": [c in flagged for c in codes]})
    rows = [("meta", "sha256:0123456789abcdef", 4, "country_frame_sha256", np.nan),
            ("coverage", "all", 4, "n_matched", n_matched),
            ("agreement", "all", 4, "pearson_r", 0.9),
            ("by_class", "above", 2, "median_li_net_pct", 20.0),
            ("high_income", "all", 1, "share_gradual_negative", 0.5)]
    rows += [("dimmer", c, 1, "li_net_pct", -10.0) for c in dimmers]
    return pd.DataFrame(rows, columns=["block", "item", "n", "quantity", "value"]), countries


class TestSt12LiSheet:
    """The Li et al. 2026 sheet agrees with the ST12 country table."""

    @pytest.fixture(scope="class")
    def st(self):
        return _load("01_build_workbooks", BUILDER).st

    def test_a_comparison_without_dimmers_is_valid(self, st):
        sheet = st.st12_li(*_st12_li_frames(dimmers=(), flagged=()))
        assert "Significant NTL decline" not in set(sheet["Comparison"])
        assert "Coverage" in set(sheet["Comparison"])

    def test_the_comparison_must_cover_every_country(self, st):
        with pytest.raises(KeyError, match="n_matched"):
            st.st12_li(*_st12_li_frames(n_matched=3))

    def test_its_dimmers_must_be_the_flagged_countries(self, st):
        with pytest.raises(KeyError, match="dimmer"):
            st.st12_li(*_st12_li_frames(dimmers=("DDD",), flagged=("CCC", "DDD")))


class TestBuilderLayout:

    def test_every_workbook_is_written(self, builder, tmp_path):
        written = builder.main(["--out-dir", str(tmp_path / "out")])
        assert sorted(p.name for p in written) == sorted(s.file for s in builder.st.TABLES)
        assert len(written) == 23

    def test_one_workbook_per_supplementary_table_and_none_for_the_aggregation_rule(
            self, builder):
        specs = builder.st.TABLES
        assert [s.key for s in specs] == [str(k) for k in range(1, 24)]
        assert AGGREGATION_WORKBOOK not in {s.file for s in specs}
        assert not [rel for s in specs for rel in s.inputs.values() if "ssp_aggregation" in rel]

    def test_workbook_names_carry_their_table_number(self, builder):
        from urban_land_projections import pipeline_config as cfg
        files = [s.file for s in builder.st.TABLES]
        assert files == list(cfg.WORKBOOK_NAMES)
        for spec in builder.st.TABLES:
            assert re.fullmatch(rf"table_st{int(spec.key):02d}_[a-z0-9_]+\.xlsx", spec.file), spec.file

    def test_readme_first_then_primary_and_display_titles_everywhere(self, builder, tmp_path):
        for path in builder.main(["--out-dir", str(tmp_path / "out")]):
            wb = load_workbook(path, read_only=True)
            names = wb.sheetnames
            wb.close()
            assert names[:2] == ["README", "★ Primary table"], path.name
            for sheet in names[1:]:
                headers = [str(h) for h in _sheet(path, sheet).columns]
                assert not [h for h in headers if "_" in h], (path.name, sheet, headers)
            primary = _sheet(path, "★ Primary table")
            text = primary.select_dtypes(exclude="number").astype(str)
            assert not text.apply(lambda c: c.str.contains(RAW_KEY)).any().any(), path.name

    def test_readme_carries_the_title_and_caption(self, builder, tmp_path):
        out = tmp_path / "out"
        builder.main(["--out-dir", str(out), "--tables", "4"])
        lines = _readme(out / "table_st04_demand_allocation.xlsx")
        assert lines[0] == "Supplementary Table 4 — Title of table 4"
        assert "First caption paragraph of 4." in lines
        assert "Second paragraph of 4." in lines
        assert "Values are as stored in the source CSV files under data/derived/; number " \
               "formats round them for display only." in lines
        assert any(str(x).startswith("Producer scripts: 08_tables/"
                                     "04_st04_demand_allocation.py") for x in lines)
        assert any(str(x).startswith("Built by 09_supplementary_data/"
                                     "01_build_workbooks.py on ") for x in lines)
        # the ZHANG and HUANG base-year rules, after the caption
        notes = [x for x in lines if str(x).startswith("Note: ")]
        assert len(notes) == 1
        assert "ZHANG has no 2020 layer, so its first projection year is 2030" in notes[0]
        assert "observed level in 2030" in notes[0] and "HUANG" in notes[0]
        sheets_at = next(i for i, x in enumerate(lines) if str(x).startswith("Sheets: "))
        assert lines.index("Second paragraph of 4.") < lines.index(notes[0]) < sheets_at

    def test_static_readme_names_the_static_source_folder(self, builder, tmp_path):
        """ST10, ST11 and ST23 are built from data/static/, and their README says so."""
        paths = builder.main(["--out-dir", str(tmp_path / "out"), "--tables", "10,11,23"])
        assert len(paths) == 3
        for path in paths:
            lines = _readme(path)
            assert "Values are as stored in the source CSV files under data/static/; number " \
                   "formats round them for display only." in lines, path.name
            assert not [x for x in lines if "data/derived/" in str(x)], path.name

    def test_the_real_captions_cover_every_table(self, builder):
        caps = builder.read_captions(REPO / "data" / "static" / "st_captions.md")
        assert [s.key for s in builder.st.TABLES] == list(caps)
        assert all(title and paras for title, paras in caps.values())

    def test_a_caption_heading_without_a_table_number_stops(self, builder, tmp_path):
        """A section such as the SI docx's "Supplementary Table [n]" must not run
        on into the caption of the table before it."""
        path = tmp_path / "captions.md"
        path.write_text(_captions(["22"]) + "\n## [n]. Sensitivity to the SSP aggregation "
                        "rule\n\nCaption of the dropped table.\n", encoding="utf-8")
        with pytest.raises(SystemExit, match=re.escape("## [n]. Sensitivity")):
            builder.read_captions(path)

    def test_the_st15_caption_states_the_gr2_families(self, builder):
        """All GR variants use the five families with a 2020 value."""
        text = " ".join(builder.read_captions(REPO / "data" / "static" / "st_captions.md")["15"][1])
        assert "Huang is excluded" not in text
        assert "five families that report a 2020 value (CHEN, GAO, HE, HOU and LI" in text
        assert "for GAO and LI, which report every ten years" in text and "(CHEN, HE and HOU)" not in text

    def test_the_real_static_inventories_build(self, builder):
        for key, n_rows in (("10", 14), ("11", 7)):
            spec = next(s for s in builder.st.TABLES if s.key == key)
            frames = {a: pd.read_csv(REPO / "data" / "static" / rel)
                      for a, rel in spec.inputs.items()}
            assert len(spec.build(frames).primary) == n_rows


class TestBuilderValues:
    """Each ★ Primary table equals its producer CSV (display titles, values as stored)."""

    @pytest.fixture()
    def out(self, builder, tmp_path):
        out = tmp_path / "out"
        builder.main(["--out-dir", str(out)])
        return out

    @staticmethod
    def _src(name: str) -> pd.DataFrame:
        return pd.read_csv(io.StringIO((SI_FILES | SD_FILES)[name]), float_precision="round_trip")

    def test_st1_and_its_billion_row_format(self, out):
        path = out / "table_st01_classification_bootstrap.xlsx"
        p = _sheet(path, "★ Primary table")
        src = self._src("table_st01_band_summary.csv")
        full = src[(src["variant"] == "full")].head(5)
        assert p["Metric"].tolist()[0] == "Countries above SSP range"
        for title, col in (("Point estimate", "point"), ("Bootstrap median", "median"),
                           ("2.5th percentile", "p2_5"), ("97.5th percentile", "p97_5")):
            # Excel keeps 15-16 significant digits (the fixture has a 17-digit value)
            assert p[title].tolist() == pytest.approx(full[col].tolist(), rel=1e-15)
        ws = load_workbook(path)["★ Primary table"]
        assert ws["B6"].number_format == "0.00"      # population row, found by its label
        assert ws["B2"].number_format == "General"

    def test_st2_names_its_design(self, out):
        p = _sheet(out / "table_st02_backtest.xlsx", "★ Primary table")
        assert set(p["Back-test design"]) == {"10-year horizon (fit 2000–2010, hold-out 2011–2020)"}
        assert set(p["Aggregation variant"]) == {"Ensemble-median series"}
        assert p["Income group"].tolist() == ["Overall", "Low income", "Lower-middle income",
                                              "Upper-middle income", "High income"]
        assert p["Over-predicted"].tolist() == [3, 1, 1, 0, 1]
        assert p["Median final-year error (pp)"].iloc[0] == 0.0805184

    def test_st3(self, out):
        p = _sheet(out / "table_st03_calibration_survivors.xlsx", "★ Primary table")
        src = self._src("table_st03_calibration_survivors.csv")
        assert p["World Bank country code"].tolist() == src["iso3"].tolist()
        assert p["Residual gap, minimum across schemes (pp)"].tolist() == src["gap_min_pp"].tolist()
        assert p["Income group"].tolist() == ["Upper-middle income", "High income"]

    def test_st4_holds_the_ssp_medians_as_stored(self, out):
        path = out / "table_st04_demand_allocation.xlsx"
        p = _sheet(path, "★ Primary table")
        src = self._src("table_st04_family_budget.csv")
        assert p["Family"].tolist() == FAMILIES
        assert p["Global budget ratio (2050)"].tolist() == pytest.approx(
            src["budget_ratio_F_over_O"].tolist(), rel=1e-15)
        assert np.isnan(p.set_index("Family").at["HUANG", "Baseline ratio"])
        wb = load_workbook(path)
        assert wb["★ Primary table"]["B2"].number_format == "0.00"   # display only
        assert wb["★ Primary table"]["B2"].value == 0.6250555848813025

    def test_st5_group_labels(self, out):
        p = _sheet(out / "table_st05_ratios_by_group.xlsx", "★ Primary table")
        assert p["Group"].tolist()[:4] == ["Global", "Africa", "Non-Africa", "Low income"]
        assert p["Group"].tolist()[-1] == "Polar (E)"
        assert p["Growth ratio"].tolist() == pytest.approx(
            self._src("table_st05_ratios_by_group.csv")["faster"].tolist(), rel=1e-15)

    def test_st6_values_and_numeric_spatial_panel(self, out):
        path = out / "table_st06_driver_diagnostics.xlsx"
        v = _sheet(path, "★ Primary table").set_index(["Model", "Diagnostic"])["Value"]
        assert v[("Model A", "Shapley R² share, income (%)")] == 52.5
        assert v[("Model A", "P (F test)")] == 3.6e-05
        assert v[("Model B", "F statistic")] == 13.7
        assert v[("Model B", "Effective sample size, n (1 − I) / (1 + I)")] == 121.9
        assert v[("Income + climate", "Income-block P (joint F test)")] == 0.0002
        assert len(v) == 32
        sp = _sheet(path, "Spatial diagnostics").set_index("Quantity")
        assert sp.at["I_knn6", "Value"] == 0.1843 and pd.isna(sp.at["I_knn6", "Setting"])
        assert pd.isna(sp.at["p_method", "Value"])
        assert sp.at["p_method", "Setting"].startswith("wild_cluster")
        ws = load_workbook(path)["Spatial diagnostics"]
        assert isinstance(ws["C2"].value, float)                     # stored as numbers

    def test_st7_st8_st9(self, out):
        p7 = _sheet(out / "table_st07_severe_undercapture_2050.xlsx", "★ Primary table")
        assert p7["Country"].tolist() == ["Bland", "Aland"]
        assert p7["Population 2050 (million)"].tolist() == [214.66, 4.0]
        assert p7["Income group"].tolist() == ["Lower-middle", "Low"]
        v7 = _sheet(out / "table_st07_severe_undercapture_2050.xlsx", "Country values")
        assert v7["SSP-range status 2050"].tolist() == ["within", "above"]
        p8 = _sheet(out / "table_st08_severity_vs_ssp_range.xlsx", "★ Primary table")
        assert p8["Projection-capture class in 2050"].tolist()[-1] == "Column total"
        assert p8["Above the SSP range"].tolist() == [1, 1, 0, 2]
        c8 = _sheet(out / "table_st08_severity_vs_ssp_range.xlsx", "Country classification")
        assert c8["Projection-capture class 2050"].tolist() == ["Severe under-capture"]
        p9 = _sheet(out / "table_st09_africa_dispersion.xlsx", "★ Primary table")
        assert p9["Value"].tolist() == [v for _, v in ST9_ROWS]
        s9 = _sheet(out / "table_st09_africa_dispersion.xlsx", "Dispersion summary")
        assert s9["Metric"].tolist() == ["SSP-upper-bound ratio, Rc", "log2 Rc"]

    def test_st12_presents_ed03s_summary(self, out):
        path = out / "table_st12_night_lights_growth.xlsx"
        t = _sheet(path, "★ Primary table").set_index(["Country set", "Country group"])
        full = t.loc[("All countries", "All countries")]
        assert full["Countries (n)"] == 4
        assert full["Pearson r, urban land fraction vs NTL slope"] == 0.459
        assert full["NTL-to-urban growth ratio"] == pytest.approx(4.40 / 1.61)
        above = t.loc[("All countries", "Above SSP range")]
        assert (above["Countries (n)"], above["NTL growth (% per year)"]) == (2, 5.15)
        ratio = t.loc[("All countries", "Above / not above")]
        assert ratio["NTL growth (% per year)"] == pytest.approx(5.15 / 1.07)
        led = t.loc[("LED-retrofit dimmers excluded", "All countries")]
        assert (led["Countries (n)"], led["Pearson r, urban land fraction vs NTL slope"]) == (3, 0.493)
        stats = _sheet(path, "All statistics").set_index(["Country set", "Quantity"])["Value"]
        key = ("All countries", "Ratio of medians, above / not above SSP range, relative NTL "
                                "growth (% per year), fitted 2014 NTL level")
        assert stats[key] == pytest.approx(5.15 / 1.07)
        country = _sheet(path, "Country data")
        assert not [c for c in country.columns if "Li et al." in c]
        li = _sheet(path, "Li et al. 2026 comparison")
        assert not li.astype(str).apply(lambda c: c.str.contains("sha256")).any().any()
        v = li.set_index(["Comparison", "Country or group", "Quantity"])["Value"]
        assert v[("Agreement with relative NTL growth", "Matched countries", "Pearson r")] == 0.887
        assert v[("By SSP-range class", "Above SSP range",
                  "Median net radiance change 2014–2022 (% of 2014 radiance)")] == 23.9
        assert v[("Significant NTL decline", "Country DDD (DDD)",
                  "Gradual-change part 2014–2022 (% of 2014 radiance)")] == -19.5
        assert v[("Significant NTL decline", "Country DDD (DDD)",
                  "Rank of the gradual-change part among high-income countries "
                  "(1 = largest decline)")] == 2

    def test_st13_st14(self, out):
        p13 = _sheet(out / "table_st13_threshold_sweep.xlsx", "★ Primary table")
        assert p13["Baseline-mismatch threshold (±%)"].tolist() == [2, 5, 10, 20, 30, 50]
        path = out / "table_st14_extrapolation_robustness.xlsx"
        p14 = _sheet(path, "★ Primary table")
        assert p14["Trend estimator"].tolist() == ["OLS (ordinary least squares)"] * 2 + ["Theil–Sen"] * 2
        assert p14["Baseline window"].tolist() == ["2014–2018", "2018–2020", "2014–2018", "2018–2020"]
        assert p14["Adopted specification"].tolist() == [False, False, False, True]
        assert p14["Severe-under-capture countries 2050 (n)"].tolist() == [75, 71, 74, 70]
        assert set(p14["Baseline products (n)"]) == {5}
        c14 = _sheet(path, "Fixed baseline products")
        assert c14["Baseline products"].tolist() == ["C3S;GISA;GLCFCS"] * 2

    def test_st19_rows_and_generated_notes(self, out):
        p = _sheet(out / "table_st19_builtform_control.xlsx", "★ Primary table")
        t = p.set_index("Diagnostic")
        assert len(p) == 17
        assert t.at["HC3 Wald F test P", "Value"] == 0.0693
        assert t.at["HC3 Wald F test P", "Note"] == "not significant at P < 0.05"
        assert t.at["Arid vs tropical P (HC3)", "Value"] == 0.0459
        assert t.at["Partial Spearman P", "Note"] == "significant at P < 0.05"
        assert t.at["Model R², urban population share + income + climate", "Value"] == 0.3622
        assert "(m³ per m² of settlement area)" in p["Diagnostic"].iloc[1]

    def test_st15_summary_and_sign_check(self, out):
        path = out / "table_st15_growth_window_sensitivity.xlsx"
        t = _sheet(path, "★ Primary table").set_index("Growth-rate specification")
        # docx column order: median, Q25, Q75, share with GR < 1 (k/n), mean
        assert list(t.columns) == ["Median GR", "25th percentile", "75th percentile",
                                   "Share with GR < 1 (%)", "Countries with GR < 1 (n)",
                                   "Countries with a defined GR (n)", "Mean GR"]
        gr1 = t.loc["GR1: 2010–2020 observed; 2020–2050 projection"]
        assert gr1["Countries with a defined GR (n)"] == 3
        assert gr1["Median GR"] == 0.4 and gr1["Countries with GR < 1 (n)"] == 2
        mts = t.loc["Median-then-slope"]
        assert mts["Countries with a defined GR (n)"] == 4 and mts["Countries with GR < 1 (n)"] == 3
        s = _sheet(path, "Median-then-slope sign check").set_index("Countries")
        assert s.at["Positive observed median-series slope", "Countries with a defined GR (n)"] == 2
        assert s.at["Non-positive observed median-series slope", "Negative GR (n)"] == 1
        assert s.at["Non-positive observed median-series slope", "Zero GR (n)"] == 1

    def test_st16_has_five_rows(self, out):
        p = _sheet(out / "table_st16_wilson_intervals.xlsx", "★ Primary table")
        assert p["Quantity"].tolist() == [
            "Countries above SSP range", "Severe-under-capture countries",
            "Above SSP range among severe-under-capture countries",
            "Severe under-capture among above-range countries",
            "African countries above SSP range"]
        assert p["Denominator"].tolist() == [
            "Main analysis set (N = 4)", "Main analysis set (N = 4)",
            "Severe-under-capture countries (n = 1)", "Above-range countries (n = 2)",
            "African countries (N = 2)"]
        src = self._src("table_st16_wilson_intervals.csv")
        assert p["Wilson 95% CI, upper (%)"].tolist() == src["ci_hi_pct"].tolist()

    def test_st17_to_st22(self, out):
        p17 = _sheet(out / "table_st17_capture_class_transitions.xlsx", "★ Primary table")
        assert p17["Row total"].tolist() == [1, 2, 1, 4]
        pop = _sheet(out / "table_st17_capture_class_transitions.xlsx",
                     "Urban population by class")
        src17 = self._src("table_st17_urban_population_by_class.csv")
        assert pop["Projection-capture class"].tolist() == [
            "Severe under-capture", "Moderate under-capture", "Adequate capture",
            "All countries"]
        assert pop["Urban population 2020 (billion)"].tolist() == pytest.approx(
            src17["urban_pop_2020_billion"].tolist(), rel=1e-15)
        assert pop["Countries in 2050 (n)"].tolist() == [1, 2, 1, 4]
        assert any(str(x).startswith("Note: the urban populations by class are those of Fig. 4")
                   for x in _readme(out / "table_st17_capture_class_transitions.xlsx"))
        path18 = out / "table_st18_baseline_calibration.xlsx"
        p18 = _sheet(path18, "★ Primary table")
        assert p18["α"].tolist()[1] == 0.00559 and p18["β"].tolist()[1] == 1.0736
        assert np.isnan(p18["α"].iloc[0]) and np.isnan(p18["β"].iloc[2])
        par = _sheet(path18, "Calibration parameters")
        assert par["Left-out countries above, full fit (n)"].tolist()[1] == 1
        assert par["Calibration"].tolist() == ["Global affine", "Global affine",
                                               "Income-group affine", "Isotonic monotonic"]
        p20 = _sheet(out / "table_st20_leave_product_out.xlsx", "★ Primary table")
        assert p20["Above SSP range"].tolist() == [2, 3, 2, 4]
        p21 = _sheet(out / "table_st21_exceedance_by_group.xlsx", "★ Primary table")
        assert p21["Group"].tolist()[:5] == ["Low", "Lower-middle", "Upper-middle", "High", "Low"]
        src21 = self._src("table_st21_exceedance_by_group.csv")
        assert p21["Kruskal–Wallis P, Rc"].tolist() == pytest.approx(
            src21["kw_p_R_c"].tolist(), rel=1e-15)
        p22 = _sheet(out / "table_st22_effective_n_wilson.xlsx", "★ Primary table")
        assert p22["Effective n"].tolist() == [2.8, 2.8, 0.7, 1.4]


GATE_CASES = [  # (table, folder, file, row column, row key, value column, new value, gate label)
    ("1", "si", "table_st01_band_summary.csv", "metric", "n_above_global", "point", 3.0, "above"),
    ("1", "si", "table_st01_band_summary.csv", "metric", "n_within_global", "point", 2.0, "within"),
    ("1", "si", "table_st01_band_summary.csv", "metric", "n_below_global", "point", 0.0, "below"),
    ("1", "si", "table_st01_band_summary.csv", "metric", "n_above_africa", "point", 0.0, "Africa above"),
    ("8", "si", "table_st08_severity_vs_ssp_range.csv", "capture_class_2050", "column_total",
     "above", 3, "above"),
    ("8", "si", "table_st08_severity_vs_ssp_range.csv", "capture_class_2050", "column_total",
     "within", 2, "within"),
    ("8", "si", "table_st08_severity_vs_ssp_range.csv", "capture_class_2050", "column_total",
     "below", 0, "below"),
    ("8", "si", "table_st08_severity_vs_ssp_range.csv", "capture_class_2050", "column_total",
     "row_total", 5, "n"),
    ("9", "si", "table_st09_africa_dispersion_display.csv", "quantity",
     "Above the SSP range in 2050", "value", "2 of 2", "Africa above"),
    ("16", "si", "table_st16_wilson_intervals.csv", "headline", "Beyond-SSP5 share", "k", 3,
     "above k/n"),
    ("16", "si", "table_st16_wilson_intervals.csv", "headline", "Africa beyond-SSP5", "n", 3,
     "Africa k/n"),
    ("17", "si", "table_st17_capture_class_transitions.csv", "class_2020", "col_total_2050",
     "row_total_2020", 5, "n"),
    ("17", "si", "table_st17_urban_population_by_class.csv", "capture_class", "total",
     "n_2050", 5, "population n"),
    ("18", "sd", "ed04_baseline_calibration_by_country.csv", "scheme", "uncalibrated",
     "n_above_SSP5", 3, "uncalibrated above"),
    ("20", "si", "table_st20_leave_product_out_counts.csv", "variant", "baseline", "above", 3, "above"),
    ("20", "si", "table_st20_leave_product_out_counts.csv", "variant", "baseline", "within", 2, "within"),
    ("20", "si", "table_st20_leave_product_out_counts.csv", "variant", "baseline", "below", 0, "below"),
    ("20", "si", "table_st20_leave_product_out_counts.csv", "variant", "baseline", "africa_above", 0,
     "Africa above"),
    ("22", "si", "table_st22_effective_n_wilson.csv", "headline", "Above SSP range 2050", "k", 3,
     "above k/n"),
    ("22", "si", "table_st22_effective_n_wilson.csv", "headline", "Africa above SSP range", "n", 3,
     "Africa k/n"),
]


@pytest.mark.parametrize("key, folder, name, rcol, rkey, col, value, label", GATE_CASES,
                         ids=[f"ST{c[0]}-{c[5]}" for c in GATE_CASES])
def test_every_gate_cell_stops_the_build(builder, tmp_path, key, folder, name, rcol, rkey,
                                         col, value, label):
    path = _home(tmp_path / "run", name) / name
    _edit(path, lambda df: df.assign(**{col: df[col].where(df[rcol] != rkey, value)}))
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match=re.escape(f"ST{key} {label}:")):
        builder.main(["--out-dir", str(out), "--tables", key])
    assert _nothing_written(out)


OUTDATED = [  # (table, folder, file, edit, message) — inputs the current producers would not write
    ("16", "si", "table_st16_wilson_intervals.csv",
     lambda df: df[df["headline"] != "Severe ∩ Beyond / Beyond (reverse nesting)"], "ST16 headlines"),
    ("22", "si", "table_st22_effective_n_wilson.csv",
     lambda df: df.assign(share_pct=df["share_pct"] + 0.001), "unrounded 100 k / n"),
    ("21", "si", "table_st21_exceedance_by_group.csv",
     lambda df: df.assign(kw_p_R_c=df["kw_p_R_c"].round(4), kw_p_pp_gap=df["kw_p_pp_gap"].round(4)),
     "looks rounded to 4 decimals"),
    ("9", "si", "table_st09_africa_dispersion_summary.csv",
     lambda df: pd.concat([df, pd.DataFrame([{"metric": "SSP-range status counts (beyond / "
                                                        "within / below)", "n": 2}])]),
     "ST9 dispersion summary"),
    ("19", "sd", "ed05_builtform_control.csv",
     lambda df: df[df["quantity"] != "wald_F_hc3_p"], "wald_F_hc3_p"),
    ("4", "si", "table_st04_family_budget.csv",
     lambda df: df[df["family"] != "ZHANG"], "ZHANG"),
    ("14", "sd", "ed02_extrapolation_robustness.csv",
     lambda df: df.drop(columns=["n_anchor_products", "anchor_products"]), "n_anchor_products"),
    ("2", "si", "table_st02_flip_test.csv", lambda df: df.head(4), "ST2 flip test runs"),
    ("5", "si", "table_st05_ratios_by_group.csv",
     lambda df: df.assign(group=df["group"].replace("E_Polar", "F_Unknown")), "F_Unknown"),
    ("17", "si", "table_st17_urban_population_by_class.csv",
     lambda df: df[df["capture_class"] != "moderate"], "ST17 population classes"),
    ("17", "si", "table_st17_urban_population_by_class.csv",     # a missing gate row
     lambda df: df[df["capture_class"] != "total"], "== 'total': 0 rows"),
    ("17", "si", "table_st17_urban_population_by_class.csv",
     lambda df: df.assign(urban_pop_2050_billion=df["urban_pop_2050_billion"].where(
         df["capture_class"] != "severe", 0.9)), "do not add up to the total"),
]


@pytest.mark.parametrize("key, folder, name, edit, message", OUTDATED,
                         ids=[f"ST{c[0]}" for c in OUTDATED])
def test_outdated_or_unlabelled_input_stops_the_build(builder, tmp_path, key, folder, name,
                                                      edit, message):
    path = _home(tmp_path / "run", name) / name
    _edit(path, edit)
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match=re.escape(f"ST{key}:") + ".*" + re.escape(message)):
        builder.main(["--out-dir", str(out), "--tables", key])
    assert _nothing_written(out)


class TestBuilderChecks:

    def test_a_missing_input_is_named_and_nothing_is_written(self, builder, tmp_path):
        (_sd(tmp_path) / "ed05_model_tests.csv").unlink()
        out = tmp_path / "out"
        with pytest.raises(SystemExit, match=r"ed05_model_tests\.csv.*ed05_bias_drivers"):
            builder.main(["--out-dir", str(out)])
        assert _nothing_written(out)

    def test_a_stale_input_stops_unless_allowed(self, builder, tmp_path):
        f = _si(tmp_path) / "table_st20_leave_product_out_counts.csv"
        os.utime(f, (f.stat().st_atime, f.stat().st_mtime - 3600))
        out = tmp_path / "out"
        with pytest.raises(SystemExit, match="table_st20_leave_product_out_counts.csv is older"):
            builder.main(["--out-dir", str(out)])
        assert _nothing_written(out)
        assert len(builder.main(["--out-dir", str(out), "--allow-stale"])) == 23

    def test_a_failed_write_leaves_neither_workbooks_nor_temporary_files(
            self, builder, tmp_path, monkeypatch):
        out = tmp_path / "out"
        builder.main(["--out-dir", str(out), "--tables", "1,3"])
        before = {p.name: p.stat().st_mtime_ns for p in out.iterdir()}
        calls, real = [], builder.write_workbook

        def failing(path, readme, book):
            calls.append(path)
            if len(calls) == 3:
                raise OSError("disk full")
            real(path, readme, book)

        monkeypatch.setattr(builder, "write_workbook", failing)
        with pytest.raises(OSError, match="disk full"):
            builder.main(["--out-dir", str(out), "--tables", "1,3,5"])
        assert {p.name: p.stat().st_mtime_ns for p in out.iterdir()} == before

    def test_mirror_without_directories_stops_before_writing(self, builder, tmp_path):
        out = tmp_path / "out"
        with pytest.raises(SystemExit, match="--mirror needs directories"):
            builder.main(["--out-dir", str(out), "--mirror"])
        assert _nothing_written(out)

    def test_mirror_copies_every_workbook(self, builder, tmp_path):
        out, m1, m2 = tmp_path / "out", tmp_path / "m1", tmp_path / "m2"
        written = builder.main(["--out-dir", str(out), "--tables", "1,3",
                                "--mirror", str(m1), str(m2)])
        for d in (m1, m2):
            assert sorted(p.name for p in d.iterdir()) == sorted(p.name for p in written)

    def test_older_table_workbooks_stop_the_build_or_are_archived(self, builder, tmp_path):
        out, home = tmp_path / "out", tmp_path / "home"
        home.mkdir()
        (home / "table_st1_anchor_slope_robustness.xlsx").write_bytes(b"old")
        (home / "notes.xlsx").write_bytes(b"not a table workbook")
        with pytest.raises(SystemExit, match="table_st1_anchor_slope_robustness.xlsx"):
            builder.main(["--out-dir", str(out), "--tables", "3", "--mirror", str(home)])
        assert _nothing_written(out)
        builder.main(["--out-dir", str(out), "--tables", "3", "--mirror", str(home),
                      "--prune-stale"])
        archived = list(home.glob("_archive_stale_*/table_st1_anchor_slope_robustness.xlsx"))
        assert len(archived) == 1
        assert sorted(p.name for p in home.glob("*.xlsx")) == [
            "notes.xlsx", "table_st03_calibration_survivors.xlsx"]

    def test_the_aggregation_rule_workbook_is_stale_in_every_home(self, builder, tmp_path):
        """The default output folder (where its producer wrote it) and two mirrors."""
        homes = [_si(tmp_path) / "xlsx", tmp_path / "m1", tmp_path / "m2"]
        for home in homes:
            home.mkdir(parents=True, exist_ok=True)
            (home / AGGREGATION_WORKBOOK).write_bytes(b"old")
        mirrors = ["--mirror", str(homes[1]), str(homes[2])]
        assert builder.stale_workbooks(homes[0]) == [homes[0] / AGGREGATION_WORKBOOK]
        with pytest.raises(SystemExit, match="other table workbooks") as stop:
            builder.main(["--tables", "3", *mirrors])
        assert all(f"  {home / AGGREGATION_WORKBOOK}" in str(stop.value) for home in homes)
        assert [p.name for p in homes[0].iterdir()] == [AGGREGATION_WORKBOOK]
        builder.main(["--tables", "3", *mirrors, "--prune-stale"])
        for home in homes:
            assert not (home / AGGREGATION_WORKBOOK).exists()
            assert len(list(home.glob(f"_archive_stale_*/{AGGREGATION_WORKBOOK}"))) == 1
            assert (home / "table_st03_calibration_survivors.xlsx").is_file()

    @pytest.mark.parametrize("panels, problem", [
        ({"x" * 32: pd.DataFrame()}, "invalid sheet name"),
        ({"a[b]": pd.DataFrame()}, "invalid sheet name"),
        ({"trailing'": pd.DataFrame()}, "invalid sheet name"),
        ({"": pd.DataFrame()}, "invalid sheet name"),
        ({"readme": pd.DataFrame()}, "duplicate sheet name"),
        ({"Panel": pd.DataFrame(), "PANEL": pd.DataFrame()}, "duplicate sheet name"),
    ])
    def test_sheet_names_are_checked_before_writing(self, builder, panels, problem):
        book = builder.st.Book(pd.DataFrame({"A": [1]}), panels)
        assert any(problem in p for p in builder.validate_book("0", book))

    def test_formats_must_name_existing_columns_and_rows(self, builder):
        book = builder.st.Book(pd.DataFrame({"A": ["x"], "B": [1.0]}),
                               formats={"C": "0.0"}, row_formats={"y": "0.0"})
        problems = builder.validate_book("0", book)
        assert any("missing column 'C'" in p for p in problems)
        assert any("missing row 'y'" in p for p in problems)

    def test_default_output_is_the_run_xlsx_folder(self, builder, tmp_path):
        written = builder.main(["--tables", "13"])
        assert written == [_si(tmp_path) / "xlsx" / "table_st13_threshold_sweep.xlsx"]


# ── Producer → builder contract: each producer's real output builds ─────────
def _spec(builder, key):
    return next(s for s in builder.st.TABLES if s.key == key)


def _frames(spec, folder: Path) -> dict:
    return {alias: pd.read_csv(folder / Path(rel).name, float_precision="round_trip")
            for alias, rel in spec.inputs.items()}


class TestProducerBuilderContract:

    def test_build_st_tables_outputs(self, builder, tmp_path, monkeypatch):
        st = _load("07_st07_09_17_21_country_tables", ST_TABLES)
        master = tmp_path / "country_table.csv"
        _st_master().to_csv(master, index=False)
        out = tmp_path / "tables"
        monkeypatch.setattr(st, "COUNTRY_TABLE_CSV", master)
        monkeypatch.setattr(st, "OUT_DIR", out)
        monkeypatch.setattr(st, "ST7_POP_SIDECAR", _sidecar(tmp_path / "pop.csv",
                                                            _severe(_st_master())))
        monkeypatch.setattr(st, "fig4_population_frame",
                            lambda: _fig4_frame(st, st.load_main_set()))
        st.main()
        for key, rows in (("7", 2), ("9", 8), ("17", 4), ("21", 12)):
            assert len(_spec(builder, key).build(_frames(_spec(builder, key), out)).primary) == rows
        pop = _spec(builder, "17").build(_frames(_spec(builder, "17"), out)).panels
        assert pop["Urban population by class"]["Countries in 2050 (n)"].tolist() == [2, 0, 5, 7]

    def test_compute_st17_output(self, builder, tmp_path, monkeypatch):
        mod = _load("st16_wilson", ST16)
        master = tmp_path / "country_table.csv"
        _st_master().to_csv(master, index=False)
        monkeypatch.setattr(mod, "COUNTRY_TABLE_CSV", master)
        monkeypatch.setattr(mod, "OUT_DIRS", [tmp_path / "tables"])
        mod.main()
        spec = _spec(builder, "16")
        assert len(spec.build(_frames(spec, tmp_path / "tables")).primary) == 5

    def test_compute_st03_and_ratios_outputs(self, builder, tmp_path, monkeypatch):
        st03 = _load("st03_ratios", ST03)
        master = tmp_path / "calib.csv"
        _calib_master().to_csv(master, index=False)
        monkeypatch.setattr(st03, "COUNTRY_TABLE_CSV", master)
        monkeypatch.setattr(st03, "OUT_DIRS", [tmp_path / "tables"])
        st03.main()
        ratios = _load("05_st05_ratios_by_group", RATIOS)
        m = _st_master()
        m = m.assign(ssp_med=m["SSP3"], GR=m["slope_fut"] / m["slope_obs"])
        m.to_csv(tmp_path / "master.csv", index=False)
        pd.DataFrame({"wb_a3": m["wb_a3"], "land_area_km2": 1000.0}).to_csv(
            tmp_path / "traj.csv", index=False)
        monkeypatch.setattr(ratios, "COUNTRY_TABLE_CSV", tmp_path / "master.csv")
        monkeypatch.setattr(ratios, "TRAJ_CUR", tmp_path / "traj.csv")
        monkeypatch.setattr(ratios, "OUT_DIR", tmp_path / "tables")
        ratios.main()
        for key in ("3", "5"):
            spec = _spec(builder, key)
            spec.build(_frames(spec, tmp_path / "tables"))

    def test_crosstab_st13_st02_and_st22_outputs(self, builder, tmp_path, monkeypatch):
        si = tmp_path / "08_tables"
        cross = _load("crosstab", CROSSTAB)
        tm = _crosstab_inputs(tmp_path)
        _point_crosstab(cross, monkeypatch, tmp_path, set(tm["wb_a3"]), len(tm))
        cross.main()
        st13 = _load("st13_threshold", ST13)
        _projection_vs_observation().to_csv(tmp_path / "anchor13.csv", index=False)
        monkeypatch.setattr(st13, "ANCHOR_CSV", tmp_path / "anchor13.csv")
        monkeypatch.setattr(st13, "OUT_DIR", si)
        monkeypatch.setattr(st13, "country_sets", lambda: ({"AAA", "BBB"}, {"AAA", "BBB", "CCC"}))
        st13.main()
        st02 = _load("02_st02_backtest", ST02)
        _trajectories(tm).to_csv(tmp_path / "cur.csv", index=False)
        tm.to_csv(tmp_path / "m4_master.csv", index=False)
        monkeypatch.setattr(st02, "OBS_CSV", str(tmp_path / "cur.csv"))
        monkeypatch.setattr(st02, "COUNTRY_TABLE_CSV", str(tmp_path / "m4_master.csv"))
        monkeypatch.setattr(st02, "OUT_DIR", str(si))
        st02.main()
        st22 = _load("13_st22_effective_n_wilson", ST22)
        mm = _st_master()
        mm.assign(within=~mm["beyond_high"] & ~mm["beyond_low"]).to_csv(
            tmp_path / "m7_master.csv", index=False)
        moran = tmp_path / "st06" / "table_st06_driver_diagnostics.csv"
        moran.parent.mkdir(parents=True)
        moran.write_text(SD_FILES["table_st06_driver_diagnostics.csv"], encoding="utf-8")
        monkeypatch.setattr(st22, "COUNTRY_TABLE_CSV", tmp_path / "m7_master.csv")
        monkeypatch.setattr(st22, "MORAN_CSV", moran)
        monkeypatch.setattr(st22, "OUT_DIR", si)
        monkeypatch.setattr(st22, "check_gate", lambda counts: None)
        st22.main()
        shutil.copy(moran, si / moran.name)
        for key, rows in (("8", 4), ("13", 6), ("2", 5), ("22", 4)):
            spec = _spec(builder, key)
            assert len(spec.build(_frames(spec, si)).primary) == rows

    def test_st04_tables(self, builder):
        st04 = _load("04_st04_demand_allocation", ST04)
        fut, dec = [], []
        for fam in FAMILIES:
            years = {"HUANG": (2050,), "ZHANG": (2030, 2050)}.get(fam, (2020, 2030, 2050))
            for ssp in ("SSP1", "SSP2"):
                for c in ("AAA", "BBB"):
                    fut += [dict(family=fam, ssp=ssp, wb_a3=c, year=y,
                                 urban_area_km2=100.0 + (y - 2020)) for y in years]
                    dec.append(dict(family=fam, ssp=ssp, wb_a3=c, F_g=400.0, O_g=500.0))
        obs = pd.DataFrame({"wb_a3": ["AAA", "BBB"], "baseline": [100.0, 120.0],
                            "slope": [2.0, 3.0]})
        budget = st04.family_budget_table(pd.DataFrame(dec), pd.DataFrame(fut), obs)
        cf = st04.counterfactual_table({k: (2, 1, 1, 4) for k in ("c0", "c1", "c2")},
                                     {k: 2 for k in ("c0", "c1", "c2")},
                                     {k: 1.2 for k in ("c0", "c1", "c2")}, 2)
        frames = {"median": st04.family_budget_ssp_median(budget), "budget": budget,
                  "counterfactual": cf,
                  "attribution": pd.read_csv(io.StringIO(SI_FILES["table_st04_country_attribution.csv"]))}
        assert len(_spec(builder, "4").build(frames).primary) == 7
