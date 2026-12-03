"""What each Supplementary Data workbook holds.

One TableSpec per Supplementary Table: the workbook name the Supplementary
Information cites, the CSVs it reads (paths under the data root), the
scripts that write them, and a function that turns the loaded CSVs into the
"★ Primary table" and the panel sheets with display column titles. Values are
copied as the CSVs store them; number formats only change how a cell is shown.

Every builder checks the shape of its inputs (the rows, quantities and columns
the producers write) and stops the build on any other shape or on a key
without a display label.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

SI = "08_tables/"
SD = "07_figures/source_data/"
CT = "06_country_table/"
STB = "08_tables/"
FIG = "07_figures/"

Frames = dict[str, pd.DataFrame]
GateRows = list[tuple[str, object, object]]


@dataclass(frozen=True)
class Book:
    """Sheets of one workbook after the README."""
    primary: pd.DataFrame
    panels: dict[str, pd.DataFrame] = field(default_factory=dict)
    formats: dict[str, str] = field(default_factory=dict)      # ★ column -> number format
    row_formats: dict[str, str] = field(default_factory=dict)  # ★ first-column label -> format


@dataclass(frozen=True)
class TableSpec:
    key: str                          # "1" ... "23"
    file: str                         # workbook name cited in the SI
    inputs: dict[str, str]            # alias -> path (under the data root, or static)
    producers: tuple[str, ...]        # release scripts that write the inputs
    build: Callable[[Frames], Book]
    gate: Callable[[Frames, dict], GateRows] | None = None
    static: bool = False              # inputs are committed next to the builder
    notes: tuple[str, ...] = ()       # README lines after the caption


# ── Display labels ────────────────────────────────────────────────────────
INCOME = {"Low_income": "Low income", "LowerMiddle_income": "Lower-middle income",
          "UpperMiddle_income": "Upper-middle income", "High_income": "High income"}
INCOME_SHORT = {k: v.replace(" income", "") for k, v in INCOME.items()}
CLIMATE = {"A_Tropical": "Tropical (A)", "B_Arid": "Arid (B)",
           "C_Temperate": "Temperate (C)", "D_Cold": "Cold (D)", "E_Polar": "Polar (E)"}
CLIMATE_SHORT = {k: v.split(" (")[0] for k, v in CLIMATE.items()}
STAGE = {"Low_urban": "Low", "LowerMid_urban": "Lower-middle",
         "UpperMid_urban": "Upper-middle", "High_urban": "High"}
STAGE_SHORT = {"low urbanization stage": "Low",
               "lower-mid urbanization stage": "Lower-middle",
               "upper-mid urbanization stage": "Upper-middle",
               "high urbanization stage": "High"}
RANGE_STATUS = {"above": "above", "within": "within", "below": "below",
                "beyond": "above", "Beyond": "above", "Within": "within", "Below": "below"}
CAPTURE = {"Severe": "Severe under-capture", "Moderate": "Moderate under-capture",
           "Adequate": "Adequate capture"}
FAMILIES = ("CHEN", "GAO", "HE", "HOU", "HUANG", "LI", "ZHANG")
CODE = "World Bank country code"
FRACTION = "(fraction)"
P_LEVEL = 0.05


# ── Shared helpers ──────────────────────────────────────────────────────────
def _cols(df: pd.DataFrame, columns: dict[str, str]) -> pd.DataFrame:
    """Keep `columns` (machine name -> display title) in that order; a missing
    column stops the build."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"input has no column(s) {missing}")
    return df[list(columns)].rename(columns=columns)


def _labels(series: pd.Series, labels: dict) -> pd.Series:
    """Display labels for a key column; a key without a label stops the build."""
    unknown = sorted(set(series.dropna().astype(str)) - set(labels))
    if unknown:
        raise KeyError(f"no display label for {unknown}")
    return series.astype(str).map(labels).where(series.notna())


def _relabel(df: pd.DataFrame, maps: dict[str, dict]) -> pd.DataFrame:
    """A copy of df with the key columns in `maps` replaced by display labels."""
    return df.assign(**{c: _labels(df[c], m) for c, m in maps.items() if c in df.columns})


def _require(series: pd.Series, expected, what: str) -> None:
    """The values of `series` must be exactly `expected` (no missing, no extra)."""
    got = list(series)
    missing = [k for k in expected if k not in got]
    extra = sorted({str(k) for k in got} - {str(k) for k in expected})
    if missing or extra or len(got) != len(set(map(str, got))):
        raise KeyError(f"{what}: missing {missing}, unexpected {extra} "
                       "(rerun the producer)")


def _unrounded(series: pd.Series, places: int, what: str) -> None:
    """Stop if every finite value is already rounded to `places` decimals: the
    producers write these columns unrounded."""
    v = pd.to_numeric(series, errors="coerce").dropna()
    if len(v) and bool((np.round(v, places) == v).all()):
        raise ValueError(f"{what} looks rounded to {places} decimals; rerun the producer")


def _rows(df: pd.DataFrame, col: str, keys: list) -> pd.DataFrame:
    """Rows whose `col` is in `keys`, in that order; each key must occur once."""
    picked = []
    for k in keys:
        hit = df[df[col] == k]
        if len(hit) != 1:
            raise KeyError(f"{col} == {k!r}: {len(hit)} rows (expected 1)")
        picked.append(hit)
    return pd.concat(picked, ignore_index=True)


def _value(df: pd.DataFrame, key_cols: dict, value_col: str = "value") -> float:
    """The single finite `value_col` of the row matching every key_cols item."""
    mask = np.ones(len(df), dtype=bool)
    for c, v in key_cols.items():
        mask &= (df[c] == v).to_numpy()
    hit = df.loc[mask, value_col]
    if len(hit) != 1:
        raise KeyError(f"{key_cols}: {len(hit)} rows (expected 1)")
    value = float(hit.iloc[0])
    if not np.isfinite(value):
        raise ValueError(f"{key_cols}: {value_col} is {value}")
    return value


def _numeric_split(df: pd.DataFrame, value: str = "value") -> tuple[pd.Series, pd.Series]:
    """A mixed text/number column as (numbers, text of the non-numeric rows)."""
    num = pd.to_numeric(df[value], errors="coerce")
    return num, df[value].where(num.isna())


def _gate(label: str, got, expected) -> tuple[str, object, object]:
    return (label, got, expected)


# ── ST1 Bootstrap band (01_st01_classification_bootstrap, 12_st01_full_spread) ──
ST1_METRICS = {
    "n_above_global": "Countries above SSP range",
    "n_within_global": "Countries within SSP range",
    "n_below_global": "Countries below SSP range",
    "n_above_africa": "African countries above SSP range",
    "pop2050_above_billion": "Population in countries above SSP range in 2050 (billion)",
}
ST1_VARIANTS = {"full": "Products and year blocks resampled (headline)",
                "prod_only": "Products resampled, years fixed",
                "year_only": "Year blocks resampled, products fixed"}
ST1_DIAGNOSTICS = {
    "n_robust_above_p95": "Countries above the range in at least 95% of replicates",
    "n_above_p90": "Countries above the range in at least 90% of replicates",
    "n_boundary_unstable": "Countries above the range in more than 5% and fewer than 95% of replicates",
    "min_n_above_any_replicate": "Fewest countries above the range in any replicate",
    "frac_reps_majority_above": "Share of replicates with a majority of countries above the range",
    "n_fallback_slope_country_reps": "Country-replicates with the point slope substituted",
    "n_fallback_base_country_reps": "Country-replicates with the point baseline substituted",
    "n_fallback_product_slope_cells": "Product slopes replaced by the point slope",
}
ST1_LOO = {"n_above_global": "Countries above SSP range",
           "n_below_global": "Countries below SSP range",
           "n_above_africa": "African countries above SSP range"}
BAND_COLS = {"point": "Point estimate", "mean": "Bootstrap mean",
             "median": "Bootstrap median", "p2_5": "2.5th percentile",
             "p97_5": "97.5th percentile"}


def build_st1(d: Frames) -> Book:
    band = d["band"]
    full = _rows(band[band["variant"] == "full"], "metric", list(ST1_METRICS))
    primary = pd.concat([_labels(full["metric"], ST1_METRICS).rename("Metric"),
                         _cols(full, {k: BAND_COLS[k] for k in
                                      ("point", "median", "p2_5", "p97_5")})], axis=1)
    variants = band[band["variant"].isin(ST1_VARIANTS) & band["metric"].isin(ST1_METRICS)]
    if len(variants) != len(ST1_VARIANTS) * len(ST1_METRICS):
        raise KeyError(f"ST1 band summary: {len(variants)} variant rows, expected "
                       f"{len(ST1_VARIANTS) * len(ST1_METRICS)}")
    variants = pd.concat([_labels(variants["variant"], ST1_VARIANTS).rename("Bootstrap variant"),
                          _labels(variants["metric"], ST1_METRICS).rename("Metric"),
                          _cols(variants, BAND_COLS)], axis=1)
    diag = _rows(band[band["variant"] == "full"], "metric", list(ST1_DIAGNOSTICS))
    diag = pd.DataFrame({"Quantity": _labels(diag["metric"], ST1_DIAGNOSTICS),
                         "Value": diag["point"]})
    loo = band[band["variant"].str.startswith("loo_drop_")]
    loo = (loo.assign(product=loo["variant"].str.replace("loo_drop_", "", regex=False))
              .pivot(index="product", columns="metric", values="point")
              .reindex(columns=list(ST1_LOO)))
    if loo.empty or loo.isna().any().any():
        raise KeyError("ST1 band summary: leave-one-product-out rows incomplete")
    loo = loo.rename(columns=ST1_LOO).rename_axis(index="Product left out",
                                                  columns=None).reset_index()
    probs = _cols(_relabel(d["prob"], {"status": RANGE_STATUS}), {
        "wb_a3": CODE, "country_name": "Country", "is_africa": "African",
        "pop_2050": "Population 2050",
        "slope_obs": "Observed growth rate 2010–2020 (fraction per year)",
        "obs_baseline": f"Observed 2018–2020 baseline {FRACTION}",
        "obs_2050": f"Observation-based 2050 {FRACTION}",
        "ssp_min": f"SSP range lower bound 2050 {FRACTION}",
        "ssp_max": f"SSP range upper bound 2050 {FRACTION}",
        "status": "SSP-range status (point estimate)", "p_above": "P(above)",
        "p_within": "P(within)", "p_below": "P(below)",
        "p_above_prod_only": "P(above), products resampled only",
        "robust_above": "Above in at least 95% of replicates",
        "boundary_unstable": "Above in more than 5% and fewer than 95% of replicates"})
    spread = _cols(_relabel(d["spread"], {"status_baseline": RANGE_STATUS}), {
        "wb_a3": CODE, "obs_min": f"Lowest product 2050 {FRACTION}",
        "obs_max": f"Highest product 2050 {FRACTION}", "n_prod": "Products (n)",
        "fct_min": f"Lowest projection member 2050 {FRACTION}",
        "fct_max": f"Highest projection member 2050 {FRACTION}",
        "n_member": "Projection members (n)",
        "strict_above": "Lowest product above highest member",
        "strict_below": "Highest product below lowest member",
        "overlap": "Product and projection envelopes overlap",
        "status_baseline": "SSP-range status (median test)",
        "obs_med": f"Median product 2050 {FRACTION}",
        "med_above_fullmax": "Median product above highest member"})
    return Book(primary, {"Bootstrap variants": variants, "Bootstrap diagnostics": diag,
                          "Leave-one-product-out": loo, "Country probabilities": probs,
                          "Full-spread variant": spread},
                row_formats={ST1_METRICS["pop2050_above_billion"]: "0.00"})


def gate_st1(d: Frames, g: dict) -> GateRows:
    full = d["band"][d["band"]["variant"] == "full"].set_index("metric")["point"]
    return [_gate("above", full["n_above_global"], g["above"]),
            _gate("within", full["n_within_global"], g["within"]),
            _gate("below", full["n_below_global"], g["below"]),
            _gate("Africa above", full["n_above_africa"], g["africa_above"])]


# ── ST2 Back-test (02_st02_backtest) ────────────────────────────────────────
ST2_DESIGN = ("horizon10", "median_series")   # the design and variant the SI table shows
ST2_DESIGNS = {"primary": "Primary (fit 2005–2015, hold-out 2016–2020)",
              "secondary": "Secondary (fit 2010–2015, hold-out 2016–2020)",
              "horizon10": "10-year horizon (fit 2000–2010, hold-out 2011–2020)"}
ST2_VARIANTS = {"median_series": "Ensemble-median series", "per_product": "Per-product slopes (adopted method)",
               "matched": "Product-matched"}
ST2_RUNS = [("primary", "median_series"), ("secondary", "median_series"), ("horizon10", "median_series"),
           ("primary", "per_product"), ("primary", "matched")]
ST2_STRATA = {"all": "Overall", **INCOME, "low": "Lowest baseline tercile",
             "middle": "Middle baseline tercile", "high": "Highest baseline tercile",
             "Africa": "Africa", "above_range_all": "Above SSP range"}
ST2_STRATUM_DIMS = {"overall": "Overall", "income": "Income group",
                   "baseline_tercile": "Baseline tercile", "africa": "Africa",
                   "above_range": "Above SSP range",
                   "above_range_x_tercile": "Above SSP range, by baseline tercile"}
STRATA_COLS = {"n": "Countries (n)", "n_over": "Over-predicted", "n_under": "Under-predicted",
               "n_zero": "Zero error", "share_over_pct": "Over-prediction share (%)",
               "wilson_lo": "Wilson 95% CI, lower (%)", "wilson_hi": "Wilson 95% CI, upper (%)",
               "binom_p": "Sign-test P",
               "med_err_final_pp": "Median final-year error (pp)",
               "med_mae_pp": "Median mean absolute error (pp)",
               "med_mean_signed_pp": "Median mean signed error (pp)",
               "med_rel_err_final_pct": "Median relative final-year error (%)"}
DESIGN_COLS = {"design": "Back-test design", "variant": "Aggregation variant"}


def _design_labels(df: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([_labels(df["design"], ST2_DESIGNS).rename(DESIGN_COLS["design"]),
                      _labels(df["variant"], ST2_VARIANTS).rename(DESIGN_COLS["variant"])],
                     axis=1)


def build_st2(d: Frames) -> Book:
    s = d["strata"]
    design, variant = ST2_DESIGN
    sel = s[(s["design"] == design) & (s["variant"] == variant)
            & s["stratum_dim"].isin(["overall", "income"])]
    sel = _rows(sel, "stratum", ["all", *INCOME])
    shown = ("n", "n_over", "n_under", "share_over_pct", "wilson_lo", "wilson_hi",
             "binom_p", "med_err_final_pp")
    primary = pd.concat([_design_labels(sel),
                         _labels(sel["stratum"], ST2_STRATA).rename("Income group"),
                         _cols(sel, {k: STRATA_COLS[k] for k in shown})], axis=1)
    strata = pd.concat([_design_labels(s),
                        _labels(s["stratum_dim"], ST2_STRATUM_DIMS).rename("Stratum group"),
                        _labels(s["stratum"], ST2_STRATA).rename("Stratum"),
                        _cols(s, STRATA_COLS)], axis=1)
    c = _relabel(d["country"], {"income_group": INCOME})
    country = pd.concat([
        _design_labels(c),
        _cols(c, {"wb_a3": CODE, "country_name": "Country", "income_group": "Income group",
                  "n_holdout": "Hold-out years (n)",
                  "err_final_pp": "Final-year error, predicted − observed (pp)",
                  "mae_pp": "Mean absolute error (pp)",
                  "mean_signed_pp": "Mean signed error (pp)",
                  "direction": "Direction", "slope_pp_yr": "Fitted slope (pp per year)",
                  "baseline_pp": "Fitted baseline (pp)",
                  "obs_final_pp": "Observed final year (pp)",
                  "rel_err_final_pct": "Relative final-year error (%)"})], axis=1)
    f = d["flip"]
    _require(f["design"] + "/" + f["variant"], [f"{a}/{b}" for a, b in ST2_RUNS],
             "ST2 flip test runs")
    flip = pd.concat([
        _design_labels(f),
        _cols(f, {"scale": "Error scale factor to 2050",
                  "n_above": "Countries above SSP range",
                  "med_margin_pp": "Median margin above the SSP upper bound (pp)",
                  "med_bias_horizon_pp": "Median bias scaled to 2050 (pp)",
                  "flips_systematic": "Leave the class, median bias removed",
                  "flips_percountry": "Leave the class, own bias removed",
                  "n_within": "Countries within SSP range",
                  "gains_within": "Join the class, own bias removed"})], axis=1)
    pct = {STRATA_COLS[k]: "0.0" for k in ("share_over_pct", "wilson_lo", "wilson_hi")}
    return Book(primary, {"All designs and strata": strata, "Country errors": country,
                          "Debiasing flip test": flip},
                formats={**pct, STRATA_COLS["binom_p"]: "0.000",
                         STRATA_COLS["med_err_final_pp"]: "0.000"})


# ── ST3 Countries above the SSP range after all calibrations (03_st03_calibration_survivors) ──
def build_st3(d: Frames) -> Book:
    r = d["roster"]
    pp = {"obs_2050_pp": "Observation-based 2050 (pp)",
          "ssp_upper_bound_global_affine_pp": "Global affine SSP upper bound (pp)",
          "ssp_upper_bound_income_affine_pp": "Income-affine SSP upper bound (pp)",
          "ssp_upper_bound_isotonic_pp": "Isotonic SSP upper bound (pp)",
          "gap_min_pp": "Residual gap, minimum across schemes (pp)"}
    primary = pd.concat([_cols(r, {"iso3": CODE, "country_name": "Country"}),
                         _labels(r["income_group"], INCOME).rename("Income group"),
                         _labels(r["climate_zone"], CLIMATE).rename("Climate zone"),
                         _cols(r, pp)], axis=1)
    return Book(primary, formats={v: "0.00" for v in pp.values()})


# ── ST4 Demand vs allocation (04_st04_demand_allocation) ────────────────────
ST4_RATIOS = {"budget_ratio_F_over_O": "Global budget ratio (2050)",
             "baseline_ratio_F_over_O": "Baseline ratio",
             "growth_ratio_F_over_O": "Growth ratio"}


ST4_NOTE = (
    "Note: the first projection year y0 is 2020 for every family that reports a "
    "2020 layer. ZHANG has no 2020 layer, so its first projection year is 2030: its "
    "baseline ratio compares its 2030 urban land area with the observed level in 2030 "
    "(the 2018–2020 observed mean advanced 11 years, from 2019 to 2030, along the "
    "observed 2010–2020 Theil–Sen trend), and its growth ratio uses its 2030–2050 "
    "growth. HUANG reports 2050 only, so it has a 2050 urban land area ratio but no "
    "baseline or growth ratio.")


def build_st4(d: Frames) -> Book:
    med = d["median"]
    _require(med["family"], FAMILIES, "ST4 SSP-median families")
    primary = _cols(med, {"family": "Family", **ST4_RATIOS,
                          "y0": "First projection year (y0)", "n_ssp": "SSPs (n)"})
    budget = _cols(d["budget"], {
        "family": "Family", "ssp": "SSP", "n_countries": "Countries (n)",
        "F_g_2050_km2": "Projected 2050 total (km²)",
        "O_g_2050_km2": "Observation-based 2050 total (km²)",
        "budget_ratio_F_over_O": ST4_RATIOS["budget_ratio_F_over_O"],
        "y0": "First projection year (y0)", "F_g_y0_km2": "Projected total in y0 (km²)",
        "O_g_y0_km2": "Observed total in y0 (km²)",
        "baseline_ratio_F_over_O": ST4_RATIOS["baseline_ratio_F_over_O"],
        "fcast_global_slope_km2_yr": "Projected growth y0–2050 (km² per year)",
        "obs_global_slope_km2_yr": "Observed growth 2010–2020 (km² per year)",
        "growth_ratio_F_over_O": ST4_RATIOS["growth_ratio_F_over_O"]})
    cf = d["counterfactual"]
    _require(cf["scenario"], ["c0", "c1", "c2"], "ST4 counterfactual scenarios")
    cf = _cols(cf, {
        "label": "Scenario", "above": "Above SSP range", "within": "Within SSP range",
        "below": "Below SSP range", "n": "Countries (n)",
        "n_above_main": "Above SSP range in the main analysis",
        "still_above": "Of these, still above",
        "median_exceedance_ratio": "Median observed / SSP upper bound, same countries"})
    att = _cols(_relabel(d["attribution"], {"income_group": INCOME, "climate_zone": CLIMATE,
                                            "status_frac": RANGE_STATUS}), {
        "wb_a3": CODE, "wb_a3_country_table": "Country code in the country table",
        "country_name": "Country",
        "family": "Family (POOLED = median across families)", "n_ssp": "SSPs or families (n)",
        "F_c": "Projected 2050 urban land area (km²)", "O_c": "Observation-based 2050 urban land area (km²)",
        "gap": "Gap, projected − observation-based (km²)",
        "term_alloc": "Allocation term (km²)", "term_demand": "Demand term (km²)",
        "demand_share": "Demand share of the gap", "alloc_share": "Allocation share of the gap",
        "share_ratio": "Share ratio (projected share / observed share)",
        "dominant_mechanism": "Larger term", "income_group": "Income group",
        "climate_zone": "Climate zone", "is_africa": "African", "pop_2050": "Population 2050",
        "urban_pct_2024": "Urban population share 2024 (%)",
        "status_frac": "SSP-range status", "in_core": "In the irreducible core"})
    return Book(primary, {"Ratios by SSP": budget, "Counterfactual counts": cf,
                          "Country attribution": att},
                formats={v: "0.00" for v in ST4_RATIOS.values()})


# ── ST5 Ratios by group (05_st05_ratios_by_group) ────────────────────────────────────
# The identity entries ("Global", "Africa", "Non-Africa") make _require stop on
# any other group label.
ST5_GROUPS = {"Global": "Global", "Africa": "Africa", "Non-Africa": "Non-Africa",
              **INCOME, **CLIMATE}


def build_st5(d: Frames) -> Book:
    t = d["ratios"]
    _require(t["group"], list(ST5_GROUPS), "ST5 groups")
    ratios = {"larger_baseline": "Baseline ratio",
              "larger_baseline_aw": "Aggregate baseline ratio",
              "larger_2050": "2050 ratio", "faster": "Growth ratio"}
    primary = pd.concat([_labels(t["group"], ST5_GROUPS).rename("Group"),
                         _cols(t, {"n": "Countries (n)", **ratios,
                                   "n_faster": "Countries with a defined GR (n)"})], axis=1)
    return Book(primary, formats={v: "0.000" for v in ratios.values()})


# ── ST6 Driver-model diagnostics (ed05, 06_st06_driver_diagnostics) ─────────
# Model A: income + climate + baseline urban land fraction; Model B: income +
# climate + urban population share (ed05 _design_rate). One numeric value per
# row, in the order of the SI table; (source, keys, value column) per row.
_A = {"model": "A_builtup_level"}
_B = {"model": "B_urban_pop_share"}
ST6_ROWS = [
    ("Model A", "Shapley R² share, income (%)", "decomposition", {**_A, "quantity": "income"}, "value"),
    ("Model A", "Shapley R² share, climate (%)", "decomposition", {**_A, "quantity": "climate"}, "value"),
    ("Model A", "Shapley R² share, baseline urban land fraction (%)", "decomposition",
     {**_A, "quantity": "baseline"}, "value"),
    ("Model A", "R²", "decomposition", {**_A, "quantity": "R2"}, "value"),
    ("Model A", "F statistic", "model_tests", _A, "F"),
    ("Model A", "F numerator df", "model_tests", _A, "df1"),
    ("Model A", "F denominator df", "model_tests", _A, "df2"),
    ("Model A", "P (F test)", "model_tests", _A, "P"),
    ("Model B", "Shapley R² share, urban population share (%)", "decomposition",
     {**_B, "quantity": "urban_pop_share"}, "value"),
    ("Model B", "Shapley R² share, income (%)", "decomposition", {**_B, "quantity": "income"}, "value"),
    ("Model B", "Shapley R² share, climate (%)", "decomposition", {**_B, "quantity": "climate"}, "value"),
    ("Model B", "R²", "decomposition", {**_B, "quantity": "R2"}, "value"),
    ("Model B", "F statistic", "model_tests", _B, "F"),
    ("Model B", "F numerator df", "model_tests", _B, "df1"),
    ("Model B", "F denominator df", "model_tests", _B, "df2"),
    ("Model B", "P (F test)", "model_tests", _B, "P"),
    ("Model B", "Maximum per-predictor VIF", "decomposition",
     {"model": "separability", "quantity": "VIF_max"}, "value"),
    ("Model B", "Generalized VIF, GVIF^(1/(2 df)), income", "decomposition",
     {"model": "separability", "quantity": "GVIF_income_sqrt2df"}, "value"),
    ("Model B", "Generalized VIF, GVIF^(1/(2 df)), climate", "decomposition",
     {"model": "separability", "quantity": "GVIF_climate_sqrt2df"}, "value"),
    ("Covariates", "Cramér's V, income × climate", "decomposition",
     {"model": "separability", "quantity": "CramersV_income_climate"}, "value"),
    ("Income + climate", "Income-block P (joint F test)", "decomposition",
     {"model": "conditional_independence", "quantity": "income_block_p_inc_clim"}, "value"),
    ("Model A", "Income-block P (joint F test)", "decomposition",
     {"model": "conditional_independence", "quantity": "income_block_p_plus_level"}, "value"),
    ("Model B", "Income-block P (joint F test)", "decomposition",
     {"model": "conditional_independence", "quantity": "income_block_p_plus_share"}, "value"),
    ("Model B", "Urban population share P", "decomposition",
     {"model": "conditional_independence", "quantity": "share_p_given_inc_clim"}, "value"),
    ("Model B", "Moran's I of the residuals (k = 6 nearest neighbours)", "moran",
     {"block": "moran_resid", "quantity": "I_knn6"}, "value"),
    ("Model B", "Moran's I permutation P (999 permutations)", "moran",
     {"block": "moran_resid", "quantity": "p_perm_two_knn6"}, "value"),
    ("Model B", "Effective sample size, n (1 − I) / (1 + I)", "moran",
     {"block": "moran_resid", "quantity": "n_effective_approx"}, "value"),
    ("Model B", "Urban population share P, wild-cluster bootstrap over the seven regions",
     "moran", {"block": "refit_region_cluster", "quantity": "share_z_p"}, "value"),
    ("Model B", "Urban population share P, Moran-eigenvector filter", "moran",
     {"block": "refit_spatial_filter", "quantity": "share_z_p"}, "value"),
    ("Model B", "Shapley R² share after the filter, urban population share (%)", "moran",
     {"block": "refit_spatial_filter", "quantity": "shap_share_pct"}, "value"),
    ("Model B", "Shapley R² share after the filter, income (%)", "moran",
     {"block": "refit_spatial_filter", "quantity": "shap_income_pct"}, "value"),
    ("Model B", "Shapley R² share after the filter, climate (%)", "moran",
     {"block": "refit_spatial_filter", "quantity": "shap_climate_pct"}, "value"),
]
ST6_MODELS = {"A_builtup_level": "Model A", "B_urban_pop_share": "Model B"}


def build_st6(d: Frames) -> Book:
    tests = d["model_tests"]
    _require(tests["model"], list(ST6_MODELS), "ed05 model tests")
    primary = pd.DataFrame(
        [(model, label, _value(d[src], keys, col))
         for model, label, src, keys, col in ST6_ROWS],
        columns=["Model", "Diagnostic", "Value"])
    moran = d["moran"]
    number, text = _numeric_split(moran)
    spatial = pd.DataFrame({"Block": moran["block"], "Quantity": moran["quantity"],
                            "Value": number, "Setting": text})
    dec = d["decomposition"]
    decomposition = pd.DataFrame({"Block": dec["model"], "Quantity": dec["quantity"],
                                  "Value": pd.to_numeric(dec["value"])})
    tests = _cols(_relabel(tests, {"model": ST6_MODELS}), {
        "model": "Model", "F": "F statistic", "df1": "F numerator df",
        "df2": "F denominator df", "P": "P (F test)", "R2": "R²", "n": "Countries (n)"})
    return Book(primary, {"Decomposition values": decomposition,
                          "Spatial diagnostics": spatial, "Model F tests": tests})


# ── ST7 Severe under-capture (07_st07_09_17_21_country_tables, 04_severe_population_range) ──────────────────────
def build_st7(d: Frames) -> Book:
    t, v = d["display"], d["values"]
    _require(t["iso3"], list(v["iso3"]), "ST7 display rows vs the ST7 country list")
    pop = {"pop_2050_m": "Population 2050 (million)",
           "urban_pop_2050_fixed_2024_m": "Urban population 2050, fixed 2024 share (million)"}
    primary = pd.concat([
        _cols(t, {"iso3": CODE, "country_name": "Country"}),
        _labels(t["income_group"], INCOME_SHORT).rename("Income group"),
        _labels(t["climate_zone"], CLIMATE_SHORT).rename("Climate zone"),
        _cols(t, {**pop, "u_norm_2050": "Projection/observation-based 2050 ratio",
                  "severe_2050": "Severe under-capture",
                  "above_ssp_range": "Above SSP range",
                  "urban_pop_2050_projected_share_m":
                      "Urban population 2050, projected share (million)"})], axis=1)
    full = _cols(_relabel(v, {"income_group": INCOME, "urbanization_stage": STAGE_SHORT,
                              "climate_zone": CLIMATE, "ssp_range_status": RANGE_STATUS}), {
        "iso3": CODE, "country_name": "Country", "income_group": "Income group",
        "urbanization_stage": "Urbanization stage", "climate_zone": "Climate zone",
        "is_africa": "African", "obs_baseline_pp": "Observed 2018–2020 baseline (pp)",
        "fcast_baseline_pp": "Projected 2020 baseline (pp)",
        "obs_2050_pp": "Observation-based 2050 (pp)", "fcast_2050_pp": "Projected 2050 (pp)",
        "u_norm_2050": "Projection/observation-based 2050 ratio",
        "pct_captured_2050": "Share captured in 2050 (%)",
        "ssp_range_status": "SSP-range status 2050"})
    fmt = {**{h: "0.0" for h in pop.values()},
           "Urban population 2050, projected share (million)": "0.0",
           "Projection/observation-based 2050 ratio": "0.0000"}
    return Book(primary, {"Country values": full}, formats=fmt)


# ── ST8 Capture class x SSP-range status (crosstab) ─────────────────────────
ST8_ROWS = {"severe": "Severe under-capture", "moderate": "Moderate under-capture",
            "adequate": "Adequate capture", "column_total": "Column total"}
ST8_COLS = {"above": "Above the SSP range", "within": "Within the SSP range",
            "below": "Below the SSP range", "row_total": "Row total"}


def build_st8(d: Frames) -> Book:
    ct = _rows(d["crosstab"], "capture_class_2050", list(ST8_ROWS))
    primary = pd.concat([_labels(ct["capture_class_2050"], ST8_ROWS)
                         .rename("Projection-capture class in 2050"),
                         _cols(ct, ST8_COLS)], axis=1)
    body = ct[ct["capture_class_2050"] != "column_total"]
    shares = pd.concat([_labels(body["capture_class_2050"], ST8_ROWS)
                        .rename("Projection-capture class in 2050"),
                        (body[["above", "within", "below"]]
                         .div(body["row_total"], axis=0).mul(100)
                         .rename(columns={k: f"{ST8_COLS[k]} (% of row)"
                                          for k in ("above", "within", "below")}))],
                       axis=1)
    c = _relabel(d["countries"], {"ssp_range_status": RANGE_STATUS, "severity": CAPTURE})
    countries = _cols(c, {
        "wb_a3": CODE, "ssp_range_status": "SSP-range status 2050",
        "obs_2050": f"Observation-based 2050 {FRACTION}",
        "ssp_min": f"SSP range lower bound 2050 {FRACTION}",
        "ssp_max": f"SSP range upper bound 2050 {FRACTION}",
        "severity": "Projection-capture class 2050",
        "u_norm_2050": "Projection/observation-based 2050 ratio",
        "obs_baseline": f"Observed 2018–2020 baseline {FRACTION}",
        "fcast_baseline": f"Projected 2020 baseline {FRACTION}"})
    return Book(primary, {"Row shares": shares, "Country classification": countries})


def gate_st8(d: Frames, g: dict) -> GateRows:
    tot = d["crosstab"].set_index("capture_class_2050").loc["column_total"]
    return [_gate("above", tot["above"], g["above"]),
            _gate("within", tot["within"], g["within"]),
            _gate("below", tot["below"], g["below"]),
            _gate("n", tot["row_total"], g["n"])]


# ── ST9 African dispersion (07_st07_09_17_21_country_tables) ────────────────────────────────
ST9_QUANTITIES = [
    "African countries in the main analysis set", "Above the SSP range in 2050",
    "Within the SSP range in 2050", "Below the SSP range in 2050",
    "Median Rᴄ, African / non-African", "IQR ratio of log2(Rc), African ÷ non-African",
    "S.D. ratio of log2(Rc), African ÷ non-African",
    "Above the SSP range after a single global-affine recalibration",
]
ST9_METRICS = {"R_c (obs_2050 / SSP upper bound)": "SSP-upper-bound ratio, Rc",
               "log2 R_c": "log2 Rc"}


def build_st9(d: Frames) -> Book:
    disp = d["display"]
    _require(disp["quantity"], ST9_QUANTITIES, "ST9 display rows")
    primary = _cols(disp, {"quantity": "Quantity", "value": "Value"})
    s = d["summary"]
    _require(s["metric"], list(ST9_METRICS), "ST9 dispersion summary")
    summary = _cols(_relabel(s, {"metric": ST9_METRICS}), {
        "metric": "Metric", "n": "Countries (n)", "median": "Median",
        "q25": "25th percentile", "q75": "75th percentile", "iqr": "Interquartile range",
        "min": "Minimum", "max": "Maximum", "mean": "Mean", "sd": "Standard deviation"})
    positions = _cols(_relabel(d["positions"], {
        "income_group": INCOME, "urbanization_stage": STAGE_SHORT,
        "climate_zone": CLIMATE, "ssp_range_status": RANGE_STATUS}), {
        "iso3": CODE, "country_name": "Country", "income_group": "Income group",
        "urbanization_stage": "Urbanization stage", "climate_zone": "Climate zone",
        "obs_2050_pp": "Observation-based 2050 (pp)",
        "ssp_upper_bound_pp": "SSP range upper bound 2050 (pp)",
        "R_c": "SSP-upper-bound ratio, Rc", "log2_R_c": "log2 Rc",
        "ssp_range_status": "SSP-range status 2050"})
    return Book(primary, {"Dispersion summary": summary,
                          "African country positions": positions})


def gate_st9(d: Frames, g: dict) -> GateRows:
    v = d["display"].set_index("quantity")["value"]
    return [_gate("Africa above", v["Above the SSP range in 2050"],
                  f"{g['africa_above']} of {g['africa_n']}")]


# ── ST10 / ST11 / ST23 Static inventories ───────────────────────────────────
def build_static(d: Frames) -> Book:
    return Book(d["inventory"])


# ── ST12 Night-time lights (ed03) ───────────────────────────────────────────
ST12_SETS = {"full": "All countries", "led_clean": "LED-retrofit dimmers excluded"}
ST12_STEMS = {"rel_urban": "relative urban land fraction growth (% per year)",
              "rel_ntl": "relative NTL growth (% per year)",
              "abs_ntl": "absolute NTL growth (nW cm⁻² sr⁻¹ per year)"}
ST12_GROUPS = {"all": "all countries", "above": "above SSP range",
               "not_above": "not above SSP range"}
ST12_GROUP_ROWS = {"all": "All countries", "above": "Above SSP range",
                   "not_above": "Not above SSP range"}
ST12_FIXED = {
    "ntl_base_year": "Year of the fitted NTL level relative growth divides by",
    "pearson_r_urban_vs_ntl_slope": "Pearson r, urban land fraction vs NTL Theil–Sen slope",
    "pearson_r_urban_vs_ntl_slope_ci95_low": "Pearson r, urban land fraction vs NTL slope, 95% CI lower",
    "pearson_r_urban_vs_ntl_slope_ci95_high": "Pearson r, urban land fraction vs NTL slope, 95% CI upper",
    "pearson_p_urban_vs_ntl_slope": "Pearson P, urban land fraction vs NTL slope",
    "spearman_r_urban_vs_ntl_slope": "Spearman ρ, urban land fraction vs NTL slope",
    "n_annual_vs_monthly": "Countries with a monthly NTL slope (n)",
    "pearson_r_annual_vs_monthly_ntl_slope": "Pearson r, annual vs monthly NTL slope",
    "spearman_r_annual_vs_monthly_ntl_slope": "Spearman ρ, annual vs monthly NTL slope",
    "n_above": "Countries above SSP range (n)",
    "n_not_above": "Countries not above SSP range (n)",
}
_ST12_STAT = re.compile(r"^(median|ratio)_(rel_urban|rel_ntl|abs_ntl)_"
                        r"(all|above|not_above|above_vs_not_above)(?:_base(\d{4}))?$")


def st12_label(quantity: str) -> str:
    """Display label of an ed03 summary quantity."""
    if quantity in ST12_FIXED:
        return ST12_FIXED[quantity]
    m = _ST12_STAT.match(quantity)
    if not m:
        raise KeyError(f"no display label for ST12 quantity {quantity!r}")
    kind, stem, group, base = m.groups()
    base_txt = f", fitted {base} NTL level" if base else ""
    if kind == "ratio":
        return f"Ratio of medians, above / not above SSP range, {ST12_STEMS[stem]}{base_txt}"
    return f"Median {ST12_STEMS[stem]}, {ST12_GROUPS[group]}{base_txt}"


ST12_COLS = {"rel_urban": "Urban land fraction growth (% per year)",
             "rel_ntl": "NTL growth (% per year)",
             "abs_ntl": "Absolute NTL growth (nW cm⁻² sr⁻¹ per year)"}


def build_st12(d: Frames) -> Book:
    s = d["summary"]
    _require(s["set"].drop_duplicates(), list(ST12_SETS), "ed03 summary sets")
    q = s.set_index(["set", "quantity"])["value"]
    n = s.drop_duplicates("set").set_index("set")["n"]

    def get(name: str, key: str) -> float:
        if (name, key) not in q.index or not np.isfinite(q[(name, key)]):
            raise KeyError(f"ed03 summary has no finite {key!r} for set {name!r}")
        return float(q[(name, key)])

    rows = []
    for name, set_label in ST12_SETS.items():
        r = get(name, "pearson_r_urban_vs_ntl_slope")
        for group, n_key in (("all", None), ("above", "n_above"), ("not_above", "n_not_above")):
            med = {c: get(name, f"median_{c}_{group}") for c in ST12_COLS}
            rows.append({"Country set": set_label,
                         "Country group": ST12_GROUP_ROWS[group],
                         "Countries (n)": int(n[name]) if n_key is None else int(get(name, n_key)),
                         **{ST12_COLS[c]: med[c] for c in ST12_COLS},
                         "NTL-to-urban growth ratio": med["rel_ntl"] / med["rel_urban"],
                         "Pearson r, urban land fraction vs NTL slope": r if group == "all" else np.nan})
        rows.append({"Country set": set_label, "Country group": "Above / not above",
                     "Countries (n)": np.nan,
                     **{ST12_COLS[c]: get(name, f"ratio_{c}_above_vs_not_above")
                        for c in ST12_COLS},
                     "NTL-to-urban growth ratio": np.nan,
                     "Pearson r, urban land fraction vs NTL slope": np.nan})
    primary = pd.DataFrame(rows)
    summary = pd.DataFrame({"Country set": _labels(s["set"], ST12_SETS),
                            "Countries (n)": s["n"],
                            "Quantity": s["quantity"].map(st12_label),
                            "Value": s["value"]})
    country = _cols(_relabel(d["countries"], {"income_group": INCOME, "climate_zone": CLIMATE,
                                              "env_cat": RANGE_STATUS}), {
        "wb_a3": CODE, "country_name": "Country", "income_group": "Income group",
        "climate_zone": "Climate zone",
        "slope_obs": "Observed urban land fraction growth (fraction per year)",
        "slope_NTL_per_yr": "NTL Theil–Sen slope, annual series (per year)",
        "slope_NTL_monthly": "NTL Theil–Sen slope, monthly series (per year)",
        "mk_tau": "Mann–Kendall tau", "mk_pvalue": "Mann–Kendall P",
        "frac_change": "NTL change 2014–2024 (fraction)", "ntl_2014": "NTL 2014",
        "ntl_2024": "NTL 2024", "ntl_trend_2019": "Fitted NTL trend level 2019",
        "rel_obs_pct": ST12_COLS["rel_urban"], "rel_NTL_pct": ST12_COLS["rel_ntl"],
        "beyond_high": "Above SSP range", "beyond_low": "Below SSP range",
        "within": "Within SSP range", "env_cat": "SSP-range status 2050",
        "sig_dimmer": "Significant NTL dimmer", "led_retrofit": "LED-retrofit country",
        "pop_2050": "Population 2050"})
    fmt = {h: "0.00" for h in (*ST12_COLS.values(), "NTL-to-urban growth ratio",
                               "Pearson r, urban land fraction vs NTL slope")}
    return Book(primary, {"All statistics": summary, "Country data": country,
                          "Li et al. 2026 comparison": st12_li(d["li2026"], d["countries"])},
                formats=fmt)


# Li et al. 2026 comparison (ed03 ed03_night_lights_li2026_comparison.csv)
ST12_LI_BLOCKS = {"coverage": "Coverage", "agreement": "Agreement with relative NTL growth",
                  "by_class": "By SSP-range class", "dimmer": "Significant NTL decline",
                  "high_income": "High-income countries"}
ST12_LI_ALL = {"coverage": "All countries", "agreement": "Matched countries",
               "high_income": "Matched high-income countries"}
ST12_LI_ITEMS = {"above": "Above SSP range", "within": "Within SSP range",
                 "below": "Below SSP range", "not_above": "Not above SSP range",
                 "above_vs_not_above": "Above vs not above"}
ST12_LI_PCT = "2014–2022 (% of 2014 radiance)"
ST12_LI_QUANTITIES = {
    "n_matched": "Countries found in Li et al. (2026) Supplementary Table 3",
    "pearson_r": "Pearson r", "pearson_p": "Pearson P",
    "spearman_rho": "Spearman ρ", "spearman_p": "Spearman P",
    "sign_agreement_share": "Share of countries with the same sign",
    "median_li_net_pct": f"Median net radiance change {ST12_LI_PCT}",
    "mannwhitney_p": "Mann–Whitney P",
    "li_net_pct": f"Net radiance change {ST12_LI_PCT}",
    "li_gradual_pct": f"Gradual-change part {ST12_LI_PCT}",
    "li_abrupt_pct": f"Abrupt-change part {ST12_LI_PCT}",
    "gradual_rank_high_income": "Rank of the gradual-change part among high-income "
                                "countries (1 = largest decline)",
    "share_gradual_negative": "Share with a negative gradual-change part",
    "median_li_gradual_pct": f"Median gradual-change part {ST12_LI_PCT}"}


ST12_LI_REQUIRED = ("coverage", "agreement", "by_class", "high_income")  # + "dimmer" if any


def st12_li(li: pd.DataFrame, countries: pd.DataFrame) -> pd.DataFrame:
    """The Li et al. 2026 comparison sheet: display labels, the significant
    dimmers by name, no meta rows. The comparison must cover every country of
    the ST12 country table and list exactly its flagged dimmers."""
    t = li[li["block"] != "meta"].reset_index(drop=True)
    blocks = set(t["block"])
    missing = [b for b in ST12_LI_REQUIRED if b not in blocks]
    extra = sorted(blocks - set(ST12_LI_BLOCKS))
    if missing or extra:
        raise KeyError(f"ed03 Li comparison blocks: missing {missing}, unexpected {extra} "
                       "(rerun the producer)")
    n_matched = t.loc[t["quantity"] == "n_matched", "value"].tolist()
    if n_matched != [len(countries)]:
        raise KeyError(f"ed03 Li comparison n_matched {n_matched} != {len(countries)} "
                       "countries in the ST12 country table (rerun ed03)")
    flagged = sorted(countries.loc[countries["sig_dimmer"].astype(str).str.lower() == "true",
                                   "wb_a3"])
    listed = sorted(set(t.loc[t["block"] == "dimmer", "item"]))
    if listed != flagged:
        raise KeyError(f"ed03 Li comparison dimmers {listed} != flagged countries {flagged} "
                       "(rerun ed03)")
    names = dict(zip(countries["wb_a3"], countries["country_name"]))

    def item(block: str, key: str) -> str:
        if block == "dimmer":
            if key not in names:
                raise KeyError(f"Li comparison country {key!r} is not in the ST12 country table")
            return f"{names[key]} ({key})"
        label = ST12_LI_ALL.get(block) if key == "all" else ST12_LI_ITEMS.get(key)
        if label is None:
            raise KeyError(f"no display label for Li comparison item {block!r}/{key!r}")
        return label

    return pd.DataFrame({"Comparison": _labels(t["block"], ST12_LI_BLOCKS),
                         "Country or group": [item(b, k) for b, k in zip(t["block"], t["item"])],
                         "Countries (n)": t["n"],
                         "Quantity": _labels(t["quantity"], ST12_LI_QUANTITIES),
                         "Value": t["value"]})


# ── ST13 Threshold sweep (09_st13_threshold_sweep) ──────────────────────────
ST13_THRESHOLDS = [2, 5, 10, 20, 30, 50]


def build_st13(d: Frames) -> Book:
    sweep = d["sweep"]
    _require(sweep["threshold_pct"], ST13_THRESHOLDS, "ST13 thresholds")
    primary = _cols(sweep, {
        "threshold_pct": "Baseline-mismatch threshold (±%)",
        "main_n": "Main analysis set, count", "main_N": "Main analysis set, countries (N)",
        "main_share_pct": "Main analysis set, share (%)",
        "full_n": "Full-coverage set, count", "full_N": "Full-coverage set, countries (N)",
        "full_share_pct": "Full-coverage set, share (%)",
        "delta_pp": "Difference, main − full (pp)"})
    return Book(primary, formats={h: "0.0" for h in primary.columns
                                  if h.endswith("(%)") or h.endswith("(pp)")})


# ── ST14 Baseline / slope robustness (ed02) ─────────────────────────────────
ST14_METHODS = {"OLS": "OLS (ordinary least squares)", "Theil-Sen": "Theil–Sen"}
ST14_SHARES = {"above_pct": "Above SSP range (%)",
               "above_pop_B": "Population above SSP range 2050 (billion)",
               "africa_pct": "African countries above SSP range (%)",
               "severe_n": "Severe-under-capture countries 2050 (n)",
               "n_anchor_products": "Baseline products (n)",
               "anchor_products": "Baseline products"}


def _st14_label(series: pd.Series) -> pd.Series:
    """'2018-2020 ★' -> '2018–2020' (the ★ marker goes to its own column)."""
    return series.astype(str).str.replace("★", "", regex=False).str.strip() \
                 .str.replace(r"(\d{4})-(\d{4})", r"\1–\2", regex=True)


def _st14_frame(r: pd.DataFrame, adopted: bool) -> pd.DataFrame:
    method = _st14_label(r["slope_method"])
    order = method.map({k: i for i, k in enumerate(ST14_METHODS)})
    if order.isna().any():
        raise KeyError(f"unknown trend estimator(s) {sorted(set(method[order.isna()]))}")
    r = r.assign(_method=method, _order=order).sort_values("_order", kind="stable")
    parts = [_labels(r["_method"], ST14_METHODS).rename("Trend estimator"),
             _st14_label(r["anchor"]).rename("Baseline window"),
             _st14_label(r["slope_window"]).rename("Observed-growth window")]
    if adopted:
        parts.append(r["is_canonical"].eq(True).rename("Adopted specification"))
    return pd.concat([*parts, _cols(r, ST14_SHARES)], axis=1).reset_index(drop=True)


def build_st14(d: Frames) -> Book:
    primary = _st14_frame(d["robustness"], adopted=True)
    if int(primary["Adopted specification"].sum()) != 1:
        raise KeyError("ST14: exactly one adopted specification expected")
    composition = _st14_frame(d["composition"], adopted=False)
    fmt = {ST14_SHARES["above_pct"]: "0.0", ST14_SHARES["above_pop_B"]: "0.00",
           ST14_SHARES["africa_pct"]: "0.0"}
    return Book(primary, {"Fixed baseline products": composition}, formats=fmt)


# ── ST19 Built-form robustness (ed05) ───────────────────────────────────────
BV = "built-up volume density (m³ per m² of settlement area)"
ST19_ROWS = {  # quantity -> (diagnostic, note); None = a generated P-value note
    "N": ("Countries (n)", "main analysis set; Haiti and Iraq recomputed with the "
                           "same area-weighted method"),
    "trop_BV_median": (f"Tropical countries, median {BV}", "WSF3D (a-path)"),
    "other_BV_median": (f"Other countries, median {BV}", "WSF3D (a-path)"),
    "apath_BV_MWU_p": ("a-path Mann–Whitney P, built-up volume density", None),
    "apath_BH_MWU_p": ("a-path Mann–Whitney P, mean building height", None),
    "R2_share_inc_clim": ("Model R², urban population share + income + climate",
                         "base model"),
    "R2_plus_builtform": ("Model R², + built-up volume density", "with the covariate"),
    "delta_R2_pp": ("ΔR² from adding built-up volume density (pp)", "increase in R²"),
    "wald_F_hc3": ("HC3 Wald F, adding built-up volume density",
                   "test of the added coefficient, HC3 standard errors"),
    "wald_F_hc3_df1": ("HC3 Wald F, numerator df", ""),
    "wald_F_hc3_df2": ("HC3 Wald F, denominator df", ""),
    "wald_F_hc3_p": ("HC3 Wald F test P", None),
    "partial_rho_form_unorm_given_stage": (
        "Partial Spearman ρ, built-up volume density vs projected-to-observed ratio given "
        "baseline and urban population share", "rank-based partial correlation"),
    "partial_p": ("Partial Spearman P", None),
    "arid_vs_tropical_beta": ("Arid vs tropical β, with built-up volume density and income",
                              "positive: tropical ratio lower than arid"),
    "arid_vs_tropical_p": ("Arid vs tropical P (HC3)", None),
    "VIF_builtform": ("VIF, built-up volume density",
                      "collinearity with the model covariates"),
}


def build_st19(d: Frames) -> Book:
    t = d["builtform"]
    t = t[t["model"] == "builtform_robustness"]
    _require(t["quantity"], list(ST19_ROWS), "ed05 built-form quantities")
    rows = []
    for key, (label, note) in ST19_ROWS.items():
        v = _value(t, {"quantity": key})
        if note is None:
            note = (f"significant at P < {P_LEVEL}" if v < P_LEVEL
                    else f"not significant at P < {P_LEVEL}")
        rows.append({"Diagnostic": label, "Value": v, "Note": note})
    values = pd.DataFrame({"Quantity": t["quantity"],
                           "Value": pd.to_numeric(t["value"])})
    return Book(pd.DataFrame(rows), {"Values": values})


# ── ST15 Growth-rate-ratio windows (03_growth_window_sensitivity) ─────────────────────────────────
ST15_VARIANTS = {"GR1_canonical": "GR1: 2010–2020 observed; 2020–2050 projection",
                 "GR2_short": "GR2: 2010–2020 observed; 2020–2030 projection",
                 "GR3_long_obs": "GR3: 1990–2020 observed; 2020–2050 projection",
                 "GR4_endpoint": "GR4: endpoint-based 2020–2050 projection",
                 "GR5_median_then_slope": "Median-then-slope"}


def gr_summary(values: pd.Series) -> dict:
    """Summary of the finite growth-rate ratios in `values`."""
    v = values[np.isfinite(values.astype(float))].astype(float)
    if v.empty:
        raise ValueError("no finite growth-rate ratio")
    below = int((v < 1).sum())
    # the printed column order: median, Q25, Q75, "share (k/n)", mean
    return {"Median GR": float(v.median()), "25th percentile": float(v.quantile(0.25)),
            "75th percentile": float(v.quantile(0.75)),
            "Share with GR < 1 (%)": 100.0 * below / len(v),
            "Countries with GR < 1 (n)": below,
            "Countries with a defined GR (n)": len(v), "Mean GR": float(v.mean())}


def build_st15(d: Frames) -> Book:
    gr = d["windows"]
    primary = pd.DataFrame([{"Growth-rate specification": label, **gr_summary(gr[col])}
                            for col, label in ST15_VARIANTS.items()])
    gr5, slope = gr["GR5_median_then_slope"], gr["slope_obs_mts"]
    unsigned = gr5.notna() & slope.isna()
    if unsigned.any():
        raise ValueError("median-then-slope GR without an observed slope for "
                         f"{sorted(gr.loc[unsigned, 'wb_a3'])}")
    groups = {"All countries": pd.Series(True, index=gr.index),
              "Positive observed median-series slope": slope > 0,
              "Non-positive observed median-series slope": slope <= 0}
    sign = pd.DataFrame([{"Countries": name, **gr_summary(gr5[m]),
                          "Negative GR (n)": int((gr5[m] < 0).sum()),
                          "Zero GR (n)": int((gr5[m] == 0).sum())}
                         for name, m in groups.items()])
    country = _cols(_relabel(gr, {"income_group": INCOME, "climate_zone": CLIMATE,
                                  "urban_group": STAGE}), {
        "wb_a3": CODE, **ST15_VARIANTS,
        "slope_obs_short": "Observed slope 2010–2020", "slope_obs_long": "Observed slope 1990–2020",
        "slope_fut_long": "Projected slope 2020–2050", "slope_fut_short": "Projected slope 2020–2030",
        "slope_fut_endpoint": "Projected slope 2020–2050, endpoints",
        "slope_obs_mts": "Observed slope of the median series 2010–2020",
        "slope_fut_mts": "Projected slope of the median series 2020–2050",
        "families_fut_long": "Families, 2020–2050 slope",
        "families_fut_short": "Families, 2020–2030 slope",
        "families_fut_endpoint": "Families, 2020–2050 endpoints",
        "income_group": "Income group", "climate_zone": "Climate zone",
        "urban_group": "Urbanization stage", "is_africa": "African"})
    fmt = {h: "0.000" for h in ("Median GR", "25th percentile", "75th percentile", "Mean GR")}
    return Book(primary, {"Median-then-slope sign check": sign, "Country values": country},
                formats={**fmt, "Share with GR < 1 (%)": "0.0"})


# ── ST16 Wilson intervals (10_st16_wilson_intervals) ────────────────────────
ST16_HEADLINES = {
    "Beyond-SSP5 share": "Countries above SSP range",
    "Severe (projection captures < 50 % at 2050)": "Severe-under-capture countries",
    "Severe ∩ Beyond / Severe (nesting)": "Above SSP range among severe-under-capture countries",
    "Severe ∩ Beyond / Beyond (reverse nesting)":
        "Severe under-capture among above-range countries",
    "Africa beyond-SSP5": "African countries above SSP range",
}
# Each pattern is also an allow-list: a subset label that matches none stops
# the build.
ST16_SUBSETS = ((r"^African countries", "African countries"),
                (r"^Main analysis set", "Main analysis set"),
                (r"^Severe \(", "Severe-under-capture countries ("),
                (r"^Beyond \(", "Above-range countries ("))


def _st16_subset(s: str) -> str:
    for pat, rep in ST16_SUBSETS:
        if re.match(pat, s):
            return re.sub(pat, rep, s)
    raise KeyError(f"no display label for subset {s!r}")


def build_st16(d: Frames) -> Book:
    w = d["wilson"]
    _require(w["headline"], list(ST16_HEADLINES), "ST16 headlines")
    primary = pd.concat([
        _labels(w["headline"], ST16_HEADLINES).rename("Quantity"),
        w["subset"].map(_st16_subset).rename("Denominator"),
        _cols(w, {"k": "Count, k", "n": "Total, n", "point_pct": "Point estimate (%)",
                  "ci_lo_pct": "Wilson 95% CI, lower (%)",
                  "ci_hi_pct": "Wilson 95% CI, upper (%)",
                  "source": "Source (country table)"})], axis=1)
    return Book(primary, formats={h: "0.0" for h in primary.columns if h.endswith("(%)")})


def gate_st16(d: Frames, g: dict) -> GateRows:
    w = d["wilson"].set_index("headline")
    return [_gate("above k/n", (w.at["Beyond-SSP5 share", "k"], w.at["Beyond-SSP5 share", "n"]),
                  (g["above"], g["n"])),
            _gate("Africa k/n", (w.at["Africa beyond-SSP5", "k"],
                                 w.at["Africa beyond-SSP5", "n"]),
                  (g["africa_above"], g["africa_n"]))]


# ── ST17 Capture-class transitions (07_st07_09_17_21_country_tables) ────────────────────────
ST17_ROWS = {"severe": "Severe in 2020", "moderate": "Moderate in 2020",
             "adequate": "Adequate in 2020", "col_total_2050": "Column total"}
# Urban population by class (the caption numbers; Fig 4 population frame)
ST17_POP_ROWS = {"severe": "Severe under-capture", "moderate": "Moderate under-capture",
                 "adequate": "Adequate capture", "total": "All countries"}
ST17_POP_COLS = {"n_2020": "Countries in 2020 (n)",
                 "urban_pop_2020_billion": "Urban population 2020 (billion)",
                 "n_2050": "Countries in 2050 (n)",
                 "urban_pop_2050_billion": "Urban population 2050 (billion)"}
SUM_RTOL = 1e-9          # class sums vs the total row (sums of floats)
ST17_NOTE = (
    "Note: the urban populations by class are those of Fig. 4: its population frame "
    "(07_figures/fig04_capture_class_population.py; UN World Population Prospects 2024 population "
    "in 2020 and 2050 times the fixed World Bank 2024 urban population share), summed "
    "over the countries in each class by 07_st07_09_17_21_country_tables.py, which stops unless "
    "these classes are the ones counted in the transition matrix.")


def build_st17(d: Frames) -> Book:
    t = _rows(d["transitions"], "class_2020", list(ST17_ROWS))
    primary = pd.concat([_labels(t["class_2020"], ST17_ROWS).rename("2020 projection-capture class"),
                         _cols(t, {"severe": "Severe under-capture in 2050",
                                   "moderate": "Moderate under-capture in 2050",
                                   "adequate": "Adequate capture in 2050",
                                   "row_total_2020": "Row total"})], axis=1)
    pop = d["population"]
    _require(pop["capture_class"], list(ST17_POP_ROWS), "ST17 population classes")
    pop = _rows(pop, "capture_class", list(ST17_POP_ROWS))
    classes, total = pop.iloc[:3], pop.iloc[3]
    for col in ST17_POP_COLS:
        if not np.isclose(classes[col].sum(), total[col], rtol=SUM_RTOL, atol=0):
            raise ValueError(f"ST17 population: the classes' {col} do not add up to the total")
    panel = pd.concat([_labels(pop["capture_class"], ST17_POP_ROWS).rename("Projection-capture class"),
                       _cols(pop, ST17_POP_COLS)], axis=1)
    return Book(primary, {"Urban population by class": panel})


def gate_st17(d: Frames, g: dict) -> GateRows:
    t = _rows(d["transitions"], "class_2020", ["col_total_2050"])
    p = _rows(d["population"], "capture_class", ["total"])
    return [_gate("n", t["row_total_2020"].iloc[0], g["n"]),
            _gate("population n", (p["n_2020"].iloc[0], p["n_2050"].iloc[0]),
                  (g["n"], g["n"]))]


# ── ST18 Baseline calibration (ed04) ────────────────────────────────────────
ST18_SCHEMES = {"uncalibrated": "Uncalibrated", "global": "Global affine",
                "income": "Income-group affine", "isotonic": "Isotonic monotonic"}
ST18_GROUPS = {"all": "All countries", **INCOME}


def build_st18(d: Frames) -> Book:
    cal = _rows(d["calibration"], "scheme", list(ST18_SCHEMES))
    par = d["params"]
    glob = par[(par["scheme"] == "global") & (par["left_out"] == "none")]
    if len(glob) != 1:
        raise KeyError(f"ed04_calibration_params: {len(glob)} global rows without a "
                       "left-out continent (expected 1)")
    ab = {"alpha": float(glob["alpha"].iloc[0]), "beta": float(glob["beta"].iloc[0])}
    primary = pd.concat([
        _labels(cal["scheme"], ST18_SCHEMES).rename("Calibration"),
        cal["scheme"].map(lambda s: ab["alpha"] if s == "global" else np.nan).rename("α"),
        cal["scheme"].map(lambda s: ab["beta"] if s == "global" else np.nan).rename("β"),
        _cols(cal, {"n_above_SSP5": "Above SSP range (n)",
                    "share_above_SSP5_pct": "Above SSP range (%)",
                    "pop_above_SSP5_B": "Population above SSP range 2050 (billion)",
                    "n_severe_2050": "Severe-under-capture countries 2050 (n)",
                    "pop_severe_2050_B": "Population in severe-under-capture countries "
                                         "2050 (billion)"})], axis=1)
    params = _cols(_relabel(par, {"scheme": ST18_SCHEMES, "group": ST18_GROUPS}), {
        "scheme": "Calibration", "group": "Group", "left_out": "Continent left out",
        "n_fit": "Countries fitted (n)", "alpha": "α", "beta": "β",
        "support_min": "Isotonic fit support, lowest projected 2020 (fraction)",
        "support_max": "Isotonic fit support, highest projected 2020 (fraction)",
        "n_above": "Above calibrated SSP range, all countries (n)",
        "share_above_pct": "Above calibrated SSP range, all countries (%)",
        "pop_above_B": "Population above calibrated SSP range 2050 (billion)",
        "n_heldout": "Countries left out (n)",
        "n_heldout_above": "Left-out countries above, refit (n)",
        "n_heldout_above_full_fit": "Left-out countries above, full fit (n)"})
    return Book(primary, {"Calibration parameters": params},
                formats={"α": "0.000", "β": "0.000", "Above SSP range (%)": "0.0",
                         "Population above SSP range 2050 (billion)": "0.00",
                         "Population in severe-under-capture countries 2050 (billion)": "0.00"})


def gate_st18(d: Frames, g: dict) -> GateRows:
    cal = d["calibration"].set_index("scheme")
    return [_gate("uncalibrated above", cal.at["uncalibrated", "n_above_SSP5"], g["above"])]


# ── ST20 Leave-training-product-out (11_st20_leave_product_out) ─────────────
ST20_VARIANTS = {"baseline": "Baseline (no leave-out)",
                 "A_obs_leaveout": "Variant A: observation-product leave-out",
                 "B_fct_leaveout": "Variant B: projection-family leave-out",
                 "C_joint": "Variant C: joint leave-out"}


def build_st20(d: Frames) -> Book:
    c = _rows(d["counts"], "variant", list(ST20_VARIANTS))
    primary = pd.concat([_labels(c["variant"], ST20_VARIANTS).rename("Variant"),
                         _cols(c, {"n": "Countries (n)", "above": "Above SSP range",
                                   "within": "Within SSP range", "below": "Below SSP range",
                                   "africa_above": "African countries above SSP range",
                                   "africa_n": "African countries (n)",
                                   "n_status_flips": "Status flips",
                                   "above_overlap_with_baseline":
                                       "Above in both baseline and variant",
                                   "lost_from_baseline_above": "Above in baseline only",
                                   "gained_vs_baseline_above": "Above in variant only"})],
                        axis=1)
    flips = _cols(d["flips"], {
        "wb_a3": CODE, "country_name": "Country", "is_africa": "African",
        **{f"status_{k}": f"SSP-range status, {v}" for k, v in ST20_VARIANTS.items()},
        **{f"flip_{k}": f"Status changes, {v}" for k, v in ST20_VARIANTS.items()
           if k != "baseline"}})
    return Book(primary, {"Country status": flips})


def gate_st20(d: Frames, g: dict) -> GateRows:
    b = d["counts"].set_index("variant").loc["baseline"]
    return [_gate("above", b["above"], g["above"]), _gate("within", b["within"], g["within"]),
            _gate("below", b["below"], g["below"]),
            _gate("Africa above", b["africa_above"], g["africa_above"])]


# ── ST21 Exceedance by group (07_st07_09_17_21_country_tables) ──────────────────────────────
ST21_BLOCKS = {"income": "Income", "urbanization stage": "Urbanization stage",
               "climate": "Climate"}
ST21_GROUPS = {**INCOME_SHORT, **STAGE_SHORT, **CLIMATE_SHORT}
ST21_EXPECTED = ([f"income/{k}" for k in INCOME]
                 + [f"urbanization stage/{k}" for k in STAGE_SHORT]
                 + [f"climate/{k}" for k in CLIMATE if k != "E_Polar"])


def build_st21(d: Frames) -> Book:
    t = d["groups"]
    _require(t["block"] + "/" + t["group"], ST21_EXPECTED, "ST21 groups")
    _unrounded(t["kw_p_R_c"], 4, "ST21 Kruskal-Wallis P")
    primary = pd.concat([
        _labels(t["block"], ST21_BLOCKS).rename("Grouping variable"),
        _labels(t["group"], ST21_GROUPS).rename("Group"),
        _cols(t, {"n": "Countries (n)",
                  "pp_gap_median": "Median SSP-range exceedance gap (pp)",
                  "R_c_median": "Median SSP upper-bound ratio, Rc",
                  "log2_R_c_median": "Median log2 Rc",
                  "pct_beyond": "Above SSP range (%)",
                  "kw_p_pp_gap": "Kruskal–Wallis P, exceedance gap",
                  "kw_p_R_c": "Kruskal–Wallis P, Rc"})], axis=1)
    return Book(primary, formats={"Median SSP-range exceedance gap (pp)": "+0.00;-0.00;0.00",
                                  "Median SSP upper-bound ratio, Rc": "0.00",
                                  "Median log2 Rc": "0.00", "Above SSP range (%)": "0.0"})


# ── ST22 Effective-n Wilson intervals (13_st22_effective_n_wilson) ──────────
ST22_HEADLINES = {
    "Above SSP range 2050": "Countries above SSP range in 2050",
    "Severe under-capture 2050": "Severe-under-capture countries in 2050",
    "P(above SSP range | severe)": "Above SSP range among severe-under-capture countries",
    "Africa above SSP range": "African countries above SSP range",
}
ST22_MORAN = (("moran_resid", "I_knn6", "Moran's I of Model B residuals (k = 6)"),
              ("moran_resid", "n_effective_approx", "Effective sample size, n (1 − I) / (1 + I)"))


def build_st22(d: Frames) -> Book:
    m = d["effn"]
    _require(m["headline"], list(ST22_HEADLINES), "ST22 headlines")
    if not np.array_equal(m["share_pct"].to_numpy(), (100 * (m["k"] / m["n"])).to_numpy()):
        raise ValueError("ST22 share_pct is not the unrounded 100 k / n; rerun the producer")
    primary = pd.concat([
        _labels(m["headline"], ST22_HEADLINES).rename("Headline diagnostic"),
        _cols(m, {"k": "Count, k", "n": "Total, n", "share_pct": "Share (%)",
                  "n_eff": "Effective n",
                  "wilson_lo_effn": "Adjusted Wilson 95% CI, lower (%)",
                  "wilson_hi_effn": "Adjusted Wilson 95% CI, upper (%)",
                  "halfwidth_inflation": "CI-width inflation",
                  "wilson_lo_nominal": "Nominal Wilson 95% CI, lower (%)",
                  "wilson_hi_nominal": "Nominal Wilson 95% CI, upper (%)"})], axis=1)
    moran = pd.DataFrame([{"Quantity": label,
                           "Value": _value(d["moran"], {"block": b, "quantity": q})}
                          for b, q, label in ST22_MORAN])
    return Book(primary, {"Moran's I input": moran},
                formats={h: "0.0" for h in primary.columns if h.endswith("(%)")}
                | {"Effective n": "0.0", "CI-width inflation": "0.00"})


def gate_st22(d: Frames, g: dict) -> GateRows:
    m = d["effn"].set_index("headline")
    return [_gate("above k/n", (m.at["Above SSP range 2050", "k"],
                                m.at["Above SSP range 2050", "n"]), (g["above"], g["n"])),
            _gate("Africa k/n", (m.at["Africa above SSP range", "k"],
                                 m.at["Africa above SSP range", "n"]),
                  (g["africa_above"], g["africa_n"]))]


# ── Registry (SI order) ─────────────────────────────────────────────────────
TABLES: tuple[TableSpec, ...] = (
    TableSpec("1", "table_st01_classification_bootstrap.xlsx",
              {"band": SI + "table_st01_band_summary.csv", "prob": SI + "table_st01_country_probabilities.csv",
               "spread": SI + "table_st01_full_spread.csv"},
              (STB + "01_st01_classification_bootstrap.py", STB + "12_st01_full_spread.py"),
              build_st1, gate_st1),
    TableSpec("2", "table_st02_backtest.xlsx",
              {"strata": SI + "table_st02_backtest_strata.csv", "country": SI + "table_st02_backtest_country.csv",
               "flip": SI + "table_st02_flip_test.csv"},
              (STB + "02_st02_backtest.py",), build_st2),
    TableSpec("3", "table_st03_calibration_survivors.xlsx",
              {"roster": SI + "table_st03_calibration_survivors.csv"},
              (STB + "03_st03_calibration_survivors.py",), build_st3),
    TableSpec("4", "table_st04_demand_allocation.xlsx",
              {"median": SI + "table_st04_family_budget.csv",
               "budget": SI + "table_st04_family_global_budget.csv",
               "counterfactual": SI + "table_st04_counterfactual_counts.csv",
               "attribution": SI + "table_st04_country_attribution.csv"},
              (STB + "04_st04_demand_allocation.py",), build_st4, notes=(ST4_NOTE,)),
    TableSpec("5", "table_st05_ratios_by_group.xlsx",
              {"ratios": SI + "table_st05_ratios_by_group.csv"},
              (STB + "05_st05_ratios_by_group.py",), build_st5),
    TableSpec("6", "table_st06_driver_diagnostics.xlsx",
              {"decomposition": SD + "ed05_driver_decomposition.csv",
               "moran": SI + "table_st06_driver_diagnostics.csv",
               "model_tests": SD + "ed05_model_tests.csv"},
              (FIG + "ed05_bias_drivers.py", STB + "06_st06_driver_diagnostics.py"),
              build_st6),
    TableSpec("7", "table_st07_severe_undercapture_2050.xlsx",
              {"display": SI + "table_st07_severe_undercapture_2050_display.csv",
               "values": SI + "table_st07_severe_undercapture_2050.csv"},
              (STB + "07_st07_09_17_21_country_tables.py", CT + "04_severe_population_range.py"),
              build_st7),
    TableSpec("8", "table_st08_severity_vs_ssp_range.xlsx",
              {"crosstab": SI + "table_st08_severity_vs_ssp_range.csv",
               "countries": SI + "table_st08_severity_vs_ssp_range_countries.csv"},
              (STB + "08_st08_severity_vs_ssp_range.py",), build_st8, gate_st8),
    TableSpec("9", "table_st09_africa_dispersion.xlsx",
              {"display": SI + "table_st09_africa_dispersion_display.csv",
               "summary": SI + "table_st09_africa_dispersion_summary.csv",
               "positions": SI + "table_st09_africa_dispersion_positions.csv"},
              (STB + "07_st07_09_17_21_country_tables.py",), build_st9, gate_st9),
    TableSpec("10", "table_st10_satellite_products.xlsx",
              {"inventory": "st10_satellite_products.csv"}, (), build_static, static=True),
    TableSpec("11", "table_st11_projection_datasets.xlsx",
              {"inventory": "st11_projection_datasets.csv"}, (), build_static, static=True),
    TableSpec("12", "table_st12_night_lights_growth.xlsx",
              {"summary": SD + "ed03_night_lights_summary.csv",
               "countries": SD + "ed03_night_lights_by_country.csv",
               "li2026": SD + "ed03_night_lights_li2026_comparison.csv"},
              (FIG + "ed03_ntl_country_scatter.py",), build_st12,
              notes=("The Li et al. (2026) comparison uses that study's Supplementary "
                     "Table 3 (cumulative radiance change by country, 2014–2022), which "
                     "is not redistributed here; the sheet holds the comparison only.",)),
    TableSpec("13", "table_st13_threshold_sweep.xlsx",
              {"sweep": SI + "table_st13_threshold_sweep.csv"},
              (STB + "09_st13_threshold_sweep.py",), build_st13),
    TableSpec("14", "table_st14_extrapolation_robustness.xlsx",
              {"robustness": SD + "ed02_extrapolation_robustness.csv",
               "composition": SD + "ed02_matched_composition.csv"},
              (FIG + "ed02_extrapolation_robustness.py",), build_st14),
    TableSpec("15", "table_st15_growth_window_sensitivity.xlsx",
              {"windows": CT + "table_st15_growth_window_sensitivity.csv"},
              (CT + "03_growth_window_sensitivity.py",), build_st15),
    TableSpec("16", "table_st16_wilson_intervals.xlsx",
              {"wilson": SI + "table_st16_wilson_intervals.csv"},
              (STB + "10_st16_wilson_intervals.py",), build_st16, gate_st16),
    TableSpec("17", "table_st17_capture_class_transitions.xlsx",
              {"transitions": SI + "table_st17_capture_class_transitions.csv",
               "population": SI + "table_st17_urban_population_by_class.csv"},
              (STB + "07_st07_09_17_21_country_tables.py",), build_st17, gate_st17, notes=(ST17_NOTE,)),
    TableSpec("18", "table_st18_baseline_calibration.xlsx",
              {"calibration": SD + "ed04_baseline_calibration_by_country.csv",
               "params": SD + "ed04_calibration_params.csv"},
              (FIG + "ed04_baseline_calibration.py",), build_st18, gate_st18),
    TableSpec("19", "table_st19_builtform_control.xlsx",
              {"builtform": SD + "ed05_builtform_control.csv"},
              (FIG + "ed05_bias_drivers.py",), build_st19),
    TableSpec("20", "table_st20_leave_product_out.xlsx",
              {"counts": SI + "table_st20_leave_product_out_counts.csv", "flips": SI + "table_st20_leave_product_out_flips.csv"},
              (STB + "11_st20_leave_product_out.py",), build_st20, gate_st20),
    TableSpec("21", "table_st21_exceedance_by_group.xlsx",
              {"groups": SI + "table_st21_exceedance_by_group.csv"},
              (STB + "07_st07_09_17_21_country_tables.py",), build_st21),
    TableSpec("22", "table_st22_effective_n_wilson.xlsx",
              {"effn": SI + "table_st22_effective_n_wilson.csv", "moran": SI + "table_st06_driver_diagnostics.csv"},
              (STB + "13_st22_effective_n_wilson.py", STB + "06_st06_driver_diagnostics.py"),
              build_st22, gate_st22),
    TableSpec("23", "table_st23_ensemble_definitions.xlsx",
              {"inventory": "st23_ensemble_definitions.csv"}, (), build_static, static=True),
)
