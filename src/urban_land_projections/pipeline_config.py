#!/usr/bin/env python3
"""
Shared pipeline configuration — single source of truth for paths, products, and thresholds.

All stage scripts (02_groupings to 09_supplementary_data) import from here instead of
defining their own copies.
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, Iterable, List
import os
import re

# ── Data root ────────────────────────────────────────────────────────
_REPO_ROOT = Path(__file__).resolve().parents[2]
# Input root: the repo-local data/inputs/ (deposited input tables, unpacked from
# Zenodo by fetch_data.sh; for a full run also the 1 km rasters). Override with
# PROJ_DATA_ROOT.
DATA_ROOT = Path(os.environ.get("PROJ_DATA_ROOT") or (_REPO_ROOT / "data" / "inputs"))

# ── Template raster (defines the global 1km grid) ───────────────────
TEMPLATE_TIF = str(DATA_ROOT / "Ref_WorldCover_1km_2021_2021.tif")

# ── Current satellite products ───────────────────────────────────────
# 10 global satellite products plus NLCD (CONUS reference) in 01_Current/ under DATA_ROOT
# GLAN excluded (not global coverage); SMOD excluded (derivative of GHSL)
# Raw int 0..10000 → /10000 = urban land fraction
CURRENT_PRODUCTS: Dict[str, str] = {
    "C3S":           str(DATA_ROOT / "01_Current/C3S_1km_1992_2023.tif"),
    "ESRI":          str(DATA_ROOT / "01_Current/ESRI_1km_2017_2024.tif"),
    "GHSL":          str(DATA_ROOT / "01_Current/GHSL_1km_1975_2030.tif"),
    "GISA":          str(DATA_ROOT / "01_Current/GISA_1km_1972_2021.tif"),
    "LC100":         str(DATA_ROOT / "01_Current/LC100_1km_2015_2019.tif"),
    "GISD30":        str(DATA_ROOT / "01_Current/GISD30_1km_1985_2020.tif"),
    "GLC10":         str(DATA_ROOT / "01_Current/GLC10_1km_2017_2017.tif"),
    "GLCFCS":        str(DATA_ROOT / "01_Current/GLCFCS_1km_1985_2022.tif"),
    "WSF_1985_2015": str(DATA_ROOT / "01_Current/WSF_1km_1985_2015.tif"),
    # WSF_2015_2019 not used: only 2 data points with anomalous metrics
    "WorldCover":    str(DATA_ROOT / "01_Current/WorldCover_1km_2021_2021.tif"),
    "NLCD":          str(DATA_ROOT / "01_Current/NLCD_1km_1999_2024.tif"),
}

# ── Future SSP products (auto-scanned) ──────────────────────────────
FUTURE_DIR = DATA_ROOT / "02_Future"
FUTURE_PRODUCTS: Dict[str, str] = {
    p.stem: str(p) for p in sorted(FUTURE_DIR.glob("*.tif")) if p.is_file()
} if FUTURE_DIR.exists() else {}

# ── Known model prefixes for value-mode inference ────────────────────
# binary01 = urban/non-urban {0,1}
# isa100   = impervious surface area 0–100
# prob01   = continuous 0.0–1.0 value, decoded as-is (identity). Covers both
#            GAO (urban land fraction, GHSL-derived — not a probability) and
#            HUANG (urban probability).
KNOWN_FUTURE_MODELS: Dict[str, str] = {
    "CHEN":  "lulc:6",     # Chen, Li & Liu (2022) Sci. Data 9, 7-class LULC; class 6 = Urban (10.1038/s41597-022-01208-6)
    "LI":    "binary01",   # Li, Zhou, Hejazi, Wise, Vernon, Iyer & Chen (2021) Commun. Earth Environ. 2, 201; binary 0/1 (10.1038/s43247-021-00273-w)
    "HE":    "isa100",     # He et al. (2023) ESSD 15, 3623; ISA 0-100 (10.5194/essd-15-3623-2023)
    "GAO":   "prob01",     # Gao & Pesaresi (2021) Sci. Data, 1-km downscale; urban land over LAND area 0-1 as published, stored by 06_projection_stacks as a whole-cell fraction (FRACTION_OF tag), GHSL-derived (10.1038/s41597-021-01052-0); methodology paper Gao & O'Neill (2020) Nat. Commun. 11, 2302 (10.1038/s41467-020-15788-7)
    "HOU":   "lulc:13",    # Hou et al. (2022) Earth's Future; IGBP class 13 = Urban (10.1029/2021EF002628)
    "ZHANG": "lulc:4",     # Zhang, Cheng & Wu (2023) Sci. Data; 6-class LULC class 4 = Urban (10.1038/s41597-023-02637-7)
    "HUANG": "prob01",     # Huang, Li, Liu & Seto (2019) Environ. Res. Lett.; urban probability 0-1, 2050-only (10.1088/1748-9326/ab4b71)
}

# The seven projection model families; the cross-model medians that set the SSP
# range behind the above/within/below counts use all of them.
MODEL_FAMILIES: List[str] = ["CHEN", "GAO", "HE", "HOU", "HUANG", "LI", "ZHANG"]

# Decoded-pixel-value type per family — used for the continuous-only
# supplementary figures, which drop families that decode to {0, 1} at
# 1 km. CHEN (lulc:6), LI (binary01), HOU (lulc:13), and ZHANG (lulc:4)
# all collapse to per-pixel binary urban/non-urban after decoding
# (`decode_future`, `_decode_to_u` in 02_urban_land_by_country.py),
# so cross-family medians of urban land *fraction* are dominated by their
# step-function character. GAO/HUANG (prob01) and HE (isa100) carry
# native fractional information and make up the continuous-only variant.
BINARY_FAMILIES: set = {"CHEN", "LI", "HOU", "ZHANG"}


def is_binary_product(product: str) -> bool:
    """Return True if a projection product label belongs to a binary family.

    Product labels in trajectory CSVs follow the convention
    ``{FAMILY}_{SSP}`` (e.g., ``CHEN_SSP1``). The family prefix is the
    portion before the first underscore.
    """
    if not isinstance(product, str) or "_" not in product:
        return False
    return product.split("_", 1)[0] in BINARY_FAMILIES

# Canonical 6-product satellite-observation subset. Stable long-running
# products with consistent back-coverage to at least 1985-1992; used for
# cross-product medians in trajectories and in every figure that aggregates
# observed urban land fraction across products.
#
# Excluded because of one or more of: short coverage, single-year product,
# methodological over-count that distorts the cross-product median.
#   ESRI          - detects ~2x more urban than other products
#   WorldCover    - single-year (2021 only)
#   GLC10         - single-year (2017 only)
#   LC100         - 2015-2019 only
#   WSF_2015_2019 - 2015-2019 only (not in CURRENT_PRODUCTS; listed in
#                   EXCLUDE_CURRENT so a table that holds it still drops it)
#   NLCD          - CONUS-only, not global
#
# Figures that need every product for a specific purpose (the product
# inventory, the ground-truth comparisons ED 6 / SI 3, the product agreement
# SI 16) may bypass this subset.
CANONICAL_CURRENT_PRODUCTS: List[str] = [
    "C3S", "GHSL", "GISA", "GISD30", "GLCFCS", "WSF_1985_2015",
]

# Complement set: CURRENT_PRODUCTS keys NOT in the canonical subset. Used by
# figure scripts that filter via "product not in EXCLUDE_CURRENT".
EXCLUDE_CURRENT: set = (
    set(CURRENT_PRODUCTS.keys()) - set(CANONICAL_CURRENT_PRODUCTS)
) | {"WSF_2015_2019"}   # not in CURRENT_PRODUCTS; drop its rows if a table holds them

# ── Observed product-years ───────────────────────────────────────────
# Some 1-km product stacks hold bands that are not observations:
# - GISD30 is a 5-year product: each pixel records the period in which it
#   became impervious (pre-1985, 1985-90, ..., 2015-20; ESSD 14, 1831, 2022).
#   The 1-km GEE export (02_gee_export_30m) writes 36 annual bands by carrying each epoch
#   forward, so 2016-2019 repeat the 2015 state. Only the epoch years count,
#   as for GHSL (stored at its epochs).
# - C3S bands 1992-1999 and 2023 are all-zero fills for years the source
#   collection does not cover (global urban land area exactly 0).
# Applied where 02_urban_land_by_country merges the CURRENT tables.
CURRENT_PRODUCT_OBSERVED_YEARS: Dict[str, tuple] = {
    "GISD30": (1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020),
    "C3S": tuple(range(2000, 2023)),
}


def keep_observed_years(df: "pandas.DataFrame", product_col: str = "product",
                        year_col: str = "year") -> "pandas.DataFrame":
    """Drop the product-years that are not observations (CURRENT_PRODUCT_OBSERVED_YEARS).

    Products without an entry pass through unchanged. Returns a new frame.
    """
    keep = ~df[product_col].isin(list(CURRENT_PRODUCT_OBSERVED_YEARS))
    for product, years in CURRENT_PRODUCT_OBSERVED_YEARS.items():
        keep |= (df[product_col] == product) & df[year_col].isin(years)
    return df.loc[keep].reset_index(drop=True)

# ── Stage output directories ────────────────────────────────────────
# Output root: the repo-local data/derived/ (deposited stage outputs; every step
# writes here). Override with PROJ_OUT_ROOT.
OUT_ROOT = Path(os.environ.get("PROJ_OUT_ROOT") or (_REPO_ROOT / "data" / "derived"))
# Every step writes into the folder named after its code stage.
GROUPING_DIR = OUT_ROOT / "02_groupings"                   # income x urbanization, climate
COUNTRY_SERIES_DIR = OUT_ROOT / "03_country_series"        # country raster, ADM0/1/2 urban land
COMPARISON_DIR = OUT_ROOT / "05_country_comparison"        # projection vs observation, group trajectories
COUNTRY_TABLE_DIR = OUT_ROOT / "06_country_table"          # country_table.csv and files derived from it
FIGURES_DIR = OUT_ROOT / "07_figures"                      # main/, extended_data/, supplementary/
FIGURE_DATA_DIR = FIGURES_DIR / "source_data"              # source data written by figure scripts
TABLES_DIR = OUT_ROOT / "08_tables"                        # Supplementary Table and Methods tables
COUNTRY_TABLE_CSV = COUNTRY_TABLE_DIR / "country_table.csv"

# ── Boundary inputs ─────────────────────────────────────────────────
BOUNDARY_DIR = DATA_ROOT / "03_Boundary_data" / "01_WorldBank"


def aux_path(*parts):
    """Resolve an auxiliary input under DATA_ROOT (data/inputs/12_Auxdata in the
    deposited bundle) or, if it is not there, under DATA_ROOT.parent (a raw-data
    tree that keeps 12_Auxdata next to the processed rasters)."""
    rel = os.path.join(*[str(p) for p in parts])
    here = DATA_ROOT / rel
    return here if here.exists() else DATA_ROOT.parent / rel


# ── WB-A3 code remap (shared across all scripts) ────────────────────
# Some trajectory codes use WB alternate names that do not match the ISO-3
# codes used by the grouping / boundary CSVs.
#
# ADO → AND (Andorra); DRC → COD (DR Congo); ROM → ROU (Romania);
# TMP → TLS (Timor-Leste); WBG → PSE (West Bank & Gaza).
ANCHOR_TO_WB = {
    "ADO": "AND",
    "DRC": "COD",
    "ROM": "ROU",
    "TMP": "TLS",
    "WBG": "PSE",
}


def remap_wb_a3(series):
    """Remap a pandas Series of wb_a3 codes using ANCHOR_TO_WB.

    Values not in the remap dict are passed through unchanged. This is
    the canonical way to align trajectory-file wb_a3 codes with grouping
    and boundary CSV codes.
    """
    return series.map(ANCHOR_TO_WB).fillna(series)

# ── Shared thresholds (documented rationale) ────────────────────────

# Baseline period for satellite-observed urban land fraction, shared by every stage.
# Rationale: the anchor is a stock measurement (level), not a rate, so the 2020
# pandemic affects built-up products less than activity-based measures
# (Supplementary Note 4).
# The window (i) includes the 2020 projection-anchor year — most direct anchor
# test; (ii) is symmetric with the slope window (which also ends at 2020).
BASELINE_YEARS = [2018, 2019, 2020]  # 3-year window inclusive of projection year

# ── 2050 horizon ──────────────────────────────────────────────────────
# The observed baseline is the BASELINE_YEARS mean (2018-2020, centred on
# 2019); the projected baseline is the projection's own 2020 value. A linear
# extrapolation to 2050 therefore spans 31 years on the observed side and 30
# on the projection side.
TARGET_YEAR = 2050
FCAST_BASE_YEAR = 2020


def years_to_target(window_years) -> float:
    """Years from the centre of a baseline window to TARGET_YEAR (2018-2020 -> 31)."""
    years = list(window_years)
    return TARGET_YEAR - (min(years) + max(years)) / 2.0


OBS_YEARS_TO_TARGET = years_to_target(BASELINE_YEARS)    # 31.0
FCAST_YEARS_TO_TARGET = TARGET_YEAR - FCAST_BASE_YEAR     # 30
# Years the 2019-centred observed anchor needs to reach FCAST_BASE_YEAR: the
# country calibration (ED 4 and the Supplementary Table 3 / 9 re-fits) maps forecast_2020
# to the observed level in 2020, obs_baseline + slope_obs * CALIB_LEAD_YEARS.
CALIB_LEAD_YEARS = OBS_YEARS_TO_TARGET - FCAST_YEARS_TO_TARGET  # 1.0


def observed_at_forecast_base(df: "pandas.DataFrame") -> "numpy.ndarray":
    """Observed urban land fraction in 2020, the year of the projected baseline.

    obs_baseline is the 2018-2020 mean, centred on 2019; one year of observed
    slope (CALIB_LEAD_YEARS = OBS_YEARS_TO_TARGET - FCAST_YEARS_TO_TARGET)
    moves it to 2020. Calibrating forecast_2020 to this level keeps the
    calibrated projection and SSP endpoints in the same year as obs_2050
    (anchor + OBS_YEARS_TO_TARGET years = 2050). Calibrating to obs_baseline
    itself would make them 2049 values and bias the calibrated classification
    toward "above".
    """
    return (df["obs_baseline"] + df["slope_obs"] * CALIB_LEAD_YEARS).values


def check_obs_2050_horizon(df: "pandas.DataFrame") -> None:
    """Stop unless obs_2050 == obs_baseline + slope_obs * OBS_YEARS_TO_TARGET.

    observed_at_forecast_base() assumes that horizon, and the fitted maps are
    compared with obs_2050. A country table built with another horizon (such as
    30 years), or with obs_2050 and the anchor/slope columns from different
    inputs, would put the two in different years.
    Missing values fail too: a NaN target would poison every fit.
    """
    import numpy as np  # local import: this module loads with the stdlib only

    expected = df["obs_baseline"] + df["slope_obs"] * OBS_YEARS_TO_TARGET
    off = ~np.isclose(df["obs_2050"], expected, rtol=0.0, atol=1e-9)
    if off.any():
        raise ValueError(
            f"country_table: obs_2050 is missing or != obs_baseline + slope_obs * "
            f"{OBS_YEARS_TO_TARGET:g} for {int(off.sum())}/{len(df)} "
            f"main-set countries (e.g. {df.loc[off, 'wb_a3'].head(5).tolist()}); "
            "rebuild country_table.csv with the current 01_country_table.py "
            "before running this script.")


# Slope-fit windows (main Methods, "Baseline and growth comparisons"); every
# slope-based step reads these.
OBS_SLOPE_WINDOW_MAIN = (2010, 2020)   # main 11-year obs slope window
FUT_SLOPE_WINDOW      = (2020, 2050)   # 30-year projected slope window

# Observed-data cutoff year for all figures (main, Extended Data, supplementary).
#
# The analysis uses no observation after 2021: the slope windows and the
# baseline window end at 2020, the year of the projected baseline. Clipping at
# 2021 leaves one year past the baseline so the anchor period is visible.
# Product coverage also thins after 2021: GISD30 ends in 2020 and WSF_1985_2015
# in 2015, and of the six canonical products only C3S and GLCFCS reach 2022, so
# the cross-product median would rest on one or two products. GHSL also holds
# 2025 and 2030 epochs, which are not observations.
#
# Figure scripts clip observed series to `year <= OBS_END_YEAR` at load time.
# NLCD / CLCD have 2022 data, but the cutoff is applied uniformly for
# consistency with the analytical windows.
OBS_END_YEAR = 2021

# ── Headline validation gate ─────────────────────────────────────────
# Expected main-paper classification (main country set, N=177): countries
# whose observed-trend 2050 urban land fraction lies above / within / below the
# SSP1-5 range, plus the African subset. The range is built from per-SSP
# medians over one realization per family (SCENARIO_RCP below). The scripts
# that recompute these counts (06_country_table checks, Fig 2, the
# Supplementary and Methods tables, the workbooks) stop unless they reproduce
# this dict, so a changed upstream input cannot flow silently into downstream
# tables. The pooled all-RCP rule gives 143/29/5 (Supplementary Note 1).
HEADLINE_GATE: Dict[str, int] = {
    "n": 177, "above": 140, "within": 29, "below": 8,
    "africa_above": 42, "africa_n": 53,
}

# ── One RCP per SSP ─────────────────────────────────────────────────────
# CHEN, HE and HOU ship two RCP variants for SSP1, SSP4 and SSP5. The main
# analysis keeps one realization per family and SSP: the SSP-RCP pairs that
# ZHANG ships (raw files ssp1_26, ssp2_45, ssp3_70, ssp4_34, ssp5_85), which
# for SSP1/2/3/5 are the CMIP6 ScenarioMIP Tier-1 markers (O'Neill et al.
# 2016, doi:10.5194/gmd-9-3461-2016). Families without an RCP token (GAO,
# HUANG, LI, ZHANG) are kept as they are. The all-RCP table is retained for
# the aggregation-rule sensitivity (source data for Supplementary Note 1, not a
# Supplementary Table).
SCENARIO_RCP: Dict[str, str] = {
    "SSP1": "2.6", "SSP2": "4.5", "SSP3": "7.0", "SSP4": "3.4", "SSP5": "8.5",
}
_SSP_TOKEN = re.compile(r"SSP([1-5])")
_RCP_TOKEN = re.compile(r"RCP(\d)\.?(\d)")


def is_scenario_product(product: str) -> bool:
    """True if a projection product label is the main-analysis realization of its SSP.

    Accepts both token styles in the trajectory CSVs ("CHEN_SSP1_RCP26",
    "HE_SSP1_RCP2.6"). Labels without an RCP token are always kept.
    """
    m_ssp = _SSP_TOKEN.search(str(product))
    if m_ssp is None:
        return False
    m_rcp = _RCP_TOKEN.search(str(product))
    if m_rcp is None:
        return True
    return f"{m_rcp.group(1)}.{m_rcp.group(2)}" == SCENARIO_RCP[f"SSP{m_ssp.group(1)}"]


# Main-analysis projection ensemble: one RCP per SSP, 7 families x 5 SSPs = 35 stacks.
FUTURE_PRODUCTS_MAIN: Dict[str, str] = {
    k: v for k, v in FUTURE_PRODUCTS.items() if is_scenario_product(k)
}

# SSP ranges narrower than this (urban land fraction) are degenerate: R_c = obs / ssp_max is
# then uninformative (Supplementary Methods S3: "scenario range width below 10-5"). One value for the
# country table and Fig 5.
DEGENERATE_ENVELOPE_EPS = 1e-5


def one_rcp_problems(products: Iterable[str]) -> List[str]:
    """Reasons a FUTURE product list is not the one-RCP main-analysis ensemble.

    The main analysis needs exactly one product per family and SSP
    (len(MODEL_FAMILIES) x len(SCENARIO_RCP) = 35). Repeated labels, as in a
    long table with one row per unit and year, are fine. Returns [] when the
    set is complete, so a pooled or incomplete table cannot pass silently.
    """
    labels = sorted({str(p) for p in products})
    problems: List[str] = []
    pooled = [p for p in labels if not is_scenario_product(p)]
    if pooled:
        problems.append(f"{len(pooled)} product(s) outside SCENARIO_RCP: {pooled}")
    counts: Dict[str, int] = {}
    unknown = []
    for p in labels:
        if p in pooled:
            continue
        family = p.split("_", 1)[0]
        if family not in MODEL_FAMILIES:
            unknown.append(p)
            continue
        key = f"{family} SSP{_SSP_TOKEN.search(p).group(1)}"
        counts[key] = counts.get(key, 0) + 1
    if unknown:
        problems.append(f"unknown family: {unknown}")
    for family in MODEL_FAMILIES:
        for ssp in SCENARIO_RCP:
            n = counts.get(f"{family} {ssp}", 0)
            if n != 1:
                problems.append(f"{family} {ssp}: {n} product(s), expected 1")
    return problems


def check_one_rcp_products(products: Iterable[str], context: str = "") -> None:
    """Raise ValueError unless `products` is exactly the one-RCP ensemble."""
    problems = one_rcp_problems(products)
    if problems:
        raise ValueError(
            f"{context}: FUTURE table is not the one-RCP ensemble "
            f"({len(MODEL_FAMILIES)} families x {len(SCENARIO_RCP)} SSPs): "
            + "; ".join(problems)
            + ". Rebuild the table with 02_urban_land_by_country.py.")

# ── Independent evidence inputs ───────────────────────────────
NTL_ANNUAL_DIR = DATA_ROOT / "04_NTL" / "VNP46A4" / "AllAngle_Snow_Free"
NTL_MONTHLY_DIR = DATA_ROOT / "04_NTL" / "VNP46A3" / "AllAngle_Snow_Free_1km_monthly"
WSF3D_DIR = DATA_ROOT / "09_WSF_building"

# ── GHS-POP population grid ────────────────────────────────
GHS_POP_DIR = DATA_ROOT / "10_GHS_POP"
GHS_POP_EPOCHS = [1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020, 2025, 2030]

# ── Köppen-Geiger climate classification (Beck et al. 2023) ──
KG_DIR = DATA_ROOT / "11_KG_Climate"
KG_HISTORICAL = str(KG_DIR / "KG_1991_2020__1km.tif")

# KG 30 classes → 5 main zones
KG_MAIN_ZONES: Dict[int, str] = {
    **{i: "A_Tropical" for i in range(1, 4)},
    **{i: "B_Arid" for i in range(4, 8)},
    **{i: "C_Temperate" for i in range(8, 17)},
    **{i: "D_Cold" for i in range(17, 29)},
    **{i: "E_Polar" for i in range(29, 31)},
}
KG_ZONE_ID: Dict[str, int] = {
    "A_Tropical": 1, "B_Arid": 2, "C_Temperate": 3, "D_Cold": 4, "E_Polar": 5,
}


def ghspop_nearest_epoch(year: int) -> int:
    """Snap a year to the nearest available GHS-POP epoch."""
    return min(GHS_POP_EPOCHS, key=lambda e: abs(e - year))


def ghspop_path(year: int = 2020) -> str:
    """Return path to GHS-POP TIF for the nearest available epoch."""
    ep = ghspop_nearest_epoch(year)
    return str(GHS_POP_DIR / f"GHS_POP_E{ep}_GLOBE_R2023A_4326_30ss_V1_0.tif")


# ── Parallel workers ────────────────────────────────────────────────
# Adaptive via PIPELINE_WORKERS env var. GPFS/NFS I/O-heavy workloads
# typically saturate at 4–8 workers.
_SLURM_CPUS = int(os.environ.get("SLURM_CPUS_PER_TASK", 0))
MAX_WORKERS = int(os.environ.get("PIPELINE_WORKERS", min(30, _SLURM_CPUS or os.cpu_count() or 4)))


def infer_future_mode(product_key: str) -> str:
    """Infer value-encoding mode from future product name prefix.

    Raises ValueError for unrecognised prefixes to prevent silent misclassification.
    """
    prefix = (product_key.split("_")[0]).upper()
    if prefix in KNOWN_FUTURE_MODELS:
        return KNOWN_FUTURE_MODELS[prefix]
    raise ValueError(
        f"Unrecognised future product prefix '{prefix}' in '{product_key}'. "
        f"Known prefixes: {set(KNOWN_FUTURE_MODELS.keys())}. "
        "Add to KNOWN_FUTURE_MODELS in pipeline_config.py if this is a new model."
    )


# ── Step output validation ─────────────────────────────────────────
# Expected outputs of every step script, keyed by the script's path relative to
# the repository root, as globs relative to OUT_ROOT. run_all.sh checks them
# after each script (python -m urban_land_projections.check_outputs <script>). A script
# that is not listed here fails the check, so a new step has to be registered.
_GRP, _SER, _EVI, _CMP = "02_groupings/", "03_country_series/", "04_independent_evidence/", "05_country_comparison/"
_TAB, _MAIN, _ED, _SI = "06_country_table/", "07_figures/main/", "07_figures/extended_data/", "07_figures/supplementary/"
_FD, _ST, _WB = "07_figures/source_data/", "08_tables/", "09_supplementary_data/"
_TRAJ = _SER + "ADM0/urban_land_"
WORKBOOK_NAMES = (
    "table_st01_classification_bootstrap.xlsx", "table_st02_backtest.xlsx",
    "table_st03_calibration_survivors.xlsx", "table_st04_demand_allocation.xlsx",
    "table_st05_ratios_by_group.xlsx", "table_st06_driver_diagnostics.xlsx",
    "table_st07_severe_undercapture_2050.xlsx", "table_st08_severity_vs_ssp_range.xlsx",
    "table_st09_africa_dispersion.xlsx", "table_st10_satellite_products.xlsx",
    "table_st11_projection_datasets.xlsx", "table_st12_night_lights_growth.xlsx",
    "table_st13_threshold_sweep.xlsx", "table_st14_extrapolation_robustness.xlsx",
    "table_st15_growth_window_sensitivity.xlsx", "table_st16_wilson_intervals.xlsx",
    "table_st17_capture_class_transitions.xlsx", "table_st18_baseline_calibration.xlsx",
    "table_st19_builtform_control.xlsx", "table_st20_leave_product_out.xlsx",
    "table_st21_exceedance_by_group.xlsx", "table_st22_effective_n_wilson.xlsx",
    "table_st23_ensemble_definitions.xlsx")
STEP_EXPECTED_OUTPUTS: Dict[str, List[str]] = {
    # 02-05: from the 1 km rasters (run_all.sh --full)
    "02_groupings/01_income_urbanization_groups.py": [
        _GRP + "income_urbanization_groups_2024.csv", _GRP + "income_urbanization_groups_2021.csv"],
    "02_groupings/02_climate_zones.py": [
        _GRP + "country_groups.csv", _GRP + "country_groups_2021.csv",
        _GRP + "climate_zone_1km.tif"],
    "03_country_series/01_country_raster.py": [
        _SER + "country_id_1km.tif", _SER + "country_id_1km_meta.csv"],
    "03_country_series/02_urban_land_by_country.py": [
        _TRAJ + "observed.csv", _TRAJ + "projected.csv", _TRAJ + "projected_all_rcp.csv"],
    "03_country_series/03_population_2020.py": [_SER + "adm0_pop_2020.csv"],
    "04_independent_evidence/01_night_lights_annual.py": [
        _EVI + "night_lights_annual_trajectory.csv", _EVI + "night_lights_annual_slope.csv", _EVI + "night_lights_annual_mann_kendall.csv"],
    "04_independent_evidence/02_night_lights_monthly.py": [
        _EVI + "night_lights_monthly_trajectory.csv", _EVI + "night_lights_monthly_slope.csv"],
    "04_independent_evidence/03_building_volume.py": [_EVI + "building_volume_by_country.csv"],
    "05_country_comparison/01_projection_vs_observation.py": [
        _CMP + "adm0_projection_vs_observation.csv", _CMP + "adm1_projection_vs_observation.csv", _CMP + "adm2_projection_vs_observation.csv"],
    "05_country_comparison/02_group_trajectories.py": [
        _CMP + "group_summary.csv", _CMP + "group_trajectories.csv",
        _CMP + "group_summary_grouping2021.csv", _CMP + "group_trajectories_grouping2021.csv"],
    # 06: country table and the files derived from it (run_all.sh default starts here)
    "06_country_table/01_country_table.py": [_TAB + "country_table.csv", _TAB + "country_table_columns.md"],
    "06_country_table/02_fig05_source_data.py": [_TAB + "fig05_africa_ssp_range.csv"],
    "06_country_table/03_growth_window_sensitivity.py": [_TAB + "table_st15_growth_window_sensitivity.csv"],
    "06_country_table/04_severe_population_range.py": [_TAB + "severe_urban_population_range.csv"],
    "06_country_table/05_main_text_numbers.py": [],   # prints and checks HEADLINE_GATE
    # 07: figures
    "07_figures/ed01_ssp_disagreement.py": [_ED + "ed01_ssp_disagreement.*",
                                            _FD + "ed01_ssp_disagreement_by_country.csv"],
    "07_figures/ed02_extrapolation_robustness.py": [_ED + "ed02_extrapolation_robustness.*",
                                                    _FD + "ed02_extrapolation_robustness.csv"],
    "07_figures/ed03_ntl_country_scatter.py": [_ED + "ed03_ntl_country_scatter.*",
                                               _FD + "ed03_night_lights_by_country.csv"],
    "07_figures/ed04_baseline_calibration.py": [_ED + "ed04_baseline_calibration.*",
                                                _FD + "ed04_baseline_calibration_by_country.csv"],
    "07_figures/ed05_bias_drivers.py": [_ED + "ed05_bias_drivers.*", _FD + "ed05_driver_decomposition.csv",
                                        _FD + "ed05_builtform_control.csv"],
    "07_figures/ed06_regional_reference.py": [_ED + "ed06_regional_reference.*"],
    "07_figures/fig01_group_trajectories.py": [_MAIN + "fig01_group_trajectories.*"],
    "07_figures/fig02_ssp_range_position.py": [_MAIN + "fig02_ssp_range_position.*"],
    "07_figures/fig03_bias_by_income_climate.py": [_MAIN + "fig03_bias_by_income_climate.*"],
    "07_figures/fig04_capture_class_population.py": [_MAIN + "fig04_capture_class_population.*"],
    "07_figures/fig05_africa_ssp_range.py": [_MAIN + "fig05_africa_ssp_range.*"],
    "07_figures/si01_continuous_fig4.py": [_SI + "si01_continuous_fig4.*"],
    "07_figures/si02_africa_ssp_range_asymmetry.py": [_SI + "si02_africa_ssp_range_asymmetry.*"],
    "07_figures/si03_regional_reference_single_year.py": [_SI + "si03_regional_reference_single_year.*"],
    "07_figures/si04_grouping_vintage_2021.py": [_SI + "si04_grouping_vintage_2021.*"],
    "07_figures/si05_baseline_threshold_sensitivity.py": [_SI + "si05_baseline_threshold_sensitivity.*"],
    "07_figures/si06_bias_absolute_pp.py": [_SI + "si06_bias_absolute_pp.*"],
    "07_figures/si07_ssp3_trajectories.py": [_SI + "si07_trajectories_*"],
    "07_figures/si08_continuous_fig1.py": [_SI + "si08_continuous_fig1.*"],
    "07_figures/si09_continuous_fig2.py": [_SI + "si09_continuous_fig2.*"],
    "07_figures/si10_sensitivity_country_set.py": [_SI + "si10_sensitivity_country_set.*"],
    "07_figures/si11_continuous_fig3.py": [_SI + "si11_continuous_fig3.*"],
    "07_figures/si12_continuous_fig5.py": [_SI + "si12_continuous_fig5.*"],
    "07_figures/si13_15_admin_level_sensitivity.py": [_SI + "si13_admin_level_income.*",
                                                      _SI + "si14_admin_level_urban.*",
                                                      _SI + "si15_admin_level_climate.*"],
    "07_figures/si16_product_agreement.py": [_SI + "si16_product_agreement.*"],
    "07_figures/si17_ssp_magnitude.py": [_SI + "si17_ssp_magnitude.*"],
    # 08: Supplementary Tables and Methods tables
    "08_tables/01_st01_classification_bootstrap.py": [_ST + "table_st01_band_summary.csv",
                                                      _ST + "table_st01_country_probabilities.csv"],
    "08_tables/02_st02_backtest.py": [_ST + "table_st02_backtest_strata.csv", _ST + "table_st02_backtest_country.csv",
                                      _ST + "table_st02_flip_test.csv"],
    "08_tables/03_st03_calibration_survivors.py": [_ST + "table_st03_calibration_survivors.csv"],
    "08_tables/04_st04_demand_allocation.py": [
        _ST + "table_st04_family_global_budget.csv", _ST + "table_st04_country_attribution.csv",
        _ST + "table_st04_family_budget.csv", _ST + "table_st04_counterfactual_counts.csv"],
    "08_tables/05_st05_ratios_by_group.py": [_ST + "table_st05_ratios_by_group.csv"],
    "08_tables/06_st06_driver_diagnostics.py": [_ST + "table_st06_driver_diagnostics.csv"],
    "08_tables/07_st07_09_17_21_country_tables.py": [
        _ST + "table_st07_severe_undercapture_2050.csv", _ST + "table_st07_severe_undercapture_2050_display.csv",
        _ST + "table_st09_africa_dispersion_summary.csv", _ST + "table_st09_africa_dispersion_display.csv",
        _ST + "table_st17_capture_class_transitions.csv", _ST + "table_st17_urban_population_by_class.csv",
        _ST + "table_st21_exceedance_by_group.csv"],
    "08_tables/08_st08_severity_vs_ssp_range.py": [_ST + "table_st08_severity_vs_ssp_range.csv", _ST + "table_st08_severity_vs_ssp_range.md",
                                                       _ST + "table_st08_severity_vs_ssp_range_countries.csv"],
    "08_tables/09_st13_threshold_sweep.py": [_ST + "table_st13_threshold_sweep.csv",
                                             _ST + "table_st13_threshold_sweep.md"],
    "08_tables/10_st16_wilson_intervals.py": [_ST + "table_st16_wilson_intervals.csv"],
    "08_tables/11_st20_leave_product_out.py": [_ST + "table_st20_leave_product_out_counts.csv",
                                               _ST + "table_st20_leave_product_out_flips.csv"],
    "08_tables/12_st01_full_spread.py": [_ST + "table_st01_full_spread.csv"],
    "08_tables/13_st22_effective_n_wilson.py": [_ST + "table_st22_effective_n_wilson.csv"],
    # Source data for the Supplementary Methods and Notes, not Supplementary Tables: no workbook
    "08_tables/14_methods_ssp_aggregation.py": [_ST + "methods_ssp_aggregation.csv",
                                                _ST + "methods_ssp_aggregation.md"],
    "08_tables/15_methods_africa_moran.py": [_ST + "methods_africa_moran.csv"],
    "08_tables/16_methods_urban_atlas_scenarios.py": [_ST + "methods_urban_atlas_scenarios.csv",
                                                      _ST + "methods_urban_atlas_scenarios.md"],
    # 09: Supplementary Data workbooks
    "09_supplementary_data/01_build_workbooks.py": [_WB + name for name in WORKBOOK_NAMES],
}


def validate_step_outputs(step_key: str, out_root: Path) -> None:
    """Check that a completed step script left its expected outputs under out_root.

    step_key is the script path relative to the repository root
    (e.g. "08_tables/05_st05_ratios_by_group.py"). Raises FileNotFoundError naming every
    pattern without a match, and KeyError when the script is not registered.
    """
    key = Path(step_key).as_posix().lstrip("./")
    if key not in STEP_EXPECTED_OUTPUTS:
        raise KeyError(
            f"Step '{step_key}' has no expected outputs registered: add it to "
            "STEP_EXPECTED_OUTPUTS in pipeline_config")
    missing = [str(Path(out_root) / pat) for pat in STEP_EXPECTED_OUTPUTS[key]
               if not any(Path(out_root).glob(pat))]
    if missing:
        raise FileNotFoundError(
            f"Step '{step_key}' completed but expected outputs not found:\n" +
            "\n".join(f"  - {p}" for p in missing)
        )


def validate_inputs(*required_paths: str) -> None:
    """Check that all required input paths exist. Raises FileNotFoundError if any are missing."""
    missing = [p for p in required_paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(
            "Required input files not found:\n" +
            "\n".join(f"  - {p}" for p in missing)
        )
