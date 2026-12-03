"""
01_country_table.py
====================
Country table (`country_table.csv`): one row per country with every
per-country quantity that the main, Extended Data and Supplementary figures
and tables read:

    - identity     : wb_a3, country_name
    - grouping     : income_group, urban_group, climate_zone (KG main)
    - anchor       : obs_baseline, fcast_baseline, u_norm, bias_pp,
                     bias_pct, fail_{2,5,10,20,30,50}pct
    - slope        : slope_obs, slope_fut, GR
    - ssp_range  : ssp_min, ssp_max, ssp_med, obs_2050, beyond_high,
                     beyond_low, within, closest_SSP, R_c, log2_R_c
    - africa       : is_africa, ssp_range_width, near_zero_ssp_range (NaN
                     for non-African countries)
    - population   : pop_2020, pop_2050 (UN WPP 2024 Medium variant)
    - membership   : in_main_set (N=177), in_full_coverage_set (N=196 post-remap)

Output: <OUT_ROOT>/06_country_table/country_table.csv
        <OUT_ROOT>/06_country_table/country_table_columns.md

05_main_text_numbers.py reproduces the main-text numbers from it.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))  # repo root, for the urban_land_projections package

from urban_land_projections import pipeline_config as cfg
from urban_land_projections.pipeline_config import (
    OUT_ROOT,
    DATA_ROOT,
    EXCLUDE_CURRENT,
    OBS_END_YEAR,
    ANCHOR_TO_WB,
    OBS_YEARS_TO_TARGET,
    is_binary_product,
    check_one_rcp_products,
    DEGENERATE_ENVELOPE_EPS,   # 1e-5, shared with Fig 5
)
from urban_land_projections.country_sets import load_canonical_countries

from urban_land_projections.regions import AFRICA_ISO

# ── Inputs ───────────────────────────────────────────────────────────
ANCHOR_CSV = Path(OUT_ROOT) / "05_country_comparison" / "adm0_projection_vs_observation.csv"
GROUP_CSV = Path(OUT_ROOT) / "02_groupings" / "country_groups.csv"
WPP_CSV = cfg.aux_path("12_Auxdata", "09_Population", "UN_WPP", "wpp2024_pop_2020_2050.csv")
TRAJ_DIR = Path(OUT_ROOT) / "03_country_series" / "ADM0"
CUR_CSV = TRAJ_DIR / "urban_land_observed.csv"
FUT_CSV = TRAJ_DIR / "urban_land_projected.csv"
# FUT_CSV must be the one-RCP ensemble; 14_methods_ssp_aggregation
# sets False for its sensitivity rules only.
REQUIRE_ONE_RCP = True

# ── Output ───────────────────────────────────────────────────────────
OUT_DIR = Path(OUT_ROOT) / "06_country_table"
OUT_CSV = OUT_DIR / "country_table.csv"
OUT_DICT = OUT_DIR / "country_table_columns.md"

SSP_COLS = ["SSP1", "SSP2", "SSP3", "SSP4", "SSP5"]

# Column order of country_table.csv
MASTER_COLUMNS = [
    # identity
    "wb_a3", "country_name",
    # grouping
    "income_group", "urban_group", "climate_zone", "climate_zone_id",
    "climate_zone_frac", "urban_pct_2024",
    # population
    "pop_2020", "pop_2050",
    # anchor
    "obs_baseline", "fcast_baseline", "u_norm", "bias_pp", "bias_pct",
    "fail_2pct", "fail_5pct", "fail_10pct", "fail_20pct",
    "fail_30pct", "fail_50pct",
    # slope
    "slope_obs", "slope_fut", "GR",
    # SSP range
    "obs_2020", "obs_2050",
    "SSP1", "SSP2", "SSP3", "SSP4", "SSP5",
    "ssp_min", "ssp_max", "ssp_med",
    "beyond_high", "beyond_low", "within", "closest_SSP", "R_c", "log2_R_c",
    # africa
    "is_africa", "ssp_range_width", "near_zero_ssp_range",
    # membership
    "in_main_set", "in_full_coverage_set",
]


def compute_ssp_range_per_country() -> pd.DataFrame:
    """Replicate the obs_2050 / SSP range computation from
    fig02 + fig05.

    Returns DataFrame indexed by wb_a3 with columns:
        obs_2020, obs_2050, SSP1..SSP5, ssp_min, ssp_max, ssp_med,
        beyond_high, beyond_low, within, closest_SSP, R_c, log2_R_c,
        ssp_range_width, near_zero_ssp_range.
    """
    cur = pd.read_csv(CUR_CSV)
    cur = cur[(cur["year"] <= OBS_END_YEAR) &
              (~cur["product"].isin(EXCLUDE_CURRENT))]
    fut = pd.read_csv(FUT_CSV)
    if REQUIRE_ONE_RCP:
        check_one_rcp_products(fut["product"].unique(), context="01_country_table")
    fut["ssp"] = fut["product"].str.extract(r"(SSP[1-5])")[0]

    # Per-product anchor mean and per-product slope, then the median across
    # products, as in 01_projection_vs_observation, fig02 and si02 (Methods,
    # Baseline and growth comparisons).
    # The anchor is the BASELINE_YEARS mean (2018-2020, centred on 2019), so
    # obs_2050 extrapolates OBS_YEARS_TO_TARGET = 31 years; the projection side
    # starts from its own 2020 value.
    from urban_land_projections.pipeline_config import BASELINE_YEARS as _BL, OBS_SLOPE_WINDOW_MAIN as _OBS_W
    from scipy.stats import theilslopes as _ts
    rows = []
    for wb, grp in cur.groupby("wb_a3"):
        slopes = []
        for prod, pg in grp.groupby("product"):
            sw = pg[pg["year"].between(*_OBS_W)].sort_values("year")
            if len(sw) < 3:
                continue
            slopes.append(float(_ts(sw["u_mean_area"].values,
                                     sw["year"].values.astype(float))[0]))
        if not slopes:
            continue
        slope_med = float(np.median(slopes))
        anchors = []
        for prod, pg in grp.groupby("product"):
            bl = pg[pg["year"].isin(_BL)]["u_mean_area"]
            if len(bl) > 0:
                anchors.append(float(bl.mean()))
        if not anchors:
            continue
        obs_baseline_anchor = float(np.median(anchors))
        rows.append({
            "wb_a3": wb,
            "obs_2020": obs_baseline_anchor,  # the BASELINE_YEARS mean, as obs_baseline
            "obs_2050": float(obs_baseline_anchor + slope_med * OBS_YEARS_TO_TARGET),
        })
    obs_df = pd.DataFrame(rows)

    # Per-SSP 2050 median across the seven families (urban_land_projected.csv holds one
    # RCP per SSP, pipeline_config.SCENARIO_RCP).
    fct = (fut[fut.year == 2050]
           .groupby(["wb_a3", "ssp"])["u_mean_area"].median()
           .reset_index()
           .pivot(index="wb_a3", columns="ssp", values="u_mean_area"))
    m = obs_df.merge(fct, on="wb_a3", how="inner")
    m["ssp_min"] = m[SSP_COLS].min(axis=1)
    m["ssp_max"] = m[SSP_COLS].max(axis=1)
    m["ssp_med"] = m[SSP_COLS].median(axis=1)
    m["beyond_high"] = m["obs_2050"] > m["ssp_max"]
    m["beyond_low"] = m["obs_2050"] < m["ssp_min"]
    m["within"] = ~m["beyond_high"] & ~m["beyond_low"]

    # Closest SSP (smallest |obs_2050 - SSP_k|)
    for s in SSP_COLS:
        m[f"d_{s}"] = (m["obs_2050"] - m[s]).abs()
    m["closest_SSP"] = (
        m[[f"d_{s}" for s in SSP_COLS]].idxmin(axis=1).str.replace("d_", "")
    )

    # SSP-upper-bound ratio R_c (the Fig 5 quantity)
    m["R_c"] = m["obs_2050"] / m["ssp_max"].where(m["ssp_max"] > 0)
    m["log2_R_c"] = np.log2(m["R_c"].where(m["R_c"] > 0))

    # SSP range width; Fig 5 rings the countries whose range is near zero
    width = m["ssp_max"] - m["ssp_min"]
    m["ssp_range_width"] = width
    m["near_zero_ssp_range"] = ~(width > DEGENERATE_ENVELOPE_EPS)
    m = m.drop(columns=[f"d_{s}" for s in SSP_COLS])
    return m


def main() -> None:
    print("=" * 70)
    print("01_country_table --- ADM0 country table CSV")
    print("=" * 70, flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. anchor + slope ────────────────────────────────────────
    if not ANCHOR_CSV.is_file():
        raise FileNotFoundError(ANCHOR_CSV)
    anchor = pd.read_csv(ANCHOR_CSV)
    anchor["wb_a3"] = anchor["wb_a3"].map(lambda c: ANCHOR_TO_WB.get(c, c))
    anchor = anchor.drop_duplicates("wb_a3")
    print(f"  projection_vs_observation rows: {len(anchor)}")

    # Drop columns that aren't useful in the country table
    drop_cols = [
        "method", "adm_level", "obs_slope_window", "obs_slope_method",
        "fut_slope_window", "fut_slope_method",
    ]
    anchor = anchor.drop(columns=[c for c in drop_cols if c in anchor.columns])
    anchor = anchor.rename(columns={
        "unit_name": "country_name",
    })

    # ── 2. grouping (income x urban x KG climate) ─────────────────
    if not GROUP_CSV.is_file():
        raise FileNotFoundError(GROUP_CSV)
    grp = pd.read_csv(GROUP_CSV)
    grp["wb_a3"] = grp["wb_a3"].map(lambda c: ANCHOR_TO_WB.get(c, c))
    grp = grp.drop_duplicates("wb_a3")
    grp_cols = ["wb_a3", "income_group", "urban_group",
                "kg_dominant_zone", "kg_dominant_zone_id",
                "kg_dominant_frac", "UrbPct_2024"]
    grp = grp[[c for c in grp_cols if c in grp.columns]]
    grp = grp.rename(columns={
        "kg_dominant_zone": "climate_zone",
        "kg_dominant_zone_id": "climate_zone_id",
        "kg_dominant_frac": "climate_zone_frac",
        "UrbPct_2024": "urban_pct_2024",
    })
    print(f"  grouping rows: {len(grp)}")

    # ── 3. UN WPP 2024 population ─────────────────────────────────
    if not WPP_CSV.is_file():
        raise FileNotFoundError(WPP_CSV)
    wpp = pd.read_csv(WPP_CSV).rename(columns={"iso3": "wb_a3"})
    wpp["wb_a3"] = wpp["wb_a3"].map(lambda c: ANCHOR_TO_WB.get(c, c))
    print(f"  WPP rows: {len(wpp)}")

    # ── 4. SSP range / closest SSP ─────────────────────────────────
    print("  computing SSP range per country …")
    env = compute_ssp_range_per_country()
    env["wb_a3"] = env["wb_a3"].map(lambda c: ANCHOR_TO_WB.get(c, c))
    env = env.drop_duplicates("wb_a3")
    print(f"  SSP range rows: {len(env)}")

    # ── 5. country-set memberships ────────────────────────────────
    # in_main_set is set B by definition, so it is read directly: the
    # scope-aware load_paper_countries() returns set A (196) whenever
    # PAPER_SCOPE is 'si' or 'ed'.
    main_set = {ANCHOR_TO_WB.get(c, c) for c in load_canonical_countries("B")}
    canon_set = {ANCHOR_TO_WB.get(c, c) for c in load_canonical_countries("A")}

    # ── Merge ─────────────────────────────────────────────────────
    m = anchor.merge(grp, on="wb_a3", how="left") \
              .merge(wpp, on="wb_a3", how="left") \
              .merge(env, on="wb_a3", how="left")
    m["in_main_set"] = m["wb_a3"].isin(main_set)
    m["in_full_coverage_set"] = m["wb_a3"].isin(canon_set)
    m["is_africa"] = m["wb_a3"].isin(AFRICA_ISO)

    # NaN out the Fig 5 columns for non-African rows
    africa_mask = m["is_africa"]
    for col in ("near_zero_ssp_range", "ssp_range_width"):
        if col in m.columns:
            # pandas 3 forbids assigning NaN into a bool column; upcast to
            # object first.
            if m[col].dtype == bool:
                m[col] = m[col].astype(object)
            m.loc[~africa_mask, col] = np.nan

    # ── Reorder columns for readability ───────────────────────────
    col_order = [c for c in MASTER_COLUMNS if c in m.columns]
    m = m[col_order]

    # ── Diagnostics ───────────────────────────────────────────────
    print(f"\n  Final country table rows: {len(m)} (cols: {len(m.columns)})")
    print(f"  in_main_set:          {int(m['in_main_set'].sum())}")
    print(f"  in_full_coverage_set: {int(m['in_full_coverage_set'].sum())}")
    print(f"  Africa rows:   {int(m['is_africa'].sum())}")
    print(f"  SSP range OK:   {int(m['within'].notna().sum())}")
    print(f"  Near-zero SSP range (Africa, width <= {DEGENERATE_ENVELOPE_EPS}): "
          f"{int(m['near_zero_ssp_range'].eq(True).sum())}")

    m.to_csv(OUT_CSV, index=False)
    print(f"\n  Saved: {OUT_CSV}")

    # ── Write data dictionary ────────────────────────────────────
    write_dictionary(m)
    print(f"  Saved: {OUT_DICT}")
    print("Done.")


def write_dictionary(m: pd.DataFrame) -> None:
    lines = [
        "# ADM0 Country Table CSV — Data Dictionary",
        "",
        f"**File:** `country_table.csv`",
        f"**Rows:** {len(m)} (one per country / territory)",
        f"**Columns:** {len(m.columns)}",
        "**Generated by:** `06_country_table/01_country_table.py`",
        "",
        "## Columns",
        "",
        "| Column | Type | Description |",
        "|--------|------|-------------|",
    ]
    descriptions = {
        "wb_a3": ("str", "WB-A3 country code (with internal remap applied; see `pipeline_config.ANCHOR_TO_WB`)"),
        "country_name": ("str", "Country / territory display name"),
        "income_group": ("str", "World Bank income group (Low/LowerMiddle/UpperMiddle/High)_income, OGHIST 2024 vintage; Venezuela, unclassified since 2020, keeps its last classification (upper-middle income, FY2021) by an explicit override in 01_income_urbanization_groups"),
        "urban_group": ("str", "Urbanization group (High/UpperMid/LowerMid/Low)_urban from urban_pct_2024, cut at 40, 60 and 80 %"),
        "climate_zone": ("str", "Köppen-Geiger main zone (A_Tropical / B_Arid / C_Temperate / D_Cold / E_Polar) — dominant by area"),
        "climate_zone_id": ("int", "KG main zone ID (1–5)"),
        "climate_zone_frac": ("float", "Areal fraction of dominant KG zone within country"),
        "urban_pct_2024": ("float", "Urban population share in 2024 (%), World Bank SP.URB.TOTL.IN.ZS; Kosovo, which has no World Bank series, takes the UN World Urbanization Prospects 2025 value (01_income_urbanization_groups)"),
        "pop_2020": ("int", "UN WPP 2024 Medium variant population at 2020"),
        "pop_2050": ("int", "UN WPP 2024 Medium variant population at 2050"),
        "obs_baseline": ("float", "Observed urban land fraction at baseline (per-product mean over 2018–2020, then median across the canonical products observed in 2018–2020: five of the six, as the WSF record ends in 2015)"),
        "fcast_baseline": ("float", "Projected urban land fraction at 2020: for each SSP, the median across the one-RCP realizations of the five families with a 2020 layer (CHEN, GAO, HE, HOU, LI); then the median across SSP1–SSP5 (SSP-median)"),
        "u_norm": ("float", "Anchor metric: fcast_baseline / obs_baseline"),
        "bias_pp": ("float", "(fcast_baseline − obs_baseline) × 100; signed percentage points"),
        "bias_pct": ("float", "Relative bias (%) = (fcast − obs) / obs × 100"),
        "fail_2pct": ("bool", "|u_norm − 1| > 0.02; baseline threshold used in the main analysis"),
        "fail_5pct": ("bool", "|u_norm − 1| > 0.05"),
        "fail_10pct": ("bool", "|u_norm − 1| > 0.10"),
        "fail_20pct": ("bool", "|u_norm − 1| > 0.20"),
        "fail_30pct": ("bool", "|u_norm − 1| > 0.30"),
        "fail_50pct": ("bool", "|u_norm − 1| > 0.50"),
        "slope_obs": ("float", "Observed urban land fraction slope (Theil-Sen, 2010–2020 window)"),
        "slope_fut": ("float", "Projected slope: Theil-Sen over 2020–2050 fitted per product (one-RCP realizations with ≥3 points, so ZHANG and HUANG contribute none); then the median across products within each SSP, then the median across SSP1–SSP5"),
        "GR": ("float", "Growth-rate ratio = slope_fut / slope_obs"),
        "obs_2020": ("float", "Observed baseline anchor for the SSP range test: per-product mean over 2018–2020 (centred on 2019), median across products; equals obs_baseline"),
        "obs_2050": ("float", f"Observation-based 2050 urban land fraction: 2018–2020 baseline anchor + Theil-Sen slope (2010–2020) × {OBS_YEARS_TO_TARGET:g} years, from the window centre to 2050 (per-product first, cross-product median)"),
        "SSP1": ("float", "Projected urban land fraction at 2050 under SSP1: median across the seven families' one-RCP realizations (CHEN, HE and HOU use SSP1-2.6; see `pipeline_config.SCENARIO_RCP`)"),
        "SSP2": ("float", "Projected urban land fraction at 2050 under SSP2 (median across the seven families' one-RCP realizations; SSP2-4.5)"),
        "SSP3": ("float", "Projected urban land fraction at 2050 under SSP3 (median across the seven families' one-RCP realizations; SSP3-7.0)"),
        "SSP4": ("float", "Projected urban land fraction at 2050 under SSP4 (median across the seven families' one-RCP realizations; SSP4-3.4)"),
        "SSP5": ("float", "Projected urban land fraction at 2050 under SSP5 (median across the seven families' one-RCP realizations; SSP5-8.5)"),
        "ssp_min": ("float", "min(SSP1…SSP5); lower bound of the SSP range"),
        "ssp_max": ("float", "max(SSP1…SSP5); upper bound of the SSP range"),
        "ssp_med": ("float", "median(SSP1…SSP5); centre of the SSP range"),
        "beyond_high": ("bool", "obs_2050 > ssp_max (observation-based 2050 estimate above the SSP range)"),
        "beyond_low": ("bool", "obs_2050 < ssp_min (observation-based 2050 estimate below the SSP range)"),
        "within": ("bool", "ssp_min ≤ obs_2050 ≤ ssp_max"),
        "closest_SSP": ("str", "argmin_k |obs_2050 − SSP_k|"),
        "R_c": ("float", "SSP-upper-bound ratio R_c = obs_2050 / ssp_max (NaN where ssp_max ≤ 0); 1 = top of the SSP range (Fig 5)"),
        "log2_R_c": ("float", "log2(R_c) (NaN where R_c ≤ 0); the Fig 5 axis"),
        "is_africa": ("bool", "Country in `AFRICA_ISO` set (53 countries in the main analysis set)"),
        "ssp_range_width": ("float", "ssp_max − ssp_min (only meaningful for Africa-rows used in Fig 5)"),
        "near_zero_ssp_range": ("bool", f"True if ssp_range_width ≤ {DEGENERATE_ENVELOPE_EPS:g} (pipeline_config.DEGENERATE_ENVELOPE_EPS; the countries Fig 5 rings; Africa only, NaN elsewhere)"),
        "in_main_set": ("bool", "Country belongs to the main analysis set (N = 177; World Bank member countries with projection coverage)"),
        "in_full_coverage_set": ("bool", "Country belongs to the full-coverage set (N = 196 after the code remap; sensitivity analyses)"),
    }
    for c in m.columns:
        dtype, desc = descriptions.get(c, ("?", "?"))
        lines.append(f"| `{c}` | `{dtype}` | {desc} |")
    lines.append("")
    lines.append("## Lineage")
    lines.append("")
    lines.append("- **anchor + slope**: `<OUT_ROOT>/05_country_comparison/adm0_projection_vs_observation.csv` (01_projection_vs_observation, SSP median)")
    lines.append("- **grouping**: `<OUT_ROOT>/02_groupings/country_groups.csv` (02_climate_zones)")
    lines.append("- **population**: `12_Auxdata/09_Population/UN_WPP/wpp2024_pop_2020_2050.csv` (UN WPP 2024 Medium variant)")
    lines.append("- **SSP range / closest_SSP**: re-computed in this script from `03_country_series/ADM0/urban_land_{observed,projected}.csv` (02_urban_land_by_country; `urban_land_projected.csv` keeps one RCP per SSP, all 44 products are in `urban_land_projected_all_rcp.csv`) using the same logic as `fig02_ssp_range_position.py` and `fig05_africa_ssp_range.py`.")
    lines.append("")
    lines.append("## Country-set membership")
    lines.append("")
    lines.append("- `in_main_set`: True for the **177-country** main analysis set used in the main figures (World Bank member countries with projection coverage).")
    lines.append("- `in_full_coverage_set`: True for the **196-country** full-coverage set (after the code remap) used in the country-set sensitivity analyses.")
    lines.append("- Some rows have both False (e.g., territories outside both filters but present in raw `adm0_projection_vs_observation.csv`).")
    OUT_DICT.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
