#!/usr/bin/env python3
"""Supplementary Tables 7, 9, 17 and 21, built from the country table.

Every table number comes from ``country_table.csv`` (main analysis set,
``in_main_set == True``, N = 177). Two other inputs feed the text around the
tables: the ST7 population sidecar (display columns) and the Fig 4 population
frame (``fig04_capture_class_population``), whose urban populations by capture
class the ST17 caption quotes.

Function to Supplementary Table (see ``docs/ST_TABLES.md``):

  build_st7_severe_undercapture   → ST7  — Countries with severe under-capture
                                            in 2050.
  build_st9_africa_dispersion  → ST9  — Dispersion of African country
                                            positions relative to the SSP
                                            range (R_c).
  build_st17_capture_transitions  → ST17 — Transitions in projection-capture
                                            classes, 2020 → 2050.
  build_st17_urban_population     → ST17 caption — urban population by
                                            capture class, 2020 and 2050.
  build_st21_exceedance_by_group  → ST21 — SSP-range exceedance magnitude by
                                            income / urbanization stage /
                                            climate.

Source: ``<cfg.OUT_ROOT>/06_country_table/country_table.csv``;
        the Fig 4 population frame (fig04_capture_class_population: the anchor test,
        UN WPP 2024 population, World Bank 2024 urban share, GHS-POP 2020
        fallback) for the ST17 caption populations.
Outputs: ``<cfg.OUT_ROOT>/08_tables/`` (CSV plus the printed table as
         Markdown). ST7 and ST9 also write the rows of
         the manuscript table as ``*_display.csv`` (the Supplementary Data
         workbooks are built from them); ST21 keeps its medians and
         Kruskal-Wallis P values unrounded; ST17 also writes the caption's
         urban populations by class (``table_st17_urban_population_by_class.csv``).

------------------------------------------------------------------------------
Metric definitions (notes for each function below)
------------------------------------------------------------------------------

Capture ratio at baseline (2018-2020 adopted anchor):
    u_norm = fcast_baseline / obs_baseline          (column ``u_norm``).
    < 1 = under-capture.

Capture ratio projected to 2050 (the severity metric of Fig 4, ST7 and ST8):
    fct_2050    = (fcast_baseline + slope_fut * 30).clip(lower=0)
                  (projected baseline = its 2020 value; cfg.FCAST_YEARS_TO_TARGET)
    obs_2050    = country_table column = 2018-2020 baseline + slope_obs * 31
                  (baseline centred on 2019; cfg.OBS_YEARS_TO_TARGET)
    u_norm_2050 = fct_2050 / obs_2050          (obs_2050 > 0 only)
    severe     := u_norm_2050 < 0.50
  This is the same derivation as ``10_st16_wilson_intervals.py`` headline 2,
  ``04_severe_population_range.py`` and the ``08_st08_severity_vs_ssp_range.py``
  severity bins.

SSP-upper-bound ratio R_c (the country "position relative to the SSP range"):
    R_c = obs_2050 / ssp_max          (ssp_max = max over SSP1..SSP5)
  Same as ``fig05_africa_ssp_range._ssp_range_position`` (the ``lr`` column
  there is ``log2(obs_2050 / ssp_max)``). R_c divides by ssp_max > 0, so it is
  defined for every African country, including those with a near-zero SSP range.
  > 1 = observation-based 2050 above the top of the SSP1-SSP5 range.

SSP-range status ∈ {beyond, within, below} (beyond := obs_2050 > ssp_max;
below := obs_2050 < ssp_min; within otherwise) comes from the country table's
``beyond_high`` / ``beyond_low`` flags, which cover every country; the
all-country tables (ST7 CSV, ST21 pct_beyond) carry it as ``ssp_range_status``.

------------------------------------------------------------------------------
Definitional choices
------------------------------------------------------------------------------

ST7 severe definition. The "severe under-capture in 2050" set is the
   projected-2050 ratio u_norm_2050 < 0.50, not the baseline ±50 % flag
   ``fail_50pct``. It matches the severity metric in 10_st16_wilson_intervals,
   04_severe_population_range and Fig 4.

ST17 class boundaries. Projection-capture classes use the Fig 4 severity
   bins severe < 0.50 ≤ moderate < 0.80 ≤ adequate, applied to u_norm at
   2020 (baseline) and to u_norm_2050 at 2050
   (fig04_capture_class_population.SEV_BINS). The 2020 column is the baseline
   capture ratio u_norm; the 2050 column is the projected ratio.

ST21 metric and E_Polar. ST21 reports the physical-scale gap
   pp = (obs_2050 - ssp_max) × 100 and the ratio-scale R_c over the blocks
   income / urbanization stage / climate, as the figure companion
   ``si17_ssp_magnitude.py`` does. E_Polar (n = 2) is dropped from the climate
   block only. Group medians and Kruskal-Wallis P are reported per block.

Urbanization-stage labels. ``urban_group`` values
   {Low_urban, LowerMid_urban, UpperMid_urban, High_urban} are shown with the
   manuscript's urbanization-stage labels (low / lower-mid / upper-mid / high)
   in the display columns.

ST17 caption populations. The urban populations by class are the Fig 4
   ones: fig04_capture_class_population builds its population frame (UN WPP 2024
   population × fixed World Bank 2024 urban share, 2020 and 2050) and classes,
   and build_st17_urban_population sums it by class. It stops unless the frame
   holds exactly the ST17 countries in the same 2020 and 2050 classes, so the
   caption's populations and the table's counts describe one classification.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from decimal import ROUND_HALF_UP, Decimal

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

from urban_land_projections import pipeline_config as cfg  # noqa: E402

# The Fig 4 script, whose population frame the ST17 caption quotes.
sys.path.insert(0, str(Path(_HERE).parent / "07_figures"))

# ── Paths ──────────────────────────────────────────────────────────
COUNTRY_TABLE_CSV = (Path(cfg.OUT_ROOT) / "06_country_table" / "country_table.csv")
OUT_DIR = Path(cfg.OUT_ROOT) / "08_tables"

# ST7 population sidecar (written by 04_severe_population_range.py): per-iso3
# 2050 population and the fixed-2024-share (lower) and WUP-2025-projected-share
# (upper) urban-population bounds. Used by the ST7 display layer only, for the
# columns Pop. 2050 (M), Urban pop. 2050, fixed 2024 (M) and Urban pop. 2050,
# projected share (M).
ST7_POP_SIDECAR = (Path(cfg.OUT_ROOT) / "06_country_table" / "severe_urban_population_range.csv")

# ── Canonical orderings ────────────────────────────────────────────
INCOME_ORDER = ["Low_income", "LowerMiddle_income",
                "UpperMiddle_income", "High_income"]
URBAN_ORDER = ["Low_urban", "LowerMid_urban", "UpperMid_urban", "High_urban"]
CLIMATE_ORDER = ["A_Tropical", "B_Arid", "C_Temperate", "D_Cold", "E_Polar"]

# Display labels of the urbanization stages.
URBAN_STAGE_LABEL = {
    "Low_urban": "low urbanization stage",
    "LowerMid_urban": "lower-mid urbanization stage",
    "UpperMid_urban": "upper-mid urbanization stage",
    "High_urban": "high urbanization stage",
}

# ── Projection-capture class bins: severe < 0.50 ≤ moderate < 0.80
#    ≤ adequate. Identical to 08_st08_severity_vs_ssp_range.SEV_BINS. ──────
CLASS_BINS = [0.0, 0.50, 0.80, np.inf]
CLASS_KEYS = ["severe", "moderate", "adequate"]

# ST17 caption populations: Fig 4's main-variant anchor test.
FIG4_ANCHOR_CSV = "adm0_projection_vs_observation.csv"
BILLION = 1e9

# ── Display label maps of the rendered tables (wording as printed) ─────
INCOME_DOCX = {
    "Low_income": "Low", "LowerMiddle_income": "Lower-middle",
    "UpperMiddle_income": "Upper-middle", "High_income": "High",
}
CLIMATE_DOCX = {
    "A_Tropical": "Tropical", "B_Arid": "Arid", "C_Temperate": "Temperate",
    "D_Cold": "Cold", "E_Polar": "Polar",
}
URBAN_DOCX = {
    "Low_urban": "Low", "LowerMid_urban": "Lower-middle",
    "UpperMid_urban": "Upper-middle", "High_urban": "High",
}


def _round_half_up(x: float, places: int) -> Decimal:
    """Round half up (the convention of the printed tables), display only."""
    q = Decimal(1).scaleb(-places)
    return Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP)


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a Markdown table from already-formatted string cells."""
    out = "| " + " | ".join(headers) + " |\n"
    out += "|" + "|".join(["---"] * len(headers)) + "|\n"
    for r in rows:
        out += "| " + " | ".join(r) + " |\n"
    return out


# ── Shared loaders / derived columns ───────────────────────────────
def load_main_set() -> pd.DataFrame:
    """Main-set countries (N = 177) with the derived capture metrics added."""
    df = pd.read_csv(COUNTRY_TABLE_CSV)
    b = df[df["in_main_set"] == True].copy()  # noqa: E712
    b = b.reset_index(drop=True)

    # Projected-2050 capture ratio (severity metric — see header). obs_2050
    # is the country-table column (baseline + slope_obs * cfg.OBS_YEARS_TO_TARGET).
    b["fct_2050"] = (b["fcast_baseline"]
                     + b["slope_fut"] * cfg.FCAST_YEARS_TO_TARGET).clip(lower=0)
    b["u_norm_2050"] = np.where(b["obs_2050"] > 0,
                                b["fct_2050"] / b["obs_2050"], np.nan)

    # SSP-range status for every country, from the country table's range flags.
    b["ssp_range_status"] = np.select(
        [b["beyond_high"].eq(True), b["beyond_low"].eq(True)],
        ["beyond", "below"], default="within")

    # SSP-upper-bound ratio R_c and its physical-gap twin (pp).
    b["R_c"] = np.where(b["ssp_max"] > 0, b["obs_2050"] / b["ssp_max"], np.nan)
    b["log2_R_c"] = np.log2(b["R_c"].where(b["R_c"] > 0))
    b["pp_gap"] = (b["obs_2050"] - b["ssp_max"]) * 100.0

    # Capture classes at 2020 (baseline u_norm) and 2050 (projected).
    b["class_2020"] = pd.cut(b["u_norm"], bins=CLASS_BINS, labels=CLASS_KEYS,
                             right=False, include_lowest=True).astype(str)
    b["class_2050"] = pd.cut(b["u_norm_2050"], bins=CLASS_BINS,
                             labels=CLASS_KEYS, right=False,
                             include_lowest=True).astype(str)
    return b


# ── ST7 ─────────────────────────────────────────────────────────────
def build_st7_severe_undercapture(b: pd.DataFrame) -> pd.DataFrame:
    """ST7 — country list of severe under-capture in 2050.

    Severe := u_norm_2050 < 0.50 (projected-2050 capture ratio; see the
    ST7 severe definition in the module docstring).
    Sorted worst-first (smallest u_norm_2050). Columns kept are all
    country_table-derived; ``ssp_range_status`` is the all-country SSP-range status.
    """
    sev = b[b["u_norm_2050"] < 0.50].copy()
    sev = sev.sort_values("u_norm_2050").reset_index(drop=True)
    out = pd.DataFrame({
        "iso3": sev["wb_a3"],
        "country_name": sev["country_name"],
        "income_group": sev["income_group"],
        "urbanization_stage": sev["urban_group"].map(URBAN_STAGE_LABEL),
        "climate_zone": sev["climate_zone"],
        "is_africa": sev["is_africa"],
        "obs_baseline_pp": (sev["obs_baseline"] * 100).round(3),
        "fcast_baseline_pp": (sev["fcast_baseline"] * 100).round(3),
        "obs_2050_pp": (sev["obs_2050"] * 100).round(3),
        "fcast_2050_pp": (sev["fct_2050"] * 100).round(3),
        "u_norm_2050": sev["u_norm_2050"].round(4),
        "pct_captured_2050": (sev["u_norm_2050"] * 100).round(1),
        "ssp_range_status": sev["ssp_range_status"],
    })
    return out


# ── ST9 ─────────────────────────────────────────────────────────────
def build_st9_africa_dispersion(b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ST9 — dispersion of African country positions relative to SSP range.

    Africa-only (is_africa). Position metric = R_c = obs_2050 / ssp_max
    (see header). Returns two frames:
      (per_country) every African country's R_c, log2 R_c, ssp_range_status;
      (summary)     dispersion summary stats of R_c and log2 R_c (the
                    above / within / below counts are in the display rows
                    and the per-country ssp_range_status).
    """
    af = b[b["is_africa"] == True].copy()  # noqa: E712
    af = af.sort_values("R_c", ascending=False).reset_index(drop=True)

    per_country = pd.DataFrame({
        "iso3": af["wb_a3"],
        "country_name": af["country_name"],
        "income_group": af["income_group"],
        "urbanization_stage": af["urban_group"].map(URBAN_STAGE_LABEL),
        "climate_zone": af["climate_zone"],
        "obs_2050_pp": (af["obs_2050"] * 100).round(3),
        "ssp_upper_bound_pp": (af["ssp_max"] * 100).round(3),
        "R_c": af["R_c"].round(4),
        "log2_R_c": af["log2_R_c"].round(4),
        "ssp_range_status": af["ssp_range_status"],
    })

    rc = af["R_c"].dropna()
    lr = af["log2_R_c"].dropna()
    summary = pd.DataFrame([
        dict(metric="R_c (obs_2050 / SSP upper bound)", n=int(rc.shape[0]),
             median=round(float(rc.median()), 3),
             q25=round(float(rc.quantile(0.25)), 3),
             q75=round(float(rc.quantile(0.75)), 3),
             iqr=round(float(rc.quantile(0.75) - rc.quantile(0.25)), 3),
             min=round(float(rc.min()), 3), max=round(float(rc.max()), 3),
             mean=round(float(rc.mean()), 3), sd=round(float(rc.std()), 3)),
        dict(metric="log2 R_c", n=int(lr.shape[0]),
             median=round(float(lr.median()), 3),
             q25=round(float(lr.quantile(0.25)), 3),
             q75=round(float(lr.quantile(0.75)), 3),
             iqr=round(float(lr.quantile(0.75) - lr.quantile(0.25)), 3),
             min=round(float(lr.min()), 3), max=round(float(lr.max()), 3),
             mean=round(float(lr.mean()), 3), sd=round(float(lr.std()), 3)),
    ])
    return per_country, summary


# ── ST17 ─────────────────────────────────────────────────────────────
def build_st17_capture_transitions(b: pd.DataFrame) -> pd.DataFrame:
    """ST17 — transitions in projection-capture classes, 2020 → 2050.

    Cross-tab of class_2020 (baseline u_norm) against class_2050 (projected
    u_norm_2050), classes severe / moderate / adequate. Rows = 2020
    class, columns = 2050 class. A ``__row_total__`` column and a margins row
    are appended for readability.
    """
    ct = pd.crosstab(b["class_2020"], b["class_2050"])
    ct = ct.reindex(index=CLASS_KEYS, columns=CLASS_KEYS, fill_value=0)
    ct.index.name = "class_2020"
    ct.columns.name = "class_2050"

    out = ct.copy()
    out["row_total_2020"] = out.sum(axis=1)
    col_tot = out.sum(axis=0)
    col_tot.name = "col_total_2050"
    out = pd.concat([out, col_tot.to_frame().T])
    # Tidy: bring class_2020 out as a column.
    out = out.reset_index().rename(columns={"index": "class_2020"})
    return out


def _fig4():
    """The Fig 4 script (fig04_capture_class_population), imported on first use."""
    import fig04_capture_class_population
    return fig04_capture_class_population


def fig4_population_frame() -> pd.DataFrame:
    """Fig 4's population frame: one row per main-set country with its urban
    population in 2020 and 2050 and its capture class in both years."""
    fig4 = _fig4()
    return fig4._stakes_frame(fig4._main_set_anchor(FIG4_ANCHOR_CSV),
                              *fig4._stakes_inputs())


def build_st17_urban_population(b: pd.DataFrame,
                                frame: pd.DataFrame) -> pd.DataFrame:
    """ST17 caption — urban population by capture class, 2020 and 2050.

    ``frame`` is the Fig 4 population frame (fig4_population_frame), keyed by
    the anchor-test country code. Rows severe / moderate / adequate / total:
    countries and urban population (billions, unrounded) in each 2020 and
    2050 class. Stops unless the frame holds exactly the countries of ``b``
    with the same class_2020 and class_2050, and every urban population.
    """
    f = frame.assign(wb_a3=cfg.remap_wb_a3(frame["wb_a3"]))
    codes, master = set(f["wb_a3"]), set(b["wb_a3"])
    dup = sorted(set(f.loc[f["wb_a3"].duplicated(), "wb_a3"]))
    missing, extra = sorted(master - codes), sorted(codes - master)
    if dup or missing or extra:
        raise ValueError(f"Fig 4 population frame vs ST17 countries: missing "
                         f"{missing}, extra {extra}, duplicated {dup}")
    f = f.set_index("wb_a3").loc[b["wb_a3"]]
    pops = ["urban_pop_2020", "urban_pop_2050"]
    no_pop = sorted(f.index[f[pops].isna().any(axis=1)])
    if no_pop:
        raise ValueError(f"no urban population in the Fig 4 frame for {no_pop}")
    differ = sorted(
        f.index[(f["sev_2020"].astype(str).to_numpy() != b["class_2020"].to_numpy())
                | (f["sev_2050"].astype(str).to_numpy() != b["class_2050"].to_numpy())])
    if differ:
        raise ValueError(f"Fig 4 capture classes differ from the ST17 matrix for "
                         f"{differ}")
    rows = []
    for k in CLASS_KEYS + ["total"]:
        in20 = (f["sev_2020"].astype(str) == k) | (k == "total")
        in50 = (f["sev_2050"].astype(str) == k) | (k == "total")
        rows.append({
            "capture_class": k,
            "n_2020": int(in20.sum()),
            "urban_pop_2020_billion": float(f.loc[in20, "urban_pop_2020"].sum()) / BILLION,
            "n_2050": int(in50.sum()),
            "urban_pop_2050_billion": float(f.loc[in50, "urban_pop_2050"].sum()) / BILLION,
        })
    return pd.DataFrame(rows)


# ── ST21 ─────────────────────────────────────────────────────────────
def _kruskal_p(sub: pd.DataFrame, by: str, value: str) -> float:
    """Kruskal-Wallis P across the groups of ``by`` (NaN if scipy missing)."""
    try:
        from scipy.stats import kruskal
    except Exception:  # pragma: no cover - scipy is in env, defensive only
        return float("nan")
    samples = [g[value].dropna().values
               for _, g in sub.groupby(by, observed=True)]
    samples = [s for s in samples if len(s) > 0]
    if len(samples) < 2:
        return float("nan")
    try:
        _, p = kruskal(*samples)
        return float(p)
    except Exception:
        return float("nan")


def build_st21_exceedance_by_group(b: pd.DataFrame) -> pd.DataFrame:
    """ST21 — SSP-range exceedance magnitude by income / urbanization / climate.

    Two metrics per group (mirrors si17_ssp_magnitude.py):
      pp_gap_median  — physical gap (obs_2050 − SSP upper bound) × 100, pp
                       (Kruskal-Wallis P per block).
      R_c_median     — obs_2050 / SSP upper bound; the ratio scale is
                       sensitive to small SSP upper bounds.
      pct_beyond     — share of the group above the SSP range (all countries,
                       from beyond_high).
    E_Polar (n = 2) dropped from the climate block only. KW P is reported
    per block (same P for every row of a block). Medians and P values are
    written unrounded.
    """
    blocks = [
        ("income_group", INCOME_ORDER, lambda s: s, "income"),
        ("urban_group", URBAN_ORDER,
         lambda s: s.map(URBAN_STAGE_LABEL), "urbanization stage"),
        ("climate_zone",
         [c for c in CLIMATE_ORDER if c != "E_Polar"],
         lambda s: s, "climate"),
    ]
    rows = []
    for col, order, relabel, block_name in blocks:
        sub = b.copy()
        if col == "climate_zone":
            sub = sub[sub["climate_zone"] != "E_Polar"]
        kw_pp = _kruskal_p(sub, col, "pp_gap")
        kw_rc = _kruskal_p(sub, col, "R_c")
        for g in order:
            cell = sub[sub[col] == g]
            if len(cell) == 0:
                continue
            disp = relabel(pd.Series([g])).iloc[0]
            rows.append(dict(
                block=block_name,
                group=disp,
                n=len(cell),
                pp_gap_median=float(cell["pp_gap"].median()),
                R_c_median=float(cell["R_c"].median()),
                log2_R_c_median=float(cell["log2_R_c"].median()),
                pct_beyond=round(100.0 * float((cell["ssp_range_status"] == "beyond").mean()), 1),
                kw_p_pp_gap=kw_pp,
                kw_p_R_c=kw_rc,
            ))
    return pd.DataFrame(rows)


# ── Markdown renderers ──────────────────────────────────────────────
# Each rendered table reproduces the printed table: the title is the
# caption's lead sentence and the columns are the printed columns, in order
# and wording. No explanatory prose is emitted; the CSVs hold the full
# machine-readable data.

def st7_display_frame(st7: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """ST7 — the rows of the 9-column printed table, sorted by 2050 population.

    Display-only join of the population sidecar
    (severe_urban_population_range.csv) onto the analytical ST7 set for the
    printed population columns (in millions, unrounded).
    """
    pop = pd.read_csv(ST7_POP_SIDECAR)[
        ["iso3", "pop_2050", "urban_pop_2050_lower", "urban_pop_2050_upper"]
    ]
    # 04_severe_population_range writes the sidecar from the same country table with the same
    # severe rule, so the two country sets must match; stop rather than
    # print blank cells.
    missing = sorted(set(st7["iso3"]) - set(pop["iso3"]))
    extra = sorted(set(pop["iso3"]) - set(st7["iso3"]))
    if missing or extra:
        raise SystemExit(
            f"{ST7_POP_SIDECAR} does not match the ST7 severe set (missing "
            f"{missing}, extra {extra}). Rerun "
            "06_country_table/04_severe_population_range.py after "
            "06_country_table/01_country_table.py.")
    disp = st7.merge(pop, on="iso3", how="left")
    # Above-SSP-range flag := obs_2050 > SSP upper bound (the raw range test).
    above = (b.set_index("wb_a3")["obs_2050"] > b.set_index("wb_a3")["ssp_max"])
    disp["above_ssp"] = disp["iso3"].map(
        lambda i: "Yes" if bool(above.get(i, False)) else "No")
    disp = disp.sort_values("pop_2050", ascending=False).reset_index(drop=True)
    return pd.DataFrame({
        "iso3": disp["iso3"],
        "country_name": disp["country_name"],
        "income_group": disp["income_group"],
        "climate_zone": disp["climate_zone"],
        "pop_2050_m": disp["pop_2050"] / 1e6,
        "urban_pop_2050_fixed_2024_m": disp["urban_pop_2050_lower"] / 1e6,
        "u_norm_2050": disp["u_norm_2050"],
        "severe_2050": "Yes",  # every row of the ST7 set is severe by construction
        "above_ssp_range": disp["above_ssp"],
        "urban_pop_2050_projected_share_m": disp["urban_pop_2050_upper"] / 1e6,
    })


def render_st7_md(st7: pd.DataFrame, b: pd.DataFrame) -> str:
    """ST7 — 9-column printed table (sorted by total 2050 population)."""
    title = "# Supplementary Table 7. Countries with severe under-capture in 2050"
    headers = [
        "Country", "Income group", "Climate zone", "Pop. 2050 (M)",
        "Urban pop. 2050, fixed 2024 (M)", "Projection/observation-based 2050 ratio",
        "Severe under-capture", "Above SSP range",
        "Urban pop. 2050, projected share (M)",
    ]
    rows = []
    for _, r in st7_display_frame(st7, b).iterrows():
        rows.append([
            str(r["country_name"]),
            INCOME_DOCX.get(r["income_group"], str(r["income_group"])),
            CLIMATE_DOCX.get(r["climate_zone"], str(r["climate_zone"])),
            f"{r['pop_2050_m']:.1f}",
            f"{r['urban_pop_2050_fixed_2024_m']:.1f}",
            f"{r['u_norm_2050']:.4f}",
            r["severe_2050"],
            r["above_ssp_range"],
            f"{r['urban_pop_2050_projected_share_m']:.1f}",
        ])
    return title + "\n\n" + _md_table(headers, rows)


def st9_display_frame(b: pd.DataFrame) -> pd.DataFrame:
    """ST9 — the printed Quantity | Value rows (value cells as printed).

    Summarises the R_c values over the African / non-African main-set split,
    as the printed table reports them. Display-only.
    """
    af = b[b["is_africa"] == True]   # noqa: E712
    na = b[b["is_africa"] == False]  # noqa: E712
    n_tot = len(b)
    la = af["log2_R_c"].dropna()
    ln = na["log2_R_c"].dropna()
    iqr = lambda s: float(s.quantile(0.75) - s.quantile(0.25))  # noqa: E731
    iqr_ratio = iqr(la) / iqr(ln)
    sd_ratio = float(la.std()) / float(ln.std())
    try:
        from scipy.stats import fligner, levene
        fligner_p = float(fligner(la, ln).pvalue)
        # Levene with center="mean".
        levene_p = float(levene(la, ln, center="mean").pvalue)
    except Exception:  # pragma: no cover - scipy is in env, defensive only
        fligner_p = levene_p = float("nan")

    # Africa above-range count after the single global-affine baseline
    # recalibration (the ED4 global-affine scheme), display only. As in ED4,
    # forecast_2020 is fitted to the observed level in 2020 (the 2019-centred
    # anchor plus one year of slope_obs), so the calibrated SSP endpoints and
    # obs_2050 are both 2050 values; the country table must carry the
    # 31-year obs_2050.
    cfg.check_obs_2050_horizon(b)
    f = b["fcast_baseline"].values
    o = cfg.observed_at_forecast_base(b)
    A = np.column_stack([np.ones_like(f), f])
    coef, *_ = np.linalg.lstsq(A, o, rcond=None)
    a_g, b_g = float(coef[0]), float(coef[1])
    ssp_cal = np.column_stack(
        [a_g + b_g * b[c].values for c in ["SSP1", "SSP2", "SSP3", "SSP4", "SSP5"]]
    ).max(axis=1)
    above_cal = b["obs_2050"].values > ssp_cal
    n_recal = int(above_cal[(b["is_africa"] == True).values].sum())  # noqa: E712

    n_af = len(af)
    n_beyond = int((af["ssp_range_status"] == "beyond").sum())
    n_within = int((af["ssp_range_status"] == "within").sum())
    n_below = int((af["ssp_range_status"] == "below").sum())
    flig_ns = "" if fligner_p < 0.05 else ", n.s."
    lev_ns = "" if levene_p < 0.05 else ", n.s."
    rows = [
        ["African countries in the main analysis set", f"{n_af} of {n_tot}"],
        ["Above the SSP range in 2050", f"{n_beyond} of {n_af}"],
        ["Within the SSP range in 2050", f"{n_within} of {n_af}"],
        ["Below the SSP range in 2050", f"{n_below} of {n_af}"],
        ["Median Rᴄ, African / non-African",
         f"{_round_half_up(af['R_c'].median(), 2)}× / "
         f"{_round_half_up(na['R_c'].median(), 2)}×"],
        ["IQR ratio of log2(Rc), African ÷ non-African",
         f"{_round_half_up(iqr_ratio, 2)}×; Fligner P = "
         f"{_round_half_up(fligner_p, 3)}{flig_ns}"],
        ["S.D. ratio of log2(Rc), African ÷ non-African",
         f"{_round_half_up(sd_ratio, 2)}×; Levene P = "
         f"{_round_half_up(levene_p, 3)}{lev_ns}"],
        ["Above the SSP range after a single global-affine recalibration",
         f"{n_recal} of {n_af}"],
    ]
    return pd.DataFrame(rows, columns=["quantity", "value"])


def render_st9_md(b: pd.DataFrame) -> str:
    """ST9 — printed Quantity | Value key-value table."""
    title = ("# Supplementary Table 9. Dispersion of African country positions "
             "relative to the SSP range")
    rows = st9_display_frame(b).values.tolist()
    return title + "\n\n" + _md_table(["Quantity", "Value"], rows)


def render_st17_md(st17: pd.DataFrame) -> str:
    """ST17 — 5-column printed transition matrix (2020 → 2050 capture classes)."""
    title = ("# Supplementary Table 17. Transitions in projection-capture classes "
             "from 2020 to 2050")
    headers = [
        "2020 projection-capture class", "Severe under-capture in 2050",
        "Moderate under-capture in 2050", "Adequate capture in 2050",
        "Row total",
    ]
    row_label = {
        "severe": "Severe in 2020", "moderate": "Moderate in 2020",
        "adequate": "Adequate in 2020", "col_total_2050": "Column total",
    }
    rows = []
    for _, r in st17.iterrows():
        key = r["class_2020"]
        rows.append([
            row_label.get(key, str(key)),
            f"{int(r['severe'])}", f"{int(r['moderate'])}",
            f"{int(r['adequate'])}", f"{int(r['row_total_2020'])}",
        ])
    return title + "\n\n" + _md_table(headers, rows)


def render_st21_md(b: pd.DataFrame) -> str:
    """ST21 — 5-column printed exceedance-by-group table.

    "Grouping variable" ∈ {Income, Urbanization stage, Climate}; group cells in
    printed wording; gap as signed pp (2 dp), Rc as ×(2 dp). The displayed group
    medians are rounded once from the ``pp_gap`` / ``R_c`` columns at full
    precision. Grouping (E_Polar dropped from the climate block only) as in
    build_st21_exceedance_by_group.
    """
    title = ("# Supplementary Table 21. Magnitude of 2050 SSP-range exceedance "
             "by income group, urbanization stage and climate zone")
    headers = [
        "Grouping variable", "Group", "Countries (n)",
        "Median SSP-range exceedance gap (pp)",
        "Median SSP upper-bound ratio, Rc (×)",
    ]
    blocks = [
        ("Income", "income_group", INCOME_ORDER, INCOME_DOCX),
        ("Urbanization stage", "urban_group", URBAN_ORDER, URBAN_DOCX),
        ("Climate", "climate_zone",
         [c for c in CLIMATE_ORDER if c != "E_Polar"], CLIMATE_DOCX),
    ]
    rows = []
    for block_name, col, order, label in blocks:
        sub = b[b["climate_zone"] != "E_Polar"] if col == "climate_zone" else b
        for g in order:
            cell = sub[sub[col] == g]
            if len(cell) == 0:
                continue
            rows.append([
                block_name,
                label.get(g, str(g)),
                f"{len(cell)}",
                f"{_round_half_up(float(cell['pp_gap'].median()), 2):+}",
                f"{_round_half_up(float(cell['R_c'].median()), 2)}",
            ])
    return title + "\n\n" + _md_table(headers, rows)


# ── Orchestration ───────────────────────────────────────────────────
def main() -> None:
    b = load_main_set()
    # Stop before the first write when the country table's obs_2050 is not the
    # 31-year value the ST9 recalibration row needs (render_st9_md checks
    # again for direct callers). Every table and its display rows are built
    # before anything is written.
    cfg.check_obs_2050_horizon(b)
    print(f"Loaded {len(b)} main-set countries from {COUNTRY_TABLE_CSV.name}")

    st7 = build_st7_severe_undercapture(b)
    st9_country, st9_summary = build_st9_africa_dispersion(b)
    st17 = build_st17_capture_transitions(b)
    st17_pop = build_st17_urban_population(b, fig4_population_frame())
    st21 = build_st21_exceedance_by_group(b)
    outputs = {
        # ST7: full raw columns; md and _display.csv = the printed 9-column rows
        "table_st07_severe_undercapture_2050.csv": st7,
        "table_st07_severe_undercapture_2050_display.csv": st7_display_frame(st7, b),
        "table_st07_severe_undercapture_2050.md": render_st7_md(st7, b),
        # ST9: positions and dispersion summary; md and _display.csv = printed rows
        "table_st09_africa_dispersion_positions.csv": st9_country,
        "table_st09_africa_dispersion_summary.csv": st9_summary,
        "table_st09_africa_dispersion_display.csv": st9_display_frame(b),
        "table_st09_africa_dispersion_summary.md": render_st9_md(b),
        # ST17 / ST21: CSV and the printed md table
        "table_st17_capture_class_transitions.csv": st17,
        "table_st17_capture_class_transitions.md": render_st17_md(st17),
        "table_st17_urban_population_by_class.csv": st17_pop,
        "table_st21_exceedance_by_group.csv": st21,
        "table_st21_exceedance_by_group.md": render_st21_md(b),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, content in outputs.items():
        if isinstance(content, pd.DataFrame):
            content.to_csv(OUT_DIR / name, index=False)
        else:
            (OUT_DIR / name).write_text(content)
    n_beyond = int((st9_country["ssp_range_status"] == "beyond").sum())
    print(f"  ST7  severe under-capture 2050: n = {len(st7)}")
    print(f"  ST9  Africa R_c dispersion: n = {len(st9_country)} "
          f"(beyond {n_beyond}/{len(st9_country)})")
    print("  ST17 capture-class transitions 2020→2050; urban population "
          "(billion) by class, 2020 / 2050:")
    for r in st17_pop.itertuples(index=False):
        print(f"       {r.capture_class:9s} {r.urban_pop_2020_billion:.4f} "
              f"(n = {r.n_2020}) / {r.urban_pop_2050_billion:.4f} (n = {r.n_2050})")
    print("  ST21 exceedance by group")
    print(f"\nWrote {len(outputs)} files to {OUT_DIR}")

if __name__ == "__main__":
    main()
