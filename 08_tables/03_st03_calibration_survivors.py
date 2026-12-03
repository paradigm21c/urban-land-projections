#!/usr/bin/env python3
"""Supplementary Table 3 — Countries remaining above the SSP range after all calibration tests.

Re-fits the three calibration schemes of Extended Data Fig. 4
(ed04_baseline_calibration.py: global affine, income-group affine, isotonic)
on the country table and lists the countries whose observation-based 2050
urban land fraction exceeds the calibrated upper bound of the SSP range under
all three schemes.

Source: <OUT_ROOT>/06_country_table/country_table.csv, in_main_set == True (N = 177)
Output: <OUT_ROOT>/08_tables/table_st03_calibration_survivors.{md,csv}
The Supplementary Data workbook table_st03_calibration_survivors.xlsx is
written by 09_supplementary_data/01_build_workbooks.py from the CSV.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from urban_land_projections import pipeline_config as cfg

# The isotonic scheme is ED 4's fit_isotonic (urban_land_projections.calibration; slope-1
# shift outside the fit support).
from urban_land_projections.calibration import fit_isotonic  # noqa: E402

COUNTRY_TABLE_CSV = (Path(cfg.OUT_ROOT) / "06_country_table" / "country_table.csv")

OUT_DIRS = [
    Path(cfg.OUT_ROOT) / "08_tables",
]
BASENAME = "table_st03_calibration_survivors"


def fit_global_affine(f: np.ndarray, o: np.ndarray) -> tuple[float, float]:
    A = np.column_stack([np.ones_like(f), f])
    coef, *_ = np.linalg.lstsq(A, o, rcond=None)
    return float(coef[0]), float(coef[1])


def apply_calibration(f_values: np.ndarray, scheme: str,
                      df_train: pd.DataFrame, params: dict) -> np.ndarray:
    if scheme == "global":
        a, b = params["global"]
        return a + b * f_values
    if scheme == "income":
        out = np.copy(f_values).astype(float)
        for ig in df_train["income_group"].unique():
            if pd.isna(ig):
                continue
            mask = (df_train["income_group"] == ig).values
            a, b = params["income"][ig]
            out[mask] = a + b * f_values[mask]
        return out
    if scheme == "isotonic":
        return params["isotonic"](f_values)
    raise ValueError(scheme)


def compute_per_country(b: pd.DataFrame) -> pd.DataFrame:
    """Return per-country roster with calibrated 2050 predictions and upper bounds.

    As in ED 4, every scheme maps forecast_2020 to the observed level in 2020
    (pipeline_config.observed_at_forecast_base: the 2019-centred anchor plus
    one year of slope_obs), so the calibrated SSP upper bounds and obs_2050
    are both 2050 values. Stops unless the country table carries the
    31-year obs_2050 (pipeline_config.check_obs_2050_horizon).
    """
    cfg.check_obs_2050_horizon(b)
    f = b["fcast_baseline"].values
    o = cfg.observed_at_forecast_base(b)

    a_g, b_g = fit_global_affine(f, o)
    income_params = {}
    for ig in b["income_group"].unique():
        if pd.isna(ig):
            continue
        mask = (b["income_group"] == ig).values
        income_params[ig] = fit_global_affine(f[mask], o[mask])
    iso = fit_isotonic(f, o)
    params = {"global": (a_g, b_g), "income": income_params, "isotonic": iso}

    obs_2050 = b["obs_2050"].values

    results = {}
    for s in ["global", "income", "isotonic"]:
        ssp_cols_cal = {
            c: apply_calibration(b[c].values, s, b, params)
            for c in ["SSP1", "SSP2", "SSP3", "SSP4", "SSP5"]
        }
        ssp_arr = np.column_stack(
            [ssp_cols_cal[c] for c in ["SSP1", "SSP2", "SSP3", "SSP4", "SSP5"]]
        )
        ssp_max_cal = ssp_arr.max(axis=1)
        above = obs_2050 > ssp_max_cal
        residual = obs_2050 - ssp_max_cal  # positive = above-call
        results[s] = {"ssp_max": ssp_max_cal, "above": above, "residual": residual}

    out = b[["wb_a3", "country_name", "income_group", "climate_zone"]].copy()
    out["obs_2050_pp"] = obs_2050 * 100.0
    out["ssp_upper_bound_global_affine_pp"] = results["global"]["ssp_max"] * 100.0
    out["ssp_upper_bound_income_affine_pp"] = results["income"]["ssp_max"] * 100.0
    out["ssp_upper_bound_isotonic_pp"] = results["isotonic"]["ssp_max"] * 100.0
    out["residual_global_pp"] = results["global"]["residual"] * 100.0
    out["residual_income_pp"] = results["income"]["residual"] * 100.0
    out["residual_isotonic_pp"] = results["isotonic"]["residual"] * 100.0
    out["above_global"] = results["global"]["above"]
    out["above_income"] = results["income"]["above"]
    out["above_isotonic"] = results["isotonic"]["above"]

    # Intersection: above under all three schemes
    out["irreducible"] = (out["above_global"] & out["above_income"]
                          & out["above_isotonic"])
    # gap_min_pp = smallest above-call residual across the 3 schemes (only
    # meaningful where all three are positive)
    out["gap_min_pp"] = np.minimum.reduce([
        out["residual_global_pp"].values,
        out["residual_income_pp"].values,
        out["residual_isotonic_pp"].values,
    ])
    return out


def build_roster(per_country: pd.DataFrame) -> pd.DataFrame:
    roster = per_country[per_country["irreducible"]].copy()
    roster = roster.sort_values("gap_min_pp", ascending=False).reset_index(drop=True)
    out = pd.DataFrame({
        "iso3": roster["wb_a3"],
        "country_name": roster["country_name"],
        "income_group": roster["income_group"],
        "climate_zone": roster["climate_zone"],
        "obs_2050_pp": roster["obs_2050_pp"].round(2),
        "ssp_upper_bound_global_affine_pp": roster["ssp_upper_bound_global_affine_pp"].round(2),
        "ssp_upper_bound_income_affine_pp": roster["ssp_upper_bound_income_affine_pp"].round(2),
        "ssp_upper_bound_isotonic_pp": roster["ssp_upper_bound_isotonic_pp"].round(2),
        "gap_min_pp": roster["gap_min_pp"].round(2),
    })
    return out


# Display layer: the printed Supplementary Table 3. The CSV keeps every column
# (iso3, …) because 04_st04_demand_allocation.py reads the roster `iso3` column;
# only the rendered .md restricts to and renames the printed columns.
DOCX_TITLE = ("# Supplementary Table 3. Countries remaining above the SSP "
              "range after all calibration tests")
DISPLAY_COLS = [
    "country_name", "income_group", "climate_zone", "obs_2050_pp",
    "ssp_upper_bound_global_affine_pp", "ssp_upper_bound_income_affine_pp",
    "ssp_upper_bound_isotonic_pp", "gap_min_pp",
]
DISPLAY_HEADERS = {
    "country_name": "Country",
    "income_group": "Income group",
    "climate_zone": "Climate zone",
    "obs_2050_pp": "Observation-based 2050 (pp)",
    "ssp_upper_bound_global_affine_pp": "Global affine SSP upper bound (pp)",
    "ssp_upper_bound_income_affine_pp": "Income-affine SSP upper bound (pp)",
    "ssp_upper_bound_isotonic_pp": "Isotonic SSP upper bound (pp)",
    "gap_min_pp": "Min. residual (pp)",
}


def display_table(roster: pd.DataFrame) -> pd.DataFrame:
    """Printed-table column subset and headers (for the .md only)."""
    return roster[DISPLAY_COLS].rename(columns=DISPLAY_HEADERS)


def render_md(roster: pd.DataFrame, n_total: int) -> str:
    head = DOCX_TITLE + "\n\n"

    cols = DISPLAY_COLS
    header_row = "| " + " | ".join(DISPLAY_HEADERS[c] for c in cols) + " |\n"
    sep_row = "|" + "|".join(["---"] * len(cols)) + "|\n"
    body = ""
    for _, r in roster.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append(f"{v:.2f}")
            elif pd.isna(v):
                cells.append("")
            else:
                cells.append(str(v))
        body += "| " + " | ".join(cells) + " |\n"
    return head + header_row + sep_row + body


def main():
    df = pd.read_csv(COUNTRY_TABLE_CSV)
    b = df[df["in_main_set"]].copy().reset_index(drop=True)
    n_total = len(b)
    print(f"Main-set countries: {n_total}")

    per_country = compute_per_country(b)
    roster = build_roster(per_country)
    n_irr = len(roster)
    print(f"Above the SSP range under all three schemes: N = {n_irr}")

    md_text = render_md(roster, n_total)

    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        md_path = d / f"{BASENAME}.md"
        csv_path = d / f"{BASENAME}.csv"
        md_path.write_text(md_text)
        roster.to_csv(csv_path, index=False)
        print(f"  Wrote {md_path}")
        print(f"  Wrote {csv_path}")

    print("\nTop 5 by gap_min_pp:")
    for _, r in roster.head(5).iterrows():
        print(f"  {r['iso3']}  {r['country_name'][:30]:30s}  gap_min={r['gap_min_pp']:.2f} pp")
    print("Done.")


if __name__ == "__main__":
    main()
