# -*- coding: utf-8 -*-
"""
World Bank country grouping (income x urbanization), for 2024 (main) and 2021 (SI 4 vintage).

Outputs (GROUPING_DIR), per target year:
  - income_urbanization_groups_<year>.csv: countries with an income group
  - income_urbanization_groups_<year>_all_entities.csv: also the aggregates, for checking
  - _only_in_urban_codes.csv, _only_in_income_codes.csv, _missing_income_rows.csv: diagnostics
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

from urban_land_projections.pipeline_config import DATA_ROOT, GROUPING_DIR

# 0. PATHS / SETTINGS
_DATA = str(DATA_ROOT)
base_dir = Path(rf"{_DATA}/05_Grouping_data/01_WorldBank")

wb_urb_csv     = base_dir / "API_SP.URB.TOTL.IN.ZS_DS2_en_csv_v2_129596.csv"
wb_oghist_xlsx = base_dir / "World_bank_OGHIST_2025_10_07.xlsx"

DEFAULT_TARGET_YEAR = 2024
VARIANT_YEARS = (2024, 2021)   # main classification, then the SI 4 vintage

# bins
urb_bins   = [0, 40, 60, 80, 100]
urb_labels = ["Low_urban", "LowerMid_urban", "UpperMid_urban", "High_urban"]

# Values the World Bank inputs lack, by target year. Two countries of the main
# set have no 2024 World Bank value; each gets a documented one. The 2021
# vintage (SI 4) fills nothing, so VEN and XKX have no 2021 group.
INCOME_OVERRIDES = {
    2024: {
        # OGHIST leaves Venezuela unclassified ('..') for calendar years
        # 2020-2024 (FY22-FY26); it keeps its last OGHIST classification, UM
        # (calendar year 2019, FY21).
        "VEN": "UpperMiddle_income",
    },
}
# Urban population share of countries without a World Bank series
# (SP.URB.TOTL.IN.ZS): the UN World Urbanization Prospects 2025 value for the
# target year (national definitions, as the World Bank series), from the table
# 04_severe_population_range uses for 2050 (column urban_pct_<year>). Kosovo: 50.321 % in
# 2024 (LowerMid_urban). Venezuela has a World Bank series and keeps it
# (88.505 % in 2024).
WUP_URBAN_CSV = Path(__file__).resolve().parents[1] / "data" / "static" / "wup2025_urban_pct_2050.csv"
URBAN_PCT_FROM_WUP = {
    2024: ["XKX"],
}


def wup_urban_pct(codes, year: int) -> dict:
    """UN WUP 2025 urban population share (%) of `codes` in `year`, from WUP_URBAN_CSV."""
    if not codes:
        return {}
    wup = pd.read_csv(WUP_URBAN_CSV).set_index("iso3")
    col = f"urban_pct_{year}"
    if col not in wup.columns:
        raise ValueError(f"{WUP_URBAN_CSV.name} has no {col} column")
    missing = [c for c in codes if c not in wup.index or pd.isna(wup.at[c, col])]
    if missing:
        raise ValueError(f"{WUP_URBAN_CSV.name}: no {col} for {missing}")
    return {c: float(wup.at[c, col]) for c in codes}


def apply_overrides(df: pd.DataFrame, value_col: str, overrides: dict) -> pd.DataFrame:
    """Return a copy of df with value_col set for the CountryCodes in overrides.

    Every override code must already be a row of df, so a renamed or missing
    input row stops the run instead of being skipped. Each change is printed.
    """
    out = df.copy()
    for code, value in overrides.items():
        hit = out["CountryCode"] == code
        if not hit.any():
            raise ValueError(f"override {code} {value_col}={value!r}: "
                             f"{code} is not in the input table")
        old = out.loc[hit, value_col].tolist()
        out.loc[hit, value_col] = value
        print(f"[OVERRIDE] {code} {value_col}: {old} -> {value!r}")
    return out


def _group_label(s: pd.Series) -> pd.Series:
    """Group column as text; a missing group reads 'nan', as in the deposited
    tables (with the pandas 3 str dtype, astype(str) would keep it missing)."""
    return s.astype(object).map(str)


def build_tables(target_year: int = DEFAULT_TARGET_YEAR) -> dict:
    """Grouping tables for target_year, keyed by output file name.

    Reads the World Bank inputs and writes nothing; main() writes the tables.
    """
    # 1) LOAD Urban % (WB API)
    urb = pd.read_csv(wb_urb_csv, skiprows=4)
    urb = urb.rename(columns={
        "Country Name": "CountryName",
        "Country Code": "CountryCode"
    })
    urb["CountryCode"] = urb["CountryCode"].astype(str).str.strip()
    urb["CountryName"] = urb["CountryName"].astype(str).str.strip()

    year_cols = [c for c in urb.columns if c.isdigit()]
    year_cols_int = sorted(int(c) for c in year_cols)
    year_cols_le = [str(y) for y in year_cols_int if y <= target_year]
    if not year_cols_le:
        raise ValueError(f"No year columns <= {target_year} in urban CSV.")

    def get_latest_value_before(row, ycols):
        vals = row[ycols].dropna()
        if vals.empty:
            return np.nan
        return vals.iloc[-1]

    urb[f"UrbPct_{target_year}"] = urb.apply(get_latest_value_before, axis=1, ycols=year_cols_le)
    urb = apply_overrides(urb, f"UrbPct_{target_year}",
                          wup_urban_pct(URBAN_PCT_FROM_WUP.get(target_year, []), target_year))
    urb[f"UrbGroup_{target_year}"] = pd.cut(
        urb[f"UrbPct_{target_year}"],
        bins=urb_bins,
        labels=urb_labels,
        include_lowest=True
    )

    urb_small = urb[[
        "CountryName", "CountryCode",
        f"UrbPct_{target_year}", f"UrbGroup_{target_year}"
    ]].copy()

    # 2) LOAD Income group (OGHIST)
    ca_raw = pd.read_excel(wb_oghist_xlsx, sheet_name="Country Analytical History", header=None)
    year_row = ca_raw.iloc[5, 2:]
    years = pd.to_numeric(year_row, errors="coerce")
    valid_mask = (~years.isna()) & (years <= target_year)
    if not valid_mask.any():
        raise ValueError(f"No calendar years <= {target_year} in OGHIST sheet.")

    last_pos = np.where(valid_mask)[0].max()
    year_col_idx = 2 + last_pos
    year_selected = int(years.iloc[last_pos])
    print(f"Using income classification for calendar year: {year_selected}")

    ca_data = ca_raw.iloc[11:, :].copy()
    ca_data = ca_data[ca_data[0].notna()].copy()
    class_code = ca_data[year_col_idx].astype(str).str.strip().replace({"..": np.nan, "": np.nan})

    cat_to_income = {
        "L":  "Low_income",
        "LM": "LowerMiddle_income",
        "UM": "UpperMiddle_income",
        "H":  "High_income"
    }

    income_small = pd.DataFrame({
        "CountryCode": ca_data[0].astype(str).str.strip(),
        "CountryName_OG": ca_data[1].astype(str).str.strip(),
        "IncomeGroup": class_code.map(cat_to_income)
    })
    income_small = apply_overrides(income_small, "IncomeGroup",
                                   INCOME_OVERRIDES.get(target_year, {}))

    unmapped = class_code[~class_code.isin(cat_to_income.keys()) & class_code.notna()].unique()
    if len(unmapped) > 0:
        print("WARNING: Unmapped classification codes in OGHIST:", unmapped)

    # 3) DIAG 1) CODE SETS
    A_iso = set(urb_small["CountryCode"].dropna().astype(str).str.strip())
    B_iso = set(income_small["CountryCode"].dropna().astype(str).str.strip())

    only_in_urb = sorted(A_iso - B_iso)
    only_in_inc = sorted(B_iso - A_iso)

    print("\n[DIAG 1] code sets")
    print("  #codes urban% :", len(A_iso))
    print("  #codes income :", len(B_iso))
    print("  urban% but not income:", len(only_in_urb))
    print("  income but not urban%:", len(only_in_inc))

    tables = {
        "_only_in_urban_codes.csv": pd.DataFrame({"only_in_urban": only_in_urb}),
        "_only_in_income_codes.csv": pd.DataFrame({"only_in_income": only_in_inc}),
    }

    # 4) MERGE
    merged_all = urb_small.merge(
        income_small[["CountryCode", "IncomeGroup", "CountryName_OG"]],
        how="left",
        on="CountryCode"
    )

    bad = merged_all[merged_all["IncomeGroup"].isna()].copy()
    print(f"\n[DIAG 2] missing IncomeGroup rows: {len(bad)}")
    tables["_missing_income_rows.csv"] = bad
    # all entities, including the aggregates (for checking)
    tables[f"income_urbanization_groups_{target_year}_all_entities.csv"] = merged_all

    # 5) FINAL ANALYSIS TABLE
    merged_valid = merged_all[merged_all["IncomeGroup"].notna()].copy()

    urb_col = f"UrbGroup_{target_year}"
    merged_valid["IncomeGroup"] = merged_valid["IncomeGroup"].astype("category")
    merged_valid[urb_col] = merged_valid[urb_col].astype("category")
    merged_valid["Income_Urb_Group"] = (
        _group_label(merged_valid["IncomeGroup"]) + "__" + _group_label(merged_valid[urb_col])
    )

    # 6) SUMMARY COUNTS
    group_counts = merged_valid.groupby(["IncomeGroup", urb_col]).size()
    print("\nCounts by IncomeGroup x UrbGroup (country-level only):")
    print(group_counts)

    # 7) MISSING UrbGroup
    missing_urb = merged_valid[merged_valid[urb_col].isna()].copy()
    print(f"\n=== Countries with MISSING {urb_col} (n={len(missing_urb)}) ===")
    if len(missing_urb) > 0:
        print(", ".join(sorted(missing_urb["CountryName"].tolist())))

    # 8) FINAL grouped country table
    tables[f"income_urbanization_groups_{target_year}.csv"] = merged_valid
    return tables


def main(target_year: int = DEFAULT_TARGET_YEAR, out_dir: "Path | None" = None):
    """Write the grouping tables for target_year to out_dir (default: GROUPING_DIR)."""
    out_dir = Path(GROUPING_DIR) if out_dir is None else Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in build_tables(target_year).items():
        table.to_csv(out_dir / name, index=False)
        print(f"[SAVED] {out_dir / name}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=None,
                    help="Target calendar year for income + urban classification "
                         f"(default: every year in {VARIANT_YEARS}, one after the other)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Write the tables here instead of GROUPING_DIR")
    args = ap.parse_args()
    for year in (VARIANT_YEARS if args.year is None else (args.year,)):
        main(target_year=year, out_dir=args.out_dir)
