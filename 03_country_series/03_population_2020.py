#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GHS-POP 2020 population per country (adm0_pop_2020.csv, read by Fig 4), with a
check that every World Bank Member State in the ADM0 urban land tables has an
income x urbanization group.

Inputs:  03_country_series/ADM0/urban_land_{observed,projected}.csv (country codes);
         02_groupings/income_urbanization_groups_2024.csv; WB_GAD_ADM0.shp;
         the GHS-POP 2020 raster, read only when adm0_pop_2020.csv is missing or
         is not one row per country code.
Output (COUNTRY_SERIES_DIR): adm0_pop_2020.csv (wb_a3, country, pop_total).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from urban_land_projections.pipeline_config import DATA_ROOT, OUT_ROOT, COUNTRY_SERIES_DIR, GROUPING_DIR, ghspop_path, remap_wb_a3
from urban_land_projections.pipeline_utils import load_adm0_pop

# Paths and settings

# --- Data root (all processed data at 1/120° = 0.008333°) ---
_DATA = str(DATA_ROOT)

# --- Inputs (ADM0 long tables; produced by 02_urban_land_by_country.py) ---
# Stage outputs live under pipeline_config.OUT_ROOT (PROJ_OUT_ROOT), where the
# producers write them.
_TRAJ_ADM0 = OUT_ROOT / "03_country_series" / "ADM0"
CURRENT_LONG = _TRAJ_ADM0 / "urban_land_observed.csv"
FUTURE_LONG  = _TRAJ_ADM0 / "urban_land_projected.csv"

# --- Country grouping table ---
GROUP_CSV = Path(GROUPING_DIR) / "income_urbanization_groups_2024.csv"
TARGET_YEAR = 2024

# --- Output (created in main(); importing this module writes nothing) ---
OUT_DIR = COUNTRY_SERIES_DIR

# --- Group labels as 01_income_urbanization_groups writes them (the sets 02_climate_zones checks); any other value
#     in GROUP_CSV is an input error ---
INCOME_LABELS = {"Low_income", "LowerMiddle_income", "UpperMiddle_income", "High_income"}
URBAN_LABELS = {"Low_urban", "LowerMid_urban", "UpperMid_urban", "High_urban"}



# Helpers

def _lower_colmap(df: pd.DataFrame) -> Dict[str, str]:
    return {c.lower(): c for c in df.columns}

def pick_col(df: pd.DataFrame, candidates: List[str], required: bool = True) -> Optional[str]:
    m = _lower_colmap(df)
    for c in candidates:
        if c.lower() in m:
            return m[c.lower()]
    if required:
        raise KeyError(f"Missing required column. Tried: {candidates}. Available: {list(df.columns)[:80]}...")
    return None

def build_group_label(income: str, urb: str) -> str:
    income = str(income) if income is not None else "NA"
    urb = str(urb) if urb is not None else "NA"
    return f"{income}__{urb}"

# Load & standardize

def load_codes(path: Path) -> pd.DataFrame:
    """Country codes (one row each) of an ADM0 urban land table."""
    if not path.exists():
        raise FileNotFoundError(str(path))
    ccol = pick_col(pd.read_csv(path, nrows=0), ["wb_a3", "iso3", "CountryCode", "countrycode"], True)
    codes = pd.read_csv(path, usecols=[ccol])[ccol].astype(str).str.strip()
    codes = codes[codes.ne("") & codes.ne("nan")]
    return pd.DataFrame({"wb_a3": sorted(codes.unique())})

def load_groups() -> pd.DataFrame:
    if not GROUP_CSV.exists():
        raise FileNotFoundError(str(GROUP_CSV))
    g = pd.read_csv(GROUP_CSV)

    ccol = pick_col(g, ["CountryCode", "WB_A3", "wb_a3", "iso3"], True)
    icol = pick_col(g, ["IncomeGroup"], True)
    ucol = pick_col(g, [f"UrbGroup_{TARGET_YEAR}", "UrbGroup"], True)

    g = g.rename(columns={ccol: "wb_a3", icol: "IncomeGroup", ucol: "UrbGroup"})
    g["wb_a3"] = g["wb_a3"].astype(str).str.strip()
    g = g[g["wb_a3"].ne("") & g["wb_a3"].ne("nan")].copy()

    # One clean row per code with known labels; a missing label becomes "NA".
    dup = sorted(g.loc[g["wb_a3"].duplicated(), "wb_a3"].unique())
    if dup:
        raise ValueError(f"{GROUP_CSV.name}: duplicate country codes {dup}")
    for col, allowed in (("IncomeGroup", INCOME_LABELS), ("UrbGroup", URBAN_LABELS)):
        vals = g[col].map(lambda v: v.strip() if isinstance(v, str) else v)
        bad = g.loc[vals.notna() & ~vals.isin(allowed), ["wb_a3", col]]
        if len(bad):
            raise ValueError(
                f"{GROUP_CSV.name}: unexpected {col} values {bad.to_dict('records')}; "
                "regenerate it with 01_income_urbanization_groups first.")
        g[col] = vals.fillna("NA")

    g["group"] = g.apply(lambda r: build_group_label(r["IncomeGroup"], r["UrbGroup"]), axis=1)
    return g[["wb_a3", "IncomeGroup", "UrbGroup", "group"]]

def _merge_groups(df: pd.DataFrame, g: pd.DataFrame, suffixes=("_x", "_y")) -> pd.DataFrame:
    """Left-merge the group table on the remapped country code.

    The trajectory tables carry the WB boundary codes ADO / DRC / ROM / TMP / WBG,
    the grouping CSV the codes AND / COD / ROU / TLS / PSE. The merge key is
    remap_wb_a3(wb_a3); wb_a3 itself is kept, so the ADM1/ADM2 boundary filter
    in the ADM1/ADM2 tables still matches.
    """
    key = "_group_code"
    out = df.assign(**{key: remap_wb_a3(df["wb_a3"])}).merge(
        g.rename(columns={"wb_a3": key}), how="left", on=key,
        validate="many_to_one", suffixes=suffixes)
    return out.drop(columns=key)

def join_groups(df: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    out = _merge_groups(df, g)
    out["IncomeGroup"] = out["IncomeGroup"].fillna("NA")
    out["UrbGroup"] = out["UrbGroup"].fillna("NA")
    out["group"] = out["group"].fillna("NA")
    return out

# Group coverage and population

def wb_member_codes(adm0_shp: str) -> set:
    """WB_A3 codes of the WB Member States (ISO_A3 where WB_A3 is null: HTI, IRQ)."""
    import geopandas as gpd
    attrs = gpd.read_file(adm0_shp, ignore_geometry=True)
    codes = attrs["WB_A3"].fillna(attrs["ISO_A3"])
    members = codes[attrs["WB_STATUS"] == "Member State"].dropna()
    return set(members.astype(str).str.strip())

def check_group_coverage(country_tbl: pd.DataFrame, required: set) -> None:
    """Stop if a required country (a WB Member State) has no income x urban group.

    The main country set (N = 177) is a subset of the WB Member States. Checking
    the members here needs no output of 05_country_comparison/01_projection_vs_observation,
    which runs after this step.
    """
    no_group = country_tbl["IncomeGroup"].eq("NA") | country_tbl["UrbGroup"].eq("NA")
    missing = sorted(country_tbl.loc[country_tbl["wb_a3"].isin(required) & no_group, "wb_a3"].unique())
    if missing:
        raise ValueError(
            f"{len(missing)} WB Member State(s) without an income x urban group in "
            f"{GROUP_CSV.name}: {missing}. Check the code remap (pipeline_config."
            "ANCHOR_TO_WB) and the grouping CSV (01_income_urbanization_groups).")

def _missing_code(codes: pd.Series) -> pd.Series:
    return codes.isna() | codes.astype(str).str.strip().isin(["", "nan", "None"])

def pop_table_problem(pop: pd.DataFrame) -> Optional[str]:
    """Why a population table is not one row per country code, or None if it is."""
    if not {"wb_a3", "pop_total"}.issubset(pop.columns):
        return "no wb_a3 / pop_total columns"
    empty = _missing_code(pop["wb_a3"])
    if empty.any():
        return f"{int(empty.sum())} row(s) without a country code"
    dup = sorted(pop.loc[pop["wb_a3"].duplicated(), "wb_a3"].astype(str).unique())
    if dup:
        return f"several rows (one per boundary polygon) for {dup}"
    return None

def aggregate_country_pop(pop: pd.DataFrame) -> pd.DataFrame:
    """Sum a per-polygon population table to one row per wb_a3 code.

    Rows without a code are dropped; load_adm0_pop already falls back to
    ISO_A3 where WB_A3 is null (HTI, IRQ).
    """
    empty = _missing_code(pop["wb_a3"])
    if empty.any():
        print(f"  [POP] dropped {int(empty.sum())} polygon(s) without a country code")
    out = pop.loc[~empty].assign(wb_a3=pop.loc[~empty, "wb_a3"].astype(str).str.strip())
    agg = {"pop_total": ("pop_total", "sum")}
    if "country" in out.columns:
        agg = {"country": ("country", "first"), **agg}
    return out.groupby("wb_a3", as_index=False).agg(**agg)

def load_country_pop(template_path: str, adm0_shp: str, pop_tif: str, cache_csv) -> pd.DataFrame:
    """GHS-POP population per country code, one row per code.

    load_adm0_pop returns one row per WB_GAD polygon (FRA, ESP, GBR, ... have
    several), and a cache can hold rows without a code (HTI / IRQ, whose WB_A3
    is null). Such a cache is recomputed from the raster and rewritten one row
    per code.
    Raises FileNotFoundError when it has to be recomputed and the GHS-POP
    raster is not available.
    """
    cache = Path(cache_csv)
    if cache.exists():
        cached = pd.read_csv(cache)
        problem = pop_table_problem(cached)
        if problem is None:
            return cached
        print(f"  [POP] Rebuilding {cache.name}: {problem}")
    if not Path(pop_tif).exists():
        raise FileNotFoundError(f"GHS-POP raster not found: {pop_tif}")
    pop = aggregate_country_pop(load_adm0_pop(
        template_path=template_path, adm0_shp=adm0_shp, pop_tif=pop_tif, cache_csv=None))
    cache.parent.mkdir(parents=True, exist_ok=True)
    pop.to_csv(cache, index=False)
    print(f"  [POP] Cached ADM0 population, one row per code: {cache}")
    return pop

# Main

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[INFO] OUT_DIR:", OUT_DIR)
    print("[INFO] CURRENT_LONG:", CURRENT_LONG)
    print("[INFO] FUTURE_LONG :", FUTURE_LONG)
    print("[INFO] GROUP_CSV   :", GROUP_CSV)

    G = load_groups()
    codes = pd.concat([load_codes(CURRENT_LONG), load_codes(FUTURE_LONG)]).drop_duplicates("wb_a3")
    countries = join_groups(codes, G)
    print(f"[LOAD] countries in the ADM0 urban land tables: {len(countries):,}")

    _adm0_shp = (
        rf"{_DATA}/03_Boundary_data/01_WorldBank"
        r"/World Bank Official Boundaries - Admin 0/WB_GAD_ADM0.shp"
    )
    # every WB Member State (a superset of the main country set) needs its group
    check_group_coverage(countries, wb_member_codes(_adm0_shp))

    # ------ GHS-POP 2020 population, one row per country ------
    # Only a missing GHS-POP raster skips the table; any other error stops
    # the step.
    try:
        load_country_pop(
            template_path=rf"{_DATA}/Ref_WorldCover_1km_2021_2021.tif",
            adm0_shp=_adm0_shp,
            pop_tif=ghspop_path(2020),
            cache_csv=OUT_DIR / "adm0_pop_2020.csv",
        )
    except FileNotFoundError as _e:
        print(f"[WARN] adm0_pop_2020.csv not written (GHS-POP unavailable): {_e}")
        return

    print("\n[OK] Done.")


if __name__ == "__main__":
    main()