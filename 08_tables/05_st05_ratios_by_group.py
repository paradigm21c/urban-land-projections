#!/usr/bin/env python3
"""Supplementary Table 5 — observed-to-projected urban land ratios by region,
income and climate group, from country_table.csv.

Source: 06_country_table/country_table.csv
Filter: in_main_set == True (N=177)
Output: stdout
  + 08_tables/table_st05_ratios_{by_region,by_income,by_climate}.csv  (raw columns, read downstream)
  + 08_tables/table_st05_ratios_by_group.{md,csv}  (printed combined table; the
    Supplementary Data workbook is built from the CSV by
    09_supplementary_data/01_build_workbooks.py)

Formulas:
  larger_baseline    = median(obs_baseline / fcast_baseline)            [country-median]
  larger_baseline_aw = Σ(obs_baseline·area) / Σ(fcast_baseline·area)    [area-weighted]
  larger_2050        = median(obs_2050 / ssp_med)
  faster             = 1 / median(GR),  GR = slope_fut / slope_obs     [country-median]
  n_faster           = number of countries with a defined GR (the ones `faster` uses)

`faster` is the inverse of the median growth-rate ratio GR, the country_table
column built by 01_projection_vs_observation (slope_fut / slope_obs; NaN where the observed slope is
~0), over the same countries as the GR statistics. A country with zero projected
growth has GR = 0 and is counted; only a country without observed growth (GR
undefined: STP in the main analysis set) is left out, and `n_faster` reports
how many countries each group uses.

`larger_baseline_aw` is the area-weighted aggregate = total observed urban land /
total projected urban land in the group (big countries dominate); it shows
whether the under-projection is driven by small countries. Country land area is
merged from the 03_country_series trajectory CSV (not stored in country_table;
see load()).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from urban_land_projections import pipeline_config as cfg
from urban_land_projections.ratios import growth_ratio, ratios  # noqa: F401 (ratios re-exported)

COUNTRY_TABLE_CSV = (Path(cfg.OUT_ROOT) / "06_country_table" / "country_table.csv")
TRAJ_CUR = (Path(cfg.OUT_ROOT) / "03_country_series" / "ADM0"
            / "urban_land_observed.csv")
OUT_DIR = Path(cfg.OUT_ROOT) / "08_tables"
BASENAME = "table_st05_ratios_by_group"

INCOME_ORDER = ["Low_income", "LowerMiddle_income", "UpperMiddle_income", "High_income"]
CLIMATE_ORDER = ["A_Tropical", "B_Arid", "C_Temperate", "D_Cold", "E_Polar"]

# Display layer: the printed Supplementary Table 5. The raw per-axis CSVs
# (table_st05_ratios_by_{region,income,climate}.csv) keep their column names
# because downstream scripts read them; only the combined .md restricts to and
# renames the printed columns, in printed order. Group labels are shown
# verbatim from the raw tables (e.g. "Low_income", "A_Tropical").
DOCX_TITLE = ("# Supplementary Table 5. Observed-to-projected urban land "
              "ratios by region, income and climate group.")
DISPLAY_COLS = [
    "group", "n", "larger_baseline", "larger_baseline_aw", "larger_2050", "faster",
]
DISPLAY_HEADERS = {
    "group": "Group",
    "n": "n",
    "larger_baseline": "Baseline ratio",
    "larger_baseline_aw": "Aggregate baseline ratio",
    "larger_2050": "2050 ratio",
    "faster": "Growth ratio",
}
# Combined csv: the printed columns plus the number of countries behind the
# growth ratio (the md states that number in its legend instead).
RAW_COLS = DISPLAY_COLS + ["n_faster"]


def load() -> pd.DataFrame:
    """Main-set countries with country land area merged in (km², from the
    03_country_series trajectories).

    The trajectory CSV keeps the anchor codes (ADO/DRC/ROM/TMP/WBG); they are
    remapped to the country table's WB codes first, otherwise those countries lose
    their area. A main-set country still without a land area raises instead of
    dropping.
    """
    df = pd.read_csv(COUNTRY_TABLE_CSV)
    df = df[df.in_main_set == True].copy()  # noqa: E712 (pandas mask)
    area = pd.read_csv(TRAJ_CUR, usecols=["wb_a3", "land_area_km2"])
    area = area.assign(wb_a3=cfg.remap_wb_a3(area["wb_a3"])).drop_duplicates()
    clash = sorted(area.loc[area.wb_a3.duplicated(), "wb_a3"])
    if clash:
        raise ValueError(f"conflicting land areas after the wb_a3 remap: {clash}")
    df = df.merge(area, on="wb_a3", how="left")
    missing = sorted(df.loc[df.land_area_km2.isna(), "wb_a3"])
    if missing:
        raise ValueError(f"no land area in {TRAJ_CUR.name} for {len(missing)} "
                         f"main-set countries: {missing}")
    return df


def _table(df: pd.DataFrame, key: str, groups: list[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    for label, sub in groups:
        r = ratios(sub)
        if r["n"] == 0:
            continue
        rows.append({key: label, **r})
    cols = [key, "n", "larger_baseline", "larger_baseline_aw", "larger_2050", "faster",
            "n_faster"]
    return pd.DataFrame(rows)[cols]


def display_table(region: pd.DataFrame, income: pd.DataFrame,
                  climate: pd.DataFrame) -> pd.DataFrame:
    """Combined printed-column table (Group | n | … ) for the .md only.

    Stacks the three raw per-axis tables, renaming each axis key column to the
    common ``group`` label, then restricts to and renames the printed columns
    in printed order. Values are those of the raw tables.
    """
    parts = [
        region.rename(columns={"group": "group"}),
        income.rename(columns={"income_group": "group"}),
        climate.rename(columns={"climate_zone": "group"}),
    ]
    combined = pd.concat(parts, ignore_index=True)
    return combined[DISPLAY_COLS].rename(columns=DISPLAY_HEADERS)


def st5_legend(table: pd.DataFrame, undefined_gr: list[str]) -> str:
    """Table legend: what each ratio is and how many countries the growth ratio uses.

    ``table`` has one row per group with ``group``, ``n`` and ``n_faster``;
    ``undefined_gr`` lists the countries whose GR is undefined.
    """
    b0, b1 = min(cfg.BASELINE_YEARS), max(cfg.BASELINE_YEARS)
    o0, o1 = cfg.OBS_SLOPE_WINDOW_MAIN
    f0, f1 = cfg.FUT_SLOPE_WINDOW
    year = cfg.TARGET_YEAR
    text = (
        f"Baseline ratio: median across countries of observed ({b0}–{b1} mean) to "
        f"projected ({cfg.FCAST_BASE_YEAR}) urban land fraction. Aggregate baseline "
        "ratio: total observed over total projected urban land in the group, "
        "Σ(observed fraction × land area) / Σ(projected fraction × land area). "
        f"{year} ratio: median across countries of the observation-based {year} urban land "
        f"fraction (observed {o0}–{o1} growth extended from the baseline) to the "
        f"SSP-median {year} projection. Growth ratio: 1 / median(GR), where the "
        f"growth-rate ratio GR is a country's projected growth rate ({f0}–{f1}) "
        f"divided by its observed growth rate ({o0}–{o1}); the median is taken over "
        "the countries with a defined GR, and a country with zero projected growth "
        "counts as GR = 0. Values above one mean more observed than projected urban "
        "land, or faster observed than projected growth."
    )
    short = table[table.n_faster < table.n]
    if short.empty:
        return text + (" GR is defined for every country, so each growth ratio "
                       "uses all n countries of its group.")
    used = "; ".join(f"{group} {k} of {n}" for group, n, k
                     in short[["group", "n", "n_faster"]].itertuples(index=False))
    return text + (f" GR is undefined (no observed growth) for "
                   f"{', '.join(undefined_gr)}, so the growth ratio uses fewer than "
                   f"n countries in {len(short)} groups: {used}. Every other group "
                   "uses all n countries.")


def render_md(disp: pd.DataFrame, legend: str) -> str:
    head = DOCX_TITLE + "\n\n" + legend + "\n\n"
    headers = [DISPLAY_HEADERS[c] for c in DISPLAY_COLS]
    header_row = "| " + " | ".join(headers) + " |\n"
    sep_row = "|" + "|".join(["---"] * len(headers)) + "|\n"
    body = ""
    for _, r in disp.iterrows():
        cells = []
        for h in headers:
            v = r[h]
            if isinstance(v, float):
                cells.append(f"{v:.3f}")
            elif pd.isna(v):
                cells.append("")
            else:
                cells.append(str(v))
        body += "| " + " | ".join(cells) + " |\n"
    return head + header_row + sep_row + body


def main() -> None:
    df = load()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loaded {len(df)} main-set countries from {COUNTRY_TABLE_CSV.name} "
          f"(land_area NaN: {df.land_area_km2.isna().sum()})")

    region = _table(df, "group", [
        ("Global", df),
        ("Africa", df[df.is_africa == True]),       # noqa: E712
        ("Non-Africa", df[df.is_africa == False]),  # noqa: E712
    ])
    income = _table(df, "income_group", [(g, df[df.income_group == g]) for g in INCOME_ORDER])
    climate = _table(df, "climate_zone", [(g, df[df.climate_zone == g]) for g in CLIMATE_ORDER])

    # Raw per-axis CSVs (column names read by downstream scripts).
    region.to_csv(OUT_DIR / "table_st05_ratios_by_region.csv", index=False)
    income.to_csv(OUT_DIR / "table_st05_ratios_by_income.csv", index=False)
    climate.to_csv(OUT_DIR / "table_st05_ratios_by_climate.csv", index=False)

    # Combined raw table (group | n | 4 ratio cols | n_faster, raw names) → csv;
    # printed-table .md (title + legend + printed columns).
    combined_raw = (
        pd.concat([
            region.rename(columns={"group": "group"}),
            income.rename(columns={"income_group": "group"}),
            climate.rename(columns={"climate_zone": "group"}),
        ], ignore_index=True)[RAW_COLS]
    )
    disp = display_table(region, income, climate)
    undefined_gr = sorted(df.loc[~np.isfinite(df.GR.to_numpy(dtype=float)), "wb_a3"])
    md_text = render_md(disp, st5_legend(combined_raw, undefined_gr))

    md_path = OUT_DIR / f"{BASENAME}.md"
    csv_path = OUT_DIR / f"{BASENAME}.csv"
    md_path.write_text(md_text, encoding="utf-8")  # legend has Σ, ×, –
    combined_raw.to_csv(csv_path, index=False)

    for name, tbl in [("REGION", region), ("INCOME", income), ("CLIMATE", climate)]:
        print(f"\n--- By {name} (larger_baseline median | area-weighted) ---")
        for _, row in tbl.iterrows():
            print(f"  {str(row.iloc[0]):20s} n={int(row.n):3d} "
                  f"median={row.larger_baseline:.2f}× aw={row.larger_baseline_aw:.2f}× "
                  f"| 2050={row.larger_2050:.2f}× faster={row.faster:.2f}× "
                  f"(n={int(row.n_faster)})")
    print(f"\nGR undefined (left out of 'faster'): {undefined_gr}")
    print(f"\nWrote table_st05_ratios_by_region.csv, table_st05_ratios_by_income.csv, table_st05_ratios_by_climate.csv to {OUT_DIR}")
    print(f"Wrote {md_path}")
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
