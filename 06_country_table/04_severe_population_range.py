#!/usr/bin/env python3
"""Urban-population range for severe-under-capture countries (2050).

Computes the 2050 urban population of the severe-under-capture countries as a
range:

  lower  = urban residents at fixed current (2024) urban shares      (conservative)
  upper  = urban residents at projected 2050 urban shares
           (UN World Urbanization Prospects 2025, national definitions)
  total  = total population of the same countries                   (ceiling)

The upper bound uses UN WUP 2025 (national urban definitions), which is
independent of the SSPs and uses the same urban definition as the World Bank
2024 share behind the lower bound (the WUP-2024 share reproduces the lower
bound, confirming definitional consistency).

A country is "severe-under-capture" when its projected 2050 urban land fraction
captures < 50% of the observation-based 2050 value (cap50 = fct50 / obs50 < 0.5). Both
2050 values are linear extrapolations: the observation-based one from the 2018-2020
baseline mean (centred on 2019) over OBS_YEARS_TO_TARGET = 31 years, the
projected one from the projection's 2020 value over FCAST_YEARS_TO_TARGET = 30
years (urban_land_projections.pipeline_config).

Inputs
  - country_table.csv  (per-country baseline, slopes, pop): COUNTRY_TABLE if set,
    else the copy 01_country_table writes (<OUT_ROOT>/06_country_table/; the
    deposited bundle ships it at the same path)
  - data/static/wup2025_urban_pct_2050.csv  (iso3, urban_pct_2024/2050,
    extracted from WUP2025-F15-National-Definitions_percPop_by_category.xlsx)

Output
  - severe_urban_population_range.csv in <OUT_ROOT>/06_country_table/
    (the ST7 population sidecar 07_st07_09_17_21_country_tables reads)
"""
import csv, os
from pathlib import Path

from urban_land_projections.pipeline_config import (
    OUT_ROOT, OBS_YEARS_TO_TARGET, FCAST_YEARS_TO_TARGET,
)

HERE = Path(__file__).resolve().parent
WUP_CSV = HERE.parent / "data" / "static" / "wup2025_urban_pct_2050.csv"
SOURCE_DATA = Path(OUT_ROOT) / "06_country_table"
COUNTRY_TABLE_CSV = Path(os.environ.get("COUNTRY_TABLE") or (SOURCE_DATA / "country_table.csv"))
OUT_CSV = SOURCE_DATA / "severe_urban_population_range.csv"
SEVERE_CAPTURE = 0.5          # projection captures < 50% of observed
ANCHOR_TO_ISO = {"ADO": "AND", "DRC": "COD", "ROM": "ROU", "TMP": "TLS", "WBG": "PSE"}


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main():
    wup = {}
    with open(WUP_CSV) as fh:
        for r in csv.DictReader(fh):
            wup[r["iso3"]] = (_f(r["urban_pct_2024"]), _f(r["urban_pct_2050"]))

    severe = []
    with open(COUNTRY_TABLE_CSV) as fh:
        for r in csv.DictReader(fh):
            if str(r.get("in_main_set", "")).lower() not in ("true", "1"):
                continue
            ob, fb = _f(r["obs_baseline"]), _f(r["fcast_baseline"])
            so, sf = _f(r["slope_obs"]), _f(r["slope_fut"])
            if None in (ob, fb, so, sf):
                continue
            obs50 = max(ob + so * OBS_YEARS_TO_TARGET, 0.0)
            fct50 = max(fb + sf * FCAST_YEARS_TO_TARGET, 0.0)
            cap50 = fct50 / obs50 if obs50 > 0 else None
            if cap50 is not None and cap50 < SEVERE_CAPTURE:
                iso = ANCHOR_TO_ISO.get(r["wb_a3"], r["wb_a3"])
                severe.append((iso, r["country_name"], _f(r["pop_2050"]) or 0.0,
                               _f(r["urban_pct_2024"]) or 0.0))

    total = sum(p for _, _, p, _ in severe)
    floor = sum(p * u24 / 100 for _, _, p, u24 in severe)
    matched = [s for s in severe if s[0] in wup]
    unmatched = [s[1] for s in severe if s[0] not in wup]
    wup24 = sum(p * wup[i][0] / 100 for i, _, p, _ in matched)
    wup50 = sum(p * wup[i][1] / 100 for i, _, p, _ in matched)

    print(f"severe-under-capture countries (2050): {len(severe)}  "
          f"(WUP-matched {len(matched)})")
    if unmatched:
        print(f"  unmatched: {unmatched}")
    print(f"  total population 2050           : {total/1e9:.3f} B")
    print(f"  urban @ WB 2024 share  (lower)  : {floor/1e9:.3f} B")
    print(f"  urban @ WUP 2024 share (check)  : {wup24/1e9:.3f} B   (~ lower => same definition)")
    print(f"  urban @ WUP 2050 share (upper)  : {wup50/1e9:.3f} B")
    print(f"  RANGE: {floor/1e9:.2f} - {wup50/1e9:.2f} billion urban "
          f"(pop-weighted share {floor/total*100:.0f}% -> {wup50/total*100:.0f}%)")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["iso3", "country", "pop_2050", "urban_pct_2024",
                    "urban_pct_2050_wup", "urban_pop_2050_lower", "urban_pop_2050_upper"])
        for iso, name, p, u24 in severe:
            u50 = wup.get(iso, (None, None))[1]
            w.writerow([iso, name, int(p), round(u24, 2),
                        round(u50, 2) if u50 is not None else "",
                        int(p * u24 / 100),
                        int(p * u50 / 100) if u50 is not None else ""])
    print(f"  wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
