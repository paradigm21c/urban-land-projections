"""Supplementary Table 16 — Wilson confidence intervals for headline country-level proportions.

Headlines (main analysis set, N = 177; in_main_set == True):
  1. Countries above the SSP range — beyond_high == True
  2. Severe-under-capture countries (projection captures < 50 % of the
     observation-based 2050 value) —
        fct_2050 = (fcast_baseline + slope_fut * 30).clip(lower=0)
                   (projected baseline = its 2020 value; cfg.FCAST_YEARS_TO_TARGET)
        obs_2050 = country_table column (2018-2020 baseline + slope_obs * 31;
                   cfg.OBS_YEARS_TO_TARGET)
        u_norm_2050 = fct_2050 / obs_2050   (obs_2050 > 0 only)
        severe := u_norm_2050 < 0.5
  3. Above the SSP range among severe-under-capture countries — denominator = severe
  4. Severe under-capture among above-range countries — denominator = above range
  5. African countries above the SSP range — African main-set countries with
     beyond_high == True
        (the same rows as fig05_africa_ssp_range.csv, which
        02_fig05_source_data.py cuts from the country table)

Source: <OUT_ROOT>/06_country_table/country_table.csv (all headlines).
The ``headline`` column keeps short labels; the Supplementary Data workbook
prints the table labels (09_supplementary_data/workbook_tables.py, ST16_HEADLINES).

Outputs (written to <OUT_ROOT>/08_tables/):
  - table_st16_wilson_intervals.md
  - table_st16_wilson_intervals.csv  (long format)
The Supplementary Data workbook table_st16_wilson_intervals.xlsx is written by
09_supplementary_data/01_build_workbooks.py from the CSV.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
from statsmodels.stats.proportion import proportion_confint

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

from urban_land_projections import pipeline_config as cfg


# ── Paths ─────────────────────────────────────────────────────────
COUNTRY_TABLE_CSV = Path(cfg.COUNTRY_TABLE_CSV)

OUT_DIRS = [
    Path(cfg.OUT_ROOT) / "08_tables",
]
STEM = "table_st16_wilson_intervals"

# Display layer: the 6 columns of the rendered Supplementary Table 16 (see
# to_markdown); the long-format CSV keeps all raw columns.
DOCX_TITLE = ("# Supplementary Table 16. Wilson confidence intervals for "
              "headline country-level proportions.")
DISPLAY_HEADERS = [
    "Quantity",
    "",  # blank header (subset / denominator qualifier)
    "Total, n",
    "Point estimate (%)",
    "Wilson 95% CI, lower (%)",
    "Wilson 95% CI, upper (%)",
]


# ── Wilson 95 % CI helper ─────────────────────────────────────────
def wilson(k: int, n: int) -> tuple[float, float, float]:
    """Return (point %, CI low %, CI high %) for k successes of n trials."""
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    return 100.0 * k / n, 100.0 * lo, 100.0 * hi


# ── Headline derivations ──────────────────────────────────────────
def derive_counts() -> list[dict]:
    m = pd.read_csv(COUNTRY_TABLE_CSV)
    b = m[m["in_main_set"] == True].copy()  # noqa: E712
    n_main = len(b)

    # 1. Above the SSP range
    k_beyond = int((b["beyond_high"] == True).sum())  # noqa: E712

    # 2. Severe (fct_2050 / obs_2050 < 0.5). obs_2050 is the country-table column
    # (baseline + slope_obs * cfg.OBS_YEARS_TO_TARGET); a non-positive
    # obs_2050 has no capture ratio and is never severe (as in 07_st07_09_17_21_country_tables
    # and 04_severe_population_range).
    b["fct_2050"] = (b["fcast_baseline"]
                     + b["slope_fut"] * cfg.FCAST_YEARS_TO_TARGET).clip(lower=0)
    b["u_norm_2050"] = b["fct_2050"] / b["obs_2050"].where(b["obs_2050"] > 0)
    severe_mask = b["u_norm_2050"] < 0.5
    k_severe = int(severe_mask.sum())

    # 3. Severe ∩ Beyond / Severe; 4. the reverse, Severe ∩ Beyond / Beyond
    k_nested = int((severe_mask & (b["beyond_high"] == True)).sum())  # noqa: E712

    # 5. African countries above the SSP range (African main-set rows of the country table)
    africa = b[b["is_africa"] == True]  # noqa: E712
    n_africa = len(africa)
    k_africa = int((africa["beyond_high"] == True).sum())  # noqa: E712

    rows = [
        dict(
            headline="Beyond-SSP5 share",
            subset=f"Main analysis set (N = {n_main})",
            k=k_beyond,
            n=n_main,
            source="country_table.csv (beyond_high == True)",
        ),
        dict(
            headline="Severe (projection captures < 50 % at 2050)",
            subset=f"Main analysis set (N = {n_main})",
            k=k_severe,
            n=n_main,
            source="country_table.csv (fct_2050 / obs_2050 < 0.5)",
        ),
        dict(
            headline="Severe ∩ Beyond / Severe (nesting)",
            subset=f"Severe (n = {k_severe})",
            k=k_nested,
            n=k_severe,
            source="country_table.csv (severe & beyond_high)",
        ),
        dict(
            headline="Severe ∩ Beyond / Beyond (reverse nesting)",
            subset=f"Beyond (n = {k_beyond})",
            k=k_nested,
            n=k_beyond,
            source="country_table.csv (severe & beyond_high)",
        ),
        dict(
            headline="Africa beyond-SSP5",
            subset=f"African countries (N = {n_africa})",
            k=k_africa,
            n=n_africa,
            source="country_table.csv (is_africa & beyond_high)",
        ),
    ]
    for r in rows:
        pt, lo, hi = wilson(r["k"], r["n"])
        r["point_pct"] = round(pt, 1)
        r["ci_lo_pct"] = round(lo, 1)
        r["ci_hi_pct"] = round(hi, 1)
    return rows


# ── Output writers ────────────────────────────────────────────────
def to_dataframe(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        rows,
        columns=[
            "headline",
            "subset",
            "k",
            "n",
            "point_pct",
            "ci_lo_pct",
            "ci_hi_pct",
            "source",
        ],
    )


def to_markdown(rows: list[dict]) -> str:
    """Markdown table: caption title + the 6 display columns.

    The blank-header 2nd column holds the subset/denominator qualifier with the
    success count k folded in. The CSV and workbook keep all raw columns.
    """
    head = DOCX_TITLE + "\n\n"
    md = "| " + " | ".join(DISPLAY_HEADERS) + " |\n"
    md += "|" + "|".join(["---"] * len(DISPLAY_HEADERS)) + "|\n"
    for r in rows:
        qualifier = f"{r['subset']}; k = {r['k']}"
        md += (
            f"| {r['headline']} | {qualifier} | {r['n']} "
            f"| {r['point_pct']:.1f} | {r['ci_lo_pct']:.1f} | {r['ci_hi_pct']:.1f} |\n"
        )
    return head + md


def main() -> None:
    rows = derive_counts()
    df = to_dataframe(rows)
    md = to_markdown(rows)

    written: list[Path] = []
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        md_path = d / f"{STEM}.md"
        csv_path = d / f"{STEM}.csv"
        md_path.write_text(md)
        df.to_csv(csv_path, index=False)
        written.extend([md_path, csv_path])

    print("Written files:")
    for p in written:
        print(f"  {p}")
    print("\nFinal tuples (k, n, point %, CI low %, CI high %):")
    for r in rows:
        print(
            f"  {r['headline']}: ({r['k']}, {r['n']}, "
            f"{r['point_pct']:.1f}, {r['ci_lo_pct']:.1f}, {r['ci_hi_pct']:.1f})"
        )


if __name__ == "__main__":
    main()
