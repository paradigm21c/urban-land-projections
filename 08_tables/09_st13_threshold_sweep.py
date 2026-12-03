#!/usr/bin/env python3
"""Supplementary Table 13 — Sensitivity of baseline-mismatch counts to threshold choice.

Countries whose baseline mismatch |projection / observed - 1| exceeds each
tolerance t in THRESHOLDS_PCT, in the main analysis set (N = 177) and
in the full-coverage set (N = 196), with the difference of the two shares in
percentage points (main - full, from the unrounded shares).

The mismatch flags are the ``fail_<t>pct`` columns that
05_country_comparison/01_projection_vs_observation.py writes to
05_country_comparison/adm0_projection_vs_observation.csv (one row per ADM0 unit,
trajectory codes). The two country sets are load_canonical_countries('B') and
('A') of urban_land_projections.country_sets, read from the same run, so they use
the same codes.

Source: <cfg.OUT_ROOT>/05_country_comparison/adm0_projection_vs_observation.csv
Output: <cfg.OUT_ROOT>/08_tables/table_st13_threshold_sweep.{csv,md}
The Supplementary Data workbook table_st13_threshold_sweep.xlsx is
written by 09_supplementary_data/01_build_workbooks.py from the CSV.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from urban_land_projections import pipeline_config as cfg
from urban_land_projections.country_sets import load_canonical_countries

RUN = Path(cfg.OUT_ROOT)
ANCHOR_CSV = RUN / "05_country_comparison" / "adm0_projection_vs_observation.csv"
OUT_DIR = RUN / "08_tables"

STEM = "table_st13_threshold_sweep"
THRESHOLDS_PCT = (2, 5, 10, 20, 30, 50)
DOCX_TITLE = ("# Supplementary Table 13. Sensitivity of baseline-mismatch counts "
              "to threshold choice")


def country_sets() -> tuple[set[str], set[str]]:
    """(main analysis set, full-coverage set) in the anchor test's codes."""
    return (load_canonical_countries("B", out_dir=RUN),
            load_canonical_countries("A", out_dir=RUN))


def sweep(anchor: pd.DataFrame, main: set[str], full: set[str]) -> pd.DataFrame:
    """Countries above each mismatch threshold in the two country sets."""
    if anchor["wb_a3"].duplicated().any():
        dup = sorted(anchor.loc[anchor["wb_a3"].duplicated(), "wb_a3"])
        raise ValueError(f"duplicate countries in the anchor test: {dup}")
    absent = sorted((main | full) - set(anchor["wb_a3"]))
    if absent:
        raise ValueError(f"countries missing from the anchor test: {absent}")
    flags = anchor.set_index("wb_a3").loc[sorted(main | full)]
    rows = []
    for t in THRESHOLDS_PCT:
        col = flags[f"fail_{t}pct"]
        unset = sorted(col.index[~col.isin([True, False])])
        if unset:
            raise ValueError(f"fail_{t}pct is not True/False for {unset}")
        fail = col.astype(bool)
        n_main = int(fail.loc[sorted(main)].sum())
        n_full = int(fail.loc[sorted(full)].sum())
        share_main = 100.0 * n_main / len(main)
        share_full = 100.0 * n_full / len(full)
        rows.append(dict(threshold_pct=t,
                         main_n=n_main, main_N=len(main), main_share_pct=share_main,
                         full_n=n_full, full_N=len(full), full_share_pct=share_full,
                         delta_pp=share_main - share_full))
    return pd.DataFrame(rows)


def render_md(table: pd.DataFrame) -> str:
    headers = ["Baseline-mismatch threshold", "Main analysis set, count",
               "Main analysis set, share (%)", "Full-coverage set, count",
               "Full-coverage set, share (%)", "Difference, main − full (pp)"]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in table.itertuples(index=False):
        lines.append(f"| ±{r.threshold_pct} % | {r.main_n} / {r.main_N} "
                     f"| {r.main_share_pct:.1f} | {r.full_n} / {r.full_N} "
                     f"| {r.full_share_pct:.1f} | {r.delta_pp:+.1f} pp |")
    return DOCX_TITLE + "\n\n" + "\n".join(lines) + "\n"


def main() -> None:
    anchor = pd.read_csv(ANCHOR_CSV)
    main_set, full_set = country_sets()
    print(f"Anchor test: {ANCHOR_CSV} ({len(anchor)} units); main analysis set "
          f"N = {len(main_set)}, full-coverage set N = {len(full_set)}")
    table = sweep(anchor, main_set, full_set)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path, md_path = OUT_DIR / f"{STEM}.csv", OUT_DIR / f"{STEM}.md"
    table.to_csv(csv_path, index=False)
    md_path.write_text(render_md(table), encoding="utf-8")
    print(render_md(table))
    print(f"Wrote {csv_path}\nWrote {md_path}")


if __name__ == "__main__":
    main()
