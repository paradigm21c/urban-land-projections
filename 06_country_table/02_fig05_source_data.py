"""
Fig 5 source data: fig05_africa_ssp_range.csv, the main-set African rows
(in_main_set & is_africa) of country_table.csv.

The file carries the plotted quantity, the SSP-upper-bound ratio
R_c = obs_2050 / ssp_max, and log2 R_c; near_zero_ssp_range uses the Fig 5
threshold (pipeline_config.DEGENERATE_ENVELOPE_EPS = 1e-5). Before writing,
main() checks the rows against pipeline_config.HEADLINE_GATE (africa_n rows,
africa_above above the SSP range, above + within + below = rows); a mismatch
exits non-zero.

Input:  <OUT_ROOT>/06_country_table/country_table.csv (or the path in argv[1])
Output: <OUT_ROOT>/06_country_table/fig05_africa_ssp_range.csv
"""
import os
import sys
from pathlib import Path

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

from urban_land_projections import pipeline_config as cfg

# Column order of the Fig 5 source CSV (country_table columns, in their table order).
FIG5_COLUMNS = [
    "wb_a3", "country_name", "income_group", "urban_group", "climate_zone",
    "climate_zone_id", "climate_zone_frac", "urban_pct_2024", "pop_2020",
    "pop_2050", "obs_baseline", "fcast_baseline", "u_norm", "bias_pp",
    "bias_pct", "fail_2pct", "fail_5pct", "fail_10pct", "fail_20pct",
    "fail_30pct", "fail_50pct", "slope_obs", "slope_fut", "GR",
    "obs_2020", "obs_2050", "SSP1", "SSP2", "SSP3", "SSP4", "SSP5",
    "ssp_min", "ssp_max", "ssp_med", "beyond_high", "beyond_low", "within",
    "closest_SSP", "R_c", "log2_R_c", "is_africa", "ssp_range_width",
    "near_zero_ssp_range", "in_main_set", "in_full_coverage_set",
]


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return (
        series.astype(str).str.strip().str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
    )


def gate_problems(n_rows: int, n_above: int, n_within: int, n_below: int,
                  gate: dict) -> list[str]:
    """Mismatches with the headline gate; [] when the rows pass."""
    problems = []
    if n_rows != gate["africa_n"]:
        problems.append(f"{n_rows} African main-set rows, expected {gate['africa_n']}")
    if n_above != gate["africa_above"]:
        problems.append(f"{n_above} above the SSP range, expected {gate['africa_above']}")
    if n_above + n_within + n_below != n_rows:
        problems.append(f"above + within + below = {n_above + n_within + n_below}, "
                        f"not the {n_rows} rows")
    return problems


def regenerate(master_path: Path, out_paths: list[Path], gate: dict | None = None) -> int:
    """Write the Fig 5 source (main-set African rows of the country table); return n above.

    With `gate` (pipeline_config.HEADLINE_GATE), the row count, the count above
    the SSP range and the above / within / below partition are checked before
    anything is written; a mismatch exits non-zero.
    """
    master = pd.read_csv(master_path, low_memory=False)

    missing_master = [c for c in FIG5_COLUMNS if c not in master.columns]
    if missing_master:
        raise SystemExit(
            f"country_table is missing required columns: {missing_master}; "
            "rebuild it with 06_country_table/01_country_table.py"
        )

    africa = master[_as_bool(master["is_africa"]).eq(True)
                    & _as_bool(master["in_main_set"]).eq(True)].copy()

    # Select the country-table columns in the Fig5 order.
    out = africa[FIG5_COLUMNS].copy()

    # Stable row order: alphabetical by wb_a3.
    out = out.sort_values("wb_a3").reset_index(drop=True)

    n_beyond = int(_as_bool(out["beyond_high"]).sum())
    n_below = int(_as_bool(out["beyond_low"]).sum())
    n_within = int(_as_bool(out["within"]).sum())
    print(f"  African rows: {len(out)}")
    print(f"  beyond_high (above the SSP range): {n_beyond}")
    print(f"  beyond_low (below):       {n_below}")
    print(f"  within range:             {n_within}")
    print(f"  sum check: {n_beyond + n_below + n_within} == {len(out)}")
    if gate is not None:
        problems = gate_problems(len(out), n_beyond, n_within, n_below, gate)
        if problems:
            raise SystemExit("FAIL: Fig 5 source gate: " + "; ".join(problems))

    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(p, index=False)
        print(f"  wrote -> {p}")

    return n_beyond


def main(master: Path | None = None) -> int:
    """Write the Fig 5 source from the country table and gate it on HEADLINE_GATE.

    The country table defaults to <OUT_ROOT>/06_country_table/country_table.csv.
    """
    out_root = Path(cfg.OUT_ROOT)
    if master is None:
        master = out_root / "06_country_table" / "country_table.csv"
    outs = [out_root / "06_country_table" / "fig05_africa_ssp_range.csv"]
    print(f"Country table: {master}")
    n = regenerate(Path(master), outs, gate=cfg.HEADLINE_GATE)
    print(f"\nDone. above the SSP range = {n} (HEADLINE_GATE africa_above: {cfg.HEADLINE_GATE['africa_above']})")
    return n


if __name__ == "__main__":
    # argv[1] overrides the country table path.
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
