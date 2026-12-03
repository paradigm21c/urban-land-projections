"""Supplementary Table 22 — Headline Wilson intervals after effective-sample-size adjustment.

The ST16 Wilson intervals use nominal country counts,
but countries are spatially dependent (Moran's I of the driver-model
residuals at k = 6 nearest neighbours = 0.19). Each headline interval is
recomputed with the effective sample size

    n_eff = n * (1 - I) / (1 + I)

(the first-order autoregressive analogue; 177 -> about 120 at I = 0.19),
with I read from 08_tables/table_st06_driver_diagnostics.csv, the output of
the Moran's I script (06_st06_driver_diagnostics), not hard-coded. The point
estimate k/n is kept: the effective-n interval is the Wilson interval at
p = k/n with n_eff, so only its width changes.

The deflation is borrowed from the driver-regression residual
autocorrelation (the only effective-n estimate in the pipeline); it is an
approximation for the classification proportions, stated as such.

All counts are computed from country_table.csv (main analysis set): the
above-range and Africa rows from beyond_high / is_africa, checked against
pipeline_config.HEADLINE_GATE as in ST1 and ST20; the two
severe-under-capture rows from the 2050 capture ratio (same definition as
04_severe_population_range.py).
"""
import math
from pathlib import Path

import pandas as pd

from urban_land_projections import pipeline_config as cfg

OUT_DIR = Path(cfg.OUT_ROOT) / "08_tables"
COUNTRY_TABLE_CSV = Path(cfg.COUNTRY_TABLE_CSV)
MORAN_CSV = Path(cfg.TABLES_DIR) / "table_st06_driver_diagnostics.csv"
MORAN_K = 6              # primary neighbourhood of the Moran's I script
SEVERE_CAPTURE = 0.5     # 2050 capture below this = severe under-capture


def wilson(p: float, n: float, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a proportion p with (possibly non-integer) n."""
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = (z / den) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return centre - half, centre + half


def read_moran_i(path: Path = MORAN_CSV, k: int = MORAN_K) -> float:
    """Residual Moran's I at k nearest neighbours, from the Moran's I script."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found: run the Moran's I script first "
            "(08_tables/06_st06_driver_diagnostics.py)")
    m = pd.read_csv(path)
    row = m[(m["block"] == "moran_resid") & (m["quantity"] == f"I_knn{k}")]
    if len(row) != 1:
        raise ValueError(f"{path}: expected one moran_resid I_knn{k} row, "
                         f"found {len(row)}")
    return float(row["value"].iloc[0])


def effective_fraction(moran_i: float) -> float:
    """n_eff / n = (1 - I) / (1 + I); no deflation when I <= 0."""
    i = max(moran_i, 0.0)
    return (1.0 - i) / (1.0 + i)


def _flag(s: pd.Series) -> pd.Series:
    return s.astype(str) == "True"


def headline_counts(b: pd.DataFrame) -> dict:
    """Classification counts of the main-set country-table rows (HEADLINE_GATE keys)."""
    above, africa = _flag(b["beyond_high"]), _flag(b["is_africa"])
    return {"n": len(b), "above": int(above.sum()),
            "within": int(_flag(b["within"]).sum()),
            "below": int(_flag(b["beyond_low"]).sum()),
            "africa_above": int((above & africa).sum()),
            "africa_n": int(africa.sum())}


def check_gate(counts: dict) -> None:
    """Hard-stop unless the country table reproduces pipeline_config.HEADLINE_GATE."""
    if counts != cfg.HEADLINE_GATE:
        raise SystemExit(
            f"VALIDATION GATE FAILED: country_table gives {counts}, "
            f"pipeline_config.HEADLINE_GATE is {cfg.HEADLINE_GATE}. STOP.")


def severe_counts(b: pd.DataFrame) -> tuple[tuple[int, int], tuple[int, int]]:
    """(k, n) for severe under-capture and for above-range among severe.

    Same definition as 04_severe_population_range.py: 2050 capture
    cap50 = max(fcast_baseline + slope_fut * 30, 0)
            / max(obs_baseline + slope_obs * 31, 0) < 0.5,
    i.e. the projection runs from its 2020 value and the observation from its
    2019-centred 2018-2020 anchor; a non-positive observed value is never
    severe.
    """
    obs50 = (b["obs_baseline"]
             + b["slope_obs"] * cfg.OBS_YEARS_TO_TARGET).clip(lower=0)
    fct50 = (b["fcast_baseline"]
             + b["slope_fut"] * cfg.FCAST_YEARS_TO_TARGET).clip(lower=0)
    severe = (fct50 / obs50.where(obs50 > 0)) < SEVERE_CAPTURE
    k_sev = int(severe.sum())
    return (k_sev, len(b)), (int((severe & _flag(b["beyond_high"])).sum()), k_sev)


def interval_row(name: str, k: int, n: int, frac: float) -> dict:
    """Nominal and effective-n Wilson intervals at the same p = k/n."""
    p = k / n
    lo_nom, hi_nom = wilson(p, n)
    n_eff = n * frac
    lo_eff, hi_eff = wilson(p, n_eff)
    return {
        "headline": name, "k": k, "n": n, "share_pct": 100 * p,
        "wilson_lo_nominal": 100 * lo_nom, "wilson_hi_nominal": 100 * hi_nom,
        "n_eff": round(n_eff, 1),
        "wilson_lo_effn": 100 * lo_eff, "wilson_hi_effn": 100 * hi_eff,
        "halfwidth_inflation": ((hi_eff - lo_eff) / (hi_nom - lo_nom)),
    }


def main() -> None:
    master = pd.read_csv(COUNTRY_TABLE_CSV)
    b = master[_flag(master["in_main_set"])]
    counts = headline_counts(b)
    check_gate(counts)
    (k_sev, n_sev), (k_sev_above, n_sev_above) = severe_counts(b)
    moran_i = read_moran_i(MORAN_CSV)
    frac = effective_fraction(moran_i)
    print(f"Moran's I (residuals, k={MORAN_K}) = {moran_i:.4f} -> "
          f"n_eff / n = (1 - I) / (1 + I) = {frac:.4f}")
    headlines = [
        ("Above SSP range 2050", counts["above"], counts["n"]),
        ("Severe under-capture 2050", k_sev, n_sev),
        ("P(above SSP range | severe)", k_sev_above, n_sev_above),
        ("Africa above SSP range", counts["africa_above"], counts["africa_n"]),
    ]
    rows = [interval_row(name, k, n, frac) for name, k, n in headlines]

    # Written unrounded so the display rounds once.
    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "table_st22_effective_n_wilson.csv", index=False)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
