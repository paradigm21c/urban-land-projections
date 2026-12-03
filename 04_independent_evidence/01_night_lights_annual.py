"""
01_night_lights_annual.py
==============================
Per-country VIIRS night-time-light (NTL) trajectory and Theil-Sen slope.

Aggregates the VNP46A4 annual AllAngle_Snow_Free 1-km rasters for NTL_YEARS
(2014-2024; 2012-2013 are left out for early-mission instability) to ADM0
units as area-weighted means, then fits a per-country all-pairwise Theil-Sen
slope (analogous to slope_obs of 01_projection_vs_observation for the urban land fraction). ED 3 and
ST 12 (ed03_ntl_country_scatter.py) compare these NTL slopes with the
urban land fraction slopes, an independent measurement.

Units: the ADM0 zones of the 03_country_series RID raster (<OUT_ROOT>/03_country_series),
plus the polygons whose WB_A3 is null (Haiti, Iraq), keyed on ISO_A3 as in
02_urban_land_by_country (rid -1 in the trajectory).

Output: <OUT_ROOT>/04_independent_evidence/night_lights_annual_trajectory.csv
            rid, ntl_year, mean_ntl_areawt, land_area_km2, wb_a3
        <OUT_ROOT>/04_independent_evidence/night_lights_annual_mann_kendall.csv
            wb_a3, mk_tau, mk_pvalue, n_years  (Kendall's tau of the series
            against time, scipy.stats.kendalltau)
        <OUT_ROOT>/04_independent_evidence/night_lights_annual_slope.csv
            wb_a3, n_years, slope_NTL_per_yr, intercept_NTL, ntl_<first year>,
            ntl_<last year>, delta_<first>_<last>, frac_change
            (named after NTL_YEARS: ntl_2014, ntl_2024, delta_2014_2024)
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window, from_bounds
from scipy.stats import kendalltau

from urban_land_projections.pipeline_config import BOUNDARY_DIR, DATA_ROOT, MAX_WORKERS, OUT_ROOT, COUNTRY_SERIES_DIR
from urban_land_projections.pipeline_utils import iter_windows
from urban_land_projections.night_lights import (  # noqa: F401
    null_wb_a3_trajectory, null_wb_a3_units, polygon_zonal_series)

# ── Inputs ───────────────────────────────────────────────────────────
DATA = Path(DATA_ROOT)
TEMPLATE_TIF = DATA / "Ref_WorldCover_1km_2021_2021.tif"
NTL_DIR = DATA / "04_NTL" / "VNP46A4" / "AllAngle_Snow_Free"
ADM0_RID_TIF = Path(COUNTRY_SERIES_DIR) / "country_id_1km.tif"
ADM0_META_CSV = Path(COUNTRY_SERIES_DIR) / "country_id_1km_meta.csv"
WB_ADM0_SHP = (Path(BOUNDARY_DIR) / "World Bank Official Boundaries - Admin 0"
               / "WB_GAD_ADM0.shp")
PIXEL_AREA_TIF = DATA / "00_Grid" / "PixelArea_km2_WorldCover_1km_4326.tif"

NTL_YEARS: List[int] = list(range(2014, 2025))  # 2012-2013 are left out (early-mission instability), as in Li et al. (2026)

OUT_DIR = Path(OUT_ROOT) / "04_independent_evidence"
OUT_TRAJ = OUT_DIR / "night_lights_annual_trajectory.csv"
OUT_SLOPE = OUT_DIR / "night_lights_annual_slope.csv"
OUT_MK = OUT_DIR / "night_lights_annual_mann_kendall.csv"

BLOCK = 1024


def _ntl_path(year: int) -> Path:
    matches = list(NTL_DIR.glob(f"VNP46A4_{year}_*toTemplate_average.tif"))
    if not matches:
        raise FileNotFoundError(f"No VIIRS NTL raster for year {year}")
    return matches[0]


def _process_window(
    win: Window,
    ntl_paths: List[Path],
    rid_path: Path,
    pixel_area_path: Path,
    n_years: int,
) -> dict:
    """Aggregate NTL × pixel_area within each ADM0 unit, per-year.

    Returns: {(rid, year): {"sum_ntl_x_area": float, "sum_area": float}}
    """
    with rasterio.open(rid_path) as src:
        rid = src.read(1, window=win, masked=False)
    rid_int = rid.astype(np.int32)
    valid_rid = rid_int > 0
    if not valid_rid.any():
        return {}

    with rasterio.open(pixel_area_path) as src:
        area = src.read(1, window=win, masked=False).astype(np.float32)
    area[~np.isfinite(area)] = 0.0

    out = {}
    for yr, np_path in zip(NTL_YEARS, ntl_paths):
        with rasterio.open(np_path) as src:
            ntl = src.read(1, window=win, masked=False).astype(np.float32)
        ntl[ntl < 0] = np.nan
        ntl[ntl > 1e5] = np.nan
        valid_ntl = np.isfinite(ntl) & valid_rid

        # Aggregate by rid (vectorised)
        unique_rids = np.unique(rid_int[valid_ntl])
        for r in unique_rids:
            mask = (rid_int == r) & valid_ntl
            if not mask.any():
                continue
            wts = area[mask]
            vals = ntl[mask]
            out[(int(r), yr)] = {
                "sum_ntl_x_area": float((vals * wts).sum()),
                "sum_area": float(wts.sum()),
            }
    return out


def _theilsen(years: np.ndarray, values: np.ndarray) -> Tuple[float, float]:
    n = len(years)
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            if years[j] != years[i]:
                slopes.append((values[j] - values[i]) / (years[j] - years[i]))
    if not slopes:
        return float("nan"), float("nan")
    slope = float(np.median(slopes))
    intercept = float(np.median(values - slope * years))
    return slope, intercept


def slope_row(wb_a3: str, years: np.ndarray, vals: np.ndarray) -> dict:
    """Per-country summary row of night_lights_annual_slope.csv.

    The endpoint columns hold the values of the first and last NTL_YEARS and
    are named after them; a country without a value for one of those years
    gets NaN there rather than another year's value under that name.
    """
    first, last = NTL_YEARS[0], NTL_YEARS[-1]
    slope, intercept = _theilsen(years, vals)
    by_year = {int(y): float(v) for y, v in zip(years, vals)}
    v0, v1 = by_year.get(first, float("nan")), by_year.get(last, float("nan"))
    return {
        "wb_a3": wb_a3,
        "n_years": len(years),
        "slope_NTL_per_yr": slope,
        "intercept_NTL": intercept,
        f"ntl_{first}": v0,
        f"ntl_{last}": v1,
        f"delta_{first}_{last}": v1 - v0,
        "frac_change": (v1 - v0) / v0 if v0 > 0 else float("nan"),
    }


def mk_row(wb_a3: str, years: np.ndarray, vals: np.ndarray) -> dict:
    """Mann-Kendall trend of one annual series as Kendall's tau against time
    (scipy.stats.kendalltau), the statistic of night_lights_annual_mann_kendall.csv. A
    constant series (no light in any year) has no trend: tau 0, P 1
    (kendalltau itself returns NaN there)."""
    if len(years) < 3:
        tau, p = float("nan"), float("nan")
    elif np.ptp(vals) == 0:
        tau, p = 0.0, 1.0
    else:
        tau, p = kendalltau(years, vals)
    return {"wb_a3": wb_a3, "mk_tau": float(tau), "mk_pvalue": float(p),
            "n_years": len(years)}


def main() -> None:
    print("=" * 70)
    print("Night-time lights (annual): ADM0 trajectory + per-country slope")
    print("=" * 70, flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ntl_paths = [_ntl_path(y) for y in NTL_YEARS]
    print(f"  NTL years: {NTL_YEARS[0]}–{NTL_YEARS[-1]}  ({len(ntl_paths)} rasters)")

    with rasterio.open(TEMPLATE_TIF) as t:
        H, W = t.shape
        print(f"  Template: {H}x{W}, block={BLOCK}")

    rid_meta = pd.read_csv(ADM0_META_CSV)  # rid, iso3
    print(f"  ADM0 units: {len(rid_meta)}")

    # Aggregate
    accum: dict = {}  # (rid, year) → {sum_ntl_x_area, sum_area}
    n_windows = sum(1 for _ in iter_windows(W, H, BLOCK))
    print(f"  Total windows: {n_windows}")

    workers = max(1, MAX_WORKERS // 2)
    print(f"  Workers: {workers}")

    completed = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = []
        for win in iter_windows(W, H, BLOCK):
            futures.append(ex.submit(
                _process_window, win, ntl_paths, ADM0_RID_TIF,
                PIXEL_AREA_TIF, len(NTL_YEARS),
            ))
        for fut in as_completed(futures):
            res = fut.result()
            for key, st in res.items():
                if key not in accum:
                    accum[key] = {"sum_ntl_x_area": 0.0, "sum_area": 0.0}
                accum[key]["sum_ntl_x_area"] += st["sum_ntl_x_area"]
                accum[key]["sum_area"] += st["sum_area"]
            completed += 1
            if completed % 200 == 0:
                print(f"  windows {completed}/{n_windows}", flush=True)

    print("\n  Aggregating to per-country trajectory…")

    # Build trajectory dataframe
    rows = []
    for (rid, yr), st in accum.items():
        if st["sum_area"] <= 0:
            continue
        mean_ntl = st["sum_ntl_x_area"] / st["sum_area"]
        rows.append({
            "rid": rid,
            "ntl_year": yr,
            "mean_ntl_areawt": float(mean_ntl),
            "land_area_km2": float(st["sum_area"]),
        })
    traj = pd.DataFrame(rows).merge(rid_meta, on="rid", how="left")
    traj = traj.rename(columns={"iso3": "wb_a3"})
    extra = null_wb_a3_trajectory(set(traj["wb_a3"].dropna()),
                                  list(zip(NTL_YEARS, ntl_paths)), "ntl_year")
    if not extra.empty:
        print(f"  ISO_A3 fallback (null WB_A3): {sorted(extra['wb_a3'].unique())}")
        traj = pd.concat([traj, extra], ignore_index=True)
    traj = traj.sort_values(["wb_a3", "ntl_year"])
    traj.to_csv(OUT_TRAJ, index=False)
    print(f"  Saved trajectory: {OUT_TRAJ} ({len(traj)} rows)")

    # Per-country Theil-Sen slope and Mann-Kendall trend
    slope_rows, mk_rows = [], []
    for wb, sub in traj.groupby("wb_a3"):
        sub = sub.sort_values("ntl_year")
        if len(sub) < 5:
            continue
        years = sub["ntl_year"].values.astype(float)
        vals = sub["mean_ntl_areawt"].values
        slope_rows.append(slope_row(wb, years, vals))
        mk_rows.append(mk_row(wb, years, vals))
    sl = pd.DataFrame(slope_rows)
    sl.to_csv(OUT_SLOPE, index=False)
    print(f"  Saved slope: {OUT_SLOPE} ({len(sl)} countries)")
    pd.DataFrame(mk_rows).to_csv(OUT_MK, index=False)
    print(f"  Saved Mann-Kendall: {OUT_MK} ({len(mk_rows)} countries)")

    print("\n  Headline: NTL slope distribution across ADM0")
    print(f"    median {sl['slope_NTL_per_yr'].median():.4f}/yr, "
          f"IQR {sl['slope_NTL_per_yr'].quantile(0.25):.4f}–{sl['slope_NTL_per_yr'].quantile(0.75):.4f}")
    print("Done.")


if __name__ == "__main__":
    main()
