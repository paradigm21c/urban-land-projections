"""
02_night_lights_monthly.py
===========================
Monthly VIIRS night-time-light slopes per country, a check of the annual slopes
(Supplementary Note 3).

Per-country trajectory from the monthly VNP46A3 composites (2017-01 to 2024-12,
96 months), area-weighted over ADM0 units, and the Theil-Sen slope of that
trajectory. Night-time light varies strongly within and between years (Li et al.
2026); the monthly series checks the annual slopes of 01_night_lights_annual
against that variation. The monthly series covers 2017-2024 and the annual
series 2014-2024 (11 years), so the two are compared by slope correlation
(ed03_ntl_country_scatter.py).

Units: the ADM0 zones of the 03_country_series RID raster (<OUT_ROOT>/03_country_series),
plus the null-WB_A3 polygons (Haiti, Iraq) keyed on ISO_A3, as in 01_night_lights_annual.

Output: <OUT_ROOT>/04_independent_evidence/night_lights_monthly_trajectory.csv
        <OUT_ROOT>/04_independent_evidence/night_lights_monthly_slope.csv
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
from rasterio.windows import Window

from urban_land_projections.pipeline_config import DATA_ROOT, MAX_WORKERS, OUT_ROOT, COUNTRY_SERIES_DIR
from urban_land_projections.pipeline_utils import iter_windows

from urban_land_projections.night_lights import null_wb_a3_trajectory  # noqa: E402

# ── Inputs ───────────────────────────────────────────────────────────
DATA = Path(DATA_ROOT)
TEMPLATE_TIF = DATA / "Ref_WorldCover_1km_2021_2021.tif"
NTL_DIR = DATA / "04_NTL" / "VNP46A3" / "AllAngle_Snow_Free_1km_monthly"
ADM0_RID_TIF = Path(COUNTRY_SERIES_DIR) / "country_id_1km.tif"
ADM0_META_CSV = Path(COUNTRY_SERIES_DIR) / "country_id_1km_meta.csv"
PIXEL_AREA_TIF = DATA / "00_Grid" / "PixelArea_km2_WorldCover_1km_4326.tif"

OUT_DIR = Path(OUT_ROOT) / "04_independent_evidence"
OUT_TRAJ = OUT_DIR / "night_lights_monthly_trajectory.csv"
OUT_SLOPE = OUT_DIR / "night_lights_monthly_slope.csv"

BLOCK = 1024


def _enumerate_monthly_paths() -> List[Tuple[float, Path]]:
    """Return list of (decimal_year, path) for all monthly NTL rasters."""
    paths = sorted(NTL_DIR.glob("VNP46A3_*toTemplate_average.tif"))
    out = []
    for p in paths:
        # Pattern: VNP46A3_YYYYMM01__... — extract YYYY and MM
        name = p.name
        try:
            yyyymmdd = name.split("_")[1]  # e.g. "20170101"
            yr = int(yyyymmdd[:4])
            mo = int(yyyymmdd[4:6])
            decyr = yr + (mo - 0.5) / 12.0  # mid-month decimal year
            out.append((decyr, p))
        except (IndexError, ValueError):
            continue
    return out


def _process_window(
    win: Window,
    monthly: List[Tuple[float, Path]],
    rid_path: Path,
    pixel_area_path: Path,
) -> dict:
    """Aggregate NTL × pixel_area within each ADM0 unit, per-month.

    Returns: {(rid, decyr): {"sum_ntl_x_area": float, "sum_area": float}}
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
    for decyr, np_path in monthly:
        with rasterio.open(np_path) as src:
            ntl = src.read(1, window=win, masked=False).astype(np.float32)
        ntl[ntl < 0] = np.nan
        ntl[ntl > 1e5] = np.nan
        valid_ntl = np.isfinite(ntl) & valid_rid

        unique_rids = np.unique(rid_int[valid_ntl])
        for r in unique_rids:
            m = (rid_int == r) & valid_ntl
            if not m.any():
                continue
            wts = area[m]
            vals = ntl[m]
            out[(int(r), decyr)] = {
                "sum_ntl_x_area": float((vals * wts).sum()),
                "sum_area": float(wts.sum()),
            }
    return out


def _theilsen(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    n = len(x)
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            if x[j] != x[i]:
                slopes.append((y[j] - y[i]) / (x[j] - x[i]))
    if not slopes:
        return float("nan"), float("nan")
    slope = float(np.median(slopes))
    intercept = float(np.median(y - slope * x))
    return slope, intercept


def main() -> None:
    print("=" * 70)
    print("Night-time lights (monthly): ADM0 trajectory + per-country slope")
    print("=" * 70, flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    monthly = _enumerate_monthly_paths()
    print(f"  Monthly rasters: {len(monthly)} ({monthly[0][0]:.2f} – {monthly[-1][0]:.2f})")

    with rasterio.open(TEMPLATE_TIF) as t:
        H, W = t.shape
        print(f"  Template: {H}x{W}, block={BLOCK}")

    rid_meta = pd.read_csv(ADM0_META_CSV)
    print(f"  ADM0 units: {len(rid_meta)}")

    accum: dict = {}
    workers = max(1, MAX_WORKERS // 2)
    print(f"  Workers: {workers}")

    n_windows = sum(1 for _ in iter_windows(W, H, BLOCK))
    print(f"  Total windows: {n_windows}")

    completed = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = []
        for win in iter_windows(W, H, BLOCK):
            futures.append(ex.submit(
                _process_window, win, monthly, ADM0_RID_TIF, PIXEL_AREA_TIF,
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

    print("\n  Aggregating to per-country monthly trajectory…")
    rows = []
    for (rid, decyr), st in accum.items():
        if st["sum_area"] <= 0:
            continue
        rows.append({
            "rid": rid,
            "decyr": decyr,
            "mean_ntl_areawt": float(st["sum_ntl_x_area"] / st["sum_area"]),
        })
    traj = pd.DataFrame(rows).merge(rid_meta, on="rid", how="left")
    traj = traj.rename(columns={"iso3": "wb_a3"})
    extra = null_wb_a3_trajectory(set(traj["wb_a3"].dropna()), monthly, "decyr")
    if not extra.empty:                      # null WB_A3 -> ISO_A3, as in 01_night_lights_annual
        print(f"  ISO_A3 fallback (null WB_A3): {sorted(extra['wb_a3'].unique())}")
        traj = pd.concat([traj, extra.drop(columns="land_area_km2")], ignore_index=True)
    traj = traj.sort_values(["wb_a3", "decyr"])
    traj.to_csv(OUT_TRAJ, index=False)
    print(f"  Saved trajectory: {OUT_TRAJ} ({len(traj)} rows)")

    # Per-country Theil-Sen on monthly data
    slope_rows = []
    for wb, sub in traj.groupby("wb_a3"):
        sub = sub.sort_values("decyr")
        if len(sub) < 24:  # require ≥ 2 years of monthly data
            continue
        x = sub["decyr"].values.astype(float)
        y = sub["mean_ntl_areawt"].values
        slope, intercept = _theilsen(x, y)
        slope_rows.append({
            "wb_a3": wb,
            "n_months": len(x),
            "slope_NTL_monthly_per_yr": slope,
            "intercept_NTL_monthly": intercept,
            "ntl_first_month": float(y[0]),
            "ntl_last_month": float(y[-1]),
            "frac_change_monthly": float((y[-1] - y[0]) / y[0]) if y[0] > 0 else float("nan"),
        })
    sl = pd.DataFrame(slope_rows)
    sl.to_csv(OUT_SLOPE, index=False)
    print(f"  Saved slope: {OUT_SLOPE} ({len(sl)} countries)")

    print(f"\n  Headline: monthly NTL slope median {sl['slope_NTL_monthly_per_yr'].median():.4f}/yr, "
          f"IQR {sl['slope_NTL_monthly_per_yr'].quantile(0.25):.4f}–{sl['slope_NTL_monthly_per_yr'].quantile(0.75):.4f}")
    print("Done.")


if __name__ == "__main__":
    main()
