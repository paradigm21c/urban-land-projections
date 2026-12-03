#!/usr/bin/env python3
"""
07_huang_stack — Stack raw Huang (2019) urban-probability TIFs to 1/120° template grid.

Reads each ``urban-ssp{N}.tif`` from the raw archive and writes a multi-band
GeoTIFF resampled to the project template (1/120° ≈ 1 km, EPSG:4326).

Input : <raw root>/02_Projection/Huang_2019/urban-ssp{1..5}.tif
        <raw root>/02_Projection/Gao_2021/ancillary-layers-geotiff/land_mask.tif
        (<raw root> = $PROJ_RAW_DATA_ROOT, default: the parent of DATA_ROOT)
Output: <DATA_ROOT>/02_Future/HUANG_0p008333deg_SSP{1..5}_<year_range>.tif

The raw rasters store only cells with an urban probability of at least 0.01;
every other cell, on land or water, holds the float64 no-data value
(-1.797e308). Land cells without a stored value are written as 0.0
(probability below 0.01); water and cells outside the raw grid stay NaN.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

# ── Paths ─────────────────────────────────────────────────────────────
# Resolved from pipeline_config like the other steps: DATA_ROOT
# (PROJ_DATA_ROOT) holds the harmonized 1 km rasters. The raw Huang downloads
# sit in $PROJ_RAW_DATA_ROOT/02_Projection/ (RUNBOOK); the raw root defaults to
# the parent of DATA_ROOT.
from urban_land_projections.pipeline_config import DATA_ROOT, TEMPLATE_TIF
_RAW_ROOT = Path(os.environ.get("PROJ_RAW_DATA_ROOT") or Path(DATA_ROOT).parent)
RAW_DIR = _RAW_ROOT / "02_Projection" / "Huang_2019"
OUT_DIR = Path(DATA_ROOT) / "02_Future"
# Land mask on the 1/120-degree grid (1 = land) from the Gao & Pesaresi (2021)
# ancillary layers (doi:10.1038/s41597-021-01052-0), part of the GAO raw
# download. The template cannot serve: its nodata 0 covers water and zero-urban
# land alike.
LAND_MASK_TIF = _RAW_ROOT / "02_Projection" / "Gao_2021" / "ancillary-layers-geotiff" / "land_mask.tif"


def _resample_to_template(src_path: str, tmpl_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Read all bands from *src_path*, warping to the template grid.

    Returns (data, raw_nodata): data is float64 with NaN outside the raw grid;
    raw_nodata marks template cells whose nearest raw cell is the source
    no-data value. The VRT ignores the source no-data so that the two cases
    stay apart (with the default, no-data would be copied through as -1.797e308).
    """
    with rasterio.open(tmpl_path) as tmpl:
        t_crs = tmpl.crs
        t_transform = tmpl.transform
        t_w, t_h = tmpl.width, tmpl.height

    with rasterio.open(src_path) as src:
        nd = src.nodata
        with WarpedVRT(src, crs=t_crs, transform=t_transform,
                       width=t_w, height=t_h,
                       resampling=Resampling.nearest,
                       src_nodata=None, nodata=np.nan) as vrt:
            data = vrt.read().astype(np.float64)  # shape (bands, H, W)
    raw_nodata = np.isinf(data)
    if nd is not None and np.isfinite(nd):
        raw_nodata |= data == nd
    return data, raw_nodata


def _land_mask_on_template(mask_path: str, tmpl_path: str) -> np.ndarray:
    """Boolean land mask (mask value > 0) on the template grid; False outside the mask grid."""
    with rasterio.open(tmpl_path) as tmpl:
        t_crs, t_transform = tmpl.crs, tmpl.transform
        t_w, t_h = tmpl.width, tmpl.height
    with rasterio.open(mask_path) as src:
        with WarpedVRT(src, crs=t_crs, transform=t_transform,
                       width=t_w, height=t_h, resampling=Resampling.nearest,
                       src_nodata=None, nodata=None) as vrt:
            return vrt.read(1) > 0


def _fill_land_nodata(band: np.ndarray, raw_nodata: np.ndarray,
                      land: np.ndarray) -> np.ndarray:
    """float32 band: stored values kept, raw no-data -> 0.0 on land, NaN elsewhere."""
    out = np.full(band.shape, np.nan, dtype=np.float32)
    keep = ~raw_nodata                 # never cast -1.797e308 (float32 overflow)
    out[keep] = band[keep]
    out[raw_nodata & land] = 0.0
    return out


def main() -> None:
    ssps = sorted(RAW_DIR.glob("urban-ssp*.tif"))
    if not ssps:
        raise SystemExit(
            f"[ERROR] No urban-ssp*.tif found in {RAW_DIR}. Set PROJ_RAW_DATA_ROOT "
            "(RUNBOOK) to the directory that holds 02_Projection/Huang_2019.")
    if not Path(LAND_MASK_TIF).exists():
        raise SystemExit(
            f"[ERROR] Land mask not found: {LAND_MASK_TIF} (Gao_2021 ancillary "
            "layers; set PROJ_RAW_DATA_ROOT as for the HUANG rasters).")
    os.makedirs(OUT_DIR, exist_ok=True)

    with rasterio.open(TEMPLATE_TIF) as tmpl:
        profile = tmpl.profile.copy()
    land = _land_mask_on_template(str(LAND_MASK_TIF), TEMPLATE_TIF)

    for raw in ssps:
        ssp_num = raw.stem.replace("urban-ssp", "")
        print(f"\n[07_huang_stack] Processing HUANG SSP{ssp_num}: {raw.name}")

        data, raw_nodata = _resample_to_template(str(raw), TEMPLATE_TIF)
        n_bands = data.shape[0]

        # Determine year labels from band count
        with rasterio.open(str(raw)) as src:
            descs = list(src.descriptions)

        # Huang et al. (2019): one band per SSP (2050); two bands would be read as 2020 and 2050
        if n_bands == 1:
            year_labels = [2050]
        elif n_bands == 2:
            year_labels = [2020, 2050]
        else:
            # Fallback: parse descriptions or assign decade increments
            year_labels = []
            for d in descs:
                if d and d.strip().isdigit():
                    year_labels.append(int(d.strip()))
            if len(year_labels) != n_bands:
                year_labels = list(range(2020, 2020 + n_bands * 10, 10))

        y0, y1 = year_labels[0], year_labels[-1]
        out_name = f"HUANG_0p008333deg_SSP{ssp_num}_{y0}_{y1}.tif"
        out_path = OUT_DIR / out_name

        profile.update(
            dtype="float32",
            count=n_bands,
            compress="zstd",
            predictor=2,
            nodata=np.nan,
        )
        with rasterio.open(str(out_path), "w", **profile) as dst:
            for b in range(n_bands):
                band = _fill_land_nodata(data[b], raw_nodata[b], land)
                dst.write(band, b + 1)
                dst.set_band_description(b + 1, str(year_labels[b]))

        print(f"  -> {out_name}  ({n_bands} bands: {year_labels})")

    print("\n[07_huang_stack] Done.")


if __name__ == "__main__":
    main()
