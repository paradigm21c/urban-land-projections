#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
WSF3D V02 building fraction, building height and built-up volume density on the 1 km
template grid (input of 04_independent_evidence/03_building_volume; ED 5 / ST19).

What this script does
---------------------
1) Batch-inspect raster metadata (CRS/EPSG/pixel size/nodata/extent) and save CSV
2) Aggregate WSF3D variables (BF/BH/BV) to the TEMPLATE grid
3) Align outputs exactly to TEMPLATE grid (CRS/extent/resolution/alignment)
4) Convert the 1-km means to physical units

Key variable-specific rules (default)
-------------------------------------
- BF (Building Fraction): average, % -> fraction 0-1
- BH (Building Height): BF-weighted average, excluding BH==0 (treat as missing; WSF3D caveat),
  dm -> m
- BV (Building Volume): average of m3 per native pixel, divided by the native pixel's
  ground area -> built-up volume density, m3 per m2

Units of the WSF3D V02 native layers (DLR)
------------------------------------------
BuildingFraction % of the pixel (uint8, nodata 255), BuildingHeight dm (int16,
nodata -32767), BuildingVolume m3 per pixel (int32, nodata -32767; BV = area x
height). Nodata covers everything outside the WSF settlement mask, so every
1-km value is a mean over settlement pixels. The mosaic's grid is a uniform
2.8", but above 50 deg each value describes a TanDEM-X pixel k times wider in
longitude (k = 1.5 / 2 / 3 / 5 from 50 / 60 / 70 / 80 deg, both hemispheres):
BuildingArea / BuildingFraction equals (6378137 m x 2.8")^2 x cos(lat) x k to
0.1 % at 19 test sites. Left in % / dm / m3 per native pixel, country built
volume would scale with cos(lat) x k, so step 4 converts every layer.

Outputs (in --out-dir)
----------------------
- WSF3D_BF_fraction__toTemplate.tif           fraction 0-1
- WSF3D_BH_m__toTemplate.tif                  m
- WSF3D_BVdensity_m3_per_m2__toTemplate.tif   m3 per m2 of settlement-pixel ground area
- _warped/WSF3D_{BF,BH,BV}__toTemplate.tif    the 1-km means in native units (%, dm,
  m3 per native pixel); --from-warped DIR converts such files without re-warping

Notes
-----
- This script assumes BF/BH/BV source rasters are on the same native grid if BH weighted mode is used.
- If BH/BF grids differ, script falls back to simple BH average excluding 0 (configurable).
- The template grid (TEMPLATE_TIF, 1 km) sets the output projection, extent and resolution.
- BV density divides the 1-km mean by the native pixel area at the 1-km cell's centre
  latitude; within a cell the area varies by < 1e-3 (8e-4 at 80 deg; k changes only on
  whole-cell rows).

Design
------
- Avoids VRT dependency for final mosaicking/regridding
- Uses GDAL Warp directly
- Block-wise computations for large rasters (BH weighted)

Usage
-----
  python 01_download/18_wsf3d_to_1km.py [--out-dir <dir>]          # full run
  python 01_download/18_wsf3d_to_1km.py --out-dir <dir> --from-warped <dir of native-unit warps>
The output folder defaults to pipeline_config.WSF3D_DIR (<DATA_ROOT>/09_WSF_building);
the GDAL helpers live in wsf3d_gdal.py.
"""

import os
import sys
import time
import shutil
import argparse
from pathlib import Path
from typing import Optional, Dict

import numpy as np
from osgeo import gdal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from urban_land_projections.pipeline_config import (DATA_ROOT, TEMPLATE_TIF as _CFG_TEMPLATE_TIF,  # noqa: E402
                                      WSF3D_DIR)
from wsf3d_gdal import (  # noqa: E402
    OUT_FLOAT_DTYPE, OUT_FLOAT_NODATA, ensure_dir, read_raster_info, inspect_rasters_to_csv,
    auto_find_variable_files, get_template_info, warp_to_template, same_grid,
    build_bh_weighted_numden_native, divide_rasters, create_bh_zero_as_nodata,
    infer_src_nodata, _scale_rows)

gdal.UseExceptions()

# =========================================================
# Settings
# =========================================================

# Root folder that contains WSF/WSF3D files (recursive search). Raw downloads sit
# under $PROJ_RAW_DATA_ROOT (default: the parent of DATA_ROOT).
_RAW_ROOT = Path(os.environ.get("PROJ_RAW_DATA_ROOT") or Path(DATA_ROOT).parent)
WSF_ROOT = str(_RAW_ROOT / "12_Auxdata" / "04_WSF_building")

# Template grid TIFF (THIS determines final CRS/resolution/extent/alignment)
TEMPLATE_TIF = _CFG_TEMPLATE_TIF

# Outputs go to the processed WSF3D folder that 03_building_volume reads
# (never into the raw download folder).
DEFAULT_OUT_DIR = str(WSF3D_DIR)

# ---------------------------------------------------------
# FILE DISCOVERY / MAPPING
# ---------------------------------------------------------
# Expected file names under --wsf-root; a name that is missing is searched for with
# AUTO_PATTERNS below (case-insensitive).
INPUT_FILES = {
    "BF": os.path.join(WSF_ROOT, "WSF3D_V02_BuildingFraction.tif"),
    "BH": os.path.join(WSF_ROOT, "WSF3D_V02_BuildingHeight.tif"),
    "BV": os.path.join(WSF_ROOT, "WSF3D_V02_BuildingVolume.tif"),
}

# Search patterns for the file names
AUTO_PATTERNS = {
    "BF": [r"\bBF\b", r"building[_\- ]?fraction"],
    "BH": [r"\bBH\b", r"building[_\- ]?height"],
    "BV": [r"\bBV\b", r"building[_\- ]?volume"],
}


# ---------------------------------------------------------
# PROCESSING RULES
# ---------------------------------------------------------
# BF: typically average
BF_RESAMPLE = "average"

# BH aggregation mode:
# - "bf_weighted_exclude_zero": (recommended for WSF3D) build numerator=BH*BF and denominator=BF with BH>0 only
# - "average_exclude_zero": simple average with BH==0 treated as nodata
# - "average_raw": simple average (keeps zeros)
BH_MODE = "bf_weighted_exclude_zero"

# If BH_MODE uses BF weights but BF/BH grid mismatch, fallback:
BH_FALLBACK_MODE_IF_GRID_MISMATCH = "average_exclude_zero"

# BV aggregation mode: the 1-km mean of m3 per native pixel, converted to a
# density afterwards (convert_bv_to_density).
BV_MODE = "average"

# ---------------------------------------------------------
# UNITS (see the module docstring)
# ---------------------------------------------------------
NATIVE_PIXEL_DEG = 2.8 / 3600          # WSF3D V02 mosaic grid
DLR_SPHERE_RADIUS_M = 6378137.0        # pixel-area convention behind BuildingFraction
# TanDEM-X longitude oversampling: (lower |lat| bound, factor), highest first
LON_FACTOR_BANDS = ((80.0, 5.0), (70.0, 3.0), (60.0, 2.0), (50.0, 1.5))
BF_PERCENT_TO_FRACTION = 0.01
BH_DM_TO_M = 0.1

# 1-km means in native units and the converted outputs
WARPED_NAMES = {"BF": "WSF3D_BF__toTemplate.tif",
                "BH": "WSF3D_BH__toTemplate.tif",
                "BV": "WSF3D_BV__toTemplate.tif"}
OUTPUT_NAMES = {"BF": "WSF3D_BF_fraction__toTemplate.tif",
                "BH": "WSF3D_BH_m__toTemplate.tif",
                "BV": "WSF3D_BVdensity_m3_per_m2__toTemplate.tif"}


# Cleanup temp intermediates?
CLEAN_TMP = True

# Overwrite existing outputs?
OVERWRITE = False


# GDAL helpers (inventory, template grid, warps, block-wise passes) live in
# wsf3d_gdal.py.


# =========================================================
# VARIABLE-SPECIFIC PIPELINE
# =========================================================
def process_bf(bf_path: str, out_path: str, template_info: Dict):
    print("\n[STEP] BF -> template (average)")
    src_nd = infer_src_nodata(bf_path)
    return warp_to_template(
        bf_path, out_path, template_info,
        resample_alg=BF_RESAMPLE,
        src_nodata=src_nd,
        dst_nodata=OUT_FLOAT_NODATA,
        out_type=OUT_FLOAT_DTYPE,
        overwrite=OVERWRITE
    )


def process_bh(bh_path: str, bf_path: Optional[str], out_path: str, template_info: Dict,
               tmp_dir: str):
    print(f"\n[STEP] BH -> template (mode={BH_MODE})")

    if BH_MODE == "average_raw":
        src_nd = infer_src_nodata(bh_path)
        return warp_to_template(
            bh_path, out_path, template_info,
            resample_alg="average",
            src_nodata=src_nd,
            dst_nodata=OUT_FLOAT_NODATA,
            out_type=OUT_FLOAT_DTYPE,
            overwrite=OVERWRITE
        )

    if BH_MODE == "average_exclude_zero":
        # Treat BH==0 as missing by translating BH zeros to nodata in a temp file (blockwise)
        tmp_bh_nozero = os.path.join(tmp_dir, "BH_zero_as_nodata_native.tif")
        create_bh_zero_as_nodata(bh_path, tmp_bh_nozero, nodata_out=OUT_FLOAT_NODATA)
        return warp_to_template(
            tmp_bh_nozero, out_path, template_info,
            resample_alg="average",
            src_nodata=OUT_FLOAT_NODATA,
            dst_nodata=OUT_FLOAT_NODATA,
            out_type=OUT_FLOAT_DTYPE,
            overwrite=OVERWRITE
        )

    if BH_MODE == "bf_weighted_exclude_zero":
        if bf_path is None or (not os.path.exists(bf_path)):
            raise RuntimeError("BH_MODE requires BF file, but BF path is missing.")

        # Check native grid match
        ds_bh = gdal.Open(bh_path, gdal.GA_ReadOnly)
        ds_bf = gdal.Open(bf_path, gdal.GA_ReadOnly)
        native_match = (ds_bh is not None and ds_bf is not None and same_grid(ds_bh, ds_bf))
        ds_bh = ds_bf = None

        if not native_match:
            print(f"[WARN] BH/BF native grid mismatch -> fallback BH mode: {BH_FALLBACK_MODE_IF_GRID_MISMATCH}")
            if BH_FALLBACK_MODE_IF_GRID_MISMATCH == "average_exclude_zero":
                tmp_bh_nozero = os.path.join(tmp_dir, "BH_zero_as_nodata_native.tif")
                create_bh_zero_as_nodata(bh_path, tmp_bh_nozero, nodata_out=OUT_FLOAT_NODATA)
                return warp_to_template(
                    tmp_bh_nozero, out_path, template_info,
                    resample_alg="average",
                    src_nodata=OUT_FLOAT_NODATA,
                    dst_nodata=OUT_FLOAT_NODATA,
                    out_type=OUT_FLOAT_DTYPE,
                    overwrite=OVERWRITE
                )
            else:
                src_nd = infer_src_nodata(bh_path)
                return warp_to_template(
                    bh_path, out_path, template_info,
                    resample_alg="average",
                    src_nodata=src_nd,
                    dst_nodata=OUT_FLOAT_NODATA,
                    out_type=OUT_FLOAT_DTYPE,
                    overwrite=OVERWRITE
                )

        # Weighted workflow: native num/den -> template average -> divide
        num_native = os.path.join(tmp_dir, "BHxBF_num_native.tif")
        den_native = os.path.join(tmp_dir, "BF_den_native.tif")
        num_aligned = os.path.join(tmp_dir, "BHxBF_num_template_avg.tif")
        den_aligned = os.path.join(tmp_dir, "BF_den_template_avg.tif")

        build_bh_weighted_numden_native(
            bh_path, bf_path,
            num_native, den_native,
            bh_zero_is_missing=True,
            nodata_out=OUT_FLOAT_NODATA
        )

        warp_to_template(
            num_native, num_aligned, template_info,
            resample_alg="average",
            src_nodata=OUT_FLOAT_NODATA,
            dst_nodata=OUT_FLOAT_NODATA,
            out_type=OUT_FLOAT_DTYPE,
            overwrite=True
        )
        warp_to_template(
            den_native, den_aligned, template_info,
            resample_alg="average",
            src_nodata=OUT_FLOAT_NODATA,
            dst_nodata=OUT_FLOAT_NODATA,
            out_type=OUT_FLOAT_DTYPE,
            overwrite=True
        )

        return divide_rasters(num_aligned, den_aligned, out_path, nodata=OUT_FLOAT_NODATA)

    raise RuntimeError(f"Unknown BH_MODE: {BH_MODE}")


def process_bv(bv_path: str, out_path: str, template_info: Dict):
    print(f"\n[STEP] BV -> template (mode={BV_MODE})")
    src_nd = infer_src_nodata(bv_path)

    resample = BV_MODE
    return warp_to_template(
        bv_path, out_path, template_info,
        resample_alg=resample,
        src_nodata=src_nd,
        dst_nodata=OUT_FLOAT_NODATA,
        out_type=OUT_FLOAT_DTYPE,
        overwrite=OVERWRITE
    )


# =========================================================
# UNIT CONVERSION
# =========================================================
def wsf3d_lon_factor(lat):
    """TanDEM-X longitude oversampling k(|lat|) behind each WSF3D V02 value."""
    a = np.abs(np.asarray(lat, dtype=np.float64))
    return np.select([a >= lo for lo, _ in LON_FACTOR_BANDS],
                     [k for _, k in LON_FACTOR_BANDS], default=1.0)


def native_pixel_area_m2(lat, pixel_deg: float = NATIVE_PIXEL_DEG):
    """Ground area (m2) that one native WSF3D value describes at latitude lat."""
    lat = np.asarray(lat, dtype=np.float64)
    side = DLR_SPHERE_RADIUS_M * np.deg2rad(pixel_deg)
    return side ** 2 * np.cos(np.deg2rad(lat)) * wsf3d_lon_factor(lat)


def scale_raster(in_path: str, out_path: str, factor: float) -> str:
    return _scale_rows(in_path, out_path, lambda lat: np.full(lat.shape, factor))


def convert_bv_to_density(in_path: str, out_path: str,
                          pixel_deg: float = NATIVE_PIXEL_DEG) -> str:
    """1-km mean of m3 per native pixel -> m3 per m2 of settlement-pixel ground area."""
    return _scale_rows(in_path, out_path,
                       lambda lat: 1.0 / native_pixel_area_m2(lat, pixel_deg))


def convert_units(warped: Dict[str, str], out_dir: str) -> Dict[str, str]:
    """1-km means in native units (WARPED_NAMES) -> OUTPUT_NAMES in out_dir."""
    print("\n[STEP] units: BF % -> fraction, BH dm -> m, BV m3/pixel -> m3/m2")
    out = {k: os.path.join(out_dir, name) for k, name in OUTPUT_NAMES.items()}
    scale_raster(warped["BF"], out["BF"], BF_PERCENT_TO_FRACTION)
    scale_raster(warped["BH"], out["BH"], BH_DM_TO_M)
    convert_bv_to_density(warped["BV"], out["BV"])
    return out


def _check_on_template(path: str, template_info: Dict) -> None:
    info = read_raster_info(path)
    gt = template_info["gt"]
    same = ((info["xsize"], info["ysize"]) == (template_info["xsize"], template_info["ysize"])
            and all(abs(a - b) < 1e-12 for a, b in zip(
                (info["origin_x"], info["pixel_size_x"], info["origin_y"], info["pixel_size_y"]),
                (gt[0], gt[1], gt[3], gt[5]))))
    if not same:
        raise ValueError(f"{path} is not on the template grid {template_info['path']}")


def run(inputs: Optional[Dict[str, str]], template_tif: str, out_dir: str,
        from_warped: Optional[str] = None) -> Dict[str, str]:
    """Native WSF3D layers -> 1-km rasters in physical units (OUTPUT_NAMES).

    from_warped: a directory holding WARPED_NAMES (1-km means in native units);
    then only the unit conversion runs.
    """
    sources = ({k: os.path.join(from_warped, name) for k, name in WARPED_NAMES.items()}
               if from_warped else dict(inputs))
    missing = sorted(p for p in sources.values() if not os.path.isfile(p))
    if missing:                       # before anything is created
        raise FileNotFoundError(f"WSF3D inputs not found: {missing}")
    template_info = get_template_info(template_tif)
    if from_warped:
        warped = sources
        for path in warped.values():
            _check_on_template(path, template_info)
        ensure_dir(out_dir)
    else:
        ds = gdal.Open(inputs["BV"], gdal.GA_ReadOnly)
        px = ds.GetGeoTransform()[1]
        ds = None
        if abs(px - NATIVE_PIXEL_DEG) > 1e-12:
            raise ValueError(f"BV pixel {px} deg is not the WSF3D V02 grid {NATIVE_PIXEL_DEG}")
        wdir, tmp_dir = os.path.join(out_dir, "_warped"), os.path.join(out_dir, "_tmp")
        ensure_dir(out_dir)
        ensure_dir(wdir)
        ensure_dir(tmp_dir)
        warped = {
            "BF": process_bf(inputs["BF"], os.path.join(wdir, WARPED_NAMES["BF"]), template_info),
            "BH": process_bh(inputs["BH"], inputs["BF"], os.path.join(wdir, WARPED_NAMES["BH"]),
                             template_info, tmp_dir=tmp_dir),
            "BV": process_bv(inputs["BV"], os.path.join(wdir, WARPED_NAMES["BV"]), template_info),
        }
        if CLEAN_TMP:
            shutil.rmtree(tmp_dir)
        for path in warped.values():
            _check_on_template(path, template_info)
    return convert_units(warped, out_dir)


# =========================================================
# MAIN
# =========================================================
def resolve_inputs(wsf_root: str) -> Dict[str, str]:
    """INPUT_FILES under wsf_root, else the AUTO_PATTERNS match; all three needed."""
    resolved = {k: os.path.join(wsf_root, os.path.basename(v)) for k, v in INPUT_FILES.items()}
    auto = None
    for k in ("BF", "BH", "BV"):
        if not os.path.exists(resolved[k]):
            auto = auto or auto_find_variable_files(wsf_root, AUTO_PATTERNS)
            resolved[k] = auto.get(k)
        if not resolved[k] or not os.path.exists(resolved[k]):
            raise FileNotFoundError(f"WSF3D {k} layer not found under {wsf_root}")
    return resolved


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="WSF3D V02 -> 1-km building fraction (0-1), height (m), "
                    "built-up volume density (m3/m2) on the template grid")
    ap.add_argument("--wsf-root", default=WSF_ROOT, help="folder with WSF3D_V02_*.tif")
    ap.add_argument("--template", default=TEMPLATE_TIF)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                    help="output folder (default: pipeline_config.WSF3D_DIR)")
    ap.add_argument("--from-warped", help="folder with WSF3D_{BF,BH,BV}__toTemplate.tif in "
                    "native units (%%, dm, m3 per native pixel); skip the warps")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    t0 = time.time()
    print("[INFO] TEMPLATE :", args.template)
    print("[INFO] OUT_DIR  :", args.out_dir)

    inputs = None
    if args.from_warped:
        print("[INFO] FROM_WARPED:", args.from_warped)
    else:
        print("[INFO] WSF_ROOT :", args.wsf_root)
        inputs = resolve_inputs(args.wsf_root)          # stops before any folder is made
        for k, v in inputs.items():
            print(f"  {k}: {v}")
        ensure_dir(args.out_dir)
        inspect_rasters_to_csv(args.wsf_root,
                               os.path.join(args.out_dir, "wsf_raster_inventory.csv"))

    outputs = run(inputs, args.template, args.out_dir, from_warped=args.from_warped)

    print("\n[INFO] Final outputs:")
    for k, fp in outputs.items():
        info = read_raster_info(fp)
        print(f"  [{k}] {fp}")
        print(f"      epsg={info.get('epsg')} size=({info.get('xsize')},{info.get('ysize')}) "
              f"pix=({info.get('pixel_size_x')},{info.get('pixel_size_y')}) "
              f"nodata={info.get('nodata_band1')}")
    print(f"\n[ALL DONE] elapsed_sec={time.time()-t0:.1f}")


if __name__ == "__main__":
    main()
