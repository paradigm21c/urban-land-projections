#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VIIRS Black Marble VNP46A3 (monthly) H5 tiles -> 1 km rasters on the template grid.

Input: the H5 tiles that ``13_viirs_download.py`` fetches, one folder per
year and month, ``<h5-root>/<year>/<doy>/*.h5`` (doy = the first day of the
month: 001, 032, ...; default ``$PROJ_RAW_DATA_ROOT/12_NTL/VNP46A3``; the raw
root defaults to the parent of ``DATA_ROOT``).

For each month, the ``AllAngle_Composite_Snow_Free`` field of every tile is
written as a GeoTIFF (EPSG:4326, the 10 deg tile bounds, the HDF fill value
-999.9 as nodata) under ``<h5-root>/_TIFF_tiles__AllAngle_Snow_Free/``. The
tiles are then mosaicked and averaged onto the template grid
(``pipeline_config.TEMPLATE_TIF``; the mean of the valid subpixels, nodata
-9999) as ``VNP46A3_<YYYYMMDD>__AllAngle_Composite_Snow_Free__toTemplate_average.tif``
(the month's start date) in ``pipeline_config.NTL_MONTHLY_DIR``, the folder
``02_night_lights_monthly`` reads.

Existing 1 km rasters are kept unless ``--force``. A tile that cannot be read
stops the run with a non-zero exit, and its month is not written.

Usage
-----
  python 01_download/15_viirs_monthly_to_1km.py [--h5-root DIR] [--out-dir DIR]
      [--tile-dir DIR] [--template TIF] [--years 2017 ...] [--periods 001 032 ...]
      [--workers N] [--force]
"""

import argparse
import glob
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
from osgeo import gdal

from urban_land_projections.pipeline_config import DATA_ROOT, NTL_MONTHLY_DIR, TEMPLATE_TIF

gdal.UseExceptions()

# =========================
# SETTINGS
# =========================
ANGLE_MODE = "AllAngle"      # "AllAngle" or "NearNadir"; the stage 04 inputs (pipeline_config
                             # NTL_ANNUAL_DIR / NTL_MONTHLY_DIR) are AllAngle_Snow_Free
SNOW_MODE  = "Snow_Free"     # "Snow_Free" or "Snow_Covered"
TARGET_FIELD = f"{ANGLE_MODE}_Composite_{SNOW_MODE}"

EXPORT_AUX = False
AUX_FIELDS = [
    f"{TARGET_FIELD}_Num",
    f"{TARGET_FIELD}_Quality",
    f"{TARGET_FIELD}_Std",
]

RESAMPLE_ALG_MAIN = "average"
RESAMPLE_ALG_AUX  = "near"

# HDF _FillValue of the radiance composite / Std fields, and the output nodata
RADIANCE_FILL_VALUE = -999.9
OUT_NODATA_FLOAT = -9999.0

# parallel workers (default; --workers overrides)
_SLURM_CPUS = int(os.environ.get("SLURM_CPUS_PER_TASK", 0))
N_WORKERS = _SLURM_CPUS or os.cpu_count() or 25

# output folders are named per mode
TAG = f"{ANGLE_MODE}_{SNOW_MODE}"


# VIIRS grid path inside H5
GRID_NAME = "VIIRS_Grid_DNB_2d"
DATA_FIELDS_PREFIX = f"//HDFEOS/GRIDS/{GRID_NAME}/Data_Fields/"

H5_GLOB_PATTERN = "*.h5"


# =========================
# TEMPLATE GRID HELPERS
# =========================
def read_template_grid(template_tif):
    ds = gdal.Open(template_tif, gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Cannot open template: {template_tif}")

    gt = ds.GetGeoTransform()
    proj = ds.GetProjection()
    xres = gt[1]
    yres = abs(gt[5])
    xmin = gt[0]
    ymax = gt[3]
    xmax = xmin + xres * ds.RasterXSize
    ymin = ymax - yres * ds.RasterYSize
    ds = None
    # an empty template projection falls back to EPSG:4326
    return xmin, ymin, xmax, ymax, xres, yres, proj or "EPSG:4326"




# =========================
# TIME LABEL HELPERS (MONTHLY)
# =========================
def doy_to_datestr(year: int, doy_str: str, fmt="%Y%m%d") -> str:
    """
    DOY(001..366) -> YYYYMMDD (start date)
    """
    doy = int(doy_str)
    d = datetime(year, 1, 1) + timedelta(days=doy - 1)
    return d.strftime(fmt)


def list_period_dirs(year_dir: str):
    """
    Return sorted list of 3-digit DOY subdirectories inside year_dir.
    """
    names = []
    for p in os.listdir(year_dir):
        if re.fullmatch(r"\d{3}", p) and os.path.isdir(os.path.join(year_dir, p)):
            names.append(p)
    return sorted(names)


# =========================
# FIELD / TILE HELPERS
# =========================
def _pick_subdataset_by_field(hdf_ds, field_name: str) -> str:
    subs = hdf_ds.GetSubDatasets()
    if not subs:
        raise RuntimeError("No subdatasets found (GDAL HDFEOS driver issue?).")

    key = DATA_FIELDS_PREFIX + field_name
    for sds_path, _ in subs:
        if key in sds_path:
            return sds_path

    # more informative error: show a few candidate names
    sample = "\n".join([s[0] for s in subs[:10]])
    raise RuntimeError(
        f"Field not found: {field_name}\nExpected substring: {key}\n"
        f"First subdatasets:\n{sample}"
    )


def _tile_bounds_from_metadata_or_filename(rlayer, h5_path):
    md = rlayer.GetMetadata_Dict() or {}
    if "HorizontalTileNumber" in md and "VerticalTileNumber" in md:
        h = int(md["HorizontalTileNumber"])
        v = int(md["VerticalTileNumber"])
    else:
        m = re.search(r"\.h(\d{2})v(\d{2})\.", os.path.basename(h5_path))
        if not m:
            raise RuntimeError("Cannot determine tile h/v from metadata or filename.")
        h = int(m.group(1))
        v = int(m.group(2))

    west  = (10 * h) - 180
    north = 90 - (10 * v)
    east  = west + 10
    south = north - 10
    return west, north, east, south


def _dtype_nodata_for_field(field_name: str):
    """
    (dtype, source nodata, output nodata) per field.

    The source nodata is the field's HDF _FillValue: -999.9 for the radiance
    composite and its Std (VNP46A3/A4 collection 2). Declaring it on the tile
    GeoTIFFs and using it as the warp's srcNodata makes the 'average' warp mean
    the valid subpixels only (a fill subpixel is never averaged in as -999.9).
    The 1-km outputs keep -9999 as their nodata.
    """
    if field_name.endswith("_Quality"):
        return gdal.GDT_Byte, 255, 255
    if field_name.endswith("_Num"):
        return gdal.GDT_UInt16, 65535, 65535
    # main composite / Std
    return gdal.GDT_Float32, RADIANCE_FILL_VALUE, OUT_NODATA_FLOAT


def _gdal_ot_name(gdt):
    return {
        gdal.GDT_Byte: "Byte",
        gdal.GDT_UInt16: "UInt16",
        gdal.GDT_Int16: "Int16",
        gdal.GDT_UInt32: "UInt32",
        gdal.GDT_Int32: "Int32",
        gdal.GDT_Float32: "Float32",
        gdal.GDT_Float64: "Float64",
    }[gdt]


def _translate_cmd(bounds, ot: str, nodata) -> str:
    """gdal_translate options for one tile: assign EPSG:4326, the 10 deg tile
    bounds (west, north, east, south) and the field's fill value as nodata."""
    west, north, east, south = bounds
    return (
        f"-of GTiff -ot {ot} "
        f"-a_srs EPSG:4326 "
        f"-a_ullr {west} {north} {east} {south} "
        f"-a_nodata {nodata} "
        f"-co TILED=YES -co COMPRESS=DEFLATE -co BIGTIFF=IF_SAFER"
    )


def output_name(date_label: str, field: str, resample_alg: str) -> str:
    """File name of one month's 1 km raster (the pattern 02_night_lights_monthly globs)."""
    return f"VNP46A3_{date_label}__{field}__toTemplate_{resample_alg}.tif"


def _part(path: str) -> str:
    """Temporary name next to ``path`` (renamed to ``path`` when complete)."""
    return os.path.join(os.path.dirname(path), ".part_" + os.path.basename(path))


# =========================
# PARALLEL WORKER
# =========================
def translate_to_geotiff_field_worker(h5_path: str, out_tif: str, field_name: str) -> str:
    """
    Extract one field from one H5 tile -> GeoTIFF with EPSG:4326 + 10° bounds.
    Uses -a_srs and -a_ullr to assign the georeference.
    """
    gdal.UseExceptions()

    if os.path.exists(out_tif) and os.path.getsize(out_tif) > 0:
        return f"SKIP exists: {out_tif}"

    hdf = gdal.Open(h5_path, gdal.GA_ReadOnly)
    if hdf is None:
        raise RuntimeError(f"Failed to open H5: {h5_path}")

    sds_path = _pick_subdataset_by_field(hdf, field_name)
    rlayer = gdal.Open(sds_path, gdal.GA_ReadOnly)
    if rlayer is None:
        raise RuntimeError(f"Failed to open SDS: {sds_path}")

    west, north, east, south = _tile_bounds_from_metadata_or_filename(rlayer, h5_path)
    out_type, src_nodata, _ = _dtype_nodata_for_field(field_name)
    ot = _gdal_ot_name(out_type)

    os.makedirs(os.path.dirname(out_tif), exist_ok=True)
    tmp_tif = _part(out_tif)     # renamed to out_tif only when complete

    cmd = _translate_cmd((west, north, east, south), ot, src_nodata)
    opts = gdal.TranslateOptions(gdal.ParseCommandLine(cmd))
    try:
        ds_out = gdal.Translate(tmp_tif, rlayer, options=opts)
        if ds_out is None:
            raise RuntimeError(f"gdal.Translate returned None for: {out_tif}")
        ds_out.FlushCache()
        ds_out = None

        # minimal sanity check
        chk = gdal.Open(tmp_tif, gdal.GA_ReadOnly)
        if chk is None:
            raise RuntimeError(f"Cannot reopen written tif: {out_tif}")
        gt = chk.GetGeoTransform()
        chk = None
        if gt == (0.0, 1.0, 0.0, 0.0, 0.0, 1.0):
            raise RuntimeError(f"Bad geotransform (default) produced: {out_tif}")
        os.replace(tmp_tif, out_tif)
    finally:
        if os.path.exists(tmp_tif):
            os.remove(tmp_tif)

    return f"OK: {out_tif}"


def parallel_extract_tiles(h5_list, out_dir, field_name, workers: int = N_WORKERS):
    """One field, many tiles in parallel; returns (tile files, failures)."""
    futures = []
    out_tifs = []
    errors = 0

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for h5 in h5_list:
            base = os.path.basename(h5).replace(".h5", "")
            out_tif = os.path.join(out_dir, f"{base}__{field_name}.tif")
            out_tifs.append(out_tif)
            futures.append(ex.submit(translate_to_geotiff_field_worker, h5, out_tif, field_name))

        for fut in as_completed(futures):
            try:
                _ = fut.result()
            except Exception as e:
                errors += 1
                print(f"[WARN] tile extract failed: {e}")

    ok = [p for p in out_tifs if os.path.exists(p) and os.path.getsize(p) > 0]
    print(f"[INFO] field={field_name} | tiles_ok={len(ok)}/{len(out_tifs)} | tiles_failed={errors}")
    return ok, errors


# =========================
# MOSAIC + REGRID
# =========================
def _in_source_precision(value, src_file):
    """GDAL matches a Float32 nodata only in float32 precision: -999.9 given as
    a double misses the stored -999.9000244 fill pixels."""
    ds = gdal.Open(src_file, gdal.GA_ReadOnly)
    dtype = ds.GetRasterBand(1).DataType
    ds = None
    return float(np.float32(value)) if dtype == gdal.GDT_Float32 else value


def warp_sources_to_template(src_files, out_raster, resample_alg, out_type,
                             src_nodata, dst_nodata, grid):
    if not src_files:
        raise RuntimeError("warp_sources_to_template called with empty src_files")

    src_files = [f for f in src_files if os.path.exists(f) and os.path.getsize(f) > 0]
    if not src_files:
        raise RuntimeError("No valid source files (all missing or empty).")

    os.makedirs(os.path.dirname(out_raster), exist_ok=True)

    t_xmin, t_ymin, t_xmax, t_ymax, t_xres, t_yres, t_proj = grid
    src_nodata = _in_source_precision(src_nodata, src_files[0])
    warp_opts = gdal.WarpOptions(
        dstSRS=t_proj,
        xRes=t_xres, yRes=t_yres,
        outputBounds=(t_xmin, t_ymin, t_xmax, t_ymax),
        targetAlignedPixels=True,         # -tap
        resampleAlg=resample_alg,
        outputType=out_type,
        srcNodata=src_nodata,
        dstNodata=dst_nodata,
        multithread=True,
        warpOptions=["NUM_THREADS=ALL_CPUS"],
        creationOptions=["TILED=YES", "COMPRESS=DEFLATE", "BIGTIFF=YES"],
    )

    ds = gdal.Warp(out_raster, src_files, options=warp_opts)
    if ds is None:
        raise RuntimeError(f"gdal.Warp returned None for: {out_raster}")
    ds.FlushCache()
    ds = None

    if not os.path.exists(out_raster) or os.path.getsize(out_raster) == 0:
        raise RuntimeError(f"Warp output missing/empty: {out_raster}")

    return out_raster


def _warp_atomic(src_files, out_raster, resample_alg, out_type, src_nodata, dst_nodata, grid):
    """warp_sources_to_template into a temporary file, renamed to out_raster when complete."""
    tmp = _part(out_raster)
    try:
        warp_sources_to_template(src_files, tmp, resample_alg, out_type,
                                 src_nodata, dst_nodata, grid)
        os.replace(tmp, out_raster)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return out_raster


# =========================
# MAIN
# =========================
def _raw_root() -> Path:
    return Path(os.environ.get("PROJ_RAW_DATA_ROOT") or Path(DATA_ROOT).parent)


def _doy(value: str) -> str:
    """A DOY folder name (001..366), zero-padded."""
    if not value.isdigit():
        raise argparse.ArgumentTypeError(f"not a day-of-year folder: {value!r}")
    return value.zfill(3)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="VNP46A3 H5 tiles -> 1 km rasters.")
    ap.add_argument("--h5-root", type=Path, default=_raw_root() / "12_NTL" / "VNP46A3",
                    help="folder with <year>/<doy>/*.h5 (13_viirs_download downloads)")
    ap.add_argument("--tile-dir", type=Path, default=None,
                    help=f"tile GeoTIFFs (default: <h5-root>/_TIFF_tiles__{TAG})")
    ap.add_argument("--out-dir", type=Path,
                    default=Path(NTL_MONTHLY_DIR).parent / f"{TAG}_1km_monthly",
                    help="1 km rasters (default: pipeline_config.NTL_MONTHLY_DIR)")
    ap.add_argument("--template", type=Path, default=Path(TEMPLATE_TIF))
    ap.add_argument("--years", nargs="+", default=None, help="only these years")
    ap.add_argument("--periods", nargs="+", type=_doy, default=None,
                    help="only these DOY folders, e.g. 001 032")
    ap.add_argument("--workers", type=int, default=N_WORKERS)
    ap.add_argument("--force", action="store_true",
                    help="rebuild months whose 1 km raster exists (default: keep them)")
    return ap.parse_args(argv)


def _years(h5_root: Path, only: Optional[List[str]]) -> List[str]:
    """The <year> folders under h5_root; every year in ``only`` must have one."""
    years = sorted(d for d in os.listdir(h5_root)
                   if d.isdigit() and len(d) == 4 and os.path.isdir(os.path.join(h5_root, d)))
    if only is None:
        return years
    missing = sorted(set(only) - set(years))
    if missing:
        raise SystemExit(f"{h5_root}: no year folder for --years {' '.join(missing)}")
    return [y for y in years if y in set(only)]


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    gdal.UseExceptions()
    if not args.h5_root.is_dir():
        raise SystemExit(f"{args.h5_root}: no such folder; download the H5 tiles with "
                         "13_viirs_download.py first (RUNBOOK.md)")
    years = _years(args.h5_root, args.years)
    if not years:
        raise SystemExit(f"{args.h5_root}: no <year> folders of H5 tiles")
    if not args.template.is_file():
        raise SystemExit(f"{args.template} not found: run 05_template_grid.py first "
                         "(RUNBOOK.md)")
    tile_root = args.tile_dir or args.h5_root / f"_TIFF_tiles__{TAG}"
    os.makedirs(tile_root, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    grid = read_template_grid(str(args.template))
    t_xmin, t_ymin, t_xmax, t_ymax, t_xres, t_yres, _ = grid

    print("[INFO] years      :", years)
    print("[INFO] mode       :", TAG)
    print("[INFO] main field :", TARGET_FIELD)
    print("[INFO] workers    :", args.workers)
    print("[INFO] template   :", args.template)
    print("[INFO] template grid:",
          f"bounds=({t_xmin},{t_ymin},{t_xmax},{t_ymax})",
          f"res=({t_xres},{t_yres})")

    t0_all = time.time()
    failed, built, kept = [], 0, 0

    for year_str in years:
        year = int(year_str)
        year_dir = os.path.join(args.h5_root, year_str)

        periods = list_period_dirs(year_dir)  # e.g., ["001","032","060",...]
        if args.periods is not None:
            periods = [p for p in periods if p in set(args.periods)]

        if not periods:
            which = " matching --periods" if args.periods is not None else ""
            print(f"[SKIP] {year_str}: no 3-digit period folders{which} under {year_dir}")
            continue

        print(f"\n[INFO] ===== YEAR {year_str} | n_periods={len(periods)} =====")

        for doy_str in periods:
            in_dir = os.path.join(year_dir, doy_str)
            h5s = sorted(glob.glob(os.path.join(in_dir, H5_GLOB_PATTERN)))

            if not h5s:
                print(f"[SKIP] {year_str}/{doy_str}: no h5 under {in_dir}")
                continue

            # label: YYYYMMDD (period start date)
            date_label = doy_to_datestr(year, doy_str, fmt="%Y%m%d")  # e.g., 20180201

            out_main = os.path.join(args.out_dir,
                                    output_name(date_label, TARGET_FIELD, RESAMPLE_ALG_MAIN))
            if os.path.exists(out_main) and not args.force:
                print(f"[KEEP] {out_main} (exists; --force rebuilds it)")
                kept += 1
                continue

            print(f"\n[INFO] -- PERIOD {year_str}/{doy_str} -> {date_label} | n_h5={len(h5s)}")

            # 1) Extract tiles (parallel)
            tile_dir = os.path.join(tile_root, year_str, doy_str)
            os.makedirs(tile_dir, exist_ok=True)

            print("[INFO] extracting MAIN tiles ...")
            main_tile_tifs, n_failed = parallel_extract_tiles(h5s, tile_dir, TARGET_FIELD,
                                                              args.workers)
            if n_failed:
                print(f"[FAIL] {year_str}/{doy_str}: {n_failed} of {len(h5s)} tiles failed; "
                      "not warped")
                failed.append(f"{year_str}/{doy_str} ({n_failed} of {len(h5s)} tiles)")
                continue
            if len(main_tile_tifs) == 0:
                print(f"[SKIP] {year_str}/{doy_str}: no MAIN tile tifs produced")
                continue

            # 2) Mosaic + regrid to template
            out_type_main, src_nd_main, dst_nd_main = _dtype_nodata_for_field(TARGET_FIELD)

            print(f"[INFO] warping MAIN to template ... ({RESAMPLE_ALG_MAIN})")
            _warp_atomic(main_tile_tifs, out_main, RESAMPLE_ALG_MAIN, out_type_main,
                         src_nd_main, dst_nd_main, grid)
            print("[DONE] MAIN:", out_main)
            built += 1

            # Optional AUX
            if EXPORT_AUX:
                for aux_field in AUX_FIELDS:
                    print(f"[INFO] extracting AUX={aux_field} tiles ...")
                    aux_tile_tifs, aux_failed = parallel_extract_tiles(h5s, tile_dir, aux_field,
                                                                       args.workers)
                    if aux_failed or len(aux_tile_tifs) == 0:
                        print(f"[WARN] {year_str}/{doy_str}: AUX {aux_field}: {aux_failed} "
                              f"tiles failed, {len(aux_tile_tifs)} produced -> skip")
                        continue

                    out_type_aux, src_nd_aux, dst_nd_aux = _dtype_nodata_for_field(aux_field)
                    out_aux = os.path.join(args.out_dir,
                                           output_name(date_label, aux_field, RESAMPLE_ALG_AUX))

                    print(f"[INFO] warping AUX={aux_field} ... ({RESAMPLE_ALG_AUX})")
                    _warp_atomic(aux_tile_tifs, out_aux, RESAMPLE_ALG_AUX, out_type_aux,
                                 src_nd_aux, dst_nd_aux, grid)
                    print("[DONE] AUX :", out_aux)

    if failed:
        raise SystemExit("tile extraction failed for " + ", ".join(failed)
                         + "; download those H5 files again and rerun")
    if built + kept == 0:
        which = " matching --periods" if args.periods is not None else ""
        raise SystemExit(f"nothing built from {args.h5_root}: no <year>/<doy>/*.h5 "
                         f"tiles{which} (13_viirs_download downloads one year per call into <year>/)")
    print(f"\n[ALL DONE] {built} built, {kept} kept, total_sec={time.time()-t0_all:.1f}")


if __name__ == "__main__":
    main()
