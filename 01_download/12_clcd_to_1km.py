"""
Process China CLCD (land cover classification) 30m → 1km urban land fraction.

Input:  <raw root>/12_Auxdata/12_CLCD/extracted/CLCD_v01_{year}_albert.tif
        (<raw root> = $PROJ_RAW_DATA_ROOT, default: the parent of DATA_ROOT)
Output: <DATA_ROOT>/15_CLCD/CLCD_1km_{year}.tif

CLCD classes: 1=Cropland, 2=Forest, 3=Shrub, 4=Grassland, 5=Water,
              6=Snow/Ice, 7=Barren, 8=Impervious, 9=Wetland
Urban = class 8 (Impervious)

Wall-to-wall land cover: every pixel of mainland China is classified.

Usage:
  python 01_download/12_clcd_to_1km.py --year 2020
  python 01_download/12_clcd_to_1km.py --all-years
"""

import os
import sys
import glob
import argparse
import numpy as np

from urban_land_projections.pipeline_config import DATA_ROOT as _DATA_ROOT

DATA_ROOT = str(_DATA_ROOT)
_RAW_ROOT = os.environ.get("PROJ_RAW_DATA_ROOT") or os.path.dirname(DATA_ROOT)
CLCD_DIR = os.path.join(_RAW_ROOT, "12_Auxdata", "12_CLCD", "extracted")
OUT_DIR = os.path.join(DATA_ROOT, "15_CLCD")
TEMPLATE_TIF = os.path.join(DATA_ROOT, "Ref_WorldCover_1km_2021_2021.tif")

URBAN_CLASS = 8  # Impervious
YEARS = list(range(1985, 2026))


def process_year(year):
    """Warp CLCD national TIF to 1km urban land fraction using gdal_calc + gdalwarp.

    Two-step approach to avoid loading 22B pixels into memory:
      1. gdal_calc: binarize class 8 → 0/1 (uint8, stays on disk)
      2. gdalwarp: reproject + average to 1km template grid
    """
    import subprocess
    import tempfile
    import rasterio

    pattern = os.path.join(CLCD_DIR, f"CLCD_v01_{year}_albert*.tif")
    files = sorted(glob.glob(pattern))
    if not files:
        pattern2 = os.path.join(CLCD_DIR, f"CLCD*{year}*.tif")
        files = sorted(glob.glob(pattern2))
    if not files:
        print(f"  No file for {year}")
        return

    src_path = files[0]
    print(f"\n  Processing CLCD {year}: {os.path.basename(src_path)}")

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"CLCD_1km_{year}.tif")

    # Step 1: Binarize class 8 → 0/1 using gdal_calc (memory-efficient)
    tmp_bin = tempfile.mktemp(suffix="_bin.tif")
    print(f"  Step 1: Binarizing (class {URBAN_CLASS}) via gdal_calc...")
    cmd1 = [
        "gdal_calc.py",
        "-A", src_path,
        f"--outfile={tmp_bin}",
        f"--calc=numpy.where(A=={URBAN_CLASS},1,0)",
        "--type=Byte",
        "--co=COMPRESS=DEFLATE",
        "--co=TILED=YES",
        "--quiet",
    ]
    r1 = subprocess.run(cmd1, capture_output=True, text=True)
    if r1.returncode != 0:
        print(f"  ERROR gdal_calc: {r1.stderr[:200]}")
        return
    print(f"  Binary TIF: {os.path.getsize(tmp_bin)/1e6:.0f} MB")

    # Step 2: Warp to 1km 4326 template with average resampling
    print(f"  Step 2: Warping to 1km via gdalwarp...")
    with rasterio.open(TEMPLATE_TIF) as tmpl:
        te = f"{tmpl.bounds.left} {tmpl.bounds.bottom} {tmpl.bounds.right} {tmpl.bounds.top}"
        ts = f"{tmpl.width} {tmpl.height}"

    cmd2 = [
        "gdalwarp",
        "-t_srs", "EPSG:4326",
        "-te", *te.split(),
        "-ts", *ts.split(),
        "-r", "average",
        "-ot", "Float32",
        "-dstnodata", "-9999",
        "-co", "COMPRESS=DEFLATE",
        "-co", "TILED=YES",
        "-multi", "-wo", "NUM_THREADS=4",
        "-overwrite",
        tmp_bin, out_path,
    ]
    r2 = subprocess.run(cmd2, capture_output=True, text=True)
    if r2.returncode != 0:
        print(f"  ERROR gdalwarp: {r2.stderr[:200]}")
        os.remove(tmp_bin)
        return

    os.remove(tmp_bin)

    # Stats
    with rasterio.open(out_path) as dst:
        result = dst.read(1)
    valid = (result >= 0) & (result <= 1) & (result != -9999)
    n_valid = valid.sum()
    n_urban = (result[valid] > 0.01).sum()
    mean_frac = result[valid & (result > 0)].mean() if (result[valid] > 0).any() else 0
    print(f"  Valid: {n_valid:,}, Urban (>1%): {n_urban:,}, Mean frac: {mean_frac:.4f}")
    print(f"  Saved: {out_path} ({os.path.getsize(out_path)/1e6:.0f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Process China CLCD to 1km")
    parser.add_argument("--year", type=int, default=2020)
    parser.add_argument("--all-years", action="store_true",
                        help="Process all available years")
    parser.add_argument("--years", type=str, default=None,
                        help="Comma-separated years, e.g. 2000,2010,2020")
    args = parser.parse_args()

    if args.all_years:
        years = YEARS
    elif args.years:
        years = [int(y) for y in args.years.split(",")]
    else:
        years = [args.year]

    # Filter to available files
    available = []
    for y in years:
        pattern = os.path.join(CLCD_DIR, f"*{y}*.tif")
        if glob.glob(pattern):
            available.append(y)
    print(f"Available years: {available}")

    if len(available) > 1:
        from concurrent.futures import ProcessPoolExecutor
        n_workers = min(len(available), int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
        print(f"Processing {len(available)} years with {n_workers} workers")
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            list(pool.map(process_year, available))
    else:
        for year in available:
            process_year(year)

    print("\nDone.")


if __name__ == "__main__":
    main()
