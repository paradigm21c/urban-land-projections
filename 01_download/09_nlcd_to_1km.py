"""
09_nlcd_to_1km — Reproject NLCD Annual Land Cover (30m Albers) to the project
1/120° EPSG:4326 reference grid as urban land fraction (int16, 0–10000).

Input:  <raw root>/12_Auxdata/08_NLCD/Annual_NLCD_LndCov_{YEAR}_CU_C1V1.tif
        (<raw root> = $PROJ_RAW_DATA_ROOT, default: the parent of DATA_ROOT;
        env NLCD_DIR overrides the folder)
        - Byte, Albers Equal Area, 30m, 160000×105000
        - Classes 22-24 = developed (Low/Med/High intensity)

Output: <DATA_ROOT>/01_Current/NLCD_1km_1999_2024.tif (env OUT_FILE overrides)
        - Int16, EPSG:4326, 1/120° (~1km), 43201×19201
        - 26 bands (one per year 1999-2024)
        - 0-10000 = urban land fraction × 10000; nodata = -1 (outside CONUS)

Processing:
  1. Reclassify NLCD: classes 22-24 → 100 (urban), else → 0 (uint8 temp)
  2. WarpedVRT with Resampling.average → uint8 0-100 (urban %)
  3. Multiply by 100 → int16 0-10000; alpha=0 → nodata -1
"""
from __future__ import annotations

import os
import sys
import time
import tempfile
import shutil
import numpy as np
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling
from rasterio.transform import Affine
from rasterio.windows import Window
from datetime import timedelta
from pathlib import Path

# ── Configuration ────────────────────────────────────────────────────
from urban_land_projections.pipeline_config import DATA_ROOT

_RAW_ROOT = Path(os.environ.get("PROJ_RAW_DATA_ROOT") or Path(DATA_ROOT).parent)
NLCD_DIR = Path(os.environ.get("NLCD_DIR") or _RAW_ROOT / "12_Auxdata" / "08_NLCD")
OUT_FILE = Path(os.environ.get("OUT_FILE")
                or Path(DATA_ROOT) / "01_Current" / "NLCD_1km_1999_2024.tif")

YEARS = list(range(1999, 2025))   # 26 years

# Urban classes: Low (22), Medium (23), High (24) intensity developed
# Excludes class 21 (Developed Open Space <20% impervious)
URBAN_CLASSES = {22, 23, 24}

# Output grid (must match project template)
EXTENT = (-180.0, -80.0, 180.0, 80.0)  # xmin, ymin, xmax, ymax
RES = 0.008333333333333333              # 1/120°
OUT_NODATA = -1
OUT_DTYPE = "int16"

# Processing
BLOCK = 512
STRIP_ROWS = 2000     # rows per strip when reclassifying (memory control)
TMP_DIR = os.environ.get("TMPDIR", tempfile.gettempdir())

COMPRESS = "DEFLATE"
ZLEVEL = 6


# ── Grid helpers ─────────────────────────────────────────────────────

def fixed_grid():
    xmin, ymin, xmax, ymax = EXTENT
    width = int(round((xmax - xmin) / RES))
    height = int(round((ymax - ymin) / RES))
    transform = Affine(RES, 0, xmin, 0, -RES, ymax)
    return transform, width, height


def iter_windows(width, height, block):
    for row in range(0, height, block):
        h = min(block, height - row)
        for col in range(0, width, block):
            w = min(block, width - col)
            yield Window(col, row, w, h)


def total_blocks(width, height, block):
    import math
    return math.ceil(height / block) * math.ceil(width / block)


# ── Per-year processing ──────────────────────────────────────────────

def reclassify_to_binary(nlcd_path: str, tmp_path: str):
    """
    Create a binary uint8 raster: urban (22-24) → 100, else → 0.

    Processes in strips to stay memory-bounded.
    NLCD nodata (typically 0 for unclassified ocean/border) is mapped to
    a separate nodata value (255) so it's excluded from WarpedVRT averaging.
    """
    with rasterio.open(nlcd_path) as src:
        profile = src.profile.copy()
        profile.update(
            dtype="uint8",
            count=1,
            nodata=255,
            compress=COMPRESS,
            zlevel=ZLEVEL,
            tiled=True,
            blockxsize=BLOCK,
            blockysize=BLOCK,
        )

        with rasterio.open(tmp_path, "w", **profile) as dst:
            for row in range(0, src.height, STRIP_ROWS):
                h = min(STRIP_ROWS, src.height - row)
                win = Window(0, row, src.width, h)
                data = src.read(1, window=win)

                # Reclassify: urban classes → 100, else → 0
                out = np.zeros_like(data, dtype=np.uint8)
                for cls in URBAN_CLASSES:
                    out[data == cls] = 100

                # Mark NLCD nodata / unclassified (class 0, 127, 255) as nodata
                nodata_mask = (data == 0) | (data == 127) | (data == 255)
                if src.nodata is not None:
                    nodata_mask |= (data == int(src.nodata))
                out[nodata_mask] = 255

                dst.write(out, 1, window=win)


def process_year(year: int, band_idx: int, dst_transform, dst_w, dst_h,
                 out_path: str):
    """
    Process one NLCD year: reclassify → warp → extract urban land fraction.

    Returns (band_idx, data_2d_int16) for writing to the multi-band output.
    """
    nlcd_name = f"Annual_NLCD_LndCov_{year}_CU_C1V1.tif"
    nlcd_path = str(NLCD_DIR / nlcd_name)

    if not os.path.isfile(nlcd_path):
        print(f"  [WARN] {nlcd_name} not found — skipping", flush=True)
        return band_idx, None

    t0 = time.time()
    print(f"  [{year}] Reclassifying ...", flush=True)

    # Step 1: Create temporary binary raster
    tmp_path = os.path.join(TMP_DIR, f"nlcd_binary_{year}_{os.getpid()}.tif")
    try:
        reclassify_to_binary(nlcd_path, tmp_path)

        # Step 2: WarpedVRT with average resampling → 1km grid
        print(f"  [{year}] Warping to 1km ...", flush=True)
        result = np.full((dst_h, dst_w), OUT_NODATA, dtype=np.int16)

        with rasterio.open(tmp_path) as src:
            with WarpedVRT(
                src,
                crs="EPSG:4326",
                transform=dst_transform,
                width=dst_w,
                height=dst_h,
                resampling=Resampling.average,
                src_nodata=255,
                nodata=255,
                add_alpha=True,
            ) as vrt:
                alpha_band = vrt.count  # last band = alpha
                n_blocks = total_blocks(dst_w, dst_h, BLOCK)
                done = 0

                for win in iter_windows(dst_w, dst_h, BLOCK):
                    data = vrt.read(1, window=win).astype(np.float32)
                    alpha = vrt.read(alpha_band, window=win)

                    # alpha > 0 means source data exists
                    valid = alpha > 0
                    block_out = np.full(data.shape, OUT_NODATA, dtype=np.int16)

                    if valid.any():
                        # data is uint8 0-100 (% urban) → multiply by 100 → 0-10000
                        block_out[valid] = np.clip(
                            (data[valid] * 100).astype(np.int16),
                            0, 10000,
                        )

                    r, c = int(win.row_off), int(win.col_off)
                    h, w = block_out.shape
                    result[r:r+h, c:c+w] = block_out

                    done += 1
                    if done % 500 == 0 or done == n_blocks:
                        elapsed = time.time() - t0
                        print(f"  [{year}] {done}/{n_blocks} blocks "
                              f"({elapsed:.0f}s)", flush=True)

    finally:
        # Clean up temp file
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    elapsed = time.time() - t0
    n_valid = np.sum(result > OUT_NODATA)
    frac_urban = result[result > 0].mean() / 10000 if (result > 0).any() else 0
    print(f"  [{year}] Done in {timedelta(seconds=int(elapsed))} — "
          f"{n_valid:,} valid pixels, mean urban land fraction {frac_urban:.3f}",
          flush=True)

    return band_idx, result


# ── Main ─────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("NLCD Annual Land Cover → 1km urban land fraction")
    print(f"  Input:   {NLCD_DIR}")
    print(f"  Output:  {OUT_FILE}")
    print(f"  Years:   {YEARS[0]}-{YEARS[-1]} ({len(YEARS)} bands)")
    print(f"  Urban:   classes {sorted(URBAN_CLASSES)}")
    print("=" * 60)

    dst_transform, dst_w, dst_h = fixed_grid()
    print(f"Output grid: {dst_w} x {dst_h} @ {RES}°")

    # Verify at least some input files exist
    available = [y for y in YEARS
                 if (NLCD_DIR / f"Annual_NLCD_LndCov_{y}_CU_C1V1.tif").is_file()]
    if not available:
        print("[FATAL] No NLCD files found in", NLCD_DIR)
        sys.exit(1)
    print(f"Found {len(available)}/{len(YEARS)} NLCD files")

    # Create output directory
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Create output multi-band TIF
    profile = dict(
        driver="GTiff",
        dtype=OUT_DTYPE,
        width=dst_w,
        height=dst_h,
        count=len(YEARS),
        crs="EPSG:4326",
        transform=dst_transform,
        nodata=OUT_NODATA,
        compress=COMPRESS,
        zlevel=ZLEVEL,
        tiled=True,
        blockxsize=BLOCK,
        blockysize=BLOCK,
        bigtiff="YES",
    )

    t_start = time.time()

    with rasterio.open(str(OUT_FILE), "w", **profile) as dst:
        # Set band descriptions
        for i, year in enumerate(YEARS, start=1):
            dst.set_band_description(i, str(year))

        # Process years sequentially (each year uses full I/O bandwidth)
        # Parallel within-year is not beneficial (I/O bound)
        for band_idx, year in enumerate(YEARS, start=1):
            print(f"\n--- Year {year} (band {band_idx}/{len(YEARS)}) ---")
            _, result = process_year(
                year, band_idx, dst_transform, dst_w, dst_h, str(OUT_FILE)
            )
            if result is not None:
                dst.write(result, band_idx)
            else:
                # Fill missing year with nodata
                nodata_block = np.full((dst_h, dst_w), OUT_NODATA, dtype=np.int16)
                dst.write(nodata_block, band_idx)

        # Add metadata
        dst.update_tags(
            product="NLCD",
            source="MRLC Annual NLCD Land Cover 1999-2024",
            urban_classes="22,23,24 (Low/Med/High intensity developed)",
            value_domain="0-10000 (urban land fraction x 10000); -1 = nodata",
            created_by="09_nlcd_to_1km.py",
        )

    elapsed = time.time() - t_start
    size_gb = OUT_FILE.stat().st_size / (1024**3)
    print(f"\n{'=' * 60}")
    print(f"[OK] {OUT_FILE}")
    print(f"     {len(YEARS)} bands, {size_gb:.1f} GB, "
          f"{timedelta(seconds=int(elapsed))}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
