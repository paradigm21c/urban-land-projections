#!/usr/bin/env python3
"""
Template grid and cell areas for the 1 km pipeline.

Every 1 km step reads one template grid, ``pipeline_config.TEMPLATE_TIF``
(``Ref_WorldCover_1km_2021_2021.tif``): the grid of the ESA WorldCover 2021
layer that the WorldCover cell of ``01_gee_export_10m`` exports on 1/120 deg (EPSG:4326)
and ``04_merge_satellite_tiles`` merges into ``WorldCover_1km_2021_2021.tif``, which goes to
``01_Current/`` with the other satellite mosaics (RUNBOOK.md, section 2).
This step

1. checks that this product is the project grid (EPSG:4326, 1/120 deg cells,
   43201 x 19201 cells from 180 W, 80 N) and copies it, byte for byte, to
   ``TEMPLATE_TIF``;
2. writes ``00_Grid/PixelArea_km2_WorldCover_1km_4326.tif``, the area of each
   cell in km2 on a sphere of radius 6371008.8 m (float32, no nodata), from
   ``urban_land_projections.pipeline_utils.row_pixel_area_km2``, the same cell areas that
   weight the ADM trajectories in ``02_urban_land_by_country``. ``01_night_lights_annual`` and
   ``02_night_lights_monthly`` read it.

Run it after ``04_merge_satellite_tiles`` and before the other harmonization steps. Each output
is written to a temporary file and renamed only when complete. An existing
output is kept when it matches (the same bytes for the template; float32 cell
areas on the template grid whose first and last columns equal the computed
areas); any other existing output stops the run, and ``--force`` rewrites both.

Usage
-----
  python 01_download/05_template_grid.py
  python 01_download/05_template_grid.py --worldcover PATH \
      --template-out PATH --pixel-area-out PATH [--force]
"""
from __future__ import annotations

import argparse
import filecmp
import os
import shutil
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.windows import Window

from urban_land_projections.pipeline_config import DATA_ROOT, TEMPLATE_TIF
from urban_land_projections.pipeline_utils import row_pixel_area_km2

DEFAULT_WORLDCOVER = Path(DATA_ROOT) / "01_Current" / "WorldCover_1km_2021_2021.tif"
DEFAULT_TEMPLATE = Path(TEMPLATE_TIF)
DEFAULT_PIXEL_AREA = Path(DATA_ROOT) / "00_Grid" / "PixelArea_km2_WorldCover_1km_4326.tif"
EXPECTED_GRID = (43201, 19201, -180.0, 80.0)     # width, height, west, north
GRID_STEP_DEG = 1 / 120
GRID_TOL_DEG = 1e-9
TILE = 512           # GeoTIFF tile size (that of the template)
ROWS_PER_PASS = 512  # rows of cell areas written at a time


def check_grid(path: Path) -> None:
    """Stop unless ``path`` is the project's 1 km grid (``EXPECTED_GRID``)."""
    with rasterio.open(path) as src:
        crs, t, width, height = src.crs, src.transform, src.width, src.height
    if crs is None or crs.to_epsg() != 4326:
        raise ValueError(f"{path}: the template must be a geographic EPSG:4326 grid, got {crs}")
    if (t.b, t.d) != (0, 0) or any(abs(step - GRID_STEP_DEG) > GRID_TOL_DEG
                                   for step in (t.a, -t.e)):
        raise ValueError(f"{path}: expected north-up 1/120 deg cells, "
                         f"got {t.a!r} x {t.e!r} deg")
    exp_width, exp_height, exp_west, exp_north = EXPECTED_GRID
    if ((width, height) != (exp_width, exp_height)
            or abs(t.c - exp_west) > GRID_TOL_DEG or abs(t.f - exp_north) > GRID_TOL_DEG):
        raise ValueError(f"{path}: expected {exp_width} x {exp_height} cells from "
                         f"({exp_west}, {exp_north}), got {width} x {height} from "
                         f"({t.c}, {t.f}); is a tile missing from the 04_merge_satellite_tiles mosaic?")


def _part(path: Path) -> Path:
    """Temporary name next to ``path``; renamed to ``path`` when complete."""
    return path.with_name(f".part_{path.name}")


def _holds_cell_areas(template: Path, out: Path) -> bool:
    """``out`` is float32 on the template grid and its edge columns hold the cell areas."""
    try:
        with rasterio.open(template) as t, rasterio.open(out) as a:
            if ((a.width, a.height, a.transform, a.crs) != (t.width, t.height, t.transform, t.crs)
                    or a.count != 1 or a.dtypes[0] != "float32" or a.nodata is not None):
                return False
            rows = row_pixel_area_km2(t.transform, t.height).astype(np.float32)
            return all(np.array_equal(a.read(1, window=Window(col, 0, 1, a.height))[:, 0], rows)
                       for col in (0, a.width - 1))
    except RasterioIOError as exc:
        raise SystemExit(f"{out} cannot be read ({exc}); move it aside or pass --force") from exc


def copy_template(src: Path, dst: Path, force: bool) -> str:
    """Copy the merged WorldCover product to the template path."""
    if dst.exists() and not force:
        if filecmp.cmp(src, dst, shallow=False):
            return f"[KEEP] {dst} (same bytes as {src})"
        raise SystemExit(f"{dst} exists and differs from {src}; "
                         "move it aside or pass --force")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = _part(dst)
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return f"[COPY] {src} -> {dst}"


def write_pixel_area(template: Path, out: Path, force: bool) -> str:
    """Write the cell area (km2) of every template cell."""
    if out.exists() and not force:
        if _holds_cell_areas(template, out):
            return f"[KEEP] {out} (the cell areas of {template})"
        raise SystemExit(f"{out} does not hold the cell areas of {template}; "
                         "move it aside or pass --force")
    with rasterio.open(template) as src:
        rows = row_pixel_area_km2(src.transform, src.height)
        profile = src.profile.copy()
    profile.update(driver="GTiff", dtype="float32", count=1, nodata=None,
                   compress="deflate", predictor=3, tiled=True,
                   blockxsize=TILE, blockysize=TILE, bigtiff="IF_SAFER")
    width, height = profile["width"], profile["height"]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = _part(out)
    try:
        with rasterio.open(tmp, "w", **profile) as dst:
            dst.set_band_description(1, "pixel_area_km2")
            for r0 in range(0, height, ROWS_PER_PASS):
                r1 = min(height, r0 + ROWS_PER_PASS)
                block = np.broadcast_to(rows[r0:r1, None], (r1 - r0, width))
                dst.write(block.astype(np.float32), 1, window=Window(0, r0, width, r1 - r0))
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return f"[SAVED] {out}"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Template grid and cell areas (1 km).")
    ap.add_argument("--worldcover", type=Path, default=DEFAULT_WORLDCOVER,
                    help="merged WorldCover 2021 1 km product (01_gee_export_10m + 04_merge_satellite_tiles)")
    ap.add_argument("--template-out", type=Path, default=DEFAULT_TEMPLATE,
                    help="template grid (pipeline_config.TEMPLATE_TIF)")
    ap.add_argument("--pixel-area-out", type=Path, default=DEFAULT_PIXEL_AREA,
                    help="cell-area raster read by 01_night_lights_annual and 02_night_lights_monthly")
    ap.add_argument("--force", action="store_true",
                    help="rewrite both outputs (default: keep matching ones, stop on others)")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if not args.worldcover.is_file():
        raise SystemExit(f"{args.worldcover} not found: run the WorldCover cell of 01_gee_export_10m "
                         "and 04_merge_satellite_tiles, then move the mosaics from "
                         "$PROJ_RAW_DATA_ROOT/06_Data4Analysis/ to 01_Current/ (RUNBOOK.md)")
    check_grid(args.worldcover)
    print(copy_template(args.worldcover, args.template_out, args.force))
    print(write_pixel_area(args.template_out, args.pixel_area_out, args.force))


if __name__ == "__main__":
    main()
