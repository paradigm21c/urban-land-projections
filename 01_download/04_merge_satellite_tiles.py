"""
Merge the per-tile Earth Engine exports into one 1 km GeoTIFF per satellite product.

Reads $PROJ_RAW_DATA_ROOT/06_GEE_export/UrbanFrac_Fixed/<product folder>/*.tif (the Drive
folders of the 01_gee_export notebooks), mosaics each folder with gdalbuildvrt and writes
<PRODUCT>_1km_<first year>_<last year>.tif to $PROJ_RAW_DATA_ROOT/06_Data4Analysis/ (float
inputs are scaled to integer 0-10000 = fraction x 10000; integer inputs are copied as they
are). Move the satellite mosaics to $PROJ_DATA_ROOT/01_Current/ afterwards
(01_download/RUNBOOK.md, section 2). A folder with duplicate tiles or tiles of different
layout is reported as FAILED and not merged; the run then exits with status 1.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import rasterio

from urban_land_projections.pipeline_config import DATA_ROOT

# Raw-data root: $PROJ_RAW_DATA_ROOT, else the parent of DATA_ROOT
# (01_download/RUNBOOK.md, section 0).
_DATA = Path(os.environ.get("PROJ_RAW_DATA_ROOT") or Path(DATA_ROOT).parent)
ROOT = _DATA / "06_GEE_export" / "UrbanFrac_Fixed"
OUT  = _DATA / "06_Data4Analysis"

SCALE = 10000

BLOCK = 512
ZSTD_LEVEL = 15
DEFLATE_ZLEVEL = 9

MAX_WORKERS = 6
GDAL_TRANSLATE_THREADS = 1

GDALBUILDVRT = shutil.which("gdalbuildvrt")
GDALTRANSLATE = shutil.which("gdal_translate")
if GDALBUILDVRT is None or GDALTRANSLATE is None:
    raise RuntimeError("gdalbuildvrt / gdal_translate not found on PATH. Check the GDAL installation/environment.")

def run(cmd, env=None):
    subprocess.run(cmd, check=True, env=env)

def try_translate(src, dst, extra_args=None, prefer_zstd=True):
    extra_args = extra_args or []
    env = os.environ.copy()
    env["GDAL_NUM_THREADS"] = str(GDAL_TRANSLATE_THREADS)

    if prefer_zstd:
        cmd = [
            GDALTRANSLATE, str(src), str(dst),
            "-of", "GTiff",
            "-co", "TILED=YES",
            "-co", f"BLOCKXSIZE={BLOCK}",
            "-co", f"BLOCKYSIZE={BLOCK}",
            "-co", "COMPRESS=ZSTD",
            "-co", f"ZSTD_LEVEL={ZSTD_LEVEL}",
            "-co", f"NUM_THREADS={GDAL_TRANSLATE_THREADS}",
            "-co", "BIGTIFF=IF_SAFER",
        ] + extra_args
        try:
            run(cmd, env=env)
            return
        except Exception as e:
            print(f"[WARN] ZSTD failed -> fallback DEFLATE ({e})", flush=True)

    cmd = [
        GDALTRANSLATE, str(src), str(dst),
        "-of", "GTiff",
        "-co", "TILED=YES",
        "-co", f"BLOCKXSIZE={BLOCK}",
        "-co", f"BLOCKYSIZE={BLOCK}",
        "-co", "COMPRESS=DEFLATE",
        "-co", f"ZLEVEL={DEFLATE_ZLEVEL}",
        "-co", f"NUM_THREADS={GDAL_TRANSLATE_THREADS}",
        "-co", "BIGTIFF=IF_SAFER",
    ] + extra_args
    run(cmd, env=env)

# Parse folder name
def parse_urbanfrac_folder(name: str):
    m = re.match(r"^UrbanFrac_(.+?)_fixed([15])km_(\d{4})(?:_(\d{4}))?$", name)
    if not m:
        return None
    product = m.group(1)
    res_km = m.group(2)
    y1 = m.group(3)
    y2 = m.group(4) or m.group(3)
    return product, res_km, y1, y2

# Build VRT (mosaic)
def build_vrt(tile_files, vrt_path: Path):
    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".txt") as f:
        for p in tile_files:
            f.write(str(p) + "\n")
        filelist = f.name

    cmd = [
        GDALBUILDVRT, str(vrt_path),
        "-input_file_list", filelist,
        "-overwrite"
    ]
    run(cmd)

    try:
        os.remove(filelist)
    except Exception:
        pass

# Write band descriptions into the output GeoTIFF
def read_desc_from_first_tile(first_tile: Path):
    """Read band descriptions from an original tile (most reliable source)."""
    with rasterio.open(first_tile) as src:
        desc = list(src.descriptions)  # tuple -> list
        dtypes = src.dtypes
        nb = src.count
    return desc, dtypes, nb

def apply_band_descriptions(out_tif: Path, desc_list, select_bands=None):
    if not desc_list:
        return

    if select_bands:
        new_desc = []
        for b in select_bands:  # 1-based
            d = desc_list[b - 1] if (1 <= b <= len(desc_list)) else None
            new_desc.append(d)
    else:
        new_desc = desc_list

    new_desc = [d if (d and str(d).strip()) else None for d in new_desc]

    with rasterio.open(out_tif, "r+") as dst:
        n = dst.count
        if len(new_desc) < n:
            new_desc = new_desc + [None] * (n - len(new_desc))
        elif len(new_desc) > n:
            new_desc = new_desc[:n]

        for i in range(1, n + 1):
            if new_desc[i - 1] is not None:
                dst.set_band_description(i, str(new_desc[i - 1]))


# export functions
def export_fraction_scaled_u16(vrt_path: Path, out_path: Path, desc_list, select_bands=None):
    args = []
    if select_bands:
        for b in select_bands:
            args += ["-b", str(b)]

    args += [
        "-ot", "UInt16",
        "-scale", "0", "1", "0", str(SCALE),
        "-a_nodata", "0",
        "-co", "PREDICTOR=2",
    ]
    try_translate(vrt_path, out_path, extra_args=args, prefer_zstd=True)
    apply_band_descriptions(out_path, desc_list, select_bands=select_bands)

def export_as_is(vrt_path: Path, out_path: Path, desc_list, select_bands=None):
    args = []
    if select_bands:
        for b in select_bands:
            args += ["-b", str(b)]
    args += ["-co", "PREDICTOR=2"]

    try_translate(vrt_path, out_path, extra_args=args, prefer_zstd=True)
    apply_band_descriptions(out_path, desc_list, select_bands=select_bands)

# Tile checks: gdalbuildvrt lets the later file win where tiles overlap and
# takes the band layout from the first tile only, so a duplicate download or a
# mixed folder would merge silently.
_COPY_SUFFIX = re.compile(r" \(\d+\)$")      # "name (1).tif" browser/Drive copies


def check_tiles(tiles):
    """Raise on duplicate tiles (same name up to a " (n)" copy suffix, or the
    same extent) and on tiles whose band count, dtypes or band descriptions
    differ from the first tile."""
    by_stem = {}
    for t in tiles:
        by_stem.setdefault(_COPY_SUFFIX.sub("", Path(t).stem), []).append(Path(t).name)
    copies = {k: v for k, v in by_stem.items() if len(v) > 1}
    if copies:
        raise ValueError(f"duplicate tiles (download copies): {copies}")
    extents, ref = {}, None
    for t in tiles:
        with rasterio.open(t) as src:
            layout = (src.count, tuple(src.dtypes), tuple(src.descriptions))
            extent = tuple(round(v, 9) for v in src.bounds)
        if extent in extents:
            raise ValueError(f"tiles {extents[extent]} and {Path(t).name} cover the same extent")
        extents[extent] = Path(t).name
        if ref is None:
            ref = (Path(t).name, layout)
        elif layout != ref[1]:
            raise ValueError(f"{Path(t).name} differs from {ref[0]} in band count, dtype or "
                             f"descriptions: {layout} vs {ref[1]}")


# Worker
def process_one_folder(folder_path: str):
    folder = Path(folder_path)
    tiles = sorted(folder.glob("*.tif"))
    if not tiles:
        return (folder.name, "SKIP(no tif)")
    check_tiles(tiles)

    OUT.mkdir(parents=True, exist_ok=True)
    vrt_path = OUT / f"{folder.name}.vrt"
    build_vrt(tiles, vrt_path)

    # Read descriptions from the first original tile, not the VRT
    desc, dtypes, _ = read_desc_from_first_tile(tiles[0])
    dtype0 = dtypes[0] if dtypes else None

    # UrbanFrac: save as a single file
    frac = parse_urbanfrac_folder(folder.name)
    if frac:
        product, res_km, y1, y2 = frac
        out_name = f"{product}_{res_km}km_{y1}_{y2}.tif"
    else:
        out_name = f"{folder.name}.tif"

    out_path = OUT / out_name

    if dtype0 and ("float" in str(dtype0).lower()):
        export_fraction_scaled_u16(vrt_path, out_path, desc_list=desc, select_bands=None)
    else:
        export_as_is(vrt_path, out_path, desc_list=desc, select_bands=None)

    return (folder.name, f"OK(UrbanFrac) -> {out_name}")

# Main
def main():
    folders = sorted([
        p for p in ROOT.iterdir()
        if p.is_dir() and p.name.startswith("UrbanFrac_")
    ])

    print(f"Found {len(folders)} folders.")
    if not folders:
        return

    failed = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(process_one_folder, str(p)): p.name for p in folders}

        done = 0
        for f in as_completed(futs):
            done += 1
            try:
                name, msg = f.result()
                print(f"[{done}/{len(folders)}] {name}: {msg}", flush=True)
            except Exception as e:
                failed.append(futs[f])
                print(f"[{done}/{len(folders)}] {futs[f]}: FAILED (not merged): {e}", flush=True)

    print("\nDONE. Outputs in:", OUT)
    if failed:
        sys.exit(f"{len(failed)} folder(s) FAILED and were not merged: {', '.join(sorted(failed))}")

if __name__ == "__main__":
    main()
