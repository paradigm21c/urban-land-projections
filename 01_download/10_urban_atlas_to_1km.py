"""
Process EU Urban Atlas vector data → 1km urban land fraction, aligned to project template.

Input:  <raw root>/12_Auxdata/11_UrbanAtlas/Results/UA_{year}_3035_eu.zip
        (contains per-city FlatGeoBuf or GPKG files; <raw root> =
        $PROJ_RAW_DATA_ROOT, default: the parent of DATA_ROOT)
Output: <DATA_ROOT>/14_UrbanAtlas/UA_1km_{year}.tif  (directory: --out-dir)

Urban Atlas classes considered "urban":
  11100  Continuous Urban Fabric (S.L. > 80%)
  11210  Discontinuous Dense (S.L. 50-80%)
  11220  Discontinuous Medium (S.L. 30-50%)
  11230  Discontinuous Low (S.L. 10-30%)
  11240  Discontinuous Very Low (S.L. < 10%)
  11300  Isolated Structures
  12100  Industrial, commercial, public, military
  12210  Fast transit roads
  12220  Other roads
  12230  Railways
  12300  Port areas
  12400  Airports

Gridding
  Each city is rasterised on a sub-grid aligned to the 1/120-degree template:
  SUPERSAMPLE x SUPERSAMPLE sub-cells per template cell (10 x 10 = 1/1200 deg),
  starting on a template cell edge. Sub-cell counts are summed per template cell:
    urban land fraction = urban sub-cells / 100   (share of the whole cell's area)
    FUA footprint       = sub-cells inside any UA polygon (all classes) / 100
  A cell is valid only when at least MIN_FOOTPRINT_FRAC (50 %) of it lies inside
  the FUA polygons, so the valid mask follows the FUA outline. Cities are
  mosaicked by summing their sub-cell counts (FUAs are disjoint, so a cell on the
  border of two FUAs receives both parts); where coverage overlaps, the overlap
  is averaged.

Years: 2006, 2012, 2018, 2021 (the analysis uses 2012, 2018 and 2021)
Coverage: European Functional Urban Areas (FUAs), one city package each
  (764 in the 2018 archive, 784 in the 2021 archive)

Usage:
  python 01_download/10_urban_atlas_to_1km.py --year 2021
  python 01_download/10_urban_atlas_to_1km.py --all-years
  python 01_download/10_urban_atlas_to_1km.py --year 2021 --out-dir /path/to/UA_1km
"""

import os
import sys
import glob
import zipfile
import argparse
import tempfile
import shutil
import numpy as np

# ── Configuration ──────────────────────────────────────────────────────

from urban_land_projections.pipeline_config import DATA_ROOT as _DATA_ROOT

DATA_ROOT = str(_DATA_ROOT)
_RAW_ROOT = os.environ.get("PROJ_RAW_DATA_ROOT") or os.path.dirname(DATA_ROOT)
UA_BASE = os.path.join(_RAW_ROOT, "12_Auxdata", "11_UrbanAtlas", "Results")
OUT_DIR = os.path.join(DATA_ROOT, "14_UrbanAtlas")
TEMPLATE_TIF = os.path.join(DATA_ROOT, "Ref_WorldCover_1km_2021_2021.tif")

URBAN_CLASSES = {
    11100, 11210, 11220, 11230, 11240, 11300,
    12100, 12210, 12220, 12230, 12300, 12400,
}
NODATA = -9999
YEARS = [2006, 2012, 2018, 2021]

# Europe bounds in EPSG:4326
EU_BOUNDS = (-25.0, 34.0, 45.0, 72.0)

SUPERSAMPLE = 10             # sub-cells per template cell edge (1/1200 deg)
MIN_FOOTPRINT_FRAC = 0.5     # valid cell: >= 50 % of its area inside the FUA
MAX_SUBCELLS = 500_000_000   # safety cap on one city's sub-grid
EDGE_TOL = 1e-6              # cells: bounds this close to a cell edge snap to it


def find_class_column(columns):
    """Detect the land-use class column from Urban Atlas schema."""
    # Try exact known names first
    for name in ["code_2021", "code_2018", "code_2012", "code_2006",
                  "Code2021", "Code2018", "Code2012", "Code2006",
                  "code2021", "code2018", "code2012", "code2006",
                  "CODE", "code", "Class", "class_", "ITEM2021",
                  "ITEM2018", "ITEM2012", "ITEM2006"]:
        if name in columns:
            return name
    # Fallback: any column with "code" in name
    for c in columns:
        if "code" in c.lower():
            return c
    return None


def city_cell_span(bounds, grid):
    """Template rows/cols covering lon/lat bounds (minx, miny, maxx, maxy).

    Returns (r0, r1, c0, c1): rows r0..r1-1 and columns c0..c1-1 of the
    template grid described by ``grid`` (keys "res", "left", "top"). Bounds
    within EDGE_TOL cells of a cell edge snap to it (float noise); such a
    sliver holds no sub-cell centre anyway.
    """
    res, left, top = grid["res"], grid["left"], grid["top"]
    r0 = int(np.floor((top - bounds[3]) / res + EDGE_TOL))
    r1 = int(np.ceil((top - bounds[1]) / res - EDGE_TOL))
    c0 = int(np.floor((bounds[0] - left) / res + EDGE_TOL))
    c1 = int(np.ceil((bounds[2] - left) / res - EDGE_TOL))
    return r0, max(r1, r0 + 1), c0, max(c1, c0 + 1)


def rasterize_city_counts(geoms, is_urban, grid, supersample=SUPERSAMPLE):
    """Count, per template cell, the sub-cells inside the city's polygons.

    ``geoms`` are the city's polygons in the template CRS (all land-use
    classes: their union is the FUA footprint) and ``is_urban`` flags the
    URBAN_CLASSES polygons. The sub-grid has ``supersample`` x ``supersample``
    cells per template cell and starts on a template cell edge, so every
    sub-cell belongs to exactly one template cell.

    One rasterisation pass burns non-urban polygons as 1 and urban polygons
    as 2 (urban last, so it wins where a sub-cell centre sits on a shared
    edge): footprint = sub-cells > 0, urban = sub-cells == 2. This equals two
    separate passes (all polygons; urban polygons) at half the cost.

    Returns (r0, c0, urban_counts, footprint_counts): uint16 arrays on the
    template grid whose top-left cell is template (r0, c0); counts run from
    0 to supersample**2.
    """
    from rasterio import features
    from rasterio.transform import Affine

    keep = np.asarray(geoms.notna() & ~geoms.is_empty)
    is_urban = np.asarray(is_urban, dtype=bool)
    r0, r1, c0, c1 = city_cell_span(geoms[keep].total_bounds, grid)
    n_rows, n_cols = r1 - r0, c1 - c0
    f = int(supersample)
    h, w = n_rows * f, n_cols * f
    if h * w > MAX_SUBCELLS:
        raise ValueError(f"sub-grid too large ({w}x{h})")
    sub_res = grid["res"] / f
    transform = Affine(sub_res, 0.0, grid["left"] + c0 * grid["res"],
                       0.0, -sub_res, grid["top"] - r0 * grid["res"])

    shapes = ([(g, 1) for g in geoms[keep & ~is_urban]]
              + [(g, 2) for g in geoms[keep & is_urban]])
    if not shapes:
        empty = np.zeros((n_rows, n_cols), dtype=np.uint16)
        return r0, c0, empty, empty.copy()
    sub = features.rasterize(shapes, out_shape=(h, w), transform=transform,
                             fill=0, dtype=np.uint8)

    def _block_count(hit):
        return hit.reshape(n_rows, f, n_cols, f).sum(axis=(1, 3), dtype=np.uint16)

    footprint = _block_count(sub > 0)
    urban = _block_count(sub == 2)
    return r0, c0, urban, footprint


def finalize_mosaic(urban_sum, footprint_sum, n_sub, min_frac=MIN_FOOTPRINT_FRAC):
    """Urban land fraction on cells with at least ``min_frac`` FUA footprint, else NODATA.

    ``urban_sum`` / ``footprint_sum`` are the summed sub-cell counts of all
    cities and ``n_sub`` the number of sub-cells per template cell. Without
    overlap (footprint <= n_sub) the fraction is urban_sum / n_sub. Where city
    coverage overlaps (footprint > n_sub) the cell takes the urban share of the
    covered sub-cells, so overlapping parts are averaged, not added.

    Returns (fraction float32 array, valid bool array).
    """
    fp = np.asarray(footprint_sum, dtype=np.float64)
    coverage = np.minimum(fp, n_sub) / float(n_sub)
    valid = coverage >= min_frac
    frac = np.full(fp.shape, NODATA, dtype=np.float32)
    share = np.asarray(urban_sum, dtype=np.float64)[valid] / fp[valid]
    frac[valid] = (share * coverage[valid]).astype(np.float32)
    return frac, valid


def process_single_city(fpath, grid, eu_offsets):
    """Process one city file: sub-cell counts on the template grid, clipped to the EU window."""
    import geopandas as gpd

    row_off, col_off, n_rows, n_cols = eu_offsets

    try:
        gdf = gpd.read_file(fpath)
    except Exception as e:
        return f"read error: {e}"

    class_col = find_class_column(gdf.columns.tolist())
    if class_col is None:
        return f"no class column found"

    # Convert class values to int
    cls = gdf[class_col].apply(
        lambda x: int(x) if str(x).isdigit() else -1)
    is_urban = cls.isin(URBAN_CLASSES).to_numpy()
    if not is_urban.any():
        return "no urban features"

    # Reproject all polygons (the union of every class is the FUA footprint)
    geoms = gdf.geometry.to_crs(grid["crs"])
    try:
        r0, c0, urban, footprint = rasterize_city_counts(geoms, is_urban, grid)
    except ValueError as e:
        return str(e)

    # Clip to the EU window (template rows/cols relative to the window)
    tr0, tc0 = r0 - row_off, c0 - col_off
    ch, cw = urban.shape
    sr0 = max(0, -tr0)
    sc0 = max(0, -tc0)
    tr0 = max(0, tr0)
    tc0 = max(0, tc0)
    hh = min(ch - sr0, n_rows - tr0)
    ww = min(cw - sc0, n_cols - tc0)

    if hh > 0 and ww > 0:
        # the caller adds the patch to the mosaic sums
        return ("OK", tr0, tc0, hh, ww,
                urban[sr0:sr0+hh, sc0:sc0+ww],
                footprint[sr0:sr0+hh, sc0:sc0+ww])

    return ("OK_empty",)


def _rasterize_city(args):
    """Worker: rasterize one pre-extracted city vector file. Returns patch."""
    city, vec_path, grid, eu_offsets = args
    try:
        result = process_single_city(vec_path, grid, eu_offsets)
        return (city, result)
    except Exception as e:
        return (city, f"ERROR: {e}")


def load_overrides(override_dir, archive_members):
    """Replacement city zips (re-downloaded from CLMS), keyed by file name.

    A replacement must have the same file name as an inner city zip of the yearly
    archive (e.g. CLMS_UA_LCU_S2018_..._WIEN_....zip); one that matches no city is
    an error, so a misnamed download is never skipped silently.
    """
    if not override_dir:
        return {}
    known = {os.path.basename(m) for m in archive_members if m.endswith(".zip")}
    found = {f: os.path.join(override_dir, f)
             for f in sorted(os.listdir(override_dir)) if f.endswith(".zip")}
    unknown = sorted(set(found) - known)
    if unknown:
        raise ValueError(f"replacement zips match no city in the archive: {unknown}")
    return found


def load_additions(add_dir, archive_members, year):
    """City zips missing from the yearly archive (CLMS file names, unmodified), keyed by
    file name. A name that is already in the archive belongs in --override-dir, and a
    package of another year is refused, so neither can enter the mosaic by mistake.
    """
    if not add_dir:
        return {}
    known = {os.path.basename(m) for m in archive_members if m.endswith(".zip")}
    found = {f: os.path.join(add_dir, f)
             for f in sorted(os.listdir(add_dir)) if f.endswith(".zip")}
    in_archive = sorted(set(found) & known)
    if in_archive:
        raise ValueError(f"added zips are already in the archive (use --override-dir): {in_archive}")
    other_year = sorted(f for f in found if f"_S{year}_" not in f and f"UA{year}" not in f)
    if other_year:
        raise ValueError(f"added zips are not Urban Atlas {year} packages: {other_year}")
    return found


def extract_city_vector(zip_path, city_dir):
    """Extract the vector layer of one city zip (the first .fgb/.gpkg/.shp, with the
    shapefile sidecars) into city_dir; its path, or None if the zip has none."""
    with zipfile.ZipFile(zip_path, "r") as izf:
        vec_files = [m for m in izf.namelist()
                     if m.endswith((".fgb", ".gpkg", ".shp"))
                     and not m.startswith("__MACOSX")]
        if not vec_files:
            return None
        izf.extract(vec_files[0], city_dir)
        vec_path = os.path.join(city_dir, vec_files[0])
        if vec_files[0].endswith(".shp"):
            base = vec_files[0][:-4]
            for ext in [".shx", ".dbf", ".prj", ".cpg"]:
                suf = base + ext
                if suf in izf.namelist():
                    izf.extract(suf, city_dir)
        return vec_path


def collect_city_files(zf, inner_zips, tmpdir, overrides, additions):
    """(city, vector path) for every city zip of the archive (or its replacement) and for
    every added city. An archive city that cannot be read is reported and skipped; an added
    city that cannot be read stops the run."""
    city_files = []
    for iz_idx, iz_name in enumerate(inner_zips):
        city = os.path.basename(iz_name).replace(".zip", "")
        city_dir = os.path.join(tmpdir, city)
        os.makedirs(city_dir, exist_ok=True)
        try:
            inner_zip_path, is_temp = open_city_zip(zf, iz_name, tmpdir, overrides)
            vec_path = extract_city_vector(inner_zip_path, city_dir)
            if vec_path:
                city_files.append((city, vec_path))
            if is_temp:
                os.remove(inner_zip_path)
        except Exception as e:
            print(f"    Extract error {city}: {e}")
        if (iz_idx + 1) % 100 == 0:
            print(f"    Extracted {iz_idx+1}/{len(inner_zips)}")
    for name, path in additions.items():
        city = name.replace(".zip", "")
        city_dir = os.path.join(tmpdir, city)
        os.makedirs(city_dir, exist_ok=True)
        vec_path = extract_city_vector(path, city_dir)
        if not vec_path:
            raise ValueError(f"added city zip has no vector layer: {name}")
        city_files.append((city, vec_path))
    return city_files


def open_city_zip(zf, iz_name, tmpdir, overrides):
    """(path, is_temp) of a city zip: the replacement if there is one, else the
    member extracted from the yearly archive (a temporary file the caller deletes)."""
    base = os.path.basename(iz_name)
    if base in overrides:
        return overrides[base], False
    zf.extract(iz_name, tmpdir)
    return os.path.join(tmpdir, iz_name), True


def process_year(year, out_dir=OUT_DIR, override_dir=None, add_dir=None):
    """Process all cities for one year → single 1km Europe raster.

    override_dir: folder of replacement city zips (same file names as the inner
    zips of the yearly archive) for city packages that are corrupt in the archive.
    add_dir: folder of city zips (CLMS file names) that the yearly archive lacks.
    """
    import rasterio
    from concurrent.futures import ProcessPoolExecutor

    n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))

    year_zip = os.path.join(UA_BASE, f"UA_{year}_3035_eu.zip")
    if not os.path.exists(year_zip):
        print(f"  NOT FOUND: {year_zip}")
        return

    print(f"\n{'='*60}")
    print(f"Processing Urban Atlas {year} ({n_workers} workers)")
    print(f"{'='*60}")

    with rasterio.open(TEMPLATE_TIF) as tmpl:
        tmpl_transform = tmpl.transform
        tmpl_crs = tmpl.crs
        tmpl_width = tmpl.width
        tmpl_height = tmpl.height
        tmpl_bounds = tmpl.bounds
        res = tmpl.res[0]

    grid = {
        "res": res, "top": tmpl_bounds.top, "left": tmpl_bounds.left,
        "crs": tmpl_crs.to_string(),
    }

    col_off = max(0, int((EU_BOUNDS[0] - tmpl_bounds.left) / res))
    row_off = max(0, int((tmpl_bounds.top - EU_BOUNDS[3]) / res))
    n_cols = min(int((EU_BOUNDS[2] - EU_BOUNDS[0]) / res) + 1, tmpl_width - col_off)
    n_rows = min(int((EU_BOUNDS[3] - EU_BOUNDS[1]) / res) + 1, tmpl_height - row_off)
    eu_offsets = (row_off, col_off, n_rows, n_cols)

    out_urban = np.zeros((n_rows, n_cols), dtype=np.uint32)
    out_fp = np.zeros((n_rows, n_cols), dtype=np.uint32)

    tmpdir = tempfile.mkdtemp(prefix=f"ua_{year}_")
    try:
        # ── Phase 1: Extract all cities sequentially (zip not thread-safe) ──
        print(f"  Scanning {year_zip}...")
        city_files = []  # list of (city_name, vec_path)

        with zipfile.ZipFile(year_zip, "r") as zf:
            members = [m for m in zf.namelist()
                       if m.endswith((".fgb", ".gpkg", ".shp"))
                       and not m.startswith("__MACOSX")]

            if not members:
                inner_zips = [m for m in zf.namelist() if m.endswith(".zip")]
                overrides = load_overrides(override_dir, inner_zips)
                additions = load_additions(add_dir, inner_zips, year)
                print(f"  Phase 1: Extracting {len(inner_zips)} city zips...")
                if overrides:
                    print(f"  Using {len(overrides)} replacement city zips from {override_dir}:")
                    for name in overrides:
                        print(f"    replaced: {name}")
                if additions:
                    print(f"  Adding {len(additions)} city zips missing from the archive, from {add_dir}:")
                    for name in additions:
                        print(f"    added: {name}")
                city_files = collect_city_files(zf, inner_zips, tmpdir, overrides, additions)

            else:
                print(f"  Phase 1: Extracting {len(members)} vector files...")
                for vname in members:
                    city = os.path.basename(vname).split(".")[0]
                    zf.extract(vname, tmpdir)
                    vec_path = os.path.join(tmpdir, vname)
                    if vname.endswith(".shp"):
                        base = vname[:-4]
                        for ext in [".shx", ".dbf", ".prj", ".cpg"]:
                            suf = base + ext
                            if suf in zf.namelist():
                                zf.extract(suf, tmpdir)
                    city_files.append((city, vec_path))

        print(f"  Phase 1 done: {len(city_files)} cities extracted")

        # ── Phase 2: Rasterize in parallel ──
        print(f"  Phase 2: Rasterizing {len(city_files)} cities ({n_workers} workers)...")
        tasks = [(city, vec_path, grid, eu_offsets)
                 for city, vec_path in city_files]

        done = 0
        n_ok = 0
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for city, result in pool.map(_rasterize_city, tasks):
                done += 1
                if isinstance(result, tuple) and result[0] == "OK":
                    _, tr0, tc0, hh, ww, urban, footprint = result
                    out_urban[tr0:tr0+hh, tc0:tc0+ww] += urban
                    out_fp[tr0:tr0+hh, tc0:tc0+ww] += footprint
                    n_ok += 1
                elif not (isinstance(result, tuple) and result[0] == "OK_empty"):
                    print(f"    {city}: {result}")
                if done % 50 == 0:
                    print(f"    [{done}/{len(tasks)}] processed ({n_ok} OK)")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    # Finalize
    n_sub = SUPERSAMPLE * SUPERSAMPLE
    result, valid = finalize_mosaic(out_urban, out_fp, n_sub)

    n_valid = valid.sum()
    n_urban = (valid & (result > 0.01)).sum()
    n_overlap = (out_fp > n_sub).sum()
    print(f"\n  Valid pixels (>= {MIN_FOOTPRINT_FRAC:.0%} inside an FUA): {n_valid:,}")
    print(f"  Urban pixels (>1%): {n_urban:,}")
    print(f"  Cells with overlapping city coverage (averaged): {n_overlap:,}")

    # Save full-template-aligned
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"UA_1km_{year}.tif")

    full = np.full((tmpl_height, tmpl_width), NODATA, dtype=np.float32)
    full[row_off:row_off+n_rows, col_off:col_off+n_cols] = result

    with rasterio.open(out_path, "w", driver="GTiff",
                       height=tmpl_height, width=tmpl_width, count=1,
                       dtype=np.float32, crs=tmpl_crs,
                       transform=tmpl_transform, compress="deflate",
                       nodata=NODATA) as dst:
        dst.write(full, 1)

    size_mb = os.path.getsize(out_path) / 1e6
    print(f"  Saved: {out_path} ({size_mb:.0f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Process EU Urban Atlas to 1km")
    parser.add_argument("--year", type=int, default=2021, choices=YEARS)
    parser.add_argument("--all-years", action="store_true")
    parser.add_argument("--out-dir", default=OUT_DIR,
                        help=f"output directory for UA_1km_{{year}}.tif (default {OUT_DIR})")
    parser.add_argument("--override-dir", default=None,
                        help="folder of replacement city zips (same file names as the inner zips "
                             "of the yearly archive) for city packages that are corrupt there")
    parser.add_argument("--add-dir", default=None,
                        help="folder of city zips (CLMS file names) that the yearly archive lacks")
    args = parser.parse_args()

    years = YEARS if args.all_years else [args.year]
    for year in years:
        process_year(year, out_dir=args.out_dir, override_dir=args.override_dir,
                     add_dir=args.add_dir)
    print("\nDone.")


if __name__ == "__main__":
    main()
