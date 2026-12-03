"""
11_urban_atlas_class_areas.py
==========================
Area of every Urban Atlas (UA) land-use class in a systematic sample of the
Functional Urban Areas (FUAs) of one UA year.

Supplementary Methods S8 (reference definition checks): the Urban Atlas checks
use a systematic sample of 39 of the 764 FUAs mapped in 2018. The sample is
every K-th city package (K = 20, starting with the first) of the name-sorted
inner zips of the yearly archive. For each sampled city the script sums the
polygon area (km2, EPSG:3035, an equal-area projection) per UA class code over
all classes, urban and non-urban, so the FUA area is the sum of the city's rows.
08_tables/16_methods_urban_atlas_scenarios.py turns these class areas into the shares and
the definition scenarios of Supplementary Methods S8.

Class column: found with find_class_column() of 01_download/10_urban_atlas_to_1km (code_2018,
Code2018, ...). Values that are not digits are recorded as class -1.

Input:  <aux>/12_Auxdata/11_UrbanAtlas/Results/UA_{year}_3035_eu.zip
        (the yearly archive of nested per-city packages, downloaded by hand as in
        01_download/RUNBOOK.md, ~19 GB for 2018; <aux> is DATA_ROOT or, in the
        raw-data tree, its parent, resolved by urban_land_projections.pipeline_config.aux_path;
        --ua-dir overrides the folder). Not part of the Zenodo deposit.
Output: <DATA_ROOT>/14_UrbanAtlas/urban_atlas_class_areas_{year}.csv
            city, cls, km2   (one row per city and class present)
        The 2018 / K = 20 table is deposited under data/inputs/ so that
        08_tables/16_methods_urban_atlas_scenarios.py runs without the raw archive.

Usage:
  python 01_download/11_urban_atlas_class_areas.py              # 2018, K = 20, all 39 cities
  python 01_download/11_urban_atlas_class_areas.py --limit 2    # first two sampled cities only
  python 01_download/11_urban_atlas_class_areas.py --year 2021 --k 20
A city that cannot be read stops the run after the loop and no table is
written, so a failed city never changes the sample unnoticed.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd

from urban_land_projections.pipeline_config import DATA_ROOT, aux_path

# ── Configuration ────────────────────────────────────────────────────
UA_TO_1KM = Path(__file__).resolve().with_name("10_urban_atlas_to_1km.py")

YEARS = (2006, 2012, 2018, 2021)
DEFAULT_YEAR = 2018
DEFAULT_K = 20                    # systematic sample: every 20th city package
UA_CRS_EPSG = 3035                # areas are measured in this equal-area CRS
M2_PER_KM2 = 1e6
NON_DIGIT_CLASS = -1              # class recorded for a non-numeric class value

OUT_DIR = Path(DATA_ROOT) / "14_UrbanAtlas"
OUT_COLUMNS = ["city", "cls", "km2"]


def ua_dir() -> Path:
    """Folder of the yearly UA archives (aux_path: deposit layout or raw-data tree)."""
    return Path(aux_path("12_Auxdata", "11_UrbanAtlas", "Results"))


def out_csv_name(year: int, k: int) -> str:
    # The default sample (every 20th city) carries no suffix.
    return (f"urban_atlas_class_areas_{year}.csv" if k == DEFAULT_K
            else f"urban_atlas_class_areas_{year}_every{k}.csv")


def _find_class_column():
    """find_class_column() of 01_download/10_urban_atlas_to_1km (the folder name is not importable)."""
    spec = importlib.util.spec_from_file_location("10_urban_atlas_to_1km", UA_TO_1KM)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.find_class_column


def sample_cities(inner_zips: Sequence[str], k: int) -> List[str]:
    """Systematic sample: every k-th member of the sorted inner zip names."""
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    return sorted(inner_zips)[::k]


def class_areas(gdf, find_class_column) -> pd.DataFrame:
    """Area (km2) per class code of one city's polygons: columns cls, km2."""
    col = find_class_column(list(gdf.columns))
    if col is None:
        raise ValueError("no class column found")
    if gdf.crs is not None and gdf.crs.to_epsg() != UA_CRS_EPSG:
        gdf = gdf.to_crs(epsg=UA_CRS_EPSG)
    cls = gdf[col].apply(lambda x: int(x) if str(x).isdigit() else NON_DIGIT_CLASS)
    km2 = gdf.geometry.area / M2_PER_KM2
    by_cls = pd.DataFrame({"cls": cls, "km2": km2}).groupby("cls").km2.sum()
    return pd.DataFrame({"cls": by_cls.index.astype(int), "km2": by_cls.to_numpy(float)})


def read_city(zf: zipfile.ZipFile, inner_zip: str, work_dir: str, find_class_column) -> pd.DataFrame:
    """Class areas of one city package: extract it into work_dir, read its vector layer."""
    import geopandas as gpd

    shutil.rmtree(work_dir, ignore_errors=True)
    os.makedirs(work_dir)
    inner_path = zf.extract(inner_zip, work_dir)
    with zipfile.ZipFile(inner_path) as izf:
        vectors = [n for n in izf.namelist() if n.endswith((".fgb", ".gpkg"))]
        if not vectors:
            raise ValueError("no vector file")
        vec_path = izf.extract(vectors[0], work_dir)
    areas = class_areas(gpd.read_file(vec_path), find_class_column)
    areas.insert(0, "city", os.path.basename(inner_zip).replace(".zip", ""))
    return areas


def build_table(archive: Path, k: int, limit: Optional[int], tmp_root: str) -> pd.DataFrame:
    find_class_column = _find_class_column()
    frames, failed = [], []
    work_dir = os.path.join(tmp_root, "c")
    with zipfile.ZipFile(archive) as zf:
        inner = [n for n in zf.namelist() if n.endswith(".zip")]
        sample = sample_cities(inner, k)
        n_sample = len(sample)
        if limit is not None:
            sample = sample[:limit]
        print(f"{len(inner)} cities, sampling {n_sample} (every {k}th)"
              + (f"; --limit {limit}: reading the first {len(sample)}" if limit is not None else ""),
              flush=True)
        for iz in sample:
            try:
                areas = read_city(zf, iz, work_dir, find_class_column)
            except Exception as exc:  # reported below; the run stops after the loop
                failed.append(f"{iz}: {exc}")
                print(f"  FAIL {iz[:60]}: {str(exc)[:80]}", flush=True)
                continue
            frames.append(areas)
            print(f"  ok {areas['city'].iat[0][:60]}  FUA {areas['km2'].sum():8.1f} km2", flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} sampled city package(s) could not be read; "
                           "no table written:\n  " + "\n  ".join(failed))
    if not frames:
        raise RuntimeError(f"no city read from {archive}")
    return pd.concat(frames, ignore_index=True)[OUT_COLUMNS]


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Urban Atlas class areas in a systematic sample of FUAs")
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR, choices=YEARS)
    parser.add_argument("--k", type=int, default=DEFAULT_K,
                        help=f"sample every k-th city package (default {DEFAULT_K})")
    parser.add_argument("--limit", type=int, default=None,
                        help="read only the first N sampled cities (check run)")
    parser.add_argument("--ua-dir", default=None,
                        help="folder of UA_{year}_3035_eu.zip (default: aux_path 12_Auxdata/11_UrbanAtlas/Results)")
    parser.add_argument("--tmp-dir", default=None,
                        help="folder for the extracted city packages (default: system temp)")
    parser.add_argument("--out-csv", default=None,
                        help=f"output table (default {OUT_DIR / out_csv_name(DEFAULT_YEAR, DEFAULT_K)})")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    archive = Path(args.ua_dir) / f"UA_{args.year}_3035_eu.zip" if args.ua_dir \
        else ua_dir() / f"UA_{args.year}_3035_eu.zip"
    if not archive.is_file():
        raise FileNotFoundError(
            f"Urban Atlas archive not found: {archive}. Download it from the Copernicus Land Monitoring "
            "Service (~19 GB for 2018; see 01_download/DATA_SOURCES.md) or pass --ua-dir.")
    out_csv = Path(args.out_csv) if args.out_csv else OUT_DIR / out_csv_name(args.year, args.k)

    with tempfile.TemporaryDirectory(prefix="urban_atlas_class_areas_", dir=args.tmp_dir) as tmp_root:
        table = build_table(archive, args.k, args.limit, tmp_root)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} ({table['city'].nunique()} cities, {len(table)} rows)")


if __name__ == "__main__":
    main()
