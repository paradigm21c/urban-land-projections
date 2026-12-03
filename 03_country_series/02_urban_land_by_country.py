#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Area-weighted urban land fraction by World Bank ADM0, ADM1 and ADM2 unit and year, from the
observation stacks (01_Current) and the projection stacks (02_Future).

Inputs:  WB Official Boundaries shapefiles; satellite TIFs (raw int 0..10000, divided by 10000);
         projection TIFs decoded per family via infer_future_mode().
Outputs: ADM<N>/urban_land_{observed,projected,projected_all_rcp}.csv and per-product CSVs in
         ADM<N>/{observed,projected}_by_product/
Notes:   Area-weighted; pixel area varies with latitude (EPSG:4326 grid).
         The template grid (TEMPLATE_TIF) defines the pixel layout; unit rasters are cached per ADM level.
         Representative label per (WB_A3, unit_id): largest area in EPSG:6933, no-paren preferred, then alphabetical.
"""

from __future__ import annotations

import os
import sys
import re
import json
import traceback
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import Window
from rasterio.features import rasterize
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.transform import Affine

from concurrent.futures import ProcessPoolExecutor, as_completed


# Paths and settings

# --- Run toggles ---
ADM_LEVELS_TO_RUN = [0, 1, 2]   # e.g., [0], [1], [2], or [0,1,2]
RUN_CURRENT = True
RUN_FUTURE  = True

from urban_land_projections.pipeline_config import DATA_ROOT, OUT_ROOT as CFG_OUT_ROOT, CURRENT_PRODUCTS, infer_future_mode, ghspop_path, ghspop_nearest_epoch, is_scenario_product, check_one_rcp_products, keep_observed_years
from urban_land_projections.pipeline_utils import load_adm0_pop, iter_windows, nodata_as_int, raise_if_products_failed, check_whole_cell_stack, double_utf8_names

# --- Data root (all processed data at 1/120° = 0.008333°) ---
_DATA = str(DATA_ROOT)

# --- Paths: boundaries (World Bank Official Boundaries) ---
ADM_SHPS = {
    0: rf"{_DATA}/03_Boundary_data/01_WorldBank/World Bank Official Boundaries - Admin 0/WB_GAD_ADM0.shp",
    1: rf"{_DATA}/03_Boundary_data/01_WorldBank/World Bank Official Boundaries - Admin 1/WB_GAD_ADM1.shp",
    2: rf"{_DATA}/03_Boundary_data/01_WorldBank/World Bank Official Boundaries - Admin 2/WB_GAD_ADM2.shp",
}

# --- Paths: CURRENT products (1/120° = 0.008333°, int 0..10000) ---
# Product list from pipeline_config
CURRENT_TIFS: Dict[str, str] = CURRENT_PRODUCTS

# --- Paths: FUTURE products (scan directory; all at 0p008333deg = 1/120°) ---
FUTURE_TIF_DIR = Path(rf"{_DATA}/02_Future")
FUTURE_GLOB = "*.tif"

# FUTURE product naming:
#   "STEM"   -> use filename stem as product key
#   "COMPACT"-> <Model>_<SSP#>[_<RCP#.#>] (with __vN if collisions)
FUTURE_LABEL_MODE = "COMPACT"   # "STEM" or "COMPACT"

# --- Template raster to define grid (1/120° reference) ---
TEMPLATE_TIF = CURRENT_TIFS["WorldCover"]

# --- Output root: pipeline_config.OUT_ROOT, where 02_group_trajectories, 01_projection_vs_observation and
# 01_country_table read (created in main(), not at import) ---
OUT_ROOT = Path(CFG_OUT_ROOT) / "03_country_series"

# --- Raster value conventions ---
SCALE_DENOM = 10000.0          # only for CURRENT (satellite) products
VALID_RANGE = (0, 10000)       # only for CURRENT (satellite) products
USE_NODATA = False
STORE_QA  = True


def _decode_to_u(arr_raw: np.ndarray, mode: str, nodata: Optional[float] = None
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Decode raw raster to urban land fraction [0,1] and validity mask.

    Returns (u, mask_valid) — u is float64 for area-weighted accumulation.
    """
    a = arr_raw.astype(np.float64)
    valid = np.ones(a.shape, dtype=bool)
    if nodata is not None:
        nd = float(nodata)
        if np.isfinite(nd):
            valid &= (a != nd)
        else:
            valid &= np.isfinite(a)

    if mode == "int10000":
        valid &= np.isfinite(a) & (a >= 0) & (a <= 10000)
        u = np.where(valid, a / 10000.0, 0.0)
    elif mode == "binary01":
        valid &= np.isfinite(a) & ((a == 0) | (a == 1))
        u = np.where(valid, a, 0.0)
    elif mode == "isa100":
        valid &= np.isfinite(a) & (a >= 0) & (a <= 100)
        u = np.where(valid, a / 100.0, 0.0)
    elif mode == "prob01":
        valid &= np.isfinite(a) & (a >= 0) & (a <= 1)
        u = np.where(valid, a, 0.0)
    elif mode.startswith("lulc:"):
        cls = int(mode.split(":")[1])
        valid &= np.isfinite(a)
        u = np.where(valid & (a == float(cls)), 1.0, 0.0)
    else:
        raise ValueError(f"Unknown decode mode: {mode}")
    return u, valid

# --- Processing / parallel ---
BLOCK = 1024
# Adaptive worker count — resolved inside main() to avoid module-level
# freeze under SLURM cgroups where os.cpu_count() returns wrong values.
MAX_WORKERS_CURRENT = 1  # re-set in main()
MAX_WORKERS_FUTURE  = 1  # re-set in main()
SKIP_IF_EXISTS = True

# --- Debug ---
DEBUG_KEYS_WB_A3 = set()   # e.g., {"AUS","FRA"} or set()



# Regex / helpers

YEAR_ANYWHERE = re.compile(r"(\d{4})", re.IGNORECASE)
SSP_FIND = re.compile(r"(SSP[1-5])", re.IGNORECASE)
RCP_FIND = re.compile(r"(RCP\d+(?:\.\d+)?)", re.IGNORECASE)


def pick_col(gdf: gpd.GeoDataFrame, candidates: List[str], required: bool = True) -> Optional[str]:
    cols = list(gdf.columns)
    for c in candidates:
        if c in cols:
            return c
    lower_map = {c.lower(): c for c in cols}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    if required:
        raise ValueError(f"Missing required column. Tried: {candidates}\nAvailable: {cols}")
    return None


def get_band_years_from_descriptions(src: rasterio.DatasetReader, strict: bool = True) -> List[int]:
    desc = list(src.descriptions) if src.descriptions else []
    if not desc or all(d is None for d in desc):
        raise ValueError("No band descriptions found. Expected descriptions containing a 4-digit year.")

    years: List[int] = []
    for i, d in enumerate(desc, start=1):
        if d is None or str(d).strip() == "":
            if strict:
                raise ValueError(f"Band {i} has empty description.")
            continue
        m = YEAR_ANYWHERE.search(str(d))
        if not m:
            if strict:
                raise ValueError(f"Band {i} description has no 4-digit year: {d}")
            continue
        years.append(int(m.group(1)))

    if strict:
        if len(years) != src.count:
            raise ValueError(f"Parsed years ({len(years)}) != band count ({src.count}).")
        if len(set(years)) != len(years):
            raise ValueError("Duplicate years detected in band descriptions.")
    return years


def read_year_to_band_index(src: rasterio.DatasetReader) -> Dict[int, int]:
    years = get_band_years_from_descriptions(src, strict=True)
    return {y: i + 1 for i, y in enumerate(years)}


# Pixel area (km²) per row for EPSG:4326 grid

EARTH_RADIUS_M = 6371008.8

def row_pixel_area_km2(transform: Affine, height: int) -> np.ndarray:
    dlon = transform.a
    dlat = -transform.e
    if dlon <= 0 or dlat <= 0:
        raise ValueError("Unexpected transform; expected positive dlon/dlat for regular lat/lon grid.")

    lat_top = transform.f
    rows = np.arange(height, dtype=np.float64)
    lat_c = lat_top - (rows + 0.5) * dlat

    dlon_rad = np.deg2rad(dlon)
    dlat_rad = np.deg2rad(dlat)

    phi = np.deg2rad(lat_c)
    term = np.sin(phi + dlat_rad / 2.0) - np.sin(phi - dlat_rad / 2.0)
    area_m2 = (EARTH_RADIUS_M ** 2) * dlon_rad * term
    return (np.abs(area_m2) / 1e6).astype(np.float64)


# FUTURE scanning + labeling

def make_product_label_from_stem(stem: str) -> str:
    """
    Compact label: <Model>_<SSP#>[_<RCP#.#>]
    """
    if not stem:
        return "NA"
    model = stem.split("_", 1)[0] if "_" in stem else stem
    m_ssp = SSP_FIND.search(stem)
    m_rcp = RCP_FIND.search(stem)
    ssp = m_ssp.group(1).upper() if m_ssp else None
    rcp = m_rcp.group(1).upper() if m_rcp else None

    if ssp is None:
        return model
    if rcp is None:
        return f"{model}_{ssp}"
    return f"{model}_{ssp}_{rcp}"


def scan_future_products() -> Dict[str, str]:
    if not FUTURE_TIF_DIR.exists():
        raise FileNotFoundError(f"FUTURE_TIF_DIR not found: {FUTURE_TIF_DIR}")
    files = sorted([p for p in FUTURE_TIF_DIR.glob(FUTURE_GLOB) if p.is_file()])
    if not files:
        raise FileNotFoundError(f"No future GeoTIFFs in {FUTURE_TIF_DIR} with pattern {FUTURE_GLOB}")

    out: Dict[str, str] = {}
    used: Dict[str, int] = {}

    for p in files:
        stem = p.stem
        base = stem if FUTURE_LABEL_MODE.upper() == "STEM" else make_product_label_from_stem(stem)

        if base in out:
            used[base] = used.get(base, 1) + 1
            key = f"{base}__v{used[base]}"
        else:
            used[base] = 1
            key = base

        out[key] = str(p)
        # GAO must be a whole-cell fraction (as restacked by 06_projection_stacks)
        check_whole_cell_stack(p, key)

    print(f"[SCAN] FUTURE products={len(out)} | mode={FUTURE_LABEL_MODE} | dir={FUTURE_TIF_DIR}")
    for k in list(out.keys())[:20]:
        print("  -", k)
    return out


# Grid mismatch handling (crop integer offset or WarpedVRT)

def open_reader_matching_template(
    path: str,
    tmpl: rasterio.DatasetReader,
    resampling: Resampling = Resampling.nearest,
) -> Tuple[object, List[Callable[[], None]], Callable[[Window], Window], str, Dict[int, int], Optional[int]]:
    """
    Returns:
      reader: dataset-like object with .read(band, window=Window)
      close_fns: list of callables to close resources
      win_mapper: maps template-window -> reader-window
      mode: "crop" or "vrt"
      year_to_band: mapping year->band index (from ORIGINAL src)
      nodata_i32: int nodata if available
    """
    src = rasterio.open(path)
    year_to_band = read_year_to_band_index(src)

    nodata_i32 = None
    if getattr(src, "nodata", None) is not None:
        nd = src.nodata
        # Only numeric nodata can be cast to int; other types are reported and masking is
        # switched off.
        if isinstance(nd, (int, float, np.integer, np.floating)):
            # NaN/inf nodata (the HUANG stacks) has no integer form; int() would
            # raise here and drop HUANG from the run.
            nodata_i32 = nodata_as_int(nd)
        else:
            print(f"  [WARN] {path}: unexpected nodata type {type(nd).__name__}={nd!r}; masking disabled")
            nodata_i32 = None

    close_fns: List[Callable[[], None]] = [src.close]

    same_crs = (src.crs == tmpl.crs)
    same_px = (abs(src.transform.a - tmpl.transform.a) < 1e-12 and
               abs(src.transform.e - tmpl.transform.e) < 1e-12)

    if same_crs and same_px:
        px = tmpl.transform.a
        py = -tmpl.transform.e

        dx = (tmpl.transform.c - src.transform.c) / px
        dy = (src.transform.f - tmpl.transform.f) / py

        dx_i = int(round(dx))
        dy_i = int(round(dy))

        if abs(dx - dx_i) < 1e-6 and abs(dy - dy_i) < 1e-6:
            if (dx_i >= 0 and dy_i >= 0 and
                dx_i + tmpl.width <= src.width and
                dy_i + tmpl.height <= src.height):

                def win_mapper(win_t: Window) -> Window:
                    return Window(
                        win_t.col_off + dx_i,
                        win_t.row_off + dy_i,
                        win_t.width,
                        win_t.height,
                    )

                return src, close_fns, win_mapper, "crop", year_to_band, nodata_i32

    # Raw values pass through (no source / destination nodata): with the source
    # nodata (0 for the satellite products) GDAL writes valid zeros as 1 wherever
    # another band of the pixel is non-zero. The decoders'
    # value-range checks mask invalid values.
    vrt = WarpedVRT(
        src,
        crs=tmpl.crs,
        transform=tmpl.transform,
        width=tmpl.width,
        height=tmpl.height,
        resampling=resampling,
        src_nodata=None,
        nodata=None,
    )
    close_fns.insert(0, vrt.close)

    def win_mapper(win_t: Window) -> Window:
        return win_t

    return vrt, close_fns, win_mapper, "vrt", year_to_band, nodata_i32


# Load + prepare units for ADM0/1/2  (hard-coded column-selection priority)

def load_and_prepare_units(adm_level: int, shp_path: str) -> Tuple[gpd.GeoDataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Returns:
      gdf_units: dissolved by (wb_a3, unit_id), with columns:
        wb_a3, unit_id, unit_name, sovereign, geometry, _RID
      rid_meta_df: columns [rid, wb_a3, unit_id, unit_name, sovereign, adm2_eq_adm1_country]
      diag_df (ADM2 only): country-level diag table
    """
    shp_path = str(shp_path)
    gdf = gpd.read_file(shp_path)
    if gdf.empty:
        raise ValueError(f"Shapefile is empty: {shp_path}")

    # Mandatory: WB_A3 (fallback to ISO_A3 for countries where WB_A3 is null)
    col_wb = pick_col(gdf, ["WB_A3", "wb_a3", "WBA3"], required=True)
    gdf["wb_a3"] = gdf[col_wb].fillna("").astype(str).str.strip()   # fillna: pandas 3 strings
    col_iso = pick_col(gdf, ["ISO_A3", "iso_a3"], required=False)
    if col_iso:
        null_mask = gdf["wb_a3"].isin(["", "nan", "None", "none", "<NA>"])
        iso_vals = gdf[col_iso].fillna("").astype(str).str.strip()
        n_fixed = null_mask.sum()
        if n_fixed > 0:
            gdf.loc[null_mask, "wb_a3"] = iso_vals[null_mask]
            print(f"  [hygiene] Patched {n_fixed} null WB_A3 with ISO_A3: "
                  f"{list(gdf.loc[null_mask, 'wb_a3'].values)}")

    # Sovereign (optional)
    col_sov = pick_col(gdf, ["SOVEREIGN", "sovereign", "SOV_0", "SOV0"], required=False)
    gdf["sovereign"] = gdf[col_sov].fillna("").astype(str).str.strip() if col_sov else ""

    # ADM-specific: unit_id / unit_name
    if adm_level == 0:
        # country id = wb_a3 (use patched column so Iraq/Haiti pick up ISO_A3)
        col_unit_id = "wb_a3"
        col_name = pick_col(gdf, ["NAM_0", "NAME_0", "NAME"], required=True)

    elif adm_level == 1:
        # ADM1CD_c is the ADM1 primary key of the WB boundaries
        col_unit_id = pick_col(gdf, [
            "ADM1CD_c", "ADM1CD", "ADM1CD_t",
            "P_CODE_1_c", "P_CODE_1", "P_CODE",
            "GID_1", "ID_1"
        ], required=True)
        col_name = pick_col(gdf, ["NAM_1", "ADM1NM", "P_NAME_1", "NAME_1", "NAME"], required=True)

    elif adm_level == 2:
        # At ADM2, ADM2CD_c is the primary key and takes precedence
        col_unit_id = pick_col(gdf, [
            "ADM2CD_c", "ADM2CD", "ADM2CD_t",
            "P_CODE_2_c", "P_CODE_2", "P_CODE",
            "GID_2", "ID_2"
        ], required=True)
        col_name = pick_col(gdf, ["NAM_2", "ADM2NM", "P_NAME_2", "NAME_2", "NAME"], required=True)

    else:
        raise ValueError(f"Unsupported ADM level: {adm_level}")

    gdf["unit_id"] = gdf[col_unit_id].fillna("").astype(str).str.strip()
    gdf["unit_name"] = gdf[col_name].fillna("").astype(str).str.strip()

    # Basic hygiene (also catch "None" from Python None→str conversion)
    _null_strs = {"", "nan", "None", "none", "<NA>"}
    gdf = gdf[gdf.geometry.notnull()].copy()
    gdf = gdf[~gdf["wb_a3"].isin(_null_strs)].copy()
    gdf = gdf[~gdf["unit_id"].isin(_null_strs)].copy()

    # Geometry repair (best-effort)
    try:
        gdf["geometry"] = gdf.geometry.buffer(0)
    except Exception:
        pass
    gdf = gdf[gdf.geometry.notnull()].copy()

    # Representative selection helper columns
    try:
        gdf_area = gdf.to_crs("EPSG:6933")
        gdf["__area_m2"] = gdf_area.geometry.area.values
    except Exception:
        gdf["__area_m2"] = gdf.geometry.area

    gdf["__has_paren"] = gdf["unit_name"].astype(str).str.contains(r"\(", regex=True, na=False)

    # ----- ADM2 country-level diagnostic: "ADM2 == ADM1" -----
    diag_df = None
    adm2_eq_country_map = None
    if adm_level == 2:
        # Per the metadata: ADM2CD_c == ADM1CD_c can mean the country has no ADM1/ADM2 distinction
        col_adm1c = pick_col(gdf, ["ADM1CD_c", "ADM1CD", "ADM1CD_t"], required=False)
        col_adm2c = pick_col(gdf, ["ADM2CD_c", "ADM2CD", "ADM2CD_t"], required=False)

        if col_adm1c and col_adm2c:
            a1 = gdf[col_adm1c].astype(str).str.strip()
            a2 = gdf[col_adm2c].astype(str).str.strip()
            eq = (a1 == a2) & a1.ne("") & a2.ne("")
            tmp = pd.DataFrame({"wb_a3": gdf["wb_a3"].values, "eq_adm2_adm1": eq.values})
            stat = tmp.groupby("wb_a3")["eq_adm2_adm1"].agg(eq_share="mean", n="count").reset_index()
            stat["adm2_eq_adm1_country"] = (stat["eq_share"] == 1.0)
            diag_df = stat.sort_values(["adm2_eq_adm1_country", "eq_share", "n"], ascending=[False, False, False]).reset_index(drop=True)
            adm2_eq_country_map = dict(zip(diag_df["wb_a3"], diag_df["adm2_eq_adm1_country"]))
        else:
            # If the column is missing we cannot decide -> treat as False
            adm2_eq_country_map = {}

    # Representative feature rule per (wb_a3, unit_id)
    rep = (
        gdf.sort_values(
            ["wb_a3", "unit_id", "__area_m2", "__has_paren", "unit_name"],
            ascending=[True, True, False, True, True],
        )
        .drop_duplicates(subset=["wb_a3", "unit_id"])[["wb_a3", "unit_id", "unit_name", "sovereign"]]
        .copy()
    )
    rep_map_name = {(a, u): n for a, u, n in zip(rep["wb_a3"], rep["unit_id"], rep["unit_name"])}
    rep_map_sov  = {(a, u): s for a, u, s in zip(rep["wb_a3"], rep["unit_id"], rep["sovereign"])}

    # Dissolve geometry by (wb_a3, unit_id)
    gdf_u = gdf[["wb_a3", "unit_id", "geometry"]].dissolve(by=["wb_a3", "unit_id"], as_index=False)

    # Explicit overwrite labels after dissolve
    gdf_u["unit_name"] = [rep_map_name.get((a, u), "") for a, u in zip(gdf_u["wb_a3"], gdf_u["unit_id"])]
    gdf_u["sovereign"] = [rep_map_sov.get((a, u), "") for a, u in zip(gdf_u["wb_a3"], gdf_u["unit_id"])]

    gdf_u = gdf_u.sort_values(["wb_a3", "unit_id"]).reset_index(drop=True).copy()
    gdf_u["_RID"] = np.arange(1, len(gdf_u) + 1, dtype=np.int32)

    # Debug check
    if DEBUG_KEYS_WB_A3:
        hit = gdf_u[gdf_u["wb_a3"].isin(sorted(DEBUG_KEYS_WB_A3))][["wb_a3", "unit_id", "unit_name", "sovereign"]]
        if not hit.empty:
            print("\n[DEBUG] Representative label check:")
            print(hit.to_string(index=False))

    rid_meta_df = gdf_u[["_RID", "wb_a3", "unit_id", "unit_name", "sovereign"]].rename(columns={"_RID": "rid"}).copy()

    # Add ADM2 country flag to meta (if available)
    if adm_level == 2 and adm2_eq_country_map is not None:
        rid_meta_df["adm2_eq_adm1_country"] = rid_meta_df["wb_a3"].map(adm2_eq_country_map).fillna(False).astype(bool)
    else:
        rid_meta_df["adm2_eq_adm1_country"] = False

    return gdf_u, rid_meta_df, diag_df


def rasterize_units_to_template(gdf_units: gpd.GeoDataFrame, tmpl: rasterio.DatasetReader) -> np.ndarray:
    if gdf_units.crs is None:
        raise ValueError("Boundary shapefile has no CRS.")
    if tmpl.crs is None:
        raise ValueError("Template raster has no CRS.")

    gdf_r = gdf_units.to_crs(tmpl.crs)
    shapes = [(geom, int(rid)) for geom, rid in zip(gdf_r.geometry, gdf_r["_RID"]) if geom is not None]

    ent_id = rasterize(
        shapes=shapes,
        out_shape=(tmpl.height, tmpl.width),
        transform=tmpl.transform,
        fill=0,
        dtype="int32",
        all_touched=False,
    )
    return ent_id


# Cache (per ADM level): ent_id, land_area, n_pixels, rid_meta

def check_unit_names(rid_meta_csv) -> None:
    """Stop when unit names look double-encoded UTF-8 (the World Bank ADM0 .dbf
    as published; the processed copy is repaired by 17_wb_boundaries). Names enter every
    trajectory CSV and the country table, so an outdated cache must not carry them on."""
    names = pd.read_csv(rid_meta_csv, usecols=["unit_name"])["unit_name"]
    bad = double_utf8_names(names)
    if bad:
        raise ValueError(f"{rid_meta_csv}: {len(bad)} unit name(s) look double-encoded "
                         f"UTF-8, e.g. {bad[:3]}; rebuild the boundary with "
                         "17_wb_boundaries.py and repair or rebuild this cache")


def prepare_admin_cache(adm_level: int, shp_path: str, cache_dir: Path) -> Dict[str, str]:
    """
    Creates/loads caches for a given ADM level.
    Returns paths dict:
      ent_id_npy, row_area_npy, land_area_npy, n_pixels_npy, rid_meta_csv, (adm2_diag_csv optional)
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    p_ent  = cache_dir / "ent_id.npy"
    p_row  = cache_dir / "row_area_km2.npy"
    p_land = cache_dir / "land_area_km2.npy"
    p_np   = cache_dir / "n_pixels.npy"
    p_meta = cache_dir / "rid_meta.csv"
    p_diag = cache_dir / "adm2_country_diag.csv"

    need = [p_ent, p_row, p_land, p_np, p_meta]
    # The ADM2 country diag is optional: returned when present, not required for reuse.
    if all(p.exists() for p in need):
        print(f"[CACHE] ADM{adm_level}: using existing cache: {cache_dir}")
        out = {
            "ent_id_npy": str(p_ent),
            "row_area_npy": str(p_row),
            "land_area_npy": str(p_land),
            "n_pixels_npy": str(p_np),
            "rid_meta_csv": str(p_meta),
        }
        if adm_level == 2 and p_diag.exists():
            out["adm2_diag_csv"] = str(p_diag)
        return out

    print(f"[CACHE] ADM{adm_level}: building cache: {cache_dir}")

    gdf_units, rid_meta_df, diag_df = load_and_prepare_units(adm_level, shp_path)

    with rasterio.open(TEMPLATE_TIF) as tmpl:
        ent_id = rasterize_units_to_template(gdf_units, tmpl)
        row_area = row_pixel_area_km2(tmpl.transform, tmpl.height)

        rid_max = int(rid_meta_df["rid"].max())
        land_area = np.zeros(rid_max + 1, dtype=np.float64)
        n_pixels = np.zeros(rid_max + 1, dtype=np.int64)

        for win in iter_windows(tmpl.width, tmpl.height, BLOCK):
            r0 = int(win.row_off); r1 = r0 + int(win.height)
            c0 = int(win.col_off); c1 = c0 + int(win.width)

            eid = ent_id[r0:r1, c0:c1]
            if eid.size == 0:
                continue
            m = eid > 0
            if not np.any(m):
                continue

            rows = np.arange(r0, r1, dtype=np.int64)
            w_row = row_area[rows][:, None]
            w = np.broadcast_to(w_row, eid.shape)

            land_area += np.bincount(eid[m].ravel(), weights=w[m].ravel(), minlength=land_area.size)
            n_pixels += np.bincount(eid[m].ravel(), minlength=n_pixels.size)

    np.save(p_ent, ent_id.astype(np.int32))
    np.save(p_row, row_area.astype(np.float64))
    np.save(p_land, land_area.astype(np.float64))
    np.save(p_np, n_pixels.astype(np.int64))
    rid_meta_df.to_csv(p_meta, index=False)

    if adm_level == 2 and diag_df is not None:
        diag_df.to_csv(p_diag, index=False)
        print(f"[CACHE] ADM2: saved country diag -> {p_diag}")

    print(f"[CACHE] ADM{adm_level}: saved ent_id/row_area/land_area/n_pixels/meta")
    out = {
        "ent_id_npy": str(p_ent),
        "row_area_npy": str(p_row),
        "land_area_npy": str(p_land),
        "n_pixels_npy": str(p_np),
        "rid_meta_csv": str(p_meta),
    }
    if adm_level == 2 and p_diag.exists():
        out["adm2_diag_csv"] = str(p_diag)
    return out



# Core: process one product (worker-safe, uses caches)

def process_one_product_to_csv(
    product: str,
    tif_path: str,
    out_csv: str,
    ent_id_npy: str,
    row_area_npy: str,
    land_area_npy: str,
    n_pixels_npy: str,
    rid_meta_csv: str,
    is_future: bool = False,
) -> str:
    out_csv = str(out_csv)
    out_csv_p = Path(out_csv)
    out_csv_p.parent.mkdir(parents=True, exist_ok=True)

    if SKIP_IF_EXISTS and out_csv_p.exists() and out_csv_p.stat().st_size > 0:
        return out_csv

    # Load caches (memmap)
    ent_id   = np.load(ent_id_npy, mmap_mode="r")     # (H,W) int32
    row_area = np.load(row_area_npy, mmap_mode="r")   # (H,) float64
    land_area = np.load(land_area_npy)                # (RID+1,) float64
    n_pixels  = np.load(n_pixels_npy)                 # (RID+1,) int64
    rid_meta  = pd.read_csv(rid_meta_csv)             # rid, wb_a3, unit_id, ...

    rid_max = int(rid_meta["rid"].max())
    if land_area.shape[0] != rid_max + 1:
        raise RuntimeError("Cache mismatch: land_area size != rid_max+1")

    # Determine decode mode: CURRENT = int10000, FUTURE = per-model
    if is_future:
        decode_mode = infer_future_mode(product)
    else:
        decode_mode = "int10000"

    with rasterio.open(TEMPLATE_TIF) as tmpl:
        reader, close_fns, winmap, mode, y2b, nodata_i32 = open_reader_matching_template(
            tif_path, tmpl, resampling=Resampling.nearest
        )

        try:
            years_sorted = sorted(list(y2b.keys()))
            if not years_sorted:
                raise ValueError("No years parsed from band descriptions.")

            nd_f = float(nodata_i32) if (USE_NODATA and nodata_i32 is not None) else None
            records = []

            for yy in years_sorted:
                b = y2b.get(int(yy))
                if b is None:
                    continue

                urban_area = np.zeros(rid_max + 1, dtype=np.float64)
                valid_area = np.zeros(rid_max + 1, dtype=np.float64) if STORE_QA else None
                invalid_pix = np.zeros(rid_max + 1, dtype=np.int64) if STORE_QA else None

                for win in iter_windows(tmpl.width, tmpl.height, BLOCK):
                    r0 = int(win.row_off); r1 = r0 + int(win.height)
                    c0 = int(win.col_off); c1 = c0 + int(win.width)

                    eid = ent_id[r0:r1, c0:c1]
                    if eid.size == 0:
                        continue
                    mask_entity = eid > 0
                    if not np.any(mask_entity):
                        continue

                    rows = np.arange(r0, r1, dtype=np.int64)
                    w_row = row_area[rows][:, None]
                    w = np.broadcast_to(w_row, eid.shape)

                    arr_raw = reader.read(b, window=winmap(win))
                    u, mask_decode_valid = _decode_to_u(arr_raw, decode_mode, nd_f)
                    mask_valid = mask_entity & mask_decode_valid

                    if STORE_QA:
                        mask_invalid = mask_entity & ~mask_valid
                        if np.any(mask_invalid):
                            invalid_pix += np.bincount(eid[mask_invalid].ravel(), minlength=invalid_pix.size)

                    if not np.any(mask_valid):
                        continue

                    urban_area += np.bincount(
                        eid[mask_valid].ravel(),
                        weights=(u[mask_valid] * w[mask_valid]).ravel(),
                        minlength=urban_area.size,
                    )

                    if STORE_QA:
                        valid_area += np.bincount(
                            eid[mask_valid].ravel(),
                            weights=w[mask_valid].ravel(),
                            minlength=valid_area.size,
                        )

                # write all rid rows
                # (rid_meta loop is more memory-safe than vectorizing with huge joins)
                for _, row in rid_meta.iterrows():
                    rid = int(row["rid"])
                    land = float(land_area[rid])
                    urb = float(urban_area[rid])
                    umean = (urb / land) if land > 0 else np.nan

                    rec = {
                        "product": product,
                        "rid": rid,
                        "wb_a3": str(row["wb_a3"]),
                        "unit_id": str(row["unit_id"]),
                        "unit_name": str(row.get("unit_name", "")),
                        "sovereign": str(row.get("sovereign", "")),
                        "adm2_eq_adm1_country": bool(row.get("adm2_eq_adm1_country", False)),
                        "year": int(yy),
                        "urban_area_km2": urb,
                        "land_area_km2": land,
                        "u_mean_area": umean,
                        "n_pixels": int(n_pixels[rid]),
                        "grid_mode": mode,
                    }

                    if STORE_QA:
                        vland = float(valid_area[rid]) if valid_area is not None else np.nan
                        rec["valid_area_km2"] = vland
                        rec["coverage_ratio"] = (vland / land) if land > 0 else np.nan
                        rec["n_invalid_pixels"] = int(invalid_pix[rid]) if invalid_pix is not None else 0

                    records.append(rec)

            df = pd.DataFrame.from_records(records)
            df = df.sort_values(["wb_a3", "unit_id", "year"]).reset_index(drop=True)
            df.to_csv(out_csv, index=False)
            return out_csv

        finally:
            for fn in close_fns:
                try:
                    fn()
                except Exception:
                    pass


def _worker_wrapper(args) -> Tuple[str, str, Optional[str]]:
    product, tif, out_csv, cache_paths, is_future = args
    try:
        out = process_one_product_to_csv(
            product=product,
            tif_path=tif,
            out_csv=out_csv,
            ent_id_npy=cache_paths["ent_id_npy"],
            row_area_npy=cache_paths["row_area_npy"],
            land_area_npy=cache_paths["land_area_npy"],
            n_pixels_npy=cache_paths["n_pixels_npy"],
            rid_meta_csv=cache_paths["rid_meta_csv"],
            is_future=is_future,
        )
        return product, out, None
    except Exception as e:
        tb = traceback.format_exc()
        return product, "", f"{e}\n{tb}"


# Postprocess: add the iso3 alias and drop duplicate keys

def postprocess_add_iso3_and_dedup(merged_csv_path: str, adm_level: int) -> None:
    p = Path(merged_csv_path)
    df = pd.read_csv(p)

    if "wb_a3" not in df.columns:
        raise ValueError(f"[POST] missing wb_a3 in {p}")

    df["wb_a3"] = df["wb_a3"].astype(str).str.strip()
    df["iso3"] = df["wb_a3"]

    # unit_id always exists (ADM0 uses unit_id=wb_a3 as well)
    if "unit_id" not in df.columns:
        raise ValueError(f"[POST] missing unit_id in {p}")
    df["unit_id"] = df["unit_id"].astype(str).str.strip()

    df["product"] = df["product"].astype(str).str.strip()
    df["year"] = df["year"].astype(int)

    # key: include unit_id for ADM0 too, for uniformity
    key = ["product", "iso3", "unit_id", "year"]

    conflict_out = p.parent / (p.stem + "_conflicts.csv")

    dup_mask = df.duplicated(subset=key, keep=False)
    dups = df.loc[dup_mask].copy()

    if not dups.empty:
        nonkey_cols = [c for c in df.columns if c not in key]
        conflicts = []

        for k, g in dups.groupby(key):
            base = g.iloc[0][nonkey_cols]

            def row_equal(row):
                for c in nonkey_cols:
                    a = base[c]
                    b = row[c]
                    if pd.isna(a) and pd.isna(b):
                        continue
                    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
                        if (np.isfinite(a) and np.isfinite(b) and abs(a - b) <= 1e-9):
                            continue
                        if a == b:
                            continue
                        return False
                    else:
                        if a != b:
                            return False
                return True

            identical = all(row_equal(g.iloc[i]) for i in range(1, len(g)))
            if not identical:
                conflicts.append(g)

        if conflicts:
            conflict_df = pd.concat(conflicts, ignore_index=True)
            conflict_df.to_csv(conflict_out, index=False)
            print(f"[POST-WARN] Conflicting duplicates saved -> {conflict_out}")
        else:
            print("[POST-OK] Duplicate keys exist but identical -> safe to deduplicate.")

    df2 = df.drop_duplicates(subset=key, keep="first").copy()
    df2 = df2.sort_values(key).reset_index(drop=True)
    df2.to_csv(p, index=False)
    print(f"[POST-SAVED] iso3 added + dedup -> {p}  ({len(df):,} -> {len(df2):,})")


# Output names per scenario group: CURRENT = satellite observations,
# FUTURE = SSP projections.
SERIES_KIND = {"CURRENT": "observed", "FUTURE": "projected"}


def series_csv_name(group_name: str) -> str:
    """File name of the merged series of one scenario group (CURRENT / FUTURE)."""
    return f"urban_land_{SERIES_KIND[group_name]}.csv"


# Run one scenario group for one ADM level

def run_group_for_adm(
    adm_level: int,
    group_name: str,                 # "CURRENT" or "FUTURE"
    products: Dict[str, str],
    cache_paths: Dict[str, str],
    out_dir: Path,
    max_workers: int,
) -> Tuple[str, str]:
    """
    Returns:
      (merged_csv_path, per_product_dir_path)
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir / series_csv_name(group_name)
    out_dir_products = out_dir / f"{SERIES_KIND[group_name]}_by_product"
    out_dir_products.mkdir(parents=True, exist_ok=True)

    is_future = (group_name == "FUTURE")
    tasks = []
    for p, tif in products.items():
        out_p = out_dir_products / f"{p}.csv"
        tasks.append((p, tif, str(out_p), cache_paths, is_future))

    print(f"\n[RUN] ADM{adm_level} {group_name} | products={len(tasks)} | workers={max_workers}")
    results: List[str] = []
    errors: Dict[str, str] = {}

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_worker_wrapper, t) for t in tasks]
        for fut in as_completed(futs):
            product, outp, err = fut.result()
            if err is None:
                print(f"[DONE] {group_name} ADM{adm_level} {product} -> {Path(outp).name}")
                results.append(outp)
            else:
                print(f"[FAIL] {group_name} ADM{adm_level} {product}")
                errors[product] = err

    if errors:
        err_path = out_dir_products / "_errors.txt"
        with open(err_path, "w", encoding="utf-8") as f:
            for k, v in errors.items():
                f.write(f"===== {k} =====\n{v}\n\n")
        print(f"[ERRORS] {len(errors)} product(s) failed. See: {err_path}")
    raise_if_products_failed(
        errors, context=f"02_urban_land_by_country ADM{adm_level} {group_name}",
        allow_partial=os.environ.get("ALLOW_PARTIAL_SERIES") == "1",
        hint="Set ALLOW_PARTIAL_SERIES=1 to continue a debug run; the FUTURE "
             "one-RCP check still applies.")

    if not results:
        raise RuntimeError(f"All products failed for ADM{adm_level} {group_name}.")

    dfs = [pd.read_csv(p) for p in results]
    merged = pd.concat(dfs, ignore_index=True)

    merged = merged.sort_values(["product", "wb_a3", "unit_id", "year"]).reset_index(drop=True)
    if group_name == "CURRENT":
        # Drop product-years that are not observations (GISD30 forward-filled
        # epochs, C3S zero-filled years; pipeline_config.CURRENT_PRODUCT_OBSERVED_YEARS).
        n_rows = len(merged)
        merged = keep_observed_years(merged)
        print(f"[OBSERVED-YEARS] dropped {n_rows - len(merged):,} non-observed product-years")
    if group_name == "FUTURE":
        # All RCP variants are kept in a side file for the aggregation-rule
        # sensitivity (source data for Supplementary Note 1, not a Supplementary Table); the main
        # table holds one realization per family and SSP
        # (pipeline_config.SCENARIO_RCP).
        all_rcp_csv = str(out_dir / "urban_land_projected_all_rcp.csv")
        merged.to_csv(all_rcp_csv, index=False)
        merged = merged[merged["product"].map(is_scenario_product)].reset_index(drop=True)
        check_one_rcp_products(merged["product"].unique(),
                               context=f"02_urban_land_by_country ADM{adm_level} FUTURE")
    merged.to_csv(out_csv, index=False)

    postprocess_add_iso3_and_dedup(str(out_csv), adm_level)

    print(f"[SAVED] merged -> {out_csv}")
    return str(out_csv), str(out_dir_products)


# Post-processing: add GHS-POP pop_total column to ADM0 CSVs

_ADM0_SHP = (
    rf"{_DATA}/03_Boundary_data/01_WorldBank"
    r"/World Bank Official Boundaries - Admin 0/WB_GAD_ADM0.shp"
)


def _add_pop_total(adm0_csv_paths: List[str]) -> None:
    """Merge pop_total and pop_epoch columns into ADM0 trajectory CSVs.

    For each CSV, discovers all data years, groups them by nearest GHS-POP
    epoch (reading each epoch's raster only once), merges population totals
    per wb_a3, and re-saves the CSV in-place.
    """
    pop_cache_dir = OUT_ROOT / "_cache" / "ghspop"   # OUT_ROOT may be overridden after import
    pop_cache_dir.mkdir(parents=True, exist_ok=True)

    # Collect all unique (csv_path, years) first so we can batch by epoch
    csv_year_map: Dict[str, List[int]] = {}
    for csv_path in adm0_csv_paths:
        p = Path(csv_path)
        if not p.exists():
            print(f"[POP-WARN] CSV not found, skipping: {p}")
            continue
        df = pd.read_csv(csv_path)
        if "year" not in df.columns or "wb_a3" not in df.columns:
            print(f"[POP-WARN] Missing year/wb_a3 columns, skipping: {p.name}")
            continue
        years = sorted(df["year"].dropna().astype(int).unique().tolist())
        csv_year_map[csv_path] = years

    if not csv_year_map:
        print("[POP-WARN] No valid ADM0 CSVs found for pop_total enrichment.")
        return

    # Identify unique epochs needed across all CSVs
    all_years = {y for ys in csv_year_map.values() for y in ys}
    unique_epochs = sorted({ghspop_nearest_epoch(y) for y in all_years})
    print(f"[POP] Enriching {len(csv_year_map)} ADM0 CSV(s) using {len(unique_epochs)} GHS-POP epoch(s): {unique_epochs}")

    # Load each epoch once, cache the aggregated ADM0 table
    epoch_pop: Dict[int, pd.DataFrame] = {}
    for ep in unique_epochs:
        cache_csv = str(pop_cache_dir / f"adm0_pop_{ep}.csv")
        try:
            pop_df = load_adm0_pop(
                template_path=TEMPLATE_TIF,
                adm0_shp=_ADM0_SHP,
                pop_tif=ghspop_path(ep),
                cache_csv=cache_csv,
            )
            # Normalise the join key to upper-case 3-letter code
            pop_df["wb_a3"] = pop_df["wb_a3"].astype(str).str.strip().str.upper()
            # Several polygons share one wb_a3 (e.g. FRA, GBR, AUS); aggregate to
            # one row per code so the merge below cannot duplicate trajectory rows.
            epoch_pop[ep] = pop_df.groupby("wb_a3", as_index=False)["pop_total"].sum()
            print(f"[POP]   epoch {ep}: {len(pop_df):,} countries loaded")
        except Exception as exc:
            print(f"[POP-WARN] Failed to load GHS-POP epoch {ep}: {exc}")

    if not epoch_pop:
        print("[POP-WARN] No GHS-POP epochs loaded; pop_total column not added.")
        return

    # Enrich each CSV
    n_enriched = 0
    for csv_path, years in csv_year_map.items():
        try:
            df = pd.read_csv(csv_path)
            df["wb_a3"] = df["wb_a3"].astype(str).str.strip().str.upper()
            df["year"]  = df["year"].astype(int)

            # Map every data year to its pop_epoch
            year_to_epoch = {y: ghspop_nearest_epoch(y) for y in years}
            df["pop_epoch"] = df["year"].map(year_to_epoch)

            # Merge pop_total for each epoch separately, then concat
            parts = []
            for ep, grp in df.groupby("pop_epoch", sort=False):
                if ep in epoch_pop:
                    pop_df = epoch_pop[ep]
                    merged = grp.merge(pop_df, on="wb_a3", how="left", validate="many_to_one")
                else:
                    merged = grp.copy()
                    merged["pop_total"] = np.nan
                parts.append(merged)

            df_out = pd.concat(parts, ignore_index=True)
            # Restore original sort order
            df_out = df_out.sort_values(
                ["product", "wb_a3", "unit_id", "year"]
            ).reset_index(drop=True)
            df_out.to_csv(csv_path, index=False)
            n_enriched += 1
        except Exception as exc:
            print(f"[POP-WARN] Failed to enrich {Path(csv_path).name}: {exc}")

    n_epochs = len(epoch_pop)
    print(f"[INFO] Added pop_total column ({n_epochs} GHS-POP epoch(s) used, {n_enriched} CSV(s) updated)")


# Main

def main():
    global MAX_WORKERS_CURRENT, MAX_WORKERS_FUTURE
    _slurm = int(os.environ.get("SLURM_CPUS_PER_TASK", 0))
    _pipe = int(os.environ.get("PIPELINE_WORKERS", 0))
    _cpus = _pipe or _slurm or os.cpu_count() or 8
    MAX_WORKERS_CURRENT = min(13, _cpus)
    MAX_WORKERS_FUTURE = min(11, _cpus)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("[INFO] TEMPLATE_TIF:", TEMPLATE_TIF)
    with rasterio.open(TEMPLATE_TIF) as t:
        print(f"[INFO] TEMPLATE grid: {t.width}x{t.height} | crs={t.crs} | transform={t.transform}")

    if RUN_FUTURE:
        _ = scan_future_products()  # early fail if missing

    for adm_level in ADM_LEVELS_TO_RUN:
        shp = ADM_SHPS.get(adm_level, None)
        if shp is None:
            raise ValueError(f"No shapefile path for ADM{adm_level}")
        if not Path(shp).exists():
            raise FileNotFoundError(f"ADM{adm_level} shapefile not found: {shp}")

        # Cache directory for this ADM level
        cache_dir = OUT_ROOT / "_cache" / f"ADM{adm_level}"
        cache_paths = prepare_admin_cache(adm_level, shp, cache_dir)
        check_unit_names(cache_paths["rid_meta_csv"])

        if adm_level == 2 and "adm2_diag_csv" in cache_paths:
            print(f"[INFO] ADM2 diag available: {cache_paths['adm2_diag_csv']}")

        # Output directory for this ADM level
        out_dir_adm = OUT_ROOT / f"ADM{adm_level}"
        out_dir_adm.mkdir(parents=True, exist_ok=True)

        if RUN_CURRENT:
            run_group_for_adm(
                adm_level=adm_level,
                group_name="CURRENT",
                products=CURRENT_TIFS,
                cache_paths=cache_paths,
                out_dir=out_dir_adm,
                max_workers=MAX_WORKERS_CURRENT,
            )

        if RUN_FUTURE:
            fut_products = scan_future_products()
            run_group_for_adm(
                adm_level=adm_level,
                group_name="FUTURE",
                products=fut_products,
                cache_paths=cache_paths,
                out_dir=out_dir_adm,
                max_workers=MAX_WORKERS_FUTURE,
            )

    # --- Post-processing: enrich ADM0 CSVs with GHS-POP pop_total ---
    try:
        adm0_csvs: List[str] = []
        for scenario in (["CURRENT"] if RUN_CURRENT else []) + (["FUTURE"] if RUN_FUTURE else []):
            csv_path = (
                OUT_ROOT / "ADM0"
                / series_csv_name(scenario)
            )
            if csv_path.exists():
                adm0_csvs.append(str(csv_path))
        if adm0_csvs:
            _add_pop_total(adm0_csvs)
        else:
            print("[POP-WARN] No ADM0 CSVs found; skipping pop_total enrichment.")
    except Exception as exc:
        print(f"[POP-WARN] pop_total enrichment failed (non-fatal): {exc}")

    print("\n[OK] All done. Outputs under:")
    print("  ", str(OUT_ROOT))


if __name__ == "__main__":
    main()
