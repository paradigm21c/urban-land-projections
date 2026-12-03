#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Country raster: the ADM0 country id grid on the 1 km template.

Rasterizes the World Bank ADM0 polygons (WB_A3, ISO_A3 where WB_A3 is null, so
Haiti and Iraq are separate units) onto the template grid.

Inputs:  Ref_WorldCover_1km_2021_2021.tif (template grid); WB_GAD_ADM0.shp.
Outputs: <OUT_ROOT>/03_country_series/country_id_1km.tif (int32 rid, 0 = no country)
         and country_id_1km_meta.csv (rid, iso3), read by the
         04_independent_evidence night-light steps.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize

try:
    import geopandas as gpd
except Exception:
    gpd = None


# Paths and settings

from urban_land_projections.pipeline_config import DATA_ROOT, COUNTRY_SERIES_DIR
from urban_land_projections.pipeline_utils import adm0_codes

# --- Data root (all processed data at 1/120° = 0.008333°) ---
_DATA = str(DATA_ROOT)

# --- Reference grid (1/120° template) ---
TEMPLATE_TIF = rf"{_DATA}/Ref_WorldCover_1km_2021_2021.tif"

# --- Country raster (ADM0) ---
# Optional paths of an existing country raster and its meta CSV; empty means: rasterize
# WB_ADM0_SHP into OUT_DIR.
COUNTRY_RID_TIF = r""
COUNTRY_META_CSV = r""
WB_ADM0_SHP = rf"{_DATA}/03_Boundary_data/01_WorldBank/World Bank Official Boundaries - Admin 0/WB_GAD_ADM0.shp"
WB_A3_FIELD_CANDIDATES = ["WB_A3", "wb_a3", "WBA3", "ISO3", "iso3"]

# --- Output directory (pipeline_config.OUT_ROOT / 03_country_series; created in main) ---
# Readers take cfg.COUNTRY_SERIES_DIR, so the default follows OUT_ROOT, not DATA_ROOT.
OUT_DIR = COUNTRY_SERIES_DIR


# Country rid raster (ADM0)

# Country codes that are not codes ('None' comes from WB_A3 = None read as text).
BAD_ISO3 = ("", "nan", "None")


def build_country_rid_from_shp(out_rid_tif: Path, out_meta_csv: Path) -> Tuple[str, str]:
    if gpd is None:
        raise RuntimeError("geopandas not available; cannot build country raster from shapefile.")
    if not Path(WB_ADM0_SHP).exists():
        raise FileNotFoundError(WB_ADM0_SHP)

    if out_rid_tif.exists() and out_meta_csv.exists():
        cached = pd.read_csv(out_meta_csv, keep_default_na=False)
        if not cached["iso3"].astype(str).isin(BAD_ISO3).any():
            print(f"[COUNTRY] using existing: {out_rid_tif} + {out_meta_csv}")
            return str(out_rid_tif), str(out_meta_csv)
        # A cache without the ISO_A3 fallback: HTI + IRQ share a 'None' unit.
        print(f"[COUNTRY] rebuilding: {out_meta_csv} has a null country code")

    gdf = gpd.read_file(WB_ADM0_SHP)
    if gdf.empty:
        raise ValueError("WB ADM0 shapefile is empty.")

    iso_col = None
    cols = set(gdf.columns)
    for c in WB_A3_FIELD_CANDIDATES:
        if c in cols:
            iso_col = c
            break
    if iso_col is None:
        lower_map = {c.lower(): c for c in gdf.columns}
        for c in WB_A3_FIELD_CANDIDATES:
            if c.lower() in lower_map:
                iso_col = lower_map[c.lower()]
                break
    if iso_col is None:
        raise ValueError(f"Cannot find ISO3 column. candidates={WB_A3_FIELD_CANDIDATES}")

    if iso_col == "WB_A3":
        # WB_A3, else ISO_A3 ("" when both are missing), as 02_urban_land_by_country / 02_climate_zones key
        # countries: HTI and IRQ have WB_A3 = None in WB_GAD_ADM0, and astype(str)
        # would make both 'None' and merge them into one unit.
        gdf["iso3"] = adm0_codes(gdf)
    else:
        gdf["iso3"] = gdf[iso_col].fillna("").astype(str).str.strip()
    gdf = gdf[~gdf["iso3"].isin(BAD_ISO3)].copy()
    gdf = gdf[["iso3", "geometry"]].dissolve(by="iso3", as_index=False)
    gdf = gdf[gdf.geometry.notnull()].copy()
    gdf["rid"] = np.arange(1, len(gdf) + 1, dtype=np.int32)

    with rasterio.open(TEMPLATE_TIF) as tmpl:
        gdf2 = gdf.to_crs(tmpl.crs)
        shapes = [(geom, int(rid)) for geom, rid in zip(gdf2.geometry, gdf2["rid"]) if geom is not None]
        rid_arr = rasterize(
            shapes=shapes,
            out_shape=(tmpl.height, tmpl.width),
            transform=tmpl.transform,
            fill=0,
            dtype="int32",
            all_touched=False,
        )

        prof = tmpl.profile.copy()
        # nodata=None: rid 0 means "no country", a value, not the template's no-data.
        prof.update(driver="GTiff", dtype="int32", count=1, compress="deflate", tiled=True, bigtiff="IF_SAFER",
                    nodata=None)

        out_rid_tif.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_rid_tif, "w", **prof) as dst:
            dst.set_band_description(1, "country_id")
            dst.write(rid_arr.astype(np.int32), 1)

    out_meta_csv.parent.mkdir(parents=True, exist_ok=True)
    gdf[["rid", "iso3"]].to_csv(out_meta_csv, index=False)
    print(f"[COUNTRY] wrote: {out_rid_tif}")
    print(f"[COUNTRY] wrote: {out_meta_csv}")
    return str(out_rid_tif), str(out_meta_csv)


def ensure_country_rid() -> Tuple[str, str]:
    if COUNTRY_RID_TIF and COUNTRY_META_CSV and Path(COUNTRY_RID_TIF).exists() and Path(COUNTRY_META_CSV).exists():
        return COUNTRY_RID_TIF, COUNTRY_META_CSV
    return build_country_rid_from_shp(OUT_DIR / "country_id_1km.tif", OUT_DIR / "country_id_1km_meta.csv")


# Main

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_country_rid()
    print("\n[OK] 01_country_raster done ->", OUT_DIR)


if __name__ == "__main__":
    main()
