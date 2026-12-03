#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Köppen-Geiger climate zone grouping.
Remaps KG 30-class raster (KG_HISTORICAL) to 5 main zones; assigns area-weighted dominant zone per ADM0; merges with income × urban grouping.
Inputs: pipeline_config KG_HISTORICAL/KG_MAIN_ZONES/KG_ZONE_ID, WB ADM0 shapefile, income_urbanization_groups_2024.csv (01_income_urbanization_groups), or income_urbanization_groups_2021.csv (01_income_urbanization_groups --year 2021) for --vintage 2021.
Outputs (OUT_DIR): climate_zone_1km.tif, climate_zone_codes.csv, country_climate_zone.csv, country_groups.csv (2024) or country_groups_2021.csv (--vintage 2021: the SI 4 grouping sensitivity read by 02_group_trajectories --grouping-vintage 2021, one row per country code). Steps 1-3 are shared by both vintages.

The climate table has one row per country code, on the same unit as the
ADM0 trajectories (02_urban_land_by_country: polygons dissolved by WB_A3, ISO_A3 where WB_A3 is
null), with codes remapped by ANCHOR_TO_WB to the grouping-CSV codes. A
country made of several polygons gets the area-weighted zone fractions of their
union, so it has one row in the 3-way table.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling

from urban_land_projections.pipeline_config import (
    DATA_ROOT, GROUPING_DIR, OUT_ROOT, TEMPLATE_TIF,
    KG_HISTORICAL, KG_MAIN_ZONES, KG_ZONE_ID,
    remap_wb_a3,
)

# Paths and settings

_DATA = str(DATA_ROOT)

ADM0_SHP = rf"{_DATA}/03_Boundary_data/01_WorldBank/World Bank Official Boundaries - Admin 0/WB_GAD_ADM0.shp"
GROUPING_CSV = Path(GROUPING_DIR) / "income_urbanization_groups_2024.csv"
GROUPING_CSV_2021 = GROUPING_CSV.with_name("income_urbanization_groups_2021.csv")
AREA_TIF = rf"{_DATA}/00_Grid/PixelArea_km2_WorldCover_1km_4326.tif"

# Under pipeline_config.OUT_ROOT, where 02_group_trajectories and 01_country_table read
OUT_DIR = Path(OUT_ROOT) / "02_groupings"

SKIP_IF_EXISTS = True
BLOCK = 1024

EARTH_RADIUS_M = 6_371_008.8


# Helpers

def _read_matched(path: str, tmpl_path: str) -> np.ndarray:
    """Read band-1; warp to template grid if shapes/transform differ."""
    with rasterio.open(path) as src:
        with rasterio.open(tmpl_path) as tmpl:
            if (src.width != tmpl.width or src.height != tmpl.height
                    or src.transform != tmpl.transform):
                with WarpedVRT(src, crs=tmpl.crs, transform=tmpl.transform,
                               width=tmpl.width, height=tmpl.height,
                               resampling=Resampling.nearest) as vrt:
                    return vrt.read(1)
            return src.read(1)


def _row_pixel_area_km2(transform, height: int) -> np.ndarray:
    dlon = transform.a
    dlat = -transform.e
    lat_top = transform.f
    rows = np.arange(height, dtype=np.float64)
    lat_c = lat_top - (rows + 0.5) * dlat
    dlon_rad = np.deg2rad(dlon)
    dlat_rad = np.deg2rad(dlat)
    phi = np.deg2rad(lat_c)
    term = np.sin(phi + dlat_rad / 2.0) - np.sin(phi - dlat_rad / 2.0)
    area_m2 = (EARTH_RADIUS_M ** 2) * dlon_rad * term
    return (np.abs(area_m2) / 1e6).astype(np.float64)


# Step 1-2: Remap 30 classes → 5 main zones, write raster

def make_mainzone_raster(out_tif: Path) -> np.ndarray:
    """Remap KG 30-class raster to 5 main zones and write output TIF."""
    if SKIP_IF_EXISTS and out_tif.exists():
        print(f"  [SKIP] {out_tif.name} exists")
        with rasterio.open(str(out_tif)) as src:
            return src.read(1)

    print(f"  Reading {KG_HISTORICAL} ...")
    kg30 = _read_matched(KG_HISTORICAL, TEMPLATE_TIF)

    # Build lookup table: class code → zone ID (1-5)
    lut = np.zeros(256, dtype=np.uint8)
    for cls_code, zone_name in KG_MAIN_ZONES.items():
        lut[cls_code] = KG_ZONE_ID[zone_name]

    mainzone = lut[kg30.astype(np.uint8)]
    print(f"  Zone distribution: {dict(zip(*np.unique(mainzone, return_counts=True)))}")

    with rasterio.open(TEMPLATE_TIF) as tmpl:
        profile = tmpl.profile.copy()
    profile.update(dtype="uint8", count=1, compress="deflate",
                   nodata=0, tiled=True, blockxsize=512, blockysize=512)

    out_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(str(out_tif), "w", **profile) as dst:
        dst.write(mainzone, 1)
        dst.set_band_description(1, "KG_mainzone: 1=A_Tropical 2=B_Arid 3=C_Temperate 4=D_Cold 5=E_Polar")
    print(f"  [OUT] {out_tif.name}")
    return mainzone


# Step 3: Dominant KG zone per country

_NULL_CODES = {"", "nan", "None", "none", "<NA>"}
ZONE_NAMES: List[str] = sorted(KG_ZONE_ID, key=KG_ZONE_ID.get)   # zone id 1..5


def unit_codes(gdf: pd.DataFrame) -> pd.Series:
    """Country code of each ADM0 polygon, on the ADM0 trajectory unit.

    02_urban_land_by_country dissolves ADM0 polygons by WB_A3, using ISO_A3 where WB_A3 is null
    (Haiti, Iraq), so France includes GUF/REU/GLP/MTQ/MYT and Finland includes
    Aland. The codes are then remapped with ANCHOR_TO_WB (ADO->AND, DRC->COD,
    ROM->ROU, TMP->TLS, WBG->PSE) to the codes the grouping CSV uses.
    """
    cols = {c.upper(): c for c in gdf.columns}
    if "WB_A3" not in cols:
        raise ValueError(f"ADM0 shapefile has no WB_A3 column: {list(gdf.columns)}")
    # fillna first: with pandas 3 strings astype(str) keeps NaN
    codes = gdf[cols["WB_A3"]].fillna("").astype(str).str.strip()
    if "ISO_A3" in cols:
        iso = gdf[cols["ISO_A3"]].fillna("").astype(str).str.strip()
        codes = codes.where(~codes.isin(_NULL_CODES), iso)
    return remap_wb_a3(codes)


def summarise_zone_areas(polys: pd.DataFrame) -> pd.DataFrame:
    """One row per country code from per-polygon KG zone areas.

    `polys` has one row per polygon: wb_a3, country and area_<zone> (km2) for
    every zone in ZONE_NAMES. The zone areas of a country's polygons are
    summed before the dominant zone is chosen, so a mainland with islands or
    exclaves gets the fractions of the union. The name is taken from the largest polygon. A code with no
    zone area keeps an empty zone, id 0 and fraction 0.
    """
    area_cols = [f"area_{z}" for z in ZONE_NAMES]
    totals = polys[area_cols].sum(axis=1)
    names = (polys.assign(_total=totals)
             .sort_values("_total", ascending=False, kind="mergesort")
             .groupby("wb_a3", sort=False)["country"].first())
    areas = polys.groupby("wb_a3", sort=False)[area_cols].sum()

    rows: List[Dict] = []
    for code, zone_areas in areas.iterrows():
        vals = zone_areas.to_numpy(dtype=np.float64)
        total = float(vals.sum())
        rec: Dict = {"wb_a3": code, "country": names[code]}
        if total <= 0:
            rec.update(kg_dominant_zone="", kg_dominant_zone_id=0,
                       kg_dominant_frac=0.0, kg_total_area_km2=0.0)
            rows.append(rec)
            continue
        dom = int(np.argmax(vals))
        rec.update(
            kg_dominant_zone=ZONE_NAMES[dom],
            kg_dominant_zone_id=KG_ZONE_ID[ZONE_NAMES[dom]],
            kg_dominant_frac=round(float(vals[dom] / total), 4),
            kg_total_area_km2=round(total, 1),
        )
        for zone, area in zip(ZONE_NAMES, vals):
            rec[f"kg_frac_{zone}"] = round(float(area / total), 4)
        rows.append(rec)
    return pd.DataFrame(rows)


def dominant_zone_per_adm0(mainzone: np.ndarray, out_csv: Path) -> pd.DataFrame:
    """Area-weighted dominant KG zone per country code (one row per code)."""
    if SKIP_IF_EXISTS and out_csv.exists():
        cached = pd.read_csv(str(out_csv))
        if not cached["wb_a3"].duplicated().any():
            print(f"  [SKIP] {out_csv.name} exists")
            return cached
        print(f"  [STALE] {out_csv.name} repeats country codes "
              f"({len(cached)} rows, {cached['wb_a3'].nunique()} codes); recomputing")

    import geopandas as gpd
    from rasterio.features import rasterize as rio_rasterize

    gdf = gpd.read_file(ADM0_SHP)
    gdf["_rid"] = range(1, len(gdf) + 1)
    n_rid = len(gdf)

    col_name = next((c for c in gdf.columns if c.upper() in ("WB_NAME", "NAME_0", "NAM_0")), None)

    with rasterio.open(TEMPLATE_TIF) as tmpl:
        H, W = tmpl.height, tmpl.width
        transform = tmpl.transform
        row_area = _row_pixel_area_km2(transform, H)

    shapes = [(geom, rid) for geom, rid in zip(gdf.geometry, gdf["_rid"])]
    rid_arr = rio_rasterize(shapes, out_shape=(H, W),
                            transform=transform, fill=0, dtype="int32")

    n_zones = len(ZONE_NAMES)
    # Accumulate area per (polygon rid, zone); every rid has a row, also a
    # polygon too small to cover any pixel centre.
    zone_area = np.zeros((n_rid + 1, n_zones + 1), dtype=np.float64)

    for row_start in range(0, H, BLOCK):
        row_end = min(row_start + BLOCK, H)
        rid_block = rid_arr[row_start:row_end, :]
        mz_block = mainzone[row_start:row_end, :]
        mask = (rid_block > 0) & (mz_block > 0)
        if not np.any(mask):
            continue
        rows_local = np.arange(row_start, row_end)
        area_2d = np.broadcast_to(row_area[rows_local][:, None], rid_block.shape)
        for z in range(1, n_zones + 1):
            zm = mask & (mz_block == z)
            if np.any(zm):
                zone_area[:, z] += np.bincount(
                    rid_block[zm].ravel(),
                    weights=area_2d[zm].ravel(),
                    minlength=n_rid + 1,
                )

    rids = gdf["_rid"].to_numpy()
    polys = pd.DataFrame({
        "wb_a3": unit_codes(gdf).to_numpy(),
        "country": gdf[col_name].astype(str).to_numpy() if col_name else "",
    })
    for z, zone in enumerate(ZONE_NAMES, start=1):
        polys[f"area_{zone}"] = zone_area[rids, z]
    df = summarise_zone_areas(polys)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(str(out_csv), index=False)
    n_poly = polys["wb_a3"].value_counts()
    multi = ", ".join(f"{c}({n})" for c, n in n_poly[n_poly > 1].items())
    print(f"  [OUT] {out_csv.name}: {len(df)} country codes from {len(polys)} polygons"
          f" (several polygons: {multi or 'none'})")

    # Summary
    vc = df["kg_dominant_zone"].value_counts()
    print(f"  Dominant zone counts:\n{vc.to_string()}")
    return df


# Step 4: 3-way cross-tab (income × urban × climate)

# Group labels as 01_income_urbanization_groups writes them; anything else in the grouping CSV
# is an input error.
INCOME_LABELS = {"Low_income", "LowerMiddle_income", "UpperMiddle_income", "High_income"}
URBAN_LABELS = {"Low_urban", "LowerMid_urban", "UpperMid_urban", "High_urban"}
VINTAGES = (2024, 2021)


def grouping_csv(vintage: int) -> Path:
    """01_income_urbanization_groups income x urban grouping for a classification vintage."""
    if vintage == 2024:
        return GROUPING_CSV
    if vintage == 2021:
        return GROUPING_CSV_2021
    raise ValueError(f"no grouping vintage {vintage}; expected one of {VINTAGES}")


def three_way_name(vintage: int) -> str:
    """3-way grouping file of a vintage (the name 02_group_trajectories reads)."""
    grouping_csv(vintage)
    return "country_groups.csv" if vintage == 2024 else f"country_groups_{vintage}.csv"


def _check_grouping(grp: pd.DataFrame, source: Path) -> None:
    """Fail loudly on a grouping table that cannot give one clean row per code."""
    dup = grp.loc[grp["wb_a3"].duplicated(), "wb_a3"].tolist()
    if dup:
        raise ValueError(f"{source.name}: duplicate country codes {dup}")
    for col, allowed in (("income_group", INCOME_LABELS), ("urban_group", URBAN_LABELS)):
        if col not in grp.columns:
            continue
        bad = grp.loc[grp[col].notna() & ~grp[col].isin(allowed), ["wb_a3", col]]
        if len(bad):
            raise ValueError(
                f"{source.name}: unexpected {col} values "
                f"{bad.to_dict('records')}; regenerate it with 01_income_urbanization_groups first.")


def cross_tab_3way(kg_df: pd.DataFrame, out_csv: Path,
                   grouping_csv: Path | None = None) -> pd.DataFrame:
    """Merge KG dominant zone with income × urban grouping → 3-way CSV.

    Always rebuilt (a CSV merge): a cached copy could pair a new grouping
    CSV with an old climate table. One row per grouping code.
    """
    source = GROUPING_CSV if grouping_csv is None else Path(grouping_csv)
    if not source.exists():
        print(f"  [WARN] Grouping CSV not found: {source}")
        print("         Run 02_groupings/01_income_urbanization_groups.py first.")
        return pd.DataFrame()

    grp = pd.read_csv(str(source))

    # Normalise column names
    col_map = {}
    for c in grp.columns:
        cl = c.lower()
        if cl == "countrycode":
            col_map[c] = "wb_a3"
        elif cl == "incomegroup":
            col_map[c] = "income_group"
        elif cl.startswith("urbgroup"):
            col_map[c] = "urban_group"
        elif cl == "income_urb_group":
            col_map[c] = "income_urb_group"
    grp = grp.rename(columns=col_map)
    _check_grouping(grp, source)

    # Merge on wb_a3: one climate row per code on both sides
    kg_slim = kg_df[["wb_a3", "kg_dominant_zone", "kg_dominant_zone_id", "kg_dominant_frac"]].copy()
    merged = grp.merge(kg_slim, on="wb_a3", how="left", validate="one_to_one")

    # Build 3-way label
    if "income_group" in merged.columns and "urban_group" in merged.columns:
        merged["group_3way"] = (
            merged["income_group"].astype(str) + "__"
            + merged["urban_group"].astype(str) + "__"
            + merged["kg_dominant_zone"].fillna("").astype(str)
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(str(out_csv), index=False)
    print(f"  [OUT] {out_csv.name}: {len(merged)} countries")

    # Cross-tab summary
    if "income_group" in merged.columns:
        ct = pd.crosstab(merged["income_group"], merged["kg_dominant_zone"])
        print(f"\n  Income × Climate cross-tab:\n{ct.to_string()}")

    return merged


# Main

def main(vintage: int = 2024) -> None:
    source = grouping_csv(vintage)
    if not source.exists():
        raise FileNotFoundError(f"{source} not found; run 01_income_urbanization_groups --year {vintage} first")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"Köppen-Geiger climate zone grouping [grouping vintage {vintage}]")
    print("=" * 60)

    # Step 1-2: Main zone raster
    mainzone_tif = OUT_DIR / "climate_zone_1km.tif"
    mainzone = make_mainzone_raster(mainzone_tif)

    # Label mapping CSV
    label_csv = OUT_DIR / "climate_zone_codes.csv"
    if not label_csv.exists():
        pd.DataFrame([
            {"zone_id": v, "zone_label": k}
            for k, v in KG_ZONE_ID.items()
        ]).to_csv(str(label_csv), index=False)
        print(f"  [OUT] {label_csv.name}")

    # Step 3: Dominant zone per ADM0
    kg_csv = OUT_DIR / "country_climate_zone.csv"
    kg_df = dominant_zone_per_adm0(mainzone, kg_csv)

    # Step 4: 3-way cross-tab
    cross_csv = OUT_DIR / three_way_name(vintage)
    cross_tab_3way(kg_df, cross_csv, grouping_csv=source)

    print("\nDone.")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--vintage", type=int, default=None, choices=VINTAGES,
                    help="Income/urban grouping vintage: 2024 (main) or 2021 (SI 4); "
                         "default: both, one after the other")
    args = ap.parse_args()
    for vintage in (VINTAGES if args.vintage is None else (args.vintage,)):
        main(vintage=vintage)
