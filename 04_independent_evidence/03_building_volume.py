#!/usr/bin/env python3
"""
03_building_volume — national WSF3D built-up volume density, building fraction and height
per ADM0 unit, area-weighted (ED 5 / ST19 input).

Units and country units:
  * built-up volume as a density, m3 per m2: 18_wsf3d_to_1km divides the 1-km
    mean native volume by the native pixel's ground area (a volume in m3 per
    native pixel would scale with cos(lat) x the TanDEM-X factor k);
  * building fraction 0-1;
  * building height in m;
  * the ADM0 units of the 02_urban_land_by_country 1-km cache (a null WB_A3 falls back to ISO_A3,
    so Haiti and Iraq have rows); wb_a3 holds the canonical World Bank code.

Inputs
  <wsf3d-dir>/WSF3D_BVdensity_m3_per_m2__toTemplate.tif,
  <wsf3d-dir>/WSF3D_BF_fraction__toTemplate.tif,
  <wsf3d-dir>/WSF3D_BH_m__toTemplate.tif        (18_wsf3d_to_1km.py, template grid)
  <cache-dir>/ent_id.npy, row_area_km2.npy, n_pixels.npy, land_area_km2.npy,
  rid_meta.csv                                   (02_urban_land_by_country ADM0 cache)

Output: one row per ADM0 unit
  wb_a3                        canonical WB code (pipeline_config.remap_wb_a3)
  wb_a3_shp                    code in the boundary file
  unit_name
  n_cells                      1-km cells of the unit
  n_cells_wsf                  cells with at least one WSF3D settlement pixel
                               ("settled cells"; they enter BV and BF)
  n_cells_bh                   cells with building height (BF > 0 and BH > 0)
  land_area_km2
  WSF3D_BV_density_m3_per_m2   built-up volume per m2 of settlement area:
                                 d_c = mean over the settlement pixels p of cell c
                                       of BV_p / a_p, where BV_p is the pixel's
                                       building volume (m3) and a_p its ground area
                                       (6378137 m sphere x cos(lat) x TanDEM-X k);
                                 country value = sum(A_c d_c) / sum(A_c) over the
                                 settled cells, A_c = 1-km cell area.
                               Pixels outside the WSF settlement mask and cells
                               without settlement do not enter it, so it is not
                               volume per m2 of country land.
  WSF3D_BF                     same cells and weights: building fraction (0-1) of
                               the settlement pixels
  WSF3D_BH_m                   A_c-weighted mean over the n_cells_bh cells of the
                               BF-weighted building height (m)
Values outside the physical units (BF > 1, BH > 1000 m, density > 1000 m3/m2)
stop the step: they mean a raster in other units (%, dm, m3 per pixel).

Building height is not capped. 719 of 28.1 million 1-km cells exceed 100 m
(maximum 542 m; 99.99th percentile 39 m), most likely single-pixel artefacts in
cells with little building cover.

Usage
  python 03_building_volume.py [--wsf3d-dir DIR] [--cache-dir DIR] [--out CSV]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from urban_land_projections import pipeline_config as cfg

# output column -> (raster, smallest valid value is exclusive, unit ceiling)
VARIABLES = {
    "WSF3D_BV_density_m3_per_m2": ("WSF3D_BVdensity_m3_per_m2__toTemplate.tif", False, 1000.0),
    "WSF3D_BF": ("WSF3D_BF_fraction__toTemplate.tif", False, 1.0),
    "WSF3D_BH_m": ("WSF3D_BH_m__toTemplate.tif", True, 1000.0),
}
COUNT_COLUMNS = {"WSF3D_BV_density_m3_per_m2": "n_cells_wsf", "WSF3D_BH_m": "n_cells_bh"}
ROWS_PER_BLOCK = 256
UNIT_TOL = 1e-6

DEFAULT_CACHE = Path(cfg.OUT_ROOT) / "03_country_series" / "_cache" / "ADM0"
DEFAULT_OUT = Path(cfg.OUT_ROOT) / "04_independent_evidence" / "building_volume_by_country.csv"


def _check_grid(path: Path, template) -> None:
    with rasterio.open(path) as src:
        same = (src.shape == template.shape
                and np.allclose(tuple(src.transform)[:6], tuple(template.transform)[:6],
                                rtol=0, atol=1e-12))
    if not same:
        raise ValueError(f"{path.name} is not on the template grid {template.name}")


def accumulate(path: Path, ent_id: np.ndarray, row_area: np.ndarray, n_units: int,
               exclusive_min: bool, ceiling: float):
    """Per-unit sums of A_c x value, A_c and cell counts over valid cells."""
    num = np.zeros(n_units)
    den = np.zeros(n_units)
    cnt = np.zeros(n_units, dtype=np.int64)
    with rasterio.open(path) as src:
        nodata = src.nodata
        for r0 in range(0, src.height, ROWS_PER_BLOCK):
            r1 = min(r0 + ROWS_PER_BLOCK, src.height)
            eid = np.asarray(ent_id[r0:r1])
            if not (eid > 0).any():
                continue
            val = src.read(1, window=((r0, r1), (0, src.width))).astype(np.float64)
            ok = (eid > 0) & np.isfinite(val)
            if nodata is not None:
                ok &= val != nodata
            ok &= (val > 0) if exclusive_min else (val >= 0)
            if not ok.any():
                continue
            vmax = val[ok].max()
            if vmax > ceiling * (1 + UNIT_TOL):
                raise ValueError(f"{path.name}: value {vmax:g} > {ceiling:g}; the raster is "
                                 "not in the expected units (a % / dm / m3-per-pixel file?)")
            wt = np.broadcast_to(row_area[r0:r1, None], eid.shape)[ok]
            ids = eid[ok]
            num += np.bincount(ids, weights=wt * val[ok], minlength=n_units)
            den += np.bincount(ids, weights=wt, minlength=n_units)
            cnt += np.bincount(ids, minlength=n_units)
    return num, den, cnt


def run(wsf3d_dir, cache_dir, template_tif, out_csv) -> pd.DataFrame:
    wsf3d_dir, cache_dir, out_csv = Path(wsf3d_dir), Path(cache_dir), Path(out_csv)
    meta = pd.read_csv(cache_dir / "rid_meta.csv")
    canon = cfg.remap_wb_a3(meta["wb_a3"].astype(str))
    if canon.duplicated().any():
        raise ValueError(f"duplicate wb_a3 after remap: {sorted(canon[canon.duplicated()])}")
    ent_id = np.load(cache_dir / "ent_id.npy", mmap_mode="r")
    row_area = np.load(cache_dir / "row_area_km2.npy")
    n_pixels = np.load(cache_dir / "n_pixels.npy")
    land_area = np.load(cache_dir / "land_area_km2.npy")
    n_units = int(meta["rid"].max()) + 1
    with rasterio.open(template_tif) as tmpl:
        if tmpl.shape != ent_id.shape:
            raise ValueError(f"cache grid {ent_id.shape} != template grid {tmpl.shape}")
        for raster, _, _ in VARIABLES.values():
            _check_grid(wsf3d_dir / raster, tmpl)

    rid = meta["rid"].to_numpy()
    table = pd.DataFrame({
        "wb_a3": canon.to_numpy(), "wb_a3_shp": meta["wb_a3"].to_numpy(),
        "unit_name": meta["unit_name"].to_numpy(),
        "n_cells": n_pixels[rid], "n_cells_wsf": 0, "n_cells_bh": 0,
        "land_area_km2": land_area[rid]})
    for col, (raster, exclusive_min, ceiling) in VARIABLES.items():
        print(f"  {raster} ...", flush=True)
        num, den, cnt = accumulate(wsf3d_dir / raster, ent_id, row_area, n_units,
                                   exclusive_min, ceiling)
        with np.errstate(invalid="ignore", divide="ignore"):
            table[col] = np.where(den[rid] > 0, num[rid] / den[rid], np.nan)
        if col in COUNT_COLUMNS:
            table[COUNT_COLUMNS[col]] = cnt[rid]
    table = table.sort_values("wb_a3").reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    print(f"[OUT] {out_csv} ({len(table)} units, "
          f"{table['WSF3D_BV_density_m3_per_m2'].notna().sum()} with WSF3D data)")
    return table


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="WSF3D built form per ADM0 unit")
    ap.add_argument("--wsf3d-dir", default=str(cfg.WSF3D_DIR),
                    help="folder with the 18_wsf3d_to_1km outputs")
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE), help="02_urban_land_by_country ADM0 cache")
    ap.add_argument("--template", default=cfg.TEMPLATE_TIF)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)
    if not (Path(args.cache_dir) / "ent_id.npy").exists():
        raise SystemExit(f"no ADM0 cache in {args.cache_dir}: run 02_urban_land_by_country first")
    run(args.wsf3d_dir, args.cache_dir, args.template, args.out)


if __name__ == "__main__":
    main()
