"""Night-time-light zonal helpers shared by the annual and monthly NTL steps."""
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import from_bounds

from urban_land_projections.pipeline_config import BOUNDARY_DIR, DATA_ROOT

TEMPLATE_TIF = Path(DATA_ROOT) / "Ref_WorldCover_1km_2021_2021.tif"
WB_ADM0_SHP = (Path(BOUNDARY_DIR) / "World Bank Official Boundaries - Admin 0"
               / "WB_GAD_ADM0.shp")
PIXEL_AREA_TIF = Path(DATA_ROOT) / "00_Grid" / "PixelArea_km2_WorldCover_1km_4326.tif"


def null_wb_a3_units(shp_path=WB_ADM0_SHP) -> dict:
    """ISO_A3 code -> geometry of the ADM0 polygons whose WB_A3 is null (Haiti
    and Iraq in WB_GAD_ADM0). When the country raster of 03_country_series has
    no unit for such a code, 01_night_lights_annual and 02_night_lights_monthly
    take its trajectory from these polygons, keyed on ISO_A3 as in
    02_urban_land_by_country."""
    import geopandas as gpd
    gdf = gpd.read_file(shp_path)
    wb = gdf["WB_A3"].astype(str).str.strip()
    sel = gdf[(gdf["WB_A3"].isna() | wb.isin(["", "None", "nan", "<NA>"]))
              & gdf["ISO_A3"].notna()].copy()
    if sel.crs is not None and sel.crs.to_epsg() != 4326:
        sel = sel.to_crs(epsg=4326)
    sel["iso"] = sel["ISO_A3"].astype(str).str.strip()
    return dict(sel.dissolve(by="iso").geometry.items())


def polygon_zonal_series(geom, rasters: List[Path], template_tif=TEMPLATE_TIF,
                         pixel_area_tif=PIXEL_AREA_TIF) -> Tuple[np.ndarray, np.ndarray]:
    """Area-weighted mean NTL inside one polygon for each raster, with the
    rules of _process_window (NTL < 0 or > 1e5 is missing): (means, areas)."""
    with rasterio.open(template_tif) as t:
        win = from_bounds(*geom.bounds, transform=t.transform).round_offsets().round_lengths()
        transform = t.window_transform(win)
    inside = rasterize([(geom, 1)], out_shape=(int(win.height), int(win.width)),
                       transform=transform, fill=0, all_touched=False,
                       dtype="uint8").astype(bool)
    with rasterio.open(pixel_area_tif) as src:
        area = src.read(1, window=win, masked=False).astype(np.float32)
    area[~np.isfinite(area)] = 0.0
    means, areas = [], []
    for path in rasters:
        with rasterio.open(path) as src:
            ntl = src.read(1, window=win, masked=False).astype(np.float32)
        ntl[ntl < 0] = np.nan
        ntl[ntl > 1e5] = np.nan
        ok = np.isfinite(ntl) & inside
        sa = float(area[ok].sum())
        means.append(float((ntl[ok] * area[ok]).sum() / sa) if sa > 0 else float("nan"))
        areas.append(sa)
    return np.array(means), np.array(areas)


def null_wb_a3_trajectory(known_codes, rasters, key: str, shp_path=WB_ADM0_SHP,
                          template_tif=TEMPLATE_TIF,
                          pixel_area_tif=PIXEL_AREA_TIF) -> pd.DataFrame:
    """Trajectory rows (rid -1) of the null-WB_A3 units not in `known_codes`.
    rasters: [(key value, path), ...]; key: "ntl_year" (01_night_lights_annual) or "decyr" (02_night_lights_monthly)."""
    rows = []
    for iso3, geom in null_wb_a3_units(shp_path).items():
        if iso3 in known_codes:
            continue
        means, areas = polygon_zonal_series(geom, [p for _, p in rasters],
                                            template_tif, pixel_area_tif)
        rows += [{"rid": -1, key: k, "mean_ntl_areawt": m, "land_area_km2": a, "wb_a3": iso3}
                 for (k, _), m, a in zip(rasters, means, areas) if a > 0]
    return pd.DataFrame(rows, columns=["rid", key, "mean_ntl_areawt", "land_area_km2", "wb_a3"])
