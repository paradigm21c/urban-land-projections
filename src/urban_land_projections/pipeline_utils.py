#!/usr/bin/env python3
"""
Shared pipeline utilities — functions used across multiple stages.

Raster band and window helpers, value decoders for satellite and projection
rasters, cell areas, ADM0 code and population helpers, and input checks.
"""
from __future__ import annotations

import re
from typing import Iterable, Iterator, List, Mapping, Optional

import numpy as np
import rasterio
from rasterio.windows import Window

_YEAR_RE = re.compile(r"(\d{4})")


def band_years(src: rasterio.DatasetReader) -> List[int]:
    """Extract year from each band description. Returns -1 for unparseable bands.

    The returned list has exactly src.count entries so that
    years[i-1] corresponds to rasterio band i (1-based).
    """
    years = []
    for i in range(1, src.count + 1):
        desc = src.descriptions[i - 1] or ""
        m = _YEAR_RE.search(desc)
        if m:
            years.append(int(m.group(1)))
        else:
            print(f"  [WARN] Band {i}: unparseable description '{desc}'")
            years.append(-1)
    return years


def decode_int10000(arr: np.ndarray, nodata: Optional[int] = None) -> np.ndarray:
    """Decode integer-scaled raster (0..10000) to float32 fraction (0..1).

    Negative values and values > 10000 are always NaN (outside the valid
    fractional range). If ``nodata`` is given, matching raw values are also
    set to NaN.

    Legitimate zero-urban pixels are preserved as 0.0 (NOT treated as
    nodata) so rural/ocean pixels survive for callers that rely on a
    ground-truth valid mask. Callers that want zeros masked must pass
    ``nodata=0`` explicitly.
    """
    out = arr.astype(np.float32)
    out[arr < 0] = np.nan
    out[arr > 10000] = np.nan
    if nodata is not None:
        out[arr == nodata] = np.nan
    out /= 10000.0
    return out


def decode_future(
    arr: np.ndarray,
    mode: str,
    nodata: Optional[int] = None,
) -> np.ndarray:
    """Decode a projection product raster to a float32 urban land fraction (0..1).

    Parameters
    ----------
    arr : ndarray
        Raw raster values.
    mode : str
        One of: "binary01", "isa100", "prob01", "scaled10000", "lulc:N"
        (where N is the integer class code for urban).
    nodata : int, optional
        Sentinel value marking invalid pixels; matching positions map to
        NaN. For ``lulc:N`` mode with integer inputs this is the only way
        to mask sentinels (0, 255, ...) — without it, nodata is silently
        treated as "non-urban 0.0". Float inputs always propagate NaN.
    """
    if mode.startswith("lulc:"):
        urban_class = int(mode.split(":")[1])
        out = np.where(arr == urban_class, 1.0, 0.0).astype(np.float32)
        if np.issubdtype(arr.dtype, np.floating):
            out[~np.isfinite(arr)] = np.nan
        if nodata is not None:
            out[arr == nodata] = np.nan
        return out
    out = arr.astype(np.float32)
    if nodata is not None:
        out[arr == nodata] = np.nan
    if mode == "binary01":
        out[(arr < 0) | (arr > 1)] = np.nan
    elif mode == "isa100":
        out /= 100.0
        out[(out < 0) | (out > 1)] = np.nan
    elif mode == "prob01":
        out[(out < 0) | (out > 1)] = np.nan
    elif mode == "scaled10000":
        out /= 10000.0
        out[(out < 0) | (out > 1)] = np.nan
    else:
        out[(out < 0) | (out > 1)] = np.nan
    return out


def forecast_stack_nodata(nodata: Optional[float]) -> Optional[float]:
    """Nodata value that is safe to pass to ``decode_future`` for a 1-km projection stack.

    The stacks in ``02_Future`` inherit ``nodata = 0`` from the WorldCover
    template (``06_projection_stacks``). That value collides with legitimate
    non-urban zeros in the binary01 / prob01 / isa100 families, so passing it
    through turns every non-urban pixel into NaN. Real invalid values are caught by
    ``decode_future``'s range checks, so a zero sentinel is dropped here.
    """
    if nodata is None:
        return None
    nd = float(nodata)
    if nd == 0.0:
        return None
    return nd


def nodata_as_int(nodata: Optional[float]) -> Optional[int]:
    """Integer form of a raster nodata value, or None when there is none.

    Float stacks can carry a non-finite nodata (the HUANG stacks use NaN).
    ``int(nan)`` raises, which would drop HUANG from 02_urban_land_by_country;
    a NaN or inf value never equals an integer pixel anyway, so it maps to None.
    """
    if nodata is None:
        return None
    value = float(nodata)
    if not np.isfinite(value):
        return None
    return int(value)


def raise_if_products_failed(errors: Mapping[str, str], context: str,
                             allow_partial: bool = False, hint: str = "") -> None:
    """Stop a trajectory run when any product failed.

    Merging the products that did succeed silently changes every ensemble
    median (a dropped family moves the SSP range). ``errors`` maps
    product -> error text. ``allow_partial=True`` only prints a warning and
    is meant for debug runs; ``hint`` is appended to the error message.
    """
    if not errors:
        return
    msg = f"{context}: {len(errors)} product(s) failed: {', '.join(sorted(errors))}"
    if allow_partial:
        print(f"[WARN] {msg} (partial run allowed)")
        return
    raise RuntimeError(f"{msg}." + (f" {hint}" if hint else ""))


def iter_windows(width: int, height: int, block: int) -> Iterator[Window]:
    """Generate rasterio Window objects for block-based tiling.

    Yields Window objects covering the full (height, width) extent
    in non-overlapping blocks of size `block`.
    """
    for row_off in range(0, height, block):
        h = min(block, height - row_off)
        for col_off in range(0, width, block):
            w = min(block, width - col_off)
            yield Window(col_off, row_off, w, h)


# Projection families delivered as a fraction of LAND area. 06_projection_stacks stacks them as a
# fraction of the whole cell and tags the stack FRACTION_OF="whole cell: ...";
# check_whole_cell_stack() refuses an untagged stack.
LAND_FRACTION_FAMILIES = ("GAO",)
WHOLE_CELL_TAG = "whole cell"


def check_whole_cell_stack(path, product: str) -> None:
    """Stop unless a land-fraction family's stack holds whole-cell fractions.

    An untagged GAO stack holds urban land over LAND area, as published;
    reading it as a fraction of the cell overstates GAO in coastal cells.
    Other families pass without a tag.
    """
    family = str(product).split("_", 1)[0].upper()
    if family not in LAND_FRACTION_FAMILIES:
        return
    with rasterio.open(path) as src:
        tag = src.tags().get("FRACTION_OF", "")
    if not tag.startswith(WHOLE_CELL_TAG):
        raise ValueError(
            f"{path}: this {family} stack is not tagged as a whole cell fraction "
            f"(FRACTION_OF={tag!r}); it still holds urban land over land area. "
            f"Rebuild it with 06_projection_stacks.py --products {family}.")


EARTH_RADIUS_M = 6371008.8


def row_pixel_area_km2(transform, height: int) -> np.ndarray:
    """Area (km2) of the cells in each row of a regular lat/lon grid, on a sphere.

    The same cell areas weight the ADM trajectories (02_urban_land_by_country) and the climate
    zones (02_climate_zones); 06_projection_stacks uses them to turn GAO's fraction of land area into a
    fraction of the whole cell.
    """
    dlon = transform.a
    dlat = -transform.e
    if dlon <= 0 or dlat <= 0:
        raise ValueError("Unexpected transform; expected positive dlon/dlat for regular lat/lon grid.")
    lat_c = transform.f - (np.arange(height, dtype=np.float64) + 0.5) * dlat
    phi = np.deg2rad(lat_c)
    dlat_rad = np.deg2rad(dlat)
    term = np.sin(phi + dlat_rad / 2.0) - np.sin(phi - dlat_rad / 2.0)
    area_m2 = (EARTH_RADIUS_M ** 2) * np.deg2rad(dlon) * term
    return (np.abs(area_m2) / 1e6).astype(np.float64)


def read_band1_matched(
    path: str,
    template_path: Optional[str] = None,
) -> np.ndarray:
    """Read band-1 from a raster, warping to template grid if dimensions mismatch.

    Parameters
    ----------
    path : str
        Path to the input raster.
    template_path : str, optional
        Path to the template raster. If provided and the input grid
        differs, the input is warped via WarpedVRT.

    Returns
    -------
    np.ndarray
        Float32 array of band-1 values.
    """
    from rasterio.vrt import WarpedVRT
    from rasterio.enums import Resampling

    with rasterio.open(path) as src:
        if template_path:
            with rasterio.open(template_path) as tmpl:
                if (src.width != tmpl.width or src.height != tmpl.height
                        or src.transform != tmpl.transform):
                    with WarpedVRT(src, crs=tmpl.crs, transform=tmpl.transform,
                                   width=tmpl.width, height=tmpl.height,
                                   resampling=Resampling.nearest) as vrt:
                        return vrt.read(1).astype(np.float32)
        return src.read(1).astype(np.float32)


_NULL_CODES = {"", "nan", "None", "none", "<NA>"}
POP_COLUMNS = ["wb_a3", "country", "pop_total"]


# A UTF-8 lead byte read as Latin-1 (U+00C2/U+00C3) followed by a
# continuation byte read as Latin-1 (U+0080-U+00BF): text encoded twice.
_DOUBLE_UTF8 = re.compile("[\u00c2\u00c3][\u0080-\u00bf]")


def repair_double_utf8(text):
    """Undo UTF-8 text that was encoded twice (its bytes read as Latin-1 and
    written as UTF-8 again), as in the names of the World Bank WB_GAD_ADM0.dbf:
    'C\u00c3\u00b4te d'Ivoire' -> "C\u00f4te d'Ivoire". Anything else (correct
    text, text outside Latin-1, non-strings) is returned unchanged."""
    if not isinstance(text, str) or not _DOUBLE_UTF8.search(text):
        return text
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def double_utf8_names(names: Iterable) -> List[str]:
    """The distinct names that still look encoded twice (see repair_double_utf8)."""
    return sorted({n for n in names if isinstance(n, str) and _DOUBLE_UTF8.search(n)})


def adm0_codes(gdf: "pd.DataFrame") -> "pd.Series":
    """Country code of each ADM0 polygon: WB_A3, or ISO_A3 where WB_A3 is null.

    Haiti and Iraq have no WB_A3 in the World Bank shapefile; 02_urban_land_by_country and 02_climate_zones
    key them on ISO_A3 in the same way. A polygon with neither code gets "".
    """
    import pandas as pd

    def clean(col: str) -> "pd.Series":
        if col not in gdf.columns:
            return pd.Series("", index=gdf.index)
        # fillna first: with pandas 3 strings astype(str) keeps NaN
        vals = gdf[col].fillna("").astype(str).str.strip()
        return vals.where(~vals.isin(_NULL_CODES), "")

    wb, iso = clean("WB_A3"), clean("ISO_A3")
    return wb.where(wb != "", iso)


def _pop_cache_is_current(df: "pd.DataFrame", codes: set) -> bool:
    """A cached ADM0 table is current if it has one row per code of the shapefile."""
    if not set(POP_COLUMNS) <= set(df.columns):
        return False
    cached = df["wb_a3"].fillna("").astype(str).str.strip()
    return (not cached.isin(_NULL_CODES).any() and not cached.duplicated().any()
            and set(cached) == codes)


def load_adm0_pop(
    template_path: str,
    adm0_shp: str,
    pop_tif: str,
    cache_csv: Optional[str] = None,
) -> "pd.DataFrame":
    """Total population per ADM0 country code from a GHS-POP raster.

    Returns one row per country code (columns wb_a3, country, pop_total): the
    polygons that share a code (France and its overseas departments, Finland
    and Aland, ...) are summed, the name is that of the most populous polygon,
    and polygons without a code are dropped. A cache_csv is reused only when it
    holds one row per code of the shapefile; any other cache (one row per
    polygon, or one without the ISO_A3 codes of Haiti and Iraq) is rebuilt.
    """
    import pandas as pd
    from pathlib import Path

    import geopandas as gpd

    if cache_csv and Path(cache_csv).exists():
        codes = set(adm0_codes(gpd.read_file(adm0_shp, ignore_geometry=True))) - {""}
        cached = pd.read_csv(cache_csv)
        if _pop_cache_is_current(cached, codes):
            return cached
        print(f"  [POP] Rebuilding stale ADM0 population cache "
              f"({len(cached)} rows for {len(codes)} codes): {cache_csv}")

    from rasterio.features import rasterize as rio_rasterize

    gdf = gpd.read_file(adm0_shp)
    gdf["_rid"] = range(1, len(gdf) + 1)

    with rasterio.open(template_path) as tmpl:
        H, W = tmpl.height, tmpl.width
        shapes = [(geom, rid) for geom, rid in zip(gdf.geometry, gdf["_rid"])]
        rid_arr = rio_rasterize(
            shapes, out_shape=(H, W),
            transform=tmpl.transform, fill=0, dtype="int32",
        )

    # Read population, warping to template grid if needed
    pop = read_band1_matched(pop_tif, template_path)
    pop[~np.isfinite(pop) | (pop < 0)] = 0.0

    # Vectorised per-country sum: single pass over the 19201 x 43201 grid
    # via bincount. _rid=0 is the background bucket.
    n_rid = int(gdf["_rid"].max()) + 1
    pop_by_rid = np.bincount(rid_arr.ravel(), weights=pop.ravel(), minlength=n_rid)

    name_col = next((c for c in ("NAM_0", "NAME_0") if c in gdf.columns), None)
    polys = pd.DataFrame({
        "wb_a3": adm0_codes(gdf).to_numpy(),
        "country": gdf[name_col].fillna("").astype(str).to_numpy() if name_col else "",
        "pop_total": pop_by_rid[gdf["_rid"].to_numpy()],
    })
    polys = polys[polys["wb_a3"] != ""]
    names = (polys.sort_values("pop_total", ascending=False, kind="mergesort")
             .groupby("wb_a3")["country"].first())
    df = polys.groupby("wb_a3", as_index=False)["pop_total"].sum()
    df.insert(1, "country", df["wb_a3"].map(names))
    if cache_csv:
        Path(cache_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_csv, index=False)
        print(f"  [POP] Cached ADM0 population: {cache_csv}")
    return df
