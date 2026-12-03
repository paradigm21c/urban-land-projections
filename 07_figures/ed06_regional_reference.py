"""
Extended Data Fig. 6 — Regional reference products report higher urban land
fractions than the global satellite-product median.

Two panels compare regional reference products with the median of the six
adopted satellite products (CANONICAL_CURRENT_PRODUCTS) on the same valid
1-km cells:

    (a) Urban land fraction (%) by year, satellite median and regional
        reference, for the conterminous United States (NLCD, 1999-2021),
        mainland China (CLCD, selected years 2000-2021) and European
        Functional Urban Areas (Urban Atlas, 2012, 2018, 2021).
    (b) Reference-year offset, satellite median minus regional reference,
        per region.

Denominator matching
--------------------
Reference coverage differs from country-mean: NLCD is CONUS-only,
CLCD is China-mainland-only, Urban Atlas covers only Functional Urban
Areas, not full country area. Satellite products are therefore aggregated
over the same valid pixels the reference reports. All three panels use one
rule:

    The reference raster (NLCD band of the year / CLCD / UA) defines the
    valid mask inside the region box. Every satellite product is read on
    exactly the same 1-km cells, with zeros kept (product nodata=0 means
    "no urban"), and every regional mean (reference and products) is
    area-weighted by cos(latitude).

    USA panel
        NLCD valid pixels = the conterminous United States, including the
        US Great Lakes waters that NLCD maps (zero-urban cells for every
        product). The 02_urban_land_by_country country fractions are not
        used: their denominator is the whole USA including Alaska and
        Hawaii, which NLCD does not cover.

    China panel
        CLCD raster defines the valid mask (China mainland).

    Europe panel
        UA raster defines the valid mask per year (FUA footprint, 10_urban_atlas_to_1km).
        UA 2006 excluded: the ingested 2006 raster has 0 valid pixels.

Product-year rule
-----------------
Each year's median uses only the canonical products observed in that exact
year, in all three panels. Bands that are not observations do not count
(pipeline_config.CURRENT_PRODUCT_OBSERVED_YEARS: GISD30 forward-filled
years, C3S zero-filled years), and no product is carried to its nearest
band (e.g. WSF 2015 for 2021). n_products per year is in the companion
CSV. Panel b pairs each reference value with the median of the same year.

Grid alignment
--------------
Each raster's window is computed on its own grid with ROUNDED offsets and
checked to cover the same cells as the reference window. GISA and ESRI
store a pixel size of 0.008333333333333337 deg, so floored rowcol()
windows would start one row and one column early.

Class-definition asymmetry (documented in ingest scripts)
---------------------------------------------------------
    NLCD  : classes {22,23,24} binary -> 1km fraction (09_nlcd_to_1km)
        Developed Low/Med/High intensity. Over-weights class 22
        (20-49% sealed) since the 30m binary -> 1km average counts
        partial-sealed pixels at full weight.

    UA    : 12 classes (10_urban_atlas_to_1km): urban fabric 11100-11300 plus
        industrial/commercial/public (12100), roads (12210, 12220),
        railways (12230), ports (12300) and airports (12400), so that
        non-residential sealed surfaces count as in the satellite
        built-up products (Methods). The fabric classes include 11240
        "Very low density (<10% sealing)" and 11230 "Low density
        (10-30%)", which over-weights low-intensity fabric relative to
        physical built-up area. Excluding the transport classes or
        weighting fabric by sealing degree lowers the offset
        (Supplementary Note 3).

    CLCD  : class {8} Impervious only (12_clcd_to_1km)
        Tight definition, closest to GHSL/GISA "built-up"; the China
        offset is the smallest of the three.

The offsets therefore reflect class definitions, not only satellite
measurement error.

Outputs
-------
07_figures/extended_data/ed06_regional_reference.{jpg,pdf}
07_figures/source_data/ed06_regional_reference.csv  (tidy: region, year,
    source, value_pct, q25, q75, n_products)
"""
from __future__ import annotations

import os
import re
import sys
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import rasterio
import rasterio.windows
from rasterio.windows import Window
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path

from urban_land_projections.figstyle._style import (
    apply_nature_style, DOUBLE_COL, nature_axes, save_fig,
    add_panel_label,
    NAT_BLUE, NAT_VERMILLION,
)
from urban_land_projections.paths import ensure_dir
from urban_land_projections import pipeline_config as cfg
from urban_land_projections.pipeline_config import (
    DATA_ROOT, CURRENT_PRODUCTS, OBS_END_YEAR, CURRENT_PRODUCT_OBSERVED_YEARS,
)

DATA = str(DATA_ROOT)

# Precomputed-cache fallback. The raw CLCD / Urban Atlas / satellite rasters
# (<DATA_ROOT>/{15_CLCD,14_UrbanAtlas,01_Current}) are large and are not
# deposited. A run on the raw rasters writes this cache; a run with only the
# cache reads it back and renders the same figure. The cache is the tidy
# per-(region, year, source) companion CSV of this figure.
CACHE_CSV = (Path(cfg.FIGURE_DATA_DIR)
             / "ed06_regional_reference.csv")
CACHE_COLS = ["region", "year", "source", "value_pct",
              "q25", "q75", "n_products"]
SAT_COLS = ["year", "median", "q25", "q75", "n_products"]

# ── Config ────────────────────────────────────────────────
# OBS_PRODUCTS: the canonical 6-product subset (pipeline_config).
from urban_land_projections.pipeline_config import CANONICAL_CURRENT_PRODUCTS as OBS_PRODUCTS

REGIONS = {
    "USA":    dict(lat=(24.5, 49.5), lon=(-125.0, -66.5)),
    "China":  dict(lat=(18.0, 54.0), lon=(73.0, 136.0)),
    "Europe": dict(lat=(34.0, 72.0), lon=(-25.0, 45.0)),
}

# Reference years, up to OBS_END_YEAR
NLCD_YEARS = [y for y in range(1999, 2025)       # Annual NLCD 1999-2024
              if y <= OBS_END_YEAR]
CLCD_YEARS = [y for y in (2000, 2005, 2010, 2015, 2018, 2020, 2021, 2022)
              if y <= OBS_END_YEAR]
UA_YEARS   = [y for y in (2012, 2018, 2021)   # 2006 excluded: 0 valid pixels
              if y <= OBS_END_YEAR]

# Unified y-axis range covering all three regions
Y_MIN, Y_MAX = 0.0, 7.0


class RefGrid(NamedTuple):
    """The reference window's cells: every product must be read on these."""
    bounds: tuple            # (left, bottom, right, top) in degrees
    shape: tuple             # (rows, cols)
    row_weights: np.ndarray  # cos(latitude) of each row centre (cell area)


# ── Raster helpers ────────────────────────────────────────
def _region_window(src, bbox):
    """Window of `bbox` on this raster's grid, offsets rounded to the nearest cell edge.

    rasterio's rowcol() floors, so a raster whose stored pixel size is a hair
    above 1/120 deg (GISA, ESRI: 0.008333333333333337) gets a window one row
    and one column early. Rounding gives every raster on the
    template grid the template offsets.
    """
    inv = ~src.transform
    c_left, r_top = inv * (bbox["lon"][0], bbox["lat"][1])
    c_right, r_bot = inv * (bbox["lon"][1], bbox["lat"][0])
    r_top, r_bot, c_left, c_right = (
        int(round(v)) for v in (r_top, r_bot, c_left, c_right))
    if r_top < 0 or c_left < 0 or r_bot > src.height or c_right > src.width:
        raise ValueError(f"{src.name}: region {bbox} is not inside the raster")
    return Window(c_left, r_top, c_right - c_left, r_bot - r_top)


def _check_same_cells(src, win, ref: RefGrid) -> None:
    """Raise unless `win` on `src` covers exactly the reference cells."""
    bounds = rasterio.windows.bounds(win, src.transform)
    tol = 1e-3 * abs(src.transform.a)
    shape = (int(win.height), int(win.width))
    if shape != tuple(ref.shape) or max(
            abs(a - b) for a, b in zip(bounds, ref.bounds)) > tol:
        raise ValueError(
            f"{src.name}: window {shape} at {bounds} does not cover the "
            f"reference cells {tuple(ref.shape)} at {ref.bounds}")


def _row_weights(src, win) -> np.ndarray:
    """cos(latitude) of each window row centre: relative area of a 1-km cell."""
    rows = win.row_off + np.arange(int(win.height)) + 0.5
    lat = src.transform.f + rows * src.transform.e
    return np.cos(np.deg2rad(lat))


def _area_mean_pct(data: np.ndarray, mask: np.ndarray,
                   row_weights: np.ndarray) -> float:
    """Area-weighted mean (%) of `data` over the finite cells of `mask`."""
    ok = mask & np.isfinite(data)
    den = float(ok.sum(axis=1) @ row_weights)
    if den <= 0:
        return np.nan
    num = float(np.where(ok, data, 0.0).sum(axis=1) @ row_weights)
    return 100.0 * num / den


def _band_years(src) -> list[int | None]:
    years: list[int | None] = []
    for d in (src.descriptions or [None] * src.count):
        m = re.search(r"(\d{4})", str(d)) if d else None
        years.append(int(m.group(1)) if m else None)
    return years


def _observed_band(src, product: str, year: int) -> int | None:
    """1-based band holding `product`'s observation of exactly `year`, else None.

    Bands that are not observations (CURRENT_PRODUCT_OBSERVED_YEARS) do not
    count, and no nearest-year substitute is used.
    """
    observed = CURRENT_PRODUCT_OBSERVED_YEARS.get(product)
    if observed is not None and year not in observed:
        return None
    years = _band_years(src)
    return years.index(year) + 1 if year in years else None


def _read_and_clean(
    src, band: int, win,
    *,
    encoding: str = "auto",
    drop_zero_as_nodata: bool = True,
):
    """Read a band and return a float32 array of urban land fractions in [0, 1].

    Parameters
    ----------
    encoding : {"auto", "int10000", "fraction"}, default "auto"
        How to interpret on-disk values.
        - "int10000"  — raw integer 0..10000 (always divide by 10000).
        - "fraction"  — already in [0, 1] (no scaling).
        - "auto"      — infer from dtype: integer dtype -> divide by 10000,
                        float dtype with any value > 1.5 -> divide by 10000
                        (fallback for float rasters that are actually scaled
                        encodings), otherwise treat as fraction.

        The dtype is checked first because a 0..10000 integer window whose
        maximum is 0 or 1 (e.g. Sahara) would otherwise read as a fraction.
    drop_zero_as_nodata : bool, default True
        If True, pixels exactly equal to ``src.nodata`` become NaN. Set False
        for satellite products where nodata=0 conflicts with legitimate
        "no urban here" zero values; the caller is expected to supply an
        external valid mask in that case.
    """
    data = src.read(band, window=win).astype(np.float32)
    nd = src.nodata
    if nd is not None and drop_zero_as_nodata:
        data[data == nd] = np.nan

    if encoding == "int10000":
        data = data / 10000.0
    elif encoding == "auto":
        src_dt = src.dtypes[band - 1]
        if np.issubdtype(src_dt, np.integer):
            data = data / 10000.0
        elif np.isfinite(data).any() and np.nanmax(data) > 1.5:
            data = data / 10000.0
    # "fraction" -> no scaling

    data[(data < 0) | (data > 1)] = np.nan
    return data


def _read_reference(src, band: int, bbox: dict, encoding: str = "auto"):
    """Return (valid_mask, area-weighted mean %, RefGrid) for a reference band."""
    win = _region_window(src, bbox)
    data = _read_and_clean(src, band, win, encoding=encoding)
    ref = RefGrid(rasterio.windows.bounds(win, src.transform), data.shape,
                  _row_weights(src, win))
    valid = np.isfinite(data)
    if not valid.any():
        return valid, np.nan, ref
    return valid, _area_mean_pct(data, valid, ref.row_weights), ref


def _sat_products_masked(
    bbox: dict, valid_mask: np.ndarray, ref: RefGrid, target_year: int,
) -> dict:
    """For each canonical product observed in `target_year`, the area-weighted
    mean (%) over `valid_mask` on the reference cells. Returns {product: pct}.

    `drop_zero_as_nodata=False` because every satellite product in
    01_Current/ sets nodata=0, which collides with legitimate "no urban
    here" zero values. The `valid_mask` from the reference raster is
    what defines valid land, not the product nodata flag. Products with no
    observation in `target_year` are skipped (exact-year rule).
    """
    out: dict[str, float] = {}
    for pname in OBS_PRODUCTS:
        ppath = CURRENT_PRODUCTS.get(pname, "")
        if not ppath or not os.path.isfile(ppath):
            continue
        with rasterio.open(ppath) as src:
            bi = _observed_band(src, pname, target_year)
            if bi is None:
                continue
            win = _region_window(src, bbox)
            _check_same_cells(src, win, ref)
            data = _read_and_clean(
                src, bi, win,
                encoding="int10000",  # CURRENT_PRODUCTS = int 0..10000
                drop_zero_as_nodata=False,
            )
        val = _area_mean_pct(data, valid_mask, ref.row_weights)
        if np.isfinite(val):
            out[pname] = val
    return out


# ── Per-region trajectory builders ────────────────────────
def _trajectory_from_rasters(
    label: str, bbox: dict, years: list[int], read_ref,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reference and satellite-median series of one region.

    `read_ref(year)` returns (valid_mask, ref_pct, RefGrid), or None when
    that year's reference raster is absent.
    """
    sat_rows, gt_rows = [], []
    for year in years:
        ref = read_ref(year)
        if ref is None:
            continue
        mask, gt_val, grid = ref
        if not np.isfinite(gt_val):
            print(f"  {label} {year}: skipped (no valid pixels in mask)")
            continue
        gt_rows.append({"year": year, "gt": gt_val})
        sat_vals = _sat_products_masked(bbox, mask, grid, year)
        if not sat_vals:
            print(f"  {label} {year}: gt={gt_val:.2f}, no product observed in {year}")
            continue
        vals = list(sat_vals.values())
        sat_rows.append({
            "year":       year,
            "median":     float(np.median(vals)),
            "q25":        float(np.percentile(vals, 25)),
            "q75":        float(np.percentile(vals, 75)),
            "n_products": len(vals),
        })
        print(f"  {label} {year}: gt={gt_val:.2f} sat_med={sat_rows[-1]['median']:.2f} "
              f"n={len(vals)} ({', '.join(sorted(sat_vals))})")
    return (pd.DataFrame(sat_rows, columns=SAT_COLS),
            pd.DataFrame(gt_rows, columns=["year", "gt"]))


def _trajectory_usa(bbox: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """USA: the NLCD band of each year defines the mask (conterminous US)."""
    path = CURRENT_PRODUCTS.get("NLCD", "")

    def read_ref(year):
        if not path or not os.path.isfile(path):
            return None
        with rasterio.open(path) as src:
            bi = _observed_band(src, "NLCD", year)
            if bi is None:
                return None
            # NLCD is a CURRENT_PRODUCT — canonical int10000 encoding.
            return _read_reference(src, bi, bbox, encoding="int10000")

    return _trajectory_from_rasters("NLCD", bbox, NLCD_YEARS, read_ref)


def _trajectory_single_band(label: str, path_fmt: str, years: list[int],
                            bbox: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """China (CLCD) / Europe (UA): one single-band raster per year."""
    def read_ref(year):
        p = path_fmt.format(year=year)
        if not os.path.isfile(p):
            return None
        with rasterio.open(p) as src:
            return _read_reference(src, 1, bbox)

    return _trajectory_from_rasters(label, bbox, years, read_ref)


def _trajectory_china(bbox: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """China: CLCD defines the mask; satellite raster-reads use same mask."""
    return _trajectory_single_band(
        "CLCD", f"{DATA}/15_CLCD/CLCD_1km_{{year}}.tif", CLCD_YEARS, bbox)


def _trajectory_europe(bbox: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Europe: UA defines the mask per year (FUA coverage)."""
    return _trajectory_single_band(
        "UA", f"{DATA}/14_UrbanAtlas/UA_1km_{{year}}.tif", UA_YEARS, bbox)


def _paired_offsets(sat: pd.DataFrame, gt: pd.DataFrame) -> list[float]:
    """Satellite median minus reference, for the years both series report."""
    if not len(sat) or not len(gt):
        return []
    paired = gt.merge(sat[["year", "median"]], on="year", how="inner")
    return (paired["median"] - paired["gt"]).astype(float).tolist()


# ── Rendering ────────────────────────────────────────────
def render(
    usa_sat, usa_gt, chn_sat, chn_gt, eu_sat, eu_gt,
) -> str:
    """Two panels. a: trajectories of the three regions overlaid (colour =
    satellite median or reference; marker = region: circle US, triangle
    China, square Europe). b: per-region offset (satellite median minus
    reference) over the years both report, as points with a box (IQR) and
    the median.
    """
    apply_nature_style()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(DOUBLE_COL, DOUBLE_COL * 0.40))
    gs = fig.add_gridspec(1, 2, width_ratios=[3, 2], wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    SAT_COL = NAT_BLUE
    GT_COL = NAT_VERMILLION
    n_products = len(OBS_PRODUCTS)

    REGIONS_LIST = [
        ("US (CONUS)", "o", usa_sat, usa_gt),
        ("China",      "^", chn_sat, chn_gt),
        ("Europe",     "s", eu_sat,  eu_gt),
    ]

    # Panel b: per-year offset Delta = sat_median - regional_ref (same year)
    offsets = {region: _paired_offsets(sat, gt)
               for region, _m, sat, gt in REGIONS_LIST}

    ax_b.axhline(0, color="#444444", linewidth=0.5, zorder=1)

    rng = np.random.default_rng(seed=42)
    for i, (region, marker, _sat, _gt) in enumerate(REGIONS_LIST):
        deltas = np.asarray(offsets[region], dtype=float)
        if len(deltas) == 0:
            continue
        x_jit = i + rng.uniform(-0.13, 0.13, size=len(deltas))
        ax_b.scatter(
            x_jit, deltas,
            color="#5A5A5A", marker=marker, s=14,
            edgecolor="white", linewidth=0.35,
            alpha=0.8, zorder=4,
        )
        q25, q50, q75 = np.percentile(deltas, [25, 50, 75])
        print(f"  offset {region}: median {q50:+.3f} pp over {len(deltas)} years")
        ax_b.add_patch(Rectangle(
            (i - 0.22, q25), 0.44, q75 - q25,
            facecolor="white", edgecolor="#333333",
            linewidth=0.5, zorder=3,
        ))
        ax_b.plot([i - 0.24, i + 0.24], [q50, q50],
                  color="#222222", linewidth=1.0, zorder=5)
        ax_b.text(i + 0.30, q50, f"{q50:.2f}",
                  fontsize=5.5, color="#222222",
                  ha="left", va="center", zorder=6)

    ax_b.set_xticks(range(len(REGIONS_LIST)))
    ax_b.set_xticklabels([r[0] for r in REGIONS_LIST], fontsize=6)
    ax_b.set_ylabel(
        "Offset (percentage points)",
        fontsize=6,
    )
    # Default range, widened when an offset falls outside it (no clipped points)
    all_deltas = [d for v in offsets.values() for d in v]
    ax_b.set_ylim(min([-2.0] + [d - 0.25 for d in all_deltas]),
                  max([0.5] + [d + 0.25 for d in all_deltas]))
    ax_b.set_xlim(-0.55, 2.55)
    ax_b.tick_params(labelsize=5.5)
    nature_axes(ax_b)
    for s in ("top", "right"):
        ax_b.spines[s].set_visible(False)

    add_panel_label(ax_b, "b")

    # Panel a: raw trajectories, 3 regions overlay, shared axes
    for region, marker, sat, gt in REGIONS_LIST:
        if len(sat):
            ax_a.plot(
                sat["year"], sat["median"],
                color=SAT_COL, linewidth=1.0,
                marker=marker, markersize=3.8,
                markerfacecolor="white",
                markeredgecolor=SAT_COL, markeredgewidth=0.85,
                zorder=3,
            )
        if len(gt):
            ax_a.plot(
                gt["year"], gt["gt"],
                color=GT_COL, linewidth=1.0,
                marker=marker, markersize=4.2,
                markerfacecolor=GT_COL,
                markeredgecolor="white", markeredgewidth=0.4,
                zorder=4,
            )

    ax_a.set_xlabel("Year", fontsize=6)
    ax_a.set_ylabel("Urban land fraction (%)", fontsize=6)
    ax_a.set_xlim(1999, OBS_END_YEAR + 1)
    # Default range, raised when a plotted value exceeds it (no clipped series)
    y_top = max([Y_MAX]
                + [float(sat["median"].max()) for _r, _m, sat, _g in REGIONS_LIST if len(sat)]
                + [float(gt["gt"].max()) for _r, _m, _s, gt in REGIONS_LIST if len(gt)])
    ax_a.set_ylim(Y_MIN, Y_MAX if y_top <= Y_MAX else float(np.ceil(y_top + 0.5)))
    ax_a.tick_params(labelsize=5.5)
    nature_axes(ax_a)
    for s in ("top", "right"):
        ax_a.spines[s].set_visible(False)

    add_panel_label(ax_a, "a")

    # Legend in the upper left of panel a: 2 series (colour = satellite
    # median / reference) and 3 region markers.
    series_handles = [
        Line2D([0], [0], color=SAT_COL, linewidth=1.0,
               marker="o", markersize=3.8, markerfacecolor="white",
               markeredgecolor=SAT_COL, markeredgewidth=0.85,
               # exact-year rule: 2-6 products per year (n in the CSV)
               label=f"Global-product median (up to {n_products} products)"),
        Line2D([0], [0], color=GT_COL, linewidth=1.0,
               marker="o", markersize=4.2, markerfacecolor=GT_COL,
               markeredgecolor="white", markeredgewidth=0.4,
               label="Regional reference"),
    ]
    region_handles = [
        Line2D([0], [0], color="none", linewidth=0,
               marker=m, markersize=4.2, markerfacecolor="#666666",
               markeredgecolor="white", markeredgewidth=0.4,
               label=name)
        for name, m in [("US (CONUS)", "o"), ("China", "^"), ("Europe", "s")]
    ]
    ax_a.legend(
        handles=series_handles + region_handles,
        loc="upper left", bbox_to_anchor=(0.04, 0.99),
        ncol=1, frameon=False,
        fontsize=5.2, handletextpad=0.4, labelspacing=0.30,
        handlelength=1.4,
    )

    plt.tight_layout()
    return save_fig(fig, "ed06_regional_reference.jpg", is_ed=True)


# ── Cache (precomputed-fallback) round-trip ───────────────
# The figure's six per-region frames (sat + gt) serialise to / from one tidy
# table. `_frames_to_tidy` is the single source for both the companion CSV and
# the cache; `_tidy_to_frames` is its exact inverse, reconstructing the frames
# `render` consumes so the cache path is visually identical to the raw path.
_REF_NAMES = {"USA": "NLCD", "China": "CLCD", "Europe": "UrbanAtlas"}


def _frames_to_tidy(frames: dict) -> pd.DataFrame:
    rows = []
    for region in ("USA", "China", "Europe"):
        sat, gt = frames[region]
        for _, r in sat.iterrows():
            rows.append({
                "region": region, "year": int(r["year"]),
                "source": "sat_median", "value_pct": r["median"],
                "q25": r["q25"], "q75": r["q75"],
                "n_products": int(r["n_products"]),
            })
        for _, r in gt.iterrows():
            rows.append({
                "region": region, "year": int(r["year"]),
                "source": _REF_NAMES[region], "value_pct": r["gt"],
                "q25": np.nan, "q75": np.nan, "n_products": np.nan,
            })
    return pd.DataFrame(rows, columns=CACHE_COLS)


def _tidy_to_frames(tidy: pd.DataFrame) -> dict:
    frames = {}
    for region in ("USA", "China", "Europe"):
        sub = tidy[tidy["region"] == region]
        s = sub[sub["source"] == "sat_median"]
        sat = pd.DataFrame({
            "year": s["year"].astype(int).values,
            "median": s["value_pct"].values,
            "q25": s["q25"].values,
            "q75": s["q75"].values,
            "n_products": s["n_products"].fillna(0).astype(int).values,
        })
        g = sub[sub["source"] == _REF_NAMES[region]]
        gt = pd.DataFrame({
            "year": g["year"].astype(int).values,
            "gt": g["value_pct"].values,
        })
        frames[region] = (sat, gt)
    return frames


def _load_from_raw() -> dict | None:
    """Build the six frames from the NLCD, CLCD and Urban Atlas rasters and
    the satellite rasters.

    Returns the frames only when all three regions have reference and
    satellite data; returns None when the raw inputs are absent, so a
    partial figure is never rendered.
    """
    print("\n[USA] NLCD rasters + satellite raster-read under NLCD (CONUS) mask")
    usa_sat, usa_gt = _trajectory_usa(REGIONS["USA"])

    print("\n[China] CLCD rasters + satellite raster-read under CLCD mask")
    chn_sat, chn_gt = _trajectory_china(REGIONS["China"])

    print("\n[Europe] UA rasters + satellite raster-read under UA mask")
    eu_sat, eu_gt = _trajectory_europe(REGIONS["Europe"])

    frames = {
        "USA": (usa_sat, usa_gt),
        "China": (chn_sat, chn_gt),
        "Europe": (eu_sat, eu_gt),
    }
    complete = all(len(sat) and len(gt) for sat, gt in frames.values())
    if not complete:
        miss = [r for r, (sat, gt) in frames.items()
                if not (len(sat) and len(gt))]
        print(f"  [raw] incomplete — no ground-truth/satellite data for: "
              f"{', '.join(miss)}")
        return None
    return frames


def _load_from_cache() -> dict | None:
    if not CACHE_CSV.is_file():
        return None
    print(f"Reading precomputed cache: {CACHE_CSV}")
    tidy = pd.read_csv(CACHE_CSV)
    missing = [c for c in CACHE_COLS if c not in tidy.columns]
    if missing:
        raise RuntimeError(
            f"Cache {CACHE_CSV} is malformed (missing columns {missing}); "
            f"expected {CACHE_COLS}.")
    return _tidy_to_frames(tidy)


# ── Main ──────────────────────────────────────────────────
def main() -> None:
    apply_nature_style()

    frames = _load_from_raw()
    from_raw = frames is not None
    if frames is None:
        frames = _load_from_cache()
    if frames is None:
        raise RuntimeError(
            "ED06 has no inputs to render. Provide EITHER the raw rasters "
            f"(NLCD {CURRENT_PRODUCTS.get('NLCD', '')}; CLCD rasters under "
            f"{DATA}/15_CLCD/; Urban Atlas rasters under {DATA}/14_UrbanAtlas/; "
            "satellite products under "
            f"{DATA}/01_Current/) OR the precomputed cache {CACHE_CSV}. "
            "Neither was found — refusing to save a degraded figure.")

    print("\nRendering figure...")
    out = render(
        frames["USA"][0], frames["USA"][1],
        frames["China"][0], frames["China"][1],
        frames["Europe"][0], frames["Europe"][1],
    )
    print(f"Saved: {out}")

    # Source data = the cache in 07_figures/source_data, written only when
    # freshly read from raw (a cache-only run re-renders from the same file).
    if from_raw:
        ensure_dir(os.path.dirname(str(CACHE_CSV)))
        _frames_to_tidy(frames).to_csv(CACHE_CSV, index=False)
        print(f"Wrote cache: {CACHE_CSV}")


if __name__ == "__main__":
    main()
