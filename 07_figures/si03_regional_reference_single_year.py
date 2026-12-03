"""
Supplementary Fig. 3 — Single-year benchmarking against regional reference
products (CLCD, Urban Atlas, NLCD).

Compares regional reference products against 9 global satellite products
(the CURRENT_PRODUCTS except NLCD, which is the USA reference, and ESRI 10 m,
whose urban estimates are about twice the ensemble median) and the SSP2
projection stacks:
  - China CLCD class 8 impervious (2020, 30m → 1km)
  - EU Urban Atlas (2021, vector → 1km)
  - NLCD (USA, 2020)

Layout (double-column, 1×3):
  (a) Bar: mean bias per product — China (CLCD 2020)
  (b) Bar: mean bias per product — Europe (UA 2021)
  (c) Bar: mean bias per product — USA (NLCD 2020)

Metric
  Valid cells are defined by the reference alone (its non-nodata cells in the
  region box). Product zeros are KEPT: the 01_Current products and the
  02_Future stacks store nodata=0, which collides with real "no urban" zeros,
  so it is not used as a mask (projections are decoded with
  pipeline_utils.decode_future and forecast_stack_nodata). Each bar is the
  MEAN bias (product − reference, percentage points) over the matched cells
  (reference valid and product finite), area-weighted by cos(latitude): the
  product's regional offset. mae_pp is the area-weighted mean absolute
  difference and r the (unweighted) pixel correlation over the same cells.
  Every raster is read on the reference's cells (rounded window offsets,
  checked against the reference window; see _region_window). Binary/LULC projection
  families (pipeline_config.BINARY_FAMILIES, including CHEN) are
  marked † and left out of the projection-median line.

Data:
  - <DATA_ROOT>/15_CLCD/CLCD_1km_{year}.tif
  - <DATA_ROOT>/14_UrbanAtlas/UA_1km_{year}.tif
  - <DATA_ROOT>/01_Current/*.tif (satellite products + NLCD)
  - <DATA_ROOT>/02_Future/*SSP2*.tif
"""
import matplotlib
matplotlib.use("Agg")

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from typing import NamedTuple

import numpy as np
import pandas as pd
import rasterio
import rasterio.windows
from rasterio.windows import Window
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from pathlib import Path

from urban_land_projections.figstyle._style import (apply_nature_style, DOUBLE_COL, DPI,
                    add_panel_label, save_fig, placeholder, nature_axes,
                    bottom_legend,
                    NAT_BLUE, NAT_ORANGE, NAT_VERMILLION)
from urban_land_projections.paths import _FIG, fig_dir, ensure_dir
from urban_land_projections import pipeline_config as cfg
from urban_land_projections.pipeline_config import DATA_ROOT, CURRENT_PRODUCTS, FUTURE_PRODUCTS, infer_future_mode, is_binary_product
from urban_land_projections.pipeline_utils import decode_int10000, decode_future, forecast_stack_nodata

# Precomputed-cache fallback. The raw CLCD / Urban Atlas / NLCD / satellite /
# SSP2-projection rasters are large and are not deposited. A run on the
# rasters writes this cache (the per-product mean-bias table the bar panels
# use); a run with only the cache reads it back and renders the same figure.
CACHE_CSV = (Path(cfg.FIGURE_DATA_DIR)
             / "si03_product_bias.csv")
CACHE_COLS = ["region", "product", "type", "binary",
              "mean_bias_pp", "mae_pp", "n_pixels", "r"]

# ── Configuration ────────────────────────────────────────────────────

# Regional bounding boxes (EPSG:4326)
REGIONS = {
    "China": {"lat": (18.0, 54.0), "lon": (73.0, 136.0),
              "ref_path": str(DATA_ROOT / "15_CLCD" / "CLCD_1km_2020.tif"),
              "ref_year": 2020, "ref_name": "CLCD", "ref_scale": 1.0,
              "ref_nodata": -9999},
    "Europe": {"lat": (34.0, 72.0), "lon": (-25.0, 45.0),
               "ref_path": str(DATA_ROOT / "14_UrbanAtlas" / "UA_1km_2021.tif"),
               "ref_year": 2021, "ref_name": "Urban Atlas", "ref_scale": 1.0,
               "ref_nodata": -9999},
    "USA": {"lat": (24.5, 49.5), "lon": (-125.0, -66.5),
            "ref_path": str(CURRENT_PRODUCTS.get("NLCD", "")),
            "ref_year": 2020, "ref_name": "NLCD", "ref_scale": 10000.0,
            "ref_nodata": None},
}

MIN_PIXELS = 100  # a product needs at least this many matched cells

# SSP2 projection products
SSP2_PRODUCTS = {k: v for k, v in FUTURE_PRODUCTS.items() if "SSP2" in k}

# Satellite products left out of the bars. NLCD is the USA *reference*
# (NLCD-vs-NLCD = trivial 0 bias) and has no China/Europe coverage. ESRI 10 m
# reports about twice the urban land area of the ensemble median.
EXCLUDED_PRODUCTS = ("NLCD", "ESRI")


class RefCells(NamedTuple):
    """The reference window's cells: every product is read on exactly these."""
    bounds: tuple            # (left, bottom, right, top) in degrees
    shape: tuple             # (rows, cols)
    row_weights: np.ndarray  # cos(latitude) of each row centre (cell area)


# ── Helpers ──────────────────────────────────────────────────────────

def _region_window(src, lat_range, lon_range):
    """Window of a lat/lon box on this raster's grid, offsets rounded.

    rasterio's rowcol() floors, so a raster whose stored pixel size is a hair
    above 1/120 deg (GISA, ESRI: 0.008333333333333337) gets a window one row
    and one column early. Rounding gives every raster on the
    template grid the template offsets.
    """
    inv = ~src.transform
    c_left, r_top = inv * (lon_range[0], lat_range[1])
    c_right, r_bot = inv * (lon_range[1], lat_range[0])
    r_top, r_bot, c_left, c_right = (
        int(round(v)) for v in (r_top, r_bot, c_left, c_right))
    if r_top < 0 or c_left < 0 or r_bot > src.height or c_right > src.width:
        raise ValueError(f"{src.name}: box {lat_range}/{lon_range} is not inside the raster")
    return Window(c_left, r_top, c_right - c_left, r_bot - r_top)


def _check_same_cells(src, win, ref_cells: RefCells) -> None:
    """Raise unless `win` on `src` covers exactly the reference cells."""
    bounds = rasterio.windows.bounds(win, src.transform)
    tol = 1e-3 * abs(src.transform.a)
    shape = (int(win.height), int(win.width))
    if shape != tuple(ref_cells.shape) or max(
            abs(a - b) for a, b in zip(bounds, ref_cells.bounds)) > tol:
        raise ValueError(
            f"{src.name}: window {shape} at {bounds} does not cover the "
            f"reference cells {tuple(ref_cells.shape)} at {ref_cells.bounds}")


def _row_weights(src, win) -> np.ndarray:
    """cos(latitude) of each window row centre: relative area of a 1-km cell."""
    rows = win.row_off + np.arange(int(win.height)) + 0.5
    lat = src.transform.f + rows * src.transform.e
    return np.cos(np.deg2rad(lat))


def _read_on_ref_cells(src, band_idx, region_cfg, ref_cells: RefCells):
    """Raw values of one band on exactly the reference cells."""
    win = _region_window(src, region_cfg["lat"], region_cfg["lon"])
    _check_same_cells(src, win, ref_cells)
    return src.read(band_idx, window=win)


def _observation_products():
    """(name, path) of the satellite products compared with the references."""
    return [(name, path) for name, path in sorted(CURRENT_PRODUCTS.items())
            if name not in EXCLUDED_PRODUCTS]


def _median_biases(results):
    """The dashed-line medians: (observation, continuous projection) mean bias.

    Binary/LULC projection families are left out of the projection median; a
    median is None when its product set is empty.
    """
    obs = [r["mean_bias_pp"] for r in results
           if r.get("type", "observation") == "observation"]
    fct = [r["mean_bias_pp"] for r in results
           if r.get("type") == "forecast" and not r.get("binary", False)]
    return (float(np.median(obs)) if obs else None,
            float(np.median(fct)) if fct else None)


def _band_years(src):
    """Extract year list from band descriptions."""
    import re
    years = []
    for i in range(src.count):
        desc = src.descriptions[i] or ""
        m = re.search(r'(\d{4})', desc)
        years.append(int(m.group(1)) if m else None)
    return years


def _read_region(src, band_idx, region_cfg, ref_cells: RefCells):
    """Read one satellite-product band as urban land fraction 0-1, zeros KEPT.

    The 01_Current products store int 0..10000 with nodata=0; that value is a
    real "no urban" zero, so it is not masked. Validity comes from
    the reference mask.
    """
    return decode_int10000(_read_on_ref_cells(src, band_idx, region_cfg, ref_cells))


def _read_forecast_band(src, band_idx, region_cfg, ref_cells: RefCells, product_name):
    """Read a projection band and convert to urban land fraction 0-1 (zeros kept)."""
    raw = _read_on_ref_cells(src, band_idx, region_cfg, ref_cells)
    mode = infer_future_mode(product_name)
    return decode_future(raw, mode, nodata=forecast_stack_nodata(src.nodata))


def _matched_stats(ref, prod, row_weights):
    """Bias statistics of `prod` vs `ref` over the matched cells.

    Matched cells: reference valid and product finite. Returns None when
    fewer than MIN_PIXELS cells match. mean_bias_pp / mae_pp are
    area-weighted (cos latitude); r is the unweighted pixel correlation.
    """
    both = np.isfinite(ref) & np.isfinite(prod) & (ref >= 0)
    n = int(both.sum())
    if n < MIN_PIXELS:
        return None
    w = np.broadcast_to(row_weights[:, None], ref.shape)[both]
    diff = prod[both].astype(np.float64) - ref[both].astype(np.float64)
    w_sum = float(w.sum())
    return {
        "mean_bias_pp": 100.0 * float((w * diff).sum()) / w_sum,
        "mae_pp": 100.0 * float((w * np.abs(diff)).sum()) / w_sum,
        "n_pixels": n,
        "r": float(np.corrcoef(ref[both], prod[both])[0, 1]),
    }


def load_reference(region_cfg):
    """Load regional reference product at 1km.

    Returns (data, RefCells), or (None, None) when the raster is absent.
    """
    path = region_cfg["ref_path"]
    if not path or not os.path.isfile(path):
        return None, None

    with rasterio.open(path) as src:
        win = _region_window(src, region_cfg["lat"], region_cfg["lon"])
        if region_cfg["ref_name"] == "NLCD":
            # NLCD is multi-band
            years = _band_years(src)
            target = region_cfg["ref_year"]
            bi = (years.index(target) + 1) if target in years else 1
            data = src.read(bi, window=win).astype(np.float32)
        else:
            # CLCD / UA: single band, full template grid
            data = src.read(1, window=win).astype(np.float32)
        ref_cells = RefCells(rasterio.windows.bounds(win, src.transform),
                             data.shape, _row_weights(src, win))

        nd = region_cfg["ref_nodata"]
        if nd is not None:
            data[data == nd] = np.nan
        if src.nodata is not None:
            data[data == src.nodata] = np.nan

        scale = region_cfg["ref_scale"]
        if scale != 1.0:
            data = data / scale

        data[(data < 0) | (data > 1)] = np.nan
        return data, ref_cells


def compute_biases(region_name, region_cfg):
    """Compute per-product bias against regional reference (obs + projection)."""
    ref_data, ref_cells = load_reference(region_cfg)
    if ref_data is None:
        print(f"  {region_name}: reference not available")
        return None

    ref_valid = np.isfinite(ref_data) & (ref_data >= 0)
    n_valid = ref_valid.sum()
    print(f"  {region_name}: {n_valid:,} valid ref pixels, "
          f"mean ref urban land fraction = {ref_data[ref_valid].mean():.4f}")

    target_year = region_cfg["ref_year"]
    results = []

    # ── Satellite observation products (NLCD and ESRI excluded) ──
    for pname, ppath in _observation_products():
        if not os.path.isfile(ppath):
            continue
        with rasterio.open(ppath) as src:
            years = _band_years(src)
            bi = 1
            if target_year in years:
                bi = years.index(target_year) + 1
            else:
                diffs = [abs(y - target_year) for y in years if y is not None]
                if diffs:
                    bi = diffs.index(min(diffs)) + 1
            pdata = _read_region(src, bi, region_cfg, ref_cells)

        stats = _matched_stats(ref_data, pdata, ref_cells.row_weights)
        if stats is None:
            continue
        results.append({"product": pname, "type": "observation", **stats})

    # ── SSP2 projection products ──
    for pname, ppath in sorted(SSP2_PRODUCTS.items()):
        if not os.path.isfile(ppath):
            continue
        with rasterio.open(ppath) as src:
            years = _band_years(src)
            bi = 1
            if target_year in years:
                bi = years.index(target_year) + 1
            else:
                valid_years = [y for y in years if y is not None]
                if valid_years:
                    diffs = [abs(y - target_year) for y in valid_years]
                    bi = valid_years.index(valid_years[diffs.index(min(diffs))]) + 1
                    # Skip if closest year is >5 years away
                    if min(diffs) > 5:
                        continue
            pdata = _read_forecast_band(src, bi, region_cfg, ref_cells, pname)

        stats = _matched_stats(ref_data, pdata, ref_cells.row_weights)
        if stats is None:
            continue
        # Short name: CHEN_SSP2 instead of full path
        short = pname.split("_")[0] + "_SSP2"
        results.append({
            "product": short, "type": "forecast",
            "binary": is_binary_product(short),
            **stats,
        })

    print(f"  → {sum(1 for r in results if r['type']=='observation')} obs + "
          f"{sum(1 for r in results if r['type']=='forecast')} projection products")
    for r in results:
        print(f"    {r['product']:<14s} {r['type']:<11s} mean bias {r['mean_bias_pp']:+6.2f} pp  "
              f"MAE {r['mae_pp']:5.2f}  r {r['r']:.3f}  n {r['n_pixels']:,}")
    return results


# ── Panel renderers ──────────────────────────────────────────────────

def _panel_bias_bars(ax, results, region_name, ref_name, panel_label):
    """Bar chart: mean bias (pp) per product, obs vs projection colored."""
    nature_axes(ax)

    if results is None:
        placeholder(ax, f"{ref_name} not available")
        add_panel_label(ax, panel_label, y=1.12)
        return

    results = sorted(results, key=lambda x: x["mean_bias_pp"])
    names = [r["product"] for r in results]
    biases = [r["mean_bias_pp"] for r in results]
    types = [r.get("type", "observation") for r in results]
    binaries = [r.get("binary", False) for r in results]

    # Colour: blue = observation, orange = projection; † in the tick label =
    # binary or land-cover-class encoding.
    colors = [NAT_BLUE if t == "observation" else NAT_ORANGE for t in types]
    y_pos = np.arange(len(names))

    # Clip display values to ±X_CLIP_PP; outliers labelled at edge
    X_CLIP_PP = 12.0
    biases_clipped = [max(-X_CLIP_PP, min(X_CLIP_PP, b)) for b in biases]
    overflow = [(i, b) for i, b in enumerate(biases) if abs(b) > X_CLIP_PP]

    ax.barh(y_pos, biases_clipped, color=colors, edgecolor="#444",
            linewidth=0.3, height=0.7)
    label_names = [f"{n}†" if b else n for n, b in zip(names, binaries)]

    # In-panel numeric bias label per bar (non-clipped values only;
    # clipped outliers get their own arrow label below).
    for i, b in enumerate(biases):
        if abs(b) > X_CLIP_PP:
            continue
        pad = 0.30
        x_pos = b + (pad if b >= 0 else -pad)
        ax.text(x_pos, i, f"{b:+.1f}",
                fontsize=5.0, color="#333",
                ha=("left" if b >= 0 else "right"), va="center")

    ax.axvline(0, color="#333", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(label_names, fontsize=5)
    ax.set_xlabel("Mean bias (pp)", fontsize=7)
    ax.set_xlim(-X_CLIP_PP - 0.5, X_CLIP_PP + 0.5)
    ax.set_title(region_name, fontsize=7)

    # Annotate clipped outlier values at axis edge
    for i, b in overflow:
        edge_x = X_CLIP_PP - 0.5 if b > 0 else -X_CLIP_PP + 0.5
        ha = "right" if b > 0 else "left"
        ax.text(edge_x, i, f"{b:+.0f}→" if b < 0 else f"→{b:+.0f}",
                fontsize=5, color=NAT_VERMILLION, ha=ha, va="center")

    # Separate medians — exclude binary products from projection median
    med_obs, med_fct = _median_biases(results)
    if med_obs is not None:
        ax.axvline(med_obs, color=NAT_BLUE, linewidth=0.5, linestyle="--")
    if med_fct is not None:
        ax.axvline(med_fct, color=NAT_ORANGE, linewidth=0.5, linestyle="--")

    # Legend: shared, drawn in main().

    add_panel_label(ax, panel_label, y=1.12)


# ── Cache (precomputed-fallback) round-trip ───────────────────────────
# `all_results` is {region: [per-product dict] | None}. It serialises to one
# tidy table and back; the inverse reconstructs exactly what `_panel_bias_bars`
# consumes so the cache path is visually identical to the raw path.
def _results_to_tidy(all_results: dict) -> pd.DataFrame:
    rows = []
    for region, results in all_results.items():
        if not results:
            continue
        for r in results:
            rows.append({
                "region": region,
                "product": r["product"],
                "type": r.get("type", "observation"),
                "binary": bool(r.get("binary", False)),
                "mean_bias_pp": r["mean_bias_pp"],
                "mae_pp": r.get("mae_pp", np.nan),
                "n_pixels": r.get("n_pixels", np.nan),
                "r": r.get("r", np.nan),
            })
    return pd.DataFrame(rows, columns=CACHE_COLS)


def _tidy_to_results(tidy) -> dict:
    out = {region: [] for region in REGIONS}
    for _, row in tidy.iterrows():
        out.setdefault(row["region"], []).append({
            "product": row["product"],
            "type": row["type"],
            "binary": bool(row["binary"]),
            "mean_bias_pp": float(row["mean_bias_pp"]),
            "mae_pp": float(row["mae_pp"]),
            "n_pixels": (int(row["n_pixels"])
                         if np.isfinite(row["n_pixels"]) else 0),
            "r": float(row["r"]),
        })
    # A region with no rows in the cache stays None (nothing to render).
    return {region: (out.get(region) or None) for region in REGIONS}


def _compute_all_from_raw() -> dict | None:
    """Compute per-region biases from the raw rasters.

    Returns the results only when every region's reference raster was found
    and produced products; returns None otherwise, so a "reference not
    available" placeholder panel is never rendered.
    """
    all_results = {}
    for region_name, region_cfg in REGIONS.items():
        print(f"\n[{region_name}]")
        all_results[region_name] = compute_biases(region_name, region_cfg)
    complete = all(bool(v) for v in all_results.values())
    if not complete:
        miss = [r for r, v in all_results.items() if not v]
        print(f"  [raw] reference/products unavailable for: "
              f"{', '.join(miss)}")
        return None
    return all_results


def _load_all_from_cache() -> dict | None:
    if not CACHE_CSV.is_file():
        return None
    print(f"Reading precomputed cache: {CACHE_CSV}")
    tidy = pd.read_csv(CACHE_CSV)
    missing = [c for c in CACHE_COLS if c not in tidy.columns]
    if missing:
        raise RuntimeError(
            f"Cache {CACHE_CSV} is malformed (missing columns {missing}); "
            f"expected {CACHE_COLS}.")
    # Rows of EXCLUDED_PRODUCTS are dropped so the figure does not depend on
    # what the cache holds.
    return _tidy_to_results(tidy[~tidy["product"].isin(EXCLUDED_PRODUCTS)])


# ── Main ─────────────────────────────────────────────────────────────

def main():
    os.environ.setdefault("PAPER_SCOPE", "ed")
    apply_nature_style()

    print("=" * 60)
    print("Supplementary Fig. 3: single-year benchmarking against regional reference products")
    print("=" * 60)

    # Inputs: raw rasters preferred; precomputed cache fallback; else hard fail.
    all_results = _compute_all_from_raw()
    from_raw = all_results is not None
    if all_results is None:
        all_results = _load_all_from_cache()
    if all_results is None:
        clcd = REGIONS["China"]["ref_path"]
        ua = REGIONS["Europe"]["ref_path"]
        nlcd = REGIONS["USA"]["ref_path"]
        raise RuntimeError(
            "SI03 has no inputs to render. Provide EITHER the raw reference + "
            f"satellite rasters (China CLCD {clcd}; Europe Urban Atlas {ua}; "
            f"USA NLCD {nlcd}; satellite products under "
            f"{DATA_ROOT}/01_Current/) OR the precomputed cache {CACHE_CSV}. "
            "Neither was found — refusing to save a degraded figure.")

    # The dashed-line medians (quoted in the caption)
    for region_name, results in all_results.items():
        if not results:
            continue
        med_obs, med_fct = _median_biases(results)
        n_obs = sum(r.get("type", "observation") == "observation" for r in results)
        n_fct = sum(r.get("type") == "forecast" and not r.get("binary", False)
                    for r in results)
        obs_txt = "n/a" if med_obs is None else f"{med_obs:+.2f} pp"
        fct_txt = "n/a" if med_fct is None else f"{med_fct:+.2f} pp"
        print(f"  {region_name}: median bias {obs_txt} over {n_obs} observation "
              f"products, {fct_txt} over {n_fct} continuous projection products")

    # One row of three bias-bar panels: a China, b Europe, c USA.
    fig = plt.figure(figsize=(DOUBLE_COL, DOUBLE_COL * 0.42))
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.40,
                           left=0.105, right=0.985,
                           top=0.86, bottom=0.28)

    labels = ["a", "b", "c"]
    for i, (region_name, cfg) in enumerate(REGIONS.items()):
        ax = fig.add_subplot(gs[0, i])
        _panel_bias_bars(ax, all_results[region_name], region_name,
                         cfg["ref_name"], labels[i])

    # Shared bottom legend for the bar panels, including the dashed median
    # lines. Orange keys every projection bar, binary (†) ones too; only the
    # projection median leaves the binary products out, so only it says
    # "continuous".
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    shared_handles = [
        Patch(facecolor=NAT_BLUE,   label="Observation"),
        Patch(facecolor=NAT_ORANGE, label="Projection (SSP2)"),
        Patch(facecolor="white", edgecolor="white",
              label="† binary/LULC product"),
        Line2D([0], [0], color=NAT_BLUE, linewidth=0.8,
               linestyle="--", label="Observation median"),
        Line2D([0], [0], color=NAT_ORANGE, linewidth=0.8,
               linestyle="--", label="Continuous-projection median"),
    ]
    fig.legend(handles=shared_handles,
               loc="lower center", bbox_to_anchor=(0.5, 0.04),
               ncol=5, fontsize=5.5, frameon=False,
               handletextpad=0.4, columnspacing=1.5)

    # Save at fixed size without bbox_inches="tight", which would widen the
    # page past 183 mm by including the bottom legend; GridSpec margins set
    # the layout.
    ensure_dir(fig_dir("si"))
    base = "si03_regional_reference_single_year"
    for ext in ["pdf", "png"]:
        out = os.path.join(fig_dir("si"), f"{base}.{ext}")
        fig.savefig(out, dpi=DPI, facecolor="white")
        print(f"  Saved: {out}")
    plt.close(fig)

    # Write the cache only after a run on the raw rasters.
    if from_raw:
        ensure_dir(os.path.dirname(str(CACHE_CSV)))
        _results_to_tidy(all_results).to_csv(CACHE_CSV, index=False)
        print(f"  Wrote cache: {CACHE_CSV}")
    print("\nDone.")


if __name__ == "__main__":
    main()
