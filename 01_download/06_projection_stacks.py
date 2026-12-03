#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
06_projection_stacks — build the 1 km projection stacks (moved afterwards to <DATA_ROOT>/02_Future/).

Stacks the raw downloads of the CHEN, GAO, HE, HOU, LI and ZHANG projection
families into one GeoTIFF per (family, SSP, RCP), one band per year, on the
project template grid; HUANG comes from 07_huang_stack.

Rules
-----
- Every projection family has an explicit value kind (VALUE_KIND); an unknown
  product stops the run.
- Value-aware resampling with automatic up/down sampling detection:
    binary and categorical (CHEN, HOU, ZHANG land-use classes) -> nearest
    always, because interpolating class codes creates false classes (e.g.
    ZHANG class boundaries such as grassland/barren read as urban, class 4);
    fraction / prob -> average when downsampling, bilinear otherwise.
- Only the raw folders in SOURCE_FOLDERS (one per family) are stacked. Other
  releases of the same data, other products and every folder starting with "_"
  (this script's outputs and working copies) are skipped and listed. A
  multi-band input or two files for one (family, SSP, RCP, year) stop the run.
- GAO is delivered as urban land over LAND area; it is stacked as a fraction
  of the whole cell, u_cell = u_land x min(1, land_area_km2 / cell_area_km2),
  with Gao's land_area_km2 layer (LAND_AREA_LAYERS, which must lie on the
  template grid) and the spherical cell areas of
  pipeline_utils.row_pixel_area_km2 (the same formula and radius as in
  02_urban_land_by_country). The
  stack carries the tag FRACTION_OF.
- --products restricts stacking to selected families; only those are scanned.
- Without --use_ref, --template_policy picks the grid of one input per group:
  latest_version (default) | first_year | latest_year.
- Band descriptions: --band_desc_mode year_meta (default) | year | none.
- Parallel stacking by group: --parallel --workers N.

Example (all six families onto the project template; <raw root> =
$PROJ_RAW_DATA_ROOT, default: the parent of DATA_ROOT). Folders starting with
"_" are never read as input, so the outputs can sit under --root. Then move
the stacks from --out to <DATA_ROOT>/02_Future/, the folder
02_urban_land_by_country reads.
  python 01_download/06_projection_stacks.py \
    --root   <raw root>/02_Projection \
    --out    <raw root>/02_Projection/_STACKED_REF \
    --use_ref --ref <DATA_ROOT>/Ref_WorldCover_1km_2021_2021.tif \
    --band_desc_mode year --parallel --workers 5 --overwrite

One family only: add --products ZHANG (or GAO, ...). List what would be built
without writing: add --dryrun.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.windows import Window
from concurrent.futures import ProcessPoolExecutor, as_completed

from urban_land_projections.pipeline_utils import row_pixel_area_km2


# -------------------------
# Regex
# -------------------------
SSP_RE = re.compile(r"(SSP[1-5])", re.IGNORECASE)
RCP_RE = re.compile(r"(RCP\d+(?:\.\d+)?)", re.IGNORECASE)
YEAR_RE = re.compile(r"(19\d{2}|20\d{2}|21\d{2})")
YEAR_NEAR_END_RE = re.compile(r"(19\d{2}|20\d{2}|21\d{2})(?=(?:\D*$))")

# Raw folder of each projection family under --root. Only these folders are
# stacked: other releases of the same data (Chen_2020, Gao_2020, Li_2019),
# products stacked elsewhere (Huang_2019 -> 07_huang_stack) or not used here
# are skipped, as is every path with a folder starting with "_" (this script's
# outputs such as _STACKED_REF, and working copies, whose multi-band files
# would otherwise be read as single-year layers).
SOURCE_FOLDERS: Dict[str, str] = {
    "Chen_2022": "CHEN",
    "Gao_2021": "GAO",
    "He_2023": "HE",
    "Hou_2022": "HOU",
    "Li_2021": "LI",
    "Zhang_2023": "ZHANG",
}

# Families delivered as a fraction of each cell's LAND area, with the
# ancillary land-area layer (km2, relative to --root) that turns them into a
# fraction of the whole cell. Gao & Pesaresi (2021) report urban land over all
# land area; 02_urban_land_by_country multiplies every stack by the full cell
# area.
LAND_AREA_LAYERS: Dict[str, str] = {
    "GAO": "Gao_2021/ancillary-layers-geotiff/land_area_km2.tif",
}


# -------------------------
# Value kind inference
# -------------------------
# Value kind per projection family (see pipeline_config.KNOWN_FUTURE_MODELS).
# categorical / binary -> nearest always; fraction / prob -> average when
# downsampling, bilinear otherwise.
VALUE_KIND: Dict[str, str] = {
    "CHEN": "categorical",   # 7-class LULC, class 6 = urban
    "HOU": "categorical",    # IGBP LULC, class 13 = urban
    "ZHANG": "categorical",  # 6-class LULC, class 4 = urban
    "LI": "binary",          # 0/1 urban
    "GAO": "fraction",       # urban land / land area 0-1; stacked per whole cell
    "HE": "fraction",        # impervious surface 0-100 %
    "HUANG": "prob",         # urban probability 0-1 (stacked by 07_huang_stack)
}


def infer_value_kind(product: str) -> str:
    family = (product or "").upper().split("_", 1)[0]
    if family not in VALUE_KIND:
        raise ValueError(f"No value kind for projection product {product!r}; "
                         f"add it to VALUE_KIND ({sorted(VALUE_KIND)}).")
    return VALUE_KIND[family]


def pick_resampling(name: str) -> Resampling:
    name = name.lower().strip()
    m = {
        "nearest": Resampling.nearest,
        "bilinear": Resampling.bilinear,
        "cubic": Resampling.cubic,
        "average": Resampling.average,
    }
    if name not in m:
        raise ValueError(f"Unknown resampling: {name}")
    return m[name]


def parse_ssp_rcp_year(path: Path) -> Tuple[Optional[str], Optional[str], Optional[int]]:
    s = str(path)
    m_ssp = SSP_RE.search(s)
    ssp = m_ssp.group(1).upper() if m_ssp else None

    m_rcp = RCP_RE.search(s)
    rcp = m_rcp.group(1).upper() if m_rcp else None

    stem = path.stem
    m_end = YEAR_NEAR_END_RE.search(stem)
    if m_end:
        year = int(m_end.group(1))
    else:
        yrs = [int(y) for y in YEAR_RE.findall(stem)]
        year = max(yrs) if yrs else None
    return ssp, rcp, year


def iter_windows(width: int, height: int, block: int):
    for row_off in range(0, height, block):
        h = min(block, height - row_off)
        for col_off in range(0, width, block):
            w = min(block, width - col_off)
            yield Window(col_off, row_off, w, h)


@dataclass(frozen=True)
class BandItem:
    year: int
    path: Path
    band: int
    version_priority: int  # e.g., folder year (Chen_2022 > Chen_2020)


def scan_inputs(root: Path, pattern: str, families=None) -> Tuple[Dict[Tuple[str, str, str], List[BandItem]], List[dict]]:
    """Group the single-band inputs of SOURCE_FOLDERS by (family, SSP, RCP).

    Returns (groups, skipped). Files outside SOURCE_FOLDERS (or of a family
    not in `families`, when given), under a folder whose name starts with "_",
    or without an SSP and a year in the path are skipped and listed with the
    reason. A multi-band input or two files for
    one (family, SSP, RCP, year) stop the run, so a rebuild
    cannot read a 2020-2050 stack as its 2050 layer or let the first of two
    files win.
    """
    groups: Dict[Tuple[str, str, str], List[BandItem]] = {}
    skipped: List[dict] = []

    tif_paths = list(root.rglob(pattern))
    if pattern.lower().endswith("*.tif"):
        tif_paths += list(root.rglob("*.tiff"))
    tif_paths = [p for p in tif_paths if p.is_file()]

    for p in sorted(tif_paths):
        rel = p.relative_to(root)
        top = rel.parts[0] if len(rel.parts) >= 2 else "ROOT"
        ssp, rcp, year = parse_ssp_rcp_year(p)
        record = {
            "path": str(p),
            "topfolder": top,
            "product_guess": SOURCE_FOLDERS.get(top, ""),
            "ssp": ssp or "",
            "rcp": rcp or "",
            "year": year if year is not None else "",
        }
        if any(part.startswith("_") for part in rel.parts[:-1]):
            skipped.append({**record, "reason": "output or working folder ('_' prefix)"})
            continue
        if top not in SOURCE_FOLDERS:
            skipped.append({**record, "reason": "folder not in SOURCE_FOLDERS"})
            continue
        if families is not None and SOURCE_FOLDERS[top] not in families:
            skipped.append({**record, "reason": "family not selected (--products)"})
            continue
        if ssp is None or year is None:
            skipped.append({**record, "reason": "missing SSP or year in filename/path"})
            continue
        with rasterio.open(p) as src:
            if src.count != 1:
                raise ValueError(f"{p}: {src.count} bands; inputs must be single-band "
                                 "layers, one year per file")

        version_year = max([int(y) for y in YEAR_RE.findall(top)] or [0])
        key = (SOURCE_FOLDERS[top], ssp, rcp if rcp else "NA")
        groups.setdefault(key, []).append(BandItem(year=year, path=p, band=1, version_priority=version_year))

    for key, items in groups.items():
        items_by_year(items, key)
    return groups, skipped


def items_by_year(items: List[BandItem], key: Tuple[str, str, str] = ("", "", "")) -> List[BandItem]:
    """Items sorted by year; two files for one year stop the run."""
    by_year: Dict[int, List[BandItem]] = {}
    for it in items:
        by_year.setdefault(it.year, []).append(it)
    dup = {y: [str(it.path) for it in v] for y, v in sorted(by_year.items()) if len(v) > 1}
    if dup:
        raise ValueError(f"{'/'.join(key)}: several input files for one year: {dup}")
    return [by_year[y][0] for y in sorted(by_year)]


def choose_template_item(items: List[BandItem], policy: str) -> BandItem:
    policy = policy.lower().strip()
    if policy == "first_year":
        return sorted(items, key=lambda x: (x.year, -x.version_priority))[0]
    if policy == "latest_year":
        return sorted(items, key=lambda x: (-x.year, -x.version_priority))[0]
    if policy == "latest_version":
        return sorted(items, key=lambda x: (-x.version_priority, -x.year))[0]
    raise ValueError(f"Unknown template_policy: {policy}")


# -------------------------
# up/down detection (meters)
# -------------------------
M_PER_DEG_LAT = 111132.0

def approx_pixel_size_m(ds: rasterio.DatasetReader) -> float:
    rx, ry = ds.res
    rx = abs(float(rx)); ry = abs(float(ry))
    r = float(np.nanmean([rx, ry]))

    if ds.crs is None:
        return float("nan")

    try:
        if ds.crs.is_geographic:
            b = ds.bounds
            lat0 = float((b.top + b.bottom) / 2.0)
            coslat = max(0.01, math.cos(math.radians(lat0)))
            mx = rx * (111320.0 * coslat)
            my = ry * M_PER_DEG_LAT
            return float(np.nanmean([mx, my]))
        else:
            return r  # assume meters
    except Exception:
        return float("nan")


def decide_up_down(src_m: float, tgt_m: float, eps: float = 0.02) -> str:
    if (not np.isfinite(src_m)) or (not np.isfinite(tgt_m)) or src_m <= 0 or tgt_m <= 0:
        return "unknown"
    if tgt_m > src_m * (1.0 + eps):
        return "down"
    if tgt_m < src_m * (1.0 - eps):
        return "up"
    return "same"


def choose_resampling_for_band(
    kind: str,
    updown: str,
    r_binary: str,
    r_fraction_down: str,
    r_fraction_up: str,
    r_prob_down: str,
    r_prob_up: str,
) -> Resampling:
    kind = kind.lower()
    updown = updown.lower()

    if kind in ("binary", "categorical"):
        return pick_resampling(r_binary)

    if kind == "fraction":
        if updown == "down":
            return pick_resampling(r_fraction_down)
        return pick_resampling(r_fraction_up)  # up/same/unknown

    # prob
    if updown == "down":
        return pick_resampling(r_prob_down)
    return pick_resampling(r_prob_up)  # up/same/unknown


# -------------------------
# fraction of land area -> fraction of the whole cell
# -------------------------
def whole_cell_fraction(u_land: np.ndarray, land_km2: np.ndarray,
                        cell_km2: np.ndarray) -> np.ndarray:
    """Fraction of the whole cell from a fraction of the cell's land area.

    u_cell = u_land * min(1, land_km2 / cell_km2). The land share is capped at
    1 because the source land area and the spherical cell area differ by up to
    ~0.2 % on all-land cells. Pixels without a valid u_land (nodata, NaN,
    outside 0-1) are returned unchanged, so the stack keeps its nodata. A
    valid u_land without a land area means the two layers do not share one
    mask and stops the run.
    """
    u = np.asarray(u_land, dtype=np.float32)
    land = np.asarray(land_km2, dtype=np.float64)
    valid_u = np.isfinite(u) & (u >= 0) & (u <= 1)
    valid_land = np.isfinite(land) & (land >= 0)
    orphan = valid_u & ~valid_land
    if orphan.any():
        raise ValueError(f"{int(orphan.sum())} pixels have a value but no land area; "
                         "the value and land-area layers must share one mask")
    share = np.clip(np.where(valid_land, land, 0.0) / cell_km2, 0.0, 1.0)
    out = u.copy()
    out[valid_u] = (u[valid_u] * share[valid_u]).astype(np.float32)
    return out


def check_aligned(src: rasterio.DatasetReader, tmpl: rasterio.DatasetReader, what: str) -> None:
    """Stop unless src lies on the template grid up to whole-cell offsets.

    The land-area layer is moved onto the template by nearest-neighbour
    sampling, which keeps every source cell intact only on an aligned grid
    (Gao_2021: same 1/120-degree cells, origin 85N, i.e. 600 rows above the
    80N template).
    """
    if src.crs != tmpl.crs:
        raise ValueError(f"{what}: CRS {src.crs} is not the template CRS {tmpl.crs}; not aligned")
    rx, ry = tmpl.res
    if abs(src.res[0] - rx) > 1e-6 * rx or abs(src.res[1] - ry) > 1e-6 * ry:
        raise ValueError(f"{what}: cell size {src.res} is not the template's {tmpl.res}; not aligned")
    dx = (src.transform.c - tmpl.transform.c) / rx
    dy = (tmpl.transform.f - src.transform.f) / ry
    if abs(dx - round(dx)) > 1e-3 or abs(dy - round(dy)) > 1e-3:
        raise ValueError(f"{what}: origin is {dx:.4f} / {dy:.4f} cells from the template "
                         "grid; not aligned")


class LandShare:
    """whole_cell_fraction() window by window on the template grid (context manager)."""

    def __init__(self, land_path: str, tmpl: rasterio.DatasetReader):
        self.path = Path(land_path)
        self._src = rasterio.open(land_path)
        try:
            check_aligned(self._src, tmpl, f"land-area layer {self.path.name}")
            self._vrt = WarpedVRT(self._src, crs=tmpl.crs, transform=tmpl.transform,
                                  width=tmpl.width, height=tmpl.height,
                                  resampling=Resampling.nearest)
        except Exception:
            self._src.close()
            raise
        self._cell_km2 = row_pixel_area_km2(tmpl.transform, tmpl.height)

    def __enter__(self) -> "LandShare":
        return self

    def __exit__(self, *exc) -> None:
        self._vrt.close()
        self._src.close()

    def tags(self) -> Dict[str, str]:
        return {
            "FRACTION_OF": "whole cell: u_land x min(1, land_area_km2 / cell_area_km2)",
            "LAND_AREA_LAYER": "/".join(self.path.parts[-3:]),
        }

    def check_input(self, src: rasterio.DatasetReader) -> None:
        """Stop unless a value layer has the land-area layer's grid."""
        same = (src.crs == self._src.crs and src.shape == self._src.shape
                and src.transform.almost_equals(self._src.transform, precision=1e-9))
        if not same:
            raise ValueError(f"{src.name}: grid differs from {self.path.name}; value and "
                             "land-area layers are not aligned")

    def apply(self, u: np.ndarray, win: Window) -> np.ndarray:
        land = self._vrt.read(1, window=win)
        r0 = int(win.row_off)
        return whole_cell_fraction(u, land, self._cell_km2[r0:r0 + int(win.height), None])


# -------------------------
# resolution tag for output name
# -------------------------
def crs_res_tag(ds: rasterio.DatasetReader) -> str:
    rx, ry = ds.res
    rx = abs(float(rx)); ry = abs(float(ry))
    r = float(np.nanmean([rx, ry]))

    try:
        if ds.crs and (not ds.crs.is_geographic):
            if abs(r - 1000.0) < 1e-2:
                return "1km"
            if abs(r - 30.0) < 1e-2:
                return "30m"
            if abs(r - 10.0) < 1e-2:
                return "10m"
            if r >= 1000:
                return f"{r/1000.0:.3f}km".replace(".", "p")
            return f"{r:.3f}m".replace(".", "p")
    except Exception:
        pass

    if abs(r - 0.125) < 1e-6:
        return "0p125deg"
    if abs(r - (1.0/120.0)) < 1e-6:
        return "0p008333deg"
    return f"{r:.8f}deg".rstrip("0").rstrip(".").replace(".", "p")


# -------------------------
# stacking core
# -------------------------
def stack_group_worker(params: dict) -> dict:
    """
    Worker-safe: open everything inside here.
    params contains only pickle-able objects.
    """
    product = params["product"]
    ssp = params["ssp"]
    rcp_key = params["rcp_key"]
    raw_items = params["items"]
    out_dir = Path(params["out_dir"])
    block = int(params["block"])
    use_ref = bool(params["use_ref"])
    ref_path = Path(params["ref_path"]) if params["ref_path"] else None
    template_policy = params["template_policy"]

    r_binary = params["resampling_binary"]
    r_fraction_down = params["resampling_fraction_down"]
    r_fraction_up = params["resampling_fraction_up"]
    r_prob_down = params["resampling_prob_down"]
    r_prob_up = params["resampling_prob_up"]

    band_desc_mode = params["band_desc_mode"]
    compress = params["compress"]
    overwrite = bool(params["overwrite"])
    dryrun = bool(params["dryrun"])
    land_area_path = params.get("land_area_path") or ""

    items = items_by_year(raw_items, (product, ssp, rcp_key))
    years = [it.year for it in items]
    if not years:
        return {"status": "SKIP_EMPTY", "product": product, "ssp": ssp, "rcp": rcp_key}

    kind = infer_value_kind(product)

    # template
    if use_ref:
        if ref_path is None:
            raise ValueError("use_ref=True but ref_path is None")
        tmpl_path = ref_path
        tmpl_src_label = f"REF::{ref_path.name}"
    else:
        tmpl_item = choose_template_item(items, template_policy)
        tmpl_path = tmpl_item.path
        tmpl_src_label = f"GROUP::{tmpl_item.path.name}"

    with rasterio.open(tmpl_path) as tmpl:
        tag = crs_res_tag(tmpl)
        y0, y1 = min(years), max(years)

        name = f"{product}_{tag}_{ssp}"
        if rcp_key != "NA":
            name += f"_{rcp_key}"
        name += f"_{y0}_{y1}.tif"

        out_path = out_dir / name
        out_dir.mkdir(parents=True, exist_ok=True)

        if out_path.exists() and (not overwrite):
            return {
                "status": "SKIP_EXISTS",
                "out_path": str(out_path),
                "product": product, "kind": kind, "ssp": ssp,
                "rcp": "" if rcp_key == "NA" else rcp_key,
                "n_bands": len(items), "years": ",".join(map(str, years)),
                "template": tmpl_src_label, "use_ref": use_ref,
            }

        if dryrun:
            return {
                "status": "DRYRUN",
                "out_path": str(out_path),
                "product": product, "kind": kind, "ssp": ssp,
                "rcp": "" if rcp_key == "NA" else rcp_key,
                "n_bands": len(items), "years": ",".join(map(str, years)),
                "template": tmpl_src_label, "use_ref": use_ref,
            }

        prof = tmpl.profile.copy()
        prof.update(driver="GTiff", count=len(items), dtype="float32", tiled=True, bigtiff="IF_SAFER")
        if compress.lower() != "none":
            prof.update(compress=compress)

        tgt_m = approx_pixel_size_m(tmpl)

        # Write under a temporary name and move it into place only when every
        # band is written: a failed run must not leave a stack that a rerun
        # without --overwrite would skip.
        tmp_path = out_path.with_name(out_path.name + ".part")
        try:
            with (LandShare(land_area_path, tmpl) if land_area_path
                  else contextlib.nullcontext()) as land:
                if land is not None:       # every input on the land-area grid, before writing
                    for it in items:
                        with rasterio.open(it.path) as src:
                            land.check_input(src)
                with rasterio.open(tmp_path, "w", **prof) as dst:
                    dst.update_tags(
                        TEMPLATE_SOURCE=tmpl_src_label,
                        USE_REFERENCE=str(bool(use_ref)),
                        PRODUCT=product,
                        VALUE_KIND=kind,
                        SSP=ssp,
                        RCP=("" if rcp_key == "NA" else rcp_key),
                        BAND_DESC_MODE=band_desc_mode,
                        **(land.tags() if land is not None else {}),
                    )

                    for bi, it in enumerate(items, start=1):
                        with rasterio.open(it.path) as src:
                            same = (
                                src.crs == tmpl.crs
                                and src.transform == tmpl.transform
                                and src.width == tmpl.width
                                and src.height == tmpl.height
                            )

                            if same:
                                reader = src
                                close_vrt = None
                                used_resampling = "native"
                                updown = "same"
                            else:
                                src_m = approx_pixel_size_m(src)
                                updown = decide_up_down(src_m, tgt_m, eps=0.02)
                                rs = choose_resampling_for_band(
                                    kind=kind, updown=updown,
                                    r_binary=r_binary,
                                    r_fraction_down=r_fraction_down, r_fraction_up=r_fraction_up,
                                    r_prob_down=r_prob_down, r_prob_up=r_prob_up,
                                )
                                used_resampling = rs.name
                                vrt = WarpedVRT(
                                    src,
                                    crs=tmpl.crs,
                                    transform=tmpl.transform,
                                    width=tmpl.width,
                                    height=tmpl.height,
                                    resampling=rs,
                                )
                                reader = vrt
                                close_vrt = vrt.close

                            # band description
                            if band_desc_mode.lower() == "year":
                                dst.set_band_description(bi, str(it.year))
                            elif band_desc_mode.lower() == "year_meta":
                                dst.set_band_description(bi, f"{it.year}|resamp={used_resampling}|scale={updown}")
                            # else: none -> leave default

                            for win in iter_windows(tmpl.width, tmpl.height, block):
                                arr = reader.read(1, window=win).astype(np.float32, copy=False)
                                if land is not None:
                                    arr = land.apply(arr, win)
                                dst.write(arr, bi, window=win)

                            if close_vrt:
                                try:
                                    close_vrt()
                                except Exception:
                                    pass
            os.replace(tmp_path, out_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

        return {
            "status": "WROTE",
            "out_path": str(out_path),
            "product": product, "kind": kind, "ssp": ssp,
            "rcp": "" if rcp_key == "NA" else rcp_key,
            "n_bands": len(items), "years": ",".join(map(str, years)),
            "template": tmpl_src_label, "use_ref": use_ref,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=str)
    ap.add_argument("--out", required=True, type=str)
    ap.add_argument("--pattern", default="*.tif", type=str)
    ap.add_argument("--block", default=512, type=int)

    ap.add_argument("--use_ref", action="store_true")
    ap.add_argument("--ref", default="", type=str)
    ap.add_argument("--template_policy", default="latest_version",
                    choices=["latest_version", "first_year", "latest_year"])

    # value-aware resampling rules
    ap.add_argument("--resampling_binary", default="nearest", choices=["nearest"])
    ap.add_argument("--resampling_fraction_down", default="average", choices=["average", "bilinear", "nearest"])
    ap.add_argument("--resampling_fraction_up", default="bilinear", choices=["bilinear", "nearest", "cubic"])
    ap.add_argument("--resampling_prob_down", default="average", choices=["average", "bilinear", "nearest"])
    ap.add_argument("--resampling_prob_up", default="bilinear", choices=["bilinear", "nearest", "cubic"])

    ap.add_argument("--band_desc_mode", default="year_meta", choices=["year_meta", "year", "none"])
    ap.add_argument("--compress", default="deflate", type=str)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dryrun", action="store_true")

    # parallel
    ap.add_argument("--parallel", action="store_true", help="Parallelize by group (product×SSP×RCP)")
    ap.add_argument("--workers", default=4, type=int, help="number of workers for --parallel")

    ap.add_argument("--products", default="", type=str,
                    help="Comma-separated families to stack (e.g. ZHANG); default = all")
    ap.add_argument("--summary_csv", default="stack_summary.csv", type=str)
    ap.add_argument("--unparsed_csv", default="unparsed_files.csv", type=str)
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_path = ""
    if args.use_ref:
        if not args.ref:
            raise ValueError("--use_ref set but --ref not provided")
        rp = Path(args.ref).expanduser().resolve()
        if not rp.exists():
            raise FileNotFoundError(str(rp))
        ref_path = str(rp)

    # Only the selected families are scanned, so an unrelated family's input
    # problem cannot block a restack.
    keep = {p.strip().upper() for p in args.products.split(",") if p.strip()} or None
    groups, skipped = scan_inputs(root, args.pattern, families=keep)
    if keep and not groups:
        raise SystemExit(f"No input groups match --products {sorted(keep)}")

    print(f"[SCAN] root={root}")
    print(f"[SCAN] groups={len(groups)} | skipped={len(skipped)}")
    print(f"[CFG] use_ref={args.use_ref} ref={ref_path} template_policy={args.template_policy} band_desc_mode={args.band_desc_mode}")
    print(f"[CFG] parallel={args.parallel} workers={args.workers}")
    print(f"[CFG] resampling: binary={args.resampling_binary} "
          f"fraction(down/up)={args.resampling_fraction_down}/{args.resampling_fraction_up} "
          f"prob(down/up)={args.resampling_prob_down}/{args.resampling_prob_up}")

    # skipped files, with the reason
    if skipped:
        up = out_dir / args.unparsed_csv
        with up.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(skipped[0].keys()))
            w.writeheader()
            for r in skipped:
                w.writerow(r)
        print(f"[LOG] skipped -> {up}")

    # build task params
    tasks: List[dict] = []
    for (product, ssp, rcp_key), items in sorted(groups.items()):
        land_rel = LAND_AREA_LAYERS.get(product)
        land_path = root / land_rel if land_rel else None
        if land_path is not None and not land_path.is_file():
            raise FileNotFoundError(f"{product}: land-area layer {land_path} not found")
        tasks.append({
            "product": product,
            "ssp": ssp,
            "rcp_key": rcp_key,
            "items": items,
            "out_dir": str(out_dir),
            "block": args.block,
            "use_ref": bool(args.use_ref),
            "ref_path": ref_path,
            "template_policy": args.template_policy,
            "resampling_binary": args.resampling_binary,
            "resampling_fraction_down": args.resampling_fraction_down,
            "resampling_fraction_up": args.resampling_fraction_up,
            "resampling_prob_down": args.resampling_prob_down,
            "resampling_prob_up": args.resampling_prob_up,
            "band_desc_mode": args.band_desc_mode,
            "compress": args.compress,
            "overwrite": bool(args.overwrite),
            "dryrun": bool(args.dryrun),
            "land_area_path": str(land_path) if land_path else "",
        })

    summary_rows: List[dict] = []

    if args.parallel:
        max_workers = max(1, min(args.workers, len(tasks)))
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(stack_group_worker, t) for t in tasks]
            for fut in as_completed(futs):
                row = fut.result()
                summary_rows.append(row)
                print(f"  -> [{row.get('status')}] {row.get('out_path','')}", flush=True)
    else:
        for t in tasks:
            row = stack_group_worker(t)
            summary_rows.append(row)
            print(f"  -> [{row.get('status')}] {row.get('out_path','')}", flush=True)

    # summary
    if summary_rows:
        sp = out_dir / args.summary_csv
        with sp.open("w", newline="", encoding="utf-8") as f:
            # union keys
            keys = sorted({k for r in summary_rows for k in r.keys()})
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in summary_rows:
                w.writerow(r)
        print(f"[SAVED] summary -> {sp}")

    print("[OK] done")


if __name__ == "__main__":
    main()