#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GDAL raster helpers for 18_wsf3d_to_1km.py: raster inventory, template-grid info, warps onto the
template grid (full resolution: source overviews are never read), the
block-wise BF-weighted BH numerator/denominator, ratio and row-scaling passes.
"""

import os
import re
import csv
from typing import Optional, Dict, List

import numpy as np
from osgeo import gdal, osr

gdal.UseExceptions()

RASTER_EXTS = (".tif", ".tiff")

# Output dtype / nodata
OUT_FLOAT_DTYPE = gdal.GDT_Float32
OUT_FLOAT_NODATA = -9999.0

# Warp performance
WARP_THREADS = "ALL_CPUS"
WARP_MEM_MB = 2048


# =========================================================
# GENERAL HELPERS + INVENTORY
# =========================================================
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def _gdal_dtype_name(gdt: int) -> str:
    d = {
        gdal.GDT_Byte: "Byte",
        gdal.GDT_UInt16: "UInt16",
        gdal.GDT_Int16: "Int16",
        gdal.GDT_UInt32: "UInt32",
        gdal.GDT_Int32: "Int32",
        gdal.GDT_Float32: "Float32",
        gdal.GDT_Float64: "Float64",
    }
    return d.get(gdt, f"GDT_{gdt}")


def _safe_epsg_from_wkt(wkt: str) -> Optional[str]:
    if not wkt:
        return None
    srs = osr.SpatialReference()
    try:
        srs.ImportFromWkt(wkt)
    except Exception:
        return None

    # try direct authority
    auth_name = srs.GetAuthorityName(None)
    auth_code = srs.GetAuthorityCode(None)
    if auth_name and auth_code:
        return f"{auth_name}:{auth_code}"

    # try projected / geographic node
    for node in ("PROJCS", "GEOGCS"):
        auth_name = srs.GetAuthorityName(node)
        auth_code = srs.GetAuthorityCode(node)
        if auth_name and auth_code:
            return f"{auth_name}:{auth_code}"
    return None


def read_raster_info(path: str) -> Dict:
    ds = gdal.Open(path, gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Cannot open: {path}")

    gt = ds.GetGeoTransform(can_return_null=True)
    proj = ds.GetProjection()
    epsg = _safe_epsg_from_wkt(proj)
    b1 = ds.GetRasterBand(1)
    nodata = b1.GetNoDataValue() if b1 else None
    dtype = b1.DataType if b1 else None

    if gt:
        xres = gt[1]
        yres = gt[5]
        xmin = gt[0]
        ymax = gt[3]
        xmax = xmin + gt[1] * ds.RasterXSize
        ymin = ymax + gt[5] * ds.RasterYSize
    else:
        xres = yres = xmin = ymin = xmax = ymax = None

    info = {
        "path": path,
        "driver": ds.GetDriver().ShortName if ds.GetDriver() else None,
        "xsize": ds.RasterXSize,
        "ysize": ds.RasterYSize,
        "bands": ds.RasterCount,
        "dtype_band1": _gdal_dtype_name(dtype) if dtype is not None else None,
        "nodata_band1": nodata,
        "epsg": epsg,
        "proj_wkt_exists": bool(proj),
        "pixel_size_x": xres,
        "pixel_size_y": yres,
        "origin_x": gt[0] if gt else None,
        "origin_y": gt[3] if gt else None,
        "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
        "gt5_positive_ns": (yres is not None and yres > 0),  # useful diagnostic
    }
    ds = None
    return info


def recursive_raster_list(root: str, exts=RASTER_EXTS) -> List[str]:
    out = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.lower().endswith(exts):
                out.append(os.path.join(dirpath, fn))
    return sorted(out)


def inspect_rasters_to_csv(root: str, out_csv: str) -> List[Dict]:
    ensure_dir(os.path.dirname(out_csv))
    rasters = recursive_raster_list(root)
    rows = []

    print(f"[INFO] Inspecting rasters under: {root}")
    print(f"[INFO] Found {len(rasters)} raster(s)")

    for fp in rasters:
        try:
            info = read_raster_info(fp)
            rows.append(info)
        except Exception as e:
            rows.append({
                "path": fp,
                "error": str(e),
            })
            print(f"[WARN] inspect failed: {fp}\n  -> {e}")

    # write CSV
    all_keys = set()
    for r in rows:
        all_keys.update(r.keys())
    fieldnames = sorted(all_keys)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"[DONE] Inventory CSV: {out_csv}")

    # quick summary
    epsg_counts = {}
    bad_gt = 0
    for r in rows:
        if "error" in r:
            continue
        epsg = r.get("epsg") or "UNKNOWN"
        epsg_counts[epsg] = epsg_counts.get(epsg, 0) + 1
        if r.get("gt5_positive_ns"):
            bad_gt += 1

    print("[INFO] EPSG summary:", epsg_counts)
    if bad_gt > 0:
        print(f"[WARN] {bad_gt} raster(s) have positive NS pixel size (gt[5] > 0).")
    return rows


def auto_find_variable_files(root: str, patterns: Dict[str, List[str]]) -> Dict[str, Optional[str]]:
    rasters = recursive_raster_list(root)
    mapping = {"BF": None, "BH": None, "BV": None}

    for var in ("BF", "BH", "BV"):
        # if already set explicitly, skip here (handled outside)
        hits = []
        for fp in rasters:
            name = os.path.basename(fp)
            for pat in patterns[var]:
                if re.search(pat, name, flags=re.IGNORECASE):
                    hits.append(fp)
                    break
        # choose one if unique, else leave None and print candidates
        if len(hits) == 1:
            mapping[var] = hits[0]
        elif len(hits) > 1:
            print(f"[WARN] Multiple candidates for {var}; leave one file under --wsf-root or name it as in INPUT_FILES (18_wsf3d_to_1km.py):")
            for h in hits:
                print("   ", h)
        else:
            print(f"[WARN] No auto-match found for {var}")
    return mapping


# =========================================================
# TEMPLATE GRID + WARP
# =========================================================
def get_template_info(template_tif: str) -> Dict:
    ds = gdal.Open(template_tif, gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Cannot open template: {template_tif}")

    gt = ds.GetGeoTransform()
    proj = ds.GetProjection()
    if not proj:
        raise RuntimeError("Template has empty projection WKT.")

    xres = gt[1]
    yres = abs(gt[5])

    xmin = gt[0]
    ymax = gt[3]
    xmax = xmin + gt[1] * ds.RasterXSize
    ymin = ymax + gt[5] * ds.RasterYSize

    info = {
        "path": template_tif,
        "proj_wkt": proj,
        "epsg": _safe_epsg_from_wkt(proj),
        "xres": xres,
        "yres": yres,
        "bounds": (xmin, ymin, xmax, ymax),
        "xsize": ds.RasterXSize,
        "ysize": ds.RasterYSize,
        "gt": gt,
    }
    ds = None
    return info


def warp_to_template(
    in_raster: str,
    out_raster: str,
    template_info: Dict,
    resample_alg: str = "average",
    src_nodata=None,
    dst_nodata=OUT_FLOAT_NODATA,
    out_type=OUT_FLOAT_DTYPE,
    overwrite: bool = False,
):
    if (not overwrite) and os.path.exists(out_raster) and os.path.getsize(out_raster) > 0:
        print(f"[SKIP] exists: {out_raster}")
        return out_raster

    ensure_dir(os.path.dirname(out_raster))
    gdal.SetConfigOption("GDAL_NUM_THREADS", WARP_THREADS)

    # overviewLevel NONE: average the native pixels. The WSF3D V02 files carry
    # internal overviews, and gdalwarp's default (-ovr AUTO) would read the 8x
    # one for a 1-km target and average overview pixels, which also spread
    # values into neighbouring cells.
    warp_opts = gdal.WarpOptions(
        dstSRS=template_info["proj_wkt"],
        xRes=template_info["xres"],
        yRes=template_info["yres"],
        outputBounds=template_info["bounds"],
        targetAlignedPixels=True,
        overviewLevel="NONE",
        resampleAlg=resample_alg,
        srcNodata=src_nodata if src_nodata is not None else None,
        dstNodata=dst_nodata if dst_nodata is not None else None,
        outputType=out_type,
        multithread=True,
        warpOptions=[f"NUM_THREADS={WARP_THREADS}"],
        warpMemoryLimit=WARP_MEM_MB * 1024 * 1024,
        creationOptions=["TILED=YES", "COMPRESS=DEFLATE", "PREDICTOR=2", "BIGTIFF=YES"],
    )

    ds = gdal.Warp(out_raster, in_raster, options=warp_opts)
    if ds is None:
        raise RuntimeError(f"gdal.Warp returned None: {out_raster}")
    ds.FlushCache()
    ds = None

    if not os.path.exists(out_raster) or os.path.getsize(out_raster) == 0:
        raise RuntimeError(f"Warp output missing/empty: {out_raster}")
    return out_raster


def same_grid(ds1, ds2) -> bool:
    if ds1.RasterXSize != ds2.RasterXSize or ds1.RasterYSize != ds2.RasterYSize:
        return False
    gt1 = ds1.GetGeoTransform()
    gt2 = ds2.GetGeoTransform()
    if any(abs(a - b) > 1e-12 for a, b in zip(gt1, gt2)):
        return False
    p1 = ds1.GetProjection() or ""
    p2 = ds2.GetProjection() or ""
    return p1 == p2


# =========================================================
# BLOCKWISE COMPUTATION
# =========================================================
def create_like_singleband_float(src_path: str, out_path: str, nodata=OUT_FLOAT_NODATA):
    src = gdal.Open(src_path, gdal.GA_ReadOnly)
    if src is None:
        raise RuntimeError(f"Cannot open source for create_like: {src_path}")

    drv = gdal.GetDriverByName("GTiff")
    ensure_dir(os.path.dirname(out_path))
    out = drv.Create(
        out_path,
        src.RasterXSize,
        src.RasterYSize,
        1,
        gdal.GDT_Float32,
        options=["TILED=YES", "COMPRESS=DEFLATE", "BIGTIFF=YES"],
    )
    if out is None:
        raise RuntimeError(f"Failed to create: {out_path}")

    out.SetProjection(src.GetProjection())
    out.SetGeoTransform(src.GetGeoTransform())
    b = out.GetRasterBand(1)
    b.SetNoDataValue(float(nodata))
    b.Fill(float(nodata))
    b.FlushCache()

    src = None
    out = None


def build_bh_weighted_numden_native(
    bh_path: str,
    bf_path: str,
    out_num_path: str,
    out_den_path: str,
    bh_zero_is_missing: bool = True,
    nodata_out: float = OUT_FLOAT_NODATA,
):
    """
    Build numerator and denominator on native grid:
      numerator = BH * BF   (only valid where BF>0 and BH valid)
      denominator = BF      (same valid mask)
    Then template-grid BH can be computed as:
      BH_weighted = average(numerator) / average(denominator)
    """
    ds_bh = gdal.Open(bh_path, gdal.GA_ReadOnly)
    ds_bf = gdal.Open(bf_path, gdal.GA_ReadOnly)
    if ds_bh is None or ds_bf is None:
        raise RuntimeError("Cannot open BH/BF for weighted aggregation.")

    if not same_grid(ds_bh, ds_bf):
        raise RuntimeError("BH and BF native grids do not match.")

    create_like_singleband_float(bh_path, out_num_path, nodata=nodata_out)
    create_like_singleband_float(bh_path, out_den_path, nodata=nodata_out)

    out_num = gdal.Open(out_num_path, gdal.GA_Update)
    out_den = gdal.Open(out_den_path, gdal.GA_Update)

    b_bh = ds_bh.GetRasterBand(1)
    b_bf = ds_bf.GetRasterBand(1)
    b_num = out_num.GetRasterBand(1)
    b_den = out_den.GetRasterBand(1)

    nd_bh = b_bh.GetNoDataValue()
    nd_bf = b_bf.GetNoDataValue()

    bx, by = b_bh.GetBlockSize()
    if bx is None or by is None or bx <= 0 or by <= 0:
        bx, by = 1024, 1024
    # keep block sizes moderate
    bx = min(max(bx, 256), 2048)
    by = min(max(by, 256), 2048)

    xsize = ds_bh.RasterXSize
    ysize = ds_bh.RasterYSize

    print(f"[INFO] Building BH weighted numerator/denominator (native grid) ...")
    print(f"[INFO] block={bx}x{by} | size={xsize}x{ysize}")

    for yoff in range(0, ysize, by):
        ywin = min(by, ysize - yoff)
        for xoff in range(0, xsize, bx):
            xwin = min(bx, xsize - xoff)

            arr_bh = b_bh.ReadAsArray(xoff, yoff, xwin, ywin).astype(np.float32, copy=False)
            arr_bf = b_bf.ReadAsArray(xoff, yoff, xwin, ywin).astype(np.float32, copy=False)

            valid = np.isfinite(arr_bh) & np.isfinite(arr_bf)

            if nd_bh is not None:
                valid &= (arr_bh != nd_bh)
            if nd_bf is not None:
                valid &= (arr_bf != nd_bf)

            # BF must be positive for weighting
            valid &= (arr_bf > 0)

            # WSF3D caveat: BH==0 often means no valid height for post-2012 settlements
            if bh_zero_is_missing:
                valid &= (arr_bh > 0)

            num = np.full((ywin, xwin), nodata_out, dtype=np.float32)
            den = np.full((ywin, xwin), nodata_out, dtype=np.float32)

            if np.any(valid):
                num[valid] = arr_bh[valid] * arr_bf[valid]
                den[valid] = arr_bf[valid]

            b_num.WriteArray(num, xoff=xoff, yoff=yoff)
            b_den.WriteArray(den, xoff=xoff, yoff=yoff)

    b_num.FlushCache()
    b_den.FlushCache()

    ds_bh = ds_bf = None
    out_num = out_den = None
    print(f"[DONE] Native num/den created:\n  NUM={out_num_path}\n  DEN={out_den_path}")


def divide_rasters(num_path: str, den_path: str, out_path: str, nodata=OUT_FLOAT_NODATA):
    """
    out = num / den, with nodata where den<=0 or nodata in inputs.
    Assumes num and den are same grid (after template alignment).
    """
    ds_num = gdal.Open(num_path, gdal.GA_ReadOnly)
    ds_den = gdal.Open(den_path, gdal.GA_ReadOnly)
    if ds_num is None or ds_den is None:
        raise RuntimeError("Cannot open numerator/denominator rasters.")

    if not same_grid(ds_num, ds_den):
        raise RuntimeError("Numerator/denominator aligned rasters do not match grid.")

    drv = gdal.GetDriverByName("GTiff")
    ensure_dir(os.path.dirname(out_path))
    ds_out = drv.Create(
        out_path,
        ds_num.RasterXSize, ds_num.RasterYSize,
        1, gdal.GDT_Float32,
        options=["TILED=YES", "COMPRESS=DEFLATE", "BIGTIFF=YES"]
    )
    ds_out.SetProjection(ds_num.GetProjection())
    ds_out.SetGeoTransform(ds_num.GetGeoTransform())
    b_out = ds_out.GetRasterBand(1)
    b_out.SetNoDataValue(float(nodata))
    b_out.Fill(float(nodata))

    b_num = ds_num.GetRasterBand(1)
    b_den = ds_den.GetRasterBand(1)
    nd_num = b_num.GetNoDataValue()
    nd_den = b_den.GetNoDataValue()

    bx, by = b_num.GetBlockSize()
    if bx is None or by is None or bx <= 0 or by <= 0:
        bx, by = 1024, 1024
    bx = min(max(bx, 256), 2048)
    by = min(max(by, 256), 2048)

    xsize = ds_num.RasterXSize
    ysize = ds_num.RasterYSize

    for yoff in range(0, ysize, by):
        ywin = min(by, ysize - yoff)
        for xoff in range(0, xsize, bx):
            xwin = min(bx, xsize - xoff)

            a = b_num.ReadAsArray(xoff, yoff, xwin, ywin).astype(np.float32, copy=False)
            b = b_den.ReadAsArray(xoff, yoff, xwin, ywin).astype(np.float32, copy=False)

            valid = np.isfinite(a) & np.isfinite(b)
            if nd_num is not None:
                valid &= (a != nd_num)
            if nd_den is not None:
                valid &= (b != nd_den)

            # denominator positive only
            valid &= (b > 0)

            out = np.full((ywin, xwin), nodata, dtype=np.float32)
            if np.any(valid):
                out[valid] = a[valid] / b[valid]

            b_out.WriteArray(out, xoff=xoff, yoff=yoff)

    b_out.FlushCache()
    ds_num = ds_den = None
    ds_out = None
    print(f"[DONE] ratio raster: {out_path}")
    return out_path


def create_bh_zero_as_nodata(in_bh: str, out_bh: str, nodata_out=OUT_FLOAT_NODATA):
    ds_in = gdal.Open(in_bh, gdal.GA_ReadOnly)
    if ds_in is None:
        raise RuntimeError(f"Cannot open BH: {in_bh}")
    b_in = ds_in.GetRasterBand(1)
    nd_in = b_in.GetNoDataValue()

    drv = gdal.GetDriverByName("GTiff")
    ensure_dir(os.path.dirname(out_bh))
    ds_out = drv.Create(
        out_bh, ds_in.RasterXSize, ds_in.RasterYSize, 1, gdal.GDT_Float32,
        options=["TILED=YES", "COMPRESS=DEFLATE", "BIGTIFF=YES"]
    )
    ds_out.SetProjection(ds_in.GetProjection())
    ds_out.SetGeoTransform(ds_in.GetGeoTransform())
    b_out = ds_out.GetRasterBand(1)
    b_out.SetNoDataValue(float(nodata_out))
    b_out.Fill(float(nodata_out))

    bx, by = b_in.GetBlockSize()
    if bx is None or by is None or bx <= 0 or by <= 0:
        bx, by = 1024, 1024
    bx = min(max(bx, 256), 2048)
    by = min(max(by, 256), 2048)

    xsize = ds_in.RasterXSize
    ysize = ds_in.RasterYSize

    print("[INFO] Creating BH temp (BH==0 -> nodata) ...")
    for yoff in range(0, ysize, by):
        ywin = min(by, ysize - yoff)
        for xoff in range(0, xsize, bx):
            xwin = min(bx, xsize - xoff)
            a = b_in.ReadAsArray(xoff, yoff, xwin, ywin).astype(np.float32, copy=False)

            valid = np.isfinite(a)
            if nd_in is not None:
                valid &= (a != nd_in)

            # Exclude zeros
            valid &= (a > 0)

            out = np.full((ywin, xwin), nodata_out, dtype=np.float32)
            if np.any(valid):
                out[valid] = a[valid]

            b_out.WriteArray(out, xoff=xoff, yoff=yoff)

    b_out.FlushCache()
    ds_in = None
    ds_out = None
    print(f"[DONE] {out_bh}")
    return out_bh


def infer_src_nodata(path: str):
    ds = gdal.Open(path, gdal.GA_ReadOnly)
    if ds is None:
        return None
    nd = ds.GetRasterBand(1).GetNoDataValue()
    ds = None
    return nd


def _scale_rows(in_path: str, out_path: str, row_factor, nodata=OUT_FLOAT_NODATA,
                rows_per_block: int = 512) -> str:
    """out = in x row_factor(row-centre latitudes), in row strips; nodata stays nodata."""
    ds_in = gdal.Open(in_path, gdal.GA_ReadOnly)
    if ds_in is None:
        raise RuntimeError(f"Cannot open: {in_path}")
    b_in = ds_in.GetRasterBand(1)
    nd_in = b_in.GetNoDataValue()
    gt = ds_in.GetGeoTransform()
    xsize, ysize = ds_in.RasterXSize, ds_in.RasterYSize

    ensure_dir(os.path.dirname(out_path))
    ds_out = gdal.GetDriverByName("GTiff").Create(
        out_path, xsize, ysize, 1, gdal.GDT_Float32,
        options=["TILED=YES", "COMPRESS=DEFLATE", "BIGTIFF=YES"])
    ds_out.SetProjection(ds_in.GetProjection())
    ds_out.SetGeoTransform(gt)
    b_out = ds_out.GetRasterBand(1)
    b_out.SetNoDataValue(float(nodata))

    for yoff in range(0, ysize, rows_per_block):
        ywin = min(rows_per_block, ysize - yoff)
        lat = gt[3] + (np.arange(yoff, yoff + ywin) + 0.5) * gt[5]
        fac = np.asarray(row_factor(lat), dtype=np.float64)[:, None]
        a = b_in.ReadAsArray(0, yoff, xsize, ywin).astype(np.float64)
        valid = np.isfinite(a)
        if nd_in is not None:
            valid &= (a != nd_in)
        out = np.full(a.shape, nodata, dtype=np.float32)
        out[valid] = (a * fac)[valid]
        b_out.WriteArray(out, xoff=0, yoff=yoff)

    b_out.FlushCache()
    ds_in = ds_out = None
    print(f"[DONE] {out_path}")
    return out_path
