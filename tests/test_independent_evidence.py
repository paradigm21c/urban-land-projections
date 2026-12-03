#!/usr/bin/env python3
"""
Independent evidence inputs: WSF3D building volume and VIIRS night lights.

- WSF3D units in 18_wsf3d_to_1km (density, fraction, metres, full-resolution
  warps) and the zonal step 03_building_volume.
- NTL H5 -> 1-km utilities average valid subpixels only.
- 01_night_lights_annual names the first and last NTL years; the NTL utilities
  default to the AllAngle product the pipeline reads.
- 01_night_lights_annual/02_night_lights_monthly default to the run folders,
  01_night_lights_annual writes the Mann-Kendall table, and both add the
  null-WB_A3 units (HTI, IRQ) through one shared fallback.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent

UTIL_WSF_GDAL = REPO / "01_download" / "wsf3d_gdal.py"


def _load(path: Path):
    name = f"_evidence_{path.stem}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name]


# ── WSF3D units in 18_wsf3d_to_1km ──────────────────────────────────────────
UTIL_WSF = REPO / "01_download" / "18_wsf3d_to_1km.py"

BUILDING_VOLUME = REPO / "04_independent_evidence" / "03_building_volume.py"

STEP = 1 / 120


@pytest.fixture(scope="module")
def wsf():
    return _load(UTIL_WSF)


def _write(path, arr, west, north, res, nodata, dtype):
    import rasterio
    from rasterio.transform import from_origin
    with rasterio.open(path, "w", driver="GTiff", width=arr.shape[1], height=arr.shape[0],
                       count=1, dtype=dtype, crs="EPSG:4326", nodata=nodata,
                       transform=from_origin(west, north, res, res)) as dst:
        dst.write(arr.astype(dtype), 1)
    return str(path)


def _read(path):
    import rasterio
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float64), src.nodata


class TestWsf3dUnits:

    def test_longitude_factor_follows_the_tandem_x_spacing(self, wsf):
        lat = np.array([0, 49.9, 50.1, -55, 59.9, 60.1, -69.9, 70.1, 79.9, 80.1])
        np.testing.assert_array_equal(wsf.wsf3d_lon_factor(lat),
                                      [1, 1, 1.5, 1.5, 1.5, 2, 2, 3, 3, 5])

    def test_native_pixel_area_uses_the_dlr_sphere(self, wsf):
        side = 6378137.0 * np.deg2rad(wsf.NATIVE_PIXEL_DEG)
        assert wsf.native_pixel_area_m2(0.0) == pytest.approx(side ** 2)
        assert wsf.native_pixel_area_m2(55.0) == pytest.approx(
            side ** 2 * np.cos(np.deg2rad(55.0)) * 1.5)

    @pytest.mark.parametrize("lat", [0.0, 55.0, 65.0])
    def test_bv_density_is_latitude_invariant(self, wsf, tmp_path, lat):
        # 1-km mean of native BV (m3 per native pixel) for a constant true
        # density of 2.5 m3/m2: the converted value must be 2.5 everywhere.
        north = round(lat * 120) / 120 + 2 * STEP
        rows_lat = north - (np.arange(2) + 0.5) * STEP
        bv = 2.5 * wsf.native_pixel_area_m2(rows_lat)[:, None] * np.ones((1, 3))
        warped = tmp_path / f"bv_{lat}.tif"
        _write(warped, bv, 10.0, north, STEP, -9999.0, "float32")
        out = tmp_path / f"dens_{lat}.tif"
        wsf.convert_bv_to_density(str(warped), str(out))
        dens, nodata = _read(out)
        np.testing.assert_allclose(dens, 2.5, rtol=1e-6)
        assert nodata == -9999.0

    def test_bf_percent_and_bh_decimetres_are_converted(self, wsf, tmp_path):
        bf = _write(tmp_path / "bf.tif", np.array([[50.0, 0.0, -9999.0]]), 0, 1, STEP,
                    -9999.0, "float32")
        bh = _write(tmp_path / "bh.tif", np.array([[1413.0, 28.0, -9999.0]]), 0, 1, STEP,
                    -9999.0, "float32")
        wsf.scale_raster(bf, str(tmp_path / "bf01.tif"), wsf.BF_PERCENT_TO_FRACTION)
        wsf.scale_raster(bh, str(tmp_path / "bhm.tif"), wsf.BH_DM_TO_M)
        np.testing.assert_allclose(_read(tmp_path / "bf01.tif")[0], [[0.5, 0.0, -9999.0]])
        np.testing.assert_allclose(_read(tmp_path / "bhm.tif")[0], [[141.3, 2.8, -9999.0]],
                                   rtol=1e-6)

    def test_warps_average_native_pixels_not_overviews(self, wsf, tmp_path):
        # The WSF3D V02 files carry internal overviews. gdalwarp's default
        # (-ovr AUTO) reads the 8x one for a 1-km target; the mean must come
        # from the native pixels. Checkerboard 0/80 %: native mean 40, a
        # nearest overview holds a single colour.
        from osgeo import gdal
        npx = wsf.NATIVE_PIXEL_DEG
        n = int(np.ceil(STEP / npx)) * 8
        west, north = 20.0, 10.0 + STEP
        board = np.where(np.add.outer(np.arange(n), np.arange(n)) % 2 == 0, 80, 0)
        src = _write(tmp_path / "bf.tif", board, west, north, npx, 255, "uint8")
        ds = gdal.Open(src, gdal.GA_Update)
        ds.BuildOverviews("NEAREST", [2, 4, 8])
        ds = None
        tmpl = _write(tmp_path / "tmpl.tif", np.zeros((1, 1)), west, north, STEP, 0, "uint16")
        out = wsf.process_bf(src, str(tmp_path / "out.tif"), wsf.get_template_info(tmpl))
        assert _read(out)[0][0, 0] == pytest.approx(40.0, abs=1.0)

    def test_full_run_from_native_rasters(self, wsf, tmp_path):
        # 2 x 2 one-km cells at 55 N, native 2.8" grid. Half the native pixels
        # are outside the settlement mask (nodata); the rest have 40 % building
        # cover, 10 m (100 dm) height and BV = BF x area x height.
        west, north = 20.0, 55.0 + 2 * STEP
        npx = wsf.NATIVE_PIXEL_DEG
        n = int(np.ceil(2 * STEP / npx)) + 2
        lat_c = north + npx - (np.arange(n) + 0.5) * npx
        settle = (np.add.outer(np.arange(n), np.arange(n)) % 2) == 0
        bf = np.where(settle, 40, 255)
        bh = np.where(settle, 100, -32767)
        bv = np.where(settle, np.rint(0.4 * wsf.native_pixel_area_m2(lat_c)[:, None] * 10.0),
                      -32767)
        nat = {"BF": _write(tmp_path / "BF.tif", bf, west - npx, north + npx, npx, 255, "uint8"),
               "BH": _write(tmp_path / "BH.tif", bh, west - npx, north + npx, npx, -32767, "int16"),
               "BV": _write(tmp_path / "BV.tif", bv, west - npx, north + npx, npx, -32767, "int32")}
        tmpl = _write(tmp_path / "tmpl.tif", np.zeros((2, 2)), west, north, STEP, 0, "uint16")
        outs = wsf.run(nat, tmpl, str(tmp_path / "out"))
        np.testing.assert_allclose(_read(outs["BF"])[0], 0.4, rtol=1e-6)
        np.testing.assert_allclose(_read(outs["BH"])[0], 10.0, rtol=1e-6)
        np.testing.assert_allclose(_read(outs["BV"])[0], 4.0, rtol=1e-3)
        names = {k: Path(v).name for k, v in outs.items()}
        assert names == {"BF": "WSF3D_BF_fraction__toTemplate.tif",
                         "BH": "WSF3D_BH_m__toTemplate.tif",
                         "BV": "WSF3D_BVdensity_m3_per_m2__toTemplate.tif"}
        # units-only route from the native-unit warps gives the same rasters
        again = wsf.run(None, tmpl, str(tmp_path / "again"),
                        from_warped=str(tmp_path / "out" / "_warped"))
        for k in outs:
            np.testing.assert_array_equal(_read(again[k])[0], _read(outs[k])[0])


class TestWsf3dUtilEntry:

    def test_missing_inputs_stop_the_run_before_any_folder_is_made(self, wsf, tmp_path):
        tmpl = _write(tmp_path / "tmpl.tif", np.zeros((2, 2)), 0.0, 1.0, STEP, 0, "uint16")
        missing = {k: str(tmp_path / f"{k}.tif") for k in ("BF", "BH", "BV")}
        with pytest.raises(FileNotFoundError):
            wsf.run(missing, tmpl, str(tmp_path / "out"))
        with pytest.raises(FileNotFoundError):
            wsf.run(None, tmpl, str(tmp_path / "out2"), from_warped=str(tmp_path / "nowhere"))
        assert not (tmp_path / "out").exists() and not (tmp_path / "out2").exists()

    def test_outputs_default_to_the_processed_wsf3d_folder(self, wsf):
        cfg = _load(REPO / "src" / "urban_land_projections" / "pipeline_config.py")
        args = wsf.parse_args([])
        assert Path(args.out_dir) == Path(cfg.WSF3D_DIR)
        assert not Path(args.out_dir).is_relative_to(Path(wsf.WSF_ROOT))


# ── WSF3D zonal step (03_building_volume) ─────────────────────────────────────────────────
@pytest.fixture(scope="module")
def zonal():
    return _load(BUILDING_VOLUME)


def _zonal_setup(tmp_path, bf_scale=1.0, bh_scale=1.0, codes=("ADO", "HTI")):
    """2 units on a 4 x 6 grid; rasters in density, fraction and metres unless scaled."""
    import pandas as pd
    ent = np.array([[1, 1, 1, 2, 2, 0],
                    [1, 1, 1, 2, 2, 0],
                    [1, 1, 0, 2, 2, 0],
                    [0, 0, 0, 2, 2, 0]], dtype=np.int32)
    row_area = np.array([1.0, 2.0, 3.0, 4.0])
    cache = tmp_path / "cache"
    cache.mkdir()
    np.save(cache / "ent_id.npy", ent)
    np.save(cache / "row_area_km2.npy", row_area)
    np.save(cache / "n_pixels.npy", np.bincount(ent.ravel(), minlength=3))
    np.save(cache / "land_area_km2.npy",
            np.bincount(ent.ravel(), weights=np.repeat(row_area, 6), minlength=3))
    pd.DataFrame({"rid": [1, 2], "wb_a3": list(codes), "unit_id": list(codes),
                  "unit_name": ["Andorra", "Haiti"], "sovereign": ["AND", "HTI"],
                  "adm2_eq_adm1_country": [False, False]}).to_csv(cache / "rid_meta.csv",
                                                                   index=False)
    nd = -9999.0
    bv = np.array([[0.2, 0.0, nd, 1.0, 0.5, 9.0],
                   [0.4, nd, 0.1, nd, 0.5, 9.0],
                   [nd, 0.3, 7.0, 2.0, nd, 9.0],
                   [5.0, 5.0, 5.0, 0.0, 1.5, 9.0]])
    bf = np.where(bv == nd, nd, np.where(bv > 0, 0.25, 0.0)) * np.where(bv == nd, 1, bf_scale)
    bh = np.where(bv > 0, 8.0, nd) * np.where(bv > 0, bh_scale, 1)
    d = tmp_path / "wsf3d"
    d.mkdir()
    names = {"BV": "WSF3D_BVdensity_m3_per_m2__toTemplate.tif",
             "BF": "WSF3D_BF_fraction__toTemplate.tif", "BH": "WSF3D_BH_m__toTemplate.tif"}
    for key, arr in (("BV", bv), ("BF", bf), ("BH", bh)):
        _write(d / names[key], arr, 0.0, 10.0, STEP, nd, "float32")
    tmpl = _write(tmp_path / "tmpl.tif", np.zeros(ent.shape), 0.0, 10.0, STEP, 0, "uint16")
    return cache, d, tmpl, ent, row_area, bv


class TestWsf3dZonal:

    def test_area_weighted_country_values_in_the_new_units(self, zonal, tmp_path):
        import pandas as pd
        cache, d, tmpl, ent, row_area, bv = _zonal_setup(tmp_path)
        out = tmp_path / "building_volume_by_country.csv"
        zonal.run(d, cache, tmpl, out)
        got = pd.read_csv(out).set_index("wb_a3")
        assert list(got.reset_index().columns) == [
            "wb_a3", "wb_a3_shp", "unit_name", "n_cells", "n_cells_wsf", "n_cells_bh",
            "land_area_km2", "WSF3D_BV_density_m3_per_m2", "WSF3D_BF", "WSF3D_BH_m"]
        w = np.repeat(row_area, 6).reshape(ent.shape)
        for code, rid in (("AND", 1), ("HTI", 2)):
            unit = ent == rid
            ok = unit & (bv != -9999.0)
            built = unit & (bv > 0)
            row = got.loc[code]
            assert row["wb_a3_shp"] == {"AND": "ADO", "HTI": "HTI"}[code]
            assert row["n_cells"] == unit.sum()
            assert row["n_cells_wsf"] == ok.sum() and row["n_cells_bh"] == built.sum()
            assert row["WSF3D_BV_density_m3_per_m2"] == pytest.approx(
                (w[ok] * bv[ok]).sum() / w[ok].sum())
            assert row["WSF3D_BF"] == pytest.approx(
                (w[ok] * np.where(bv[ok] > 0, 0.25, 0.0)).sum() / w[ok].sum())
            assert row["WSF3D_BH_m"] == pytest.approx(8.0)

    @pytest.mark.parametrize("scales", [(100.0, 1.0), (1.0, 200.0)])
    def test_old_units_are_refused(self, zonal, tmp_path, scales):
        # building fraction in % (25) or height in dm (1600) must stop the step
        cache, d, tmpl, *_ = _zonal_setup(tmp_path, bf_scale=scales[0], bh_scale=scales[1])
        with pytest.raises(ValueError, match="units"):
            zonal.run(d, cache, tmpl, tmp_path / "x.csv")

    def test_volume_in_m3_per_native_pixel_is_refused(self, zonal, tmp_path):
        cache, d, tmpl, ent, *_ = _zonal_setup(tmp_path)
        _write(d / "WSF3D_BVdensity_m3_per_m2__toTemplate.tif", np.full(ent.shape, 5000.0),
               0.0, 10.0, STEP, -9999.0, "float32")
        with pytest.raises(ValueError, match="units"):
            zonal.run(d, cache, tmpl, tmp_path / "x.csv")

    def test_duplicate_codes_after_the_remap_are_refused(self, zonal, tmp_path):
        cache, d, tmpl, *_ = _zonal_setup(tmp_path, codes=("ADO", "AND"))
        with pytest.raises(ValueError, match="duplicate"):
            zonal.run(d, cache, tmpl, tmp_path / "x.csv")

    def test_raster_off_the_template_grid_is_refused(self, zonal, tmp_path):
        cache, d, tmpl, ent, *_ = _zonal_setup(tmp_path)
        _write(d / "WSF3D_BF_fraction__toTemplate.tif", np.zeros(ent.shape), 0.5, 10.0,
               STEP, -9999.0, "float32")
        with pytest.raises(ValueError, match="grid"):
            zonal.run(d, cache, tmpl, tmp_path / "x.csv")


# ── NTL fill value in the H5 -> 1-km utilities ────────────────────────────────
NTL_UTILS = [REPO / "01_download" / "14_viirs_annual_to_1km.py",
             REPO / "01_download" / "15_viirs_monthly_to_1km.py"]


@pytest.mark.parametrize("path", NTL_UTILS, ids=lambda p: p.stem)
class TestNtlFillValue:

    def test_composite_uses_the_hdf_fill_value(self, path):
        mod = _load(path)
        _, src_nodata, dst_nodata = mod._dtype_nodata_for_field(mod.TARGET_FIELD)
        assert src_nodata == pytest.approx(-999.9) and dst_nodata == -9999.0
        cmd = mod._translate_cmd((10, 20, 20, 10), "Float32", src_nodata)
        assert "-a_nodata -999.9" in cmd

    def test_default_product_is_the_canonical_allangle_composite(self, path):
        # the night-lights inputs (pipeline_config NTL dirs) are AllAngle_Snow_Free
        mod = _load(path)
        cfg = _load(REPO / "src" / "urban_land_projections" / "pipeline_config.py")
        assert mod.TARGET_FIELD == "AllAngle_Composite_Snow_Free"
        assert cfg.NTL_ANNUAL_DIR.name.startswith(mod.TAG)

    def test_warp_averages_the_valid_subpixels_only(self, path, tmp_path):
        from osgeo import gdal
        mod = _load(path)
        fill = -999.9
        # 1/240 deg source: 2 x 2 subpixels per 1/120 deg cell, three cells
        src = np.array([[fill, 10.0, 5.0, 5.0, fill, fill],
                        [20.0, 30.0, 5.0, 5.0, fill, fill]])
        tile = _write(tmp_path / "tile.tif", src, 10.0, 20.0, 1 / 240, fill, "float32")
        grid = (10.0, 20.0 - STEP, 10.0 + 3 * STEP, 20.0, STEP, STEP, "EPSG:4326")
        out = tmp_path / "out.tif"
        mod.warp_sources_to_template([tile], str(out), "average", gdal.GDT_Float32,
                                     src_nodata=fill, dst_nodata=-9999.0, grid=grid)
        got, nodata = _read(out)
        np.testing.assert_allclose(got, [[20.0, 5.0, -9999.0]], rtol=1e-6)
        assert nodata == -9999.0
        assert not ((got > -1000) & (got < 0)).any()


# ── 01_night_lights_annual names the first and last NTL years ─────────────────────────────────
NTL_ANNUAL_PY = REPO / "04_independent_evidence" / "01_night_lights_annual.py"


class TestNtlSlopeRow:

    def test_endpoint_columns_name_the_first_and_last_ntl_years(self):
        ntl_annual = _load(NTL_ANNUAL_PY)
        first, last = ntl_annual.NTL_YEARS[0], ntl_annual.NTL_YEARS[-1]
        assert (first, last) == (2014, 2024)
        years = np.arange(first, last + 1, dtype=float)
        row = ntl_annual.slope_row("AND", years, 10 + 0.5 * (years - first))
        assert list(row) == ["wb_a3", "n_years", "slope_NTL_per_yr", "intercept_NTL",
                             f"ntl_{first}", f"ntl_{last}", f"delta_{first}_{last}",
                             "frac_change"]
        assert row["n_years"] == 11 and row["slope_NTL_per_yr"] == pytest.approx(0.5)
        assert (row[f"ntl_{first}"], row[f"ntl_{last}"]) == (10.0, 15.0)
        assert row[f"delta_{first}_{last}"] == 5.0 and row["frac_change"] == 0.5

    def test_a_missing_endpoint_year_is_not_relabelled(self):
        ntl_annual = _load(NTL_ANNUAL_PY)
        years = np.arange(2015, 2025, dtype=float)               # no 2014 value
        row = ntl_annual.slope_row("XXX", years, years - 2000.0)
        assert np.isnan(row["ntl_2014"]) and np.isnan(row["delta_2014_2024"])
        assert row["ntl_2024"] == 24.0 and np.isnan(row["frac_change"])


# ── Night-lights defaults, Mann-Kendall table, HTI/IRQ ────────────────────────
NTL_MONTHLY_PY = REPO / "04_independent_evidence" / "02_night_lights_monthly.py"


class TestNtlS06Steps:

    @pytest.mark.parametrize("path", [NTL_ANNUAL_PY, NTL_MONTHLY_PY], ids=["01_night_lights_annual", "02_night_lights_monthly"])
    def test_inputs_and_outputs_default_to_the_run(self, path, tmp_path):
        import os
        import subprocess
        code = ("import importlib.util; "
                f"spec = importlib.util.spec_from_file_location('m', {str(path)!r}); "
                "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
                "print(m.ADM0_RID_TIF, m.ADM0_META_CSV, m.OUT_DIR, m.OUT_TRAJ.parent, "
                "m.OUT_SLOPE.parent)")
        env = {**os.environ, "PROJ_OUT_ROOT": str(tmp_path),
               "PYTHONPATH": os.pathsep.join([str(REPO / "src"), os.environ.get("PYTHONPATH", "")])}
        out = subprocess.run([sys.executable, "-c", code], env=env, check=True,
                             capture_output=True, text=True).stdout.split()
        series_dir, evidence_dir = tmp_path / "03_country_series", tmp_path / "04_independent_evidence"
        assert out == [str(series_dir / "country_id_1km.tif"), str(series_dir / "country_id_1km_meta.csv"),
                       str(evidence_dir), str(evidence_dir), str(evidence_dir)]

    def test_ntl_annual_writes_the_mann_kendall_table(self):
        from scipy.stats import kendalltau
        ntl_annual = _load(NTL_ANNUAL_PY)
        assert ntl_annual.OUT_MK == ntl_annual.OUT_DIR / "night_lights_annual_mann_kendall.csv"
        years = np.arange(2014, 2025, dtype=float)
        vals = np.array([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5], dtype=float)
        tau, p = kendalltau(years, vals)
        assert ntl_annual.mk_row("AND", years, vals) == {"wb_a3": "AND", "mk_tau": tau,
                                                   "mk_pvalue": p, "n_years": 11}
        short = ntl_annual.mk_row("XXX", years[:2], vals[:2])
        assert np.isnan(short["mk_tau"]) and np.isnan(short["mk_pvalue"])
        # a constant series (zero light all years, e.g. CCK, PCN, TKL) has no
        # trend: tau 0, P 1, as in the deposited table (kendalltau gives NaN)
        flat = ntl_annual.mk_row("CCK", years, np.zeros(11))
        assert (flat["mk_tau"], flat["mk_pvalue"]) == (0.0, 1.0)

    def test_units_without_wb_a3_fall_back_to_iso_a3(self, tmp_path):
        import geopandas as gpd
        from shapely.geometry import box
        ntl_annual = _load(NTL_ANNUAL_PY)
        west, north = 10.0, 20.0
        tmpl = _write(tmp_path / "tmpl.tif", np.zeros((12, 12)), west, north, STEP, 0, "uint16")
        weights = np.ones((12, 12)) * np.linspace(1, 2, 12)[:, None]
        area = _write(tmp_path / "area.tif", weights, west, north, STEP, None, "float32")
        ntl_a = np.full((12, 12), 5.0)
        ntl_a[3, 3] = -999.9                                   # fill inside: dropped
        ntl_b = np.full((12, 12), 7.0)
        rasters = [(2014, _write(tmp_path / "a.tif", ntl_a, west, north, STEP, None, "float32")),
                   (2015, _write(tmp_path / "b.tif", ntl_b, west, north, STEP, None, "float32"))]
        cells = box(west + 2 * STEP, north - 6 * STEP, west + 6 * STEP, north - 2 * STEP)
        other = box(west + 8 * STEP, north - 10 * STEP, west + 10 * STEP, north - 8 * STEP)
        shp = tmp_path / "adm0.gpkg"
        gpd.GeoDataFrame({"WB_A3": ["AAA", None], "ISO_A3": ["AAA", "HTI"],
                          "geometry": [other, cells]}, crs="EPSG:4326").to_file(shp)
        assert list(ntl_annual.null_wb_a3_units(shp)) == ["HTI"]
        kw = dict(shp_path=shp, template_tif=tmpl, pixel_area_tif=area)
        rows = ntl_annual.null_wb_a3_trajectory({"AAA"}, rasters, "ntl_year", **kw)
        assert rows["wb_a3"].tolist() == ["HTI", "HTI"] and rows["rid"].eq(-1).all()
        inside = np.zeros((12, 12), bool)
        inside[2:6, 2:6] = True
        ok_a = inside.copy()
        ok_a[3, 3] = False
        got = rows.set_index("ntl_year")
        assert got.loc[2014, "mean_ntl_areawt"] == pytest.approx(5.0)
        assert got.loc[2015, "mean_ntl_areawt"] == pytest.approx(7.0)
        assert got.loc[2014, "land_area_km2"] == pytest.approx(weights[ok_a].sum())
        assert got.loc[2015, "land_area_km2"] == pytest.approx(weights[inside].sum())
        assert ntl_annual.null_wb_a3_trajectory({"AAA", "HTI"}, rasters, "ntl_year", **kw).empty

    def test_both_steps_use_the_shared_fallback(self):
        from urban_land_projections import night_lights
        assert _load(NTL_ANNUAL_PY).null_wb_a3_trajectory is night_lights.null_wb_a3_trajectory
        assert _load(NTL_MONTHLY_PY).null_wb_a3_trajectory is night_lights.null_wb_a3_trajectory


def _unused_imports(path):
    import ast
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    imported = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                imported[(a.asname or a.name).split(".")[0]] = node.lineno
        elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
            for a in node.names:
                imported[a.asname or a.name] = node.lineno
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    return sorted(name for name in imported if name not in used)


@pytest.mark.parametrize("path", [UTIL_WSF, UTIL_WSF_GDAL, BUILDING_VOLUME,
                                  *NTL_UTILS, Path(__file__)], ids=lambda p: Path(p).stem)
def test_data_modules_have_no_unused_imports(path):
    assert _unused_imports(path) == []
