#!/usr/bin/env python3
"""
Regional reference data: the Urban Atlas, NLCD and CLCD comparison (ED 6, SI 3, SI 16),
the Urban Atlas download and its 1-km gridding.

- 10_urban_atlas_to_1km rasterises each city on a sub-grid aligned to the 1/120-degree
  template, counts urban and FUA-footprint sub-cells per template cell, keeps
  a cell only when >= 50 % of it is inside the FUA, and mosaics cities by
  summing counts. It takes an explicit --out-dir.
- ED 6 and SI 3 read every raster on the reference's cells: windows use
  rounded, not floored, offsets (GISA/ESRI store a pixel size a hair above
  1/120 deg) and are checked against the reference window.
- ED 6: the USA panel is built under the NLCD (CONUS) mask like China/Europe,
  means are area-weighted, and each year uses only products observed in that
  exact year.
- SI 3: product zeros are kept (valid cells = reference mask) and the bars are
  area-weighted mean biases, not medians over product > 0 pixels; CHEN is
  flagged binary through BINARY_FAMILIES.
- SI 16: NLCD counts only where it covers the unit, as urban / covered area.

The scripts are imported, never run: only helpers are called, on tiny
synthetic rasters in a temporary directory.

Urban Atlas replacement packages: 10_urban_atlas_to_1km takes replacement city
packages for the ones that are corrupt inside the yearly archives
(2018 Wien, Innsbruck, Ljubljana; 2021 Lodz, Krakow, Istanbul, Afyonkarahisar,
Blackpool: "Fatal error parsing feature" when read).

- A replacement zip with the same file name as an inner city zip is used instead
  of that member; every other city still comes from the yearly archive.
- A replacement whose name matches no city of the archive is an error, so a
  misnamed download cannot be skipped silently.
- Replacement files are never deleted by the extraction loop.
- A city package that is missing from a yearly archive (the 2021 archive of
  March 2026 lacks six FUAs that CLMS lists) is added from --add-dir; a name
  that is already in the archive or belongs to another year is an error, and
  an added package without a vector layer stops the run.
"""

import importlib.util
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent

FIG_DIR = REPO / "07_figures"

UA_TO_1KM = REPO / "01_download" / "10_urban_atlas_to_1km.py"

RES = 1.0 / 120.0

GISA_RES = 0.008333333333333337          # stored pixel size of GISA / ESRI


def _load(path: Path):
    """Import a script by path (cached) without running main()."""
    name = f"_regional_{path.stem}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod  # register before exec (Python 3.13 dataclass rule)
        spec.loader.exec_module(mod)
    return sys.modules[name]


def _fig(stem):
    return _load(FIG_DIR / f"{stem}.py")


class _Src:
    """Header-only stand-in for an open rasterio dataset."""

    def __init__(self, res, height=19201, width=43201, descriptions=None):
        from rasterio.transform import Affine
        self.transform = Affine(res, 0.0, -180.0, 0.0, -res, 80.0)
        self.height, self.width = height, width
        self.descriptions = tuple(descriptions or ())
        self.count = len(self.descriptions)
        self.name = "stub"


def _write_tif(path, bands, res, nodata, dtype, years, left=-180.0, top=80.0):
    import rasterio
    from rasterio.transform import Affine
    arr = np.asarray(bands)
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1],
                       width=arr.shape[2], count=arr.shape[0], dtype=dtype,
                       crs="EPSG:4326", nodata=nodata,
                       transform=Affine(res, 0.0, left, 0.0, -res, top)) as dst:
        dst.write(arr.astype(dtype))
        for i, y in enumerate(years, start=1):
            dst.set_band_description(i, f"b{y}")
    return str(path)


# Region used by the raster tests: rows 60-69, columns 60-71 of a grid with
# the template origin. The "GISA-like" products below use a pixel size
# 1e-9 larger than 1/120, so a floored window starts at row/col 59.
BOX = {"lat": (79.5 - 10 * RES, 79.5), "lon": (-179.5, -179.5 + 12 * RES)}

WIDE_RES = RES * (1 + 1e-9)

# cos(latitude) of the 10 rows of BOX: the area weight of each row
ROW_W = np.cos(np.deg2rad(79.5 - (np.arange(10) + 0.5) * RES))


# ── 10_urban_atlas_to_1km: Urban Atlas gridding ─────────────────────────────────────────────
class TestUrbanAtlasGridding:

    GRID = {"res": RES, "left": -180.0, "top": 80.0, "crs": "EPSG:4326"}

    def _cell(self, r, c, frac_lon=1.0, frac_lat=1.0, lon0=0.0):
        """Box from the NW corner of template cell (r, c) (+ fractional extent)."""
        from shapely.geometry import box
        x0 = -180.0 + c * RES + lon0 * RES
        y1 = 80.0 - r * RES
        return box(x0, y1 - frac_lat * RES, x0 + frac_lon * RES, y1)

    def test_twelve_urban_classes(self):
        s = _load(UA_TO_1KM)
        assert s.URBAN_CLASSES == {11100, 11210, 11220, 11230, 11240, 11300,
                                   12100, 12210, 12220, 12230, 12300, 12400}

    def test_counts_land_on_the_template_cells_without_drift(self):
        gpd = pytest.importorskip("geopandas")
        s = _load(UA_TO_1KM)
        # an urban block of 3 x 40 template cells far from its NW corner:
        # 0.008-degree blocks would drift by ~1.7 cells over 40 cells
        geoms = gpd.GeoSeries([self._cell(1000, 30000, frac_lon=40, frac_lat=3)],
                              crs="EPSG:4326")
        r0, c0, urban, fp = s.rasterize_city_counts(geoms, [True], self.GRID)
        assert (r0, c0) == (1000, 30000)
        assert urban.shape == (3, 40)
        assert (urban == 100).all() and (fp == 100).all()

    def test_urban_fraction_is_share_of_whole_cell(self):
        gpd = pytest.importorskip("geopandas")
        s = _load(UA_TO_1KM)
        # cell (500, 500): 40 % urban fabric + 60 % agriculture, both in the FUA
        geoms = gpd.GeoSeries([self._cell(500, 500, frac_lon=0.4),
                               self._cell(500, 500, frac_lon=0.6, lon0=0.4)],
                              crs="EPSG:4326")
        r0, c0, urban, fp = s.rasterize_city_counts(geoms, [True, False], self.GRID)
        assert (urban[0, 0], fp[0, 0]) == (40, 100)
        frac, valid = s.finalize_mosaic(urban, fp, 100)
        assert valid[0, 0] and frac[0, 0] == pytest.approx(0.4)

    def test_valid_mask_needs_half_the_cell_inside_the_fua(self):
        s = _load(UA_TO_1KM)
        urban = np.array([[30, 30, 0]], dtype=np.uint32)
        fp = np.array([[30, 60, 0]], dtype=np.uint32)
        frac, valid = s.finalize_mosaic(urban, fp, 100)
        assert valid.tolist() == [[False, True, False]]
        assert frac[0, 0] == s.NODATA and frac[0, 2] == s.NODATA
        assert frac[0, 1] == pytest.approx(0.30)   # urban / whole cell

    def test_mosaic_adds_neighbouring_cities_and_averages_overlap(self):
        s = _load(UA_TO_1KM)
        # two FUAs share a border cell (half each); a duplicated FUA overlaps
        urban = np.array([[20 + 30, 2 * 40]], dtype=np.uint32)
        fp = np.array([[50 + 50, 2 * 100]], dtype=np.uint32)
        frac, valid = s.finalize_mosaic(urban, fp, 100)
        assert valid.all()
        assert frac[0, 0] == pytest.approx(0.50)   # summed, not averaged with 0
        assert frac[0, 1] == pytest.approx(0.40)   # overlap averaged, not 0.8

    def test_cell_span_covers_partial_cells(self):
        s = _load(UA_TO_1KM)
        b = (-180 + 10.2 * RES, 80 - 7.5 * RES, -180 + 12.0 * RES, 80 - 5.0 * RES)
        assert s.city_cell_span(b, self.GRID) == (5, 8, 10, 12)

    def test_out_dir_argument(self, monkeypatch, tmp_path):
        s = _load(UA_TO_1KM)
        calls = []
        monkeypatch.setattr(s, "process_year",
                            lambda year, out_dir=s.OUT_DIR, override_dir=None, add_dir=None:
                            calls.append((year, out_dir)))
        monkeypatch.setattr(sys, "argv", ["10_urban_atlas_to_1km", "--year", "2018",
                                          "--out-dir", str(tmp_path)])
        s.main()
        monkeypatch.setattr(sys, "argv", ["10_urban_atlas_to_1km", "--year", "2012"])
        s.main()
        assert calls == [(2018, str(tmp_path)), (2012, s.OUT_DIR)]


# ── Window alignment ─────────────────────────────────────────────────────────
class TestTemplateWindows:

    USA = {"lat": (24.5, 49.5), "lon": (-125.0, -66.5)}

    def test_gisa_pixel_size_gets_template_offsets_in_ed06(self):
        ed06 = _fig("ed06_regional_reference")
        w_tmpl = ed06._region_window(_Src(RES), self.USA)
        w_gisa = ed06._region_window(_Src(GISA_RES), self.USA)
        assert (w_tmpl.row_off, w_tmpl.col_off) == (3660, 6600)
        assert (w_gisa.row_off, w_gisa.col_off, w_gisa.height, w_gisa.width) == \
            (3660, 6600, 3000, 7020)

    def test_gisa_pixel_size_gets_template_offsets_in_si03(self):
        si03 = _fig("si03_regional_reference_single_year")
        w = si03._region_window(_Src(GISA_RES), self.USA["lat"], self.USA["lon"])
        assert (w.row_off, w.col_off, w.height, w.width) == (3660, 6600, 3000, 7020)

    def test_shifted_window_is_rejected(self):
        from rasterio.windows import Window
        ed06 = _fig("ed06_regional_reference")
        src = _Src(RES)
        win = ed06._region_window(src, self.USA)
        ref = ed06.RefGrid(ed06.rasterio.windows.bounds(win, src.transform),
                           (3000, 7020), np.ones(3000))
        ed06._check_same_cells(src, win, ref)            # same cells: fine
        with pytest.raises(ValueError):
            ed06._check_same_cells(src, Window(6599, 3659, 7020, 3000), ref)


# ── ED 6 ──────────────────────────────────────────────────────────────────────
class TestED06:

    def test_observed_band_is_exact_year_and_observed_only(self):
        ed06 = _fig("ed06_regional_reference")
        gisd = _Src(RES, descriptions=[f"GISD30_{y}" for y in range(1985, 2021)])
        assert ed06._observed_band(gisd, "GISD30", 2018) is None   # forward fill
        assert ed06._observed_band(gisd, "GISD30", 2020) == 36
        c3s = _Src(RES, descriptions=[f"C3S_{y}" for y in range(1992, 2024)])
        assert ed06._observed_band(c3s, "C3S", 1999) is None       # zero fill
        assert ed06._observed_band(c3s, "C3S", 2021) == 30
        wsf = _Src(RES, descriptions=[f"WSF_{y}" for y in range(1985, 2016)])
        assert ed06._observed_band(wsf, "WSF_1985_2015", 2021) is None  # no nearest

    def test_area_mean_weights_rows_by_cell_area(self):
        ed06 = _fig("ed06_regional_reference")
        data = np.array([[1.0, 1.0], [0.0, 0.0]])
        mask = np.ones_like(data, dtype=bool)
        w = np.cos(np.deg2rad([0.0, 60.0]))           # 1.0 and 0.5
        assert ed06._area_mean_pct(data, mask, w) == pytest.approx(100 / 1.5)

    def test_offsets_pair_the_same_year_only(self):
        ed06 = _fig("ed06_regional_reference")
        sat = pd.DataFrame({"year": [2015, 2020], "median": [2.0, 3.0]})
        gt = pd.DataFrame({"year": [2015, 2018, 2020], "gt": [2.5, 9.9, 4.0]})
        assert ed06._paired_offsets(sat, gt) == pytest.approx([-0.5, -1.0])

    def test_usa_panel_uses_the_nlcd_mask_and_exact_years(self, tmp_path, monkeypatch):
        ed06 = _fig("ed06_regional_reference")
        shape = (80, 80)
        nlcd = np.full((2,) + shape, -1, dtype=np.int16)    # outside CONUS = nodata
        nlcd[:, 60:70, 60:66] = 0                            # CONUS part of the box
        nlcd[:, 60, 60] = 5000
        prod = np.zeros((2,) + shape, dtype=np.uint16)
        prod[:, 60, 60] = 10000                              # aligned with NLCD's cell
        prod[:, 60:70, 66:72] = 10000                        # urban outside NLCD coverage
        paths = {
            "NLCD": _write_tif(tmp_path / "nlcd.tif", nlcd, RES, -1, "int16", (2019, 2020)),
            "GISA": _write_tif(tmp_path / "gisa.tif", prod, WIDE_RES, 0, "uint16", (2019, 2020)),
            "GHSL": _write_tif(tmp_path / "ghsl.tif", prod[:1], RES, 0, "uint16", (2015,)),
        }
        monkeypatch.setattr(ed06, "CURRENT_PRODUCTS", paths)
        monkeypatch.setattr(ed06, "OBS_PRODUCTS", ["GHSL", "GISA"])
        monkeypatch.setattr(ed06, "NLCD_YEARS", [2019, 2020])
        sat, gt = ed06._trajectory_usa(BOX)
        # NLCD: one 50 % cell (top row) among 60 CONUS cells, area-weighted
        den = 6 * ROW_W.sum()
        assert gt["gt"].tolist() == pytest.approx([100 * 0.5 * ROW_W[0] / den] * 2)
        # GISA on the same 60 cells only (zeros kept, urban outside NLCD ignored);
        # GHSL has no 2019/2020 band, so it is not carried forward from 2015
        assert sat["median"].tolist() == pytest.approx([100 * 1.0 * ROW_W[0] / den] * 2)
        assert sat["n_products"].tolist() == [1, 1]

    def test_render_fits_the_data_and_labels_variable_n(self, monkeypatch):
        ed06 = _fig("ed06_regional_reference")
        figs = []
        # capture the figure instead of writing it
        monkeypatch.setattr(ed06, "save_fig",
                            lambda fig, name, **kw: figs.append(fig) or name)
        sat = pd.DataFrame({"year": [2018, 2021], "median": [2.0, 2.1],
                            "q25": [1.8, 1.9], "q75": [2.2, 2.3], "n_products": [3, 3]})
        gt = pd.DataFrame({"year": [2018, 2021], "gt": [3.4, 3.5]})
        # Europe: reference ~12 %, offset ~-4.3 pp
        eu_sat = sat.assign(median=[7.6, 7.7])
        eu_gt = gt.assign(gt=[11.9, 12.0])
        ed06.render(sat, gt, sat, gt, eu_sat, eu_gt)
        ax_a, ax_b = figs[0].axes[:2]
        try:
            assert ax_a.get_ylim()[1] >= 12.0            # no clipped series
            assert ax_b.get_ylim()[0] <= -4.3 - 0.25      # no clipped offset
            labels = [t.get_text() for t in ax_a.get_legend().get_texts()]
            assert "Global-product median (up to 6 products)" in labels
        finally:
            ed06.plt.close("all")

    def test_misaligned_product_raises(self, tmp_path, monkeypatch):
        ed06 = _fig("ed06_regional_reference")
        nlcd = np.zeros((1, 80, 80), dtype=np.int16)
        paths = {
            "NLCD": _write_tif(tmp_path / "nlcd.tif", nlcd, RES, -1, "int16", (2020,)),
            # half a cell west of the template: not the same cells
            "GISA": _write_tif(tmp_path / "gisa.tif", nlcd.astype(np.uint16), RES, 0,
                               "uint16", (2020,), left=-180.0 - RES / 2),
        }
        monkeypatch.setattr(ed06, "CURRENT_PRODUCTS", paths)
        monkeypatch.setattr(ed06, "OBS_PRODUCTS", ["GISA"])
        monkeypatch.setattr(ed06, "NLCD_YEARS", [2020])
        with pytest.raises(ValueError):
            ed06._trajectory_usa(BOX)


# ── SI 3 ─────────────────────────────────────────────────────────────────────
class TestSI03:

    def _setup(self, tmp_path, monkeypatch):
        si03 = _fig("si03_regional_reference_single_year")
        shape = (80, 80)
        ref = np.full((1,) + shape, -9999.0, dtype=np.float32)
        ref[:, 60:70, 60:70] = 0.0                    # 100 valid cells (cols 70-71 not)
        ref[:, 60, 60:62] = 0.5                       # two half-urban cells
        obs = np.zeros((1,) + shape, dtype=np.uint16)
        obs[:, 60, 60:62] = 10000                     # product says fully urban
        obs[:, 65, 70] = 10000                        # outside the reference mask
        chen = np.zeros((1,) + shape, dtype=np.float32)
        chen[:, 60, 60] = 6.0                         # CHEN class 6 = urban
        gao = np.zeros((1,) + shape, dtype=np.float32)
        gao[:, 60, 60:62] = 0.5
        p = {
            "ref": _write_tif(tmp_path / "clcd.tif", ref, RES, -9999.0, "float32", (2020,)),
            "GISA": _write_tif(tmp_path / "gisa.tif", obs, WIDE_RES, 0, "uint16", (2020,)),
            "CHEN": _write_tif(tmp_path / "CHEN_SSP2.tif", chen, RES, 0.0, "float32", (2020,)),
            "GAO": _write_tif(tmp_path / "GAO_SSP2.tif", gao, RES, 0.0, "float32", (2020,)),
        }
        cfg = {"lat": BOX["lat"], "lon": BOX["lon"], "ref_path": p["ref"],
               "ref_year": 2020, "ref_name": "CLCD", "ref_scale": 1.0,
               "ref_nodata": -9999}
        monkeypatch.setattr(si03, "CURRENT_PRODUCTS", {"GISA": p["GISA"]})
        monkeypatch.setattr(si03, "SSP2_PRODUCTS", {
            "CHEN_0p008333deg_SSP2_RCP45_2020_2100": p["CHEN"],
            "GAO_0p008333deg_SSP2_2010_2100": p["GAO"]})
        return si03, cfg

    def test_zeros_kept_and_mean_bias_over_reference_cells(self, tmp_path, monkeypatch):
        si03, cfg = self._setup(tmp_path, monkeypatch)
        res = {r["product"]: r for r in si03.compute_biases("Test", cfg)}
        gisa = res["GISA"]
        assert gisa["n_pixels"] == 100                 # every reference cell, zeros kept
        # +0.5 on 2 top-row cells of 100, area-weighted (a per-pixel median is 0)
        expected = 100 * (2 * 0.5 * ROW_W[0]) / (10 * ROW_W.sum())
        assert gisa["mean_bias_pp"] == pytest.approx(expected)
        assert gisa["mae_pp"] == pytest.approx(expected)   # urban outside the mask ignored
        assert gisa["r"] == pytest.approx(1.0)        # aligned despite pixel size
        gao = res["GAO_SSP2"]
        assert gao["n_pixels"] == 100 and gao["mean_bias_pp"] == pytest.approx(0.0, abs=1e-9)

    def test_chen_is_flagged_binary(self, tmp_path, monkeypatch):
        si03, cfg = self._setup(tmp_path, monkeypatch)
        res = {r["product"]: r for r in si03.compute_biases("Test", cfg)}
        assert res["CHEN_SSP2"]["binary"] is True
        assert res["GAO_SSP2"]["binary"] is False
        assert res["CHEN_SSP2"]["n_pixels"] == 100

    def test_cache_round_trip_and_old_schema_rejected(self, tmp_path, monkeypatch):
        si03, cfg = self._setup(tmp_path, monkeypatch)
        results = {"China": si03.compute_biases("Test", cfg), "Europe": None, "USA": None}
        tidy = si03._results_to_tidy(results)
        assert list(tidy.columns) == si03.CACHE_COLS
        assert "mean_bias_pp" in si03.CACHE_COLS and "median_bias_pp" not in si03.CACHE_COLS
        back = si03._tidy_to_results(tidy)
        assert [r["mean_bias_pp"] for r in back["China"]] == \
            pytest.approx([r["mean_bias_pp"] for r in results["China"]])
        old = tmp_path / "old_cache.csv"
        pd.DataFrame(columns=["region", "product", "type", "binary", "median_bias_pp",
                              "mad_pp", "n_pixels", "r"]).to_csv(old, index=False)
        monkeypatch.setattr(si03, "CACHE_CSV", old)
        with pytest.raises(RuntimeError):
            si03._load_all_from_cache()


# ── SI 16 ─────────────────────────────────────────────────────────────────────
class TestSI16:

    def _cur(self):
        rows = [
            # NLCD: CONUS-only; 02_urban_land_by_country divides by the whole unit's land
            dict(product="NLCD", wb_a3="USA", year=2020, urban_area_km2=285.0,
                 land_area_km2=9454.0, valid_area_km2=7937.0, coverage_ratio=0.8395),
            dict(product="NLCD", wb_a3="CAN", year=2020, urban_area_km2=0.01,
                 land_area_km2=9000.0, valid_area_km2=3.5, coverage_ratio=0.0004),
            dict(product="NLCD", wb_a3="FRA", year=2020, urban_area_km2=0.0,
                 land_area_km2=550.0, valid_area_km2=0.0, coverage_ratio=0.0),
            dict(product="GHSL", wb_a3="FRA", year=2020, urban_area_km2=30.0,
                 land_area_km2=550.0, valid_area_km2=550.0, coverage_ratio=1.0),
        ]
        cur = pd.DataFrame(rows)
        cur["u_mean_area"] = cur["urban_area_km2"] / cur["land_area_km2"]
        return cur

    def test_nlcd_missing_outside_its_coverage(self):
        si16 = _fig("si16_product_agreement")
        cur = self._cur()
        out = si16._nlcd_missing_outside_coverage(cur)
        nlcd = out[out["product"] == "NLCD"]
        assert nlcd["wb_a3"].tolist() == ["USA"]
        assert nlcd["u_mean_area"].iloc[0] == pytest.approx(285.0 / 7937.0)
        ghsl = out[out["product"] == "GHSL"]
        assert ghsl["u_mean_area"].iloc[0] == pytest.approx(30.0 / 550.0)
        # the input frame is not modified
        assert len(cur) == 4 and cur.loc[0, "u_mean_area"] == pytest.approx(285.0 / 9454.0)

    def test_missing_coverage_columns_raise(self):
        si16 = _fig("si16_product_agreement")
        with pytest.raises(KeyError):
            si16._nlcd_missing_outside_coverage(
                self._cur().drop(columns=["coverage_ratio"]))


def _load_ua(path: Path):
    name = f"_ua_override_{path.stem}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def _city_zip(path: Path, payload: str):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("Data/city.gpkg", payload)


@pytest.fixture
def year_archive(tmp_path):
    inner = tmp_path / "inner"
    inner.mkdir()
    for city in ("CITY_A", "CITY_B"):
        _city_zip(inner / f"{city}.zip", f"archive {city}")
    archive = tmp_path / "UA_2018_3035_eu.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for city in ("CITY_A", "CITY_B"):
            z.write(inner / f"{city}.zip", f"UA_2018/{city}.zip")
    return archive


def test_replacement_is_used_and_kept(year_archive, tmp_path):
    s = _load_ua(UA_TO_1KM)
    override = tmp_path / "override"
    override.mkdir()
    _city_zip(override / "CITY_B.zip", "downloaded CITY_B")
    work = tmp_path / "work"
    work.mkdir()
    with zipfile.ZipFile(year_archive) as zf:
        overrides = s.load_overrides(str(override), zf.namelist())
        path_a, temp_a = s.open_city_zip(zf, "UA_2018/CITY_A.zip", str(work), overrides)
        path_b, temp_b = s.open_city_zip(zf, "UA_2018/CITY_B.zip", str(work), overrides)
    assert temp_a and Path(path_a).is_file()
    assert not temp_b and Path(path_b) == override / "CITY_B.zip"
    with zipfile.ZipFile(path_b) as z:
        assert z.read("Data/city.gpkg").decode() == "downloaded CITY_B"
    with zipfile.ZipFile(path_a) as z:
        assert z.read("Data/city.gpkg").decode() == "archive CITY_A"


def test_no_override_dir_reads_everything_from_the_archive(year_archive, tmp_path):
    s = _load_ua(UA_TO_1KM)
    with zipfile.ZipFile(year_archive) as zf:
        overrides = s.load_overrides(None, zf.namelist())
        path, temp = s.open_city_zip(zf, "UA_2018/CITY_B.zip", str(tmp_path), overrides)
    assert overrides == {} and temp and Path(path).is_file()


def test_unmatched_replacement_name_is_an_error(year_archive, tmp_path):
    s = _load_ua(UA_TO_1KM)
    override = tmp_path / "override"
    override.mkdir()
    _city_zip(override / "CITY_X.zip", "wrong city")
    with zipfile.ZipFile(year_archive) as zf, pytest.raises(ValueError, match="CITY_X"):
        s.load_overrides(str(override), zf.namelist())


def test_override_dir_argument(monkeypatch, tmp_path):
    s = _load_ua(UA_TO_1KM)
    calls = []
    monkeypatch.setattr(s, "process_year",
                        lambda year, out_dir=s.OUT_DIR, override_dir=None, add_dir=None:
                        calls.append((year, out_dir, override_dir, add_dir)))
    monkeypatch.setattr(sys, "argv", ["10_urban_atlas_to_1km", "--year", "2021", "--out-dir", str(tmp_path),
                                      "--override-dir", str(tmp_path / "ov"),
                                      "--add-dir", str(tmp_path / "add")])
    s.main()
    assert calls == [(2021, str(tmp_path), str(tmp_path / "ov"), str(tmp_path / "add"))]


# ── cities missing from the yearly archive ───────────────────────────────────
NEW_CITY = "CLMS_UA_LCU_S2018_V025ha_XX001L1_CITY_C_03035_V01_R01_20250101.zip"


def test_added_city_is_read_with_the_archive_cities(year_archive, tmp_path):
    s = _load_ua(UA_TO_1KM)
    override, add, work = tmp_path / "override", tmp_path / "add", tmp_path / "work"
    for folder in (override, add, work):
        folder.mkdir()
    _city_zip(override / "CITY_B.zip", "downloaded CITY_B")
    _city_zip(add / NEW_CITY, "added CITY_C")
    with zipfile.ZipFile(year_archive) as zf:
        inner = [m for m in zf.namelist() if m.endswith(".zip")]
        overrides = s.load_overrides(str(override), inner)
        additions = s.load_additions(str(add), inner, 2018)
        cities = s.collect_city_files(zf, inner, str(work), overrides, additions)
    assert [c for c, _ in cities] == ["CITY_A", "CITY_B", NEW_CITY[:-4]]
    assert [Path(v).read_text() for _, v in cities] == [
        "archive CITY_A", "downloaded CITY_B", "added CITY_C"]
    assert (add / NEW_CITY).is_file() and (override / "CITY_B.zip").is_file()


def test_no_add_dir_adds_nothing(year_archive):
    s = _load_ua(UA_TO_1KM)
    with zipfile.ZipFile(year_archive) as zf:
        assert s.load_additions(None, zf.namelist(), 2018) == {}


def test_added_city_already_in_the_archive_is_an_error(year_archive, tmp_path):
    s = _load_ua(UA_TO_1KM)
    add = tmp_path / "add"
    add.mkdir()
    _city_zip(add / "CITY_A.zip", "already there")
    with zipfile.ZipFile(year_archive) as zf, pytest.raises(ValueError, match="override"):
        s.load_additions(str(add), zf.namelist(), 2018)


def test_added_city_of_another_year_is_an_error(year_archive, tmp_path):
    s = _load_ua(UA_TO_1KM)
    add = tmp_path / "add"
    add.mkdir()
    _city_zip(add / NEW_CITY.replace("S2018", "S2021"), "2021 package")
    with zipfile.ZipFile(year_archive) as zf, pytest.raises(ValueError, match="2018"):
        s.load_additions(str(add), zf.namelist(), 2018)


def test_added_city_without_a_vector_layer_stops_the_run(year_archive, tmp_path):
    s = _load_ua(UA_TO_1KM)
    add, work = tmp_path / "add", tmp_path / "work"
    add.mkdir()
    work.mkdir()
    with zipfile.ZipFile(add / NEW_CITY, "w") as z:
        z.writestr("Metadata/readme.txt", "no vector layer")
    with zipfile.ZipFile(year_archive) as zf:
        inner = [m for m in zf.namelist() if m.endswith(".zip")]
        additions = s.load_additions(str(add), inner, 2018)
        with pytest.raises(ValueError, match="CITY_C"):
            s.collect_city_files(zf, inner, str(work), {}, additions)
