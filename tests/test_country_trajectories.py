#!/usr/bin/env python3
"""
Country urban-land series and the projection-vs-observation comparison:
02_urban_land_by_country, 01_projection_vs_observation, the projection stacks
(06_projection_stacks) and the one-RCP guards.

- 02_urban_land_by_country and 02_climate_zones write under
  pipeline_config.OUT_ROOT, where their consumers read, and create nothing at
  import
- the 02_group_trajectories group baseline is product-first (each product's
  2018-2020 mean, then the median over products), as in
  01_projection_vs_observation and the country table
- 01_projection_vs_observation contains only the comparison it writes
- 01_projection_vs_observation describes the one-RCP SSP median
- 01_projection_vs_observation ADM1/ADM2 rows carry the unit's wb_a3
- 06_projection_stacks stacks only the listed raw folders, one single-band file
  per year
- 06_projection_stacks turns GAO's fraction of land area into a fraction of the
  whole cell
- 02_urban_land_by_country reads mismatched grids through a WarpedVRT that
  does not treat the source nodata (0) as missing, so a valid zero is not
  rewritten as 1
- country codes are null-safe under pandas 3 strings; a failed stack leaves no file;
  --products filters the scan; 02_urban_land_by_country refuses a GAO stack without
  the whole-cell tag
- ADM_LEVELS is parsed strictly

One-RCP and failure guards:

- one-RCP FUTURE tables must hold exactly one product per family and SSP
  (7 families x 5 SSPs = 35); a pooled table (all 44 RCP products) or an
  incomplete one (a family missing, e.g. HUANG) must fail loudly
- nodata values that are not finite (HUANG stacks carry NaN) must not crash
  the integer nodata cast
- a trajectory run with failed products must stop instead of merging a
  partial ensemble
"""

import importlib
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

# ── Tree layout ──────────────────────────────────────────────────────────────
REPO = Path(__file__).resolve().parent.parent                    # release root

sys.path.insert(0, str(REPO / "src"))

URBAN_LAND = REPO / "03_country_series" / "02_urban_land_by_country.py"

CLIMATE_ZONES = REPO / "02_groupings" / "02_climate_zones.py"

GROUP_TRAJ = REPO / "05_country_comparison" / "02_group_trajectories.py"

PROJ_VS_OBS = REPO / "05_country_comparison" / "01_projection_vs_observation.py"

PROJECTION_STACKS = REPO / "01_download" / "06_projection_stacks.py"

CFG = "urban_land_projections.pipeline_config"

UTILS = "urban_land_projections.pipeline_utils"

COUNTRY_SETS = "urban_land_projections.country_sets"

SUBPROCESS_PATH = [str(REPO / "src")]

# ─────────────────────────────────────────────────────────────────────────────

GRP = ["income_group", "urban_group"]

RES = 1 / 120

ND = float(np.float32(-3.4028230607370965e38))       # GAO raw nodata

FAMILY_YEARS = {
    "CHEN_SSP2_RCP45": range(2020, 2101, 5),
    "GAO_SSP2": range(2010, 2101, 10),
    "HE_SSP2_RCP4.5": range(2020, 2101, 5),
    "HOU_SSP2_RCP4.5": range(2015, 2101, 5),
    "LI_SSP2": range(2020, 2101, 10),
    "ZHANG_SSP2": (2030, 2050, 2070, 2100),
    "HUANG_SSP2": (2050,),
}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # register before exec (Python 3.13 dataclass rule)
    spec.loader.exec_module(mod)
    return mod


def _tif(path, data, top, left=-180.0, nodata=None, descriptions=None, **profile):
    """Write a float32 GeoTIFF on a 1/120-degree grid; data is (rows, cols) or (bands, rows, cols)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(data, dtype="float32")
    if arr.ndim == 2:
        arr = arr[None]
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2],
                       count=arr.shape[0], dtype="float32", crs="EPSG:4326",
                       transform=from_origin(left, top, RES, RES), nodata=nodata,
                       **profile) as dst:
        dst.write(arr)
        for i, d in enumerate(descriptions or [], start=1):
            dst.set_band_description(i, d)


@pytest.fixture(scope="module")
def group_traj():
    return _load("group_traj", GROUP_TRAJ)


@pytest.fixture(scope="module")
def proj_vs_obs():
    return _load("proj_vs_obs", PROJ_VS_OBS)


@pytest.fixture(scope="module")
def climate_zones():
    return _load("climate_zones", CLIMATE_ZONES)


@pytest.fixture(scope="module")
def projection_stacks():
    return _load("projection_stacks", PROJECTION_STACKS)


# ── Output roots ─────────────────────────────────────────────────────────────

def _import_paths(tmp_path, out_root=None):
    """Output and input paths of the series and comparison scripts, imported in a
    fresh interpreter."""
    code = textwrap.dedent(f"""
        import importlib, importlib.util, json, sys
        from pathlib import Path
        sys.path[:0] = {SUBPROCESS_PATH!r}

        def load(name, path):
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            return mod

        cfg = importlib.import_module({CFG!r})
        out = {{"cfg": str(cfg.OUT_ROOT)}}
        out["02_urban_land_by_country"] = str(load("urban_land", {str(URBAN_LAND)!r}).OUT_ROOT)
        out["02_climate_zones"] = str(load("climate_zones", {str(CLIMATE_ZONES)!r}).OUT_DIR)
        m = load("group_traj", {str(GROUP_TRAJ)!r})
        out["group_traj_dir"], out["group_traj_climate_dir"] = m.TRAJ_DIR, m.CLIMATE_DIR
        out["proj_vs_obs_dir"] = load("proj_vs_obs", {str(PROJ_VS_OBS)!r}).TRAJ_DIR
        print(json.dumps(out))
    """)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
           "PROJ_DATA_ROOT": str(tmp_path / "data")}
    env.pop("PROJ_OUT_ROOT", None)
    if out_root is not None:
        env["PROJ_OUT_ROOT"] = str(out_root)
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                         text=True, timeout=600)
    assert res.returncode == 0, res.stderr[-3000:]
    return {k: Path(v) for k, v in json.loads(res.stdout.strip().splitlines()[-1]).items()}


class TestOutputRoots:

    def test_producers_write_where_consumers_read(self, tmp_path):
        out = tmp_path / "out"
        p = _import_paths(tmp_path, out)
        assert p["cfg"] == out
        assert p["02_urban_land_by_country"] == out / "03_country_series" == p["proj_vs_obs_dir"] == p["group_traj_dir"]
        assert p["02_climate_zones"] == out / "02_groupings" == p["group_traj_climate_dir"]
        assert not out.exists()                    # nothing is created at import
        assert not (tmp_path / "data").exists()

    def test_default_is_the_config_out_root(self, tmp_path):
        p = _import_paths(tmp_path)
        assert p["02_urban_land_by_country"] == p["cfg"] / "03_country_series"
        assert p["02_climate_zones"] == p["cfg"] / "02_groupings"


# ── Trajectory reader on a mismatched grid (02_urban_land_by_country) ────────

class TestAdminCache:

    @pytest.mark.parametrize("with_diag", [False, True])
    def test_adm2_cache_is_reused_with_or_without_the_country_diag(self, tmp_path,
                                                                  with_diag):
        """The five cache files decide reuse; adm2_country_diag.csv is optional."""
        urban_land = _load("urban_land", URBAN_LAND)
        names = ["ent_id.npy", "row_area_km2.npy", "land_area_km2.npy", "n_pixels.npy",
                 "rid_meta.csv"] + (["adm2_country_diag.csv"] if with_diag else [])
        for n in names:
            (tmp_path / n).write_text("")
        out = urban_land.prepare_admin_cache(2, "no_such.shp", tmp_path)   # never rebuilds
        assert out["rid_meta_csv"] == str(tmp_path / "rid_meta.csv")
        assert ("adm2_diag_csv" in out) is with_diag


class TestTrajectoryReader:

    def test_valid_zero_survives_the_warp(self, tmp_path):
        urban_land = _load("urban_land", URBAN_LAND)
        tmpl_p, src_p = tmp_path / "tmpl.tif", tmp_path / "src.tif"
        _tif(tmpl_p, np.ones((20, 20)), top=80.0, nodata=0)
        b1 = np.zeros((19, 19))
        b2 = np.zeros((19, 19))
        b2[5, 5] = 5.0                       # band 1 is 0 (= nodata) where band 2 is not
        with rasterio.open(src_p, "w", driver="GTiff", height=19, width=19, count=2,
                           dtype="uint16", crs="EPSG:4326",
                           transform=from_origin(-180.0, 80.0, RES, RES), nodata=0) as dst:
            dst.write(np.stack([b1, b2]).astype("uint16"))
            dst.set_band_description(1, "2019")
            dst.set_band_description(2, "2020")
        with rasterio.open(tmpl_p) as tmpl:
            reader, close_fns, _, mode, years, _ = urban_land.open_reader_matching_template(
                str(src_p), tmpl)
            try:
                assert mode == "vrt" and years == {2019: 1, 2020: 2}
                band1, band2 = reader.read(1), reader.read(2)
            finally:
                for fn in close_fns:
                    fn()
        assert band1[5, 5] == 0 and band2[5, 5] == 5
        assert (band1[:19, :19] == 0).all()


# ── Null-safe country codes (pandas 3 strings) ───────────────────────────────

def _adm0_gpkg(path):
    """FRA, plus HTI and IRQ whose WB_A3 is null (as in the WB shapefile)."""
    import geopandas as gpd
    from shapely.geometry import box
    gpd.GeoDataFrame(
        {"WB_A3": ["FRA", None, None], "ISO_A3": ["FRA", "HTI", "IRQ"],
         "NAM_0": ["France", "Haiti", "Iraq"], "SOVEREIGN": ["FRA", "HTI", "IRQ"]},
        geometry=[box(0, 0, 1, 1), box(2, 0, 3, 1), box(4, 0, 5, 1)],
        crs="EPSG:4326").to_file(path, driver="GPKG")
    return path


class TestNullSafeCodes:

    def test_adm0_codes_under_pandas3_strings(self):
        utils = importlib.import_module(UTILS)
        with pd.option_context("future.infer_string", True):
            df = pd.DataFrame({"WB_A3": ["FRA", None, " "], "ISO_A3": ["FRA", "HTI", None]})
            assert list(utils.adm0_codes(df)) == ["FRA", "HTI", ""]

    def test_adm0_codes_with_object_nulls(self):
        utils = importlib.import_module(UTILS)
        df = pd.DataFrame({"WB_A3": ["FRA", None, np.nan, pd.NA],
                           "ISO_A3": ["FRA", "HTI", "IRQ", None]}, dtype=object)
        assert list(utils.adm0_codes(df)) == ["FRA", "HTI", "IRQ", ""]

    def test_climate_unit_codes_under_pandas3_strings(self, climate_zones):
        with pd.option_context("future.infer_string", True):
            gdf = pd.DataFrame({"ISO_A3": ["FRA", "HTI"], "WB_A3": ["FRA", None]})
            assert list(climate_zones.unit_codes(gdf)) == ["FRA", "HTI"]

    def test_trajectory_units_keep_haiti_and_iraq(self, tmp_path):
        urban_land = _load("urban_land", URBAN_LAND)
        shp = _adm0_gpkg(tmp_path / "adm0.gpkg")
        with pd.option_context("future.infer_string", True):
            _, meta, _ = urban_land.load_and_prepare_units(0, str(shp))
        assert set(meta["wb_a3"]) == {"FRA", "HTI", "IRQ"}


# ── GAO stacks must be whole-cell fractions before 02_urban_land_by_country reads them ──

class TestWholeCellGuard:

    def test_untagged_gao_stack_is_refused(self, tmp_path):
        utils = importlib.import_module(UTILS)
        gao = tmp_path / "GAO_0p008333deg_SSP2_2010_2100.tif"
        li = tmp_path / "LI_0p008333deg_SSP2_2020_2100.tif"
        for p in (gao, li):
            _tif(p, np.zeros((2, 2)), top=80.0, descriptions=["2020"])
        with pytest.raises(ValueError, match="06_projection_stacks"):
            utils.check_whole_cell_stack(gao, "GAO_SSP2")
        utils.check_whole_cell_stack(li, "LI_SSP2")      # other families carry no tag

    def test_trajectory_scan_refuses_an_untagged_gao_stack(self, tmp_path, monkeypatch):
        urban_land = _load("urban_land", URBAN_LAND)
        _tif(tmp_path / "GAO_0p008333deg_SSP2_2010_2100.tif", np.zeros((2, 2)), top=80.0,
             descriptions=["2020"])
        monkeypatch.setattr(urban_land, "FUTURE_TIF_DIR", tmp_path)
        with pytest.raises(ValueError, match="whole cell"):
            urban_land.scan_future_products()


# ── Product-first group baseline ─────────────────────────────────────────────

def _cur_agg():
    """One group; GHSL reports 2020 only (low), GISD30 lies outside the window."""
    values = {"C3S": {2018: 10.0, 2019: 10.0, 2020: 10.0},
              "GISA": {2018: 12.0, 2019: 12.0, 2020: 12.0},
              "GLCFCS": {2018: 20.0, 2019: 20.0, 2020: 20.0},
              "GHSL": {2020: 2.0},
              "GISD30": {2015: 50.0}}
    return pd.DataFrame([{"product": p, "income_group": "Low_income",
                          "urban_group": "Low_urban", "year": y, "u_frac_group": v}
                         for p, vals in values.items() for y, v in vals.items()])


COUNTRIES = {"AAA": ("Low_income", "Low_urban"), "BBB": ("High_income", "High_urban")}


def _write_group_traj_inputs(root):
    traj = root / "traj" / "ADM0"
    traj.mkdir(parents=True)
    clim = root / "clim"
    clim.mkdir()
    cur = [{"product": p, "wb_a3": c, "year": y, "land_area_km2": 1000.0,
            "urban_area_km2": 10.0 + (1 + i) * (y - 2000)}
           for c in COUNTRIES for i, p in enumerate(("C3S", "GISA", "GLCFCS"))
           for y in range(2000, 2022)]
    cur += [{"product": "GHSL", "wb_a3": c, "year": 2020, "land_area_km2": 1000.0,
             "urban_area_km2": 1.0} for c in COUNTRIES]
    fut = [{"product": p, "wb_a3": c, "year": y, "land_area_km2": 1000.0,
            "urban_area_km2": 20.0 + j + 0.5 * (y - 2020)}
           for c in COUNTRIES for j, (p, ys) in enumerate(FAMILY_YEARS.items()) for y in ys]
    pd.DataFrame(cur).to_csv(traj / "urban_land_observed.csv", index=False)
    pd.DataFrame(fut).to_csv(traj / "urban_land_projected.csv", index=False)
    pd.DataFrame([{"wb_a3": c, "income_group": ig, "urban_group": ug}
                  for c, (ig, ug) in COUNTRIES.items()]).to_csv(
        clim / "country_groups.csv", index=False)
    return root / "traj", clim


class TestGroupBaseline:

    def test_baseline_is_the_median_of_product_means(self, group_traj):
        out = group_traj._product_first_baseline(_cur_agg(), GRP, [2018, 2019, 2020])
        assert len(out) == 1
        # median(10, 12, 20, 2) = 11; the mean of the per-year medians would be 11.67
        assert out["obs_baseline"].iloc[0] == pytest.approx(11.0)

    def test_diagnostic_uses_the_product_first_baseline(self, group_traj, tmp_path, monkeypatch):
        traj, clim = _write_group_traj_inputs(tmp_path)
        monkeypatch.setattr(group_traj, "TRAJ_DIR", str(traj))
        monkeypatch.setattr(group_traj, "CLIMATE_DIR", str(clim))
        monkeypatch.setattr(group_traj, "OUT_DIR", str(tmp_path / "out"))
        monkeypatch.setattr(f"{COUNTRY_SETS}.load_canonical_countries",
                            lambda option="A", out_dir=None: set(COUNTRIES))
        group_traj.main()
        diag = pd.read_csv(tmp_path / "out" / "group_summary.csv")
        aaa = diag[(diag["income_group"] == "Low_income") & (diag["urban_group"] == "Low_urban")]
        # product means 2.9 (C3S), 4.8 (GISA), 6.7 (GLCFCS), 0.1 (GHSL, 2020 only)
        assert aaa["obs_2020_pct"].iloc[0] == pytest.approx(3.85)


# ── 01_projection_vs_observation ─────────────────────────────────────────────

def _write_adm_level(root, level, units):
    """units: {unit_id: wb_a3}. Three products 2010-2020; GAO SSP1-5 2020-2050."""
    d = root / level
    d.mkdir(parents=True)
    cur = [{"product": p, "wb_a3": wb, "unit_id": u, "unit_name": f"name {u}", "year": y,
            "u_mean_area": 0.02 + 0.001 * (1 + i) * (y - 2010) + 0.001 * j}
           for i, (u, wb) in enumerate(units.items())
           for j, p in enumerate(("C3S", "GISA", "GLCFCS")) for y in range(2010, 2021)]
    fut = [{"product": f"GAO_SSP{k}", "wb_a3": wb, "unit_id": u, "year": y,
            "u_mean_area": 0.015 + 0.0005 * k + 0.0004 * (y - 2020)}
           for u, wb in units.items() for k in range(1, 6) for y in (2020, 2030, 2040, 2050)]
    pd.DataFrame(cur).to_csv(d / "urban_land_observed.csv", index=False)
    pd.DataFrame(fut).to_csv(d / "urban_land_projected.csv", index=False)


class TestProjectionVsObservation:

    @pytest.fixture
    def traj(self, proj_vs_obs, tmp_path, monkeypatch):
        monkeypatch.setattr(proj_vs_obs, "TRAJ_DIR", str(tmp_path / "traj"))
        monkeypatch.setattr(proj_vs_obs, "REQUIRE_ONE_RCP", False)
        return tmp_path / "traj"

    def test_adm1_rows_carry_the_country_code(self, proj_vs_obs, traj):
        _write_adm_level(traj, "ADM1", {"CHN001": "CHN", "TWN001": "CHN", "USA001": "USA"})
        out = proj_vs_obs.compare_level("ADM1")
        assert list(out.columns[:2]) == ["unit_id", "wb_a3"]
        assert out.set_index("unit_id")["wb_a3"].to_dict() == {
            "CHN001": "CHN", "TWN001": "CHN", "USA001": "USA"}

    def test_a_unit_in_two_countries_stops(self, proj_vs_obs, traj):
        _write_adm_level(traj, "ADM2", {"CHN001001": "CHN", "USA001001": "USA"})
        cur_csv = traj / "ADM2" / "urban_land_observed.csv"
        cur = pd.read_csv(cur_csv)
        cur.loc[cur["unit_id"].eq("USA001001") & cur["product"].eq("C3S"), "wb_a3"] = "CAN"
        cur.to_csv(cur_csv, index=False)
        with pytest.raises(ValueError, match="USA001001"):
            proj_vs_obs.compare_level("ADM2")

    def test_adm0_keeps_one_code_column(self, proj_vs_obs, traj):
        _write_adm_level(traj, "ADM0", {"CHN": "CHN", "USA": "USA"})
        out = proj_vs_obs.compare_level("ADM0")
        assert out.columns[0] == "wb_a3" and list(out.columns).count("wb_a3") == 1

    def test_main_writes_the_anchor_tables_only(self, proj_vs_obs, traj, tmp_path, monkeypatch):
        _write_adm_level(traj, "ADM0", {"CHN": "CHN", "USA": "USA"})
        monkeypatch.setattr(proj_vs_obs, "OUT_DIR", str(tmp_path / "out"))
        monkeypatch.setenv("ADM_LEVELS", "ADM0")
        proj_vs_obs.main()
        written = {p.name for p in (tmp_path / "out" / "05_country_comparison").iterdir()}
        assert written == {"adm0_projection_vs_observation.csv",
                           "adm0_projection_vs_observation_continuous.csv"}

    def test_missing_adm1_adm2_series_print_one_plain_line(self, proj_vs_obs, traj, tmp_path,
                                                          monkeypatch, capsys):
        _write_adm_level(traj, "ADM0", {"CHN": "CHN", "USA": "USA"})
        monkeypatch.setattr(proj_vs_obs, "OUT_DIR", str(tmp_path / "out"))
        monkeypatch.delenv("ADM_LEVELS", raising=False)
        proj_vs_obs.main()
        out = capsys.readouterr().out
        notes = [ln for ln in out.splitlines() if "not found" in ln]
        assert notes == ["  ADM1, ADM2 urban land series not found; the deposited "
                         "adm1, adm2_projection_vs_observation tables are used as they are."]
        assert "WARN" not in out

    def test_missing_adm0_series_stops(self, proj_vs_obs, traj, tmp_path, monkeypatch):
        traj.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(proj_vs_obs, "OUT_DIR", str(tmp_path / "out"))
        monkeypatch.setenv("ADM_LEVELS", "ADM0")
        with pytest.raises(FileNotFoundError, match="ADM0"):
            proj_vs_obs.main()

    @pytest.mark.parametrize("raw, expect", [
        (None, ["ADM0", "ADM1", "ADM2"]), ("", ["ADM0", "ADM1", "ADM2"]),
        (" adm0,ADM1 ", ["ADM0", "ADM1"]), ("ADM2", ["ADM2"])])
    def test_level_selection_is_normalised(self, proj_vs_obs, raw, expect):
        assert proj_vs_obs.requested_levels(["ADM0", "ADM1", "ADM2"], raw) == expect

    def test_unknown_level_stops(self, proj_vs_obs):
        with pytest.raises(ValueError, match="ADM0, ADM1, ADM2"):
            proj_vs_obs.requested_levels(["ADM0", "ADM1", "ADM2"], "ADM0,ADM3")

    def test_main_checks_the_levels_before_any_work(self, proj_vs_obs, traj, tmp_path, monkeypatch):
        _write_adm_level(traj, "ADM0", {"CHN": "CHN", "USA": "USA"})
        monkeypatch.setattr(proj_vs_obs, "OUT_DIR", str(tmp_path / "out"))
        monkeypatch.setenv("ADM_LEVELS", "adm0,ADMX")
        with pytest.raises(ValueError, match="ADMX"):
            proj_vs_obs.main()
        assert not list((tmp_path / "out").rglob("*.csv"))

    def test_dead_comparison_block_is_gone(self):
        text = PROJ_VS_OBS.read_text()
        assert "method_comparison_summary" not in text
        assert 'vtag == "main"' not in text

    def test_ssp_median_is_described_as_one_rcp(self):
        text = PROJ_VS_OBS.read_text()
        assert "ten rows for SSP1/4/5" not in text
        assert "across all family–RCP" not in text
        assert "one-RCP realizations" in text
        assert "years 2017-2019" not in text


# ── Projection stacks (06_projection_stacks) ─────────────────────────────────

class TestStackInputs:

    def _tree(self, root):
        one = np.full((2, 3), 0.5)
        _tif(root / "Gao_2021" / "ssp2-geotiff" / "ssp2_2020.tif", one, top=80.0)
        _tif(root / "Gao_2021" / "ssp2-geotiff" / "ssp2_2030.tif", one, top=80.0)
        _tif(root / "Gao_2020" / "GEOTIFF_UrbanFraction_1km_Projections_SSP2_2010-2100_v1"
             / "ssp2_2020.tif", one, top=80.0)                        # older release
        _tif(root / "_STACKED_REF" / "GAO_0p008333deg_SSP2_2010_2100.tif", one, top=80.0)
        _tif(root / "He_2023" / "_fixed_stacked_onefolder" / "He_1km_SSP2_RCP4.5_2020_2050.tif",
             np.stack([one, one]), top=80.0)                          # working copy
        _tif(root / "He_2023" / "SSP2-RCP4.5" / "SSP2-RCP4.5_gISA_2050_1km.tif", one, top=80.0)
        _tif(root / "Chen_2020" / "SSP2" / "global_SSP2_2050.tif", one, top=80.0)
        _tif(root / "Yang_2026" / "urban_SSP2_2050.tif", one, top=80.0)

    def test_only_listed_folders_one_file_per_year(self, projection_stacks, tmp_path):
        self._tree(tmp_path)
        groups, skipped = projection_stacks.scan_inputs(tmp_path, "*.tif")
        assert set(groups) == {("GAO", "SSP2", "NA"), ("HE", "SSP2", "RCP4.5")}
        gao = groups[("GAO", "SSP2", "NA")]
        assert sorted(it.year for it in gao) == [2020, 2030]
        assert all(it.path.relative_to(tmp_path).parts[0] == "Gao_2021" for it in gao)
        reasons = {Path(s["path"]).relative_to(tmp_path).parts[0]: s["reason"] for s in skipped}
        assert {"Gao_2020", "_STACKED_REF", "Chen_2020", "Yang_2026"} <= set(reasons)
        assert "He_2023" in {Path(s["path"]).relative_to(tmp_path).parts[0] for s in skipped}

    def test_two_files_for_one_year_stop(self, projection_stacks, tmp_path):
        self._tree(tmp_path)
        _tif(tmp_path / "Gao_2021" / "ssp2-geotiff" / "copy" / "ssp2_2020.tif",
             np.full((2, 3), 0.1), top=80.0)
        with pytest.raises(ValueError, match="2020"):
            projection_stacks.scan_inputs(tmp_path, "*.tif")

    def test_scan_covers_only_the_selected_families(self, projection_stacks, tmp_path):
        self._tree(tmp_path)
        _tif(tmp_path / "He_2023" / "SSP2-RCP4.5" / "dup" / "SSP2-RCP4.5_gISA_2050_1km.tif",
             np.zeros((2, 3)), top=80.0)                # an HE duplicate
        with pytest.raises(ValueError):
            projection_stacks.scan_inputs(tmp_path, "*.tif")
        groups, skipped = projection_stacks.scan_inputs(tmp_path, "*.tif", families={"GAO"})
        assert set(groups) == {("GAO", "SSP2", "NA")}
        assert any(s["reason"].startswith("family not selected") for s in skipped)

    def test_multi_band_input_stops(self, projection_stacks, tmp_path):
        self._tree(tmp_path)
        _tif(tmp_path / "He_2023" / "SSP2-RCP4.5" / "SSP2-RCP4.5_gISA_2060_1km.tif",
             np.zeros((2, 2, 3)), top=80.0)
        with pytest.raises(ValueError, match="band"):
            projection_stacks.scan_inputs(tmp_path, "*.tif")


class TestGaoWholeCell:

    def test_cell_area_matches_the_trajectory_rows(self, climate_zones):
        utils = importlib.import_module(UTILS)
        t = from_origin(-180.0, 80.0, RES, RES)
        assert np.allclose(utils.row_pixel_area_km2(t, 19201), climate_zones._row_pixel_area_km2(t, 19201),
                           rtol=0, atol=1e-15)
        # equator cell on the sphere of radius 6371.0088 km
        eq = utils.row_pixel_area_km2(from_origin(-180.0, RES / 2, RES, RES), 1)[0]
        assert eq == pytest.approx(0.8586, abs=1e-4)

    def test_fraction_of_land_becomes_fraction_of_cell(self, projection_stacks):
        u = np.array([[0.4, 0.4, 0.5, ND, 0.0]], dtype="float32")
        land = np.array([[0.5, 1.0, 1.002, ND, 0.0]], dtype="float32")
        out = projection_stacks.whole_cell_fraction(u, land, np.array([[1.0]]))
        assert out.dtype == np.float32
        assert out[0, :3] == pytest.approx([0.2, 0.4, 0.5])    # land share capped at 1
        assert out[0, 3] == np.float32(ND)                     # nodata kept
        assert out[0, 4] == 0.0

    def test_value_without_land_area_stops(self, projection_stacks):
        u = np.array([[0.4]], dtype="float32")
        land = np.array([[ND]], dtype="float32")
        with pytest.raises(ValueError, match="land area"):
            projection_stacks.whole_cell_fraction(u, land, np.array([[1.0]]))

    def _gao_tree(self, tmp_path, land_top_shift=0.0):
        """Template 6 x 4 at 80N; Gao grid 8 x 4 starting two rows further north."""
        utils = importlib.import_module(UTILS)
        # tiled like the real template (the stack copies its block layout)
        _tif(tmp_path / "tmpl.tif", np.zeros((6, 4)), top=80.0, nodata=0,
             tiled=True, blockxsize=16, blockysize=16)
        top = 80.0 + 2 * RES
        cell = utils.row_pixel_area_km2(from_origin(-180.0, top, RES, RES), 8)
        share = np.ones((8, 4))
        share[3, 1], share[5, 2] = 0.5, 0.25                   # coastal cells
        land = cell[:, None] * share
        land[6, 3] = ND                                        # ocean
        u = np.tile(np.linspace(0.1, 0.8, 8)[:, None], (1, 4))
        u[6, 3] = ND
        root = tmp_path / "raw"
        _tif(root / "Gao_2021" / "ancillary-layers-geotiff" / "land_area_km2.tif", land,
             top=top + land_top_shift, nodata=ND)
        for y in (2020, 2030):
            _tif(root / "Gao_2021" / "ssp2-geotiff" / f"ssp2_{y}.tif", u, top=top, nodata=ND)
        return root, u, share

    def _run(self, projection_stacks, root, tmp_path, monkeypatch):
        out = tmp_path / "stacks"
        monkeypatch.setattr(sys, "argv", [
            "06_projection_stacks", "--root", str(root), "--out", str(out), "--use_ref",
            "--ref", str(tmp_path / "tmpl.tif"), "--products", "GAO",
            "--band_desc_mode", "year"])
        projection_stacks.main()
        return out / "GAO_0p008333deg_SSP2_2020_2030.tif"

    def test_gao_stack_holds_whole_cell_fractions(self, projection_stacks, tmp_path, monkeypatch):
        root, u, share = self._gao_tree(tmp_path)
        stack = self._run(projection_stacks, root, tmp_path, monkeypatch)
        with rasterio.open(stack) as s:
            got = s.read(2)
            tags = s.tags()
        expect = (u * share)[2:8]
        ok = np.ones_like(got, dtype=bool)
        ok[4, 3] = False                                       # the ocean cell
        assert got[ok] == pytest.approx(expect[ok], rel=1e-5)
        assert got[4, 3] == np.float32(ND)
        assert got[1, 1] == pytest.approx(0.5 * u[3, 1], rel=1e-5)
        assert "land_area_km2.tif" in tags["LAND_AREA_LAYER"]
        assert tags["FRACTION_OF"].startswith("whole cell")

    def test_misaligned_land_area_layer_stops(self, projection_stacks, tmp_path, monkeypatch):
        root, _, _ = self._gao_tree(tmp_path, land_top_shift=RES / 2)
        with pytest.raises(ValueError, match="aligned"):
            self._run(projection_stacks, root, tmp_path, monkeypatch)

    def test_input_off_the_land_grid_stops_before_writing(self, projection_stacks, tmp_path, monkeypatch):
        root, u, _ = self._gao_tree(tmp_path)
        _tif(root / "Gao_2021" / "ssp2-geotiff" / "ssp2_2030.tif", u, top=80.0 + RES, nodata=ND)
        with pytest.raises(ValueError, match="aligned"):
            self._run(projection_stacks, root, tmp_path, monkeypatch)
        assert not list((tmp_path / "stacks").glob("GAO_*"))

    def test_failed_stack_leaves_no_file_and_is_not_skipped(self, projection_stacks, tmp_path, monkeypatch):
        root, _, _ = self._gao_tree(tmp_path)
        land = root / "Gao_2021" / "ancillary-layers-geotiff" / "land_area_km2.tif"
        with rasterio.open(land, "r+") as ds:          # a value over a cell without land area
            arr = ds.read(1)
            arr[4, 0] = ND
            ds.write(arr, 1)
        for _ in range(2):                               # the rerun must fail again, not skip
            with pytest.raises(ValueError, match="land area"):
                self._run(projection_stacks, root, tmp_path, monkeypatch)
            assert not list((tmp_path / "stacks").glob("GAO_*"))

    def test_stack_passes_the_whole_cell_guard(self, projection_stacks, tmp_path, monkeypatch):
        utils = importlib.import_module(UTILS)
        root, _, _ = self._gao_tree(tmp_path)
        utils.check_whole_cell_stack(self._run(projection_stacks, root, tmp_path, monkeypatch), "GAO_SSP2")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Product labels exactly as they appear in the ADM0 trajectory tables
# (urban_land_projected_all_rcp.csv has all 44; urban_land_projected.csv the 35 below).
ALL_44 = [
    "CHEN_SSP1_RCP19", "CHEN_SSP1_RCP26", "CHEN_SSP2_RCP45", "CHEN_SSP3_RCP70",
    "CHEN_SSP4_RCP34", "CHEN_SSP4_RCP60", "CHEN_SSP5_RCP34", "CHEN_SSP5_RCP85",
    "GAO_SSP1", "GAO_SSP2", "GAO_SSP3", "GAO_SSP4", "GAO_SSP5",
    "HE_SSP1_RCP1.9", "HE_SSP1_RCP2.6", "HE_SSP2_RCP4.5", "HE_SSP3_RCP7.0",
    "HE_SSP4_RCP3.4", "HE_SSP4_RCP6.0", "HE_SSP5_RCP3.4", "HE_SSP5_RCP8.5",
    "HOU_SSP1_RCP1.9", "HOU_SSP1_RCP2.6", "HOU_SSP2_RCP4.5", "HOU_SSP3_RCP7.0",
    "HOU_SSP4_RCP3.4", "HOU_SSP4_RCP6.0", "HOU_SSP5_RCP3.4", "HOU_SSP5_RCP8.5",
    "HUANG_SSP1", "HUANG_SSP2", "HUANG_SSP3", "HUANG_SSP4", "HUANG_SSP5",
    "LI_SSP1", "LI_SSP2", "LI_SSP3", "LI_SSP4", "LI_SSP5",
    "ZHANG_SSP1", "ZHANG_SSP2", "ZHANG_SSP3", "ZHANG_SSP4", "ZHANG_SSP5",
]

ONE_RCP_35 = [
    "CHEN_SSP1_RCP26", "CHEN_SSP2_RCP45", "CHEN_SSP3_RCP70", "CHEN_SSP4_RCP34",
    "CHEN_SSP5_RCP85",
    "GAO_SSP1", "GAO_SSP2", "GAO_SSP3", "GAO_SSP4", "GAO_SSP5",
    "HE_SSP1_RCP2.6", "HE_SSP2_RCP4.5", "HE_SSP3_RCP7.0", "HE_SSP4_RCP3.4",
    "HE_SSP5_RCP8.5",
    "HOU_SSP1_RCP2.6", "HOU_SSP2_RCP4.5", "HOU_SSP3_RCP7.0", "HOU_SSP4_RCP3.4",
    "HOU_SSP5_RCP8.5",
    "HUANG_SSP1", "HUANG_SSP2", "HUANG_SSP3", "HUANG_SSP4", "HUANG_SSP5",
    "LI_SSP1", "LI_SSP2", "LI_SSP3", "LI_SSP4", "LI_SSP5",
    "ZHANG_SSP1", "ZHANG_SSP2", "ZHANG_SSP3", "ZHANG_SSP4", "ZHANG_SSP5",
]


class TestOneRcpProducts:

    def test_canonical_35_products_have_no_problems(self):
        from urban_land_projections.pipeline_config import one_rcp_problems
        assert one_rcp_problems(ONE_RCP_35) == []

    def test_scenario_filter_of_all_44_gives_the_canonical_35(self):
        from urban_land_projections.pipeline_config import is_scenario_product
        assert sorted(p for p in ALL_44 if is_scenario_product(p)) == sorted(ONE_RCP_35)

    def test_check_accepts_canonical_35_in_any_order_with_repeats(self):
        from urban_land_projections.pipeline_config import check_one_rcp_products
        check_one_rcp_products(list(reversed(ONE_RCP_35)) * 3, context="test")

    def test_pooled_44_products_are_rejected(self):
        from urban_land_projections.pipeline_config import check_one_rcp_products
        with pytest.raises(ValueError, match="one-RCP"):
            check_one_rcp_products(ALL_44, context="pooled")

    def test_missing_family_is_rejected_and_named(self):
        from urban_land_projections.pipeline_config import (
            check_one_rcp_products,
            one_rcp_problems,
        )
        no_huang = [p for p in ONE_RCP_35 if not p.startswith("HUANG_")]
        problems = one_rcp_problems(no_huang)
        assert any("HUANG" in msg for msg in problems)
        with pytest.raises(ValueError, match="HUANG"):
            check_one_rcp_products(no_huang, context="no HUANG")

    def test_two_labels_for_the_same_family_and_ssp_are_rejected(self):
        from urban_land_projections.pipeline_config import one_rcp_problems
        doubled = ONE_RCP_35 + ["HE_SSP1_RCP26"]      # same RCP, other token style
        assert any("HE SSP1" in msg for msg in one_rcp_problems(doubled))

    def test_unknown_family_is_rejected(self):
        from urban_land_projections.pipeline_config import one_rcp_problems
        assert one_rcp_problems(ONE_RCP_35 + ["FOO_SSP1"])


class TestNodataAsInt:

    @pytest.mark.parametrize("value, expected", [
        (None, None), (0, 0), (0.0, 0), (255, 255), (-9999.0, -9999),
        (np.float32(-9999.0), -9999), (np.int16(-1), -1),
    ])
    def test_finite_values_cast_to_int(self, value, expected):
        from urban_land_projections.pipeline_utils import nodata_as_int
        assert nodata_as_int(value) == expected

    @pytest.mark.parametrize("value", [float("nan"), np.nan, np.float32("nan"),
                                       float("inf"), -np.inf])
    def test_non_finite_values_return_none(self, value):
        from urban_land_projections.pipeline_utils import nodata_as_int
        assert nodata_as_int(value) is None


class TestRaiseIfProductsFailed:

    def test_no_failures_passes(self):
        from urban_land_projections.pipeline_utils import raise_if_products_failed
        raise_if_products_failed({}, context="ADM0 FUTURE")

    def test_any_failure_raises_with_product_names(self):
        from urban_land_projections.pipeline_utils import raise_if_products_failed
        with pytest.raises(RuntimeError, match="HUANG_SSP1"):
            raise_if_products_failed({"HUANG_SSP1": "ValueError: nan"}, context="ADM0 FUTURE")

    def test_allow_partial_only_warns(self, capsys):
        from urban_land_projections.pipeline_utils import raise_if_products_failed
        raise_if_products_failed({"X": "boom"}, context="ADM0 CURRENT", allow_partial=True)
        assert "X" in capsys.readouterr().out

COUNTRY_TABLE_PY = REPO / "06_country_table" / "01_country_table.py"

HUANG_STACK = REPO / "01_download" / "07_huang_stack.py"

SCRIPT_ENV = {"PYTHONPATH": str(REPO / "src")}


def _long_table(products, years):
    import pandas as pd
    return pd.DataFrame([{"product": p, "wb_a3": "AAA", "unit_id": "AAA",
                          "year": y, "u_mean_area": 0.1 + 0.001 * (y - 2000)}
                         for p in products for y in years])


def _run_script(path, tmp_path, **env):
    full_env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", **SCRIPT_ENV, **env}
    return subprocess.run([sys.executable, str(path)], env=full_env, cwd=str(tmp_path),
                          capture_output=True, text=True, timeout=600)


class TestGuardWiring:

    def test_proj_vs_obs_rejects_a_pooled_future_table(self, tmp_path):
        adm0 = tmp_path / "ADM0"
        adm0.mkdir()
        _long_table(["GHSL"], range(2010, 2021)).to_csv(
            adm0 / "urban_land_observed.csv", index=False)
        _long_table(ALL_44, (2020, 2030, 2040, 2050)).to_csv(
            adm0 / "urban_land_projected.csv", index=False)
        mod = _load("proj_vs_obs_under_test", PROJ_VS_OBS)
        mod.TRAJ_DIR = str(tmp_path)
        with pytest.raises(ValueError, match="one-RCP"):
            mod.compare_level("ADM0")

    def test_country_table_rejects_a_pooled_future_table(self, tmp_path, monkeypatch):
        cur, fut = tmp_path / "cur.csv", tmp_path / "fut.csv"
        _long_table(["GHSL"], range(2010, 2021)).to_csv(cur, index=False)
        _long_table(ALL_44, (2020, 2030, 2040, 2050)).to_csv(fut, index=False)
        monkeypatch.syspath_prepend(str(COUNTRY_TABLE_PY.parent))
        mod = _load("country_master_under_test", COUNTRY_TABLE_PY)
        monkeypatch.setattr(mod, "CUR_CSV", cur)
        monkeypatch.setattr(mod, "FUT_CSV", fut)
        with pytest.raises(ValueError, match="one-RCP"):
            mod.compute_ssp_range_per_country()
        # 14_methods_ssp_aggregation switches the guard off for its sensitivity rules
        monkeypatch.setattr(mod, "REQUIRE_ONE_RCP", False)
        try:
            mod.compute_ssp_range_per_country()
        except ValueError as exc:
            assert "one-RCP" not in str(exc)

    def test_huang_stack_stops_when_raw_inputs_are_missing(self, tmp_path):
        result = _run_script(HUANG_STACK, tmp_path,
                             PROJ_DATA_ROOT=str(tmp_path / "processed"),
                             PROJ_RAW_DATA_ROOT=str(tmp_path / "raw"))
        assert result.returncode != 0
        assert "No urban-ssp" in result.stdout + result.stderr
        assert not (tmp_path / "processed" / "02_Future").exists()


# ── GISD30: 5-year epochs, not annual data ───────────────────────────────────
class TestObservedEpochs:

    def _frame(self):
        import pandas as pd
        rows = [{"product": p, "year": y, "u_mean_area": 0.1}
                for p in ("GISD30", "GHSL", "GISA") for y in range(2008, 2022)]
        return pd.DataFrame(rows)

    def test_gisd30_epochs_are_the_eight_period_ends(self):
        from urban_land_projections.pipeline_config import CURRENT_PRODUCT_OBSERVED_YEARS
        assert tuple(CURRENT_PRODUCT_OBSERVED_YEARS["GISD30"]) == (
            1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020)

    def test_forward_filled_gisd30_years_are_dropped(self):
        from urban_land_projections.pipeline_config import keep_observed_years
        out = keep_observed_years(self._frame())
        gisd = sorted(out.loc[out["product"] == "GISD30", "year"])
        assert gisd == [2010, 2015, 2020]

    def test_other_products_are_untouched_and_input_is_not_mutated(self):
        from urban_land_projections.pipeline_config import keep_observed_years
        df = self._frame()
        before = df.copy()
        out = keep_observed_years(df)
        for p in ("GHSL", "GISA"):
            assert sorted(out.loc[out["product"] == p, "year"]) == list(range(2008, 2022))
        assert df.equals(before)


class TestObservedYearsAndHorizon:
    """C3S zero-filled years and the 2050 horizon."""

    def test_c3s_keeps_only_2000_to_2022(self):
        from urban_land_projections.pipeline_config import CURRENT_PRODUCT_OBSERVED_YEARS
        assert tuple(CURRENT_PRODUCT_OBSERVED_YEARS["C3S"]) == tuple(range(2000, 2023))

    def test_c3s_zero_filled_years_are_dropped(self):
        import pandas as pd

        from urban_land_projections.pipeline_config import keep_observed_years
        df = pd.DataFrame({"product": ["C3S"] * 4, "year": [1995, 2000, 2022, 2023],
                           "u_mean_area": [0.0, 0.1, 0.2, 0.0]})
        assert list(keep_observed_years(df)["year"]) == [2000, 2022]

    def test_observed_baseline_is_31_years_from_2050(self):
        from urban_land_projections.pipeline_config import (
            BASELINE_YEARS,
            OBS_YEARS_TO_TARGET,
            years_to_target,
        )
        assert list(BASELINE_YEARS) == [2018, 2019, 2020]
        assert years_to_target(BASELINE_YEARS) == 31.0
        assert OBS_YEARS_TO_TARGET == 31.0

    def test_forecast_baseline_is_30_years_from_2050(self):
        from urban_land_projections.pipeline_config import (
            FCAST_BASE_YEAR,
            FCAST_YEARS_TO_TARGET,
            TARGET_YEAR,
        )
        assert (TARGET_YEAR, FCAST_BASE_YEAR, FCAST_YEARS_TO_TARGET) == (2050, 2020, 30)

    def test_horizon_follows_the_window_centre(self):
        from urban_land_projections.pipeline_config import years_to_target
        assert years_to_target((2015, 2019)) == 33.0
        assert years_to_target([2020]) == 30.0
