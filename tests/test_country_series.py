#!/usr/bin/env python3
"""
03_country_series: the country raster (01_country_raster) and the GHS-POP
2020 population per country with its group check (03_population_2020).

01_country_raster:
- HTI / IRQ (WB_A3 = None) fall back to their ISO_A3 code and stay separate
  units, not one 'None' unit; a cached meta table with a 'None' code is rebuilt.
- Default output dirs follow pipeline_config.OUT_ROOT, and importing the script
  creates no directory.

03_population_2020:
- GHS-POP population is one row per country code (WB_GAD has several polygons
  for FRA, ESP, GBR, ...), and stale per-polygon or null-code caches are rebuilt.
- The trajectory codes ADO / DRC / ROM / TMP / WBG find their groups under
  AND / COD / ROU / TLS / PSE (remap_wb_a3 before the group merge); unknown group
  labels stop the step; every WB Member State (a superset of the main analysis
  set) needs a group.
- Default input / output dirs follow pipeline_config.OUT_ROOT, and importing
  the scripts creates no directory.
- load_adm0_pop returns one row per country code and rebuilds a stale cache.
"""

import builtins
import importlib
import importlib.util
import os
import subprocess
import symtable
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

REPO = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(REPO / "src"))

SERIES_DIR = REPO / "03_country_series"

CFG_PATH = REPO / "src" / "urban_land_projections" / "pipeline_config.py"

CFG_MODULE = "urban_land_projections.pipeline_config"

RES = 1.0 / 120.0

TRANSFORM = from_origin(0.0, 10.0, RES, RES)


# ---------------------------------------------------------------- helpers --

def _load_series_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _series_mod(stem: str):
    name = f"_series_{stem}"
    if name not in sys.modules:
        _load_series_module(SERIES_DIR / f"{stem}.py", name)
    return sys.modules[name]


def _country_raster():
    return _series_mod("01_country_raster")


def _series_tif(path: Path, bands, descriptions=None, dtype="uint16", nodata=0,
             transform=TRANSFORM):
    """Write a tiny tiled EPSG:4326 GeoTIFF; `bands` is a list of 2-D arrays."""
    arr = np.stack([np.asarray(b) for b in bands]).astype(dtype)
    with rasterio.open(path, "w", driver="GTiff", width=arr.shape[2], height=arr.shape[1],
                       count=arr.shape[0], dtype=dtype, crs="EPSG:4326",
                       transform=transform, nodata=nodata,
                       tiled=True, blockxsize=16, blockysize=16) as dst:
        dst.write(arr)
        for i, d in enumerate(descriptions or [], start=1):
            dst.set_band_description(i, d)
    return str(path)


def _series_template(tmp_path: Path, n: int = 4) -> str:
    return _series_tif(tmp_path / "template.tif", [np.zeros((n, n))], ["U_WC2021_2021"])


# --------------------------------------------------------------- RID raster --

def _series_adm0_shp(tmp_path: Path) -> str:
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box
    x = [i * RES for i in range(5)]
    gdf = gpd.GeoDataFrame(
        {"WB_A3": [None, None, "FRA"], "ISO_A3": ["HTI", "IRQ", "FRA"]},
        geometry=[box(x[0], 10 - 4 * RES, x[1], 10), box(x[1], 10 - 4 * RES, x[2], 10),
                  box(x[2], 10 - 4 * RES, x[4], 10)],
        crs="EPSG:4326")
    path = tmp_path / "adm0.shp"
    gdf.to_file(path)
    return str(path)


class TestCountryRid:

    def _setup(self, m, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "TEMPLATE_TIF", _series_template(tmp_path))
        monkeypatch.setattr(m, "WB_ADM0_SHP", _series_adm0_shp(tmp_path))
        monkeypatch.setattr(m, "OUT_DIR", tmp_path / "s01")
        monkeypatch.setattr(m, "COUNTRY_RID_TIF", "")
        monkeypatch.setattr(m, "COUNTRY_META_CSV", "")

    def test_null_wb_a3_falls_back_to_iso_a3(self, tmp_path, monkeypatch):
        m = _country_raster()
        self._setup(m, tmp_path, monkeypatch)
        rid_tif, meta_csv = m.ensure_country_rid()
        meta = pd.read_csv(meta_csv, keep_default_na=False)
        assert sorted(meta["iso3"]) == ["FRA", "HTI", "IRQ"]
        with rasterio.open(rid_tif) as s:
            rid = s.read(1)
            assert s.nodata is None
        assert len(np.unique(rid[rid > 0])) == 3

    def test_nan_and_none_wb_a3_both_fall_back_to_iso_a3(self, tmp_path, monkeypatch):
        m = _country_raster()
        self._setup(m, tmp_path, monkeypatch)
        gdf = m.gpd.read_file(m.WB_ADM0_SHP)
        frame = gdf.assign(WB_A3=pd.Series([np.nan, None, "FRA"], dtype=object, index=gdf.index))
        monkeypatch.setattr(m.gpd, "read_file", lambda path, *a, **k: frame.copy())
        _, meta_csv = m.ensure_country_rid()
        meta = pd.read_csv(meta_csv, keep_default_na=False)
        assert sorted(meta["iso3"]) == ["FRA", "HTI", "IRQ"]

    def test_a_cached_meta_with_a_none_code_is_rebuilt(self, tmp_path, monkeypatch):
        m = _country_raster()
        self._setup(m, tmp_path, monkeypatch)
        out = tmp_path / "s01"
        out.mkdir()
        _series_tif(out / "country_id_1km.tif", [np.ones((4, 4))], dtype="int32")
        pd.DataFrame({"rid": [1, 2], "iso3": ["None", "FRA"]}).to_csv(
            out / "country_id_1km_meta.csv", index=False)
        _, meta_csv = m.ensure_country_rid()
        meta = pd.read_csv(meta_csv, keep_default_na=False)
        assert "None" not in set(meta["iso3"])
        assert {"HTI", "IRQ"} <= set(meta["iso3"])


# -------------------------------------------------------- output dirs --

class TestOutputDirsFollowOutRoot:

    def test_defaults_are_the_pipeline_config_stage_dirs(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PROJ_DATA_ROOT", str(tmp_path / "data"))
        monkeypatch.setenv("PROJ_OUT_ROOT", str(tmp_path / "out"))
        spec = importlib.util.spec_from_file_location("_series_cfg_env", CFG_PATH)
        cfg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cfg)
        monkeypatch.setitem(sys.modules, CFG_MODULE, cfg)

        m1 = _load_series_module(SERIES_DIR / "01_country_raster.py", "_series_env_01")
        assert m1.OUT_DIR == cfg.COUNTRY_SERIES_DIR == tmp_path / "out" / "03_country_series"
        # importing a stage must not create its output folder
        assert not (tmp_path / "out").exists()
        assert not (tmp_path / "data" / "_OUT").exists()



POPULATION_2020 = "03_population_2020"


def _load_series(stem):
    name = f"_series_pop_{stem}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, SERIES_DIR / f"{stem}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


# ---------------------------------------------------- country population --

class TestCountryPopulation:

    def test_two_polygons_sharing_a_code_give_one_row_with_the_summed_population(self):
        m = _load_series(POPULATION_2020)
        polys = pd.DataFrame({"wb_a3": ["FRA", "FRA", "HTI"],
                              "country": ["France", "France", "Haiti"],
                              "pop_total": [60.0, 2.0, 11.0]})
        out = m.aggregate_country_pop(polys).set_index("wb_a3")
        assert len(out) == 2
        assert out.loc["FRA", "pop_total"] == 62.0
        assert out.loc["HTI", "pop_total"] == 11.0

    def test_rows_without_a_country_code_are_dropped(self):
        m = _load_series(POPULATION_2020)
        polys = pd.DataFrame({"wb_a3": ["IRQ", "", None, "None"],
                              "country": ["Iraq", "x", "y", "z"],
                              "pop_total": [40.0, 1.0, 1.0, 1.0]})
        out = m.aggregate_country_pop(polys)
        assert out["wb_a3"].tolist() == ["IRQ"]

    def test_a_per_polygon_or_null_code_cache_is_flagged(self):
        m = _load_series(POPULATION_2020)
        per_polygon = pd.DataFrame({"wb_a3": ["FRA", "FRA"], "pop_total": [1.0, 2.0]})
        null_code = pd.DataFrame({"wb_a3": ["USA", np.nan], "pop_total": [1.0, 2.0]})
        clean = pd.DataFrame({"wb_a3": ["USA", "FRA"], "pop_total": [1.0, 2.0]})
        assert "FRA" in m.pop_table_problem(per_polygon)
        assert m.pop_table_problem(null_code) is not None
        assert m.pop_table_problem(clean) is None

    def test_a_stale_cache_is_recomputed_and_rewritten_one_row_per_code(self, tmp_path, monkeypatch):
        m = _load_series(POPULATION_2020)
        cache = tmp_path / "adm0_pop_2020.csv"
        pd.DataFrame({"wb_a3": ["FRA", "FRA", ""], "country": ["France", "France", "Iraq"],
                      "pop_total": [60.0, 2.0, 40.0]}).to_csv(cache, index=False)
        pop_tif = tmp_path / "pop.tif"
        pop_tif.write_bytes(b"")
        calls = []

        def fake_load_adm0_pop(template_path, adm0_shp, pop_tif, cache_csv=None):
            calls.append(cache_csv)
            return pd.DataFrame({"wb_a3": ["FRA", "FRA", "IRQ"],
                                 "country": ["France", "France", "Iraq"],
                                 "pop_total": [60.0, 2.0, 40.0]})

        monkeypatch.setattr(m, "load_adm0_pop", fake_load_adm0_pop)
        pop = m.load_country_pop("tmpl.tif", "adm0.shp", str(pop_tif), cache)
        assert calls == [None]                       # recomputed, not read from the stale cache
        assert dict(zip(pop["wb_a3"], pop["pop_total"])) == {"FRA": 62.0, "IRQ": 40.0}
        rewritten = pd.read_csv(cache)
        assert m.pop_table_problem(rewritten) is None
        assert sorted(rewritten["wb_a3"]) == ["FRA", "IRQ"]

    def test_a_clean_cache_is_used_as_it_is(self, tmp_path, monkeypatch):
        m = _load_series(POPULATION_2020)
        cache = tmp_path / "adm0_pop_2020.csv"
        pd.DataFrame({"wb_a3": ["FRA", "IRQ"], "country": ["France", "Iraq"],
                      "pop_total": [62.0, 40.0]}).to_csv(cache, index=False)

        def must_not_run(*args, **kwargs):
            raise AssertionError("a clean cache must not be recomputed")

        monkeypatch.setattr(m, "load_adm0_pop", must_not_run)
        pop = m.load_country_pop("tmpl.tif", "adm0.shp", str(tmp_path / "absent.tif"), cache)
        assert sorted(pop["wb_a3"]) == ["FRA", "IRQ"]

    def test_a_stale_cache_without_the_raster_raises_file_not_found(self, tmp_path):
        m = _load_series(POPULATION_2020)
        cache = tmp_path / "adm0_pop_2020.csv"
        pd.DataFrame({"wb_a3": ["FRA", "FRA"], "pop_total": [1.0, 2.0]}).to_csv(cache, index=False)
        with pytest.raises(FileNotFoundError):
            m.load_country_pop("tmpl.tif", "adm0.shp", str(tmp_path / "absent.tif"), cache)

    def test_a_stale_cache_is_rebuilt_with_the_shared_population_helper(self, tmp_path):
        import geopandas as gpd
        from shapely.geometry import box
        m = _load_series(POPULATION_2020)
        d = 1 / 120
        tmpl = _pop_write_tif(tmp_path / "tmpl.tif", np.zeros((4, 4), np.uint8))
        pop = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
        pop_tif = _pop_write_tif(tmp_path / "pop.tif", pop)
        # two FRA polygons (top-left, bottom-left) and Haiti without a WB_A3 code (right half)
        gdf = gpd.GeoDataFrame(
            {"WB_A3": ["FRA", "FRA", None], "ISO_A3": ["FRA", "FRA", "HTI"],
             "NAM_0": ["France", "France", "Haiti"]},
            geometry=[box(0, 1 - 2 * d, 2 * d, 1), box(0, 1 - 4 * d, 2 * d, 1 - 2 * d),
                      box(2 * d, 1 - 4 * d, 4 * d, 1)], crs="EPSG:4326")
        shp = tmp_path / "adm0.shp"
        gdf.to_file(shp)
        cache = tmp_path / "adm0_pop_2020.csv"
        pd.DataFrame({"wb_a3": ["FRA", "FRA", ""], "pop_total": [1.0, 2.0, 3.0]}).to_csv(cache, index=False)
        out = m.load_country_pop(tmpl, str(shp), pop_tif, cache)
        got = dict(zip(out["wb_a3"], out["pop_total"]))
        assert got == pytest.approx({"FRA": float(pop[:, :2].sum()), "HTI": float(pop[:, 2:].sum())})
        assert m.pop_table_problem(pd.read_csv(cache)) is None


# ---------------------------------------------------------- group merges --

def _pop_group_csv(path, rows):
    pd.DataFrame(rows, columns=["CountryCode", "IncomeGroup", "UrbGroup_2024"]).to_csv(path, index=False)


_POP_GROUP_ROWS = [
    ("AND", "High_income", "High_urban"),
    ("COD", "Low_income", "UpperMid_urban"),
    ("ROU", "High_income", "UpperMid_urban"),
    ("TLS", "LowerMiddle_income", "Low_urban"),
    ("PSE", "LowerMiddle_income", "High_urban"),
    ("USA", "High_income", "High_urban"),
]


class TestGroupJoin:

    def test_anchor_codes_receive_the_groups_of_their_iso_codes(self, tmp_path, monkeypatch):
        m = _load_series(POPULATION_2020)
        csv = tmp_path / "groups.csv"
        _pop_group_csv(csv, _POP_GROUP_ROWS)
        monkeypatch.setattr(m, "GROUP_CSV", csv)
        g = m.load_groups()
        df = pd.DataFrame({"wb_a3": ["ADO", "DRC", "ROM", "TMP", "WBG", "USA"]})
        out = m.join_groups(df, g).set_index("wb_a3")
        assert out.loc["DRC", "group"] == "Low_income__UpperMid_urban"
        assert out.loc["TMP", "group"] == "LowerMiddle_income__Low_urban"
        assert out.loc["ADO", "IncomeGroup"] == "High_income"
        assert out.loc["ROM", "UrbGroup"] == "UpperMid_urban"
        assert out.loc["WBG", "group"] == "LowerMiddle_income__High_urban"
        assert (out["group"] != "NA").all()
        assert len(out) == 6                         # codes stay as they are, no row added

    def test_an_unknown_group_label_raises(self, tmp_path, monkeypatch):
        m = _load_series(POPULATION_2020)
        csv = tmp_path / "groups.csv"
        _pop_group_csv(csv, _POP_GROUP_ROWS + [("VEN", "UpperMiddle_income", "48.2")])
        monkeypatch.setattr(m, "GROUP_CSV", csv)
        with pytest.raises(ValueError, match="UrbGroup"):
            m.load_groups()

    def test_a_missing_urban_group_becomes_na(self, tmp_path, monkeypatch):
        m = _load_series(POPULATION_2020)
        csv = tmp_path / "groups.csv"
        _pop_group_csv(csv, _POP_GROUP_ROWS + [("MAF", "High_income", None)])
        monkeypatch.setattr(m, "GROUP_CSV", csv)
        g = m.load_groups().set_index("wb_a3")
        assert g.loc["MAF", "UrbGroup"] == "NA"
        assert g.loc["MAF", "group"] == "High_income__NA"

    def test_duplicate_group_codes_raise(self, tmp_path, monkeypatch):
        m = _load_series(POPULATION_2020)
        csv = tmp_path / "groups.csv"
        _pop_group_csv(csv, _POP_GROUP_ROWS + [("USA", "High_income", "UpperMid_urban")])
        monkeypatch.setattr(m, "GROUP_CSV", csv)
        with pytest.raises(ValueError, match="USA"):
            m.load_groups()

    def test_a_member_state_without_a_group_stops_the_step(self):
        m = _load_series(POPULATION_2020)
        ct = pd.DataFrame({"wb_a3": ["DRC", "USA", "AIA"],
                           "IncomeGroup": ["NA", "High_income", "NA"],
                           "UrbGroup": ["NA", "High_urban", "NA"],
                           "group": ["NA", "High_income__High_urban", "NA"]})
        with pytest.raises(ValueError, match="DRC"):
            m.check_group_coverage(ct, {"DRC", "USA"})
        m.check_group_coverage(ct, {"USA"})          # a territory (AIA) may stay NA

    def test_member_codes_come_from_the_boundary_with_the_iso_fallback(self, tmp_path):
        import geopandas as gpd
        from shapely.geometry import Point
        m = _load_series(POPULATION_2020)
        gdf = gpd.GeoDataFrame(
            {"WB_A3": ["DRC", None, "AIA", "USA"], "ISO_A3": ["COD", "HTI", "AIA", "USA"],
             "WB_STATUS": ["Member State", "Member State", "Territory", "Member State"]},
            geometry=[Point(i, i) for i in range(4)], crs="EPSG:4326")
        shp = tmp_path / "adm0.shp"
        gdf.to_file(shp)
        assert m.wb_member_codes(str(shp)) == {"DRC", "HTI", "USA"}


# ------------------------------------------------------- undefined names --

def _pop_write_tif(path, arr, descriptions=None, nodata=None, tags=None):
    import rasterio
    from rasterio.transform import from_origin
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None]
    with rasterio.open(path, "w", driver="GTiff", width=arr.shape[2], height=arr.shape[1],
                       count=arr.shape[0], dtype=arr.dtype, crs="EPSG:4326",
                       transform=from_origin(0.0, 1.0, 1 / 120, 1 / 120), nodata=nodata) as dst:
        dst.write(arr)
        for i, d in enumerate(descriptions or [], start=1):
            dst.set_band_description(i, d)
        if tags:
            dst.update_tags(**tags)
    return str(path)


def _undefined_names(path):
    """Names a function or the module reads but nothing defines (pyflakes-style)."""
    src = Path(path).read_text()
    top = symtable.symtable(src, str(path), "exec")
    defined = {s.get_name() for s in top.get_symbols()
               if s.is_assigned() or s.is_imported() or s.is_namespace()}
    known = defined | set(dir(builtins)) | {"__file__"}
    missing = set()

    def walk(table):
        for s in table.get_symbols():
            if table is top:
                if s.is_referenced() and s.get_name() not in known:
                    missing.add(s.get_name())
            elif s.is_global() and s.is_referenced() and s.get_name() not in known:
                missing.add(s.get_name())
        for child in table.get_children():
            walk(child)

    walk(top)
    return sorted(missing)


@pytest.mark.parametrize("path", [SERIES_DIR / "01_country_raster.py",
                                  SERIES_DIR / f"{POPULATION_2020}.py"],
                         ids=lambda p: p.name)
def test_no_undefined_names(path):
    assert _undefined_names(path) == []


def test_the_undefined_name_check_finds_a_missing_name():
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
        fh.write("def f(mode):\n    return {'value_rule': str(rule.get('mode'))}\n")
    try:
        assert _undefined_names(fh.name) == ["rule"]
    finally:
        os.unlink(fh.name)


# ---------------------------------------------------------- default dirs --

def test_default_dirs_follow_out_root_and_import_creates_nothing(tmp_path):
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    code = (
        "import importlib.util, sys\n"
        f"sys.path.insert(0, {str(REPO / 'src')!r})\n"
        "import urban_land_projections.pipeline_config as cfg\n"
        "def load(stem):\n"
        f"    spec = importlib.util.spec_from_file_location(stem, {str(SERIES_DIR)!r} + '/' + stem + '.py')\n"
        "    mod = importlib.util.module_from_spec(spec); sys.modules[stem] = mod\n"
        "    spec.loader.exec_module(mod); return mod\n"
        f"a = load({POPULATION_2020!r})\n"
        "print(a.OUT_DIR); print(a.CURRENT_LONG); print(a.FUTURE_LONG)\n"
        "print(cfg.COUNTRY_SERIES_DIR)\n"
    )
    env = {**os.environ, "PROJ_DATA_ROOT": str(data), "PROJ_OUT_ROOT": str(out),
           "PYTHONDONTWRITEBYTECODE": "1"}
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    out_dir, cur, fut, cfg_dir = [Path(s) for s in res.stdout.split()]
    traj = out / "03_country_series" / "ADM0"
    assert cfg_dir == out / "03_country_series"
    assert out_dir == cfg_dir
    assert cur == traj / "urban_land_observed.csv"
    assert fut == traj / "urban_land_projected.csv"
    assert not out.exists() and not (data / "_OUT").exists()

UTILS = "urban_land_projections.pipeline_utils"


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


# ── ADM0 population (pipeline_utils) ─────────────────────────────────────────

class TestAdm0Pop:

    def _inputs(self, tmp_path):
        import geopandas as gpd
        from shapely.geometry import box

        _tif(tmp_path / "tmpl.tif", np.zeros((4, 6)), top=10.0, left=0.0, nodata=0)
        _tif(tmp_path / "pop.tif", np.arange(24.0).reshape(4, 6), top=10.0, left=0.0)

        def cols(c0, c1):
            return box(c0 * RES, 10.0 - 4 * RES, c1 * RES, 10.0)

        gdf = gpd.GeoDataFrame(
            {"WB_A3": ["FRA", "FRA", None], "ISO_A3": ["FRA", "REU", "HTI"],
             "NAM_0": ["France", "Reunion", "Haiti"]},
            geometry=[cols(0, 2), cols(2, 3), cols(3, 6)], crs="EPSG:4326")
        gdf.to_file(tmp_path / "adm0.gpkg", driver="GPKG")
        return [str(tmp_path / n) for n in ("tmpl.tif", "adm0.gpkg", "pop.tif")]

    # column sums of arange(24).reshape(4, 6): 36, 40, 44, 48, 52, 56
    EXPECT = {"FRA": 36.0 + 40 + 44, "HTI": 48.0 + 52 + 56}

    def test_one_row_per_code_including_haiti(self, tmp_path):
        utils = importlib.import_module(UTILS)
        cache = tmp_path / "cache.csv"
        df = utils.load_adm0_pop(*self._inputs(tmp_path), cache_csv=str(cache))
        assert df.set_index("wb_a3")["pop_total"].to_dict() == self.EXPECT
        assert df.set_index("wb_a3").loc["FRA", "country"] == "France"
        assert pd.read_csv(cache).set_index("wb_a3")["pop_total"].to_dict() == self.EXPECT

    @pytest.mark.parametrize("stale", [
        {"wb_a3": ["FRA", "FRA", "HTI"], "country": ["France", "Reunion", "Haiti"],
         "pop_total": [1.0, 2.0, 3.0]},                         # one row per polygon
        {"wb_a3": ["FRA", ""], "country": ["France", "Haiti"], "pop_total": [1.0, 3.0]},
        {"wb_a3": ["FRA"], "country": ["France"], "pop_total": [1.0]},   # no HTI
    ])
    def test_stale_cache_is_rebuilt(self, tmp_path, stale):
        utils = importlib.import_module(UTILS)
        cache = tmp_path / "cache.csv"
        pd.DataFrame(stale).to_csv(cache, index=False)
        df = utils.load_adm0_pop(*self._inputs(tmp_path), cache_csv=str(cache))
        assert df.set_index("wb_a3")["pop_total"].to_dict() == self.EXPECT

    def test_valid_cache_is_reused(self, tmp_path):
        utils = importlib.import_module(UTILS)
        cache = tmp_path / "cache.csv"
        pd.DataFrame({"wb_a3": ["FRA", "HTI"], "country": ["France", "Haiti"],
                      "pop_total": [1.0, 2.0]}).to_csv(cache, index=False)
        df = utils.load_adm0_pop(*self._inputs(tmp_path), cache_csv=str(cache))
        assert df.set_index("wb_a3")["pop_total"].to_dict() == {"FRA": 1.0, "HTI": 2.0}
