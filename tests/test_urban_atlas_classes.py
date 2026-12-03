#!/usr/bin/env python3
"""
Urban Atlas definition checks (Supplementary Methods S8): 11_urban_atlas_class_areas.py
and 16_methods_urban_atlas_scenarios.py.

(a) A synthetic two-city table with hand-computed class shares, scenario factors
    and offsets, the failure modes of the scenario script (missing or malformed
    inputs stop it), and the sampling / area / failure rules of 11_urban_atlas_class_areas on a small
    synthetic archive.
(b) The deposited class-area table and ED 6 cache reproduce the numbers of the
    Supplementary Methods: transport classes about 21 % of urban land (16.4 %
    roads), discontinuous fabric about 45 %, offset 3.83 pp -> 1.5 pp (transport
    excluded) and 0.8 pp (sealing-degree weights). Skipped when the deposited table is absent.
"""

import importlib.util
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(REPO / "src"))

UA_CLASS_AREAS = REPO / "01_download" / "11_urban_atlas_class_areas.py"

UA_SCENARIOS = REPO / "08_tables" / "16_methods_urban_atlas_scenarios.py"


def _load(path: Path):
    name = f"_ua_class_{path.stem}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


@pytest.fixture(scope="module")
def sc():
    return _load(UA_SCENARIOS)


# Two cities; urban classes and two non-urban ones (21000, 31000).
# Pooled urban land (12 classes) = 120 km2, FUA = 300 km2.
#   transport 12210 + 12220 + 12230 + 12400 = 5 + 20 + 10 + 5 = 40  (33.33 %)
#   roads 12210 + 12220 = 25 (20.83 %); discontinuous fabric 11210 + 11240 = 30 (25 %)
SYNTHETIC = pd.DataFrame(
    [("A", 11100, 10.0), ("A", 11210, 20.0), ("A", 12100, 30.0), ("A", 12220, 20.0),
     ("A", 21000, 120.0),
     ("B", 11240, 10.0), ("B", 11300, 10.0), ("B", 12210, 5.0), ("B", 12400, 5.0),
     ("B", 12230, 10.0), ("B", 31000, 60.0)],
    columns=["city", "cls", "km2"])

UA_PCT, SAT_PCT = 12.0, 8.0


def _cache(path: Path, ua=UA_PCT, sat=SAT_PCT, extra_rows=()):
    rows = [("Europe", 2018, "UrbanAtlas", ua), ("Europe", 2018, "sat_median", sat),
            ("Europe", 2021, "UrbanAtlas", 99.0), ("USA", 2018, "sat_median", 99.0)]
    pd.DataFrame(rows + list(extra_rows),
                 columns=["region", "year", "source", "value_pct"]).to_csv(path, index=False)
    return path


# ── (a) synthetic table ──────────────────────────────────────────────
class TestSyntheticSummary:

    def test_sample_and_area_shares(self, sc):
        s = sc.summarize(SYNTHETIC)
        assert s["n_cities"] == 2
        assert s["fua_km2"] == pytest.approx(300.0)
        assert s["urban_km2"] == pytest.approx(120.0)
        assert s["urban_pct_of_fua"] == pytest.approx(40.0)
        assert s["transport_pct"] == pytest.approx(100 * 40 / 120)
        assert s["road_pct"] == pytest.approx(100 * 25 / 120)
        assert s["fabric_pct"] == pytest.approx(25.0)
        assert s["class_share_pct"][12100] == pytest.approx(25.0)
        assert s["class_share_pct"].sum() == pytest.approx(100.0)

    def test_transport_share_per_city(self, sc):
        # A: 20 of 80 km2 = 25 %; B: 20 of 40 km2 = 50 %
        s = sc.summarize(SYNTHETIC)
        assert s["city_transport_median_pct"] == pytest.approx(37.5)

    def test_non_urban_classes_do_not_enter_the_urban_area(self, sc):
        area = sc.class_area(SYNTHETIC)
        assert list(area.index) == list(sc.URBAN_CLASSES)
        assert area.sum() == pytest.approx(120.0)
        assert area[11230] == 0.0           # absent class counts zero


class TestSyntheticScenarios:

    def test_factors_by_hand(self, sc):
        t = sc.scenario_table(SYNTHETIC, UA_PCT, SAT_PCT).set_index("scenario")
        assert t.loc["S0", "factor"] == pytest.approx(1.0)
        assert t.loc["S1", "factor"] == pytest.approx(80 / 120)            # drop 40
        assert t.loc["S2", "factor"] == pytest.approx(70 / 120)            # and 11240 (10)
        # 10*0.9 + 20*0.65 + 10*0.05 + (10 + 30 + 5 + 20 + 10 + 5) = 102.5
        assert t.loc["S3", "factor"] == pytest.approx(102.5 / 120)
        # S3 without the transport classes: 9 + 13 + 0.5 + 10 + 30 = 62.5
        assert t.loc["S4", "factor"] == pytest.approx(62.5 / 120)

    def test_offsets_by_hand(self, sc):
        t = sc.scenario_table(SYNTHETIC, UA_PCT, SAT_PCT).set_index("scenario")
        expected_ua_minus_sat = {"S0": 4.0, "S1": 0.0, "S2": -1.0, "S3": 2.25, "S4": -1.75}
        for code, value in expected_ua_minus_sat.items():
            assert t.loc[code, "offset_ua_minus_satellite_pp"] == pytest.approx(value), code
            assert t.loc[code, "offset_satellite_minus_ua_pp"] == pytest.approx(-value), code
        assert t.loc["S3", "ua_pct"] == pytest.approx(10.25)
        assert t.loc["S4", "satellite_vs_ua_pct"] == pytest.approx(100 * 1.75 / 6.25)

    def test_scenario_definitions(self, sc):
        by_code = {code: (w, d) for code, _, w, d in sc.SCENARIOS}
        assert [c for c, *_ in sc.SCENARIOS] == ["S0", "S1", "S2", "S3", "S4"]
        assert set(by_code["S1"][1]) == {12210, 12220, 12230, 12300, 12400}
        assert set(by_code["S2"][1]) == set(by_code["S1"][1]) | {11240}
        assert dict(by_code["S3"][0]) == {11100: 0.9, 11210: 0.65, 11220: 0.4, 11230: 0.2, 11240: 0.05}
        assert by_code["S4"][0] == by_code["S3"][0] and by_code["S4"][1] == by_code["S1"][1]


class TestSyntheticRun:

    def test_main_writes_csv_and_md(self, sc, tmp_path, capsys):
        shares = tmp_path / "shares.csv"
        SYNTHETIC.to_csv(shares, index=False)
        out = tmp_path / "out"
        sc.main(["--shares-csv", str(shares), "--cache-csv", str(_cache(tmp_path / "cache.csv")),
                 "--out-dir", str(out)])
        table = pd.read_csv(out / "methods_urban_atlas_scenarios.csv")
        assert list(table["scenario"]) == ["S0", "S1", "S2", "S3", "S4"]
        assert table["offset_ua_minus_satellite_pp"].round(2).tolist() == [4.0, 0.0, -1.0, 2.25, -1.75]
        md = (out / "methods_urban_atlas_scenarios.md").read_text(encoding="utf-8")
        assert "| S3 |" in md and "+2.25" in md
        printed = capsys.readouterr().out
        assert "transport classes" in printed and "S4" in printed

    def test_output_text_uses_the_project_terms(self, sc, tmp_path):
        shares = tmp_path / "shares.csv"
        SYNTHETIC.to_csv(shares, index=False)
        out = tmp_path / "out"
        sc.main(["--shares-csv", str(shares), "--cache-csv", str(_cache(tmp_path / "cache.csv")),
                 "--out-dir", str(out)])
        text = ((out / "methods_urban_atlas_scenarios.md").read_text(encoding="utf-8")
                + (out / "methods_urban_atlas_scenarios.csv").read_text(encoding="utf-8")).lower()
        for banned in ("forecast", "urban extent", "urban-land"):
            assert banned not in text


class TestInputsFailLoudly:

    def test_missing_shares_file(self, sc, tmp_path):
        with pytest.raises(FileNotFoundError, match="class areas not found"):
            sc.load_shares(tmp_path / "absent.csv")

    def test_missing_cache_file(self, sc, tmp_path):
        with pytest.raises(FileNotFoundError, match="ED 6 cache not found"):
            sc.europe_means(tmp_path / "absent.csv")

    def test_main_stops_on_missing_input(self, sc, tmp_path):
        with pytest.raises(FileNotFoundError):
            sc.main(["--shares-csv", str(tmp_path / "absent.csv"),
                     "--cache-csv", str(_cache(tmp_path / "cache.csv")),
                     "--out-dir", str(tmp_path / "out")])
        assert not (tmp_path / "out").exists()

    def test_shares_with_missing_column(self, sc, tmp_path):
        bad = tmp_path / "bad.csv"
        SYNTHETIC.drop(columns="km2").to_csv(bad, index=False)
        with pytest.raises(ValueError, match="missing columns"):
            sc.load_shares(bad)

    def test_shares_with_negative_area(self, sc, tmp_path):
        bad = tmp_path / "bad.csv"
        SYNTHETIC.assign(km2=-1.0).to_csv(bad, index=False)
        with pytest.raises(ValueError, match="non-negative"):
            sc.load_shares(bad)

    def test_sample_without_urban_land(self, sc):
        with pytest.raises(ValueError, match="no urban land"):
            sc.class_area(SYNTHETIC[SYNTHETIC["cls"].isin([21000, 31000])])

    def test_cache_without_the_europe_2018_row(self, sc, tmp_path):
        path = tmp_path / "cache.csv"
        pd.DataFrame([("Europe", 2018, "UrbanAtlas", 11.0)],
                     columns=["region", "year", "source", "value_pct"]).to_csv(path, index=False)
        with pytest.raises(ValueError, match="sat_median"):
            sc.europe_means(path)

    def test_cache_with_a_duplicate_row(self, sc, tmp_path):
        path = _cache(tmp_path / "cache.csv", extra_rows=[("Europe", 2018, "UrbanAtlas", 5.0)])
        with pytest.raises(ValueError, match="found 2"):
            sc.europe_means(path)

    def test_cache_means(self, sc, tmp_path):
        assert sc.europe_means(_cache(tmp_path / "cache.csv")) == (UA_PCT, SAT_PCT)


# ── 11_urban_atlas_class_areas on a synthetic archive ────────────────────────────────────
@pytest.fixture(scope="module")
def sh():
    return _load(UA_CLASS_AREAS)


class TestSampling:

    def test_every_kth_of_the_sorted_names(self, sh):
        names = [f"UA/c{i}.zip" for i in (4, 0, 3, 1, 2)]
        assert sh.sample_cities(names, 2) == ["UA/c0.zip", "UA/c2.zip", "UA/c4.zip"]
        assert sh.sample_cities(names, 1) == sorted(names)

    def test_k_below_one_is_an_error(self, sh):
        with pytest.raises(ValueError):
            sh.sample_cities(["a.zip"], 0)

    def test_output_name(self, sh):
        assert sh.out_csv_name(2018, 20) == "urban_atlas_class_areas_2018.csv"


try:
    import geopandas as gpd
except ImportError:                                  # the 11_urban_atlas_class_areas reader tests need it
    gpd = None

needs_geopandas = pytest.mark.skipif(gpd is None, reason="geopandas not installed")


def _city_gdf(classes, code_col="code_2018"):
    """One 1 km2 square (EPSG:3035) per class value, side by side."""
    from shapely.geometry import box
    geoms = [box(4000000 + 1000 * i, 3000000, 4000000 + 1000 * (i + 1), 3001000)
             for i in range(len(classes))]
    return gpd.GeoDataFrame({code_col: classes}, geometry=geoms, crs="EPSG:3035")


@needs_geopandas
class TestClassAreas:

    def test_km2_per_class_and_non_digit_class(self, sh):
        gdf = _city_gdf(["11100", "11100", "12220", "n/a"])
        out = sh.class_areas(gdf, lambda cols: "code_2018").set_index("cls")["km2"]
        assert out.to_dict() == pytest.approx({-1: 1.0, 11100: 2.0, 12220: 1.0})

    def test_no_class_column(self, sh):
        gdf = _city_gdf(["11100"], code_col="label")
        with pytest.raises(ValueError, match="no class column"):
            sh.class_areas(gdf, lambda cols: None)


def _write_archive(path: Path, cities: dict, tmp: Path):
    """Yearly archive of nested city zips; a city maps to a class list, or None (no vector file)."""
    with zipfile.ZipFile(path, "w") as outer:
        for name, classes in cities.items():
            inner = tmp / f"{name}.zip"
            with zipfile.ZipFile(inner, "w") as z:
                if classes is None:
                    z.writestr("Data/readme.txt", "no vector file")
                else:
                    gpkg = tmp / f"{name}.gpkg"
                    _city_gdf(classes).to_file(gpkg, driver="GPKG")
                    z.write(gpkg, f"Data/{name}.gpkg")
            outer.write(inner, f"UA_2018/{name}.zip")


@needs_geopandas
class TestShareTableFromArchive:

    def _run(self, sh, tmp_path, cities, *args):
        ua = tmp_path / "ua"
        ua.mkdir(exist_ok=True)
        work = tmp_path / "work"
        work.mkdir(exist_ok=True)
        _write_archive(ua / "UA_2018_3035_eu.zip", cities, work)
        out = tmp_path / "out" / "shares.csv"
        sh.main(["--ua-dir", str(ua), "--tmp-dir", str(work), "--out-csv", str(out), *args])
        return out

    def test_systematic_sample_and_areas(self, sh, tmp_path):
        cities = {"c0": ["11100", "12220"], "c1": ["11100"], "c2": ["12100", "12100", "21000"]}
        out = self._run(sh, tmp_path, cities, "--k", "2")
        table = pd.read_csv(out)
        assert list(table.columns) == ["city", "cls", "km2"]
        assert sorted(table["city"].unique()) == ["c0", "c2"]          # every 2nd of c0, c1, c2
        assert table.set_index(["city", "cls"])["km2"].to_dict() == pytest.approx(
            {("c0", 11100): 1.0, ("c0", 12220): 1.0, ("c2", 12100): 2.0, ("c2", 21000): 1.0})

    def test_limit_reads_the_first_sampled_cities_only(self, sh, tmp_path):
        cities = {"c0": ["11100"], "c1": ["11100"], "c2": ["12100"]}
        out = self._run(sh, tmp_path, cities, "--k", "1", "--limit", "2")
        assert sorted(pd.read_csv(out)["city"].unique()) == ["c0", "c1"]

    def test_unreadable_city_stops_the_run_and_writes_nothing(self, sh, tmp_path):
        cities = {"c0": ["11100"], "c1": None}
        with pytest.raises(RuntimeError, match="no table written"):
            self._run(sh, tmp_path, cities, "--k", "1")
        assert not (tmp_path / "out" / "shares.csv").exists()

    def test_missing_archive_is_an_error(self, sh, tmp_path):
        with pytest.raises(FileNotFoundError, match="Urban Atlas archive not found"):
            sh.main(["--ua-dir", str(tmp_path), "--out-csv", str(tmp_path / "x.csv")])


# ── (b) deposited table and cache ────────────────────────────────────
def _deposit():
    mod = _load(UA_SCENARIOS)
    return mod, mod.SHARES_CSV, mod.CACHE_CSV


_, DEPOSITED_SHARES, DEPOSITED_CACHE = _deposit()

needs_deposit = pytest.mark.skipif(
    not (DEPOSITED_SHARES.is_file() and DEPOSITED_CACHE.is_file()),
    reason="deposited Urban Atlas class areas / ED 6 cache not present")


@needs_deposit
class TestDepositedSample:

    @pytest.fixture(scope="class")
    def summary(self, sc):
        return sc.summarize(sc.load_shares(DEPOSITED_SHARES))

    @pytest.fixture(scope="class")
    def scenarios(self, sc):
        ua, sat = sc.europe_means(DEPOSITED_CACHE)
        return sc.scenario_table(sc.load_shares(DEPOSITED_SHARES), ua, sat).set_index("scenario")

    def test_sample_size(self, summary):
        assert summary["n_cities"] == 39
        assert summary["fua_km2"] == pytest.approx(51649, abs=1)

    def test_twelve_class_urban_land_share_of_fua(self, summary):
        assert summary["urban_pct_of_fua"] == pytest.approx(11.6, abs=0.05)

    def test_transport_roads_and_fabric_shares(self, summary):
        assert summary["transport_pct"] == pytest.approx(20.7, abs=0.05)     # "about 21 %"
        assert summary["road_pct"] == pytest.approx(16.4, abs=0.05)
        assert summary["fabric_pct"] == pytest.approx(45.0, abs=0.05)

    def test_europe_2018_means_from_the_cache(self, sc):
        ua, sat = sc.europe_means(DEPOSITED_CACHE)
        assert ua == pytest.approx(11.29, abs=0.005)
        assert sat == pytest.approx(7.46, abs=0.005)

    def test_regional_offset(self, scenarios):
        assert scenarios.loc["S0", "offset_ua_minus_satellite_pp"] == pytest.approx(3.83, abs=0.005)

    def test_transport_exclusion_gives_the_published_offset(self, scenarios):
        s1 = scenarios.loc["S1", "offset_ua_minus_satellite_pp"]
        assert s1 == pytest.approx(1.49, abs=0.005)
        assert f"{s1:.1f}" == "1.5"

    def test_sealing_weights_give_the_published_offset(self, scenarios):
        s3 = scenarios.loc["S3", "offset_ua_minus_satellite_pp"]
        assert s3 == pytest.approx(0.81, abs=0.005)
        assert f"{s3:.1f}" == "0.8"

    def test_other_scenarios(self, scenarios):
        assert scenarios.loc["S2", "offset_ua_minus_satellite_pp"] == pytest.approx(0.84, abs=0.005)
        assert scenarios.loc["S4", "offset_ua_minus_satellite_pp"] == pytest.approx(-1.53, abs=0.005)
