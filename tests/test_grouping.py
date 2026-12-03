#!/usr/bin/env python3
"""
Country groupings (02_groupings) and the figures that merge them.

- Fig 3 and SI 6 build the observed baseline from the canonical 6 products
  only
- Fig 3 c/d, SI 6 and SI 10 remap the trajectory codes (ADO/DRC/ROM/TMP/WBG)
  before merging the grouping tables, and SI 10 merges one grouping row per
  code, so n is the country-set size in every panel
- 02_climate_zones writes one climate row per country code, on the trajectory unit,
  with the zone fractions of the union of its polygons; duplicate codes and
  malformed grouping rows stop the run
- 01_income_urbanization_groups encodes the VEN / XKX values of the 2024 grouping files, so a
  code-only run reproduces them: the Venezuela urban share comes from the World Bank series
  and the Kosovo share from UN WUP 2025
- ED 1 takes obs_2050 from country_table.csv, a family whose closest
  SSP is tied casts no vote and panel a is binned on the integer
  number of agreeing families
- 02_climate_zones writes the 2021 three-way grouping, one row per code
"""

import contextlib
import importlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(REPO / "src"))

FIGS = REPO / "07_figures"


COUNTRY_SETS = "urban_land_projections.country_sets"

TRAJ_NAME = "urban_land_{}.csv"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # register before exec (Python 3.13 dataclass rule)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def country_sets(monkeypatch):
    """Return a setter that pins every country-set loader to the given codes."""
    monkeypatch.syspath_prepend(str(FIGS))
    cs = importlib.import_module(COUNTRY_SETS)

    def use(codes):
        monkeypatch.setattr(cs, "load_paper_countries", lambda out_dir=None: set(codes))
        monkeypatch.setattr(cs, "load_canonical_countries",
                            lambda option="A", out_dir=None: set(codes))
    return use


def _write_trajectories(adm0_dir, country="DRC"):
    """CURRENT: canonical C3S/GHSL plus ESRI (not canonical, ~4x higher and steeper).
    FUTURE: two SSP2 products and one SSP3 product."""
    adm0_dir.mkdir(parents=True, exist_ok=True)
    years = range(2010, 2021)
    cur = [{"product": p, "wb_a3": country, "year": y,
            "u_mean_area": base + slope * (y - 2010)}
           for p, base, slope in (("C3S", 0.10, 0.001), ("GHSL", 0.12, 0.003),
                                  ("ESRI", 0.50, 0.020))
           for y in years]
    fut = [{"product": p, "wb_a3": country, "year": y,
            "u_mean_area": 0.05 + 0.001 * (y - 2020)}
           for p in ("CHEN_SSP2_RCP45", "GAO_SSP2", "GAO_SSP3")
           for y in (2020, 2030, 2040, 2050)]
    pd.DataFrame(cur).to_csv(adm0_dir / TRAJ_NAME.format("observed"), index=False)
    pd.DataFrame(fut).to_csv(adm0_dir / TRAJ_NAME.format("projected"), index=False)
    # canonical-only expectations: baseline = median of the 2018-2020 product means
    c3s = np.mean([0.10 + 0.001 * k for k in (8, 9, 10)])
    ghsl = np.mean([0.12 + 0.003 * k for k in (8, 9, 10)])
    return {"obs_baseline": np.median([c3s, ghsl]), "slope_obs": np.median([0.001, 0.003])}


# ── Fig 3 ───────────────────────────────────────────────────────────────────

class TestFig3:

    @pytest.fixture
    def fig03(self, country_sets):
        country_sets({"DRC", "ROM", "USA"})
        return _load("fig03_under_test", REPO / "07_figures" / "fig03_bias_by_income_climate.py")

    def test_observed_baseline_and_slope_use_only_canonical_products(self, fig03, tmp_path):
        expect = _write_trajectories(tmp_path / "03_country_series" / "ADM0")
        out = fig03._compute_anchor_ssp(str(tmp_path), ssp_label="SSP2")
        row = out.set_index("wb_a3").loc["DRC"]
        assert row["obs_baseline"] == pytest.approx(expect["obs_baseline"], abs=1e-12)
        assert row["slope_obs"] == pytest.approx(expect["slope_obs"], abs=1e-12)

    def _grouping(self, tmp_path):
        clim_dir = tmp_path / "02_groupings"
        clim_dir.mkdir()
        # a per-polygon 3-way file repeats a code once per polygon (COD twice here)
        pd.DataFrame({
            "wb_a3": ["COD", "COD", "ROU", "USA"],
            "income_group": ["Low_income", "Low_income", "High_income", "High_income"],
            "kg_dominant_zone": ["A_Tropical", "A_Tropical", "D_Cold", "C_Temperate"],
        }).to_csv(clim_dir / "country_groups.csv", index=False)
        grp_dir = tmp_path / "grouping"
        grp_dir.mkdir()
        pd.DataFrame({
            "CountryCode": ["COD", "ROU", "USA"],
            "IncomeGroup": ["Low_income", "High_income", "High_income"],
            "UrbPct_2024": [47.0, 55.0, 83.0],
        }).to_csv(grp_dir / "income_urbanization_groups_2024.csv", index=False)
        return grp_dir

    @pytest.mark.parametrize("panel", ["c", "d"])
    def test_heatmap_panels_keep_remapped_countries(self, fig03, tmp_path, monkeypatch,
                                                    capsys, panel):
        import matplotlib.pyplot as plt
        monkeypatch.setattr(fig03, "GROUPING_DIR", str(self._grouping(tmp_path)))
        anchor = pd.DataFrame({"wb_a3": ["DRC", "ROM", "USA"],
                               "bias_pct": [-60.0, -30.0, -10.0],
                               "GR": [0.2, 0.5, 0.9]})
        fig, ax = plt.subplots()
        getattr(fig03, f"_panel_{panel}")(ax, str(tmp_path), anchor_df_override=anchor)
        plt.close(fig)
        assert f"[fig03] panel {panel}: n=3 countries\n" in capsys.readouterr().out

    def test_main_set_is_complete_in_every_panel(self, monkeypatch, capsys):
        """Deposited bundle: n = 177 in panel a; b and d leave out only the
        countries with an undefined growth-rate ratio; the heatmaps c and d
        also leave out the polar zone (Iceland, Tajikistan), as Figure 2c
        does."""
        from urban_land_projections.pipeline_config import OUT_ROOT
        traj = Path(OUT_ROOT) / "03_country_series" / "ADM0"
        grouping = Path(OUT_ROOT) / "02_groupings" / "country_groups.csv"
        if not (traj / TRAJ_NAME.format("observed")).exists() or not grouping.exists():
            pytest.skip("deposited ADM0 trajectories / grouping not available")
        import matplotlib.pyplot as plt
        monkeypatch.setenv("PAPER_SCOPE", "main")
        mod = _load("fig03_bundle_under_test", REPO / "07_figures" / "fig03_bias_by_income_climate.py")
        anchor = mod._compute_anchor_ssp(str(OUT_ROOT))
        fig, axes = plt.subplots(2, 2)
        for ax, panel in zip(axes.ravel(), "abcd"):
            getattr(mod, f"_panel_{panel}")(ax, str(OUT_ROOT), anchor_df_override=anchor)
        plt.close(fig)
        out = capsys.readouterr().out
        undefined = sorted(anchor.loc[anchor["GR"].isna(), "wb_a3"])
        assert undefined == ["STP"]                 # observed slope 0
        n_gr = len(anchor) - len(undefined)
        assert n_gr == 176
        polar = "; polar or no climate/income group: ISL, TJK"
        expect = {"a": f"n={len(anchor)} countries", "b": f"n={n_gr} countries",
                  "c": f"n={len(anchor) - 2} countries{polar}",
                  "d": f"n={n_gr - 2} countries{polar}"}
        for panel, tail in expect.items():
            assert f"[fig03] panel {panel}: {tail}\n" in out
        for panel in "bd":
            assert (f"[fig03] panel {panel}: undefined growth-rate ratio, "
                    f"left out: STP\n") in out
        assert len(anchor) == 177


# ── SI 6 ────────────────────────────────────────────────────────────────────

class TestSI6:

    @pytest.fixture
    def si06(self, country_sets):
        country_sets({"DRC", "USA"})
        return _load("si06_under_test", REPO / "07_figures" / "si06_bias_absolute_pp.py")

    def test_baseline_uses_only_canonical_products(self, si06, tmp_path, monkeypatch):
        expect = _write_trajectories(tmp_path / "03_country_series" / "ADM0")
        monkeypatch.setattr(si06, "_OUT", str(tmp_path))
        out = si06._compute_anchor_ssp("SSP2").set_index("wb_a3")
        assert out.loc["DRC", "obs_baseline"] == pytest.approx(expect["obs_baseline"], abs=1e-12)

    def test_income_merge_remaps_trajectory_codes(self, si06):
        anchor = pd.DataFrame({"wb_a3": ["DRC", "ROM", "TMP", "ADO", "USA"],
                               "bias_pp": [-1.0, -0.5, -0.2, 0.1, 0.3]})
        income = pd.DataFrame({"wb_a3": ["COD", "ROU", "TLS", "AND", "USA"],
                               "income": ["Low", "High", "LowerMiddle", "High", "High"]})
        out = si06._attach_income(anchor, income)
        assert len(out) == 5
        assert dict(zip(out["wb_a3"], out["income"]))["DRC"] == "Low"


# ── SI 10 ───────────────────────────────────────────────────────────────────

class TestSI10:

    def test_each_country_counted_once_and_remapped(self, country_sets):
        country_sets({"DRC", "ZWE", "USA"})
        si10 = _load("si10_under_test", REPO / "07_figures" / "si10_sensitivity_country_set.py")
        anchor = pd.DataFrame({"wb_a3": ["DRC", "ZWE", "USA"],
                               "obs_baseline": [0.02, 0.04, 0.10],
                               "fcast_baseline": [0.008, 0.018, 0.09],
                               "u_norm": [0.40, 0.45, 0.90],
                               "slope_obs": 0.0, "slope_fut": 0.0})
        grouping = pd.DataFrame({   # ZWE twice, as in the per-polygon 3-way file
            "wb_a3": ["COD", "ZWE", "ZWE", "USA"],
            "income_group": ["Low_income", "LowerMiddle_income", "LowerMiddle_income",
                             "High_income"],
            "urban_group": "Low_urban", "CountryName": ["COD", "ZWE", "ZWE", "USA"]})
        wpp = pd.DataFrame({"iso3": ["COD", "ZWE", "USA"],
                            "pop_2020": [90e6, 15e6, 330e6], "pop_2050": [200e6, 25e6, 370e6]})
        urb = pd.DataFrame({"CountryCode": ["COD", "ZWE", "USA"],
                            "UrbPct_2024": [47.0, 32.0, 83.0]})
        s = si10._compute_option_stats(anchor, grouping, wpp, urb, "A")
        assert s["n"] == 3
        assert sum(s["income_counts"].values()) == 3
        assert s["income_counts"]["Low_income"] == 1          # DRC found via COD
        assert len(s["bias_vals"]) == 3
        # severe (the Fig 4 class, u_norm < 0.5): DRC 0.40 and ZWE 0.45, each once
        expect_2020 = (90e6 * 0.47 + 15e6 * 0.32) / 1e9
        assert s["severe_2020_B"] == pytest.approx(expect_2020)


# ── ED 1 ────────────────────────────────────────────────────────────────────

class TestED1:

    @pytest.fixture
    def ed01(self, country_sets):
        country_sets({"DRC"})
        return _load("ed01_under_test", REPO / "07_figures" / "ed01_ssp_disagreement.py")

    def test_identical_ssp_values_cast_no_vote(self, ed01):
        assert ed01.closest_ssp(2.0, {k: 0.0 for k in range(1, 6)}) is None

    def test_tie_at_the_minimum_casts_no_vote(self, ed01):
        assert ed01.closest_ssp(2.0, {1: 1.0, 2: 3.0, 3: 5.0, 4: 6.0, 5: 7.0}) is None

    def test_unique_closest_ssp_votes(self, ed01):
        assert ed01.closest_ssp(2.0, {1: 1.0, 2: 1.0, 3: 2.2, 4: 6.0, 5: 7.0}) == 3

    @pytest.mark.parametrize("k, label", [(1, "≤1/7"), (2, "2/7"), (3, "3/7"), (4, "4-5/7"),
                                          (5, "4-5/7"), (6, "≥6/7"), (7, "≥6/7")])
    def test_panel_a_class_is_binned_on_integer_k(self, ed01, k, label):
        assert ed01.SHARE_LABELS[ed01.share_class(k)].startswith(label)

    def _inputs(self, root, obs_2050):
        adm0 = root / "03_country_series" / "ADM0"
        adm0.mkdir(parents=True)
        rows = []
        for k in range(1, 6):
            rows += [{"product": f"CHEN_SSP{k}_RCP45", "wb_a3": "DRC", "year": 2050,
                      "u_mean_area": 0.01 * k},
                     {"product": f"GAO_SSP{k}", "wb_a3": "DRC", "year": 2050,
                      "u_mean_area": 0.005 * k},
                     {"product": f"LI_SSP{k}", "wb_a3": "DRC", "year": 2050,
                      "u_mean_area": 0.0}]
        pd.DataFrame(rows).to_csv(adm0 / TRAJ_NAME.format("projected"), index=False)
        src = root / "06_country_table"
        src.mkdir(parents=True)
        pd.DataFrame({"wb_a3": ["COD"], "obs_2050": [obs_2050]}).to_csv(
            src / "country_table.csv", index=False)

    def test_votes_use_master_obs_2050_and_tied_family_abstains(self, ed01, tmp_path,
                                                                 monkeypatch):
        self._inputs(tmp_path, obs_2050=0.021)
        monkeypatch.setattr(ed01, "_OUT", str(tmp_path))
        monkeypatch.setattr(ed01, "load_paper_countries", lambda: {"DRC"})
        row = ed01.compute_family_votes().set_index("wb_a3").loc["DRC"]
        assert row["obs_2050"] == pytest.approx(2.1)       # country table value, via COD
        assert row["n_families"] == 3
        assert row["n_families_voting"] == 2               # LI: all five SSPs 0
        assert row["votes_ssp2"] == 1 and row["votes_ssp4"] == 1  # CHEN 2 %, GAO 2 %
        assert row["mode_votes"] == 1 and row["n_unique_ssps"] == 2

    def test_country_without_master_obs_is_reported(self, ed01, tmp_path, monkeypatch,
                                                     capsys):
        self._inputs(tmp_path, obs_2050=float("nan"))
        monkeypatch.setattr(ed01, "_OUT", str(tmp_path))
        monkeypatch.setattr(ed01, "load_paper_countries", lambda: {"DRC"})
        assert ed01.compute_family_votes().empty
        assert "no obs_2050 in country_table.csv, skipped: DRC" in capsys.readouterr().out

    def test_missing_master_stops_the_run(self, ed01, tmp_path, monkeypatch):
        monkeypatch.setattr(ed01, "_OUT", str(tmp_path))
        with pytest.raises(FileNotFoundError, match="01_country_table"):
            ed01._load_obs_2050()


# ── 02_climate_zones climate grouping ───────────────────────────────────────

ZONES = ["A_Tropical", "B_Arid", "C_Temperate", "D_Cold", "E_Polar"]


@pytest.fixture
def climate_zones():
    return _load("climate_zones_under_test", REPO / "02_groupings" / "02_climate_zones.py")


def _polys(rows):
    """rows: (code, name, {zone: km2})"""
    return pd.DataFrame([{"wb_a3": c, "country": n,
                          **{f"area_{z}": a.get(z, 0.0) for z in ZONES}}
                         for c, n, a in rows])


class TestClimateGrouping:

    SPAIN = [("ESP", "Ceuta", {"C_Temperate": 20.0}),
             ("ESP", "Islet", {}),
             ("ESP", "Melilla", {"B_Arid": 12.0}),
             ("ESP", "Spain", {"C_Temperate": 380_000.0, "B_Arid": 118_000.0}),
             ("TUV", "Tuvalu", {})]

    def test_unit_codes_follow_the_trajectory_unit(self, climate_zones):
        gdf = pd.DataFrame({"ISO_A3": ["FRA", "REU", "COD", "HTI", "ALA"],
                            "WB_A3": ["FRA", "FRA", "DRC", None, "FIN"]})
        assert list(climate_zones.unit_codes(gdf)) == ["FRA", "FRA", "COD", "HTI", "FIN"]

    def test_one_row_per_code_with_union_fractions(self, climate_zones):
        out = climate_zones.summarise_zone_areas(_polys(self.SPAIN)).set_index("wb_a3")
        assert list(out.index) == ["ESP", "TUV"]
        esp = out.loc["ESP"]
        c, b = 380_020.0, 118_012.0
        assert esp["kg_dominant_zone"] == "C_Temperate"
        assert esp["kg_dominant_frac"] == pytest.approx(round(c / (c + b), 4))
        assert esp["kg_total_area_km2"] == pytest.approx(round(c + b, 1))
        assert esp["country"] == "Spain"                  # largest polygon
        tuv = out.loc["TUV"]
        assert tuv["kg_dominant_zone"] == "" and tuv["kg_dominant_zone_id"] == 0

    def test_result_does_not_depend_on_polygon_order(self, climate_zones):
        a = climate_zones.summarise_zone_areas(_polys(self.SPAIN)).set_index("wb_a3")
        b = climate_zones.summarise_zone_areas(_polys(self.SPAIN[::-1])).set_index("wb_a3")
        pd.testing.assert_frame_equal(a.loc[["ESP", "TUV"]], b.loc[["ESP", "TUV"]])

    def _grouping_csv(self, path, urban_group="High_urban"):
        pd.DataFrame({"CountryName": ["Spain", "Venezuela, RB"],
                      "CountryCode": ["ESP", "VEN"],
                      "UrbPct_2024": [81.8, 88.0],
                      "UrbGroup_2024": ["High_urban", urban_group],
                      "IncomeGroup": ["High_income", "UpperMiddle_income"],
                      "CountryName_OG": ["Spain", "Venezuela, RB"],
                      "Income_Urb_Group": ["High_income__High_urban",
                                           f"UpperMiddle_income__{urban_group}"]}
                     ).to_csv(path, index=False)

    def test_three_way_has_one_row_per_code(self, climate_zones, tmp_path, monkeypatch):
        self._grouping_csv(tmp_path / "grp.csv")
        monkeypatch.setattr(climate_zones, "GROUPING_CSV", tmp_path / "grp.csv")
        kg = climate_zones.summarise_zone_areas(_polys(self.SPAIN))
        out = climate_zones.cross_tab_3way(kg, tmp_path / "3way.csv")
        assert list(out["wb_a3"]) == ["ESP", "VEN"]
        assert out.set_index("wb_a3").loc["ESP", "kg_dominant_zone"] == "C_Temperate"
        assert (tmp_path / "3way.csv").exists()

    def test_duplicate_climate_codes_are_refused(self, climate_zones, tmp_path, monkeypatch):
        self._grouping_csv(tmp_path / "grp.csv")
        monkeypatch.setattr(climate_zones, "GROUPING_CSV", tmp_path / "grp.csv")
        per_polygon = pd.DataFrame({"wb_a3": ["ESP", "ESP"],
                                    "kg_dominant_zone": ["C_Temperate", "B_Arid"],
                                    "kg_dominant_zone_id": [3, 2],
                                    "kg_dominant_frac": [1.0, 1.0]})
        with pytest.raises(pd.errors.MergeError):
            climate_zones.cross_tab_3way(per_polygon, tmp_path / "3way.csv")

    def test_malformed_grouping_row_is_refused(self, climate_zones, tmp_path, monkeypatch):
        self._grouping_csv(tmp_path / "grp.csv", urban_group="88.0")
        monkeypatch.setattr(climate_zones, "GROUPING_CSV", tmp_path / "grp.csv")
        kg = climate_zones.summarise_zone_areas(_polys(self.SPAIN))
        with pytest.raises(ValueError, match="urban_group"):
            climate_zones.cross_tab_3way(kg, tmp_path / "3way.csv")

    def test_cached_per_polygon_table_is_recomputed(self, climate_zones, tmp_path, monkeypatch):
        import geopandas

        class Recompute(Exception):
            pass

        def _refuse(*args, **kwargs):
            raise Recompute

        monkeypatch.setattr(geopandas, "read_file", _refuse)
        monkeypatch.setattr(climate_zones, "SKIP_IF_EXISTS", True)
        cached = tmp_path / "kg.csv"
        pd.DataFrame({"wb_a3": ["ESP", "ESP"], "kg_dominant_zone": ["C_Temperate", ""]}
                     ).to_csv(cached, index=False)
        with pytest.raises(Recompute):
            climate_zones.dominant_zone_per_adm0(np.zeros((1, 1), np.uint8), cached)
        pd.DataFrame({"wb_a3": ["ESP"], "kg_dominant_zone": ["C_Temperate"]}
                     ).to_csv(cached, index=False)
        assert len(climate_zones.dominant_zone_per_adm0(np.zeros((1, 1), np.uint8), cached)) == 1


# ── 01_income_urbanization_groups overrides ─────────────────────────────────

def _infer_string():
    """pandas 3 infers the str dtype; pandas 2 needs the option switched on."""
    if int(pd.__version__.split(".")[0]) >= 3:
        return contextlib.nullcontext()
    return pd.option_context("future.infer_string", True)


@pytest.fixture
def income_groups():
    return _load("income_groups_under_test", REPO / "02_groupings" / "01_income_urbanization_groups.py")


class TestGroupingOverrides:

    def test_apply_overrides_returns_a_new_frame(self, income_groups):
        df = pd.DataFrame({"CountryCode": ["VEN", "XKX"], "UrbPct_2024": [88.505, np.nan]})
        out = income_groups.apply_overrides(df, "UrbPct_2024", {"XKX": 44.2})
        assert out.set_index("CountryCode").loc["XKX", "UrbPct_2024"] == 44.2
        assert np.isnan(df.loc[1, "UrbPct_2024"])          # input untouched

    def test_unknown_override_code_stops_the_run(self, income_groups):
        df = pd.DataFrame({"CountryCode": ["VEN"], "IncomeGroup": [np.nan]})
        with pytest.raises(ValueError, match="XKX"):
            income_groups.apply_overrides(df, "IncomeGroup", {"XKX": "UpperMiddle_income"})

    def _grouped_csv(self, income_groups, year):
        """build_tables() output for year as the CSV text main() would write.

        build_tables() only reads the World Bank inputs; nothing is written.
        """
        if not (income_groups.wb_urb_csv.exists() and income_groups.wb_oghist_xlsx.exists()):
            pytest.skip("World Bank inputs not available")
        tables = income_groups.build_tables(target_year=year)
        assert set(tables) == {
            f"income_urbanization_groups_{year}.csv",
            f"income_urbanization_groups_{year}_all_entities.csv",
            "_missing_income_rows.csv", "_only_in_urban_codes.csv",
            "_only_in_income_codes.csv"}
        return tables[f"income_urbanization_groups_{year}.csv"].to_csv(index=False)

    def test_2024_run_reproduces_the_deposited_grouping(self, income_groups):
        out = pd.read_csv(io.StringIO(self._grouped_csv(income_groups, 2024)),
                          keep_default_na=False)
        assert len(out) == 217 and not out["CountryCode"].duplicated().any()
        ven = out.set_index("CountryCode").loc["VEN"]
        # keep_default_na=False keeps empty cells, so the share column is text.
        # Sourced values: VEN keeps its World Bank share, XKX takes UN WUP 2025.
        assert (float(ven["UrbPct_2024"]), ven["UrbGroup_2024"], ven["IncomeGroup"],
                ven["Income_Urb_Group"], ven["CountryName_OG"]) == (
            88.505, "High_urban", "UpperMiddle_income",
            "UpperMiddle_income__High_urban", "Venezuela, RB")
        xkx = out.set_index("CountryCode").loc["XKX"]
        assert (float(xkx["UrbPct_2024"]), xkx["UrbGroup_2024"]) == (50.321, "LowerMid_urban")
        deposited = income_groups.base_dir / "income_urbanization_groups_2024.csv"
        if deposited.exists():
            dep = pd.read_csv(deposited, keep_default_na=False).set_index("CountryCode")
            new = out.set_index("CountryCode")
            assert set(dep.index) == set(new.index)
            others = new.index.drop(["VEN", "XKX"])   # filled values, see above
            pd.testing.assert_frame_equal(new.loc[others], dep.loc[others])

    def test_missing_group_label_reads_nan(self, income_groups):
        """A missing urban group gives 'X__nan', the text of the deposited
        tables, also with the str dtype (where astype(str) keeps NaN)."""
        with _infer_string():
            s = pd.Series(pd.Categorical(["High_urban", None]))
            assert income_groups._group_label(s).tolist() == ["High_urban", "nan"]

    def test_2021_run_is_unchanged_with_the_str_dtype(self, income_groups):
        with _infer_string():
            text = self._grouped_csv(income_groups, 2021)
        deposited = income_groups.base_dir / "income_urbanization_groups_2021.csv"
        if deposited.exists():
            assert text.encode("utf-8") == deposited.read_bytes()

    def test_2021_run_has_no_overrides(self, income_groups):
        text = self._grouped_csv(income_groups, 2021)
        assert "VEN" not in set(pd.read_csv(io.StringIO(text))["CountryCode"])
        deposited = income_groups.base_dir / "income_urbanization_groups_2021.csv"
        if deposited.exists():
            assert text.encode("utf-8") == deposited.read_bytes()

INCOME_GROUPS = REPO / "02_groupings" / "01_income_urbanization_groups.py"

CLIMATE_ZONES = REPO / "02_groupings" / "02_climate_zones.py"

# ─────────────────────────────────────────────────────────────────────────────

GRP = ["income_group", "urban_group"]


@pytest.fixture(scope="module")
def climate_zones_module():
    return _load("climate_zones", CLIMATE_ZONES)


@pytest.fixture(scope="module")
def income_groups_module():
    return _load("income_groups", INCOME_GROUPS)


# ── Grouping sources (01_income_urbanization_groups) ────────────────────────

class TestGroupingSources:

    def test_kosovo_share_comes_from_the_wup_table(self, income_groups_module):
        wup = pd.read_csv(REPO / "data" / "static" / "wup2025_urban_pct_2050.csv").set_index("iso3")
        assert income_groups_module.wup_urban_pct(["XKX"], 2024) == {"XKX": wup.loc["XKX", "urban_pct_2024"]}

    def test_unknown_wup_code_stops(self, income_groups_module):
        with pytest.raises(ValueError, match="QQQ"):
            income_groups_module.wup_urban_pct(["QQQ"], 2024)

    def test_no_unsourced_urban_value_is_typed_in(self, income_groups_module):
        assert not getattr(income_groups_module, "URBAN_PCT_OVERRIDES", {})
        assert income_groups_module.INCOME_OVERRIDES == {2024: {"VEN": "UpperMiddle_income"}}

    def test_2024_table_uses_the_sourced_values(self, income_groups_module):
        if not (income_groups_module.wb_urb_csv.exists() and income_groups_module.wb_oghist_xlsx.exists()):
            pytest.skip("World Bank inputs not available")
        out = income_groups_module.build_tables(2024)["income_urbanization_groups_2024.csv"]
        out = out.set_index("CountryCode")
        wb = pd.read_csv(income_groups_module.wb_urb_csv, skiprows=4).set_index("Country Code")
        assert out.loc["VEN", "UrbPct_2024"] == pytest.approx(float(wb.loc["VEN", "2024"]))
        assert (out.loc["VEN", "IncomeGroup"], str(out.loc["VEN", "UrbGroup_2024"])) == (
            "UpperMiddle_income", "High_urban")
        assert out.loc["XKX", "UrbPct_2024"] == pytest.approx(50.321)
        assert str(out.loc["XKX", "UrbGroup_2024"]) == "LowerMid_urban"


def _polys_core(rows):
    return pd.DataFrame([{"wb_a3": c, "country": n,
                          **{f"area_{z}": a.get(z, 0.0) for z in ZONES}}
                         for c, n, a in rows])


SPAIN = [("ESP", "Ceuta", {"C_Temperate": 20.0}),
         ("ESP", "Spain", {"C_Temperate": 380_000.0, "B_Arid": 118_000.0}),
         ("TUV", "Tuvalu", {})]


def _grouping_2021(path):
    pd.DataFrame({"CountryName": ["Spain", "Tuvalu"], "CountryCode": ["ESP", "TUV"],
                  "UrbPct_2021": [80.8, 64.0], "UrbGroup_2021": ["High_urban", "UpperMid_urban"],
                  "IncomeGroup": ["High_income", "UpperMiddle_income"],
                  "CountryName_OG": ["Spain", "Tuvalu"],
                  "Income_Urb_Group": ["High_income__High_urban",
                                       "UpperMiddle_income__UpperMid_urban"]}
                 ).to_csv(path, index=False)


class TestThreeWay2021:

    def test_vintage_selects_input_and_output(self, climate_zones_module):
        assert climate_zones_module.grouping_csv(2021).name == "income_urbanization_groups_2021.csv"
        assert climate_zones_module.grouping_csv(2024) == climate_zones_module.GROUPING_CSV
        assert climate_zones_module.three_way_name(2021) == "country_groups_2021.csv"
        assert climate_zones_module.three_way_name(2024) == "country_groups.csv"
        with pytest.raises(ValueError, match="2019"):
            climate_zones_module.grouping_csv(2019)

    def test_2021_three_way_has_one_row_per_code(self, climate_zones_module, tmp_path):
        _grouping_2021(tmp_path / "g21.csv")
        kg = climate_zones_module.summarise_zone_areas(_polys_core(SPAIN))
        out = climate_zones_module.cross_tab_3way(kg, tmp_path / "3way_2021.csv",
                                   grouping_csv=tmp_path / "g21.csv")
        assert list(out["wb_a3"]) == ["ESP", "TUV"]
        assert out.set_index("wb_a3").loc["TUV", "urban_group"] == "UpperMid_urban"
        assert (tmp_path / "3way_2021.csv").is_file()

    def test_main_writes_the_2021_file_only(self, climate_zones_module, tmp_path, monkeypatch):
        _grouping_2021(tmp_path / "g21.csv")
        monkeypatch.setattr(climate_zones_module, "OUT_DIR", tmp_path / "out")
        monkeypatch.setattr(climate_zones_module, "GROUPING_CSV_2021", tmp_path / "g21.csv")
        monkeypatch.setattr(climate_zones_module, "make_mainzone_raster", lambda out_tif: None)
        monkeypatch.setattr(climate_zones_module, "dominant_zone_per_adm0",
                            lambda mainzone, out_csv: climate_zones_module.summarise_zone_areas(_polys_core(SPAIN)))
        climate_zones_module.main(vintage=2021)
        assert (tmp_path / "out" / "country_groups_2021.csv").is_file()
        assert not (tmp_path / "out" / "country_groups.csv").exists()

    def test_code_reproduces_the_deposited_2021_groups(self, climate_zones_module, tmp_path):
        kg_csv = climate_zones_module.OUT_DIR / "country_climate_zone.csv"
        dep_csv = climate_zones_module.OUT_DIR / "country_groups_2021.csv"
        if not (kg_csv.is_file() and dep_csv.is_file() and climate_zones_module.grouping_csv(2021).is_file()):
            pytest.skip("deposited grouping files not available")
        kg = pd.read_csv(kg_csv)
        if kg["wb_a3"].duplicated().any():
            pytest.skip("deposited climate table has one row per polygon; 02_climate_zones "
                        "writes one row per code")
        new = climate_zones_module.cross_tab_3way(kg, tmp_path / "3way_2021.csv",
                                   grouping_csv=climate_zones_module.grouping_csv(2021))
        assert not new["wb_a3"].duplicated().any()
        dep = pd.read_csv(dep_csv).drop_duplicates("wb_a3").set_index("wb_a3")
        new = new.set_index("wb_a3")
        assert set(new.index) == set(dep.index)
        pd.testing.assert_frame_equal(new.loc[dep.index, GRP], dep[GRP], check_dtype=False)
