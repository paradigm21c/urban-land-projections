#!/usr/bin/env python3
"""
The Fig 1 / SI 4, 7, 8 trajectory aggregation (02_group_trajectories), the GR
window sensitivity (03_growth_window_sensitivity) and SI 13-15.

- the projected median line uses one fixed family set (the families
  with a 2020 value) at the years all of them report, so it has no
  single-family pre-2020 points and no CHEN/HE/HOU-only 5-year steps
- a failure of the country-set filter stops 02_group_trajectories before it
  writes the Fig 1 inputs, and the main-set
  default must place every main-analysis-set country in a cell
- 03_growth_window_sensitivity remaps WB alternate codes before attaching
  country-table groups and fails on a country without a group
- 03_growth_window_sensitivity records which projection families feed each window variant
- SI 13-15 keep covered zero-projection units and use main-analysis-set
  countries at every ADM level
- the SI 13-15 badge is the share below parity
- the SI 13-15 badge text colour follows the bin colour, so every badge has
  at least 4.5:1 contrast (white text on the light pink '<0.15' bin, which
  zero-projection units reach, would give 1.5:1)
"""

import contextlib
import importlib.util
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgb
from matplotlib.text import Annotation

matplotlib.use("Agg")

REPO = Path(__file__).resolve().parent.parent

GROUP_TRAJ = REPO / "05_country_comparison" / "02_group_trajectories.py"

GROWTH_WINDOW = REPO / "06_country_table" / "03_growth_window_sensitivity.py"

SI13 = REPO / "07_figures" / "si13_15_admin_level_sensitivity.py"

COUNTRY_SETS = "urban_land_projections.country_sets"

STYLE = "urban_land_projections.figstyle._style"

# Projection years per product, as in the one-RCP ADM0 FUTURE table.
FAMILY_YEARS = {
    "CHEN_SSP2_RCP45": range(2020, 2101, 5),
    "GAO_SSP2": range(2010, 2101, 10),
    "HE_SSP2_RCP4.5": range(2020, 2101, 5),
    "HOU_SSP2_RCP4.5": range(2015, 2101, 5),
    "LI_SSP2": range(2020, 2101, 10),
    "ZHANG_SSP2": (2030, 2050, 2070, 2100),
    "HUANG_SSP2": (2050,),
}

FIVE = {"CHEN", "GAO", "HE", "HOU", "LI"}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # register before exec (Python 3.13 dataclass rule)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def group_traj():
    return _load("group_traj_under_test", GROUP_TRAJ)


@pytest.fixture(scope="module")
def growth_window():
    return _load("growth_window_under_test", GROWTH_WINDOW)


@pytest.fixture(scope="module")
def si13():
    return _load("si13_under_test", SI13)


# ── 02_group_trajectories: fixed-family projection line ───────────────────────────────────────

def _fut_agg(groups=(("Low_income", "Low_urban"),)):
    rows = []
    for ig, ug in groups:
        for j, (product, years) in enumerate(FAMILY_YEARS.items()):
            for y in years:
                rows.append({"family": product.split("_")[0], "income_group": ig,
                             "urban_group": ug, "year": y,
                             "u_frac_group": 1.0 + 0.1 * j + 0.01 * (y - 2020)})
    return pd.DataFrame(rows)


GRP = ["income_group", "urban_group"]


class TestFixedFamilyForecast:

    def test_line_keeps_the_2020_families_at_the_years_they_all_report(self, group_traj):
        kept = group_traj._fixed_family_forecast(_fut_agg(), GRP)
        assert sorted(kept["year"].unique()) == list(range(2020, 2101, 10))
        assert set(kept["family"]) == FIVE
        assert (kept.groupby("year")["family"].nunique() == 5).all()

    def test_single_family_and_five_yearly_steps_are_dropped(self, group_traj):
        kept = group_traj._fixed_family_forecast(_fut_agg(), GRP)
        assert not kept["year"].isin([2010, 2015, 2025, 2035, 2045, 2055]).any()

    def test_families_without_a_2020_value_cannot_move_the_line(self, group_traj):
        agg = _fut_agg()
        agg.loc[agg["family"].isin(["HUANG", "ZHANG"]), "u_frac_group"] = 1e6
        kept = group_traj._fixed_family_forecast(agg, GRP)
        assert kept["u_frac_group"].max() < 10

    def test_membership_is_decided_per_group(self, group_traj):
        agg = _fut_agg(groups=(("Low_income", "Low_urban"), ("High_income", "High_urban")))
        gap = (agg["family"] == "LI") & (agg["year"] == 2040) & (agg["income_group"] == "High_income")
        kept = group_traj._fixed_family_forecast(agg[~gap], GRP)
        years = kept.groupby("income_group")["year"].unique()
        assert 2040 in years["Low_income"]
        assert 2040 not in years["High_income"]

    def test_no_family_at_2020_gives_no_line(self, group_traj):
        agg = _fut_agg()
        assert group_traj._fixed_family_forecast(agg[agg["year"] != 2020], GRP).empty


class TestRestrictToCanonical:

    def _grp(self):
        return pd.DataFrame({"wb_a3": ["AAA", "BBB", "CCC"],
                             "income_group": ["Low_income", "High_income", "High_income"],
                             "urban_group": ["Low_urban", np.nan, "Low_urban"]})

    def test_main_set_default_rejects_unplaced_countries_and_names_them(self, group_traj):
        with pytest.raises(ValueError, match="BBB.*DDD"):
            group_traj._restrict_to_canonical(self._grp(), {"AAA", "BBB", "DDD"}, "B",
                                         require_all=True)

    def test_variants_name_unplaced_countries_and_continue(self, group_traj, capsys):
        out = group_traj._restrict_to_canonical(self._grp(), {"AAA", "BBB", "DDD"}, "A",
                                           require_all=False)
        assert set(out["wb_a3"]) == {"AAA", "BBB"}
        assert "['BBB', 'DDD']" in capsys.readouterr().out

    def test_empty_country_set_is_an_error(self, group_traj):
        with pytest.raises(ValueError, match="empty"):
            group_traj._restrict_to_canonical(self._grp(), set(), "B", require_all=False)


# ── 02_group_trajectories end to end on a small synthetic universe ─────────────────────────

COUNTRIES = {"AAA": ("Low_income", "Low_urban"), "BBB": ("High_income", "High_urban"),
             "CCC": ("High_income", "Low_urban")}


def _write_group_traj_inputs(root):
    traj = root / "traj" / "ADM0"
    traj.mkdir(parents=True)
    clim = root / "clim"
    clim.mkdir()
    cur = [{"product": p, "wb_a3": c, "year": y, "land_area_km2": 1000.0,
            "urban_area_km2": 10.0 + (1 + i) * (y - 2000)}
           for c in COUNTRIES for i, p in enumerate(("GHSL", "GISA", "C3S"))
           for y in range(2000, 2022)]
    fut = [{"product": p, "wb_a3": c, "year": y, "land_area_km2": 1000.0,
            "urban_area_km2": 20.0 + j + 0.5 * (y - 2020)}
           for c in COUNTRIES for j, (p, ys) in enumerate(FAMILY_YEARS.items()) for y in ys]
    pd.DataFrame(cur).to_csv(traj / "urban_land_observed.csv", index=False)
    pd.DataFrame(fut).to_csv(traj / "urban_land_projected.csv", index=False)
    grp = pd.DataFrame([{"wb_a3": c, "income_group": ig, "urban_group": ug}
                        for c, (ig, ug) in COUNTRIES.items()])
    grp.to_csv(clim / "country_groups.csv", index=False)
    grp.to_csv(clim / "country_groups_2021.csv", index=False)
    return root / "traj", clim


@pytest.fixture
def group_traj_run(group_traj, tmp_path, monkeypatch):
    traj, clim = _write_group_traj_inputs(tmp_path)
    monkeypatch.setattr(group_traj, "TRAJ_DIR", str(traj))
    monkeypatch.setattr(group_traj, "CLIMATE_DIR", str(clim))
    monkeypatch.setattr(group_traj, "OUT_DIR", str(tmp_path / "out"))
    return group_traj, tmp_path / "out"


def _country_set(codes):
    return lambda option="A", out_dir=None: set(codes)


class TestGroupTrajMain:

    def test_outputs_carry_the_fixed_family_line(self, group_traj_run, monkeypatch):
        mod, out = group_traj_run
        monkeypatch.setattr(f"{COUNTRY_SETS}.load_canonical_countries", _country_set({"AAA", "BBB"}))
        mod.main()
        traj = pd.read_csv(out / "group_trajectories.csv")
        fut = traj[traj["source"] == "FUTURE"]
        assert sorted(fut["year"].unique()) == list(range(2020, 2101, 10))
        assert (fut["n_members"] == 5).all()
        # AAA alone in its cell: 2050 values of the five families are 3.5..3.9 %;
        # ZHANG (4.0) and HUANG (4.1) would pull a seven-family median to 3.8.
        aaa = fut[(fut["income_group"] == "Low_income") & (fut["year"] == 2050)]
        assert aaa["median"].iloc[0] == pytest.approx(3.7)
        cont = pd.read_csv(out / "group_trajectories_continuous.csv")
        assert (cont.loc[cont["source"] == "FUTURE", "n_members"] == 2).all()

    def test_2020_forecast_anchor_and_universe(self, group_traj_run, monkeypatch):
        mod, out = group_traj_run
        monkeypatch.setattr(f"{COUNTRY_SETS}.load_canonical_countries", _country_set({"AAA", "BBB"}))
        mod.main()
        diag = pd.read_csv(out / "group_summary.csv")
        assert diag["n_countries"].sum() == 2          # CCC is outside the set
        aaa = diag[(diag["income_group"] == "Low_income") & (diag["urban_group"] == "Low_urban")]
        assert aaa["forecast_2020_pct"].iloc[0] == pytest.approx(2.2)
        assert aaa["fct_overlap_trend_pp_yr"].isna().all()  # line starts in 2020

    def test_a_failing_country_set_stops_the_run_before_any_output(self, group_traj_run, monkeypatch):
        mod, out = group_traj_run

        def broken(option="A", out_dir=None):
            raise FileNotFoundError("adm0_projection_vs_observation.csv")

        monkeypatch.setattr(f"{COUNTRY_SETS}.load_canonical_countries", broken)
        with pytest.raises(FileNotFoundError):
            mod.main()
        assert not list(out.glob("*.csv"))

    def test_main_set_default_with_an_ungrouped_set_b_country_stops(self, group_traj_run, monkeypatch):
        mod, out = group_traj_run
        monkeypatch.setattr(f"{COUNTRY_SETS}.load_canonical_countries",
                            _country_set({"AAA", "BBB", "DDD"}))
        with pytest.raises(ValueError, match="DDD"):
            mod.main()
        assert not list(out.glob("*.csv"))

    def test_grouping_2021_variant_names_left_out_countries(self, group_traj_run, monkeypatch, capsys):
        mod, out = group_traj_run
        monkeypatch.setattr(f"{COUNTRY_SETS}.load_canonical_countries",
                            _country_set({"AAA", "BBB", "DDD"}))
        mod.main(grouping_vintage=2021)
        assert "['DDD']" in capsys.readouterr().out
        assert (out / "group_trajectories_grouping2021.csv").is_file()


# ── 03_growth_window_sensitivity: families per window variant and remapped groups ──────────────────

def _future_long(codes):
    return pd.DataFrame([{"product": p, "wb_a3": c, "year": y,
                          "u_mean_area": 0.01 + 0.001 * j + 0.0002 * (y - 2020)}
                         for c in codes for j, (p, ys) in enumerate(FAMILY_YEARS.items())
                         for y in ys])


class TestGrWindowFamilies:

    def test_short_window_uses_the_five_families_with_a_2020_value(self, growth_window):
        """A projection has no year-to-year observation noise, so its two-point
        change is the projected slope: GAO and LI (10-yearly) enter 2020-2030."""
        fam = growth_window._families_per_country(_future_long(["AAA"]), "year", "u_mean_area",
                                          growth_window.FUT_WIN_SHORT)
        assert fam["AAA"] == "CHEN;GAO;HE;HOU;LI"

    def test_a_forecast_slope_needs_the_window_start_year(self, growth_window):
        assert growth_window._forecast_slope([2020, 2030], [0.1, 0.2], 2020) == pytest.approx(0.01)
        assert np.isnan(growth_window._forecast_slope([2030, 2050], [0.1, 0.3], 2020))   # ZHANG-like
        assert np.isnan(growth_window._forecast_slope([2050], [0.3], 2020))              # HUANG-like
        fut = _future_long(["AAA"])
        long_ = growth_window._families_per_country(fut, "year", "u_mean_area", growth_window.FUT_WIN_CANONICAL)
        assert "ZHANG" not in long_["AAA"] and "HUANG" not in long_["AAA"]

    def test_long_window_and_endpoints_use_five_families(self, growth_window):
        fut = _future_long(["AAA"])
        long_ = growth_window._families_per_country(fut, "year", "u_mean_area", growth_window.FUT_WIN_CANONICAL)
        ends = growth_window._families_per_country(fut, "year", "u_mean_area", growth_window.FUT_WIN_CANONICAL,
                                           min_points=2, years=(2020, 2050))
        assert long_["AAA"] == ends["AAA"] == "CHEN;GAO;HE;HOU;LI"

    def test_two_observed_points_give_no_theil_sen_slope(self, growth_window):
        assert np.isnan(growth_window._ts_slope([2020, 2030], [0.1, 0.2]))
        assert growth_window._ts_slope([2020, 2025, 2030], [0.1, 0.2, 0.3]) == pytest.approx(0.02)


def _master(codes):
    return pd.DataFrame({"wb_a3": codes,
                         "income_group": "High_income", "climate_zone": "D_Cold",
                         "urban_group": "High_urban", "is_africa": False})


class TestAttachGroupings:

    def test_wb_alternate_codes_get_their_master_groups(self, growth_window):
        df = pd.DataFrame({"GR1_canonical": [0.4, 0.5, 0.6, 0.7, 0.8]},
                          index=pd.Index(["ADO", "DRC", "ROM", "TMP", "USA"], name="wb_a3"))
        out = growth_window._attach_groupings(df, _master(["AND", "COD", "ROU", "TLS", "USA"]))
        assert list(out.index) == ["AND", "COD", "ROU", "TLS", "USA"]
        assert out[growth_window.GROUP_COLS].notna().all().all()
        assert list(out["GR1_canonical"]) == [0.4, 0.5, 0.6, 0.7, 0.8]

    def test_a_country_without_a_group_is_an_error(self, growth_window):
        df = pd.DataFrame({"GR1_canonical": [0.4, 0.5]},
                          index=pd.Index(["DRC", "USA"], name="wb_a3"))
        with pytest.raises(ValueError, match="COD"):
            growth_window._attach_groupings(df, _master(["USA"]))


def test_growth_window_main_writes_remapped_grouped_rows_with_family_columns(growth_window, tmp_path, monkeypatch):
    codes = ["ADO", "DRC", "ROM", "TMP", "AAA", "BBB"]
    cur = pd.DataFrame([{"product": p, "wb_a3": c, "year": y,
                         "u_mean_area": 0.01 + 0.0005 * (1 + i + k) * (y - 1990)}
                        for k, c in enumerate(codes) for i, p in enumerate(("GHSL", "GISA", "C3S"))
                        for y in range(1990, 2021)])
    paths = {"CUR_CSV": tmp_path / "cur.csv", "FUT_CSV": tmp_path / "fut.csv",
             "COUNTRY_TABLE_CSV": tmp_path / "master.csv", "OUT_CSV": tmp_path / "out.csv"}
    cur.to_csv(paths["CUR_CSV"], index=False)
    _future_long(codes).to_csv(paths["FUT_CSV"], index=False)
    _master(["AND", "COD", "ROU", "TLS", "AAA", "BBB"]).to_csv(paths["COUNTRY_TABLE_CSV"], index=False)
    for name, path in paths.items():
        monkeypatch.setattr(growth_window, name, path)
    monkeypatch.setattr(growth_window, "load_paper_countries", lambda out_dir=None: set(codes))
    growth_window.main()
    out = pd.read_csv(paths["OUT_CSV"], index_col="wb_a3")
    assert set(out.index) == {"AND", "COD", "ROU", "TLS", "AAA", "BBB"}
    assert out[growth_window.GROUP_COLS].notna().all().all()
    assert set(out["families_fut_short"]) == {"CHEN;GAO;HE;HOU;LI"}
    assert set(out["families_fut_long"]) == {"CHEN;GAO;HE;HOU;LI"}
    assert set(out["families_fut_endpoint"]) == {"CHEN;GAO;HE;HOU;LI"}
    assert out["GR2_short"].notna().all()


# ── SI 13-15: universe, zero-projection units and badge ──────────────────────

class TestScaleDegradationData:

    def _grp(self, si13, tmp_path):
        path = tmp_path / "grouping.csv"
        pd.DataFrame({"wb_a3": ["COD", "AAA", "AAA", "HKG"],
                      "income_group": ["Low_income", "High_income", "High_income", "High_income"],
                      "urban_group": ["Low_urban", "High_urban", "High_urban", "High_urban"],
                      "kg_dominant_zone": ["A_Tropical", "C_Temperate", np.nan, "A_Tropical"],
                      }).to_csv(path, index=False)
        return si13._load_grouping(str(path))

    def test_grouping_has_one_row_per_code_and_keeps_the_first(self, si13, tmp_path):
        grp = self._grp(si13, tmp_path)
        assert grp["wb_a3"].is_unique
        assert grp.set_index("wb_a3").loc["AAA", "kg_dominant_zone"] == "C_Temperate"

    def test_adm0_uses_remapped_main_set_codes_and_keeps_zero_forecasts(self, si13, tmp_path):
        anchor = pd.DataFrame({"wb_a3": ["DRC", "AAA", "HKG", "BBB"],
                               "fcast_baseline": [0.0, 0.5, 0.4, np.nan],
                               "u_norm": [0.0, 0.8, 0.9, np.nan]})
        out = si13._prepare_level(anchor, "ADM0", self._grp(si13, tmp_path), {"COD", "AAA", "BBB"})
        assert sorted(out["_a3"]) == ["AAA", "COD"]
        assert out.set_index("_a3").loc["COD", "income_group"] == "Low_income"
        assert out.set_index("_a3").loc["COD", "u_norm"] == 0.0

    def test_adm2_keeps_covered_zero_forecast_units_of_main_set_countries(self, si13, tmp_path):
        anchor = pd.DataFrame({"unit_id": ["COD001001", "AAA002003", "HKG001001", "AAA009009"],
                               "fcast_baseline": [0.0, 0.3, 0.2, np.nan],
                               "u_norm": [0.0, 0.6, 0.7, np.nan]})
        out = si13._prepare_level(anchor, "ADM2", self._grp(si13, tmp_path), {"COD", "AAA"})
        assert sorted(out["unit_id"]) == ["AAA002003", "COD001001"]
        assert out["income_group"].notna().all()

    def test_share_below_parity(self, si13):
        assert si13._share_below_parity(pd.Series([0.2, 0.99, 1.0, 1.4])) == pytest.approx(50.0)
        assert np.isnan(si13._share_below_parity(pd.Series([], dtype=float)))


def _level_frame(u_norm):
    rows = []
    for ig, ug, kg in zip(["Low_income", "LowerMiddle_income", "UpperMiddle_income", "High_income"],
                          ["Low_urban", "LowerMid_urban", "UpperMid_urban", "High_urban"],
                          ["A_Tropical", "B_Arid", "C_Temperate", "D_Cold"]):
        rows += [{"income_group": ig, "urban_group": ug, "kg_dominant_zone": kg, "u_norm": v}
                 for v in u_norm]
    return pd.DataFrame(rows)


def test_si13_badge_is_the_share_below_parity(si13, monkeypatch):
    saved = []
    monkeypatch.setattr(f"{STYLE}.save_fig", lambda fig, name, **kw: saved.append(fig))
    frame = _level_frame(np.linspace(0.1, 1.2, 10))          # 8 of 10 below 1
    si13.build_figure({lvl: frame for lvl in si13.ADM_LEVELS}, si13.DIMENSIONS["income"])
    texts = [t.get_text() for ax in saved[0].axes for t in ax.texts]
    plt.close(saved[0])
    assert texts.count("80% <1×") == 12
    assert not [t for t in texts if t.endswith("% D")]


def test_si13_main_requires_every_main_set_country_at_adm0(si13, tmp_path, monkeypatch):
    clim = tmp_path / "02_groupings"
    clim.mkdir()
    pd.DataFrame({"wb_a3": ["COD", "AAA"], "income_group": ["Low_income", "High_income"],
                  "urban_group": ["Low_urban", "High_urban"],
                  "kg_dominant_zone": ["A_Tropical", "D_Cold"]}).to_csv(
        clim / "country_groups.csv", index=False)
    comparison_dir = tmp_path / "05_country_comparison"
    comparison_dir.mkdir()
    pd.DataFrame({"wb_a3": ["DRC", "AAA"], "fcast_baseline": [0.2, 0.0],
                  "u_norm": [0.5, 0.0]}).to_csv(comparison_dir / "adm0_projection_vs_observation.csv", index=False)
    for level in ("adm1", "adm2"):
        pd.DataFrame({"unit_id": ["COD001", "AAA001"], "fcast_baseline": [0.0, 0.1],
                      "u_norm": [0.0, 0.4]}).to_csv(comparison_dir / f"{level}_projection_vs_observation.csv", index=False)
    frames_seen = []
    monkeypatch.setattr(si13, "_OUT", str(tmp_path))
    monkeypatch.setattr(si13, "COMPARISON_DIR", str(comparison_dir))
    monkeypatch.setattr(si13, "build_figure", lambda frames, cfg: frames_seen.append(frames))
    monkeypatch.setattr(si13, "load_canonical_countries", _country_set({"DRC", "AAA"}))
    si13.main()
    assert sorted(frames_seen[0]["ADM0"]["_a3"]) == ["AAA", "COD"]
    assert sorted(frames_seen[0]["ADM2"]["unit_id"]) == ["AAA001", "COD001"]
    monkeypatch.setattr(si13, "load_canonical_countries", _country_set({"DRC", "AAA", "ZZZ"}))
    with pytest.raises(ValueError, match="ZZZ"):
        si13.main()


# ── SI 13-15: badge text contrast on the median-bin colour ──────────────────

MIN_TEXT_CONTRAST = 4.5                      # figure rule: text above 4.5:1

BIN_PICKS = [0.95, 0.75, 0.50, 0.25, 0.05]   # batlow positions of the 5 bins


def _luminance(color):
    """WCAG 2 relative luminance of a matplotlib colour."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
           for c in to_rgb(color)]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast(fg, bg):
    hi, lo = sorted((_luminance(fg), _luminance(bg)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def _badge_color(si13, bi):
    return "white" if si13._is_dark(bi) else si13.NAT_BLACK


class TestBadgeTextContrast:

    def test_every_bin_gets_readable_text(self, si13):
        for bi, bg in enumerate(si13._UNORM_COLORS):
            assert _contrast(_badge_color(si13, bi), bg) >= MIN_TEXT_CONTRAST, bi

    def test_batlow_black_on_pink_salmon_olive_white_on_teal_navy(self, si13, monkeypatch):
        pytest.importorskip("cmcrameri")
        batlow = plt.get_cmap("cmc.batlow")
        monkeypatch.setattr(si13, "_UNORM_COLORS", [batlow(p) for p in BIN_PICKS])
        assert [si13._is_dark(bi) for bi in range(5)] == [False, False, False, True, True]
        assert not si13._is_dark(-1)            # no-data panel is light grey

    def test_rule_follows_the_colours_not_the_bin_number(self, si13, monkeypatch):
        flipped = list(reversed(si13._UNORM_COLORS))
        monkeypatch.setattr(si13, "_UNORM_COLORS", flipped)
        for bi, bg in enumerate(flipped):
            assert _contrast(_badge_color(si13, bi), bg) >= MIN_TEXT_CONTRAST, bi


def test_si13_badges_are_readable_in_every_median_bin(si13, monkeypatch):
    saved = []
    monkeypatch.setattr(f"{STYLE}.save_fig", lambda fig, name, **kw: saved.append(fig))
    # Panel medians 0.05 / 0.20 / 0.30 / 0.45 / 0.80 fall in all five colour bins.
    medians = {"ADM0": [0.05, 0.20, 0.30, 0.45], "ADM1": [0.80, 0.05, 0.20, 0.30],
               "ADM2": [0.45, 0.80, 0.05, 0.20]}
    order = si13.DIMENSIONS["income"]["col_order"]
    spread = np.linspace(-0.01, 0.01, 5)
    frames = {level: pd.DataFrame([{"income_group": g, "u_norm": m + d}
                                   for g, m in zip(order, meds) for d in spread])
              for level, meds in medians.items()}
    si13.build_figure(frames, si13.DIMENSIONS["income"])
    fig = saved[0]
    backgrounds, checked = set(), 0
    for ax in fig.axes:
        bg = ax.get_facecolor()
        backgrounds.add(tuple(np.round(bg, 6)))
        for t in ax.texts:
            if isinstance(t, Annotation):     # row/column headers sit outside the panel
                continue
            assert _contrast(t.get_color(), bg) >= MIN_TEXT_CONTRAST, (t.get_text(), bg)
            checked += 1
    plt.close(fig)
    assert len(backgrounds) == 5
    assert checked == 12 * 4    # letter, median, '% <1×' and n in each of the 12 panels


# ── 03_growth_window_sensitivity: verdict under pandas Copy-on-Write (the pandas 3 default) ──

def _copy_on_write():
    """pandas 3 always copies on write; pandas 2 needs the option switched on."""
    if int(pd.__version__.split(".")[0]) >= 3:
        return contextlib.nullcontext()
    return pd.option_context("mode.copy_on_write", True)


class TestMinOffDiagonal:
    RHO = [[1.0, 0.8, np.nan], [0.8, 1.0, 0.6], [np.nan, 0.6, 1.0]]

    def test_smallest_off_diagonal_value_skipping_nan(self, growth_window):
        rho = pd.DataFrame(self.RHO, index=list("abc"), columns=list("abc"))
        assert growth_window.min_off_diagonal(rho) == pytest.approx(0.6)

    def test_runs_under_copy_on_write_and_leaves_input_unchanged(self, growth_window):
        with _copy_on_write():
            rho = pd.DataFrame(self.RHO, index=list("abc"), columns=list("abc"))
            before = rho.copy()
            assert growth_window.min_off_diagonal(rho) == pytest.approx(0.6)
            pd.testing.assert_frame_equal(rho, before)
