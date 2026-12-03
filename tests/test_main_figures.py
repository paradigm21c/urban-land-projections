#!/usr/bin/env python3
"""
Main and SI figures: country universe, classes, baselines and layout.

- SI 1, SI 9 and SI 11 run on the main analysis set (N = 177) whatever
  PAPER_SCOPE says, and their logs name it. The SI wrappers set
  PAPER_SCOPE=si, under which the scope-aware load_paper_countries() returns
  the full coverage set A (N = 196).
- SI 10 panel b uses the Fig 4 capture classes (2020: u_norm < 0.5;
  2050: capture ratio < 0.5) and the Fig 4 urban population.
- Fig 3 b and d leave out countries whose growth-rate ratio is
  undefined (observed slope 0) instead of plotting and counting them at 0.
- SI 5 panel b shows every country: values below the 0.5 % sweep
  minimum sit in the lowest bin, whose edge is labelled "≤0.5%".
- The Fig 1 and SI 7 baseline band spans pipeline_config.BASELINE_YEARS.
- SI 17 prints the group-median range it computes, not a literal.
- SI 13-15 key ADM1/ADM2 units on the 01_projection_vs_observation wb_a3
  column and fall back to the unit_id prefix, with a warning, only when the
  column is absent.

The figure scripts are imported, never run against the deposited outputs:
helpers are called on synthetic tables, renders go to a temporary directory
with savefig disabled, and the checks on the deposited run only read.
"""

import importlib
import importlib.util
import re
import sys
from pathlib import Path

import matplotlib
import matplotlib.axes
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

matplotlib.use("Agg")

REPO = Path(__file__).resolve().parent.parent

FIGS = REPO / "07_figures"

sys.path.insert(0, str(REPO / "src"))      # urban_land_projections package

COUNTRY_SETS = "urban_land_projections.country_sets"

CONFIG = "urban_land_projections.pipeline_config"

PATHS = "urban_land_projections.paths"

TRAJ_NAME = "urban_land_{}.csv"

# Stub universes: set A has CCC, the main analysis set (B) does not.
SET_A = {"AAA", "BBB", "CCC", "DRC"}

SET_B = {"AAA", "BBB", "DRC"}

OBS_PRODUCTS = ("GHSL", "GISA", "GLCFCS")   # canonical, not in EXCLUDE_CURRENT

SSPS = ("SSP1", "SSP2", "SSP3", "SSP4", "SSP5")


def _load(stem):
    """Fresh import of a figure script by path, without running main()."""
    name = f"_fig_{stem}"
    spec = importlib.util.spec_from_file_location(name, FIGS / f"{stem}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # register before exec (Python 3.13 dataclass rule)
    spec.loader.exec_module(mod)
    return mod


def _cfg():
    return importlib.import_module(CONFIG)


@pytest.fixture
def two_sets(monkeypatch):
    """Stub the country-set loaders and run under PAPER_SCOPE=si.

    The stubbed load_paper_countries() stays scope-aware, like the real one:
    under PAPER_SCOPE=si it returns set A.
    """
    monkeypatch.syspath_prepend(str(FIGS))
    cs = importlib.import_module(COUNTRY_SETS)
    sets = {"A": SET_A, "B": SET_B, "C": SET_A, "D": SET_B}
    monkeypatch.setattr(cs, "load_canonical_countries",
                        lambda option="A", out_dir=None: set(sets[option.upper()]))
    monkeypatch.setattr(cs, "load_paper_countries",
                        lambda out_dir=None: set(sets[cs.paper_option()]))
    monkeypatch.setenv("PAPER_SCOPE", "si")
    return sets


@pytest.fixture
def no_savefig(monkeypatch):
    """Renders build the whole figure but write nothing."""
    monkeypatch.setattr(matplotlib.figure.Figure, "savefig",
                        lambda self, *a, **k: None)


@pytest.fixture
def axvspans(monkeypatch):
    """Record the (xmin, xmax) of every axvspan drawn."""
    spans = []
    orig = matplotlib.axes.Axes.axvspan

    def rec(self, xmin, xmax, *a, **k):
        spans.append((xmin, xmax))
        return orig(self, xmin, xmax, *a, **k)
    monkeypatch.setattr(matplotlib.axes.Axes, "axvspan", rec)
    return spans


def _write_trajectories(adm0_dir, codes):
    """CURRENT: three canonical products, 2000-2021. FUTURE: GAO (continuous)
    and CHEN (binary), one product per SSP, 2020-2050."""
    adm0_dir.mkdir(parents=True, exist_ok=True)
    cur = [{"product": p, "wb_a3": c, "year": y,
            "u_mean_area": 0.02 + 0.01 * i + 0.001 * k + 0.0005 * (y - 2000)}
           for i, c in enumerate(sorted(codes))
           for k, p in enumerate(OBS_PRODUCTS) for y in range(2000, 2022)]
    fut = [{"product": f"{fam}_{ssp}", "wb_a3": c, "year": y,
            "u_mean_area": 0.02 + 0.002 * j + 0.0002 * (y - 2020)}
           for c in sorted(codes) for fam in ("GAO", "CHEN")
           for j, ssp in enumerate(SSPS) for y in (2020, 2030, 2040, 2050)]
    pd.DataFrame(cur).to_csv(adm0_dir / TRAJ_NAME.format("observed"), index=False)
    pd.DataFrame(fut).to_csv(adm0_dir / TRAJ_NAME.format("projected"), index=False)


def _anchor_rows(codes):
    return pd.DataFrame({"wb_a3": sorted(codes),
                         "obs_baseline": 0.10, "fcast_baseline": 0.06,
                         "u_norm": 0.6, "bias_pct": -40.0,
                         "slope_obs": 0.001, "slope_fut": 0.0005, "GR": 0.5})


def _canon_ready(*rel_paths):
    """True when the deposited run outputs needed by a read-only check exist."""
    out = Path(_cfg().OUT_ROOT)
    return all((out / p).exists() for p in rel_paths)


CANON_ANCHOR = "05_country_comparison/adm0_projection_vs_observation.csv"

CANON_TRAJ = "03_country_series/ADM0/" + TRAJ_NAME.format("observed")

CANON_MASTER = "06_country_table/country_table.csv"


# ── SI 9 / SI 11 / SI 1 run on the main analysis set ─────────────────────────

class TestMainSetUniverse:

    @pytest.mark.parametrize("continuous_only", [False, True])
    def test_fig02_table_is_main_set_under_si_scope(self, two_sets, tmp_path,
                                                   monkeypatch, capsys,
                                                   continuous_only):
        fig02 = _load("fig02_ssp_range_position")
        _write_trajectories(tmp_path / "03_country_series" / "ADM0", SET_A)
        master = tmp_path / "06_country_table"
        master.mkdir(parents=True)
        pd.DataFrame({"wb_a3": ["AAA", "BBB", "CCC", "COD"],
                      "income_group": "Low_income", "urban_group": "Low_urban",
                      "climate_zone": "A_Tropical"}).to_csv(
            master / "country_table.csv", index=False)
        wpp = tmp_path / "wpp.csv"
        pd.DataFrame({"iso3": ["AAA", "BBB", "CCC", "COD"],
                      "pop_2020": 1e6, "pop_2050": 2e6}).to_csv(wpp, index=False)
        monkeypatch.setattr(fig02, "_OUT", str(tmp_path))
        monkeypatch.setattr(fig02, "aux_path", lambda *parts: wpp)

        merged, canonical, cs_label = fig02._build_table(
            continuous_only=continuous_only)

        assert set(merged["wb_a3"]) == SET_B == canonical
        assert cs_label == "main set"
        assert "[main set, N=3] CURRENT countries: 4 -> 3" in capsys.readouterr().out

    def test_fig02_universe_is_main_set(self, two_sets):
        fig02 = _load("fig02_ssp_range_position")
        assert fig02._country_universe() == (SET_B, "main set")

    def test_fig03_continuous_anchor_is_main_set_under_si_scope(self, two_sets,
                                                               tmp_path,
                                                               monkeypatch,
                                                               capsys):
        fig03 = _load("fig03_bias_by_income_climate")
        d = tmp_path / "05_country_comparison"
        d.mkdir()
        _anchor_rows(SET_A).to_csv(d / "adm0_projection_vs_observation_continuous.csv",
                                   index=False)
        monkeypatch.setattr(fig03, "VARIANT", "continuous")

        anchor = fig03._variant_anchor(str(tmp_path))

        assert set(anchor["wb_a3"]) == SET_B
        assert "main set, N=3" in capsys.readouterr().out

    def test_fig03_recomputed_anchor_is_main_set_under_si_scope(self, two_sets,
                                                               tmp_path):
        fig03 = _load("fig03_bias_by_income_climate")
        _write_trajectories(tmp_path / "03_country_series" / "ADM0", SET_A)
        anchor = fig03._compute_anchor_ssp(str(tmp_path), ssp_label="SSP2")
        assert set(anchor["wb_a3"]) == SET_B

    def test_fig03_precomputed_anchor_is_main_set_under_si_scope(self, two_sets,
                                                                tmp_path):
        fig03 = _load("fig03_bias_by_income_climate")
        d = tmp_path / "05_country_comparison"
        d.mkdir()
        _anchor_rows(SET_A).to_csv(d / "adm0_projection_vs_observation.csv", index=False)
        assert set(fig03._load_adm_projection_vs_observation(str(tmp_path))["wb_a3"]) == SET_B

    def test_fig03_main_stops_when_the_ssp2_recompute_fails(self, two_sets, tmp_path,
                                                           monkeypatch):
        """Fig. 3 shows SSP2; without SSP2 trajectories it must stop, not draw the
        SSP-median table under the SSP2 caption."""
        fig03 = _load("fig03_bias_by_income_climate")
        d = tmp_path / "05_country_comparison"
        d.mkdir()
        _anchor_rows(SET_A).to_csv(d / "adm0_projection_vs_observation.csv", index=False)
        monkeypatch.setattr(fig03, "VARIANT", "main")
        with pytest.raises(RuntimeError, match="SSP2"):
            fig03._variant_anchor(str(tmp_path))

    def test_fig04_anchor_is_main_set_under_si_scope(self, two_sets, tmp_path,
                                                    monkeypatch, capsys):
        fig04 = _load("fig04_capture_class_population")
        _anchor_rows(SET_A).to_csv(tmp_path / "adm0_projection_vs_observation_continuous.csv",
                                   index=False)
        monkeypatch.setattr(fig04, "COMPARISON_DIR", str(tmp_path))

        anchor = fig04._main_set_anchor("adm0_projection_vs_observation_continuous.csv")

        assert set(anchor["wb_a3"]) == SET_B
        assert "[main set] Anchor rows: 3 of the 3 main-set countries" \
            in capsys.readouterr().out

    # Deposited run (read-only): the continuous-only SI variants use N = 177.
    def test_canon_si09_table_is_main_set(self, monkeypatch):
        if not _canon_ready(CANON_ANCHOR, CANON_TRAJ, CANON_MASTER):
            pytest.skip("deposited ADM0 outputs not available")
        monkeypatch.syspath_prepend(str(FIGS))
        monkeypatch.setenv("PAPER_SCOPE", "si")
        main_set = importlib.import_module(COUNTRY_SETS).load_canonical_countries("B")
        fig02 = _load("fig02_ssp_range_position")
        merged, canonical, cs_label = fig02._build_table(continuous_only=True)
        assert set(merged["wb_a3"]) == set(main_set) == canonical
        assert len(merged) == 177 and cs_label == "main set"

    def test_canon_si11_and_si01_anchor_is_main_set(self, monkeypatch):
        if not _canon_ready(CANON_ANCHOR):
            pytest.skip("deposited projection-vs-observation table not available")
        monkeypatch.syspath_prepend(str(FIGS))
        monkeypatch.setenv("PAPER_SCOPE", "si")
        main_set = set(importlib.import_module(COUNTRY_SETS)
                      .load_canonical_countries("B"))
        fig03 = _load("fig03_bias_by_income_climate")
        monkeypatch.setattr(fig03, "VARIANT", "continuous")
        si11 = fig03._variant_anchor(str(_cfg().OUT_ROOT))
        si01 = _load("fig04_capture_class_population")._main_set_anchor(
            "adm0_projection_vs_observation_continuous.csv")
        cont = pd.read_csv(Path(_cfg().OUT_ROOT) / "05_country_comparison"
                           / "adm0_projection_vs_observation_continuous.csv")
        covered = set(cont.loc[cont["fcast_baseline"] > 0, "wb_a3"])
        assert set(si11["wb_a3"]) == main_set & covered
        assert set(si01["wb_a3"]) == main_set & set(cont["wb_a3"])


# ── SI 10 panel b = Fig 4 capture classes ────────────────────────────────────

class TestSI10SevereClass:

    @staticmethod
    def _tables():
        # OVR is over-projected (u_norm 1.6, cap50 1.45): never severe, although
        # |bias| > 50 %. S50: u_norm 0.6 but cap50 0.40, severe in 2050 only.
        # SEV: u_norm 0.3, cap50 0.34, severe in both years. UNG is as severe
        # as SEV and has a population but no income group: Fig 4 leaves it
        # out, so SI 10 must too.
        codes = ["OVR", "S50", "SEV", "UNG"]
        anchor = pd.DataFrame({
            "wb_a3": codes, "obs_baseline": [0.10, 0.10, 0.10, 0.10],
            "fcast_baseline": [0.16, 0.06, 0.03, 0.03],
            "u_norm": [1.6, 0.6, 0.3, 0.3],
            "slope_obs": [0.001, 0.01, 0.001, 0.001],
            "slope_fut": [0.001, 0.104 / 30, 0.0005, 0.0005]})
        grouping = pd.DataFrame({"wb_a3": codes[:3], "CountryName": codes[:3],
                                 "income_group": "Low_income",
                                 "urban_group": "Low_urban"})
        wpp = pd.DataFrame({"iso3": codes, "pop_2020": [1e8, 2e8, 4e8, 8e8],
                            "pop_2050": [1.5e8, 3e8, 5e8, 9e8]})
        urb = pd.DataFrame({"CountryCode": codes, "UrbPct_2024": 50.0})
        return anchor, grouping, wpp, urb

    def test_severe_population_uses_the_fig4_classes(self, monkeypatch):
        monkeypatch.syspath_prepend(str(FIGS))
        cs = importlib.import_module(COUNTRY_SETS)
        monkeypatch.setattr(cs, "load_canonical_countries",
                            lambda option="A", out_dir=None: {"OVR", "S50", "SEV", "UNG"})
        si10 = _load("si10_sensitivity_country_set")
        anchor, grouping, wpp, urb = self._tables()

        s = si10._compute_option_stats(anchor, grouping, wpp, urb, "A")

        # SEV only in 2020, S50 + SEV in 2050; never OVR, never the ungrouped UNG
        assert s["severe_2020_B"] == pytest.approx(4e8 * 0.5 / 1e9)
        assert s["severe_2050_B"] == pytest.approx((3e8 + 5e8) * 0.5 / 1e9)
        assert s["n"] == 4 and s["income_counts"]["Low_income"] == 3

    def test_canon_display_a_matches_fig4(self, monkeypatch):
        if not _canon_ready(CANON_ANCHOR, "02_groupings/country_groups.csv"):
            pytest.skip("deposited projection-vs-observation table not available")
        monkeypatch.syspath_prepend(str(FIGS))
        monkeypatch.setenv("PAPER_SCOPE", "ed")
        fig04 = _load("fig04_capture_class_population")
        df = fig04._stakes_frame(fig04._main_set_anchor("adm0_projection_vs_observation.csv"),
                                 *fig04._stakes_inputs())
        si10 = _load("si10_sensitivity_country_set")
        anchor, grouping, wpp, urb, pop_ghs = si10._load_base_tables()
        s = si10._compute_option_stats(anchor, grouping, wpp, urb, "A",
                                       pop_ghs=pop_ghs)
        assert s["n"] == len(df) == 177
        assert s["severe_2020_B"] == pytest.approx(
            df.loc[df.sev_2020 == "severe", "urban_pop_2020"].sum() / 1e9)
        assert s["severe_2050_B"] == pytest.approx(
            df.loc[df.sev_2050 == "severe", "urban_pop_2050"].sum() / 1e9)


# ── Fig 3 b/d drop undefined growth-rate ratios ──────────────────────────────

def _has_text(ax, x, y, text):
    """True when `ax` carries `text` at data position (x, y)."""
    return any(t.get_text() == text
               and np.allclose(t.get_position(), (x, y), atol=1e-9)
               for t in ax.texts)


class TestFig3UndefinedGR:

    @staticmethod
    def _grouping_dir(tmp_path, rows):
        """WB income/urban CSV and the 3-way climate grouping for `rows`
        = [(code, income, climate), ...]."""
        grp_dir = tmp_path / "grouping"
        grp_dir.mkdir()
        pd.DataFrame({"CountryCode": [r[0] for r in rows],
                      "IncomeGroup": [r[1] for r in rows],
                      "UrbPct_2024": 50.0}).to_csv(
            grp_dir / "income_urbanization_groups_2024.csv", index=False)
        clim = tmp_path / "02_groupings"
        clim.mkdir()
        pd.DataFrame({"wb_a3": [r[0] for r in rows],
                      "income_group": [r[1] for r in rows],
                      "kg_dominant_zone": [r[2] for r in rows]}).to_csv(
            clim / "country_groups.csv", index=False)
        return grp_dir

    def test_panel_b_excludes_undefined_gr_from_median_and_n(self, tmp_path,
                                                             monkeypatch,
                                                             capsys):
        fig03 = _load("fig03_bias_by_income_climate")
        rows = [("L1", "Low_income", "A_Tropical"), ("L2", "Low_income", "A_Tropical"),
                ("L3", "Low_income", "A_Tropical"),
                ("M1", "LowerMiddle_income", "B_Arid"),
                ("U1", "UpperMiddle_income", "B_Arid"),
                ("H1", "High_income", "C_Temperate"), ("H2", "High_income", "C_Temperate")]
        monkeypatch.setattr(fig03, "GROUPING_DIR", str(self._grouping_dir(tmp_path, rows)))
        anchor = pd.DataFrame({"wb_a3": [r[0] for r in rows],
                               "GR": [0.2, 0.4, np.nan, 0.5, 0.7, 0.9, 1.1]})
        fig, ax = plt.subplots()
        # No country labels: the label rule needs bias_pct.
        fig03._panel_b(ax, str(tmp_path), anchor_df_override=anchor, label_codes={})
        plt.close(fig)

        low_y = 3          # Low income is the top row
        assert _has_text(ax, 0.3, low_y - 0.32, "0.30")        # median of 0.2, 0.4
        assert _has_text(ax, 1.02, low_y, "$n$=2")
        out = capsys.readouterr().out
        assert "[fig03] panel b: n=6 countries" in out
        assert "L3" in out                                      # the drop is logged

    def test_panel_b_drop_leaves_the_other_points_in_place(self, tmp_path,
                                                           monkeypatch):
        """The jitter stream must not shift when a country is left out: the
        hand-placed country labels are tuned to the point positions."""
        fig03 = _load("fig03_bias_by_income_climate")
        rows = [("L1", "Low_income", "A_Tropical"), ("L2", "Low_income", "A_Tropical"),
                ("L3", "Low_income", "A_Tropical"),
                ("M1", "LowerMiddle_income", "B_Arid"),
                ("U1", "UpperMiddle_income", "B_Arid"),
                ("H1", "High_income", "C_Temperate"), ("H2", "High_income", "C_Temperate")]
        monkeypatch.setattr(fig03, "GROUPING_DIR", str(self._grouping_dir(tmp_path, rows)))

        def points(gr_l3):
            anchor = pd.DataFrame({"wb_a3": [r[0] for r in rows],
                                   "GR": [0.2, 0.4, gr_l3, 0.5, 0.7, 0.9, 1.1]})
            fig, ax = plt.subplots()
            fig03._panel_b(ax, str(tmp_path), anchor_df_override=anchor, label_codes={})
            pts = [tuple(p) for c in ax.collections for p in c.get_offsets()]
            plt.close(fig)
            return sorted(pts)

        with_l3 = points(0.3)
        with_l3.remove(next(p for p in with_l3 if p[0] == 0.3))
        assert points(np.nan) == with_l3

    def test_panel_d_excludes_undefined_gr_from_median_and_n(self, tmp_path,
                                                             monkeypatch,
                                                             capsys):
        fig03 = _load("fig03_bias_by_income_climate")
        rows = [(f"T{k}", "Low_income", "A_Tropical") for k in range(4)]
        monkeypatch.setattr(fig03, "GROUPING_DIR", str(self._grouping_dir(tmp_path, rows)))
        anchor = pd.DataFrame({"wb_a3": [r[0] for r in rows],
                               "GR": [0.2, 0.4, 0.6, np.nan]})
        fig, ax = plt.subplots()
        fig03._panel_d(ax, str(tmp_path), anchor_df_override=anchor)
        plt.close(fig)

        assert _has_text(ax, 0, 0, "0.40")                      # Tropical x Low
        assert _has_text(ax, 0, 0, "$n$=3")     # set below the value in points
        assert "[fig03] panel d: n=3 countries" in capsys.readouterr().out


class TestFig3Labels:
    """Fig 3 and SI 11 label the lowest and highest country of every income
    row in a and in b, skipping small island states and microstates, plus the
    highest baseline bias of all countries."""

    # wb_a3, grouping-file code, income, bias_pct, GR, slope_obs
    ROWS = [
        ("L1", "L1", "Low_income", -60.0, 0.3, 1e-3),
        ("L2", "L2", "Low_income", -10.0, 2.0, 1e-3),
        ("GRD", "GRD", "Low_income", 80.0, 0.1, 1e-3),       # island state
        ("M1", "M1", "LowerMiddle_income", -40.0, 0.4, 1e-3),
        ("M2", "M2", "LowerMiddle_income", -20.0, 0.9, 1e-3),
        ("U1", "U1", "UpperMiddle_income", -30.0, 0.5, 1e-3),
        ("U2", "U2", "UpperMiddle_income", 5.0, 1.2, 1e-3),
        ("ADO", "AND", "High_income", 30.0, 0.0, 1e-4),      # microstate
        ("H1", "H1", "High_income", 10.0, 1.5, 1e-3),
        ("H2", "H2", "High_income", -50.0, 0.0, 2e-3),
        ("H3", "H3", "High_income", -20.0, 0.0, 1e-3),
    ]

    def _anchor(self, fig03, tmp_path, monkeypatch):
        grp = tmp_path / "grouping"
        grp.mkdir()
        pd.DataFrame({"CountryCode": [r[1] for r in self.ROWS],
                      "IncomeGroup": [r[2] for r in self.ROWS],
                      "UrbPct_2024": 50.0}).to_csv(
            grp / "income_urbanization_groups_2024.csv", index=False)
        monkeypatch.setattr(fig03, "GROUPING_DIR", str(grp))
        return pd.DataFrame({"wb_a3": [r[0] for r in self.ROWS],
                             "bias_pct": [r[3] for r in self.ROWS],
                             "GR": [r[4] for r in self.ROWS],
                             "slope_obs": [r[5] for r in self.ROWS]})

    def test_row_extremes_skip_small_states(self, tmp_path, monkeypatch):
        fig03 = _load("fig03_bias_by_income_climate")
        codes = fig03._label_codes(self._anchor(fig03, tmp_path, monkeypatch))
        # Andorra (microstate) and Grenada (island) are skipped as row
        # extremes; Grenada is still labelled as the highest bias overall.
        assert set(codes) == {"L1", "L2", "M1", "M2", "U1", "U2", "H1", "H2", "GRD"}
        assert codes["GRD"] == ["highest in a, all countries (+80.0%)"]
        assert "highest in a, High (+10.0%)" in codes["H1"]
        # GR tie at 0 (Andorra skipped): the faster observed growth wins.
        assert "lowest in b, High (0.00)" in codes["H2"]

    def test_si11_uses_the_same_rule(self, tmp_path, monkeypatch):
        fig03 = _load("fig03_bias_by_income_climate")
        anchor = self._anchor(fig03, tmp_path, monkeypatch)
        main_codes = fig03._label_codes(anchor)
        monkeypatch.setattr(fig03, "VARIANT", "continuous")
        assert fig03._label_codes(anchor) == main_codes
        # every SI 11 pick on the real data has a placed label in a and b
        for panel in "ab":
            assert set(fig03.LABEL_OFFSETS_CONTINUOUS[panel]) <= set(fig03.COUNTRY_NAMES)


# ── SI 5 panel b shows all countries ─────────────────────────────────────────

def test_si05_histogram_counts_every_country(tmp_path, monkeypatch):
    si05 = _load("si05_baseline_threshold_sensitivity")
    gaps = [0.1, 0.37, 1.5, 3.0, 50.0, 150.0]          # |u_norm - 1| in %
    codes = [f"C{k}" for k in range(len(gaps))]
    csv = tmp_path / "adm0_projection_vs_observation.csv"
    pd.DataFrame({"wb_a3": codes,
                  "u_norm": [1 - g / 100 for g in gaps]}).to_csv(csv, index=False)
    monkeypatch.setattr(si05, "ANCHOR_CSV", csv)
    monkeypatch.setattr(si05, "load_paper_countries", lambda out_dir=None: set(codes))
    monkeypatch.setattr(si05, "load_canonical_countries",
                        lambda option="A", out_dir=None: set(codes))
    figs = []
    monkeypatch.setattr(si05, "save_fig", lambda fig, *a, **k: figs.append(fig))

    si05.main()

    ax_b = figs[0].axes[1]
    labels = [t.get_text() for t in ax_b.get_xticklabels()]
    plt.close(figs[0])
    assert sum(p.get_height() for p in ax_b.patches) == len(gaps)
    assert "≤0.5%" in labels


# ── Baseline band = BASELINE_YEARS in Fig 1 and SI 7 ─────────────────────────

def _write_conv(conv_dir, suffix=""):
    """One populated 02_group_trajectories cell (High income x High urban)."""
    conv_dir.mkdir(parents=True, exist_ok=True)
    cell = {"income_group": "High_income", "urban_group": "High_urban"}
    traj = [{**cell, "source": src, "year": y, "median": 2.0, "q25": 1.5, "q75": 2.5}
            for src, years in (("CURRENT", range(1990, 2021)),
                               ("FUTURE", range(2020, 2051, 5)))
            for y in years]
    pd.DataFrame(traj).to_csv(
        conv_dir / f"group_trajectories{suffix}.csv", index=False)
    pd.DataFrame([{**cell, "n_countries": 3, "obs_2020_pct": 2.0,
                   "forecast_2020_pct": 1.8}]).to_csv(
        conv_dir / f"group_summary{suffix}.csv", index=False)


@pytest.mark.parametrize("stem", ["fig01_group_trajectories", "si07_ssp3_trajectories"])
def test_baseline_band_follows_baseline_years(stem, tmp_path, monkeypatch,
                                              no_savefig, axvspans):
    mod = _load(stem)
    monkeypatch.setattr(_cfg(), "BASELINE_YEARS", [2016, 2017, 2018])
    monkeypatch.setattr(mod, "CONV_DIR", str(tmp_path / "conv"))
    monkeypatch.setattr(mod, "fig_dir", lambda scope="": str(tmp_path))
    if stem.startswith("fig01"):
        _write_conv(tmp_path / "conv")
        mod.main()
    else:
        _write_conv(tmp_path / "conv", suffix="_ssp3")
        mod._render_one_ssp("SSP3")
    plt.close("all")
    assert len(axvspans) == 15                    # every panel but the key tile
    assert set(axvspans) == {(2016, 2018)}


# ── SI 17 prints the computed group-median range ─────────────────────────────

def test_si17_prints_the_computed_group_median_range(tmp_path, monkeypatch,
                                                     no_savefig, capsys):
    si17 = _load("si17_ssp_magnitude")
    rng = np.random.default_rng(7)
    n = 32
    d = pd.DataFrame({
        "in_main_set": True,
        "income_group": [si17.INCOME_ORDER[i % 4] for i in range(n)],
        "urban_group": [si17.URBAN_ORDER[(i // 8) % 4] for i in range(n)],
        "climate_zone": [si17.CLIMATE_SET[(i // 2) % 4] for i in range(n)],
        "ssp_min": 0.01, "ssp_max": 0.05,
        "obs_2050": 0.05 + rng.uniform(-0.02, 0.06, n)})
    csv = tmp_path / "country_table.csv"
    d.to_csv(csv, index=False)
    monkeypatch.setattr(si17, "CSV", str(csv))
    monkeypatch.setattr(si17, "fig_dir", lambda scope="": str(tmp_path))

    si17.main("B")
    plt.close("all")

    pp = (d["obs_2050"] - d["ssp_max"]) * 100
    meds = [pp[d[col] == g].median()
            for col, order in (("income_group", si17.INCOME_ORDER),
                               ("urban_group", si17.URBAN_ORDER),
                               ("climate_zone", si17.CLIMATE_SET))
            for g in order]
    m = re.search(r"all group medians: ([+-]\d+\.\d+) to ([+-]\d+\.\d+) pp",
                  capsys.readouterr().out)
    assert m is not None
    assert (float(m.group(1)), float(m.group(2))) == \
        (round(min(meds), 2), round(max(meds), 2))


def test_si17_group_median_range_skips_nan_medians():
    """A group whose gaps are all NaN has a NaN median; it must not decide
    the range (built-in min/max return NaN when NaN comes first)."""
    si17 = _load("si17_ssp_magnitude")
    d = pd.DataFrame({"g": ["NAN", "A", "A", "B"], "pp": [np.nan, 1.0, 2.0, -1.0]})
    assert si17._group_median_range(d, [("g", ["NAN", "A", "B"])]) == (-1.0, 1.5)


# ── Trajectory grids: locked y-label, clear of the panels ────────────────────

@pytest.mark.parametrize("stem", ["fig01_group_trajectories", "si07_ssp3_trajectories"])
def test_trajectory_grid_ylabel_is_the_locked_term_and_clear(stem, tmp_path,
                                                             monkeypatch):
    """Fig 1 and SI 7 plot the same satellite metric: the y-label is
    'Urban land fraction (%)' and clears every panel, including the
    right-hand tick labels of panel l."""
    figs = []
    monkeypatch.setattr(matplotlib.figure.Figure, "savefig",
                        lambda self, *a, **k: figs.append(self))
    mod = _load(stem)
    monkeypatch.setattr(mod, "CONV_DIR", str(tmp_path / "conv"))
    monkeypatch.setattr(mod, "fig_dir", lambda scope="": str(tmp_path))
    if stem.startswith("fig01"):
        _write_conv(tmp_path / "conv")
        mod.main()
    else:
        _write_conv(tmp_path / "conv", suffix="_ssp3")
        mod._render_one_ssp("SSP3")
    fig = figs[0]
    renderer = _agg_renderer(fig)
    labels = [t for t in fig.texts if t.get_text().endswith("fraction (%)")]
    plt.close("all")
    assert [t.get_text() for t in labels] == ["Urban land fraction (%)"]
    box = labels[0].get_window_extent(renderer)
    assert not any(box.overlaps(ax.get_tightbbox(renderer)) for ax in fig.axes)


# ── Fig 3 / SI 11 layout on the deposited run ────────────────────────────────

def _render_fig03(variant, tmp_path, monkeypatch):
    """Fig 3 (main) or SI 11 (continuous) built from the deposited run, not
    saved: returns (figure, renderer)."""
    if not _canon_ready(CANON_ANCHOR, CANON_TRAJ):
        pytest.skip("deposited ADM0 outputs not available")
    monkeypatch.syspath_prepend(str(FIGS))
    figs = []
    monkeypatch.setattr(matplotlib.figure.Figure, "savefig",
                        lambda self, *a, **k: figs.append(self))
    paths = importlib.import_module(PATHS)
    monkeypatch.setattr(paths, "fig_dir", lambda scope="": str(tmp_path))
    _load("fig03_bias_by_income_climate").main(variant=variant)
    fig = figs[0]
    return fig, _agg_renderer(fig)


@pytest.mark.parametrize("variant", ["main", "continuous"])
def test_canon_panel_a_key_placement(variant, tmp_path, monkeypatch):
    """Fig 3 keeps the urban-pop-share key inside panel a. SI 11 has
    off-scale Low-income labels at the right edge of panel a, under that
    spot, so its key sits outside the axes, clear of every panel-a text,
    of the other panels and of the figure edge."""
    fig, renderer = _render_fig03(variant, tmp_path, monkeypatch)
    ax_a = fig.axes[0]
    key = ax_a.get_legend().get_window_extent(renderer)
    panel = ax_a.get_window_extent(renderer)
    texts = [t.get_window_extent(renderer) for t in ax_a.texts]
    others = [ax.get_tightbbox(renderer) for ax in fig.axes[1:4]]
    figbox = fig.bbox
    plt.close("all")
    if variant == "main":
        assert panel.contains(key.x0, key.y0) and panel.contains(key.x1, key.y1)
        return
    assert not key.overlaps(panel)
    assert not any(key.overlaps(t) for t in texts)
    assert not any(key.overlaps(o) for o in others)
    assert figbox.contains(key.x0, key.y0) and figbox.contains(key.x1, key.y1)


@pytest.mark.parametrize("variant", ["main", "continuous"])
def test_canon_panel_b_offscale_labels_do_not_overlap(variant, tmp_path,
                                                      monkeypatch):
    fig, renderer = _render_fig03(variant, tmp_path, monkeypatch)
    ax_b = fig.axes[1]
    boxes = [(t.get_text(), t.get_window_extent(renderer))
             for t in ax_b.texts if "×" in t.get_text()]
    plt.close("all")
    clashes = [(a, b) for i, (a, ba) in enumerate(boxes)
               for b, bb in boxes[i + 1:] if ba.overlaps(bb)]
    assert clashes == []


@pytest.mark.parametrize("variant", ["main", "continuous"])
def test_canon_heatmap_block_sits_under_panels_a_and_b(variant, tmp_path,
                                                       monkeypatch):
    """c/d: rows of HEAT_ROW_MM; the coloured cell edge on
    the a/b left spine (the white border covers half a point of the cells);
    colour bars 2.77 mm wide, HEAT_BAR_GAP_MM from the cells, c's bar label
    left of the "d" letter; unclipped cell borders, so no sliver of the image
    shows past the last grid line; a rule beside the income labels of a/b."""
    fig, renderer = _render_fig03(variant, tmp_path, monkeypatch)
    mod = _load("fig03_bias_by_income_climate")
    w_mm, h_mm = fig.get_figwidth() * 25.4, fig.get_figheight() * 25.4
    ax_a, ax_b, ax_c, ax_d = fig.axes[:4]
    border_mm = 0.5 * 25.4 / 72
    for top, heat in ((ax_a, ax_c), (ax_b, ax_d)):
        p, q = top.get_position(), heat.get_position()
        assert q.x0 * w_mm + border_mm == pytest.approx(p.x0 * w_mm, abs=0.05)
        assert q.height * h_mm == pytest.approx(4 * mod.HEAT_ROW_MM, abs=1e-6)
        bar = heat.images[0].colorbar.ax.get_position()
        assert bar.width * w_mm == pytest.approx(2.77, abs=0.02)
        assert (bar.x0 - q.x1) * w_mm == pytest.approx(mod.HEAT_BAR_GAP_MM, abs=1e-6)
        borders = [ln for ln in heat.lines if ln.get_color() == "white"]
        assert len(borders) == 10 and not any(ln.get_clip_on() for ln in borders)
        rules = [ln for ln in top.lines
                 if not ln.get_clip_on() and list(ln.get_ydata()) == [0, 1]]
        assert len(rules) == 1
        assert top.yaxis.labelpad == mod.AB_YLABEL_PAD_PT
    bar_label = ax_c.images[0].colorbar.ax.yaxis.label.get_window_extent(renderer)
    letter_d = next(t for t in ax_d.texts if t.get_text() == "d").get_window_extent(renderer)
    plt.close("all")
    assert bar_label.x1 < letter_d.x0           # ink gap 1.05 mm on the PDF


# ── Fig 5 uses the shared degenerate-range EPS ───────────────────────────────

def test_fig05_degenerate_threshold_is_the_shared_constant(monkeypatch):
    """Fig 5 and the country table flag the same near-zero SSP ranges: fig05 takes
    DEGENERATE_ENVELOPE_EPS from pipeline_config instead of its own copy."""
    monkeypatch.setattr(_cfg(), "DEGENERATE_ENVELOPE_EPS", 2.5e-4)
    assert _load("fig05_africa_ssp_range").DEGENERATE_ENVELOPE_EPS == 2.5e-4


# ── SI 13-15 key ADM1/ADM2 units on wb_a3 ────────────────────────────────────

class TestSI13CountryKey:

    @staticmethod
    def _grp():
        return pd.DataFrame({"wb_a3": ["CHN", "COD", "TWN"],
                             "income_group": "High_income",
                             "urban_group": "High_urban",
                             "kg_dominant_zone": "C_Temperate"})

    @staticmethod
    def _units(with_wb_a3=True):
        df = pd.DataFrame({"unit_id": ["TWN001", "COD002", "CHN003"],
                           "fcast_baseline": [0.1, 0.2, 0.3],
                           "u_norm": [0.5, 0.6, 0.7]})
        if with_wb_a3:
            df["wb_a3"] = ["CHN", "DRC", "CHN"]
        return df

    def test_units_are_keyed_on_the_wb_a3_column(self, capsys):
        si13 = _load("si13_15_admin_level_sensitivity")
        out = si13._prepare_level(self._units(), "ADM1", self._grp(), {"CHN", "COD"})
        assert sorted(out["unit_id"]) == ["CHN003", "COD002", "TWN001"]
        assert out.set_index("unit_id").loc["TWN001", "_a3"] == "CHN"
        assert "[WARN]" not in capsys.readouterr().out

    def test_unit_id_prefix_is_a_logged_fallback(self, capsys):
        si13 = _load("si13_15_admin_level_sensitivity")
        out = si13._prepare_level(self._units(with_wb_a3=False), "ADM2",
                                  self._grp(), {"CHN", "COD"})
        assert sorted(out["unit_id"]) == ["CHN003", "COD002"]
        log = capsys.readouterr().out
        assert "[WARN]" in log and "ADM2" in log and "unit_id" in log

    def test_units_without_a_country_are_logged(self, capsys):
        si13 = _load("si13_15_admin_level_sensitivity")
        units = self._units()
        units.loc[0, "wb_a3"] = np.nan
        out = si13._prepare_level(units, "ADM1", self._grp(), {"CHN", "COD"})
        assert sorted(out["unit_id"]) == ["CHN003", "COD002"]
        assert "1 ADM1 unit" in capsys.readouterr().out


def _agg_renderer(fig):
    """Renderer of the drawn figure. From matplotlib 3.11 pyplot.close() leaves
    the figure a bare FigureCanvasBase (no get_renderer), so draw it on its own
    Agg canvas."""
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return canvas.get_renderer()
