#!/usr/bin/env python3
"""
Extended Data figure scripts ED 1, 2, 3 and 5.

- ED 3 relative NTL growth = Theil-Sen slope / Theil-Sen trend value in 2019
  (midpoint of 2014-2024), not the endpoint change / 10; the 2014 and 2024
  trend values are a written sensitivity.
- ED 3 annual-vs-monthly NTL slope correlation on the plotted country set,
  written to ed03_night_lights_summary.csv.
- The ED 3 country table names the first and last NTL years (ntl_2014,
  ntl_2024).
- ED 3 runs without the third-party Li et al. 2026 table. With the
  SI Table 3 of Li et al. 2026 (cumulative 2014-2022 radiance change) ED 3
  writes an independent comparison table; without it ED 3 rewrites
  the deposited comparison unchanged after checking that it belongs
  to the same country frame. The country table has no Li columns.
- ED 2 records each variant's anchor product set and adds a
  composition-matched check (anchor = C3S/GISA/GLCFCS in every window);
  a fixed product missing for any country stops the check.
- ED 1 writes its vote table to 07_figures/source_data.
- ED 5 writes ed05_model_tests.csv (Model A/B overall F tests); the built-form
  control reads the wide WSF3D zonal table in density units and deposits the
  HC3 Wald F test of the added coefficient and the HC3 arid-tropical P.

The scripts are imported, never run on the full pipeline outputs: a test that
writes points the module's output paths at tmp_path and replaces save_fig.
"""

import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.stats import f as f_dist, mannwhitneyu, pearsonr, spearmanr

REPO = Path(__file__).resolve().parent.parent

FIG_DIR = REPO / "07_figures"

ED01 = "ed01_ssp_disagreement"

ED02 = "ed02_extrapolation_robustness"

ED03 = "ed03_ntl_country_scatter"

ED04 = "ed04_baseline_calibration"

ED05 = "ed05_bias_drivers"

SSPS = ["SSP1", "SSP2", "SSP3", "SSP4", "SSP5"]

INCOME_ORDER = ["Low_income", "LowerMiddle_income", "UpperMiddle_income", "High_income"]


def _load(stem):
    """Import a figure script by path (cached) without running main()."""
    name = f"_ed_{stem}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, FIG_DIR / f"{stem}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod  # register before exec (Python 3.13 dataclass rule)
        spec.loader.exec_module(mod)
    return sys.modules[name]


class _FigureSink:
    """Stand-in for save_fig: closes the figure and records the file name and,
    per axes, the y-limits and the finite y values of its lines."""

    def __init__(self):
        self.names = []
        self.axes = []

    def __call__(self, fig, name, **_kwargs):
        import matplotlib.pyplot as plt
        self.axes = [(ax.get_ylim(),
                      np.concatenate([np.asarray(ln.get_ydata(), float) for ln in ax.lines]
                                     or [np.array([])]))
                     for ax in fig.axes]
        plt.close(fig)
        self.names.append(name)


# ── ED 3: NTL ────────────────────────────────────────────────────────────────
def _theil_sen(x, y):
    """All-pairwise Theil-Sen slope and median intercept, as 01_night_lights_annual."""
    i, j = np.triu_indices(len(x), 1)
    slope = float(np.median((y[j] - y[i]) / (x[j] - x[i])))
    return slope, float(np.median(y - slope * x))


def _ntl_inputs(root, drop_ntl=()):
    """Synthetic country table + 04_independent_evidence tables (01_night_lights_annual column names)."""
    rng = np.random.default_rng(5)
    n = 12
    codes = [f"C{i:02d}" for i in range(n)]
    above = np.arange(n) % 3 == 0
    below = np.arange(n) % 3 == 1
    master = pd.DataFrame({
        "wb_a3": codes + ["OUT"], "in_main_set": [True] * n + [False],
        "country_name": [f"Country {c}" for c in codes] + ["Outside"],
        "income_group": [("High_income", "Low_income")[i % 2] for i in range(n)]
        + ["High_income"],
        "climate_zone": "A_Tropical",
        "slope_obs": list(rng.uniform(0.0005, 0.004, n)) + [0.001],
        "obs_baseline": list(rng.uniform(0.02, 0.3, n)) + [0.1],
        "beyond_high": list(above) + [False], "beyond_low": list(below) + [False],
        "within": list(~above & ~below) + [True], "pop_2050": 1e6})
    fit_2014 = rng.uniform(0.5, 5.0, n + 1)
    slope = rng.uniform(-0.05, 0.3, n + 1)
    slope[[0, 2, 4]] = -0.08                        # High-income dimmers (MK p < 0.05)
    all_codes = codes + ["OUT"]
    ntl = pd.DataFrame({
        "wb_a3": all_codes, "n_years": 11, "slope_NTL_per_yr": slope,
        "intercept_NTL": fit_2014 - slope * 2014,
        "ntl_2014": fit_2014 * 1.02, "ntl_2024": fit_2014 + 10 * slope,
        "delta_2014_2024": 10 * slope - 0.02 * fit_2014,
        "frac_change": (10 * slope - 0.02 * fit_2014) / (1.02 * fit_2014)})
    monthly = pd.DataFrame({"wb_a3": all_codes, "n_months": 96,
                            "slope_NTL_monthly_per_yr": slope * rng.uniform(0.7, 1.2, n + 1)})
    pvals = np.where(np.isin(np.arange(n + 1), [0, 2, 4]), 0.01, 0.4)
    mk = pd.DataFrame({"wb_a3": all_codes, "mk_tau": np.sign(slope) * 0.5,
                       "mk_pvalue": pvals, "n_years": 11})
    paths = {"COUNTRY_TABLE_CSV": root / "country_table.csv", "NTL_SLOPE": root / "night_lights_annual_slope.csv",
             "NTL_SLOPE_MONTHLY": root / "night_lights_monthly_slope.csv",
             "NTL_MK": root / "night_lights_annual_mann_kendall.csv"}
    master.to_csv(paths["COUNTRY_TABLE_CSV"], index=False)
    ntl[~ntl["wb_a3"].isin(drop_ntl)].to_csv(paths["NTL_SLOPE"], index=False)
    monthly.to_csv(paths["NTL_SLOPE_MONTHLY"], index=False)
    mk.to_csv(paths["NTL_MK"], index=False)
    return paths


@pytest.fixture
def ed03_run(tmp_path, monkeypatch):
    """Run ed03.main() on synthetic inputs, without the Li table."""
    ed03 = _load(ED03)
    paths = _ntl_inputs(tmp_path)
    for attr, path in paths.items():
        monkeypatch.setattr(ed03, attr, path)
    monkeypatch.setattr(ed03, "LI_SI_TABLE3", tmp_path / "missing" / "Zhu_SItable3.xlsx")
    out_dirs = (tmp_path / "output" / "main", tmp_path / "manuscript" / "source_data")
    monkeypatch.setattr(ed03, "OUT_DIRS", out_dirs)
    sink = _FigureSink()
    monkeypatch.setattr(ed03, "save_fig", sink)
    ed03.main()
    return {"ed03": ed03, "dirs": out_dirs, "sink": sink, "paths": paths}


class TestEd03Ntl:

    def test_relative_growth_ignores_an_endpoint_spike(self):
        """Theil-Sen slope over the trend value in 2019, the window midpoint
        (1.5 here). A 2024 spike moves an endpoint-change definition (40 %/yr)
        but not this one."""
        ed03 = _load(ED03)
        assert ed03.NTL_BASE_YEAR == 2019
        years = np.arange(2014, 2025, dtype=float)
        y = 1.0 + 0.1 * (years - 2014)
        y[-1] = 5.0
        slope, intercept = _theil_sen(years, y)
        got = ed03.ntl_relative_growth(pd.Series([slope]), pd.Series([intercept]))
        assert got.iloc[0] == pytest.approx(0.1 / 1.5)
        edge = ed03.ntl_relative_growth(pd.Series([slope]), pd.Series([intercept]), 2014)
        assert edge.iloc[0] == pytest.approx(0.10)
        assert (y[-1] - y[0]) / y[0] / 10 == pytest.approx(0.40)

    def test_relative_growth_is_undefined_for_a_non_positive_trend_base(self):
        ed03 = _load(ED03)
        slope = pd.Series([0.1, 0.1])
        intercept = -0.1 * 2019 - pd.Series([0.0, 0.5])     # trend 0 and -0.5 in 2019
        assert ed03.ntl_relative_growth(slope, intercept).isna().all()

    def test_figure_and_tables_are_written_without_the_li_table(self, ed03_run):
        """Both table copies, identical; no Li columns and, with nothing
        deposited, no Li comparison table."""
        main_dir, sd_dir = ed03_run["dirs"]
        ed03 = ed03_run["ed03"]
        assert ed03_run["sink"].names == [f"{ed03.OUT_BASENAME}.jpg"]
        for name in (ed03.OUT_DATA_NAME, ed03.OUT_SUMMARY_NAME):
            assert (main_dir / name).read_bytes() == (sd_dir / name).read_bytes()
        tab = pd.read_csv(main_dir / ed03.OUT_DATA_NAME)
        assert len(tab) == 12
        assert not [c for c in tab.columns if "Chg" in c or c.lower().startswith("li_")]
        assert not (main_dir / ed03.OUT_LI_NAME).exists()
        assert not (sd_dir / ed03.OUT_LI_NAME).exists()

    def test_panel_b_shows_every_whisker(self, ed03_run):
        """The growth-rate panel's y-range holds every box and whisker."""
        (lo, hi), ys = ed03_run["sink"].axes[1]
        ys = ys[np.isfinite(ys)]
        assert ys.size and lo <= ys.min() and ys.max() <= hi

    def test_country_table_names_the_first_ntl_year(self, ed03_run):
        ed03 = ed03_run["ed03"]
        tab = pd.read_csv(ed03_run["dirs"][0] / ed03.OUT_DATA_NAME)
        assert {"ntl_2014", "ntl_2024", "ntl_trend_2019"} <= set(tab.columns)
        assert not {"ntl_2012", "delta_2012_2024"} & set(tab.columns)
        src = pd.read_csv(ed03_run["paths"]["NTL_SLOPE"]).set_index("wb_a3")
        got = tab.set_index("wb_a3")
        np.testing.assert_allclose(got["ntl_2014"], src.loc[got.index, "ntl_2014"])

    def test_relative_ntl_growth_uses_the_theil_sen_trend(self, ed03_run):
        ed03 = ed03_run["ed03"]
        tab = pd.read_csv(ed03_run["dirs"][0] / ed03.OUT_DATA_NAME).set_index("wb_a3")
        src = pd.read_csv(ed03_run["paths"]["NTL_SLOPE"]).set_index("wb_a3").loc[tab.index]
        trend = src["intercept_NTL"] + src["slope_NTL_per_yr"] * 2019
        np.testing.assert_allclose(tab["ntl_trend_2019"], trend, rtol=1e-12)
        expected = (src["slope_NTL_per_yr"] / trend).clip(lower=-0.1, upper=0.6) * 100
        np.testing.assert_allclose(tab["rel_NTL_pct"], expected, rtol=1e-12)

    def test_summary_carries_the_base_year_sensitivity(self, ed03_run):
        """The 2014 and 2024 trend values as the base: medians and ratios."""
        ed03 = ed03_run["ed03"]
        tab = pd.read_csv(ed03_run["dirs"][0] / ed03.OUT_DATA_NAME).set_index("wb_a3")
        src = pd.read_csv(ed03_run["paths"]["NTL_SLOPE"]).set_index("wb_a3").loc[tab.index]
        q = pd.read_csv(ed03_run["dirs"][0] / ed03.OUT_SUMMARY_NAME).set_index(
            ["set", "quantity"])["value"]
        assert q[("full", "ntl_base_year")] == 2019
        above = (tab["env_cat"] == "above").to_numpy()
        for year in (2014, 2024):
            base = src["intercept_NTL"] + src["slope_NTL_per_yr"] * year
            rel = ((src["slope_NTL_per_yr"] / base).where(base > 0)
                   .clip(lower=-0.1, upper=0.6) * 100).to_numpy()
            for name, keep in (("full", np.ones(len(tab), bool)),
                               ("led_clean", ~tab["sig_dimmer"].to_numpy())):
                r_ab = np.nanmedian(rel[keep & above])
                r_not = np.nanmedian(rel[keep & ~above])
                assert q[(name, f"median_rel_ntl_above_base{year}")] == pytest.approx(r_ab)
                assert q[(name, f"ratio_rel_ntl_above_vs_not_above_base{year}")] == \
                    pytest.approx(r_ab / r_not)

    def test_summary_reports_the_annual_monthly_correlation_on_the_plotted_set(self, ed03_run):
        """Pearson r of annual vs monthly slopes, full and LED-clean."""
        ed03 = ed03_run["ed03"]
        tab = pd.read_csv(ed03_run["dirs"][0] / ed03.OUT_DATA_NAME)
        summ = pd.read_csv(ed03_run["dirs"][0] / ed03.OUT_SUMMARY_NAME)
        q = summ.set_index(["set", "quantity"])["value"]
        n = summ.drop_duplicates("set").set_index("set")["n"]
        clean = tab[~tab["sig_dimmer"]]
        assert n["full"] == 12 and n["led_clean"] == len(clean) == 9
        for name, df in (("full", tab), ("led_clean", clean)):
            r = pearsonr(df["slope_NTL_per_yr"], df["slope_NTL_monthly"])[0]
            assert q[(name, "pearson_r_annual_vs_monthly_ntl_slope")] == pytest.approx(r)
            above = df["env_cat"] == "above"
            ratio = (df.loc[above, "rel_NTL_pct"].median()
                     / df.loc[~above, "rel_NTL_pct"].median())
            assert q[(name, "ratio_rel_ntl_above_vs_not_above")] == pytest.approx(ratio)
            r_obs = pearsonr(df["slope_obs"], df["slope_NTL_per_yr"])[0]
            assert q[(name, "pearson_r_urban_vs_ntl_slope")] == pytest.approx(r_obs)

    def test_main_set_country_without_an_ntl_slope_stops_the_run(self, tmp_path, monkeypatch):
        ed03 = _load(ED03)
        paths = _ntl_inputs(tmp_path, drop_ntl=("C05",))
        for attr, path in paths.items():
            monkeypatch.setattr(ed03, attr, path)
        monkeypatch.setattr(ed03, "LI_SI_TABLE3", tmp_path / "missing.xlsx")
        monkeypatch.setattr(ed03, "OUT_DIRS", (tmp_path / "a", tmp_path / "b"))
        monkeypatch.setattr(ed03, "save_fig", _FigureSink())
        with pytest.raises(ValueError, match="C05"):
            ed03.main()


# ── ED 3: Li et al. 2026 comparison ──────────────────────────────────────────
LI_SI3_HEADER = [
    ["Supplementary Table 3 | Cumulative ALAN radiance change"] + [None] * 10,
    ["Region", "Initial ALAN Radiance (W sr-1)", "All Change", None, None,
     "Abrupt Change", None, None, "Gradual Change", None, None],
    [None, None] + ["Net Radiance Change (W sr-1)", "Brightening Radiance Change (W sr-1)",
                    "Dimming Radiance Change (W sr-1)"] * 3,
]

LI_MOJIBAKE = {"Côte d'Ivoire": "C√¥te d'Ivoire"}       # as printed in the published table


def _li_row(name, init, abr, gra):
    net = abr + gra
    return [name, init, net, max(net, 0.0), min(net, 0.0),
            abr, max(abr, 0.0), min(abr, 0.0), gra, max(gra, 0.0), min(gra, 0.0)]


def _write_li(path, rows, header=LI_SI3_HEADER):
    pd.DataFrame(header + rows).to_excel(
        path, sheet_name="CumulativeRadianceChange", header=False, index=False)


def _li_si3(path, names, skip=(), tie=("C02", "C06"), zero_init=()):
    """Synthetic Li et al. 2026 SI Table 3: an aggregate row, then one row per
    country (Côte d'Ivoire mis-encoded like the published file). `skip` codes
    are left out, tie[1] copies tie[0]'s values, `zero_init` codes get no 2014
    radiance. Returns code -> (net, gradual, abrupt) in % of the 2014 radiance."""
    rng = np.random.default_rng(11)
    draws = {c: (float(rng.uniform(1e3, 1e5)), *(rng.uniform(-0.2, 0.3, 2)).tolist())
             for c in names}
    if tie:
        draws[tie[1]] = draws[tie[0]]
    rows, pct = [_li_row("Global", 1e6, 4e4, 6e4)], {}
    for code, name in names.items():
        if code in skip:
            continue
        init, a, g = draws[code]
        abr, gra = a * init, g * init
        rows.append(_li_row(LI_MOJIBAKE.get(name, name), 0.0 if code in zero_init else init,
                            abr, gra))
        pct[code] = (100 * (abr + gra) / init, 100 * gra / init, 100 * abr / init)
    _write_li(path, rows)
    return pct


def _ed03_li(tmp_path, monkeypatch, with_li=True, **li):
    """ed03 on the synthetic NTL inputs (C01 renamed Côte d'Ivoire; C07 without a
    positive 2019 trend level, so no relative NTL growth) and, with `with_li`, a
    synthetic Li SI Table 3."""
    ed03 = _load(ED03)
    paths = _ntl_inputs(tmp_path)
    master = pd.read_csv(paths["COUNTRY_TABLE_CSV"])
    master.loc[master["wb_a3"] == "C01", "country_name"] = "Côte d'Ivoire"
    master.to_csv(paths["COUNTRY_TABLE_CSV"], index=False)
    ntl = pd.read_csv(paths["NTL_SLOPE"])
    c07 = ntl["wb_a3"] == "C07"
    ntl.loc[c07, "intercept_NTL"] = -ntl.loc[c07, "slope_NTL_per_yr"] * 2019 - 0.5
    ntl.to_csv(paths["NTL_SLOPE"], index=False)
    for attr, path in paths.items():
        monkeypatch.setattr(ed03, attr, path)
    out_dirs = (tmp_path / "output" / "main", tmp_path / "manuscript" / "source_data")
    monkeypatch.setattr(ed03, "OUT_DIRS", out_dirs)
    monkeypatch.setattr(ed03, "save_fig", _FigureSink())
    main_set = master[master["in_main_set"]]
    li_path = tmp_path / "Zhu_SItable3.xlsx"
    pct = _li_si3(li_path, dict(zip(main_set["wb_a3"], main_set["country_name"])), **li)
    monkeypatch.setattr(ed03, "LI_SI_TABLE3", li_path if with_li else tmp_path / "missing.xlsx")
    return ed03, out_dirs, pct, paths


def _frame_change(paths, change):
    """Edit the synthetic inputs after the deposit was written."""
    if change in ("income", "name", "order"):
        m = pd.read_csv(paths["COUNTRY_TABLE_CSV"])
        if change == "income":
            m.loc[m["wb_a3"] == "C06", "income_group"] = "Low_income"
        elif change == "name":
            m.loc[m["wb_a3"] == "C03", "country_name"] = "Renamed"
        else:
            m = m.sample(frac=1.0, random_state=3)
        m.to_csv(paths["COUNTRY_TABLE_CSV"], index=False)
    elif change == "dimmer":
        mk = pd.read_csv(paths["NTL_MK"])
        mk.loc[mk["wb_a3"] == "C00", "mk_pvalue"] = 0.4
        mk.to_csv(paths["NTL_MK"], index=False)
    else:                                              # "ntl" or "noise": rescale every slope
        ntl = pd.read_csv(paths["NTL_SLOPE"])
        ntl["slope_NTL_per_yr"] *= 1.1 if change == "ntl" else 1 + 1e-9
        ntl.to_csv(paths["NTL_SLOPE"], index=False)


class TestEd03LiComparison:
    """Li et al. 2026 SI Table 3 (cumulative 2014-2022 radiance change) as a
    consistency check of the country NTL growth."""

    def test_published_mojibake_is_repaired(self):
        ed03 = _load(ED03)
        assert ed03.repair_mojibake("C√¥te d'Ivoire") == "Côte d'Ivoire"
        assert ed03.repair_mojibake("S√£o Tom√© and Pr√≠ncipe") == "São Tomé and Príncipe"
        assert ed03.repair_mojibake("Türkiye") == "Türkiye"
        assert ed03.repair_mojibake("France") == "France"

    def test_a_rounding_gap_between_net_and_its_parts_is_accepted(self, tmp_path):
        """In the published table net change differs from abrupt + gradual change
        by up to ~1 % of the 2014 radiance in a few rows (Argentina here)."""
        ed03 = _load(ED03)
        path = tmp_path / "li.xlsx"
        row = ["Argentina", 6.828135e6, 7.932640e5, 7.932640e5, 0.0,
               3.662788e5, 3.662788e5, 0.0, 4.267198e5, 4.267198e5, 0.0]
        _write_li(path, [row])
        li = ed03.load_li_si_table3(path)
        assert li.loc[0, "li_net_pct"] == pytest.approx(100 * 7.932640e5 / 6.828135e6)

    def test_a_shifted_li_table_stops_the_run(self, tmp_path):
        """A missing column shifts brightening into the dimming slots."""
        ed03 = _load(ED03)
        path = tmp_path / "li.xlsx"
        row = ["X", 100.0, 10.0, 12.0, -2.0, 4.0, 5.0, -1.0, 6.0, 7.0, -1.0]
        _write_li(path, [row[:1] + row[2:] + [0.0]])           # no 2014 radiance column
        with pytest.raises(ValueError, match="layout"):
            ed03.load_li_si_table3(path)

    def test_swapped_abrupt_and_gradual_blocks_stop_the_run(self, tmp_path):
        ed03 = _load(ED03)
        path = tmp_path / "li.xlsx"
        header = [list(r) for r in LI_SI3_HEADER]
        header[1][5], header[1][8] = "Gradual Change", "Abrupt Change"
        _write_li(path, [_li_row("X", 100.0, 4.0, 6.0)], header)
        with pytest.raises(ValueError, match="layout"):
            ed03.load_li_si_table3(path)

    def test_world_bank_names_map_to_li_region_names(self):
        ed03 = _load(ED03)
        assert ed03.li_region_name("TUR", "Türkiye") == "Turkey"
        assert ed03.li_region_name("COD", "Democratic Republic of Congo") == \
            "Congo, Democratic Republic of"
        assert ed03.li_region_name("COG", "Congo") == "Congo, Rep. of"
        assert ed03.li_region_name("FRA", "France") == "France"

    def test_comparison_matches_an_independent_computation(self, tmp_path, monkeypatch):
        ed03, out_dirs, pct, _ = _ed03_li(tmp_path, monkeypatch)
        ed03.main()
        a, b = (d / ed03.OUT_LI_NAME for d in out_dirs)
        assert a.read_bytes() == b.read_bytes()
        comp = pd.read_csv(a)
        q = comp.set_index(["block", "item", "quantity"])["value"]
        n = comp.set_index(["block", "item", "quantity"])["n"]
        tab = pd.read_csv(out_dirs[0] / ed03.OUT_DATA_NAME).set_index("wb_a3")
        m = tab.join(pd.DataFrame(pct, index=["net", "gradual", "abrupt"]).T, how="inner")
        assert q[("coverage", "all", "n_matched")] == len(m) == 12
        pair = m.dropna(subset=["rel_NTL_pct"])
        assert len(pair) == 11                                  # C07 has no relative growth
        x, y = pair["rel_NTL_pct"], pair["net"]
        assert n[("agreement", "all", "pearson_r")] == 11
        assert q[("agreement", "all", "pearson_r")] == pytest.approx(pearsonr(x, y)[0])
        assert q[("agreement", "all", "spearman_rho")] == pytest.approx(spearmanr(x, y)[0])
        assert q[("agreement", "all", "sign_agreement_share")] == \
            pytest.approx((np.sign(x) == np.sign(y)).mean())
        above = m["env_cat"] == "above"
        for item, sub in (("above", m[above]), ("within", m[m["env_cat"] == "within"]),
                          ("below", m[m["env_cat"] == "below"]), ("not_above", m[~above])):
            assert q[("by_class", item, "median_li_net_pct")] == pytest.approx(sub["net"].median())
            assert n[("by_class", item, "median_li_net_pct")] == len(sub)
        assert q[("by_class", "above_vs_not_above", "mannwhitney_p")] == \
            pytest.approx(mannwhitneyu(m.loc[above, "net"], m.loc[~above, "net"]).pvalue)
        rank = m.loc[m["income_group"] == "High_income", "gradual"].rank(method="min")
        assert rank["C02"] == rank["C06"]                       # a tie: the lower rank
        dimmers = sorted(tab.index[tab["sig_dimmer"]])
        assert dimmers == ["C00", "C02", "C04"]
        for code in dimmers:
            assert n[("dimmer", code, "li_net_pct")] == 1
            assert n[("dimmer", code, "gradual_rank_high_income")] == len(rank) == 6
            assert q[("dimmer", code, "li_net_pct")] == pytest.approx(pct[code][0])
            assert q[("dimmer", code, "li_gradual_pct")] == pytest.approx(pct[code][1])
            assert q[("dimmer", code, "li_abrupt_pct")] == pytest.approx(pct[code][2])
            assert q[("dimmer", code, "gradual_rank_high_income")] == rank[code]
        meta = comp[comp["block"] == "meta"].set_index("quantity")
        sha = hashlib.sha256((tmp_path / "Zhu_SItable3.xlsx").read_bytes()).hexdigest()
        assert meta.loc["li_si_table3_sha256", "item"] == f"sha256:{sha[:16]}"
        finite = tab["rel_NTL_pct"].dropna()
        assert meta.loc["rel_ntl_pct_sum", "value"] == pytest.approx(finite.sum())
        assert meta.loc["rel_ntl_pct_sumsq", "value"] == pytest.approx((finite ** 2).sum())
        assert meta.loc["rel_ntl_pct_sum", "n"] == 11

    @pytest.mark.parametrize("skip, zero, match", [(("C02",), (), "C02"), ((), ("C05",), "C05")])
    def test_a_country_without_li_change_stops_the_run(self, tmp_path, monkeypatch,
                                                       skip, zero, match):
        """A country missing from the Li table (here a dimmer) or without a 2014
        radiance: the comparison claims every country and every dimmer."""
        ed03, *_ = _ed03_li(tmp_path, monkeypatch, skip=skip, zero_init=zero)
        with pytest.raises(ValueError, match=match):
            ed03.main()

    def test_without_the_li_table_or_a_deposit_nothing_is_compared(self, tmp_path,
                                                                    monkeypatch, capsys):
        ed03, out_dirs, _, _ = _ed03_li(tmp_path, monkeypatch, with_li=False)
        ed03.main()
        assert "Li et al. 2026" in capsys.readouterr().out
        assert not any((d / ed03.OUT_LI_NAME).exists() for d in out_dirs)

    def test_the_deposited_comparison_is_rewritten_unchanged_without_the_li_table(
            self, tmp_path, monkeypatch):
        """FAST path: the bundle holds the comparison but not the Li table; ed03
        rewrites it byte for byte (a fresh mtime for the workbook builder)."""
        ed03, out_dirs, _, _ = _ed03_li(tmp_path, monkeypatch)
        ed03.main()
        deposited = out_dirs[1] / ed03.OUT_LI_NAME
        before = deposited.read_bytes()
        (out_dirs[0] / ed03.OUT_LI_NAME).unlink()
        os.utime(deposited, (0, 0))
        monkeypatch.setattr(ed03, "LI_SI_TABLE3", tmp_path / "missing.xlsx")
        ed03.main()
        for d in out_dirs:
            assert (d / ed03.OUT_LI_NAME).read_bytes() == before
            assert not list(d.glob("*.tmp"))
        assert deposited.stat().st_mtime > 0

    @pytest.mark.parametrize("change, kept", [
        ("income", False), ("name", False), ("dimmer", False), ("ntl", False),
        ("noise", True), ("order", True)])
    def test_the_deposit_is_kept_only_for_the_same_country_frame(self, tmp_path, monkeypatch,
                                                                  change, kept):
        ed03, out_dirs, _, paths = _ed03_li(tmp_path, monkeypatch)
        ed03.main()
        before = (out_dirs[1] / ed03.OUT_LI_NAME).read_bytes()
        _frame_change(paths, change)
        monkeypatch.setattr(ed03, "LI_SI_TABLE3", tmp_path / "missing.xlsx")
        if kept:
            ed03.main()
            assert (out_dirs[1] / ed03.OUT_LI_NAME).read_bytes() == before
        else:
            with pytest.raises(ValueError, match="Li et al. 2026"):
                ed03.main()

    def test_a_malformed_deposit_stops_the_run(self, tmp_path, monkeypatch):
        ed03, out_dirs, _, _ = _ed03_li(tmp_path, monkeypatch, with_li=False)
        out_dirs[1].mkdir(parents=True)
        (out_dirs[1] / ed03.OUT_LI_NAME).write_text("block,item,value\nmeta,x,1\n")
        with pytest.raises(ValueError, match="malformed"):
            ed03.main()


# ── ED 2: anchor composition and mirrors ─────────────────────────────────────
A0, B = 0.05, 0.002


def _u(year, offset=0.0):
    return A0 + offset + B * (year - 2000)


def _ed02_current(products, years=range(2000, 2022), code="AAA"):
    """CURRENT long table: product -> (offset, observed years or None = all)."""
    rows = []
    for prod, (off, observed) in products.items():
        for y in (observed if observed is not None else years):
            rows.append({"wb_a3": code, "product": prod, "year": y,
                         "u_mean_area": _u(y, off)})
    return pd.DataFrame(rows)


def _ed02_other_inputs(ssp_2050, code="AAA"):
    fut_2050 = pd.DataFrame([{"wb_a3": code, **{s: ssp_2050 for s in SSPS}}])
    fcast_2020 = pd.DataFrame([{"wb_a3": code, "fcast_baseline": _u(2020),
                                "slope_fut": B}])
    pop = pd.DataFrame({"iso3": [code], "pop_2050": [1e6]})
    return fut_2050, fcast_2020, pop


ANNUAL = ("C3S", "GISA", "GLCFCS")


class TestEd02AnchorComposition:

    PRODUCTS = {"C3S": (0.0, None), "GISA": (0.02, None),
                "GHSL": (0.10, (2000, 2005, 2010, 2015, 2020))}

    def _headlines(self, ssp_2050, anchor_yrs, anchor_products=None):
        ed02 = _load(ED02)
        cur = _ed02_current(self.PRODUCTS)
        fut_2050, fcast_2020, pop = _ed02_other_inputs(ssp_2050)
        return ed02.compute_headlines(cur, fut_2050, fcast_2020, {"AAA"}, anchor_yrs,
                                      (2010, 2020), "theil_sen", set(), pop,
                                      anchor_products=anchor_products)

    def test_anchor_products_restrict_only_the_anchor(self):
        """All products: anchor median = GISA (+0.02); C3S + GISA: +0.01.
        Slopes use every product either way, so an SSP at +0.015 separates
        the two anchors."""
        ssp = _u(2050, 0.015)
        all_products = self._headlines(ssp, [2018, 2019, 2020])
        annual = self._headlines(ssp, [2018, 2019, 2020], anchor_products=("C3S", "GISA"))
        assert all_products["above_pct"] == 100.0 and annual["above_pct"] == 0.0
        assert all_products["anchor_products"] == "C3S;GHSL;GISA"
        assert all_products["n_anchor_products"] == 3
        assert annual["anchor_products"] == "C3S;GISA"
        assert annual["n_anchor_products"] == 2

    def test_window_without_an_epoch_year_uses_fewer_products(self):
        hl = self._headlines(_u(2050), [2017, 2018, 2019])
        assert hl["anchor_products"] == "C3S;GISA" and hl["n_anchor_products"] == 2

    def test_composition_check_holds_the_annual_products_in_every_window(self):
        ed02 = _load(ED02)
        products = {"C3S": (0.0, None), "GISA": (0.01, None), "GLCFCS": (0.02, None),
                    "GHSL": (0.10, (2000, 2005, 2010, 2015, 2020)),
                    "WSF_1985_2015": (0.05, range(2000, 2016))}
        cur = _ed02_current(products)
        fut_2050, fcast_2020, pop = _ed02_other_inputs(_u(2050))
        comp = ed02.composition_check(cur, fut_2050, fcast_2020, {"AAA"}, set(), pop)
        assert comp["anchor"].tolist() == [a for a, _ in ed02.ANCHOR_VARIANTS]
        assert set(comp["anchor_products"]) == {";".join(ANNUAL)}
        assert set(comp["n_anchor_products"]) == {3}
        assert set(comp["slope_window"]) == {ed02.CANONICAL_KEY[1]}
        assert set(comp["slope_method"]) == {ed02.CANONICAL_KEY[2]}
        sweep = {a: ed02.compute_headlines(cur, fut_2050, fcast_2020, {"AAA"}, yrs,
                                           (2010, 2020), "theil_sen", set(), pop)
                 for a, yrs in ed02.ANCHOR_VARIANTS}
        assert sweep["2017-2019"]["n_anchor_products"] == 3
        assert sweep["2018-2020 ★"]["n_anchor_products"] == 4

    def test_composition_check_needs_every_year_of_every_window(self):
        ed02 = _load(ED02)
        products = {"C3S": (0.0, None), "GISA": (0.01, [y for y in range(2000, 2022)
                                                        if y != 2017]),
                    "GLCFCS": (0.02, None)}
        cur = _ed02_current(products)
        fut_2050, fcast_2020, pop = _ed02_other_inputs(_u(2050))
        with pytest.raises(ValueError, match="GISA"):
            ed02.composition_check(cur, fut_2050, fcast_2020, {"AAA"}, set(), pop)

    def test_composition_check_needs_every_product_in_every_main_set_country(self):
        """A fixed product missing for one country must stop the check, not
        quietly shrink that country's anchor set."""
        ed02 = _load(ED02)
        full = {"C3S": (0.0, None), "GISA": (0.01, None), "GLCFCS": (0.02, None)}
        gap = {**full, "GISA": (0.01, [y for y in range(2000, 2022) if y != 2019])}
        cur = pd.concat([_ed02_current(full, code="AAA"), _ed02_current(gap, code="BBB")],
                        ignore_index=True)
        fut_2050, fcast_2020, pop = _ed02_other_inputs(_u(2050))
        with pytest.raises(ValueError, match="BBB"):
            ed02.composition_check(cur, fut_2050, fcast_2020, {"AAA", "BBB"}, set(), pop)
        # a country outside the main analysis set may lack it
        comp = ed02.composition_check(cur, fut_2050, fcast_2020, {"AAA"}, set(), pop)
        assert len(comp) == len(ed02.ANCHOR_VARIANTS)

    def test_tables_are_written_to_both_dirs(self, tmp_path, monkeypatch):
        ed02 = _load(ED02)
        dirs = (tmp_path / "output" / "main", tmp_path / "manuscript" / "source_data")
        monkeypatch.setattr(ed02, "OUT_DIRS", dirs)
        df = pd.DataFrame({"anchor": ["2018-2020 ★"], "above_pct": [79.1]})
        ed02.write_table(df, "x.csv")
        assert (dirs[0] / "x.csv").read_bytes() == (dirs[1] / "x.csv").read_bytes()


# ── ED 1: source data ────────────────────────────────────────────────────────
def test_ed01_writes_the_vote_table_to_the_figure_source_data(tmp_path, monkeypatch):
    ed01 = _load(ED01)
    monkeypatch.setattr(ed01, "fig_dir", lambda scope="": str(tmp_path / "main"))
    monkeypatch.setattr(ed01, "_OUT", str(tmp_path / "run"))
    df = pd.DataFrame({"wb_a3": ["AAA"], "mode_votes": [3]})
    ed01.write_outputs(df)
    out = tmp_path / "run" / "07_figures" / "source_data" / ed01.OUT_CSV_NAME
    assert pd.read_csv(out).equals(df)
    assert not (tmp_path / "main").exists()


# ── ED 5: model tests and the built-form control ─────────────────────────────
CLIMATES = ["A_Tropical", "B_Arid", "C_Temperate", "D_Cold", "E_Polar"]


def _ed05_master(n=120, seed=3):
    rng = np.random.default_rng(seed)
    urban = rng.uniform(10, 95, n)
    return pd.DataFrame({
        "wb_a3": [f"C{i:03d}" for i in range(n)], "in_main_set": True,
        "u_norm": 0.3 + 0.006 * urban + rng.normal(scale=0.15, size=n),
        "obs_baseline": rng.uniform(0.01, 0.3, n),
        "income_group": [INCOME_ORDER[i % 4] for i in range(n)],
        "climate_zone": [CLIMATES[(i // 4) % 5] for i in range(n)],
        "urban_pct_2024": urban})


def _wsf3d_wide(pb, seed=11):
    """WSF3D zonal table in the wide layout (one row per ADM0, density units)."""
    rng = np.random.default_rng(seed)
    n = len(pb)
    return pd.DataFrame({
        "wb_a3": pb["wb_a3"], "n_cells": rng.integers(50, 5000, n),
        "WSF3D_BV_density_m3_per_m2": np.exp(rng.normal(-2.0, 0.6, n)
                                             + 0.01 * pb["urban_pct_2024"].to_numpy()),
        "WSF3D_BF": rng.uniform(0.01, 0.3, n), "WSF3D_BH_m": rng.uniform(3, 12, n)})


class TestEd05:

    def test_model_tests_are_the_overall_ols_f_tests(self, tmp_path):
        ed05 = _load(ED05)
        pb = _ed05_master()
        out = tmp_path / "ed05_model_tests.csv"
        ed05.deposit_model_tests(pb, out)
        got = pd.read_csv(out).set_index("model")
        un = pb["u_norm"].to_numpy(float)
        for model, design in (("A_builtup_level", ed05._design),
                              ("B_urban_pop_share", ed05._design_rate)):
            fit = sm.OLS(un, design(pb)[0]).fit()
            row = got.loc[model]
            assert row["F"] == pytest.approx(fit.fvalue)
            assert (row["df1"], row["df2"]) == (fit.df_model, fit.df_resid)
            assert row["P"] == pytest.approx(fit.f_pvalue)
            assert row["R2"] == pytest.approx(fit.rsquared)
            assert row["n"] == len(pb)

    def test_builtform_reads_the_wide_density_table(self, tmp_path, monkeypatch):
        ed05 = _load(ED05)
        pb = _ed05_master()
        zonal = tmp_path / "building_volume_by_country.csv"
        _wsf3d_wide(pb).to_csv(zonal, index=False)
        monkeypatch.setattr(ed05, "WSF3D_ZONAL", zonal)
        d = ed05._load_builtform(pb)
        assert len(d) == len(pb)
        assert {"WSF3D_BV_density_m3_per_m2", "WSF3D_BF", "WSF3D_BH_m"} <= set(d.columns)

    def test_old_long_layout_is_rejected(self, tmp_path, monkeypatch):
        ed05 = _load(ED05)
        pb = _ed05_master()
        long = pd.DataFrame({"wb_a3": pb["wb_a3"], "variable": "WSF3D_BV",
                             "value_mean": 800.0})
        zonal = tmp_path / "building_volume_by_country.csv"
        long.to_csv(zonal, index=False)
        monkeypatch.setattr(ed05, "WSF3D_ZONAL", zonal)
        with pytest.raises(ValueError, match="WSF3D_BV_density_m3_per_m2"):
            ed05._load_builtform(pb)

    def test_country_without_builtform_values_stops_the_run(self, tmp_path, monkeypatch):
        ed05 = _load(ED05)
        pb = _ed05_master()
        zonal = tmp_path / "building_volume_by_country.csv"
        _wsf3d_wide(pb).iloc[1:].to_csv(zonal, index=False)       # drops C000
        monkeypatch.setattr(ed05, "WSF3D_ZONAL", zonal)
        with pytest.raises(ValueError, match="C000"):
            ed05._load_builtform(pb)

    def test_builtform_deposit_has_density_medians_and_the_hc3_wald_test(
            self, tmp_path, monkeypatch):
        ed05 = _load(ED05)
        pb = _ed05_master()
        wide = _wsf3d_wide(pb)
        zonal = tmp_path / "building_volume_by_country.csv"
        wide.to_csv(zonal, index=False)
        monkeypatch.setattr(ed05, "WSF3D_ZONAL", zonal)
        ed05.deposit_builtform_robustness(pb, tmp_path / "bf.csv")
        rows = pd.read_csv(tmp_path / "bf.csv").set_index("quantity")["value"]
        trop = (pb["climate_zone"] == "A_Tropical").to_numpy()
        bv = wide["WSF3D_BV_density_m3_per_m2"].to_numpy()
        assert rows["trop_BV_median"] == round(float(np.median(bv[trop])), 3)
        assert rows["other_BV_median"] == round(float(np.median(bv[~trop])), 3)

        def z(s):
            return (s - s.mean()) / s.std()
        clim = pb["climate_zone"].replace({"E_Polar": "D_Cold"})
        inc = pd.get_dummies(pd.Categorical(pb["income_group"], INCOME_ORDER),
                             prefix="inc", dtype=float).drop(columns=["inc_Low_income"])
        cl = pd.get_dummies(pd.Categorical(clim, CLIMATES[:4]), prefix="kg",
                            dtype=float).drop(columns=["kg_A_Tropical"])
        base = pd.concat([z(pb["urban_pct_2024"]).rename("rate_z"), inc, cl], axis=1)
        full = pd.concat([base, z(pd.Series(np.log(bv))).rename("form_z")], axis=1)
        un = pb["u_norm"].to_numpy(float)
        f1 = sm.OLS(un, sm.add_constant(full.astype(float))).fit(cov_type="HC3")
        # HC3 Wald F of the one added coefficient = its squared HC3 z, on F(1, df_resid)
        fval = float(f1.tvalues["form_z"]) ** 2
        pval = float(f_dist.sf(fval, 1, f1.df_resid))
        assert rows["wald_F_hc3"] == pytest.approx(round(fval, 3))
        assert rows["wald_F_hc3_p"] == pytest.approx(round(pval, 4))
        assert (rows["wald_F_hc3_df1"], rows["wald_F_hc3_df2"]) == (1, f1.df_resid)
        arid = sm.OLS(un, sm.add_constant(pd.concat([z(pd.Series(np.log(bv))).rename("form_z"),
                                                       inc, cl], axis=1).astype(float))
                      ).fit(cov_type="HC3")
        assert rows["arid_vs_tropical_p"] == pytest.approx(round(float(arid.pvalues["kg_B_Arid"]), 4))
