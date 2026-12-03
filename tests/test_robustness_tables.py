#!/usr/bin/env python3
"""
Robustness tables: ST1, ST4, ST20, ST22, the Africa Moran check and the ST5 ratios.

- The observed side reaches 2050 OBS_YEARS_TO_TARGET (31) years after the
  2019-centred 2018-2020 anchor (ST1 bootstrap, ST1 full-spread check, ST4,
  ST20; the ST2 flip-test scale; the ST22 severe rows keep the projection side
  at 30 years).
- The ST1 year bootstrap keeps every product in every replicate: each
  product is block-resampled within its own observed years, so GHSL's three
  epochs never drop out of the cross-product median.
- The ST22 script uses n_eff = n (1 - I) / (1 + I) with I read from the
  Moran's I output, keeps the point estimate k/n, and takes its counts from
  the country table, checked against HEADLINE_GATE.
- The Methods Africa Moran check uses Rc = obs_2050 / ssp_max of the country
  table for every African country.
- The ST4 summary qualifiers follow the computed numbers.

The scripts are imported, never run: tests call their functions on small
synthetic tables.

Supplementary Table 5 ratios:

- the growth ratio ('faster') is 1 / median(GR) over the countries with a
  defined GR (GR = slope_fut / slope_obs). A country with zero projected growth
  has GR = 0 and must be counted; only a country whose GR is undefined (no
  observed growth) drops out, and the number of countries used is reported
- the area-weighted baseline ratio must remap the trajectory anchor codes
  (ADO/DRC/ROM/TMP) to the country table's WB codes before land area is merged,
  and a main-set country without a land area must stop the run
"""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = (Path(__file__).resolve().parent.parent
           / "08_tables")

HORIZON = 31.0               # 2050 - 2019 (centre of the 2018-2020 anchor)

SLOPE, LEVEL = 0.002, 0.10   # synthetic linear series u(y) = LEVEL + SLOPE (y - 2019)

PRODUCTS = ["C3S", "GHSL", "GISA", "GISD30", "GLCFCS", "WSF_1985_2015"]

OWN_YEARS = {"C3S": range(2010, 2021), "GHSL": (2010, 2015, 2020),
             "GISA": range(2010, 2021), "GISD30": range(2010, 2021),
             "GLCFCS": range(2010, 2021), "WSF_1985_2015": range(2010, 2016)}

_CACHE: dict = {}


def _load(name: str):
    """Import one script once; undo any PROJ_OUT_ROOT default it sets."""
    if name in _CACHE:
        return _CACHE[name]
    before = os.environ.get("PROJ_OUT_ROOT")
    spec = importlib.util.spec_from_file_location(f"robustness_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod   # register before exec (Python 3.13 dataclass rule)
    try:
        spec.loader.exec_module(mod)
    finally:
        if before is None:
            os.environ.pop("PROJ_OUT_ROOT", None)
        else:
            os.environ["PROJ_OUT_ROOT"] = before
    _CACHE[name] = mod
    return mod


def _u(year: float) -> float:
    return LEVEL + SLOPE * (year - 2019)


def _current(wb: str = "AAA", years=OWN_YEARS) -> pd.DataFrame:
    """Linear CURRENT table: the 2018-2020 mean is LEVEL (centred on 2019)."""
    rows = [{"product": p, "wb_a3": wb, "year": y, "u_mean_area": _u(y),
             "urban_area_km2": 1000 * _u(y)}
            for p, ys in years.items() for y in ys]
    return pd.DataFrame(rows)


def _future(wb: str = "AAA", families=("CHEN", "HE")) -> pd.DataFrame:
    rows = [{"product": f"{fam}_{s}", "family": fam, "ssp": s, "wb_a3": wb,
             "year": 2050, "u_mean_area": 0.1 + 0.01 * k}
            for fam in families for k, s in enumerate(
                ["SSP1", "SSP2", "SSP3", "SSP4", "SSP5"])]
    return pd.DataFrame(rows)


# ── 31-year observed horizon ─────────────────────────────────────────────────
class TestObservedHorizon:

    def test_st01_point_estimate_reaches_2050(self):
        st01 = _load("01_st01_classification_bootstrap")
        assert st01.HORIZON_YEARS == HORIZON
        pt = st01.point_estimate(_current(), _future())
        assert pt["obs_2050"].iloc[0] == pytest.approx(_u(2050))
        assert pt["obs_2050"].iloc[0] != pytest.approx(_u(2049))

    def test_st01_spread_per_product_value_reaches_2050(self):
        st01_spread = _load("12_st01_full_spread")
        op = st01_spread.product_obs_2050(_current()).set_index("product")["obs50"]
        assert "WSF_1985_2015" not in op.index                 # no 2018-2020 anchor
        for p in ("C3S", "GISA", "GISD30", "GLCFCS"):
            assert op[p] == pytest.approx(_u(2050))
        # GHSL's only anchor year is 2020; the 2018-2020 window centre still sets 31 years
        assert op["GHSL"] == pytest.approx(_u(2020) + SLOPE * HORIZON)

    def test_st04_extent_and_fraction_reach_2050(self):
        st04 = _load("04_st04_demand_allocation")
        obs = st04.obs_b_style(_current(), "u_mean_area", clip0=False)
        assert obs["y2050"].iloc[0] == pytest.approx(_u(2050))

    def test_st20_classification_reaches_2050(self):
        st20 = _load("11_st20_leave_product_out")
        res = st20.classify(_current(), _future())
        assert res["obs_2050"].iloc[0] == pytest.approx(_u(2050))

    def test_st02_composition_diagnostic_uses_annual_products_only(self, capsys):
        """GISD30 has epoch years only (2015, 2020): it must not enter the
        2015->2016 annual-product step, or the median changes membership."""
        st02 = _load("02_st02_backtest")
        y15 = {"C3S": 0.10, "GISA": 0.12, "GLCFCS": 0.14, "GISD30": 0.50,
               "WSF_1985_2015": 0.12, "GHSL": 0.12}
        y16 = {"C3S": 0.11, "GISA": 0.13, "GLCFCS": 0.15}
        rows = ([{"wb_a3": "AAA", "product": p, "year": 2015, "u_mean_area": v}
                 for p, v in y15.items()]
                + [{"wb_a3": "AAA", "product": p, "year": 2016, "u_mean_area": v}
                   for p, v in y16.items()])
        st02.composition_diagnostics(pd.DataFrame(rows), {"AAA"})
        out = capsys.readouterr().out
        assert "C3S/GISA/GLCFCS only +1.0000 pp" in out
        assert "WSF_1985_2015: median offset +0.0000 pp" in out

    def test_st02_flip_test_scales_to_the_31_year_horizon(self):
        st02 = _load("02_st02_backtest")
        rows = [{"design": d, "variant": "median_series", "beyond_high": True,
                 "within": False, "err_final_pp": 0.1, "obs_2050": 0.3,
                 "ssp_max": 0.2} for d in st02.DESIGNS]
        ft = st02.flip_test(pd.DataFrame(rows)).set_index("design")
        for d, spec in st02.DESIGNS.items():
            assert ft.loc[d, "scale"] == pytest.approx(HORIZON / (spec["hold"][1] - spec["t0"]))

    def test_st22_severe_rule_uses_31_years_observed_and_30_forecast(self):
        st22 = _load("13_st22_effective_n_wilson")
        # observation-based 2050 = 0.10 + 0.01 * 31 = 0.41; projected 2050 = 0.053 + 0.005 * 30 = 0.203
        # capture 0.203 / 0.41 = 0.495 -> severe (observed side at 30 years: 0.508 -> not)
        b = pd.DataFrame({"obs_baseline": [0.10], "slope_obs": [0.01],
                          "fcast_baseline": [0.053], "slope_fut": [0.005],
                          "beyond_high": [True]})
        assert st22.severe_counts(b) == ((1, 1), (1, 1))
        # the projection side stays at 30 years: 0.053 + 0.005 * 31 = 0.208 would give 0.507
        b2 = b.assign(fcast_baseline=0.0555)       # 0.0555 + 0.15 = 0.2055 -> 0.501
        assert st22.severe_counts(b2) == ((0, 1), (0, 0))


# ── no product leaves an ST1 bootstrap replicate ─────────────────────────────
def _cube(slopes: dict) -> np.ndarray:
    """(1 country, 6 products, 11 years) cube with each product's own calendar."""
    st01 = _load("01_st01_classification_bootstrap")
    V = np.full((1, len(PRODUCTS), len(st01.YEARS)), np.nan)
    for j, p in enumerate(PRODUCTS):
        for y in OWN_YEARS[p]:
            V[0, j, y - 2010] = LEVEL + slopes[p] * (y - 2019)
    return V


class TestBootstrapKeepsEveryProduct:

    def test_block_draw_keeps_each_products_observation_count(self):
        st01 = _load("01_st01_classification_bootstrap")
        rng = np.random.default_rng(0)
        for _ in range(200):
            u = rng.random(st01.N_BLOCKS)
            assert list(st01.block_draw(3, u)) == [0, 1, 2]           # GHSL: one block
            six, eleven = st01.block_draw(6, u), st01.block_draw(11, u)
            assert len(six) == 6 and six.min() >= 0 and six.max() <= 5
            assert len(eleven) == 11 and eleven.min() >= 0 and eleven.max() <= 10
            blocks = eleven[:9].reshape(3, 3)                      # three whole blocks
            assert (np.diff(blocks, axis=1) == 1).all()

    def test_epoch_product_keeps_its_slope_in_every_replicate(self):
        st01 = _load("01_st01_classification_bootstrap")
        slopes = {p: 0.004 for p in PRODUCTS} | {"GHSL": 0.0}
        V = _cube(slopes)
        own = st01.own_year_positions(V)
        assert list(own[1]) == [0, 5, 10]
        rng = np.random.default_rng(1)
        for _ in range(200):
            S = st01.resampled_slopes(V, own, rng.random(st01.N_BLOCKS))
            assert np.isfinite(S).all()
            assert S[0, 1] == pytest.approx(0.0)

    def test_a_shared_calendar_draw_drops_the_epoch_product(self):
        """Why each product needs its own draw: one calendar draw for all products
        leaves GHSL with fewer than 3 values in most replicates."""
        st01 = _load("01_st01_classification_bootstrap")
        V = _cube({p: 0.004 for p in PRODUCTS})
        rng = np.random.default_rng(2)
        starts = rng.integers(0, 9, size=(200, 4))
        pos = (starts[:, :, None] + np.arange(3)).reshape(200, -1)[:, :11]
        lost = sum(not np.isfinite(st01.ts_slopes_for_yearset(V, p)[0, 1]) for p in pos)
        assert lost > 100

    def test_year_only_bootstrap_never_drops_ghsl(self, monkeypatch):
        st01 = _load("01_st01_classification_bootstrap")
        monkeypatch.setattr(st01, "B", 40)
        # GHSL's low slope pulls the 6-product median to 0.002; without GHSL
        # the median would be 0.004 and the country would cross ssp_max.
        slopes = {"C3S": 0.0, "GHSL": 0.0, "GISA": 0.0, "GISD30": 0.004,
                  "GLCFCS": 0.004, "WSF_1985_2015": 0.004}
        V = _cube(slopes)
        A = np.full((1, len(PRODUCTS)), LEVEL)
        A[0, 5] = np.nan                                          # WSF has no anchor
        point = pd.DataFrame({"ssp_max": [LEVEL + 0.003 * HORIZON],
                              "ssp_min": [0.0], "slope_obs": [0.002],
                              "obs_baseline": [LEVEL], "is_africa": [False],
                              "pop_2050": [1.0]})
        rng = np.random.default_rng(3)
        res = st01.run_bootstrap(V, A, point, rng.integers(0, 6, size=(40, 6)),
                               rng.random((40, st01.N_BLOCKS)), "year_only")
        assert res["n_fallback_product_slope"] == 0
        assert res["n_above"].max() == 0


# ── ST22: effective n, fixed point estimate, counts from the country table ───
def _master(rows: list[dict]) -> pd.DataFrame:
    base = {"in_main_set": True, "is_africa": False, "beyond_high": False,
            "beyond_low": False, "within": True}
    return pd.DataFrame([base | r for r in rows])


class TestEffectiveN:

    def test_deflation_is_one_minus_i_over_one_plus_i(self):
        st22 = _load("13_st22_effective_n_wilson")
        frac = st22.effective_fraction(0.1859)
        assert frac == pytest.approx((1 - 0.1859) / (1 + 0.1859))
        assert 177 * frac == pytest.approx(121.5, abs=0.05)
        assert st22.effective_fraction(-0.05) == 1.0

    def test_point_estimate_is_kept_and_only_the_width_grows(self):
        st22 = _load("13_st22_effective_n_wilson")
        row = st22.interval_row("Africa", 41, 53, 149.0 / 177.0)
        assert row["share_pct"] == pytest.approx(100 * 41 / 53)
        # p stays k/n; rounding k * n_eff / n to a whole count (35) would give 64.40-87.99
        assert row["wilson_lo_effn"] == pytest.approx(63.21, abs=0.01)
        assert row["wilson_hi_effn"] == pytest.approx(87.17, abs=0.01)
        lo, hi = st22.wilson(41 / 53, 53 * 149.0 / 177.0)
        assert (100 * lo, 100 * hi) == pytest.approx((row["wilson_lo_effn"], row["wilson_hi_effn"]))
        assert row["halfwidth_inflation"] > 1

    def test_moran_i_is_read_from_the_moran_output(self, tmp_path):
        st22 = _load("13_st22_effective_n_wilson")
        csv = tmp_path / "table_st06_driver_diagnostics.csv"
        pd.DataFrame({"block": ["moran_resid", "moran_resid", "moran_raw_response"],
                      "quantity": ["I_knn5", "I_knn6", "I_knn6"],
                      "value": [0.1988, 0.1859, 0.3853]}).to_csv(csv, index=False)
        assert st22.read_moran_i(csv) == pytest.approx(0.1859)
        with pytest.raises(ValueError, match="I_knn7"):
            st22.read_moran_i(csv, k=7)
        with pytest.raises(FileNotFoundError, match="Moran"):
            st22.read_moran_i(tmp_path / "missing.csv")

    def test_counts_come_from_the_master_and_must_match_the_gate(self, monkeypatch):
        st22 = _load("13_st22_effective_n_wilson")
        b = _master([{"beyond_high": True, "within": False, "is_africa": True},
                     {"beyond_high": True, "within": False},
                     {"beyond_low": True, "within": False}, {}])
        counts = st22.headline_counts(b)
        assert counts == {"n": 4, "above": 2, "within": 1, "below": 1,
                          "africa_above": 1, "africa_n": 1}
        monkeypatch.setattr(st22.cfg, "HEADLINE_GATE", dict(counts))
        st22.check_gate(counts)
        monkeypatch.setattr(st22.cfg, "HEADLINE_GATE", dict(counts, above=3))
        with pytest.raises(SystemExit, match="VALIDATION GATE"):
            st22.check_gate(counts)

    def test_main_builds_the_table_from_master_and_moran_output(self, tmp_path, monkeypatch):
        st22 = _load("13_st22_effective_n_wilson")
        # 8 main-set countries: 6 above (2 African, all severe), 1 within, 1 below;
        # one row outside the main set that must be ignored
        rows = ([{"wb_a3": f"A{i}", "beyond_high": True, "within": False,
                  "is_africa": i < 2, "fcast_baseline": 0.053} for i in range(6)]
                + [{"wb_a3": "W0"}, {"wb_a3": "B0", "beyond_low": True, "within": False},
                   {"wb_a3": "X0", "in_main_set": False, "beyond_high": True,
                    "within": False, "fcast_baseline": 0.053}])
        master = _master(rows).fillna({"fcast_baseline": 0.30}).assign(
            obs_baseline=0.10, slope_obs=0.01, slope_fut=0.005)
        master.to_csv(tmp_path / "country_table.csv", index=False)
        pd.DataFrame({"block": ["moran_resid"], "quantity": ["I_knn6"],
                      "value": [0.25]}).to_csv(tmp_path / "moran.csv", index=False)
        monkeypatch.setattr(st22, "COUNTRY_TABLE_CSV", tmp_path / "country_table.csv")
        monkeypatch.setattr(st22, "MORAN_CSV", tmp_path / "moran.csv")
        monkeypatch.setattr(st22, "OUT_DIR", tmp_path / "si")
        out = tmp_path / "si" / "table_st22_effective_n_wilson.csv"
        monkeypatch.chdir(tmp_path)
        gate = {"n": 8, "above": 6, "within": 1, "below": 1,
                "africa_above": 2, "africa_n": 2}
        monkeypatch.setattr(st22.cfg, "HEADLINE_GATE", dict(gate, above=7))
        with pytest.raises(SystemExit, match="VALIDATION GATE"):
            st22.main()
        assert not out.exists()
        monkeypatch.setattr(st22.cfg, "HEADLINE_GATE", gate)
        st22.main()
        df = pd.read_csv(out)
        assert list(df["k"]) == [6, 6, 6, 2]
        assert list(df["n"]) == [8, 8, 6, 2]
        # (1 - 0.25) / (1 + 0.25) = 0.6 of each denominator
        assert list(df["n_eff"]) == pytest.approx([4.8, 4.8, 3.6, 1.2])
        assert list(df["share_pct"]) == pytest.approx([75.0, 75.0, 100.0, 100.0])


# ── Methods Africa Moran check uses the Rc of every African country ──────────
class TestAfricaRc:

    def test_rc_is_master_obs_2050_over_ssp_max(self):
        moran = _load("15_methods_africa_moran")
        master = _master([
            {"wb_a3": "CPV", "is_africa": True, "obs_2050": 0.20, "ssp_max": 0.022},
            {"wb_a3": "GNB", "is_africa": True, "obs_2050": 0.03, "ssp_max": 0.0152},
            {"wb_a3": "FRA", "obs_2050": 0.10, "ssp_max": 0.12},
            {"wb_a3": "XAF", "is_africa": True, "in_main_set": False,
             "obs_2050": 0.05, "ssp_max": 0.04}])
        m = moran.africa_rc(master)
        assert list(m["wb_a3"]) == ["CPV", "GNB"]
        assert np.allclose(m["Rc"], [0.20 / 0.022, 0.03 / 0.0152])
        assert np.allclose(m["y"], np.log2(m["Rc"]))

    def test_non_positive_rc_stops_instead_of_dropping_the_country(self):
        moran = _load("15_methods_africa_moran")
        master = _master([{"wb_a3": "CPV", "is_africa": True, "obs_2050": -0.01,
                           "ssp_max": 0.02}])
        with pytest.raises(ValueError, match="CPV"):
            moran.africa_rc(master)
        # a zero SSP upper bound gives an infinite Rc: stop too (log2 would be inf)
        master = _master([{"wb_a3": "GNB", "is_africa": True, "obs_2050": 0.03,
                           "ssp_max": 0.0}])
        with pytest.raises(ValueError, match="GNB"):
            moran.africa_rc(master)


# ── ST4 summary wording follows the numbers ──────────────────────────────────
class TestSummaryWording:

    def test_share_words(self):
        st04 = _load("04_st04_demand_allocation")
        assert st04.share_word(0.4979) == "about half"
        assert st04.share_word(0.77) == "most"
        assert st04.share_word(0.30) == "a minority"
REPO = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(REPO / "src"))

SCRIPT = REPO / "08_tables" / "05_st05_ratios_by_group.py"

GROUP_COLUMNS = ["group", "n", "larger_baseline", "larger_baseline_aw",
                 "larger_2050", "faster", "n_faster"]


def _load_ratios(name="compute_ratios_under_test"):
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # register before exec (Python 3.13 dataclass rule)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cr():
    return _load_ratios()


def _country(code, slope_obs, slope_fut, *, obs=0.20, fcast=0.10, africa=False,
             income="Low_income", climate="A_Tropical", main_set=True):
    """One country_table row, with GR built as 01_projection_vs_observation builds it (NaN if slope_obs ~ 0)."""
    gr = slope_fut / slope_obs if abs(slope_obs) > 1e-8 else np.nan
    return {"wb_a3": code, "in_main_set": main_set, "is_africa": africa,
            "income_group": income, "climate_zone": climate,
            "obs_baseline": obs, "fcast_baseline": fcast,
            "obs_2050": 2 * obs, "ssp_med": 2 * fcast,
            "slope_obs": slope_obs, "slope_fut": slope_fut, "GR": gr,
            "land_area_km2": 1000.0}


def _write_inputs(tmp_path, master_rows, areas):
    """country_table.csv (no land area) + a trajectory CSV keyed on trajectory codes."""
    master = tmp_path / "country_table.csv"
    traj = tmp_path / "urban_land_observed.csv"
    pd.DataFrame(master_rows).drop(columns="land_area_km2").to_csv(master, index=False)
    pd.DataFrame([{"product": p, "wb_a3": code, "year": y,
                   "u_mean_area": 0.1, "land_area_km2": area}
                  for code, area in areas
                  for p in ("GHSL", "GISA") for y in (2019, 2020)]).to_csv(traj, index=False)
    return master, traj


# ── Growth ratio: 1 / median(GR), zero-projected-growth countries kept ─────────
class TestGrowthRatio:

    def _frame(self):
        # GR = 0.5, 0, 0, 0.25, 1  ->  median 0.25  ->  growth ratio 4
        return pd.DataFrame([
            _country("AAA", 0.002, 0.001),
            _country("BBB", 0.002, 0.0),      # zero projected growth: GR = 0, kept
            _country("CCC", 0.001, 0.0),      # zero projected growth: GR = 0, kept
            _country("DDD", 0.004, 0.001),
            _country("EEE", 0.001, 0.001),
        ])

    def test_zero_forecast_growth_countries_are_kept(self, cr):
        r = cr.ratios(self._frame())
        assert r["faster"] == pytest.approx(4.0)
        assert r["n_faster"] == 5

    def test_undefined_gr_is_left_out_and_counted(self, cr):
        df = pd.concat([self._frame(), pd.DataFrame([_country("STP", 0.0, 0.001)])],
                       ignore_index=True)
        r = cr.ratios(df)
        assert (r["n"], r["n_faster"]) == (6, 5)
        assert r["faster"] == pytest.approx(4.0)

    def test_growth_ratio_is_the_inverse_of_the_median_gr(self, cr):
        rng = np.random.default_rng(7)
        slope_obs = rng.uniform(1e-4, 3e-3, 41)
        slope_fut = np.where(rng.random(41) < 0.3, 0.0, rng.uniform(0, 3e-3, 41))
        df = pd.DataFrame([_country(f"C{i:02d}", so, sf)
                           for i, (so, sf) in enumerate(zip(slope_obs, slope_fut))])
        r = cr.ratios(df)
        assert r["faster"] == pytest.approx(1 / df.GR.median(), abs=5e-4)
        assert r["n_faster"] == 41

    def test_a_median_gr_of_zero_gives_an_infinite_ratio(self, cr):
        df = pd.DataFrame([_country("AAA", 0.002, 0.0), _country("BBB", 0.002, 0.0),
                           _country("CCC", 0.002, 0.001)])
        r = cr.ratios(df)
        assert np.isinf(r["faster"]) and r["n_faster"] == 3

    def test_a_group_without_a_defined_gr_gives_nan(self, cr):
        r = cr.ratios(pd.DataFrame([_country("STP", 0.0, 0.001)]))
        assert np.isnan(r["faster"]) and r["n_faster"] == 0

    def test_group_tables_keep_their_columns_and_add_the_count(self, cr):
        t = cr._table(self._frame(), "group", [("All", self._frame())])
        assert list(t.columns) == GROUP_COLUMNS
        assert t.n_faster.tolist() == [5]


# ── Land area: remap trajectory codes before the merge, never drop silently ──
class TestLandAreaMerge:

    # country table (WB) code -> trajectory (anchor) code
    CODES = {"AND": "ADO", "COD": "DRC", "ROU": "ROM", "TLS": "TMP", "USA": "USA"}

    def _inputs(self, tmp_path, extra_rows=(), extra_areas=()):
        # obs/fcast = 1..5 and land area = 1000..5000 for the five countries
        rows = [_country(code, 0.002, 0.001, obs=0.1 * (i + 1), fcast=0.1)
                for i, code in enumerate(self.CODES)]
        areas = [(traj, 1000.0 * (i + 1)) for i, traj in enumerate(self.CODES.values())]
        return _write_inputs(tmp_path, rows + list(extra_rows), areas + list(extra_areas))

    def _patch(self, cr, monkeypatch, master, traj):
        monkeypatch.setattr(cr, "COUNTRY_TABLE_CSV", master)
        monkeypatch.setattr(cr, "TRAJ_CUR", traj)

    def test_anchor_codes_are_remapped_before_the_merge(self, cr, tmp_path, monkeypatch):
        self._patch(cr, monkeypatch, *self._inputs(tmp_path))
        area = cr.load().set_index("wb_a3").land_area_km2
        assert area.to_dict() == {"AND": 1000.0, "COD": 2000.0, "ROU": 3000.0,
                                  "TLS": 4000.0, "USA": 5000.0}

    def test_area_weighted_ratio_counts_every_country(self, cr, tmp_path, monkeypatch):
        self._patch(cr, monkeypatch, *self._inputs(tmp_path))
        # sum(obs * area) / sum(fcast * area) = 0.1*55000 / (0.1*15000); USA alone = 5
        assert cr.ratios(cr.load())["larger_baseline_aw"] == pytest.approx(55 / 15, abs=5e-4)

    def test_a_main_set_country_without_land_area_stops_the_run(self, cr, tmp_path, monkeypatch):
        extra = [_country("XKX", 0.002, 0.001)]
        self._patch(cr, monkeypatch, *self._inputs(tmp_path, extra_rows=extra))
        with pytest.raises(ValueError, match="XKX"):
            cr.load()

    def test_a_country_outside_main_set_may_lack_land_area(self, cr, tmp_path, monkeypatch):
        extra = [_country("ZZZ", 0.002, 0.001, main_set=False)]
        self._patch(cr, monkeypatch, *self._inputs(tmp_path, extra_rows=extra))
        assert sorted(cr.load().wb_a3) == sorted(self.CODES)

    def test_conflicting_land_areas_after_the_remap_stop_the_run(self, cr, tmp_path, monkeypatch):
        extra = [_country("PSE", 0.002, 0.001)]
        areas = [("WBG", 6000.0), ("PSE", 6100.0)]           # WBG -> PSE
        self._patch(cr, monkeypatch, *self._inputs(tmp_path, extra, areas))
        with pytest.raises(ValueError, match="PSE"):
            cr.load()


# ── Table legend: definition and countries used ──────────────────────────────
class TestTableLegend:

    def _combined(self):
        return pd.DataFrame([
            {"group": "Global", "n": 6, "n_faster": 5},
            {"group": "Africa", "n": 3, "n_faster": 2},
            {"group": "Non-Africa", "n": 3, "n_faster": 3},
        ])

    def test_legend_states_the_growth_ratio_definition(self, cr):
        text = cr.st5_legend(self._combined(), ["STP"])
        assert "1 / median" in text
        assert "GR = 0" in text            # zero projected growth is counted

    def test_legend_names_the_left_out_countries_and_counts(self, cr):
        text = cr.st5_legend(self._combined(), ["STP"])
        assert "STP" in text
        assert "5 of 6" in text and "2 of 3" in text
        assert "Non-Africa" not in text

    def test_legend_when_every_gr_is_defined(self, cr):
        combined = self._combined().assign(n_faster=lambda d: d.n)
        text = cr.st5_legend(combined, [])
        assert "every country" in text
        assert " of 6" not in text

    def test_markdown_keeps_the_docx_columns_and_carries_the_legend(self, cr):
        table = pd.DataFrame([{"group": "Global", "n": 6, "larger_baseline": 1.5,
                               "larger_baseline_aw": 1.4, "larger_2050": 1.3, "faster": 4.0,
                               "n_faster": 5}])
        empty = table.iloc[0:0]
        disp = cr.display_table(table, empty.rename(columns={"group": "income_group"}),
                                empty.rename(columns={"group": "climate_zone"}))
        md = cr.render_md(disp, cr.st5_legend(table, ["STP"]))
        assert md.startswith(cr.DOCX_TITLE)
        assert ("| Group | n | Baseline ratio | Aggregate baseline ratio | 2050 ratio "
                "| Growth ratio |") in md
        assert "| Global | 6 | 1.500 | 1.400 | 1.300 | 4.000 |" in md
        assert "5 of 6" in md


# ── End to end on a synthetic country table (main() writes only to tmp_path) ──
class TestMainOutputs:

    def test_main_writes_counts_and_the_legend(self, cr, tmp_path, monkeypatch):
        rows = [
            _country("ADO", 0.002, 0.001, africa=False, income="High_income", climate="C_Temperate"),
            _country("MLT", 0.001, 0.0, africa=False, income="High_income", climate="C_Temperate"),
            _country("KEN", 0.002, 0.0005, africa=True),
            _country("STP", 0.0, 0.001, africa=True),
            _country("RWA", 0.004, 0.001, africa=True),
        ]
        rows[0]["wb_a3"] = "AND"
        master, traj = _write_inputs(tmp_path, rows, [("ADO", 468.0), ("MLT", 316.0),
                                                      ("KEN", 5.8e5), ("STP", 964.0),
                                                      ("RWA", 2.6e4)])
        out = tmp_path / "out"
        monkeypatch.setattr(cr, "COUNTRY_TABLE_CSV", master)
        monkeypatch.setattr(cr, "TRAJ_CUR", traj)
        monkeypatch.setattr(cr, "OUT_DIR", out)
        cr.main()

        region = pd.read_csv(out / "table_st05_ratios_by_region.csv")
        assert list(region.columns) == GROUP_COLUMNS
        glob = region.set_index("group").loc["Global"]
        assert (glob.n, glob.n_faster) == (5, 4)
        # GR = 0.5, 0, 0.25, 0.25 (STP undefined) -> median 0.25 -> 4. Taking
        # median(slope_obs / slope_fut) with 0 -> NaN would drop MLT, keep STP as 0 and give 3.
        assert glob.faster == pytest.approx(4.0)
        combined = pd.read_csv(out / "table_st05_ratios_by_group.csv")
        assert list(combined.columns) == GROUP_COLUMNS
        md = (out / "table_st05_ratios_by_group.md").read_text()
        assert "1 / median" in md and "STP" in md and "4 of 5" in md
        # the Supplementary Data workbook is built from the CSV by
        # 09_supplementary_data/01_build_workbooks.py
        assert not (out / "xlsx").exists()
