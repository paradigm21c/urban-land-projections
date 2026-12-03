#!/usr/bin/env python3
"""
ED 4 baseline calibration and the producers that re-fit its schemes.

- ED 4 isotonic calibration: no clip beyond the fit support. Outside
  [f_min, f_max] the map is shifted, iso(f_max) + (f - f_max) above and
  iso(f_min) + (f - f_min) below, so a country whose SSP endpoints lie
  outside the support keeps its SSP spread.
- ED 4 refits the global affine calibration with each continent left
  out, counts the countries above over all countries and over the
  held-out continent only (transfer test); the fits and the LOCO rows
  go to ed04_calibration_params.csv.

Every re-fit of the ED 4 calibration schemes uses one calibration target.

ED 4 fits forecast_2020 to the observed level in 2020, the projection baseline
year: the 2018-2020 anchor (centred on 2019) advanced one year along the
observed slope. The target, its one-year lead and the obs_2050 horizon guard
live in pipeline_config (observed_at_forecast_base, CALIB_LEAD_YEARS,
check_obs_2050_horizon), and the three producers that re-fit the same schemes
use them as well:

- ST3  08_tables/03_st03_calibration_survivors.py
       (compute_per_country: the irreducible-core roster)
- ST9  08_tables/07_st07_09_17_21_country_tables.py (render_st9_md: African
       countries above the range after a single global-affine recalibration)
- ST4  08_tables/04_st04_demand_allocation.py
       (irreducible_core: the roster re-derivation)

The toy country tables hold a perfect projection, so every scheme fitted to the 2020
level is the identity map, and put each SSP a quarter-year of observed growth
above or below the observation-based 2050 value. Fitting to the 2019-centred anchor
(a year early) lowers the calibrated SSPs by about one year of growth and
calls every country above the range, so the assertions fail with that
target. The scripts are imported, never run: no table is written.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from urban_land_projections import pipeline_config as cfg

REPO = Path(__file__).resolve().parent.parent

FIG_DIR = REPO / "07_figures"

ED04 = "ed04_baseline_calibration"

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


# ── ED 4: calibration ────────────────────────────────────────────────────────
EPS = 0.25 * 0.001                       # a quarter-year of the slowest growth

LEVELS = (0.05, 0.10, 0.20, 0.30, 0.45, 0.60, 0.75, 0.90)

SLOPES = (0.001, 0.002, 0.003, 0.004, 0.002, 0.003, 0.001, 0.003)


def _ed04_master(levels=LEVELS, slopes=SLOPES, ssp_offset=EPS, spread=0.0):
    """Main-analysis-set rows with a perfect projection on linear observed trajectories:
    forecast_2020 equals the observed 2020 level, so every scheme fitted to
    that level is the identity on its fit support. SSPk ends
    ssp_offset[i] + (k - 1) * spread above the observation-based 2050 value
    (anchor + OBS_YEARS_TO_TARGET years, as 01_country_table writes it)."""
    offsets = np.broadcast_to(ssp_offset, (len(levels),))
    rows = []
    for i, (level, s, off) in enumerate(zip(levels, slopes, offsets)):
        obs_baseline = level - s                         # 2018-2020 mean = 2019 value
        obs_2050 = obs_baseline + cfg.OBS_YEARS_TO_TARGET * s
        rows.append({"wb_a3": f"C{i}", "obs_baseline": obs_baseline, "slope_obs": s,
                     "obs_2050": obs_2050, "fcast_baseline": level, "slope_fut": s,
                     "income_group": ("Low_income", "High_income")[i % 2],
                     "pop_2050": 1e6 * (i + 1),
                     **{ssp: obs_2050 + off + k * spread for k, ssp in enumerate(SSPS)}})
    return pd.DataFrame(rows)


class TestEd04IsotonicContinuation:
    """The isotonic map is shifted, not clipped, outside its support."""

    F = np.array([0.10, 0.20, 0.30, 0.40])
    O = np.array([0.15, 0.10, 0.45, 0.50])           # first two pool to 0.125

    def test_inside_the_support_the_map_is_the_isotonic_fit(self):
        from sklearn.isotonic import IsotonicRegression
        iso = _load(ED04).fit_isotonic(self.F, self.O)
        x = np.array([0.10, 0.15, 0.25, 0.40])
        ref = IsotonicRegression().fit(self.F, self.O).predict(x)
        np.testing.assert_allclose(iso(x), ref, rtol=0, atol=1e-15)

    def test_above_the_support_the_map_is_shifted(self):
        iso = _load(ED04).fit_isotonic(self.F, self.O)
        x = np.array([0.45, 0.60])
        np.testing.assert_allclose(iso(x), 0.50 + (x - 0.40), rtol=0, atol=1e-15)

    def test_below_the_support_the_map_is_shifted(self):
        iso = _load(ED04).fit_isotonic(self.F, self.O)
        x = np.array([0.0, 0.05])
        np.testing.assert_allclose(iso(x), 0.125 + (x - 0.10), rtol=0, atol=1e-15)

    def test_map_is_finite_monotone_and_continuous(self):
        iso = _load(ED04).fit_isotonic(self.F, self.O)
        y = iso(np.linspace(-0.1, 0.8, 1801))
        assert np.isfinite(y).all()
        assert (np.diff(y) >= 0).all()
        for edge in (0.10, 0.40):
            lo, hi = iso(np.array([edge - 1e-12, edge + 1e-12]))
            assert hi - lo == pytest.approx(0.0, abs=1e-9)

    def test_ssp_spread_above_the_support_is_kept(self):
        """C7 (most urban, still growing) has every SSP endpoint above the
        largest forecast_2020 of the fit. A clip maps all five to iso(f_max),
        below its observation-based 2050 value: no spread, called above the range.
        The shift keeps the spread, and the SSPs end just above observed."""
        ed04 = _load(ED04)
        m = _ed04_master(spread=0.002)
        assert (m.loc[7, SSPS] > m["fcast_baseline"].max()).all()
        r = ed04.classify_scheme(m, "isotonic", ed04.fit_schemes(m))
        assert np.isfinite(r["ssp_max_cal"]).all()
        assert r["ssp_max_cal"][7] - r["ssp_min_cal"][7] == pytest.approx(4 * 0.002)
        assert r["n_above"] == 0

    def test_ssps_below_the_support_are_not_lifted(self):
        """C0 shrinks below the smallest forecast_2020; its SSPs end a
        quarter-year of growth below the observation-based 2050 value. A clip lifts
        them to iso(f_min) and hides the exceedance; the shift keeps it."""
        ed04 = _load(ED04)
        slopes = (-0.001,) + SLOPES[1:]
        offsets = [-EPS] + [EPS] * 7
        m = _ed04_master(slopes=slopes, ssp_offset=offsets)
        assert (m.loc[0, SSPS] < m["fcast_baseline"].min()).all()
        r = ed04.classify_scheme(m, "isotonic", ed04.fit_schemes(m))
        assert r["above_cal"].tolist() == [True] + [False] * 7

    def test_fit_support_is_recorded(self):
        ed04 = _load(ED04)
        m = _ed04_master()
        params = ed04.fit_schemes(m)
        assert params["isotonic_support"] == (min(LEVELS), max(LEVELS))


# Continents: the country table's is_africa flag for Africa, the script's table for
# every other country.
LOCO_COUNTRIES = {"NGA": "Africa", "KEN": "Africa", "EGY": "Africa",
                  "CHN": "Asia", "IND": "Asia", "JPN": "Asia",
                  "FRA": "Europe", "DEU": "Europe", "XKX": "Europe",
                  "USA": "North America", "MEX": "North America",
                  "BRA": "South America", "ARG": "South America",
                  "AUS": "Oceania"}


def _loco_master(codes=tuple(LOCO_COUNTRIES)):
    """Countries on several continents; projections biased by a code-dependent
    factor so that refits on different subsets differ."""
    rng = np.random.default_rng(7)
    n = len(codes)
    level = rng.uniform(0.02, 0.6, n)
    slope = rng.uniform(0.0005, 0.004, n)
    obs_baseline = level - slope
    obs_2050 = obs_baseline + cfg.OBS_YEARS_TO_TARGET * slope
    fcast = level * rng.uniform(0.6, 1.1, n)
    m = pd.DataFrame({"wb_a3": list(codes),
                      "is_africa": [LOCO_COUNTRIES.get(c) == "Africa" for c in codes],
                      "obs_baseline": obs_baseline, "slope_obs": slope,
                      "obs_2050": obs_2050, "fcast_baseline": fcast,
                      "slope_fut": slope * 0.8,
                      "income_group": [INCOME_ORDER[i % 4] for i in range(n)],
                      "pop_2050": rng.uniform(1e6, 1e8, n)})
    for k, ssp in enumerate(SSPS):
        m[ssp] = fcast + slope * 0.8 * cfg.FCAST_YEARS_TO_TARGET * (0.9 + 0.05 * k)
    return m


class TestEd04LeaveOneContinentOut:
    """Global affine refits with each continent left out."""

    def test_continents_from_is_africa_and_the_table(self):
        ed04 = _load(ED04)
        got = ed04.country_continents(_loco_master())
        assert got.tolist() == list(LOCO_COUNTRIES.values())

    def test_country_without_a_continent_stops_the_run(self):
        ed04 = _load(ED04)
        with pytest.raises(ValueError, match="ZZZ"):
            ed04.country_continents(_loco_master(tuple(LOCO_COUNTRIES) + ("ZZZ",)))

    def test_no_continent_left_out_reproduces_the_global_fit(self):
        ed04 = _load(ED04)
        m = _loco_master()
        params = ed04.fit_schemes(m)
        loco = ed04.leave_one_continent_out(m, params).set_index("left_out")
        assert (loco.loc["none", "alpha"], loco.loc["none", "beta"]) == params["global"]
        full = ed04.classify_scheme(m, "global", params)
        assert loco.loc["none", "n_fit"] == len(m)
        assert loco.loc["none", "n_above"] == full["n_above"]
        assert loco.loc["none", "pop_above_B"] == pytest.approx(full["pop_above"] / 1e9)
        assert loco.loc["none", ["n_heldout", "n_heldout_above",
                                 "n_heldout_above_full_fit"]].isna().all()

    def test_each_refit_leaves_out_one_continent_and_scores_every_country(self):
        ed04 = _load(ED04)
        m = _loco_master()
        params = ed04.fit_schemes(m)
        loco = ed04.leave_one_continent_out(m, params).set_index("left_out")
        continents = pd.Series(LOCO_COUNTRIES)
        assert sorted(loco.index) == sorted(set(continents)) + ["none"]
        target = cfg.observed_at_forecast_base(m)
        for cont in set(continents):
            keep = (continents != cont).to_numpy()
            a, b = ed04.fit_global_affine(m["fcast_baseline"].to_numpy()[keep], target[keep])
            assert loco.loc[cont, "n_fit"] == keep.sum()
            assert loco.loc[cont, "alpha"] == pytest.approx(a, abs=1e-15)
            assert loco.loc[cont, "beta"] == pytest.approx(b, abs=1e-15)
            refit = ed04.classify_scheme(m, "global", {**params, "global": (a, b)})
            assert loco.loc[cont, "n_above"] == refit["n_above"]
            assert loco.loc[cont, "share_above_pct"] == pytest.approx(
                100 * refit["n_above"] / len(m))
            # transfer test: the held-out continent, classified without its own data
            held = ~keep
            assert loco.loc[cont, "n_heldout"] == held.sum()
            assert loco.loc[cont, "n_heldout_above"] == refit["above_cal"][held].sum()
            full = ed04.classify_scheme(m, "global", params)["above_cal"]
            assert loco.loc[cont, "n_heldout_above_full_fit"] == full[held].sum()

    def test_params_table_lists_every_fit(self):
        ed04 = _load(ED04)
        m = _loco_master()
        params = ed04.fit_schemes(m)
        loco = ed04.leave_one_continent_out(m, params)
        tab = ed04.calibration_params(m, params, loco)
        glob = tab[(tab["scheme"] == "global") & (tab["left_out"] == "none")]
        assert (glob["alpha"].item(), glob["beta"].item()) == params["global"]
        inc = tab[tab["scheme"] == "income"].set_index("group")
        assert sorted(inc.index) == sorted(params["income"])
        for group, (a, b) in params["income"].items():
            assert (inc.loc[group, "alpha"], inc.loc[group, "beta"]) == (a, b)
            assert inc.loc[group, "n_fit"] == (m["income_group"] == group).sum()
        iso = tab[tab["scheme"] == "isotonic"]
        assert (iso["support_min"].item(), iso["support_max"].item()) == \
            params["isotonic_support"]
        loco_rows = tab[(tab["scheme"] == "global") & (tab["left_out"] != "none")]
        assert len(loco_rows) == len(set(LOCO_COUNTRIES.values()))
        assert loco_rows["n_heldout"].sum() == len(m)
        assert {"n_heldout_above", "n_heldout_above_full_fit"} <= set(tab.columns)

    def test_every_main_set_country_has_a_continent(self):
        master = Path(cfg.OUT_ROOT) / "06_country_table" / "country_table.csv"
        if not master.is_file():
            pytest.skip("country_table.csv not available")
        m = pd.read_csv(master)
        b = m[m["in_main_set"]].reset_index(drop=True)
        cont = _load(ED04).country_continents(b)
        assert cont.notna().all()
        assert (cont == "Africa").sum() == b["is_africa"].astype(bool).sum()

sys.path.insert(0, str(REPO / "src"))

ED04_TARGET = REPO / "07_figures" / "ed04_baseline_calibration.py"

SI_TABLES = REPO / "08_tables"

ST03 = REPO / "08_tables" / "03_st03_calibration_survivors.py"

ST_TABLES = REPO / "08_tables" / "07_st07_09_17_21_country_tables.py"

ST04 = REPO / "08_tables" / "04_st04_demand_allocation.py"

SCHEMES = ("global", "income", "isotonic")

CODES = [f"C{i}" for i in range(8)]

AFRICA = {"C0", "C1", "C2", "C3"}

MIXED = [+EPS, -EPS] * 4           # odd countries end above every SSP

ABOVE_MIXED = {"C1", "C3", "C5", "C7"}

RECAL_ROW = "| Above the SSP range after a single global-affine recalibration |"


def _load_target(name, path):
    """Import a script by path (cached) without running main()."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod  # register before exec (Python 3.13 dataclass rule)
        spec.loader.exec_module(mod)
    return sys.modules[name]


def _master(ssp_offset):
    """Main-analysis-set country-table rows with a perfect projection (projection =
    observation in every year) on linear observed trajectories, as in the ED 4 test of
    test_horizon_2050.py. Every SSP ends ssp_offset (one value, or one per
    country) above the observation-based 2050 value, and obs_2050 = anchor + 31 years
    as 01_country_table writes it. Two income groups of four countries; the
    first four are African. The most urban country shrinks slowly, so every
    2050 SSP value stays inside the range of 2020 levels the isotonic fit is
    trained on."""
    level_2020 = (0.05, 0.10, 0.20, 0.30, 0.45, 0.60, 0.75, 0.90)
    slope = (0.001, 0.002, 0.003, 0.004, 0.002, 0.003, 0.001, -0.001)
    offsets = np.broadcast_to(ssp_offset, (len(level_2020),))
    rows = []
    for code, level, s, off in zip(CODES, level_2020, slope, offsets):
        obs_baseline = level - s                # 2018-2020 mean = 2019 value
        obs_2050 = obs_baseline + 31 * s        # = the 2050 value
        ssp = obs_2050 + off
        african = code in AFRICA
        rows.append({
            "wb_a3": code, "in_main_set": True, "country_name": f"Country {code}",
            "income_group": ("Low_income", "High_income")[int(code[1]) % 2],
            "urban_group": "Low_urban", "climate_zone": "A_Tropical",
            "is_africa": african, "pop_2050": 1e6,
            "obs_baseline": obs_baseline, "slope_obs": s, "obs_2050": obs_2050,
            "fcast_baseline": level, "slope_fut": s, "u_norm": level / obs_baseline,
            **{c: ssp for c in SSPS}, "ssp_min": ssp, "ssp_max": ssp,
            "beyond_high": obs_2050 > ssp, "beyond_low": obs_2050 < ssp,
            "ssp_range_status": (("beyond" if obs_2050 > ssp else "below")
                         if african else None),
        })
    return pd.DataFrame(rows)


def _stale(master):
    """The same country table with a 30-year obs_2050 (one year short of 2050)."""
    return master.assign(obs_2050=master["obs_baseline"] + 30 * master["slope_obs"])


# ── pipeline_config: target, lead and horizon guard ─────────────────────────
class TestConfigHelpers:

    def test_lead_is_one_year(self):
        assert cfg.CALIB_LEAD_YEARS == cfg.OBS_YEARS_TO_TARGET - cfg.FCAST_YEARS_TO_TARGET
        assert cfg.CALIB_LEAD_YEARS == 1.0

    def test_target_is_obs_baseline_plus_one_year_of_slope(self):
        m = _master(0.0)
        got = cfg.observed_at_forecast_base(m)
        assert isinstance(got, np.ndarray)
        np.testing.assert_allclose(got, m["obs_baseline"] + m["slope_obs"],
                                   rtol=0, atol=1e-15)
        # a perfect projection: the observed 2020 level equals forecast_2020
        np.testing.assert_allclose(got, m["fcast_baseline"], rtol=0, atol=1e-12)

    def test_guard_accepts_the_31_year_master(self):
        assert cfg.check_obs_2050_horizon(_master(0.0)) is None

    def test_guard_rejects_a_30_year_master(self):
        with pytest.raises(ValueError, match="rebuild country_table") as err:
            cfg.check_obs_2050_horizon(_stale(_master(0.0)))
        assert "8/8" in str(err.value)

    def test_guard_rejects_a_missing_obs_2050(self):
        m = _master(0.0)
        gap = m.assign(obs_2050=m["obs_2050"].where(m["wb_a3"] != "C2"))
        with pytest.raises(ValueError, match=r"1/8 .*C2"):
            cfg.check_obs_2050_horizon(gap)

    def test_ed04_keeps_the_helper_names(self):
        ed04 = _load_target("calib_target_ed04", ED04_TARGET)
        assert ed04.observed_at_forecast_base is cfg.observed_at_forecast_base
        assert ed04.check_obs_2050_horizon is cfg.check_obs_2050_horizon


# ── ST3: irreducible-core roster ─────────────────────────────────────────────
class TestSt03IrreducibleCore:

    @staticmethod
    def _per_country(master):
        return _load_target("calib_target_st03", ST03).compute_per_country(master)

    def test_ssps_just_above_the_2050_value_leave_no_core(self):
        out = self._per_country(_master(+EPS))
        for s in SCHEMES:
            assert not out[f"above_{s}"].any(), s
            np.testing.assert_allclose(out[f"residual_{s}_pp"], -EPS * 100,
                                       rtol=0, atol=1e-9, err_msg=s)
        assert not out["irreducible"].any()

    def test_ssps_just_below_the_2050_value_keep_every_country(self):
        out = self._per_country(_master(-EPS))
        assert out["irreducible"].all()
        np.testing.assert_allclose(out["gap_min_pp"], EPS * 100, rtol=0, atol=1e-9)

    def test_roster_lists_the_countries_above_under_every_scheme(self):
        st03 = _load_target("calib_target_st03", ST03)
        roster = st03.build_roster(st03.compute_per_country(_master(MIXED)))
        assert set(roster["iso3"]) == ABOVE_MIXED

    def test_stale_master_is_rejected(self):
        with pytest.raises(ValueError, match="rebuild country_table"):
            self._per_country(_stale(_master(+EPS)))


# ── ST9: Africa after a single global-affine recalibration ──────────────────
class TestSt09Recalibration:

    @staticmethod
    def _recal_row(master, tmp_path, monkeypatch):
        mod = _load_target("calib_target_st_tables", ST_TABLES)
        path = tmp_path / "country_table.csv"
        master.to_csv(path, index=False)
        monkeypatch.setattr(mod, "COUNTRY_TABLE_CSV", path)
        md = mod.render_st9_md(mod.load_main_set())
        return next(line for line in md.splitlines() if line.startswith(RECAL_ROW))

    @pytest.mark.parametrize("offset, expected", [(+EPS, "0 of 4"),
                                                  (-EPS, "4 of 4"),
                                                  (MIXED, "2 of 4")])
    def test_african_countries_above_after_recalibration(
            self, offset, expected, tmp_path, monkeypatch):
        row = self._recal_row(_master(offset), tmp_path, monkeypatch)
        assert row == f"{RECAL_ROW} {expected} |"

    def test_stale_master_is_rejected(self, tmp_path, monkeypatch):
        with pytest.raises(ValueError, match="rebuild country_table"):
            self._recal_row(_stale(_master(+EPS)), tmp_path, monkeypatch)

    def test_main_stops_on_a_stale_master_before_writing(self, tmp_path, monkeypatch):
        """No table is written from a 30-year country table: the run stops before ST7
        is written, not only when the ST9 recalibration row is built."""
        mod = _load_target("calib_target_st_tables", ST_TABLES)
        path = tmp_path / "country_table.csv"
        _stale(_master(+EPS)).to_csv(path, index=False)
        out = tmp_path / "tables"
        monkeypatch.setattr(mod, "COUNTRY_TABLE_CSV", path)
        monkeypatch.setattr(mod, "OUT_DIR", out)
        monkeypatch.setattr(mod, "ST7_POP_SIDECAR", tmp_path / "no_sidecar.csv")
        with pytest.raises(ValueError, match="rebuild country_table"):
            mod.main()
        assert not out.exists()


# ── ST4: irreducible-core re-derivation ─────────────────────────────────────
def _main_selection(master):
    """Main-analysis-set rows as the ST4 script's main() selects them (filtered,
    index not reset)."""
    other = master.head(1).assign(wb_a3="XXX", in_main_set=False)
    full = pd.concat([other, master], ignore_index=True)
    return full[full["in_main_set"]].copy()


class TestST04IrreducibleCore:

    @staticmethod
    def _core(master):
        return _load_target("calib_target_st04", ST04).irreducible_core(_main_selection(master))

    @pytest.mark.parametrize("offset, expected", [(+EPS, set()),
                                                  (-EPS, set(CODES)),
                                                  (MIXED, ABOVE_MIXED)])
    def test_core_is_the_set_above_under_every_scheme(self, offset, expected):
        assert self._core(_master(offset)) == expected

    def test_stale_master_is_rejected(self):
        with pytest.raises(ValueError, match="rebuild country_table"):
            self._core(_stale(_master(+EPS)))


# ── Every producer calls the same countries above as ED 4 ───────────────────
def test_producers_agree_with_ed04():
    m = _master(MIXED)
    ed04 = _load_target("calib_target_ed04", ED04_TARGET)
    params = ed04.fit_schemes(m)
    above = {s: set(m.loc[ed04.classify_scheme(m, s, params)["above_cal"], "wb_a3"])
             for s in SCHEMES}
    assert above == {s: ABOVE_MIXED for s in SCHEMES}
    st03 = _load_target("calib_target_st03", ST03)
    per_country = st03.compute_per_country(m).set_index("wb_a3")
    for s in SCHEMES:
        assert set(per_country.index[per_country[f"above_{s}"]]) == above[s], s
    st04 = _load_target("calib_target_st04", ST04)
    assert st04.irreducible_core(m) == set.intersection(*above.values())
