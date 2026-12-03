#!/usr/bin/env python3
"""
The 2050 horizon: observation-based and projected 2050 values in the country table,
the headline, the tables and the figures.

The country table, the headline and the supplementary tables:

- The observation-based 2050 value extrapolates the 2018-2020 baseline mean (centred on
  2019) over 31 years; the projected 2050 value extrapolates the projection's own
  2020 value over 30 years.
- 05_main_text_numbers and 04_severe_population_range read the country table that 01_country_table writes
  (the deposited bundle ships it at the same path); 04_severe_population_range writes
  the ST7 population sidecar next to that country table, and 07_st07_09_17_21_country_tables stops if
  that sidecar's country set differs from the ST7 set.
- The SSP-range status of every country comes from beyond_high / beyond_low.
- ST16 never counts a country with a non-positive observation-based 2050 value as
  severe.

The figures and the SI 2 DR Congo key:

- Observation-based 2050 = anchor + slope x years from the anchor-window centre
  (2018-2020 -> 31 years); projected 2050 = its 2020 value + 30 years.
  On a linear trajectory every figure must therefore land exactly
  on the trajectory's 2050 value, for every anchor window of the ED 2 sweep.
- ED 2 severe rule: a country with obs_2050 <= 0 gets no capture ratio, as
  in 07_st07_09_17_21_country_tables.
- SI 2, Fig 5 and SI 12 share si02._compute_ssp_range, which must key the
  countries on ISO3 so that DR Congo (trajectory code DRC) is matched by
  AFRICA_ISO.
- ED 4 fits its calibration to the observed level in 2020, the projection
  baseline year (the 2019-centred anchor plus one year of observed slope).
  A perfect projection is then never above the calibrated SSP range and
  captures 100 % in 2050, and a country table whose obs_2050 uses another horizon
  is rejected.

The figure scripts are imported, never run: only their pure helpers are
called, so no figure or table is written.
"""

import csv
import importlib.util
import io
import os
import subprocess
import sys
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(REPO))

MASTER_PY = REPO / "06_country_table" / "01_country_table.py"

SEVERE_POP = REPO / "06_country_table" / "04_severe_population_range.py"

HEADLINE = REPO / "06_country_table/05_main_text_numbers.py"

SI_TABLES = REPO / "08_tables"

SSP_AGG = REPO / "08_tables" / "14_methods_ssp_aggregation.py"

CROSSTAB = REPO / "08_tables" / "08_st08_severity_vs_ssp_range.py"

ST_TABLES = REPO / "08_tables" / "07_st07_09_17_21_country_tables.py"

ST16 = REPO / "08_tables" / "10_st16_wilson_intervals.py"

SCRIPT_ENV = {"PYTHONPATH": str(REPO / "src"), "PYTHONDONTWRITEBYTECODE": "1"}

SSPS = ["SSP1", "SSP2", "SSP3", "SSP4", "SSP5"]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # register before exec (Python 3.13 dataclass rule)
    spec.loader.exec_module(mod)
    return mod


def _line(year):
    """An exactly linear observed series: 0.1 in 2000, +0.001 per year."""
    return 0.1 + 0.001 * (year - 2000)


def _current_table(code="AAA", product="C3S", years=range(2010, 2022)):
    return pd.DataFrame([{"product": product, "wb_a3": code, "unit_id": code,
                          "year": y, "u_mean_area": _line(y)} for y in years])


def _future_table(code="AAA", value=0.2):
    return pd.DataFrame([{"product": f"GAO_{s}", "wb_a3": code, "unit_id": code,
                          "year": y, "u_mean_area": value}
                         for s in SSPS for y in (2020, 2050)])


# ── Capture-ratio fixtures ───────────────────────────────────────────────────
# AAA is severe only with the horizons in use (observed 31 y, projection 30 y):
#   31/30: 0.202 / 0.41  = 0.493 ; 30/30: 0.202 / 0.40 = 0.505 ;
#   31/31: 0.2054 / 0.41 = 0.501.
# BBB is severe only with a 30-year observed horizon:
#   31/30: 0.139 / 0.276 = 0.504 ; 30/30: 0.139 / 0.28 = 0.496.
# CCC has a non-positive observation-based 2050 value (no capture ratio, never severe).
# DDD would be severe but is outside the main set.
CAPTURE_ROWS = [
    dict(wb_a3="AAA", country_name="Aland", in_main_set=True, obs_baseline=0.1,
         slope_obs=0.01, fcast_baseline=0.1, slope_fut=0.0034,
         pop_2050=1_000_000, urban_pct_2024=50.0),
    dict(wb_a3="BBB", country_name="Bland", in_main_set=True, obs_baseline=0.4,
         slope_obs=-0.004, fcast_baseline=0.1, slope_fut=0.0013,
         pop_2050=2_000_000, urban_pct_2024=40.0),
    dict(wb_a3="CCC", country_name="Cland", in_main_set=True, obs_baseline=0.01,
         slope_obs=-0.01, fcast_baseline=0.0, slope_fut=0.0,
         pop_2050=3_000_000, urban_pct_2024=30.0),
    dict(wb_a3="DDD", country_name="Dland", in_main_set=False, obs_baseline=0.1,
         slope_obs=0.01, fcast_baseline=0.01, slope_fut=0.0,
         pop_2050=4_000_000, urban_pct_2024=20.0),
]


def _wup_csv(path):
    pd.DataFrame({"iso3": ["AAA", "BBB", "CCC", "DDD"],
                  "urban_pct_2024": [50.0, 40.0, 30.0, 20.0],
                  "urban_pct_2050": [60.0, 50.0, 40.0, 30.0]}).to_csv(path, index=False)
    return path


def _severe_iso(csv_path):
    with open(csv_path) as fh:
        return [r["iso3"] for r in csv.DictReader(fh)]


# ── the 2050 horizon ──────────────────────────────────────────────────────────
class TestMasterHorizon:

    def test_obs_2050_is_the_linear_value_at_2050(self, tmp_path, monkeypatch):
        cur, fut = tmp_path / "cur.csv", tmp_path / "fut.csv"
        _current_table().to_csv(cur, index=False)
        _future_table().to_csv(fut, index=False)
        monkeypatch.syspath_prepend(str(MASTER_PY.parent))
        mod = _load("country_master_horizon", MASTER_PY)
        monkeypatch.setattr(mod, "CUR_CSV", cur)
        monkeypatch.setattr(mod, "FUT_CSV", fut)
        monkeypatch.setattr(mod, "REQUIRE_ONE_RCP", False)
        row = mod.compute_ssp_range_per_country().set_index("wb_a3").loc["AAA"]
        # 2018-2020 mean is the 2019 value; 31 years of slope reach 2050.
        assert row["obs_2020"] == pytest.approx(_line(2019))
        assert row["obs_2050"] == pytest.approx(_line(2050))
        assert row["obs_2050"] != pytest.approx(_line(2049))


class TestPopulationRange:

    def _run_main(self, tmp_path, monkeypatch, rows):
        master = tmp_path / "country_table.csv"
        pd.DataFrame(rows).to_csv(master, index=False)
        mod = _load("severe_pop_horizon", SEVERE_POP)
        monkeypatch.setattr(mod, "COUNTRY_TABLE_CSV", master)
        monkeypatch.setattr(mod, "WUP_CSV", _wup_csv(tmp_path / "wup.csv"))
        monkeypatch.setattr(mod, "OUT_CSV", tmp_path / "out" / "severe.csv")
        mod.main()
        return _severe_iso(tmp_path / "out" / "severe.csv")

    def test_horizons_are_31_observed_and_30_forecast(self):
        mod = _load("severe_pop_horizon", SEVERE_POP)
        assert mod.OBS_YEARS_TO_TARGET == 31.0
        assert mod.FCAST_YEARS_TO_TARGET == 30
        assert not hasattr(mod, "OBS_SLOPE_YEARS")

    def test_severe_set_uses_the_split_horizons(self, tmp_path, monkeypatch):
        assert self._run_main(tmp_path, monkeypatch, CAPTURE_ROWS) == ["AAA"]

    def test_default_master_is_the_rebuilt_copy(self, tmp_path):
        data, out = tmp_path / "data", tmp_path / "out"
        mirror = data / "06_country_table" / "country_table.csv"
        rebuilt = out / "06_country_table" / "country_table.csv"
        mirror.parent.mkdir(parents=True)
        pd.DataFrame(CAPTURE_ROWS[:1]).to_csv(mirror, index=False)       # AAA, under the input root
        env = {**os.environ, **SCRIPT_ENV,
               "PROJ_DATA_ROOT": str(data), "PROJ_OUT_ROOT": str(out)}
        env.pop("COUNTRY_TABLE", None)
        sidecar = rebuilt.parent / "severe_urban_population_range.csv"

        def run():
            res = subprocess.run([sys.executable, str(SEVERE_POP)], env=env, cwd=str(tmp_path),
                                 capture_output=True, text=True, timeout=300)
            assert res.returncode == 0, res.stderr[-2000:]
            return _severe_iso(sidecar)

        rebuilt_rows = [dict(CAPTURE_ROWS[0], wb_a3="EEE", country_name="Eland")]
        rebuilt.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rebuilt_rows).to_csv(rebuilt, index=False)
        assert run() == ["EEE"]                       # the output-root country table is read


class TestSspAggregationHorizon:

    def test_severe_table_uses_the_split_horizons(self):
        mod = _load("ssp_aggregation_horizon", SSP_AGG)
        b = pd.DataFrame(CAPTURE_ROWS).set_index("wb_a3")
        wup = pd.DataFrame({"urban_pct_2050": [60.0]}, index=pd.Index(["AAA"], name="iso3"))
        t = mod.severe_table(b, wup)
        expected = (0.1 + 0.0034 * 30) / (0.1 + 0.01 * 31)
        assert t.at["AAA", "cap50"] == pytest.approx(expected)
        assert t["severe"].to_dict() == {"AAA": True, "BBB": False,
                                         "CCC": False, "DDD": True}
        assert np.isnan(t.at["CCC", "cap50"])

    def test_notes_state_the_horizons(self):
        mod = _load("ssp_aggregation_horizon", SSP_AGG)
        # notes() names the products behind obs_2050
        basis = mod.observed_basis(pd.DataFrame({"product": "C3S", "year": range(2010, 2021)}))
        text = " ".join(mod.notes(0.0, basis))
        assert "plus 31 × the median" in text
        assert "growth rate × 30, 0)" in text and "growth rate × 31, 0)" in text


class TestCrosstabHorizon:

    def test_severity_uses_the_split_horizons(self, tmp_path, monkeypatch):
        mod = _load("crosstab_horizon", CROSSTAB)
        anchor = tmp_path / "05_country_comparison" / "adm0_projection_vs_observation.csv"
        anchor.parent.mkdir(parents=True)
        pd.DataFrame(CAPTURE_ROWS).to_csv(anchor, index=False)
        monkeypatch.setattr(mod, "_OUT", str(tmp_path))
        sev = mod.severity_categories({"AAA", "BBB"}).set_index("wb_a3")
        assert sev.at["AAA", "u_norm_2050"] == pytest.approx(0.202 / 0.41)
        assert sev["severity"].to_dict() == {"AAA": "Severe", "BBB": "Moderate"}

    def test_envelope_obs_2050_is_the_linear_value_at_2050(self, tmp_path, monkeypatch):
        mod = _load("crosstab_horizon", CROSSTAB)
        adm0 = tmp_path / "03_country_series" / "ADM0"
        adm0.mkdir(parents=True)
        _current_table().to_csv(
            adm0 / "urban_land_observed.csv", index=False)
        _future_table(value=_line(2050) - 0.001).to_csv(
            adm0 / "urban_land_projected.csv", index=False)
        monkeypatch.setattr(mod, "_OUT", str(tmp_path))
        env = mod.envelope_categories({"AAA"}).set_index("wb_a3")
        assert env.at["AAA", "obs_2050"] == pytest.approx(_line(2050))
        # 0.15 lies above an SSP range topping out at 0.149 (it did not at 2049)
        assert env.at["AAA", "ssp_range_status"] == "Beyond"


# ── which country table the headline reads ────────────────────────────────────
class TestHeadlineMaster:

    def test_resolution_order(self, tmp_path, monkeypatch):
        mod = _load("headline_horizon", HEADLINE)
        rebuilt, mirror, explicit, from_env = (tmp_path / f"{n}.csv" for n in
                                               ("rebuilt", "mirror", "explicit", "env"))
        for p in (rebuilt, mirror, explicit, from_env):
            p.write_text("x\n")
        monkeypatch.setattr(mod, "REBUILT_COUNTRY_TABLE", str(rebuilt))
        monkeypatch.delenv("COUNTRY_TABLE", raising=False)
        assert mod.find_master() == str(rebuilt)
        assert mod.find_master(str(explicit)) == str(explicit)
        monkeypatch.setenv("COUNTRY_TABLE", str(from_env))
        assert mod.find_master() == str(from_env)
        monkeypatch.delenv("COUNTRY_TABLE")
        rebuilt.unlink()
        with pytest.raises(SystemExit, match="country_table.csv not found"):
            mod.find_master()

    def test_default_paths_follow_pipeline_config(self):
        from urban_land_projections.pipeline_config import OUT_ROOT
        mod = _load("headline_horizon", HEADLINE)
        assert Path(mod.REBUILT_COUNTRY_TABLE) == (
            Path(OUT_ROOT) / "06_country_table" / "country_table.csv")

    def test_headline_reads_the_rebuilt_master(self, tmp_path):
        data, out = tmp_path / "data", tmp_path / "out"
        mirror = data / "06_country_table" / "country_table.csv"
        rebuilt = out / "06_country_table" / "country_table.csv"
        for path, n_above in ((mirror, 0), (rebuilt, 2)):
            rows = [dict(r, beyond_high=i < n_above, within=i >= n_above,
                         beyond_low=False, u_norm=0.9, income_group="Low_income")
                    for i, r in enumerate(CAPTURE_ROWS)]
            path.parent.mkdir(parents=True)
            pd.DataFrame(rows).to_csv(path, index=False)
        env = {**os.environ, **SCRIPT_ENV,
               "PROJ_DATA_ROOT": str(data), "PROJ_OUT_ROOT": str(out)}
        env.pop("COUNTRY_TABLE", None)
        res = subprocess.run([sys.executable, str(HEADLINE), "--no-gate"], env=env, cwd=str(tmp_path),
                             capture_output=True, text=True, timeout=300)
        assert res.returncode == 0, res.stderr[-2000:]
        assert f"Source: {rebuilt}" in res.stdout
        assert "Above the SSP range (obs_2050 > ssp_max): 2/3" in res.stdout
        sidecar = rebuilt.parent / "severe_urban_population_range.csv"
        assert _severe_iso(sidecar) == ["AAA"]


# ── supplementary-table status and guards ─────────────────────────────────────
def _st_master(tmp_path):
    """Main-set rows: two non-African countries above the range, one African."""
    rows = [
        dict(wb_a3="AAA", is_africa=False, beyond_high=True, beyond_low=False,
             ssp_range_status=None, obs_2050=0.40, ssp_min=0.10, ssp_max=0.20),
        dict(wb_a3="BBB", is_africa=False, beyond_high=True, beyond_low=False,
             ssp_range_status=None, obs_2050=0.30, ssp_min=0.10, ssp_max=0.20),
        dict(wb_a3="CCC", is_africa=True, beyond_high=False, beyond_low=True,
             ssp_range_status="below", obs_2050=0.05, ssp_min=0.10, ssp_max=0.20),
        dict(wb_a3="EEE", is_africa=False, beyond_high=False, beyond_low=False,
             ssp_range_status=None, obs_2050=-0.01, ssp_min=0.10, ssp_max=0.20),
    ]
    common = dict(in_main_set=True, country_name="X", income_group="Low_income",
                  urban_group="Low_urban", climate_zone="A_Tropical",
                  obs_baseline=0.1, fcast_baseline=0.05, slope_fut=0.001, u_norm=0.5,
                  SSP1=0.1, SSP2=0.15, SSP3=0.2, SSP4=0.12, SSP5=0.2)
    path = tmp_path / "country_table.csv"
    pd.DataFrame([{**common, **r} for r in rows]).to_csv(path, index=False)
    return path


class TestStTables:

    def _main_set(self, tmp_path, monkeypatch):
        mod = _load("st_tables_horizon", ST_TABLES)
        monkeypatch.setattr(mod, "COUNTRY_TABLE_CSV", _st_master(tmp_path))
        return mod, mod.load_main_set()

    def test_forecast_2050_uses_30_years(self, tmp_path, monkeypatch):
        _, b = self._main_set(tmp_path, monkeypatch)
        assert b["fct_2050"].tolist() == pytest.approx([0.05 + 0.001 * 30] * 4)

    def test_st7_status_covers_non_african_countries(self, tmp_path, monkeypatch):
        mod, b = self._main_set(tmp_path, monkeypatch)
        st7 = mod.build_st7_severe_undercapture(b).set_index("iso3")
        # AAA and BBB (non-African) are severe; the country table's ssp_range_status is NaN there
        assert st7["ssp_range_status"].to_dict() == {"AAA": "beyond", "BBB": "beyond"}

    def test_st21_pct_beyond_counts_every_country(self, tmp_path, monkeypatch):
        mod, b = self._main_set(tmp_path, monkeypatch)
        st21 = mod.build_st21_exceedance_by_group(b)
        income = st21[st21["block"] == "income"].set_index("group")
        assert income.at["Low_income", "pct_beyond"] == 50.0   # AAA, BBB of 4

    def test_st7_render_rejects_a_stale_population_sidecar(self, tmp_path, monkeypatch):
        mod, b = self._main_set(tmp_path, monkeypatch)
        st7 = mod.build_st7_severe_undercapture(b)              # AAA, BBB
        sidecar = tmp_path / "severe_urban_population_range.csv"
        monkeypatch.setattr(mod, "ST7_POP_SIDECAR", sidecar)
        pop = dict(pop_2050=2e6, urban_pop_2050_lower=1e6, urban_pop_2050_upper=1.5e6)
        # built from an older country table that had only AAA severe
        pd.DataFrame([dict(iso3="AAA", **pop)]).to_csv(sidecar, index=False)
        with pytest.raises(SystemExit, match="BBB"):
            mod.render_st7_md(st7, b)
        pd.DataFrame([dict(iso3=c, **pop) for c in ("AAA", "BBB")]).to_csv(sidecar, index=False)
        md = mod.render_st7_md(st7, b)
        assert md.count("| X | Low | Tropical | 2.0 | 1.0 |") == 2


class TestSt17:

    def test_non_positive_obs_2050_is_never_severe(self, tmp_path, monkeypatch):
        mod = _load("st16_horizon", ST16)
        monkeypatch.setattr(mod, "COUNTRY_TABLE_CSV", _st_master(tmp_path))
        rows = {r["headline"]: r for r in mod.derive_counts()}
        severe = rows["Severe (projection captures < 50 % at 2050)"]
        # fct_2050 = 0.08: AAA 0.20, BBB 0.27 and CCC 1.6 of obs_2050; EEE has none
        assert (severe["k"], severe["n"]) == (2, 4)

    def test_africa_row_comes_from_the_master(self, tmp_path, monkeypatch):
        mod = _load("st16_horizon", ST16)
        monkeypatch.setattr(mod, "COUNTRY_TABLE_CSV", _st_master(tmp_path))
        rows = {r["headline"]: r for r in mod.derive_counts()}
        africa = rows["Africa beyond-SSP5"]
        assert (africa["k"], africa["n"]) == (0, 1)
        assert africa["source"] == "country_table.csv (is_africa & beyond_high)"
        assert not hasattr(mod, "FIG5_CSV")


# ── SSP aggregation-rule table: the caption states the above-range spread ──

def _agg():
    return _load("compute_ssp_aggregation_sensitivity_caption", SSP_AGG)


class TestAggregationCaption:

    @pytest.mark.parametrize("above, phrase", [
        ([140, 143, 140, 141], "changes the count above the SSP range by at most three countries"),
        ([140, 141], "changes the count above the SSP range by at most one country"),
        ([140, 140], "does not change the count above the SSP range"),
    ])
    def test_above_effect_reads_the_spread(self, above, phrase):
        assert _agg().above_effect([{"above": a} for a in above]) == phrase

    def test_a_three_country_spread_is_not_a_caption_failure(self):
        mod = _agg()
        summ = {rule: {"above": a, "china_cap50": c,
                       "severe_urban_lower_ex_china_bn": 0.33,
                       "severe_urban_upper_ex_china_bn": 0.63}
                for rule, a, c in (("one_rcp", 140, 0.51), ("pooled", 143, 0.49),
                                   ("family_first", 140, 0.51))}
        assert mod.caption_warnings(summ, [{"above": 141, "china_cap50": 0.5}]) == []

FIG_DIR = REPO / "07_figures"

# A linear observed trajectory: urban land fraction A0 at 2000, growing B per year.
A0, B = 0.05, 0.002

PRODUCTS = ("GHSL", "GISA", "GLCFCS")       # canonical, not in EXCLUDE_CURRENT

SSPS_FIGS = ("SSP1", "SSP2", "SSP3", "SSP4", "SSP5")


def _u(year, offset=0.0):
    return A0 + offset + B * (year - 2000)


def _load_figs(stem):
    """Import a figure script by path (cached) without running main()."""
    name = f"_horizon_{stem}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, FIG_DIR / f"{stem}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod  # register before exec (Python 3.13 dataclass rule)
        spec.loader.exec_module(mod)
    return sys.modules[name]


def _current(offsets, years=range(2000, 2022)):
    """CURRENT long table: every product follows _u(year, offset) per country."""
    return pd.DataFrame([{"wb_a3": code, "product": prod, "year": y,
                          "u_mean_area": _u(y, off)}
                         for code, off in offsets.items()
                         for prod in PRODUCTS for y in years])


def _future(codes):
    """FUTURE long table, one family: SSPk at 2050 = 0.01 * k for every country."""
    return pd.DataFrame([{"wb_a3": code, "product": f"GAO_{ssp}", "year": y,
                          "u_mean_area": 0.01 * (k + 1) * (1 if y == 2050 else 0.5)}
                         for code in codes for k, ssp in enumerate(SSPS_FIGS)
                         for y in (2020, 2030, 2040, 2050)])


# ── Fig 2: observation-based 2050 ─────────────────────────────────────────────
class TestFig02ObservedHorizon:

    def test_observed_2050_is_the_trajectory_value_at_2050(self):
        fig02 = _load_figs("fig02_ssp_range_position")
        offsets = {"AAA": 0.0, "BBB": 0.03}
        out = fig02._observed_2050(_current(offsets)).set_index("wb_a3")
        for code, off in offsets.items():
            assert out.loc[code, "obs_baseline"] == pytest.approx(_u(2019, off))
            assert out.loc[code, "slope_obs"] == pytest.approx(B)
            # 31 years from the 2019-centred anchor; 30 years would give _u(2049)
            assert out.loc[code, "obs_2050"] == pytest.approx(_u(2050, off))


# ── Fig 4: both sides of the 2050 capture ratio ───────────────────────────────
class TestFig04Projection:

    def test_each_side_is_extrapolated_from_its_own_base_year(self):
        fig04 = _load_figs("fig04_capture_class_population")
        share = 0.4                                # projection = 40 % of observed
        df = pd.DataFrame({"obs_baseline": [_u(2019)], "slope_obs": [B],
                           "fcast_baseline": [share * _u(2020)],
                           "slope_fut": [share * B]})
        out = fig04._project_2050(df)
        assert out["obs_2050"].iloc[0] == pytest.approx(_u(2050))
        assert out["fct_2050"].iloc[0] == pytest.approx(share * _u(2050))
        assert out["u_norm_2050"].iloc[0] == pytest.approx(share)
        assert "obs_2050" not in df.columns        # input frame is not mutated

    def test_capture_ratio_is_undefined_when_observed_2050_is_not_positive(self):
        fig04 = _load_figs("fig04_capture_class_population")
        df = pd.DataFrame({"obs_baseline": [0.01], "slope_obs": [-0.001],
                           "fcast_baseline": [0.02], "slope_fut": [0.0]})
        out = fig04._project_2050(df)
        assert out["obs_2050"].iloc[0] == 0.0
        assert np.isnan(out["u_norm_2050"].iloc[0])


# ── SI 2 / Fig 5 / SI 12: shared range table ──────────────────────────────────
class TestSi02SspRange:

    @pytest.fixture
    def ssp_range(self, tmp_path, monkeypatch):
        si02 = _load_figs("si02_africa_ssp_range_asymmetry")
        adm0 = tmp_path / "03_country_series" / "ADM0"
        adm0.mkdir(parents=True)
        # Trajectory tables key DR Congo and Romania on WB codes (DRC, ROM).
        offsets = {"DRC": 0.0, "NGA": 0.01, "ROM": 0.02, "FRA": 0.03}
        _current(offsets).to_csv(
            adm0 / "urban_land_observed.csv", index=False)
        _future(offsets).to_csv(
            adm0 / "urban_land_projected.csv", index=False)
        monkeypatch.setattr(si02, "_OUT", str(tmp_path))
        return si02, si02._compute_ssp_range(set(offsets)), offsets

    def test_rows_are_keyed_on_iso3(self, ssp_range):
        _si02, m, _offsets = ssp_range
        assert sorted(m["wb_a3"]) == ["COD", "FRA", "NGA", "ROU"]

    def test_dr_congo_passes_the_africa_filter(self, ssp_range):
        si02, m, _offsets = ssp_range
        africa = m[m["wb_a3"].isin(si02.AFRICA_ISO)]
        assert sorted(africa["wb_a3"]) == ["COD", "NGA"]

    def test_fig05_remap_after_the_call_is_a_no_op(self, ssp_range):
        from urban_land_projections.pipeline_config import remap_wb_a3
        _si02, m, _offsets = ssp_range
        assert remap_wb_a3(m["wb_a3"]).tolist() == m["wb_a3"].tolist()

    def test_observed_2050_is_the_trajectory_value_at_2050(self, ssp_range):
        _si02, m, offsets = ssp_range
        got = m.set_index("wb_a3")["obs_2050"]
        assert got["COD"] == pytest.approx(_u(2050, offsets["DRC"]))
        assert got["ROU"] == pytest.approx(_u(2050, offsets["ROM"]))
        assert got["FRA"] == pytest.approx(_u(2050, offsets["FRA"]))


# ── ED 2: per-window horizon and the severe guard ─────────────────────────────
def _ed02_inputs(cur_offsets, ssp_2050, fcast):
    """Inputs for ed02.compute_headlines. ssp_2050 / fcast: code -> value(s)."""
    fut_2050 = pd.DataFrame([{"wb_a3": c, **{s: v for s in SSPS_FIGS}}
                             for c, v in ssp_2050.items()])
    fcast_2020 = pd.DataFrame([{"wb_a3": c, "fcast_baseline": fb, "slope_fut": sf}
                               for c, (fb, sf) in fcast.items()])
    pop = pd.DataFrame({"iso3": list(cur_offsets), "pop_2050": 1e6})
    return _current(cur_offsets), fut_2050, fcast_2020, pop


class TestEd02Sweep:

    @pytest.mark.parametrize("method", ["ols", "theil_sen"])
    def test_every_anchor_window_lands_on_the_2050_value(self, method):
        """A country whose linear trajectory ends a quarter-year of growth
        above (below) every SSP at 2050 is above (not above) the range for
        each anchor window; a horizon off by one year flips the call."""
        ed02 = _load_figs("ed02_extrapolation_robustness")
        eps = 0.25 * B
        for label, window in ed02.ANCHOR_VARIANTS:
            for ssp_level, expected in ((_u(2050) - eps, 100.0),
                                        (_u(2050) + eps, 0.0)):
                cur, fut_2050, fcast_2020, pop = _ed02_inputs(
                    {"AAA": 0.0}, {"AAA": ssp_level}, {"AAA": (_u(2020), B)})
                hl = ed02.compute_headlines(cur, fut_2050, fcast_2020, {"AAA"},
                                            window, (2010, 2020), method,
                                            set(), pop)
                assert hl["above_pct"] == expected, (label, ssp_level)

    def test_severe_count_excludes_countries_with_observed_2050_at_or_below_0(self):
        ed02 = _load_figs("ed02_extrapolation_robustness")
        cur, fut_2050, fcast_2020, pop = _ed02_inputs(
            {"NEG": 0.0, "SEV": 0.0, "OKY": 0.0},
            {"NEG": 0.05, "SEV": 0.05, "OKY": 0.05},
            {"NEG": (0.02, 0.0),                     # positive projection
             "SEV": (0.3 * _u(2020), 0.3 * B),       # captures 30 % -> severe
             "OKY": (_u(2020), B)})                  # captures 100 %
        # NEG declines 0.002 / yr from 0.022 at 2019 to below 0 by 2050;
        # the ratio fct / obs would be negative and counted as severe.
        neg = cur["wb_a3"] == "NEG"
        cur.loc[neg, "u_mean_area"] = 0.06 - 0.002 * (cur.loc[neg, "year"] - 2000)
        hl = ed02.compute_headlines(cur, fut_2050, fcast_2020,
                                    {"NEG", "SEV", "OKY"}, [2018, 2019, 2020],
                                    (2010, 2020), "theil_sen", set(), pop)
        assert hl["severe_n"] == 1

    def test_forecast_is_extrapolated_30_years_from_its_2020_value(self):
        """LOW and HIGH straddle the 50 % capture line by half a year of
        projected growth: with the 30-year projection horizon only LOW is
        severe; one year more makes neither severe, one year less both."""
        ed02 = _load_figs("ed02_extrapolation_robustness")
        obs_2050 = _u(2050)
        half_year = 0.5 * B / obs_2050          # capture gained in half a year
        fcast = {code: ((0.5 + sign * half_year) * obs_2050 - (2050 - 2020) * B, B)
                 for code, sign in (("LOW", -1), ("HIGH", +1))}
        for label, window in ed02.ANCHOR_VARIANTS:
            cur, fut_2050, fcast_2020, pop = _ed02_inputs(
                {"LOW": 0.0, "HIGH": 0.0}, {"LOW": 1.0, "HIGH": 1.0}, fcast)
            hl = ed02.compute_headlines(cur, fut_2050, fcast_2020,
                                        {"LOW", "HIGH"}, window, (2010, 2020),
                                        "theil_sen", set(), pop)
            assert hl["severe_n"] == 1, label


# ── ED 4: calibration target year ─────────────────────────────────────────────
ED04_SCHEMES = ("uncalibrated", "global", "income", "isotonic")

EPS = 0.25 * 0.001                          # a quarter-year of the slowest growth


def _ed04_master(ssp_offset):
    """Main-set country table rows with a perfect projection (projection = observation in
    every year) on linear observed trajectories; every SSP ends ssp_offset
    above the observation-based 2050 value, and obs_2050 = anchor + 31 years as
    01_country_table writes it. Two income groups of four countries. The
    most urban country shrinks slowly, so every 2050 SSP value stays inside
    the range of 2020 levels the isotonic fit is trained on (outside it the
    map is a slope-1 shift)."""
    level_2020 = (0.05, 0.10, 0.20, 0.30, 0.45, 0.60, 0.75, 0.90)
    slope = (0.001, 0.002, 0.003, 0.004, 0.002, 0.003, 0.001, -0.001)
    rows = []
    for i, (level, s) in enumerate(zip(level_2020, slope)):
        obs_baseline = level - s                # 2018-2020 mean = 2019 value
        obs_2050 = obs_baseline + 31 * s        # = the 2050 value
        rows.append({"wb_a3": f"C{i}", "obs_baseline": obs_baseline,
                     "slope_obs": s, "obs_2050": obs_2050,
                     "fcast_baseline": level, "slope_fut": s,
                     "income_group": ("Low_income", "High_income")[i % 2],
                     "pop_2050": 1e6,
                     **{ssp: obs_2050 + ssp_offset for ssp in SSPS_FIGS}})
    return pd.DataFrame(rows)


class TestEd04CalibrationTarget:

    @staticmethod
    def _classify(master):
        ed04 = _load_figs("ed04_baseline_calibration")
        params = ed04.fit_schemes(master)
        return {s: ed04.classify_scheme(master, s, params) for s in ED04_SCHEMES}

    def test_target_is_the_observed_level_in_2020(self):
        ed04 = _load_figs("ed04_baseline_calibration")
        m = _ed04_master(0.0)
        # A perfect projection: the observed 2020 level equals forecast_2020.
        np.testing.assert_allclose(ed04.observed_at_forecast_base(m),
                                   m["fcast_baseline"], rtol=0, atol=1e-12)

    def test_perfect_forecast_is_not_above_any_calibrated_range(self):
        """SSPs a quarter-year of growth above the observation-based 2050 value: no
        scheme may call a country above the range, and every calibrated
        projection captures 100 % in 2050. Fitting to the 2019-centred
        obs_baseline (a year early) fails both; so does a 31-year projection
        horizon (the capture check)."""
        for s, r in self._classify(_ed04_master(+EPS)).items():
            assert r["n_above"] == 0, s
            assert r["u_norm_2050_cal"] == pytest.approx(np.ones(8), rel=1e-9), s

    def test_ssps_below_the_observed_2050_value_are_above_under_every_scheme(self):
        for s, r in self._classify(_ed04_master(-EPS)).items():
            assert r["n_above"] == 8, s

    def test_master_with_another_obs_2050_horizon_is_rejected(self):
        ed04 = _load_figs("ed04_baseline_calibration")
        m = _ed04_master(+EPS)
        stale = m.assign(obs_2050=m["obs_baseline"] + 30 * m["slope_obs"])
        with pytest.raises(ValueError, match="rebuild country_table"):
            ed04.fit_schemes(stale)


# ── No hard-coded 30-year horizon in the 2050-horizon figure scripts ──────────
HORIZON_FIGURE_SCRIPTS = ["fig02_ssp_range_position", "fig04_capture_class_population",
              "si02_africa_ssp_range_asymmetry", "ed02_extrapolation_robustness",
              "ed04_baseline_calibration"]


def _is_30(tok):
    if tok.type != tokenize.NUMBER:
        return False
    try:
        return float(tok.string) == 30.0
    except ValueError:                      # hex / complex literals
        return False


def _lines_multiplying_by_30(path):
    """Code lines with `* 30` or `30 *` (comments and strings are ignored)."""
    toks = [t for t in tokenize.generate_tokens(
                io.StringIO(path.read_text(encoding="utf-8")).readline)
            if t.type in (tokenize.OP, tokenize.NUMBER)]
    hits = []
    for a, b in zip(toks, toks[1:]):
        if (a.string == "*" and _is_30(b)) or (_is_30(a) and b.string == "*"):
            hits.append(b.start[0])
    return hits


@pytest.mark.parametrize("stem", HORIZON_FIGURE_SCRIPTS)
def test_no_hard_coded_30_year_horizon(stem):
    assert _lines_multiplying_by_30(FIG_DIR / f"{stem}.py") == []
