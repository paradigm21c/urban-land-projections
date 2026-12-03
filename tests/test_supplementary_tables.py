#!/usr/bin/env python3
"""
Supplementary Table producers (08_tables).

- What the workbook builder needs from the producers: 07_st07_09_17_21_country_tables writes the
  ST7 and ST9 table rows (*_display.csv) and keeps the ST21 medians and
  Kruskal-Wallis P values unrounded; 02_st02_backtest writes its flip test;
  10_st16_wilson_intervals adds P(severe | above); 03_st03_calibration_survivors,
  05_st05_ratios_by_group and 10_st16_wilson_intervals write no workbooks; the Fig 3 / Fig 4
  crosstab writes ST8 next to the other table outputs; 09_st13_threshold_sweep is
  the ST13 producer.
- 04_st04_demand_allocation starts every family's baseline and growth
  variants in 2020 when the family reports 2020 (HOU also reports 2015) and writes the
  per-family SSP medians that ST4 shows and the counterfactual counts.
- The ST17 caption's urban populations by capture class come from
  07_st07_09_17_21_country_tables, which sums the Fig 4 population frame
  (fig04_capture_class_population) and stops unless its classes are the ST17
  matrix classes.

Reader-facing labels in the Supplementary Table outputs.

The deposited table outputs carry the names a reader sees in the
Supplementary Information, not internal set names: the main analysis set
(N = 177) is "Main analysis set", the African subset "African countries", the
all-country row of ST5 "Global", and the Supplementary Table 4 note says
"main analysis set" and "adopted specification". The ST3 roster has no
region column (the country table has none).

Scripts are imported and run on small synthetic tables in tmp_path, never
against a real run.
"""

from __future__ import annotations

import importlib.util
import inspect
import re
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(REPO / "src"))

ST_TABLES = REPO / "08_tables" / "07_st07_09_17_21_country_tables.py"

ST16 = REPO / "08_tables" / "10_st16_wilson_intervals.py"

ST03 = REPO / "08_tables" / "03_st03_calibration_survivors.py"

RATIOS = REPO / "08_tables" / "05_st05_ratios_by_group.py"

CROSSTAB = REPO / "08_tables" / "08_st08_severity_vs_ssp_range.py"

ST13 = REPO / "08_tables" / "09_st13_threshold_sweep.py"

ST02 = REPO / "08_tables" / "02_st02_backtest.py"

ST04 = REPO / "08_tables" / "04_st04_demand_allocation.py"

ST22 = REPO / "08_tables" / "13_st22_effective_n_wilson.py"

ST01 = REPO / "08_tables" / "01_st01_classification_bootstrap.py"

ST20 = REPO / "08_tables" / "11_st20_leave_product_out.py"

TAG = "supp"

ED04_MODULE = "urban_land_projections.calibration"

FIG4 = REPO / "07_figures" / "fig04_capture_class_population.py"   # the Fig 4 script whose population frame ST17 sums

SSPS = ["SSP1", "SSP2", "SSP3", "SSP4", "SSP5"]

PRODUCTS = ["C3S", "GHSL", "GISA", "GISD30", "GLCFCS", "WSF_1985_2015"]


def _load(name, path):
    """Import a script by path once (registered before exec: Python 3.13)."""
    key = f"{TAG}_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return sys.modules[key]


def _no_xlsx(root: Path) -> list[str]:
    return [str(p.relative_to(root)) for p in root.rglob("*.xlsx")]


# ── Synthetic country table (obs_2050 = baseline + 31 years) ───────────────
# Seven main-analysis-set countries (one in every income group, urbanization stage
# and climate zone) plus one outside that set. AAA and CCC are severe in 2050
# (projected growth far below observed growth); AAA, BBB and DDD are above the
# SSP range; the first three are African.
def _st_master() -> pd.DataFrame:
    spec = [  # code, africa, base, slope, fcast, slope_fut, ssp_max, ssp_min
        ("AAA", True, 0.10, 0.010, 0.10, 0.0005, 0.20, 0.10),
        ("BBB", True, 0.20, 0.004, 0.20, 0.0030, 0.25, 0.15),
        ("CCC", True, 0.05, 0.004, 0.04, 0.0002, 0.30, 0.10),
        ("DDD", False, 0.30, 0.006, 0.32, 0.0050, 0.40, 0.30),
        ("EEE", False, 0.40, 0.002, 0.41, 0.0020, 0.60, 0.40),
        ("FFF", False, 0.15, 0.001, 0.30, 0.0001, 0.40, 0.20),
        ("GGG", False, 0.20, 0.002, 0.21, 0.0020, 0.30, 0.25),
        ("ZZZ", False, 0.15, 0.001, 0.01, 0.0000, 0.40, 0.20),
    ]
    incomes = ["Low_income", "LowerMiddle_income", "Low_income", "High_income",
               "UpperMiddle_income", "High_income", "UpperMiddle_income", "High_income"]
    stages = ["Low_urban", "LowerMid_urban", "Low_urban", "High_urban",
              "UpperMid_urban", "High_urban", "UpperMid_urban", "High_urban"]
    climates = ["A_Tropical", "B_Arid", "A_Tropical", "C_Temperate", "D_Cold",
                "B_Arid", "E_Polar", "B_Arid"]
    rows = []
    for (code, af, base, s, fc, sf, smax, smin), inc, stg, clim in zip(
            spec, incomes, stages, climates):
        obs_2050 = base + 31 * s
        ssps = np.linspace(smin, smax, 5)
        rows.append(dict(
            wb_a3=code, in_main_set=code != "ZZZ", country_name=f"Country {code}",
            income_group=inc, urban_group=stg, climate_zone=clim, is_africa=af,
            pop_2050=1e6 * (1 + ord(code[0]) - 65), obs_baseline=base, slope_obs=s,
            obs_2050=obs_2050, fcast_baseline=fc, slope_fut=sf, u_norm=fc / base,
            **dict(zip(SSPS, ssps)), ssp_min=smin, ssp_max=smax,
            beyond_high=obs_2050 > smax, beyond_low=obs_2050 < smin,
            ssp_range_status=(("beyond" if obs_2050 > smax else
                       "below" if obs_2050 < smin else "within") if af else None)))
    return pd.DataFrame(rows)


def _severe(master: pd.DataFrame) -> list[str]:
    b = master[master["in_main_set"]]
    fct = (b["fcast_baseline"] + 30 * b["slope_fut"]).clip(lower=0)
    return sorted(b.loc[fct / b["obs_2050"] < 0.5, "wb_a3"])


def _sidecar(path: Path, codes: list[str]) -> Path:
    pd.DataFrame({"iso3": codes,
                  "pop_2050": [2e6 * (i + 1) for i in range(len(codes))],
                  "urban_pop_2050_lower": [1e6 * (i + 1) for i in range(len(codes))],
                  "urban_pop_2050_upper": [1.5e6 * (i + 1) for i in range(len(codes))]}
                 ).to_csv(path, index=False)
    return path


def _fig4_frame(st, b: pd.DataFrame) -> pd.DataFrame:
    """A Fig 4 population frame (fig04_capture_class_population._stakes_frame columns)
    whose classes are the ST17 classes of b."""
    return pd.DataFrame({
        "wb_a3": b["wb_a3"].to_numpy(copy=True),   # pandas 3 str arrays are shared otherwise
        "sev_2020": pd.Categorical(b["class_2020"], categories=st.CLASS_KEYS),
        "sev_2050": pd.Categorical(b["class_2050"], categories=st.CLASS_KEYS),
        "urban_pop_2020": 1e8 * (np.arange(len(b)) + 1),
        "urban_pop_2050": 2e8 * (np.arange(len(b)) + 1)})


# ── 07_st07_09_17_21_country_tables: ST7 / ST9 display rows, ST21 precision, ST17 populations ─
class TestBuildStTables:

    @pytest.fixture()
    def st(self, tmp_path, monkeypatch):
        mod = _load("07_st07_09_17_21_country_tables", ST_TABLES)
        master = tmp_path / "country_table.csv"
        _st_master().to_csv(master, index=False)
        monkeypatch.setattr(mod, "COUNTRY_TABLE_CSV", master)
        monkeypatch.setattr(mod, "OUT_DIR", tmp_path / "tables")
        monkeypatch.setattr(mod, "ST7_POP_SIDECAR", _sidecar(
            tmp_path / "severe_urban_population_range.csv", _severe(_st_master())))
        monkeypatch.setattr(mod, "fig4_population_frame",
                            lambda: _fig4_frame(mod, mod.load_main_set()))
        return mod

    def test_fixture_has_two_severe_countries(self):
        assert _severe(_st_master()) == ["AAA", "CCC"]

    def test_st7_display_rows_are_the_docx_rows(self, st):
        b = st.load_main_set()
        disp = st.st7_display_frame(st.build_st7_severe_undercapture(b), b)
        # sorted by 2050 population (CCC got the larger sidecar value)
        assert disp["iso3"].tolist() == ["CCC", "AAA"]
        assert disp["pop_2050_m"].tolist() == [4.0, 2.0]
        assert disp["urban_pop_2050_fixed_2024_m"].tolist() == [2.0, 1.0]
        assert disp["urban_pop_2050_projected_share_m"].tolist() == [3.0, 1.5]
        assert disp["severe_2050"].tolist() == ["Yes", "Yes"]
        assert disp.set_index("iso3")["above_ssp_range"].to_dict() == {"AAA": "Yes",
                                                                       "CCC": "No"}

    def test_st7_markdown_still_renders_from_the_display_rows(self, st):
        b = st.load_main_set()
        md = st.render_st7_md(st.build_st7_severe_undercapture(b), b)
        assert "| Country CCC | Low | Tropical | 4.0 | 2.0 |" in md

    def test_st9_display_rows_equal_the_markdown_table(self, st):
        b = st.load_main_set()
        disp = st.st9_display_frame(b)
        assert list(disp.columns) == ["quantity", "value"]
        md = st.render_st9_md(b)
        for q, v in disp.itertuples(index=False):
            assert f"| {q} | {v} |" in md
        assert disp.set_index("quantity").at["Above the SSP range in 2050", "value"] == "2 of 3"

    def test_st21_medians_and_p_values_are_unrounded(self, st):
        from scipy.stats import kruskal
        b = st.load_main_set()
        t = st.build_st21_exceedance_by_group(b).set_index(["block", "group"])
        samples = [g["R_c"].values for _, g in b.groupby("income_group")]
        assert t["kw_p_R_c"].iloc[0] == kruskal(*samples).pvalue
        low = b[b["income_group"] == "Low_income"]
        assert t.at[("income", "Low_income"), "pp_gap_median"] == float(low["pp_gap"].median())

    def test_st9_summary_holds_dispersion_statistics_only(self, st):
        """The min/max/sd columns hold dispersion statistics, not status counts."""
        _, summary = st.build_st9_africa_dispersion(st.load_main_set())
        assert summary["metric"].tolist() == ["R_c (obs_2050 / SSP upper bound)", "log2 R_c"]

    def test_a_stale_sidecar_leaves_no_partial_outputs(self, st, tmp_path, monkeypatch):
        monkeypatch.setattr(st, "ST7_POP_SIDECAR", _sidecar(tmp_path / "old.csv", ["AAA"]))
        with pytest.raises(SystemExit, match="CCC"):
            st.main()
        assert not (tmp_path / "tables").exists() or not list((tmp_path / "tables").iterdir())

    def test_main_writes_both_display_csvs(self, st, tmp_path):
        st.main()
        out = tmp_path / "tables"
        assert (out / "table_st07_severe_undercapture_2050_display.csv").exists()
        disp9 = pd.read_csv(out / "table_st09_africa_dispersion_display.csv")
        assert len(disp9) == 8
        assert _no_xlsx(tmp_path) == []

    def test_st17_population_sums_the_fig4_frame_by_class(self, st):
        b = st.load_main_set()
        frame = _fig4_frame(st, b)
        t = st.build_st17_urban_population(b, frame).set_index("capture_class")
        assert t.index.tolist() == ["severe", "moderate", "adequate", "total"]
        assert t["n_2020"].tolist() == [0, 1, 6, 7]        # CCC: 0.04 / 0.05 < 0.80 in floats
        assert t["n_2050"].tolist() == [2, 0, 5, 7]           # AAA and CCC severe
        severe = frame["sev_2050"] == "severe"
        assert t.at["severe", "urban_pop_2050_billion"] == \
            frame.loc[severe, "urban_pop_2050"].sum() / 1e9
        assert t.at["moderate", "urban_pop_2050_billion"] == 0.0
        assert t.at["total", "urban_pop_2020_billion"] == frame["urban_pop_2020"].sum() / 1e9

    def test_st17_population_stops_on_a_class_the_matrix_does_not_have(self, st):
        b = st.load_main_set()
        frame = _fig4_frame(st, b)
        frame.loc[frame["wb_a3"] == "BBB", "sev_2050"] = "severe"
        with pytest.raises(ValueError, match="BBB"):
            st.build_st17_urban_population(b, frame)

    def test_st17_population_stops_unless_the_countries_agree(self, st):
        b = st.load_main_set()
        with pytest.raises(ValueError, match="AAA"):
            st.build_st17_urban_population(b, _fig4_frame(st, b).iloc[1:])
        extra = pd.concat([_fig4_frame(st, b), _fig4_frame(st, b).head(1)])
        with pytest.raises(ValueError, match="AAA"):
            st.build_st17_urban_population(b, extra)

    def test_st17_population_reads_fig4_anchor_codes(self, st):
        """Fig 4 keys countries by the trajectory code (DRC); the country table by
        the remapped one (COD)."""
        b = st.load_main_set()
        b.loc[b["wb_a3"] == "AAA", "wb_a3"] = "COD"
        frame = _fig4_frame(st, b)
        frame.loc[frame["wb_a3"] == "COD", "wb_a3"] = "DRC"
        t = st.build_st17_urban_population(b, frame).set_index("capture_class")
        assert t.at["total", "n_2050"] == 7

    def test_st17_population_stops_on_a_missing_population(self, st):
        b = st.load_main_set()
        frame = _fig4_frame(st, b)
        frame.loc[2, "urban_pop_2050"] = np.nan
        with pytest.raises(ValueError, match="urban population"):
            st.build_st17_urban_population(b, frame)

    def test_the_population_frame_is_the_fig4_scripts(self, monkeypatch):
        calls = []
        fake = types.SimpleNamespace(
            _main_set_anchor=lambda name: calls.append(("anchor", name)) or "A",
            _stakes_inputs=lambda: calls.append(("inputs",)) or ("G", "W", "U", "P"),
            _stakes_frame=lambda *args: calls.append(("frame", args)) or "F")
        mod = _load("07_st07_09_17_21_country_tables", ST_TABLES)
        monkeypatch.setattr(mod, "_fig4", lambda: fake)
        assert mod.fig4_population_frame() == "F"
        assert calls == [("anchor", "adm0_projection_vs_observation.csv"), ("inputs",),
                         ("frame", ("A", "G", "W", "U", "P"))]

    def test_fig4_is_imported_from_this_tree(self):
        mod = _load("07_st07_09_17_21_country_tables", ST_TABLES)
        assert Path(mod._fig4().__file__).resolve() == FIG4.resolve()

    def test_main_writes_the_st17_population_table(self, st, tmp_path):
        st.main()
        t = pd.read_csv(tmp_path / "tables" / "table_st17_urban_population_by_class.csv")
        assert t["capture_class"].tolist() == ["severe", "moderate", "adequate", "total"]
        assert t["n_2050"].tolist() == [2, 0, 5, 7]

    def test_a_class_mismatch_leaves_no_partial_outputs(self, st, tmp_path, monkeypatch):
        def bad():
            frame = _fig4_frame(st, st.load_main_set())
            frame.loc[frame["wb_a3"] == "GGG", "sev_2020"] = "moderate"
            return frame
        monkeypatch.setattr(st, "fig4_population_frame", bad)
        with pytest.raises(ValueError, match="GGG"):
            st.main()
        assert not (tmp_path / "tables").exists() or not list((tmp_path / "tables").iterdir())


# ── 10_st16_wilson_intervals: reverse nesting row, no raw workbook ──────────
class TestSt17:

    @pytest.fixture()
    def mod(self, tmp_path, monkeypatch):
        mod = _load("st16_wilson", ST16)
        master = tmp_path / "country_table.csv"
        _st_master().to_csv(master, index=False)
        monkeypatch.setattr(mod, "COUNTRY_TABLE_CSV", master)
        monkeypatch.setattr(mod, "OUT_DIRS", [tmp_path / "tables"])
        return mod

    def test_reverse_nesting_row_follows_the_nesting_row(self, mod):
        rows = mod.derive_counts()
        names = [r["headline"] for r in rows]
        assert names == ["Beyond-SSP5 share", "Severe (projection captures < 50 % at 2050)",
                         "Severe ∩ Beyond / Severe (nesting)",
                         "Severe ∩ Beyond / Beyond (reverse nesting)",
                         "Africa beyond-SSP5"]
        by = {r["headline"]: r for r in rows}
        nested, reverse = (by["Severe ∩ Beyond / Severe (nesting)"],
                           by["Severe ∩ Beyond / Beyond (reverse nesting)"])
        # severe {AAA, CCC}; above {AAA, BBB, DDD}: 1 of 2 severe, 1 of 3 above
        assert (nested["k"], nested["n"]) == (1, 2)
        assert (reverse["k"], reverse["n"]) == (1, 3)
        assert reverse["subset"] == "Beyond (n = 3)"
        pt, lo, hi = mod.wilson(1, 3)
        assert (reverse["point_pct"], reverse["ci_lo_pct"], reverse["ci_hi_pct"]) == (
            round(pt, 1), round(lo, 1), round(hi, 1))

    def test_main_writes_csv_and_md_only(self, mod, tmp_path):
        mod.main()
        assert sorted(p.name for p in (tmp_path / "tables").iterdir()) == [
            "table_st16_wilson_intervals.csv", "table_st16_wilson_intervals.md"]
        assert not hasattr(mod, "write_xlsx_outputs")


# ── 03_st03_calibration_survivors and 05_st05_ratios_by_group: no raw workbook ──────
def _calib_master() -> pd.DataFrame:
    """Eight countries, perfect projection, two income groups (as in the
    calibration-target tests); the SSPs end below the observation-based 2050 value for
    the odd countries, so they stay above the calibrated range."""
    level = (0.05, 0.10, 0.20, 0.30, 0.45, 0.60, 0.75, 0.90)
    slope = (0.001, 0.002, 0.003, 0.004, 0.002, 0.003, 0.001, -0.001)
    rows = []
    for i, (lv, s) in enumerate(zip(level, slope)):
        base = lv - s
        obs_2050 = base + 31 * s
        ssp = obs_2050 + (-0.01 if i % 2 else 0.01)
        rows.append(dict(wb_a3=f"C{i}", in_main_set=True, country_name=f"Country {i}",
                         income_group=("Low_income", "High_income")[i % 2],
                         climate_zone="A_Tropical", obs_baseline=base, slope_obs=s,
                         obs_2050=obs_2050, fcast_baseline=lv, slope_fut=s,
                         **{c: ssp for c in SSPS}))
    return pd.DataFrame(rows)


class TestNoRawWorkbooks:

    def test_compute_st03_writes_csv_and_md_only(self, tmp_path, monkeypatch):
        mod = _load("st03_ratios", ST03)
        master = tmp_path / "country_table.csv"
        _calib_master().to_csv(master, index=False)
        monkeypatch.setattr(mod, "COUNTRY_TABLE_CSV", master)
        monkeypatch.setattr(mod, "OUT_DIRS", [tmp_path / "tables"])
        mod.main()
        assert sorted(p.name for p in (tmp_path / "tables").iterdir()) == [
            "table_st03_calibration_survivors.csv", "table_st03_calibration_survivors.md"]

    def test_compute_ratios_writes_no_workbook(self, tmp_path, monkeypatch):
        mod = _load("05_st05_ratios_by_group", RATIOS)
        m = _st_master()
        m = m.assign(ssp_med=m["SSP3"], GR=m["slope_fut"] / m["slope_obs"])
        master, traj = tmp_path / "country_table.csv", tmp_path / "traj.csv"
        m.to_csv(master, index=False)
        pd.DataFrame({"wb_a3": m["wb_a3"], "land_area_km2": 1000.0}).to_csv(traj, index=False)
        monkeypatch.setattr(mod, "COUNTRY_TABLE_CSV", master)
        monkeypatch.setattr(mod, "TRAJ_CUR", traj)
        monkeypatch.setattr(mod, "OUT_DIR", tmp_path / "tables")
        mod.main()
        assert (tmp_path / "tables" / "table_st05_ratios_by_group.csv").exists()
        assert _no_xlsx(tmp_path) == []


# ── The isotonic calibration follows ED 4 (slope-1 shift outside) ────────────
class TestIsotonicShift:

    def test_st03_and_st04_use_the_ed04_helper(self):
        assert _load("st03_ratios", ST03).fit_isotonic.__module__ == ED04_MODULE
        assert _load("04_st04_demand_allocation", ST04).fit_isotonic.__module__ == ED04_MODULE

    def test_st03_range_top_continues_beyond_the_fit_support(self):
        st03 = _load("st03_ratios", ST03)
        m = _calib_master()
        top = m["fcast_baseline"].max()                       # 0.90 = fit support max
        m.loc[m["wb_a3"] == "C7", SSPS] = top + 0.05
        row = st03.compute_per_country(m).set_index("wb_a3").loc["C7"]
        # perfect projection: the isotonic fit is the identity on the support, so
        # the shift gives 0.95 where a clip would give 0.90
        assert row["ssp_upper_bound_isotonic_pp"] == pytest.approx(100 * (top + 0.05))

    def test_st04_core_calls_the_helper(self, monkeypatch):
        st04 = _load("04_st04_demand_allocation", ST04)
        calls, real = [], st04.fit_isotonic
        monkeypatch.setattr(st04, "fit_isotonic", lambda f, o: calls.append(1) or real(f, o))
        st04.irreducible_core(_calib_master())
        assert calls == [1]


# ── ST2 backtest: the flip test is written ──────────────────────────────────
def _trajectory_master():
    codes = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    rows = []
    for i, c in enumerate(codes):
        base = 0.05 + 0.05 * i
        rows.append(dict(wb_a3=c, country_name=f"Country {c}", in_main_set=True,
                         income_group=["Low_income", "LowerMiddle_income",
                                       "UpperMiddle_income", "High_income"][i % 4],
                         is_africa=i < 3, beyond_high=i % 2 == 0, within=i % 2 == 1,
                         obs_baseline=base, obs_2050=base + 0.031, ssp_max=base + 0.02))
    return pd.DataFrame(rows)


def _trajectories(master):
    rows = []
    for i, r in master.iterrows():
        for j, p in enumerate(PRODUCTS):
            years = range(2000, 2016) if p == "WSF_1985_2015" else range(2000, 2022)
            for y in years:
                rows.append(dict(product=p, wb_a3=r["wb_a3"], year=y,
                                 u_mean_area=r["obs_baseline"] + 0.001 * (y - 2019)
                                 + 0.002 * j + 0.0001 * ((y * (i + 1)) % 3)))
    return pd.DataFrame(rows)


class TestST02FlipTest:

    def test_main_writes_the_flip_test(self, tmp_path, monkeypatch):
        st02 = _load("02_st02_backtest", ST02)
        master = _trajectory_master()
        obs, mcsv = tmp_path / "cur.csv", tmp_path / "country_table.csv"
        _trajectories(master).to_csv(obs, index=False)
        master.to_csv(mcsv, index=False)
        monkeypatch.setattr(st02, "OBS_CSV", str(obs))
        monkeypatch.setattr(st02, "COUNTRY_TABLE_CSV", str(mcsv))
        monkeypatch.setattr(st02, "OUT_DIR", str(tmp_path / "out"))
        st02.main()
        ft = pd.read_csv(tmp_path / "out" / "table_st02_flip_test.csv")
        assert list(ft.columns) == ["design", "variant", "scale", "n_above",
                                    "med_margin_pp", "med_bias_horizon_pp",
                                    "flips_systematic", "flips_percountry",
                                    "n_within", "gains_within"]
        assert sorted(zip(ft["design"], ft["variant"])) == [
            ("horizon10", "median_series"), ("primary", "matched"), ("primary", "median_series"),
            ("primary", "per_product"), ("secondary", "median_series")]
        assert set(ft["n_above"]) == {3}


# ── ST4 demand vs allocation: y0 = 2020, SSP medians, counterfactual counts ───
def _st04_inputs():
    """Two families x two SSPs on two countries; HOU reports 2015 and 2020."""
    fut_rows, dec_rows = [], []
    for fam, years in (("HOU", (2015, 2020, 2050)), ("ZHANG", (2030, 2050)),
                       ("HUANG", (2050,))):
        for k, ssp in enumerate(("SSP1", "SSP2")):
            for c in ("AAA", "BBB"):
                for y in years:
                    fut_rows.append(dict(family=fam, ssp=ssp, wb_a3=c, year=y,
                                         urban_area_km2=100.0 + (y - 2015) * (1 + k)))
                dec_rows.append(dict(family=fam, ssp=ssp, wb_a3=c, F_g=400.0 + k,
                                     O_g=500.0))
    obs = pd.DataFrame({"wb_a3": ["AAA", "BBB"], "baseline": [100.0, 120.0],
                        "slope": [2.0, 3.0]})
    return pd.DataFrame(fut_rows), pd.DataFrame(dec_rows), obs


class TestST04BaseYear:

    def test_base_year_rule(self):
        st04 = _load("04_st04_demand_allocation", ST04)
        assert st04.budget_base_year([2015, 2020, 2025, 2050]) == 2020   # HOU
        assert st04.budget_base_year([2010, 2020, 2030]) == 2020         # GAO
        assert st04.budget_base_year([2030, 2050, 2070]) == 2030         # ZHANG
        assert st04.budget_base_year([2050]) is None                     # HUANG

    def test_budget_starts_in_2020_for_hou(self):
        st04 = _load("04_st04_demand_allocation", ST04)
        fut, dec, obs = _st04_inputs()
        budget = st04.family_budget_table(dec, fut, obs).set_index(["family", "ssp"])
        hou = budget.loc[("HOU", "SSP1")]
        assert hou["y0"] == 2020
        assert hou["F_g_y0_km2"] == 2 * (100.0 + 5)          # the 2020 layer
        # observed level in y0: the 2019-centred baseline plus (y0 - 2019) years
        # of observed slope: 2020 -> 102 + 123
        assert hou["O_g_y0_km2"] == pytest.approx(225.0)
        assert hou["baseline_ratio_F_over_O"] == pytest.approx(210.0 / 225.0)
        assert hou["growth_ratio_F_over_O"] == pytest.approx(((400.0 - 210.0) / 30) / 5.0)
        zhang = budget.loc[("ZHANG", "SSP1")]
        assert zhang["y0"] == 2030
        assert zhang["O_g_y0_km2"] == pytest.approx((100 + 11 * 2) + (120 + 11 * 3))
        assert np.isnan(budget.loc[("HUANG", "SSP2"), "baseline_ratio_F_over_O"])

    def test_ssp_median_table_is_what_st4_shows(self):
        st04 = _load("04_st04_demand_allocation", ST04)
        budget = pd.DataFrame({
            "family": ["CHEN"] * 3 + ["HUANG"] * 3, "ssp": ["SSP1", "SSP2", "SSP3"] * 2,
            "y0": [2020.0] * 3 + [np.nan] * 3,
            "budget_ratio_F_over_O": [0.6, 0.9, 0.3, 1.2, 1.3, 1.1],
            "baseline_ratio_F_over_O": [0.5, 0.7, 0.6] + [np.nan] * 3,
            "growth_ratio_F_over_O": [0.4, 0.2, 0.8] + [np.nan] * 3})
        med = st04.family_budget_ssp_median(budget).set_index("family")
        assert med.loc["CHEN", ["budget_ratio_F_over_O", "baseline_ratio_F_over_O",
                                "growth_ratio_F_over_O"]].tolist() == [0.6, 0.6, 0.4]
        assert med.loc["CHEN", "n_ssp"] == 3 and med.loc["CHEN", "y0"] == 2020
        assert med.loc["HUANG", "budget_ratio_F_over_O"] == 1.2
        assert np.isnan(med.loc["HUANG", "growth_ratio_F_over_O"])

    def test_ssp_median_table_stops_on_two_base_years(self):
        st04 = _load("04_st04_demand_allocation", ST04)
        budget = pd.DataFrame({"family": ["CHEN", "CHEN"], "ssp": ["SSP1", "SSP2"],
                               "y0": [2020.0, 2015.0],
                               "budget_ratio_F_over_O": [0.6, 0.7],
                               "baseline_ratio_F_over_O": [0.5, 0.6],
                               "growth_ratio_F_over_O": [0.4, 0.5]})
        with pytest.raises(ValueError, match="CHEN"):
            st04.family_budget_ssp_median(budget)

    def test_the_base_year_rules_are_documented(self):
        """ZHANG (no 2020 layer) starts in 2030 and is compared with the
        observed level in 2030; HUANG (2050 only) has no baseline or growth
        ratio."""
        st04 = _load("04_st04_demand_allocation", ST04)
        doc = " ".join(st04.__doc__.split())
        assert "ZHANG has no 2020 layer, so its y0 is 2030" in doc
        assert "the observed level in 2030" in doc
        assert "HUANG has a 2050 layer only" in doc

    def test_counterfactual_table(self):
        st04 = _load("04_st04_demand_allocation", ST04)
        cf_n = {"c0": (3, 2, 1, 6), "c1": (2, 3, 1, 6), "c2": (6, 0, 0, 6)}
        t = st04.counterfactual_table(cf_n, {"c0": 3, "c1": 2, "c2": 3},
                                    {"c0": 1.4, "c1": 1.1, "c2": 1.2}, 3)
        assert t["scenario"].tolist() == ["c0", "c1", "c2"]
        c1 = t.set_index("scenario").loc["c1"]
        assert (c1["above"], c1["still_above"], c1["n_above_main"]) == (2, 2, 3)
        assert c1["label"] == st04.CF_LABELS["c1"]


# ── ST22: shares and intervals are written unrounded ────────────────────────
class TestST22Precision:

    def test_main_writes_unrounded_values(self, tmp_path, monkeypatch):
        """A 2-dp CSV would make ST22 show 39.6 % (39.55) for 70/177 = 39.548 %."""
        st22 = _load("13_st22_effective_n_wilson", ST22)
        master, moran = tmp_path / "country_table.csv", tmp_path / "moran.csv"
        m = _st_master()
        m.assign(within=~m["beyond_high"] & ~m["beyond_low"]).to_csv(master, index=False)
        pd.DataFrame({"block": ["moran_resid"], "quantity": ["I_knn6"],
                      "value": [0.18]}).to_csv(moran, index=False)
        monkeypatch.setattr(st22, "COUNTRY_TABLE_CSV", master)
        monkeypatch.setattr(st22, "MORAN_CSV", moran)
        monkeypatch.setattr(st22, "OUT_DIR", tmp_path / "tables")
        monkeypatch.setattr(st22, "check_gate", lambda counts: None)
        st22.main()
        t = pd.read_csv(tmp_path / "tables" / "table_st22_effective_n_wilson.csv").set_index("headline")
        n = int(m["in_main_set"].sum())                     # AAA and CCC are severe
        assert t.at["Severe under-capture 2050", "share_pct"] == 100 * (2 / n)
        _, hi = st22.wilson(2 / n, n * st22.effective_fraction(0.18))
        assert t.at["Severe under-capture 2050", "wilson_hi_effn"] == 100 * hi


# ── Crosstab: ST8 next to the other table outputs ───────────────────────────
def _crosstab_inputs(tmp_path: Path) -> pd.DataFrame:
    """The crosstab's trajectory and anchor-test inputs under tmp_path."""
    adm0 = tmp_path / "03_country_series" / "ADM0"
    adm0.mkdir(parents=True)
    master = _trajectory_master()
    _trajectories(master).to_csv(
        adm0 / "urban_land_observed.csv", index=False)
    pd.DataFrame([dict(product=f"GAO_{s}", wb_a3=c, year=y, u_mean_area=v)
                  for c, v in zip(master["wb_a3"], master["obs_2050"])
                  for s in SSPS for y in (2020, 2050)]).to_csv(
        adm0 / "urban_land_projected.csv", index=False)
    anchor = tmp_path / "05_country_comparison" / "adm0_projection_vs_observation.csv"
    anchor.parent.mkdir(parents=True)
    master.assign(slope_obs=0.001, fcast_baseline=master["obs_baseline"],
                  slope_fut=0.0002).to_csv(anchor, index=False)
    return master


def _point_crosstab(mod, monkeypatch, out: Path, codes: set, n: int) -> list:
    """Point the crosstab at `out`, with the main analysis set (option "B") = `codes`
    and gate n = `n`;
    returns the options load_canonical_countries is called with."""
    calls = []
    monkeypatch.setattr(mod, "_OUT", str(out))
    monkeypatch.setattr(mod, "load_canonical_countries",
                        lambda option: calls.append(option) or set(codes))
    monkeypatch.setattr(mod, "HEADLINE_GATE", {**mod.HEADLINE_GATE, "n": n})
    return calls


class TestCrosstabSt8:

    def test_crosstab_table_has_totals(self):
        mod = _load("crosstab", CROSSTAB)
        ct = pd.DataFrame([[3, 1, 0], [2, 4, 1]], index=["Severe", "Moderate"],
                          columns=["Beyond", "Within", "Below"])
        t = mod.crosstab_table(ct).set_index("capture_class_2050")
        assert list(t.index) == ["severe", "moderate", "adequate", "column_total"]
        assert t.loc["column_total"].tolist() == [5, 5, 1, 11]
        assert t["row_total"].tolist() == [4, 7, 0, 11]
        assert list(ct.index) == ["Severe", "Moderate"]          # input untouched

    def test_main_writes_st8_into_the_tables_dir(self, tmp_path, monkeypatch):
        mod = _load("crosstab", CROSSTAB)
        master = _crosstab_inputs(tmp_path)
        _point_crosstab(mod, monkeypatch, tmp_path, set(master["wb_a3"]), 6)
        mod.main()
        si = tmp_path / "08_tables"
        t = pd.read_csv(si / "table_st08_severity_vs_ssp_range.csv")
        assert t.set_index("capture_class_2050").at["column_total", "row_total"] == 6
        assert len(pd.read_csv(si / "table_st08_severity_vs_ssp_range_countries.csv")) == 6

    def test_the_country_set_is_b_whatever_paper_scope_says(self, tmp_path, monkeypatch):
        """Under PAPER_SCOPE=si the scope-aware loader would return the full
        coverage set (N = 196); the crosstab asks for option "B" directly."""
        mod = _load("crosstab", CROSSTAB)
        master = _crosstab_inputs(tmp_path)
        monkeypatch.setenv("PAPER_SCOPE", "si")
        calls = _point_crosstab(mod, monkeypatch, tmp_path, set(master["wb_a3"]), 6)
        mod.main()
        assert calls == ["B"]
        assert not hasattr(mod, "load_paper_countries")

    def test_a_country_count_off_the_gate_stops_before_writing(self, tmp_path, monkeypatch):
        mod = _load("crosstab", CROSSTAB)
        master = _crosstab_inputs(tmp_path)
        _point_crosstab(mod, monkeypatch, tmp_path, set(master["wb_a3"]), 7)
        before = sorted(tmp_path.rglob("*"))
        with pytest.raises(SystemExit, match="HEADLINE_GATE"):
            mod.main()
        assert sorted(tmp_path.rglob("*")) == before


# ── ST1 and ST20: the main analysis set (option B) whatever PAPER_SCOPE says ───
class TestSetBPinned:
    """No Supplementary Table producer reads the scope-aware
    load_paper_countries(), which returns the full coverage set (N = 196)
    under PAPER_SCOPE=si."""

    def test_st01_reads_set_b(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PROJ_OUT_ROOT", str(tmp_path))
        monkeypatch.setenv("PAPER_SCOPE", "si")
        st01 = _load("01_st01_classification_bootstrap", ST01)
        master = _crosstab_inputs(tmp_path)
        master.to_csv(tmp_path / "master.csv", index=False)
        monkeypatch.setattr(st01, "TRAJ_DIR", str(tmp_path / "03_country_series" / "ADM0"))
        monkeypatch.setattr(st01, "COUNTRY_TABLE_CSV", str(tmp_path / "master.csv"))
        keep, calls = set(master["wb_a3"][:4]), []
        monkeypatch.setattr(st01, "load_canonical_countries",
                            lambda option: calls.append(option) or set(keep))
        cur, fut, _ = st01.load_inputs()
        assert calls == ["B"]
        assert set(cur["wb_a3"]) == keep and set(fut["wb_a3"]) == keep
        assert not hasattr(st01, "load_paper_countries")

    def test_st20_reads_set_b(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PAPER_SCOPE", "si")
        st20 = _load("11_st20_leave_product_out", ST20)
        master = _trajectory_master()
        traj = tmp_path / "03_country_series" / "ADM0"
        traj.mkdir(parents=True)
        _trajectories(master).to_csv(
            traj / "urban_land_observed.csv", index=False)
        pd.DataFrame([dict(product=f"{f}_{s}", wb_a3=c, year=2050, u_mean_area=0.2)
                      for f in st20.MODEL_FAMILIES for s in SSPS for c in master["wb_a3"]]
                     ).to_csv(traj / "urban_land_projected.csv",
                              index=False)
        monkeypatch.setattr(st20, "_OUT", str(tmp_path))
        calls = []

        class Loaded(Exception):
            """Stops main() once the country set is read."""

        def loader(option):
            calls.append(option)
            raise Loaded

        monkeypatch.setattr(st20, "load_canonical_countries", loader)
        with pytest.raises(Loaded):
            st20.main()
        assert calls == ["B"]
        assert not hasattr(st20, "load_paper_countries")


# ── 09_st13_threshold_sweep: threshold sweep ────────────────────────────────
def _projection_vs_observation():
    """Mismatch 1 %, 3 %, 15 %, 40 % and 60 % on five units."""
    mism = {"AAA": 1, "BBB": 3, "CCC": 15, "DDD": 40, "EEE": 60}
    return pd.DataFrame([{"wb_a3": c, **{f"fail_{t}pct": m > t
                                          for t in (2, 5, 10, 20, 30, 50)}}
                         for c, m in mism.items()])


class TestSt13:

    def test_counts_shares_and_delta(self):
        mod = _load("st13_threshold", ST13)
        t = mod.sweep(_projection_vs_observation(), {"BBB", "CCC", "DDD"},
                      {"AAA", "BBB", "CCC", "DDD", "EEE"}).set_index("threshold_pct")
        assert list(t.index) == [2, 5, 10, 20, 30, 50]
        assert t.loc[2, ["main_n", "main_N", "full_n", "full_N"]].tolist() == [3, 3, 4, 5]
        assert t.loc[20, ["main_n", "full_n"]].tolist() == [1, 2]
        assert t.loc[50, ["main_n", "full_n"]].tolist() == [0, 1]
        assert t.loc[20, "main_share_pct"] == pytest.approx(100 / 3)
        # the difference comes from the unrounded shares
        assert t.loc[20, "delta_pp"] == pytest.approx(100 / 3 - 40.0)

    def test_a_country_missing_from_the_projection_vs_observation_stops(self):
        mod = _load("st13_threshold", ST13)
        with pytest.raises(ValueError, match="XXX"):
            mod.sweep(_projection_vs_observation(), {"AAA", "XXX"}, {"AAA"})

    def test_a_missing_flag_stops(self):
        mod = _load("st13_threshold", ST13)
        anchor = _projection_vs_observation().astype({"fail_20pct": object})
        anchor.loc[anchor["wb_a3"] == "CCC", "fail_20pct"] = np.nan
        with pytest.raises(ValueError, match="CCC"):
            mod.sweep(anchor, {"CCC"}, {"CCC"})

    def test_duplicate_units_stop(self):
        mod = _load("st13_threshold", ST13)
        dup = pd.concat([_projection_vs_observation(), _projection_vs_observation().head(1)])
        with pytest.raises(ValueError, match="duplicate"):
            mod.sweep(dup, {"AAA"}, {"AAA"})

    def test_main_writes_csv_and_md(self, tmp_path, monkeypatch):
        mod = _load("st13_threshold", ST13)
        anchor = tmp_path / "adm0_projection_vs_observation.csv"
        _projection_vs_observation().to_csv(anchor, index=False)
        monkeypatch.setattr(mod, "ANCHOR_CSV", anchor)
        monkeypatch.setattr(mod, "OUT_DIR", tmp_path / "tables")
        monkeypatch.setattr(mod, "country_sets", lambda: ({"AAA", "BBB"},
                                                          {"AAA", "BBB", "CCC"}))
        mod.main()
        csv = pd.read_csv(tmp_path / "tables" / "table_st13_threshold_sweep.csv")
        assert csv["main_n"].tolist() == [1, 0, 0, 0, 0, 0]
        md = (tmp_path / "tables" / "table_st13_threshold_sweep.md").read_text()
        assert "| ±2 % | 1 / 2 | 50.0 | 2 / 3 | 66.7 | -16.7 pp |" in md

SI_TABLES = REPO / "08_tables"

XLSX_TABLES = REPO / "09_supplementary_data" / "workbook_tables.py"

TABLES_OUT = REPO / "data" / "derived" / "08_tables"

INTERNAL = re.compile(r"(?i)paper-?b\b|d-valid|b-style|canonical-6")


def _load_labels(name, path):
    """Import a script by path once (registered before exec: Python 3.13)."""
    key = f"labels_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return sys.modules[key]


def _master() -> pd.DataFrame:
    """Four main-set countries (two African) and one outside the main set."""
    rows = []
    for code, in_set, africa, base, slope, fcast, slope_fut, ssp_max in (
            ("AAA", True, True, 0.10, 0.010, 0.10, 0.0005, 0.20),
            ("BBB", True, True, 0.20, 0.004, 0.20, 0.0030, 0.25),
            ("CCC", True, False, 0.30, 0.006, 0.32, 0.0050, 0.40),
            ("DDD", True, False, 0.40, 0.002, 0.41, 0.0020, 0.60),
            ("ZZZ", False, False, 0.15, 0.001, 0.01, 0.0000, 0.40)):
        obs_2050 = base + 31 * slope
        rows.append(dict(
            wb_a3=code, in_main_set=in_set, is_africa=africa, country_name=f"Country {code}",
            income_group="Low_income", climate_zone="A_Tropical", obs_baseline=base,
            slope_obs=slope, obs_2050=obs_2050, fcast_baseline=fcast, slope_fut=slope_fut,
            ssp_med=ssp_max / 2, GR=slope_fut / slope, beyond_high=obs_2050 > ssp_max,
            **dict(zip(SSPS, np.linspace(ssp_max / 2, ssp_max, 5)))))
    return pd.DataFrame(rows)


def _strings(frame: pd.DataFrame) -> list[str]:
    return [str(v) for v in frame.to_numpy().ravel() if isinstance(v, str)] + list(frame.columns)


class TestSt03Roster:

    def test_roster_has_no_region_column(self):
        mod = _load_labels("st03", ST03)
        per_country = pd.DataFrame({
            "wb_a3": ["AAA", "BBB"], "country_name": ["Country AAA", "Country BBB"],
            "income_group": ["Low_income", "High_income"],
            "climate_zone": ["A_Tropical", "B_Arid"], "irreducible": [True, False],
            "obs_2050_pp": [6.0, 3.0], "ssp_upper_bound_global_affine_pp": [1.0, 4.0],
            "ssp_upper_bound_income_affine_pp": [1.1, 4.1],
            "ssp_upper_bound_isotonic_pp": [1.2, 4.2], "gap_min_pp": [4.8, -1.2]})
        roster = mod.build_roster(per_country)
        assert list(roster.columns) == [
            "iso3", "country_name", "income_group", "climate_zone", "obs_2050_pp",
            "ssp_upper_bound_global_affine_pp", "ssp_upper_bound_income_affine_pp",
            "ssp_upper_bound_isotonic_pp", "gap_min_pp"]
        assert roster["iso3"].tolist() == ["AAA"]


class TestSt17Labels:

    @pytest.fixture()
    def rows(self, tmp_path, monkeypatch):
        mod = _load_labels("st16", ST16)
        master = tmp_path / "country_table.csv"
        _master().to_csv(master, index=False)
        monkeypatch.setattr(mod, "COUNTRY_TABLE_CSV", master)
        return {r["headline"]: r for r in mod.derive_counts()}

    def test_denominators_name_the_main_analysis_set(self, rows):
        assert rows["Beyond-SSP5 share"]["subset"] == "Main analysis set (N = 4)"
        assert rows["Severe (projection captures < 50 % at 2050)"]["subset"] == (
            "Main analysis set (N = 4)")
        africa = rows["Africa beyond-SSP5"]
        assert africa["subset"] == "African countries (N = 2)"
        assert africa["n"] == 2

    def test_no_internal_set_name_in_any_row(self, rows):
        text = [str(v) for r in rows.values() for v in r.values()]
        assert [t for t in text if INTERNAL.search(t)] == []

    def test_workbook_labels_read_the_raw_labels(self):
        st = _load_labels("workbook_tables", XLSX_TABLES)
        assert st._st16_subset("Main analysis set (N = 177)") == "Main analysis set (N = 177)"
        assert st._st16_subset("African countries (N = 53)") == "African countries (N = 53)"
        assert st.ST16_HEADLINES["Africa beyond-SSP5"] == "African countries above SSP range"
        assert [k for k in st.ST16_HEADLINES if INTERNAL.search(k)] == []
        with pytest.raises(KeyError):          # an unmapped subset label stops the build
            st._st16_subset("Option B (N = 177)")


class TestSt05Labels:

    def test_all_country_row_is_called_global(self, tmp_path, monkeypatch):
        mod = _load_labels("ratios", RATIOS)
        m = _master()
        master, traj = tmp_path / "country_table.csv", tmp_path / "traj.csv"
        m.to_csv(master, index=False)
        pd.DataFrame({"wb_a3": m["wb_a3"], "land_area_km2": 1000.0}).to_csv(traj, index=False)
        monkeypatch.setattr(mod, "COUNTRY_TABLE_CSV", master)
        monkeypatch.setattr(mod, "TRAJ_CUR", traj)
        monkeypatch.setattr(mod, "OUT_DIR", tmp_path / "tables")
        mod.main()
        out = tmp_path / "tables"
        region = pd.read_csv(out / "table_st05_ratios_by_region.csv")
        assert region["group"].tolist()[0] == "Global"
        for name in ("table_st05_ratios_by_region.csv", "table_st05_ratios_by_group.csv"):
            assert [s for s in _strings(pd.read_csv(out / name)) if INTERNAL.search(s)] == []
        assert not INTERNAL.search((out / "table_st05_ratios_by_group.md").read_text())

    def test_workbook_reads_the_global_row(self):
        st = _load_labels("workbook_tables", XLSX_TABLES)
        assert st.ST5_GROUPS["Global"] == "Global"
        assert [k for k in st.ST5_GROUPS if INTERNAL.search(k)] == []


class TestST04Note:

    def test_summary_names_the_main_set_and_the_adopted_specification(self):
        src = inspect.getsource(_load_labels("st04", ST04).write_summary)
        assert not INTERNAL.search(src)
        assert "main analysis set (N=177)" in src
        assert "adopted specification of" in src
        assert not re.search(r"adopted[- ]spec\b", src)


@pytest.mark.skipif(not TABLES_OUT.is_dir(), reason="no derived data in this checkout")
def test_deposited_table_outputs_carry_no_internal_set_name():
    """The table outputs of the derived archive (not the country table, whose in_main_set
    column name is documented in country_table_columns.md)."""
    hits = []
    for path in sorted(TABLES_OUT.glob("*")):
        if path.suffix in {".csv", ".md"}:
            hits += [f"{path.name}: {m.group(0)}"
                     for m in INTERNAL.finditer(path.read_text(encoding="utf-8"))]
    assert hits == []
    roster = pd.read_csv(TABLES_OUT / "table_st03_calibration_survivors.csv")
    assert "region" not in roster.columns
