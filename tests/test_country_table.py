#!/usr/bin/env python3
"""
The country table (01_country_table), the Fig 5 source data
(02_fig05_source_data) and the SSP aggregation-rule sensitivity.

- the country table takes the degenerate-range threshold from
  pipeline_config (1e-5, as Fig 5) and carries R_c and log2 R_c; so does the
  Fig 5 source
- the country-table dictionary describes every column and the grouping
  overrides
- the SSP-aggregation table note names the products behind obs_2050
- the SSP aggregation-rule sensitivity is source data for Supplementary Note 1, not
  a Supplementary Table: its producer writes the CSV and the Markdown only,
  under a heading that claims no table number
- the Fig 5 source holds main-set African rows and is gated on HEADLINE_GATE
"""

import importlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ── Tree layout ──────────────────────────────────────────────────────────────
REPO = Path(__file__).resolve().parent.parent                    # release root

sys.path.insert(0, str(REPO / "src"))

COUNTRY_TABLE_PY = REPO / "06_country_table" / "01_country_table.py"

REGEN_FIG5 = REPO / "06_country_table" / "02_fig05_source_data.py"

AGG_SENS = REPO / "08_tables" / "14_methods_ssp_aggregation.py"

CFG = "urban_land_projections.pipeline_config"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # register before exec (Python 3.13 dataclass rule)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def bam():
    return _load("country_master_under_test", COUNTRY_TABLE_PY)


# ── ADM0 country table ───────────────────────────────────────────────────────

def _write_master_inputs(root, widths):
    """CURRENT: C3S at 0.02 + 0.001/yr (obs_2050 = 0.060). FUTURE 2050: SSP1 at
    ssp_max - width, SSP2-5 at ssp_max = 0.05 (0 for widths given as None)."""
    root.mkdir(parents=True, exist_ok=True)
    cur = [{"product": "C3S", "wb_a3": c, "year": y, "u_mean_area": 0.02 + 0.001 * (y - 2010)}
           for c in widths for y in range(2010, 2021)]
    fut = []
    for c, w in widths.items():
        top = 0.0 if w is None else 0.05
        for k in range(1, 6):
            fut.append({"product": f"GAO_SSP{k}", "wb_a3": c, "year": 2050,
                        "u_mean_area": top - (w or 0.0) if k == 1 else top})
    pd.DataFrame(cur).to_csv(root / "cur.csv", index=False)
    pd.DataFrame(fut).to_csv(root / "fut.csv", index=False)
    return root / "cur.csv", root / "fut.csv"


class TestMasterEnvelope:

    def test_threshold_is_the_shared_config_constant(self, bam):
        cfg = importlib.import_module(CFG)
        assert bam.DEGENERATE_ENVELOPE_EPS == cfg.DEGENERATE_ENVELOPE_EPS == 1e-5
        assert "DEGENERATE_ENVELOPE_EPS =" not in COUNTRY_TABLE_PY.read_text()

    def test_degenerate_flags_and_ratio(self, bam, tmp_path, monkeypatch):
        cur, fut = _write_master_inputs(tmp_path, {"AAA": 0.0, "BBB": 5e-6, "CCC": 5e-4,
                                                   "DDD": None})
        monkeypatch.setattr(bam, "CUR_CSV", cur)
        monkeypatch.setattr(bam, "FUT_CSV", fut)
        monkeypatch.setattr(bam, "REQUIRE_ONE_RCP", False)
        m = bam.compute_ssp_range_per_country().set_index("wb_a3")
        assert m["near_zero_ssp_range"].to_dict() == {"AAA": True, "BBB": True, "CCC": False,
                                               "DDD": True}
        assert "D_i" not in m.columns
        assert m.loc[["AAA", "BBB", "CCC"], "R_c"].to_numpy() == pytest.approx(0.060 / 0.05)
        assert m.loc["CCC", "log2_R_c"] == pytest.approx(np.log2(0.060 / 0.05))
        assert np.isnan(m.loc["DDD", "R_c"]) and np.isnan(m.loc["DDD", "log2_R_c"])

    def test_master_columns_include_the_ratio(self, bam):
        cols = bam.MASTER_COLUMNS
        assert cols.index("R_c") == cols.index("closest_SSP") + 1
        assert cols.index("log2_R_c") == cols.index("R_c") + 1

    def test_dictionary_describes_every_column(self, bam, tmp_path, monkeypatch):
        monkeypatch.setattr(bam, "OUT_DICT", tmp_path / "dict.md")
        bam.write_dictionary(pd.DataFrame(columns=bam.MASTER_COLUMNS))
        text = (tmp_path / "dict.md").read_text()
        assert "| `?` |" not in text
        assert "1e-05" in text and "1e-3" not in text      # threshold from pipeline_config
        import re
        assert not re.search(r"(?i)paper[-_ ]?b\b", text.replace("in_main_set", ""))
        rows = {line.split("|")[1].strip(" `"): line
                for line in text.splitlines() if line.startswith("| `")}
        assert set(rows) == set(bam.MASTER_COLUMNS)
        assert "1e-05" in rows["near_zero_ssp_range"]
        assert "obs_2050 / ssp_max" in rows["R_c"]
        assert not {"tier", "D_i", "D_status"} & set(rows)
        assert "01_income_urbanization_groups" in rows["income_group"] and "Venezuela" in rows["income_group"]
        assert ("Kosovo" in rows["urban_pct_2024"]
                and "World Urbanization Prospects" in rows["urban_pct_2024"])

    def test_canonical_africa_degenerate_set(self, bam):
        if not (bam.CUR_CSV.is_file() and bam.FUT_CSV.is_file() and bam.OUT_CSV.is_file()):
            pytest.skip("deposited trajectories / country table not available")
        cfg = importlib.import_module(CFG)
        products = pd.read_csv(bam.FUT_CSV, usecols=["product"])["product"].unique()
        if cfg.one_rcp_problems(products):
            pytest.skip("deposited FUTURE table is not the one-RCP ensemble (it holds "
                        "the pooled 44-product table)")
        master = pd.read_csv(bam.OUT_CSV)
        africa = set(master.loc[master["is_africa"].eq(True) & master["in_main_set"].eq(True),
                                "wb_a3"])
        env = bam.compute_ssp_range_per_country()
        env["wb_a3"] = env["wb_a3"].map(lambda c: cfg.ANCHOR_TO_WB.get(c, c))
        env = env.drop_duplicates("wb_a3").set_index("wb_a3")
        assert len(africa) == 53
        assert set(env.index[env["near_zero_ssp_range"].astype(bool)]) & africa == {"COM", "CPV"}


class TestFig5Source:

    def test_fig5_source_carries_the_ratio(self, tmp_path):
        regen = _load("regen_fig5", REGEN_FIG5)
        cols = list(regen.FIG5_COLUMNS)
        assert "R_c" in cols and "log2_R_c" in cols
        master = pd.DataFrame({c: [np.nan, np.nan] for c in cols})
        master["wb_a3"] = ["COM", "USA"]
        master["is_africa"] = [True, False]
        master["in_main_set"] = [True, True]
        master["beyond_high"], master["beyond_low"] = [True, False], [False, False]
        master["within"] = [False, True]
        master["obs_2050"], master["ssp_max"] = [0.06, 0.10], [0.05, 0.20]
        master["R_c"] = master["obs_2050"] / master["ssp_max"]
        master["log2_R_c"] = np.log2(master["R_c"])
        master.to_csv(tmp_path / "master.csv", index=False)
        regen.regenerate(tmp_path / "master.csv", [tmp_path / "fig5.csv"])
        out = pd.read_csv(tmp_path / "fig5.csv")
        assert list(out["wb_a3"]) == ["COM"]
        assert out.loc[0, "R_c"] == pytest.approx(1.2)
        assert out.loc[0, "log2_R_c"] == pytest.approx(np.log2(1.2))

    def _africa_master(self, path, regen, status):
        """status: {code: (above, within, below, in_main_set)} for African rows, plus USA."""
        cols = list(regen.FIG5_COLUMNS)
        rows = [{**{c: np.nan for c in cols}, "wb_a3": k, "is_africa": True,
                 "beyond_high": a, "within": w, "beyond_low": b, "in_main_set": pb}
                for k, (a, w, b, pb) in status.items()]
        rows.append({**{c: np.nan for c in cols}, "wb_a3": "USA", "is_africa": False,
                     "beyond_high": True, "within": False, "beyond_low": False,
                     "in_main_set": True})
        pd.DataFrame(rows).to_csv(path, index=False)

    def test_rows_are_main_set_african_countries(self, tmp_path):
        regen = _load("regen_fig5", REGEN_FIG5)
        self._africa_master(tmp_path / "m.csv", regen, {
            "COM": (True, False, False, True), "CPV": (False, True, False, True),
            "ESH": (True, False, False, False)})            # not in the main analysis set
        n = regen.regenerate(tmp_path / "m.csv", [tmp_path / "f5.csv"],
                             gate={"africa_n": 2, "africa_above": 1})
        assert n == 1
        assert list(pd.read_csv(tmp_path / "f5.csv")["wb_a3"]) == ["COM", "CPV"]

    @pytest.mark.parametrize("gate", [{"africa_n": 2, "africa_above": 2},    # one flipped
                                      {"africa_n": 3, "africa_above": 1}])   # row count
    def test_gate_stops_before_writing(self, tmp_path, gate):
        regen = _load("regen_fig5", REGEN_FIG5)
        self._africa_master(tmp_path / "m.csv", regen, {
            "COM": (True, False, False, True), "CPV": (False, True, False, True)})
        with pytest.raises(SystemExit):
            regen.regenerate(tmp_path / "m.csv", [tmp_path / "f5.csv"], gate=gate)
        assert not (tmp_path / "f5.csv").exists()

    def test_status_flags_must_partition_the_rows(self, tmp_path):
        regen = _load("regen_fig5", REGEN_FIG5)
        self._africa_master(tmp_path / "m.csv", regen, {
            "COM": (True, False, False, True), "CPV": (False, False, False, True)})
        with pytest.raises(SystemExit, match="above"):
            regen.regenerate(tmp_path / "m.csv", [tmp_path / "f5.csv"],
                             gate={"africa_n": 2, "africa_above": 1})


# ── SSP-aggregation table note ───────────────────────────────────────────────

class TestAggregationNote:

    @pytest.fixture(scope="class")
    def agg(self):
        return _load("agg_sensitivity", AGG_SENS)

    def test_note_names_level_and_slope_products(self, agg):
        rows = ([("C3S", y) for y in range(2000, 2022)]
                + [("GHSL", y) for y in (2000, 2010, 2015, 2020)]
                + [("WSF_1985_2015", y) for y in range(1985, 2016)]
                + [("ESRI", y) for y in range(2017, 2022)])
        basis = agg.observed_basis(pd.DataFrame(rows, columns=["product", "year"]))
        note = agg.notes(0.0, basis)[0]
        assert ("median 2018–2020 level of the two canonical satellite products observed "
                "in 2018–2020 (WSF 1985–2015 ends in 2015)") in note
        assert "the three products' Theil–Sen slopes" in note
        assert "GHSL: 2010, 2015 and 2020" in note and "WSF 1985–2015: 2010–2015" in note
        assert "ESRI" not in note and "six canonical" not in note

    def test_deposited_text_has_no_internal_set_names(self, agg):
        import re
        summary = {"forecast_rows_per_ssp": "7/7/7/7/7", "n_countries": 177,
                   "above": 140, "within": 29, "below": 8, "above_pct": 79.1,
                   "pop_above_2050_bn": 7.9, "africa_above": 42, "africa_n": 53,
                   "rest_above": 98, "rest_n": 124, "severe_n": 70,
                   "severe_urban_lower_bn": 0.84, "severe_urban_upper_bn": 1.15,
                   "severe_n_ex_china": 70, "severe_urban_lower_ex_china_bn": 0.84,
                   "severe_urban_upper_ex_china_bn": 1.15, "china_cap50": 0.509,
                   "n_status_changed": 0, "n_severe_changed": 0}
        summ = {r: {**summary, "rule": r, "rule_label": label}
                for r, label in agg.RULE_LABELS.items()}
        sweep = [{"pick": dict(agg.SCENARIO_RCP), **summ[agg.MAIN_RULE]}]
        cap = agg.caption(summ, sweep, ["chen", "he", "hou"], {"lower": 0.83, "upper": 1.13})
        primary = agg.primary_table(summ)
        notes = agg.notes(2e-16, agg.observed_basis(
            pd.DataFrame({"product": "C3S", "year": range(2010, 2021)})))
        text = agg.render_md(cap, primary, notes, {}, [])
        assert not re.search(r"(?i)paper[-_ ]?b\b", text)
        assert "main analysis set (N = 177)" in text


# ── The aggregation-rule sensitivity is source data for Supplementary Note 1 ──
AGG_STEM = "methods_ssp_aggregation"

AGG_HEADING = ("# Sensitivity of the 2050 SSP-range classification to the SSP aggregation "
               "rule (source data for Supplementary Note 1)")


def _agg_frame(agg) -> pd.DataFrame:
    """One rule's country frame (index wb_a3), as main() gets it from run_rules():
    AAA above the SSP range and severe, CHN and CCC within."""
    rows = [{"wb_a3": code, "country_name": f"Country {code}", "pop_2050": 1e8 * (i + 1),
             "urban_pct_2024": 50.0, "in_main_set": True, "is_africa": code == "AAA",
             "obs_baseline": 0.1, "fcast_baseline": 0.1, "u_norm": 1.0, "slope_obs": 0.01,
             "slope_fut": 0.001 if above else 0.01, "GR": 1.0, "obs_2050": 0.41,
             **{s: 0.3 for s in agg.SSPS}, "ssp_min": 0.3, "ssp_max": 0.3 if above else 0.5,
             "beyond_high": above, "beyond_low": False, "within": not above}
            for i, (code, above) in enumerate((("AAA", True), ("CHN", False), ("CCC", False)))]
    return pd.DataFrame(rows).set_index("wb_a3")


class TestAggregationOutputs:

    @pytest.fixture(scope="class")
    def agg(self):
        return _load("agg_outputs", AGG_SENS)

    @pytest.fixture
    def out(self, agg, tmp_path, monkeypatch):
        """main() on synthetic rule frames (run_rules and the inputs patched);
        returns the folder it wrote into."""
        frame = _agg_frame(agg)
        wup, cur = tmp_path / "wup.csv", tmp_path / "cur.csv"
        pd.DataFrame({"iso3": frame.index, "urban_pct_2050": 60.0}).to_csv(wup, index=False)
        pd.DataFrame({"product": "C3S", "year": range(2010, 2021)}).to_csv(cur, index=False)

        def run_rules(master, fut, wup_table):
            summ = {r: agg.summarize(r, frame, wup_table, "7/7/7/7/7") for r in agg.RULE_LABELS}
            sweep = [{"pick": dict(agg.SCENARIO_RCP), **summ[agg.MAIN_RULE]}]
            return {r: frame for r in agg.RULE_LABELS}, summ, sweep, 0.0

        out = tmp_path / "tables"
        monkeypatch.setattr(agg, "OUT_DIR", out)
        monkeypatch.setattr(agg, "load_master", lambda: None)
        monkeypatch.setattr(agg, "load_forecasts", lambda: pd.DataFrame(
            {"family": ["CHEN", "HE", "HOU", "GAO"], "rcp": ["2.6", "2.6", "2.6", None]}))
        monkeypatch.setattr(agg, "run_rules", run_rules)
        monkeypatch.setattr(agg.poprange, "WUP_CSV", wup)
        monkeypatch.setattr(agg.bam, "CUR_CSV", cur)
        agg.main()
        return out

    def test_main_writes_the_csv_and_the_markdown_and_no_workbook(self, out):
        written = sorted(p.relative_to(out).as_posix() for p in out.rglob("*"))
        assert written == [f"{AGG_STEM}.csv", f"{AGG_STEM}.md"]
        assert pd.read_csv(out / f"{AGG_STEM}.csv")["rule"].tolist() == [
            "one_rcp", "pooled", "family_first"]

    def test_the_markdown_heading_claims_no_table_number(self, out):
        text = (out / f"{AGG_STEM}.md").read_text(encoding="utf-8")
        assert text.splitlines()[0] == AGG_HEADING
        assert "Supplementary Table" not in text and "[n]" not in text
