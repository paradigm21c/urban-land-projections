#!/usr/bin/env python3
"""
06_country_table/05_main_text_numbers.py: the headline counts are checked
against pipeline_config.HEADLINE_GATE (a mismatch exits non-zero unless
--no-gate), and the headline paragraph is generated from the country table and
its sidecars, round-trips, and writes nothing under the output root.
"""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
HEADLINE = REPO / "06_country_table" / "05_main_text_numbers.py"
SCRIPT_ENV = {"PYTHONPATH": str(REPO / "src"), "PYTHONDONTWRITEBYTECODE": "1",
              "PATH": os.environ.get("PATH", "/usr/bin:/bin")}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _gate_master(folder: Path, flip_one: bool = False) -> Path:
    """177 main-set countries with the HEADLINE_GATE counts (140/29/8; Africa 42/53)."""
    rows = []
    for i in range(177):
        status = "above" if i < 140 else ("within" if i < 169 else "below")
        if flip_one and i == 0:
            status = "within"
        africa = i < 42 or 140 <= i < 151
        rows.append(dict(
            wb_a3=f"C{i:03d}", country_name=f"Country {i}", in_main_set=True,
            beyond_high=status == "above", within=status == "within",
            beyond_low=status == "below", is_africa=africa,
            income_group="Low_income", pop_2050=50_000_000,
            obs_baseline=0.10, fcast_baseline=0.05,
            slope_obs=0.004, slope_fut=0.001 if i < 70 else 0.0035,
            GR=0.5 if i < 100 else 0.9, u_norm=0.6,
            urban_pct_2024=50.0, obs_2050=0.2, ssp_max=0.04, ssp_med=0.1))
    rows[1].update(wb_a3="RWA", country_name="Rwanda", obs_2050=0.196, ssp_max=0.04)
    table = folder / "06_country_table"
    table.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(table / "country_table.csv", index=False)
    return table / "country_table.csv"


def _headline(args, tmp_path, master):
    env = {**SCRIPT_ENV, "PROJ_DATA_ROOT": str(tmp_path / "data"),
           "PROJ_OUT_ROOT": str(master.parents[1])}
    return subprocess.run([sys.executable, str(HEADLINE), "--master", str(master), *args],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)


class TestHeadlineGate:

    def test_gate_counts_pass(self, tmp_path):
        res = _headline([], tmp_path, _gate_master(tmp_path / "out"))
        assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
        assert "Africa above the SSP range:               42/53" in res.stdout
        assert "match HEADLINE_GATE" in res.stdout

    def test_mismatch_exits_nonzero(self, tmp_path):
        res = _headline([], tmp_path, _gate_master(tmp_path / "out", flip_one=True))
        assert res.returncode != 0
        assert "HEADLINE_GATE mismatch" in res.stdout + res.stderr
        assert "above 139 != 140" in res.stdout + res.stderr

    def test_no_gate_only_reports(self, tmp_path):
        res = _headline(["--no-gate"], tmp_path, _gate_master(tmp_path / "out", flip_one=True))
        assert res.returncode == 0, res.stderr[-2000:]
        assert "HEADLINE_GATE mismatch" in res.stdout

    def test_baseline_severe_class_is_labelled_2020(self, tmp_path):
        res = _headline([], tmp_path, _gate_master(tmp_path / "out"))
        assert "(u_norm < 0.5, 2020)" in res.stdout


class TestDocBlocks:

    @pytest.fixture
    def numbers(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PROJ_OUT_ROOT", str(tmp_path / "scratch"))
        mod = _load("headline_numbers_under_test", HEADLINE)
        return mod, mod.doc_numbers(_gate_master(tmp_path / "out"))

    def test_numbers_come_from_the_master_and_its_sidecars(self, numbers):
        _mod, nums = numbers
        assert (nums["n"], nums["above"], nums["within"], nums["below"]) == (177, 140, 29, 8)
        assert (nums["africa_above"], nums["africa_n"]) == (42, 53)
        assert nums["pop_above_b"] == pytest.approx(7.0)
        assert nums["rwanda_rc"] == pytest.approx(4.9)
        assert nums["larger"] == pytest.approx(2.0)
        assert nums["faster"] == pytest.approx(2.0)
        assert nums["severe_n"] == 70

    def test_blocks_round_trip_in_a_marked_doc(self, numbers, tmp_path, monkeypatch):
        mod, nums = numbers
        readme = tmp_path / "README.md"
        readme.write_text("Intro.\n\n<!-- headline:readme-intro -->\nold text\n"
                          "<!-- /headline:readme-intro -->\n")
        monkeypatch.setitem(mod.DOC_BLOCKS, "README.md", ["readme-intro"])
        mod.update_docs([readme], nums)
        assert mod.stale_docs([readme], nums) == []
        text = readme.read_text()
        assert "140 of them (79.1%)" in text and "7.00 billion" in text
        readme.write_text(text.replace("140 of them", "139 of them"))
        assert mod.stale_docs([readme], nums) == [readme]

    def test_doc_numbers_write_nothing_under_the_output_root(self, tmp_path):
        master = _gate_master(tmp_path / "masterdir")
        out = tmp_path / "out_root"
        out.mkdir()
        code = ("import importlib.util, sys; "
                f"spec = importlib.util.spec_from_file_location('rh', {str(HEADLINE)!r}); "
                "m = importlib.util.module_from_spec(spec); sys.modules['rh'] = m; "
                "spec.loader.exec_module(m); "
                f"print(m.doc_numbers({str(master)!r})['severe_n'])")
        res = subprocess.run([sys.executable, "-c", code], cwd=tmp_path,
                             env={**SCRIPT_ENV, "PROJ_OUT_ROOT": str(out),
                                  "PROJ_DATA_ROOT": str(tmp_path / "data")},
                             capture_output=True, text=True, timeout=300)
        assert res.returncode == 0, res.stderr[-1500:]
        assert res.stdout.strip().endswith("70")
        assert not any(out.rglob("*"))

    def test_every_block_has_markers_in_the_shipped_docs(self, numbers):
        mod, nums = numbers
        blocks = mod.render_blocks(nums)
        for path, names in mod.DOC_BLOCKS.items():
            text = (REPO / path).read_text()
            for name in names:
                assert f"<!-- headline:{name}" in text and f"<!-- /headline:{name} -->" in text
                assert name in blocks
