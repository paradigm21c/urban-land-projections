#!/usr/bin/env python3
"""
run_all.sh, the expected-output registry and fetch_data.sh.

- run_all.sh runs the numbered stage folders 02-09 in lexical order (stage 01
  never), the numbered scripts of each stage in lexical order, and in
  07_figures every ed*/fig*/si* script; other .py files are helpers and do not
  run. It stops at the first failing step of stages 02-06 and 09, runs every
  step of stages 07 and 08 before stopping, fails a step whose registered
  outputs are missing, and fails before any step when a registered script is
  missing or a script on disk is not registered (nothing is skipped silently).
- The run order is valid: every script reads only outputs of earlier steps,
  the country table is built before every script that reads it, and the
  Supplementary Data workbooks are built last.
- pipeline_config.STEP_EXPECTED_OUTPUTS lists every step script with its
  outputs as globs relative to the output root; variant steps register every
  variant they write.
- Step scripts run without arguments and write under the output root.
- fetch_data.sh verifies the archive checksums and refuses an unfilled
  Zenodo record id.
"""
import ast
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
RUN_ALL = REPO / "run_all.sh"
FETCH = REPO / "fetch_data.sh"
BUILDER = "09_supplementary_data/01_build_workbooks.py"
TABLE_SPECS = REPO / "09_supplementary_data" / "workbook_tables.py"
MASTER_STEP = "06_country_table/01_country_table.py"
SCRIPT_ENV = {"PYTHONPATH": str(REPO / "src"), "PYTHONDONTWRITEBYTECODE": "1",
              "PATH": os.environ.get("PATH", "/usr/bin:/bin")}


@pytest.fixture
def cfg():
    from urban_land_projections import pipeline_config
    return pipeline_config


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _run_all(*args, cwd=REPO, env=None):
    return subprocess.run(["bash", str(cwd / "run_all.sh"), *args], cwd=cwd,
                          env=env or {**os.environ}, capture_output=True, text=True,
                          timeout=300)


def _run_order(*args):
    """Step scripts run_all.sh would run, in run order (--list)."""
    res = _run_all("--list", *args)
    assert res.returncode == 0, res.stderr
    return res.stdout.split()


# ── Guard: no test in this module may write into the deposited bundle ───────
BUNDLE = REPO / "data" / "derived"


def _tree_stat(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file()}


@pytest.fixture(scope="module", autouse=True)
def bundle_tree_unchanged():
    """Fail the module if any file anywhere in the deposited bundle was touched."""
    before = _tree_stat(BUNDLE) if BUNDLE.is_dir() else {}
    yield
    after = _tree_stat(BUNDLE) if BUNDLE.is_dir() else {}
    changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    assert not changed, f"tests wrote into the deposited bundle: {changed}"


# ── Registry ─────────────────────────────────────────────────────────────────
class TestOutputRegistry:

    def test_every_registered_step_is_a_script_on_disk(self, cfg):
        assert [k for k in cfg.STEP_EXPECTED_OUTPUTS if not (REPO / k).is_file()] == []

    def test_run_all_runs_exactly_the_registered_steps(self, cfg):
        assert _run_order("--full") == sorted(cfg.STEP_EXPECTED_OUTPUTS)

    def test_patterns_are_relative_globs(self, cfg):
        for key, patterns in cfg.STEP_EXPECTED_OUTPUTS.items():
            assert isinstance(patterns, list), key
            for pat in patterns:
                assert isinstance(pat, str), (key, pat)
                assert not Path(pat).is_absolute() and ".." not in Path(pat).parts, (key, pat)

    def test_only_the_headline_step_has_no_outputs(self, cfg):
        empty = [k for k, pats in cfg.STEP_EXPECTED_OUTPUTS.items() if not pats]
        assert empty == ["06_country_table/05_main_text_numbers.py"]

    def test_outputs_sit_in_the_folder_of_their_stage(self, cfg):
        for key, patterns in cfg.STEP_EXPECTED_OUTPUTS.items():
            stage = key.split("/")[0]
            for pat in patterns:
                assert pat.split("/")[0] == stage, (key, pat)

    @pytest.mark.parametrize("step, names", [
        ("02_groupings/01_income_urbanization_groups.py",
         ["income_urbanization_groups_2024.csv", "income_urbanization_groups_2021.csv"]),
        ("02_groupings/02_climate_zones.py",
         ["country_groups.csv", "country_groups_2021.csv"]),
        ("05_country_comparison/02_group_trajectories.py",
         ["group_trajectories.csv", "group_trajectories_grouping2021.csv"]),
    ])
    def test_variant_steps_register_every_variant(self, cfg, step, names):
        outputs = [Path(p).name for p in cfg.STEP_EXPECTED_OUTPUTS[step]]
        assert set(names) <= set(outputs)

    def test_the_aggregation_rule_sensitivity_has_no_workbook(self, cfg):
        """Source data for Supplementary Note 1, not a Supplementary Table: its producer writes
        the CSV and the Markdown, and no workbook is expected."""
        assert cfg.STEP_EXPECTED_OUTPUTS["08_tables/14_methods_ssp_aggregation.py"] == [
            "08_tables/methods_ssp_aggregation.csv",
            "08_tables/methods_ssp_aggregation.md"]
        assert not [p for outputs in cfg.STEP_EXPECTED_OUTPUTS.values() for p in outputs
                    if "ssp_aggregation" in p and p.endswith(".xlsx")]

    def test_workbook_outputs_are_the_builder_tables(self, cfg):
        tree = ast.parse(TABLE_SPECS.read_text())
        names = {node.args[1].value for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "TableSpec"
                 and len(node.args) > 1 and isinstance(node.args[1], ast.Constant)}
        assert len(names) == 23
        assert set(cfg.STEP_EXPECTED_OUTPUTS[BUILDER]) == {
            "09_supplementary_data/" + n for n in names}


class TestValidateStepOutputs:

    STEP = "06_country_table/01_country_table.py"

    def test_exact_outputs_pass(self, cfg, tmp_path):
        _write(tmp_path / "06_country_table" / "country_table.csv", "x\n")
        _write(tmp_path / "06_country_table" / "country_table_columns.md", "x\n")
        cfg.validate_step_outputs(self.STEP, tmp_path)

    def test_a_wildcard_pattern_passes_with_any_match(self, cfg, tmp_path):
        for ext in ("pdf", "png"):
            _write(tmp_path / "07_figures" / "main" / f"fig01_group_trajectories.{ext}", "x")
        cfg.validate_step_outputs("07_figures/fig01_group_trajectories.py", tmp_path)

    def test_missing_output_raises_and_names_it(self, cfg, tmp_path):
        _write(tmp_path / "06_country_table" / "country_table.csv", "x\n")
        with pytest.raises(FileNotFoundError, match="country_table_columns.md"):
            cfg.validate_step_outputs(self.STEP, tmp_path)

    def test_empty_run_root_raises(self, cfg, tmp_path):
        with pytest.raises(FileNotFoundError, match="expected outputs not found"):
            cfg.validate_step_outputs(self.STEP, tmp_path)

    def test_unregistered_step_raises(self, cfg, tmp_path):
        with pytest.raises(KeyError, match="no_such_step"):
            cfg.validate_step_outputs("08_tables/no_such_step.py", tmp_path)

    def test_a_leading_dot_slash_is_accepted(self, cfg, tmp_path):
        cfg.validate_step_outputs("./06_country_table/05_main_text_numbers.py", tmp_path)


class TestCheckOutputs:

    @pytest.fixture
    def co(self):
        from urban_land_projections import check_outputs
        return check_outputs

    def test_the_real_plan_passes(self, co):
        assert co.check_plan(2, 9, _run_order("--full")) == 0

    def test_a_missing_registered_step_fails_the_plan(self, co, capsys):
        scripts = [s for s in _run_order("--full") if not s.startswith("08_tables/05_")]
        assert co.check_plan(2, 9, scripts) == 1
        assert "registered step not found on disk: 08_tables/05_st05_ratios_by_group.py" in \
            capsys.readouterr().err

    def test_an_unregistered_script_fails_the_plan(self, co, capsys):
        assert co.check_plan(8, 8, _run_order("--from", "08", "--to", "08")
                             + ["08_tables/99_new_table.py"]) == 1
        assert "not registered in STEP_EXPECTED_OUTPUTS: 08_tables/99_new_table.py" in \
            capsys.readouterr().err

    def test_the_plan_only_covers_the_selected_stages(self, co):
        assert co.check_plan(7, 7, _run_order("--from", "07", "--to", "07")) == 0

    def test_missing_outputs_fail_the_script_check(self, co, monkeypatch, tmp_path, capsys):
        monkeypatch.setattr(co, "OUT_ROOT", tmp_path)
        assert co.check_scripts(["08_tables/05_st05_ratios_by_group.py"]) == 1
        assert "table_st05_ratios_by_group.csv" in capsys.readouterr().err
        _write(tmp_path / "08_tables" / "table_st05_ratios_by_group.csv", "x\n")
        assert co.check_scripts(["08_tables/05_st05_ratios_by_group.py"]) == 0


# ── Run order ────────────────────────────────────────────────────────────────
def _code_strings(script: Path) -> list:
    """String literals of a script, docstrings excluded."""
    tree = ast.parse(script.read_text())
    docs = {ast.get_docstring(n, clean=False) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    return [n.value for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value not in docs]


def _main_params(script: Path):
    for node in ast.parse(script.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            return node.args
    return None


class TestRunOrder:

    def test_default_run_is_stages_06_to_09(self):
        order = _run_order()
        assert order[0] == MASTER_STEP
        assert {s[:2] for s in order} == {"06", "07", "08", "09"}

    def test_full_run_starts_with_the_groupings_and_never_downloads(self):
        order = _run_order("--full")
        assert order[0] == "02_groupings/01_income_urbanization_groups.py"
        assert not [s for s in order if s.startswith("01_")]

    def test_from_to_selects_the_stages(self):
        assert {s[:2] for s in _run_order("--from", "7", "--to", "07")} == {"07"}

    def test_helpers_are_not_steps(self):
        order = _run_order("--full")
        assert "09_supplementary_data/workbook_tables.py" not in order
        for script in order:
            name = Path(script).name
            assert name[:2].isdigit() or script.startswith("07_figures/"), script

    def test_every_step_reads_only_outputs_of_earlier_steps(self, cfg):
        order = _run_order("--full")
        producer = {}
        for step, patterns in cfg.STEP_EXPECTED_OUTPUTS.items():
            for pat in patterns:
                name = Path(pat).name
                if "*" not in name:
                    producer.setdefault(name, step)
        late = []
        for i, step in enumerate(order):
            strings = _code_strings(REPO / step)
            for name, prod in producer.items():
                if order.index(prod) > i and any(name in s for s in strings):
                    late.append((step, name, prod))
        assert late == []

    def test_master_readers_run_after_the_master(self):
        order = _run_order("--full")
        master = order.index(MASTER_STEP)
        readers = [s for s in order if s != MASTER_STEP
                   and any("country_table.csv" in t or "COUNTRY_TABLE_CSV" in t
                           for t in _code_strings(REPO / s) + [(REPO / s).read_text()
                                                               .split('"""', 2)[-1]])]
        assert readers
        assert [s for s in readers if order.index(s) < master] == []

    @pytest.mark.parametrize("producer, consumer", [
        # inputs a script resolves itself
        ("02_groupings/01_income_urbanization_groups.py", "02_groupings/02_climate_zones.py"),
        ("02_groupings/02_climate_zones.py", "05_country_comparison/02_group_trajectories.py"),
        ("03_country_series/02_urban_land_by_country.py", "04_independent_evidence/03_building_volume.py"),
        ("04_independent_evidence/03_building_volume.py", "07_figures/ed05_bias_drivers.py"),
        ("05_country_comparison/01_projection_vs_observation.py",
         "05_country_comparison/02_group_trajectories.py"),
        ("05_country_comparison/01_projection_vs_observation.py", "08_tables/09_st13_threshold_sweep.py"),
        ("03_country_series/03_population_2020.py", "08_tables/07_st07_09_17_21_country_tables.py"),
        ("02_groupings/02_climate_zones.py", "08_tables/07_st07_09_17_21_country_tables.py"),
        ("08_tables/03_st03_calibration_survivors.py", "08_tables/04_st04_demand_allocation.py"),
        ("08_tables/11_st20_leave_product_out.py", "08_tables/12_st01_full_spread.py"),
        ("08_tables/06_st06_driver_diagnostics.py", "08_tables/13_st22_effective_n_wilson.py"),
    ])
    def test_self_resolved_inputs_come_from_an_earlier_step(self, producer, consumer):
        order = _run_order("--full")
        assert order.index(producer) < order.index(consumer)

    def test_workbooks_are_built_last(self):
        order = _run_order("--full")
        assert order[-1] == BUILDER
        for key in ("07_figures/ed02_extrapolation_robustness.py",
                    "07_figures/ed05_bias_drivers.py", "08_tables/13_st22_effective_n_wilson.py"):
            assert order.index(key) < order.index(BUILDER)

    def test_step_scripts_run_without_arguments(self):
        bad = []
        for step in _run_order("--full"):
            args = _main_params(REPO / step)
            if args is None:
                continue
            required = len(args.posonlyargs + args.args) - len(args.defaults)
            required += sum(d is None for d in args.kw_defaults)
            if required:
                bad.append(step)
        assert bad == []


# ── run_all.sh on a scratch tree ─────────────────────────────────────────────
# A stub check_outputs: the plan always passes unless STUB_PLAN_FAIL is set; a
# step's outputs are present when the step left <PROJ_OUT_ROOT>/<step>.done.
STUB_CHECK = '''\
import os, sys
from pathlib import Path
args = sys.argv[1:]
if args[0] == "--plan":
    sys.exit(1 if os.environ.get("STUB_PLAN_FAIL") else 0)
out = Path(os.environ["PROJ_OUT_ROOT"])
sys.exit(0 if all((out / (a.replace("/", "_") + ".done")).exists() for a in args) else 1)
'''


def _step(rel, ok=True, outputs=True):
    """A step that appends its path to run.log, leaves its marker and exits."""
    return (rel, "import os, sys\nfrom pathlib import Path\n"
                 "out = Path(os.environ['PROJ_OUT_ROOT'])\nout.mkdir(parents=True, exist_ok=True)\n"
                 f"with open(out / 'run.log', 'a') as fh: fh.write({rel!r} + '\\n')\n"
                 + (f"(out / {rel.replace('/', '_') + '.done'!r}).write_text('x')\n" if outputs else "")
                 + "print('scope', os.environ.get('PAPER_SCOPE'), os.environ.get('COUNTRY_TABLE'))\n"
                 + ("" if ok else "sys.exit(3)\n"))


def _scratch(tmp_path, steps):
    root = tmp_path / "repo"
    root.mkdir()
    shutil.copy(RUN_ALL, root / "run_all.sh")
    _write(root / "preflight.py", "print('preflight ok')\n")
    _write(root / "src" / "urban_land_projections" / "__init__.py", "")
    _write(root / "src" / "urban_land_projections" / "check_outputs.py", STUB_CHECK)
    for rel, code in steps:
        _write(root / rel, code)
    return root


def _scratch_run(root, *args, **env):
    full = {"PATH": os.environ["PATH"], "PYTHON": sys.executable,
            "PAPER_SCOPE": "si", "COUNTRY_TABLE": "/x.csv", **env}
    return subprocess.run(["bash", "run_all.sh", *args], cwd=root, env=full,
                          capture_output=True, text=True, timeout=120)


def _ran(root):
    log = root / "data" / "derived" / "run.log"
    return log.read_text().split() if log.exists() else []


STAGE_STEPS = ["06_a/02_second.py", "06_a/01_first.py", "07_figures/si01_x.py",
               "07_figures/fig01_x.py", "07_figures/ed01_x.py", "08_t/01_table.py"]


class TestRunAllScript:

    def test_bash_syntax(self):
        assert subprocess.run(["bash", "-n", str(RUN_ALL)]).returncode == 0

    def test_steps_run_in_folder_then_file_order_and_helpers_do_not_run(self, tmp_path):
        root = _scratch(tmp_path, [_step(s) for s in STAGE_STEPS]
                        + [("07_figures/helper.py", "raise SystemExit(9)\n"),
                           ("06_a/helper.py", "raise SystemExit(9)\n")])
        res = _scratch_run(root, "--from", "06", "--to", "08")
        assert res.returncode == 0, res.stdout + res.stderr
        assert _ran(root) == ["06_a/01_first.py", "06_a/02_second.py", "07_figures/ed01_x.py",
                              "07_figures/fig01_x.py", "07_figures/si01_x.py", "08_t/01_table.py"]
        assert "=== Done: 6 step(s) passed" in res.stdout

    def test_a_failing_step_stops_stage_06(self, tmp_path):
        steps = [_step(s, ok=s != "06_a/01_first.py") for s in STAGE_STEPS]
        root = _scratch(tmp_path, steps)
        res = _scratch_run(root, "--from", "06", "--to", "08")
        assert res.returncode != 0
        assert _ran(root) == ["06_a/01_first.py"]

    def test_the_figure_stage_runs_every_step_then_stops(self, tmp_path):
        steps = [_step(s, ok=s != "07_figures/ed01_x.py") for s in STAGE_STEPS]
        root = _scratch(tmp_path, steps)
        res = _scratch_run(root, "--from", "06", "--to", "08")
        assert res.returncode != 0
        assert _ran(root)[-3:] == ["07_figures/ed01_x.py", "07_figures/fig01_x.py",
                                   "07_figures/si01_x.py"]
        assert "08_t/01_table.py" not in _ran(root)
        assert "1 step(s) failed: 07_figures/ed01_x.py" in res.stderr

    def test_missing_outputs_fail_the_step(self, tmp_path):
        steps = [_step(s, outputs=s != "06_a/02_second.py") for s in STAGE_STEPS]
        root = _scratch(tmp_path, steps)
        res = _scratch_run(root, "--from", "06", "--to", "06")
        assert res.returncode != 0
        assert "[FAIL] 06_a/02_second.py (expected outputs missing)" in res.stdout

    def test_a_failed_plan_check_runs_no_step(self, tmp_path):
        root = _scratch(tmp_path, [_step(s) for s in STAGE_STEPS])
        res = _scratch_run(root, "--from", "06", "--to", "08", STUB_PLAN_FAIL="1")
        assert res.returncode != 0 and _ran(root) == []

    def test_a_stage_folder_without_steps_is_an_error(self, tmp_path):
        root = _scratch(tmp_path, [_step(s) for s in STAGE_STEPS]
                        + [("09_empty/helper.py", "\n")])
        res = _scratch_run(root, "--from", "06", "--to", "09")
        assert res.returncode != 0 and "09_empty has no step scripts" in res.stderr
        assert _ran(root) == []

    def test_roots_are_exported_and_a_stray_scope_is_dropped(self, tmp_path):
        root = _scratch(tmp_path, [_step(s) for s in STAGE_STEPS])
        res = _scratch_run(root, "--from", "06", "--to", "06")
        assert res.returncode == 0, res.stderr
        assert "scope None None" in res.stdout
        assert f"PROJ_OUT_ROOT  = {root}/data/derived" in res.stdout

    def test_an_explicit_output_root_is_used(self, tmp_path):
        root = _scratch(tmp_path, [_step(s) for s in STAGE_STEPS])
        res = _scratch_run(root, "--from", "06", "--to", "06",
                           PROJ_OUT_ROOT=str(tmp_path / "run"))
        assert res.returncode == 0, res.stderr
        assert (tmp_path / "run" / "run.log").read_text().split() == [
            "06_a/01_first.py", "06_a/02_second.py"]

    @pytest.mark.parametrize("args", [["--from", "01"], ["--to", "10"],
                                      ["--from", "08", "--to", "07"], ["--frm", "06"]])
    def test_bad_arguments_exit_2(self, args):
        assert _run_all(*args).returncode == 2


# ── Step scripts write under the output root ─────────────────────────────────
def test_night_lights_steps_read_the_country_raster_and_write_into_the_run(tmp_path):
    code = (
        "import importlib.util, json, sys\n"
        "out = {}\n"
        f"for name, path in (('a', {str(REPO / '04_independent_evidence/01_night_lights_annual.py')!r}),\n"
        f"                   ('m', {str(REPO / '04_independent_evidence/02_night_lights_monthly.py')!r})):\n"
        "    spec = importlib.util.spec_from_file_location(name, path)\n"
        "    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod\n"
        "    spec.loader.exec_module(mod)\n"
        "    out[name] = [str(mod.OUT_TRAJ), str(mod.ADM0_RID_TIF)]\n"
        "    if name == 'a': out['mk'] = str(mod.OUT_MK)\n"
        "print(json.dumps(out))\n")
    import json
    res = subprocess.run([sys.executable, "-c", code], cwd=tmp_path,
                         env={**SCRIPT_ENV, "PROJ_OUT_ROOT": str(tmp_path / "run"),
                              "PROJ_DATA_ROOT": str(tmp_path / "data")},
                         capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr[-2000:]
    p = json.loads(res.stdout.strip().splitlines()[-1])
    run = tmp_path / "run"
    assert p["a"] == [str(run / "04_independent_evidence" / "night_lights_annual_trajectory.csv"),
                      str(run / "03_country_series" / "country_id_1km.tif")]
    assert p["m"][0] == str(run / "04_independent_evidence" / "night_lights_monthly_trajectory.csv")
    assert p["mk"] == str(run / "04_independent_evidence" / "night_lights_annual_mann_kendall.csv")
    assert not run.exists()


# ── fetch_data.sh checksum verification ─────────────────────────────────────
def _bundle(tmp_path, corrupt=False, sums=True):
    data = tmp_path / "data"
    _write(data / "derived" / "a.txt", "alpha\n")
    _write(data / "inputs" / "sub" / "b.txt", "beta\n")
    if sums:
        subprocess.run("sha256sum derived/a.txt inputs/sub/b.txt > SHA256SUMS.txt", shell=True,
                       cwd=data, check=True)
    if corrupt:
        (data / "derived" / "a.txt").write_text("tampered\n")
    return data


class TestFetchData:

    def test_good_archive_verifies(self, tmp_path):
        res = subprocess.run(["bash", str(FETCH), "--verify", str(_bundle(tmp_path))],
                             capture_output=True, text=True)
        assert res.returncode == 0, res.stdout + res.stderr
        assert "checksums OK" in res.stdout

    def test_corrupted_file_fails(self, tmp_path):
        res = subprocess.run(["bash", str(FETCH), "--verify",
                              str(_bundle(tmp_path, corrupt=True))],
                             capture_output=True, text=True)
        assert res.returncode != 0
        assert "checksum mismatch" in res.stderr

    def test_missing_checksum_file_fails(self, tmp_path):
        res = subprocess.run(["bash", str(FETCH), "--verify",
                              str(_bundle(tmp_path, sums=False))],
                             capture_output=True, text=True)
        assert res.returncode != 0
        assert "SHA256SUMS.txt" in res.stderr


def test_fetch_defaults_to_the_dataset_record():
    """The archive is in the dataset record (zenodo.YYYYYYY), not the software
    record (zenodo.XXXXXXX), so a global DOI fill points fetch_data.sh at the
    record that holds the archive."""
    text = FETCH.read_text()
    assert 'ZENODO_RECORD="${ZENODO_RECORD:-YYYYYYY}"' in text
    assert "XXXXXXX" not in text


def _fetch_copy(tmp_path, fill=None):
    """fetch_data.sh in a scratch repo (optionally after a global DOI fill) and a
    fake curl that records the call and fails, so nothing is downloaded."""
    script = tmp_path / "repo" / "fetch_data.sh"
    script.parent.mkdir(parents=True)
    text = FETCH.read_text()
    script.write_text(text.replace("YYYYYYY", fill) if fill else text)
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "curl").write_text(f'#!/bin/sh\necho "$@" > "{tmp_path}/curl_called"\nexit 22\n')
    (fake / "curl").chmod(0o755)
    return script, {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}"}


class TestFetchRecordGuard:

    def _run(self, script, env, record=None):
        env = {k: v for k, v in env.items() if k != "ZENODO_RECORD"}
        if record is not None:
            env["ZENODO_RECORD"] = record
        return subprocess.run(["bash", str(script), "derived"], env=env,
                              capture_output=True, text=True)

    def test_unfilled_placeholder_is_refused(self, tmp_path):
        script, env = _fetch_copy(tmp_path)
        res = self._run(script, env)
        assert res.returncode != 0 and "ZENODO_RECORD" in res.stderr
        assert not (tmp_path / "curl_called").exists()

    def test_non_numeric_record_is_refused(self, tmp_path):
        script, env = _fetch_copy(tmp_path)
        res = self._run(script, env, record="my-record")
        assert res.returncode != 0 and not (tmp_path / "curl_called").exists()

    def test_raw_tier_points_to_the_sources(self, tmp_path):
        """Raw rasters are not deposited: the raw tier names the sources and
        downloads nothing."""
        script, env = _fetch_copy(tmp_path, fill="1234567")
        res = subprocess.run(["bash", str(script), "raw"], env=env,
                             capture_output=True, text=True)
        assert res.returncode != 0 and "DATA_SOURCES.md" in res.stderr
        assert not (tmp_path / "curl_called").exists()

    @pytest.mark.parametrize("record", [None, "7654321"])
    def test_filled_record_reaches_the_download(self, tmp_path, record):
        """After the record id is filled in (every YYYYYYY replaced) the default
        and an explicit id both pass the guard."""
        script, env = _fetch_copy(tmp_path, fill="1234567")
        self._run(script, env, record=record)
        called = (tmp_path / "curl_called").read_text()
        assert f"/records/{record or '1234567'}/files/" in called


# ── preflight lists only packages the code imports ───────────────────────────

def test_preflight_core_stack_is_imported_by_the_code():
    """A package in preflight's CORE_STACK that no script imports is a false
    requirement (xgboost and shap were listed but never imported)."""
    import re
    tree = ast.parse((REPO / "preflight.py").read_text())
    stack = next(ast.literal_eval(n.value) for n in ast.walk(tree)
                 if isinstance(n, ast.Assign)
                 and any(getattr(t, "id", "") == "CORE_STACK" for t in n.targets))
    code = "\n".join(p.read_text(errors="ignore") for p in REPO.rglob("*.py")
                     if "data" not in p.relative_to(REPO).parts[:1]
                     and p.parts[-2] != "tests" and p.name != "preflight.py")
    unused = [m for m in stack
              if not re.search(rf"^\s*(import|from)\s+{m}\b", code, re.M)]
    assert not unused, f"preflight requires packages no script imports: {unused}"
