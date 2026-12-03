#!/usr/bin/env python3
"""Sensitivity of the 2050 SSP-range classification to the SSP aggregation rule.

Source data for Supplementary Note 1, not a Supplementary Table (output stem
``methods_ssp_aggregation``): the Note states its numbers.
CHEN, HE and HOU ship two RCP variants for SSP1, SSP4 and SSP5. Results for
the main analysis set (N = 177) under three rules:

  one_rcp       main analysis (pipeline_config.SCENARIO_RCP): CHEN / HE / HOU keep
                SSP1-2.6, SSP2-4.5, SSP3-7.0, SSP4-3.4, SSP5-8.5, the pairs
                ZHANG ships (raw files ssp1_26_* ... ssp5_85_*; Zhang, Cheng &
                Wu 2023) and, for SSP1/2/3/5, the CMIP6 ScenarioMIP Tier-1
                scenarios (O'Neill et al. 2016, doi:10.5194/gmd-9-3461-2016).
  pooled        median over every family-RCP product row (ten rows for
                SSP1/4/5, seven for SSP2/3): the three families vote twice.
  family_first  median over RCP variants within each family, then over families.

Each rule transforms the all-RCP ADM0 projection table (urban_land_projected_all_rcp.csv, which
02_urban_land_by_country writes next to urban_land_projected.csv) before any aggregation, and the result goes
through the main-text code: 01_projection_vs_observation.compare_level() gives
fcast_baseline and slope_fut (Theil-Sen per product, median
within each SSP, then across SSPs); 01_country_table.
compute_ssp_range_per_country() gives SSP1..SSP5 at 2050 and above / within /
below (obs_2050 does not depend on the rule). Their input path constants
(01_projection_vs_observation.TRAJ_DIR, 01_country_table.FUT_CSV) point at a temporary directory for
each call and are restored afterwards. Rule-independent columns (name, UN WPP
2024 population 2050, World Bank 2024 urban share, main-set and Africa flags)
come from country_table.csv. Before any output is written the script stops
unless the one-RCP subset of urban_land_projected_all_rcp.csv equals urban_land_projected.csv, the one_rcp
recompute reproduces country_table.csv on every main-set row, and its counts equal
pipeline_config.HEADLINE_GATE.

Severe under-capture follows the urban-population-range step (POP_RANGE_PY;
its constants and WUP table are imported): cap50 = max(fcast_baseline + slope_fut*30, 0) /
max(obs_baseline + slope_obs*31, 0) < 0.5 (the observed baseline is the
2018-2020 mean, centred on 2019, hence 31 years to 2050; the projected baseline
is its 2020 value, hence 30: pipeline_config.OBS_YEARS_TO_TARGET /
FCAST_YEARS_TO_TARGET); 2050 urban population lower =
pop_2050 x WB 2024 urban share, upper = pop_2050 x UN WUP 2025 2050 share.
Reported with and without China, whose capture ratio sits at the threshold.

Panels: Primary table (one column per rule, main text first); B countries whose
above / within / below status differs from the main text; C countries whose
severe status differs; D every single-RCP combination (SSP1 1.9/2.6 x SSP4
3.4/6.0 x SSP5 3.4/8.5; the ★ row is the main-text rule).

Inputs (<OUT_ROOT> = pipeline_config.OUT_ROOT)
  <OUT_ROOT>/03_country_series/ADM0/urban_land_{observed,projected,projected_all_rcp}.csv
  <OUT_ROOT>/06_country_table/country_table.csv
  data/static/wup2025_urban_pct_2050.csv (path taken from POP_RANGE_PY)
Outputs (<OUT_ROOT>/08_tables/)
  methods_ssp_aggregation.{csv,md}
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import itertools
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

# ── Layout (repository paths; run from the repo root with PYTHONPATH=src) ──
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent                           # repository root
from urban_land_projections import pipeline_config as cfg  # noqa: E402

PROJ_VS_OBS_PY = _REPO / "05_country_comparison" / "01_projection_vs_observation.py"
MASTER_PY = _REPO / "06_country_table" / "01_country_table.py"
POP_RANGE_PY = _REPO / "06_country_table" / "04_severe_population_range.py"
# ───────────────────────────────────────────────────────────────────────────


def _load(name: str, path: Path):
    """Import a pipeline script by file path (numeric prefixes block `import`)."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # register before exec (Python 3.13 dataclass rule)
    spec.loader.exec_module(mod)
    return mod


proj_vs_obs = _load("01_projection_vs_observation", PROJ_VS_OBS_PY)
bam = _load("01_country_table", MASTER_PY)
poprange = _load("urban_population_range", POP_RANGE_PY)

# ── Constants ──────────────────────────────────────────────────────────────
SSPS = list(bam.SSP_COLS)
SCENARIO_RCP = dict(cfg.SCENARIO_RCP)          # main-text pick, e.g. SSP1 -> "2.6"
# All-RCP table next to urban_land_projected.csv (same name rule as 02_urban_land_by_country).
FUT_ALL_CSV = bam.FUT_CSV.with_name(
    "urban_land_projected_all_rcp.csv")
MAIN_RULE = "one_rcp"
RULE_LABELS = {                                 # column order of the tables
    "one_rcp": "One RCP per SSP (main text)",
    "pooled": "Pooled, all RCPs",
    "family_first": "Family-first",
}
ALT_RULES = ("pooled", "family_first")

KEEP_COLS = ["product", "wb_a3", "unit_id", "year", "u_mean_area"]
ROW_KEYS = ["family", "ssp", "wb_a3", "unit_id", "year"]
ANCHOR_COLS = ["obs_baseline", "fcast_baseline", "u_norm",
               "slope_obs", "slope_fut", "GR"]
ENV_NUM_COLS = ["obs_2050", *SSPS, "ssp_min", "ssp_max"]
FLAG_COLS = ["beyond_high", "beyond_low", "within"]
BASE_COLS = ["country_name", "pop_2050", "urban_pct_2024",
             "in_main_set", "is_africa"]
CHECK_RTOL = 1e-9           # recompute vs country_table.csv (relative)
CHECK_ATOL = 1e-15          # absolute floor for values that are exactly zero
GATE_KEYS = {"n": "n_countries"}   # HEADLINE_GATE key -> summary key, if renamed
CHINA = "CHN"
# Caption premise. "Stable": the severe urban population without China varies
# by at most this share of its main-text value (both bounds). The above-range
# spread is stated from the data (above_effect), so it needs no premise.
CAPTION_MAX_EX_CHINA_REL_SPREAD = 0.10

OUT_DIR = Path(cfg.OUT_ROOT) / "08_tables"
STEM = "methods_ssp_aggregation"
TITLE = ("Sensitivity of the 2050 SSP-range classification to the SSP "
         "aggregation rule")
ROLE = "source data for Supplementary Note 1"  # not a Supplementary Table
SCRIPT_REL = Path(__file__).resolve().relative_to(_REPO).as_posix()
SHEET_B = "B. Status changes"
SHEET_C = "C. Severe-set changes"
SHEET_D = "D. One-RCP sweep"


@contextlib.contextmanager
def _overrides(mod, **attrs):
    """Temporarily set module-level constants."""
    missing = [k for k in attrs if not hasattr(mod, k)]
    if missing:
        raise AttributeError(f"{mod.__name__} has no attribute(s) {missing}")
    saved = {k: getattr(mod, k) for k in attrs}
    for k, v in attrs.items():
        setattr(mod, k, v)
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(mod, k, v)


# ── Projection-table rules ───────────────────────────────────────────────────
def parse_products(fut: pd.DataFrame) -> pd.DataFrame:
    """Add family / ssp / rcp parsed from FAMILY_SSPk[_RCPxy | _RCPx.y]."""
    rcp = fut["product"].str.extract(r"RCP(\d)\.?(\d)")
    out = fut.assign(
        family=fut["product"].str.split("_").str[0],
        ssp=fut["product"].str.extract(r"(SSP[1-5])", expand=False),
        rcp=rcp[0] + "." + rcp[1],          # NaN where the product has no RCP
    )
    unknown = sorted(set(out["family"]) - set(cfg.MODEL_FAMILIES))
    if unknown or out["ssp"].isna().any():
        raise ValueError(f"unparseable projection products: families {unknown}, "
                         f"{int(out['ssp'].isna().sum())} rows without SSP")
    return out


def one_rcp(fut: pd.DataFrame, pick: dict[str, str]) -> pd.DataFrame:
    """Keep the picked RCP per SSP; families without RCP variants untouched.

    Stops unless every (family, SSP) of the input keeps exactly one product and
    every family-SSP-country-year of the input keeps exactly one row, so a pick
    that a family does not ship cannot silently drop that family's vote.
    """
    out = fut[fut["rcp"].isna() | fut["rcp"].eq(fut["ssp"].map(pick))]
    pairs = fut.groupby(["family", "ssp"]).size().index
    n = (out.groupby(["family", "ssp"])["product"].nunique()
         .reindex(pairs, fill_value=0))
    if n.ne(1).any():
        raise ValueError(f"RCP pick {pick} does not leave one product per "
                         f"(family, SSP):\n{n[n.ne(1)]}")
    if out.duplicated(ROW_KEYS).any() or len(out) != len(fut[ROW_KEYS].drop_duplicates()):
        raise ValueError(f"RCP pick {pick} does not leave exactly one row per "
                         "family-SSP-country-year")
    return out


def family_first(fut: pd.DataFrame) -> pd.DataFrame:
    """Median over RCP variants within each (family, SSP, country, year)."""
    out = fut.groupby(ROW_KEYS, dropna=False, as_index=False)["u_mean_area"].median()
    return out.assign(product=out["family"] + "_" + out["ssp"])


def rcp_combinations(fut: pd.DataFrame) -> list[dict[str, str]]:
    """Every single-RCP pick using variants shipped by all RCP-resolved families."""
    per_family = (fut.dropna(subset=["rcp"])
                  .groupby(["ssp", "family"])["rcp"].agg(frozenset))
    options = {ssp: sorted(frozenset.intersection(*grp))
               for ssp, grp in per_family.groupby(level="ssp")}
    if any(not options.get(s) for s in SSPS):
        raise ValueError(f"no common RCP variant for some SSPs: {options}")
    combos = [dict(zip(SSPS, c, strict=True))
              for c in itertools.product(*(options[s] for s in SSPS))]
    if SCENARIO_RCP not in combos:
        raise ValueError(f"main-text pairs {SCENARIO_RCP} not available")
    return combos


def rows_per_ssp(fut: pd.DataFrame) -> str:
    """Number of projection rows entering each 2050 SSP median, SSP1/../SSP5."""
    n = fut[fut["year"] == 2050].groupby("ssp")["product"].nunique()
    return "/".join(str(int(n.get(s, 0))) for s in SSPS)


def load_forecasts() -> pd.DataFrame:
    """All-RCP table; stops unless its main-text subset equals urban_land_projected.csv."""
    if not FUT_ALL_CSV.is_file():
        raise FileNotFoundError(f"{FUT_ALL_CSV} not found; 02_urban_land_by_country writes it next "
                                "to urban_land_projected.csv")
    fut = parse_products(pd.read_csv(FUT_ALL_CSV, usecols=KEEP_COLS))
    main = one_rcp(fut, SCENARIO_RCP)
    if set(main["product"]) != set(filter(cfg.is_scenario_product, fut["product"].unique())):
        raise ValueError("one_rcp(SCENARIO_RCP) disagrees with "
                         "pipeline_config.is_scenario_product")
    keys = ["product", "wb_a3", "unit_id", "year"]
    both = main[KEEP_COLS].merge(pd.read_csv(bam.FUT_CSV, usecols=KEEP_COLS),
                                 on=keys, how="outer", indicator=True)
    same = both["_merge"].eq("both").all() and np.allclose(
        both["u_mean_area_x"], both["u_mean_area_y"],
        rtol=CHECK_RTOL, atol=CHECK_ATOL, equal_nan=True)
    if not same:
        raise ValueError(f"{FUT_ALL_CSV.name} restricted to SCENARIO_RCP does "
                         f"not match {bam.FUT_CSV.name}; rerun 02_urban_land_by_country")
    return fut


# ── Main-text recomputation ────────────────────────────────────────────────
@contextlib.contextmanager
def _workdir():
    """Temporary TRAJ_DIR layout: ADM0/ holding a copy of the CURRENT table."""
    with tempfile.TemporaryDirectory(prefix="ssp_aggregation_") as tmp:
        work = Path(tmp)
        (work / "ADM0").mkdir()
        shutil.copyfile(bam.CUR_CSV, work / "ADM0" / bam.CUR_CSV.name)
        yield work


def _by_country(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """wb_a3 remap and de-duplication as in 01_country_table.main()."""
    df = df.assign(wb_a3=df["wb_a3"].map(lambda c: cfg.ANCHOR_TO_WB.get(c, c)))
    return df.drop_duplicates("wb_a3").set_index("wb_a3")[cols]


def recompute(fut: pd.DataFrame, work: Path) -> pd.DataFrame:
    """Projection-dependent country-table columns (index wb_a3) for one rule's table."""
    fut_csv = work / "ADM0" / bam.FUT_CSV.name
    fut[KEEP_COLS].to_csv(fut_csv, index=False)
    log = io.StringIO()
    # The sensitivity rules feed deliberately non-one-RCP tables (pooled, family-first),
    # so the one-RCP guards of 01_projection_vs_observation / 01_country_table are switched off here.
    with _overrides(proj_vs_obs, TRAJ_DIR=str(work), REQUIRE_ONE_RCP=False), \
            contextlib.redirect_stdout(log):
        anchor = proj_vs_obs.compare_level(          # = the main ADM0 table of 01_projection_vs_observation
            "ADM0",
            obs_window=proj_vs_obs.OBS_SLOPE_WINDOW_MAIN,
            obs_method=proj_vs_obs.OBS_SLOPE_METHOD_MAIN,
            fut_window=proj_vs_obs.FUT_SLOPE_WINDOW,
            fut_method=proj_vs_obs.OBS_SLOPE_METHOD_MAIN,
        )
    if anchor is None:
        raise RuntimeError(f"01_projection_vs_observation.compare_level returned no table:\n{log.getvalue()}")
    with _overrides(bam, FUT_CSV=fut_csv, REQUIRE_ONE_RCP=False):
        env = bam.compute_ssp_range_per_country()
    return (_by_country(anchor, ANCHOR_COLS)
            .join(_by_country(env, ENV_NUM_COLS + FLAG_COLS), how="outer"))


def main_set_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["in_main_set"].eq(True)]


def check_main(main: pd.DataFrame, master: pd.DataFrame) -> float:
    """Stop unless the main-rule recompute reproduces country_table.csv (main set).

    Returns the largest absolute difference over the compared numeric columns.
    """
    idx = main_set_rows(master).index
    num = ANCHOR_COLS + ENV_NUM_COLS
    got = main.loc[idx, num].to_numpy(float)
    ref = master.loc[idx, num].to_numpy(float)
    close = np.isclose(got, ref, rtol=CHECK_RTOL, atol=CHECK_ATOL, equal_nan=True)
    same_flags = (main.loc[idx, FLAG_COLS].eq(True).to_numpy()
                  == master.loc[idx, FLAG_COLS].eq(True).to_numpy())
    bad = ~close.all(axis=1) | ~same_flags.all(axis=1)
    diff = np.abs(got - ref)
    worst = float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.0
    if bad.any():
        raise RuntimeError(
            f"main-rule recompute does not reproduce {bam.OUT_CSV} for "
            f"{int(bad.sum())} main-set countries (e.g. {list(idx[bad][:5])}). "
            "Rebuild 01_projection_vs_observation and 01_country_table from the current urban_land_projected.csv "
            "first.")
    return worst


def check_gate(main: dict) -> None:
    """Stop unless the main rule reproduces pipeline_config.HEADLINE_GATE."""
    expected = dict(cfg.HEADLINE_GATE)
    got = {k: main[GATE_KEYS.get(k, k)] for k in expected}
    if got != expected:
        sys.exit(f"VALIDATION GATE FAILED: expected {expected}, got {got} "
                 "(main-text rule vs pipeline_config.HEADLINE_GATE). STOP.")
    print(f"  [GATE] PASSED — main-text rule matches pipeline_config.HEADLINE_GATE {expected}")


# ── Per-rule summaries ─────────────────────────────────────────────────────
def classify(b: pd.DataFrame) -> pd.Series:
    """'above' / 'within' / 'below' the 2050 SSP range (01_country_table flags)."""
    if b[["beyond_high", "beyond_low"]].isna().any().any():
        raise ValueError("main-set country without a 2050 SSP range")
    hi, lo = b["beyond_high"].eq(True), b["beyond_low"].eq(True)
    return pd.Series(np.where(hi, "above", np.where(lo, "below", "within")),
                     index=b.index)


def severe_table(b: pd.DataFrame, wup: pd.DataFrame) -> pd.DataFrame:
    """cap50, severe flag and 2050 urban-population bounds (POP_RANGE_PY rule)."""
    obs50 = (b["obs_baseline"] + b["slope_obs"] * poprange.OBS_YEARS_TO_TARGET).clip(lower=0)
    fct50 = (b["fcast_baseline"] + b["slope_fut"] * poprange.FCAST_YEARS_TO_TARGET).clip(lower=0)
    cap50 = fct50 / obs50.where(obs50 > 0)
    pop = b["pop_2050"].fillna(0.0)
    iso = b.index.map(lambda c: poprange.ANCHOR_TO_ISO.get(c, c))
    wup50 = pd.Series(wup["urban_pct_2050"].reindex(iso).to_numpy(), index=b.index)
    return pd.DataFrame({
        "cap50": cap50,
        "severe": cap50.lt(poprange.SEVERE_CAPTURE),
        "urban_lower": pop * b["urban_pct_2024"].fillna(0.0) / 100,
        "urban_upper": pop * wup50 / 100,   # NaN (skipped) outside WUP, as there
    })


def _severe_fields(s: pd.DataFrame, suffix: str = "") -> dict:
    return {
        f"severe_n{suffix}": len(s),
        f"severe_urban_lower{suffix}_bn": round(s["urban_lower"].sum() / 1e9, 4),
        f"severe_urban_upper{suffix}_bn": round(s["urban_upper"].sum() / 1e9, 4),
    }


def summarize(rule: str, frame: pd.DataFrame, wup: pd.DataFrame, rows: str) -> dict:
    b = main_set_rows(frame)
    status = classify(b)
    above = status.eq("above")
    africa = b["is_africa"].eq(True)
    sev = severe_table(b, wup)
    s = sev[sev["severe"]]
    if s["urban_upper"].isna().any():
        print(f"  [warn] {rule}: {int(s['urban_upper'].isna().sum())} severe "
              "countries lack a WUP 2050 share (excluded from the upper bound)")
    if b["fcast_baseline"].le(0).any():
        print(f"  [warn] {rule}: main-set countries with fcast_baseline <= 0: "
              f"{list(b.index[b['fcast_baseline'].le(0)])}")
    return {
        "rule": rule, "rule_label": RULE_LABELS.get(rule, rule),
        "forecast_rows_per_ssp": rows, "n_countries": len(b),
        "above": int(above.sum()), "within": int(status.eq("within").sum()),
        "below": int(status.eq("below").sum()),
        "above_pct": round(100.0 * above.mean(), 2),
        "pop_above_2050_bn": round(b.loc[above, "pop_2050"].sum() / 1e9, 4),
        "africa_above": int(above[africa].sum()), "africa_n": int(africa.sum()),
        "rest_above": int(above[~africa].sum()), "rest_n": int((~africa).sum()),
        **_severe_fields(s),
        **_severe_fields(s.drop(index=CHINA, errors="ignore"), "_ex_china"),
        "china_cap50": round(float(sev["cap50"].get(CHINA, np.nan)), 6),
    }


def _progress(tag: str, s: dict) -> None:
    print(f"  {tag:<28} rows/SSP {s['forecast_rows_per_ssp']:<13} "
          f"above/within/below {s['above']}/{s['within']}/{s['below']} | "
          f"pop {s['pop_above_2050_bn']:.2f} B | Africa "
          f"{s['africa_above']}/{s['africa_n']} | severe {s['severe_n']} "
          f"({s['severe_urban_lower_bn']:.2f}-{s['severe_urban_upper_bn']:.2f} B;"
          f" ex-China {s['severe_n_ex_china']}) | China cap50 {s['china_cap50']:.4f}")


def run_rules(master: pd.DataFrame, fut: pd.DataFrame, wup: pd.DataFrame):
    """Frames and summaries for the main rule, the single-RCP sweep and the
    two sensitivity rules.

    The main rule runs first and is checked against country_table.csv (before it
    is summarized) and HEADLINE_GATE. Returns (frames, summaries, sweep, max
    |diff| of the country-table check).
    """
    frames, summ, sweep = {}, {}, []
    with _workdir() as work:
        def frame_for(f: pd.DataFrame) -> pd.DataFrame:
            return master[BASE_COLS].join(recompute(f, work), how="left")

        def summary(rule: str, frame: pd.DataFrame, f: pd.DataFrame, tag: str) -> dict:
            s = summarize(rule, frame, wup, rows_per_ssp(f))
            _progress(tag, s)
            return s

        main = one_rcp(fut, SCENARIO_RCP)
        frames[MAIN_RULE] = frame_for(main)
        worst = check_main(frames[MAIN_RULE], master)
        print(f"  main-rule recompute reproduces {bam.OUT_CSV.name} "
              f"(main set; max |diff| {worst:.1e})")
        summ[MAIN_RULE] = summary(MAIN_RULE, frames[MAIN_RULE], main, "one_rcp (main text)")
        check_gate(summ[MAIN_RULE])
        for pick in rcp_combinations(fut):
            if pick == SCENARIO_RCP:
                sweep.append({"pick": pick, **summ[MAIN_RULE]})
                continue
            f = one_rcp(fut, pick)
            s = summary("one_rcp", frame_for(f), f, "one_rcp " + "/".join(pick[x] for x in SSPS))
            sweep.append({"pick": pick, **s})
        for rule, f in (("pooled", fut), ("family_first", family_first(fut))):
            frames[rule] = frame_for(f)
            summ[rule] = summary(rule, frames[rule], f, rule)
    return frames, summ, sweep, worst


# ── Panels ─────────────────────────────────────────────────────────────────
def status_changes(frames: dict) -> pd.DataFrame:
    """Panel B: main-set countries whose SSP-range status differs from main."""
    base = main_set_rows(frames[MAIN_RULE])
    ref = classify(base)
    africa = base["is_africa"].eq(True)
    rows = []
    for rule in ALT_RULES:
        st = classify(main_set_rows(frames[rule]).loc[base.index])
        for iso in ref.index[st.ne(ref)]:
            rows.append({
                "Rule": RULE_LABELS[rule], "ISO3": iso,
                "Country": base.at[iso, "country_name"],
                "Africa": "yes" if africa[iso] else "no",
                "Status, main text": ref[iso], "Status, rule": st[iso],
                "Population 2050 (million)": round(base.at[iso, "pop_2050"] / 1e6, 1),
            })
    return pd.DataFrame(rows)


def severe_changes(frames: dict, wup: pd.DataFrame) -> pd.DataFrame:
    """Panel C: main-set countries whose severe-under-capture status differs."""
    base = main_set_rows(frames[MAIN_RULE])
    ref = severe_table(base, wup)
    rows = []
    for rule in ALT_RULES:
        t = severe_table(main_set_rows(frames[rule]).loc[base.index], wup)
        for iso in ref.index[t["severe"].ne(ref["severe"])]:
            rows.append({
                "Rule": RULE_LABELS[rule], "ISO3": iso,
                "Country": base.at[iso, "country_name"],
                "Capture ratio 2050, main text": round(ref.at[iso, "cap50"], 4),
                "Capture ratio 2050, rule": round(t.at[iso, "cap50"], 4),
                "Severe, main text": "yes" if ref.at[iso, "severe"] else "no",
                "Severe, rule": "yes" if t.at[iso, "severe"] else "no",
                "Urban population 2050, lower (million)":
                    round(ref.at[iso, "urban_lower"] / 1e6, 1),
                "Urban population 2050, upper (million)":
                    round(ref.at[iso, "urban_upper"] / 1e6, 1),
            })
    return pd.DataFrame(rows)


def _n_rows(panel: pd.DataFrame, label: str) -> int:
    return int(panel["Rule"].eq(label).sum()) if len(panel) else 0


def sweep_panel(sweep: list[dict]) -> pd.DataFrame:
    """Panel D: all single-RCP combinations (varying SSPs only)."""
    varying = [s for s in SSPS if len({r["pick"][s] for r in sweep}) > 1]
    rows = []
    for r in sweep:
        rows.append({
            **{f"{s} RCP": r["pick"][s] for s in varying},
            "Above": r["above"], "Within": r["within"], "Below": r["below"],
            "Population above, 2050 (billion)": round(r["pop_above_2050_bn"], 2),
            f"Africa above (of {r['africa_n']})": r["africa_above"],
            "Severe (countries)": r["severe_n"],
            "Severe urban population 2050, lower (billion)":
                round(r["severe_urban_lower_bn"], 2),
            "Severe urban population 2050, upper (billion)":
                round(r["severe_urban_upper_bn"], 2),
            "Severe excluding China (countries)": r["severe_n_ex_china"],
            "China capture ratio 2050": round(r["china_cap50"], 4),
            "Note": ("★ main text (ScenarioMIP / ZHANG pairs)"
                     if r["pick"] == SCENARIO_RCP else ""),
        })
    return pd.DataFrame(rows)


def _bounds(s: dict, suffix: str = "") -> str:
    return (f"{s[f'severe_urban_lower{suffix}_bn']:.2f}–"
            f"{s[f'severe_urban_upper{suffix}_bn']:.2f}")


def primary_table(summ: dict) -> pd.DataFrame:
    """Primary table: quantities as rows, one column per rule."""
    def changed(key: str):
        return lambda s: "—" if s["rule"] == MAIN_RULE else str(s[key])

    spec = [
        ("Projection rows per SSP median (SSP1/2/3/4/5)",
         lambda s: s["forecast_rows_per_ssp"]),
        ("Above / within / below the SSP range (countries)",
         lambda s: f"{s['above']} / {s['within']} / {s['below']}"),
        ("Share above the SSP range (%)", lambda s: f"{s['above_pct']:.1f}"),
        ("2050 population of countries above the SSP range (billion)",
         lambda s: f"{s['pop_above_2050_bn']:.2f}"),
        ("Africa above the SSP range (n / N)",
         lambda s: f"{s['africa_above']} / {s['africa_n']}"),
        ("Rest of world above the SSP range (n / N)",
         lambda s: f"{s['rest_above']} / {s['rest_n']}"),
        ("Severe under-capture in 2050 (countries)", lambda s: str(s["severe_n"])),
        ("2050 urban population of severe countries (billion, lower–upper)", _bounds),
        ("Severe under-capture excluding China (countries)",
         lambda s: str(s["severe_n_ex_china"])),
        ("2050 urban population of severe countries excluding China "
         "(billion, lower–upper)", lambda s: _bounds(s, "_ex_china")),
        ("China 2050 capture ratio", lambda s: f"{s['china_cap50']:.4f}"),
        ("Countries whose SSP-range status differs from the main text",
         changed("n_status_changed")),
        ("Countries whose severe status differs from the main text",
         changed("n_severe_changed")),
    ]
    n = summ[MAIN_RULE]["n_countries"]
    rows = [{f"Quantity (main analysis set, N = {n})": label,
             **{RULE_LABELS[r]: fn(summ[r]) for r in RULE_LABELS}}
            for label, fn in spec]
    return pd.DataFrame(rows)


# ── Text ───────────────────────────────────────────────────────────────────
def _span(values, fmt: str = "{}") -> str:
    """'lo–hi' of the formatted extremes, or one value when they coincide."""
    lo, hi = fmt.format(min(values)), fmt.format(max(values))
    return lo if lo == hi else f"{lo}–{hi}"


def _and(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _counts(s: dict) -> str:
    return f"{s['above']}/{s['within']}/{s['below']}"


def above_effect(every: list[dict]) -> str:
    """What the rule does to the above-range count, from its spread over
    every rule and single-RCP combination (the wording of Supplementary Note 1)."""
    spread = max(s["above"] for s in every) - min(s["above"] for s in every)
    if spread == 0:
        return "does not change the count above the SSP range"
    noun = "country" if spread == 1 else "countries"
    return ("changes the count above the SSP range by at most "
            f"{NUMBER_WORDS.get(spread, spread)} {noun}")


def caption(summ: dict, sweep: list[dict], doubled: list[str], china: dict) -> str:
    """Caption text; rule definitions fixed, every number taken from the run.

    ``china`` holds China's 2050 urban-population bounds (billion).
    """
    m, p, f = summ[MAIN_RULE], summ["pooled"], summ["family_first"]
    rules, every = list(summ.values()), list(summ.values()) + sweep
    rows = p["forecast_rows_per_ssp"].split("/")
    fams = _and(doubled)
    return (
        f"Countries of the main analysis set (N = {m['n_countries']}) whose "
        "observation-based 2050 urban land fraction lies above, within or below the "
        "SSP1–SSP5 range, under three rules for reducing the projection ensemble "
        f"to one value per scenario. {fams} ship two RCP variants for SSP1, "
        "SSP4 and SSP5. The main-text rule keeps one per scenario, SSP1-2.6, "
        "SSP2-4.5, SSP3-7.0, SSP4-3.4 and SSP5-8.5 (the pairs ZHANG provides "
        "and, for SSP1, SSP2, SSP3 and SSP5, the CMIP6 ScenarioMIP Tier-1 "
        "scenarios; O'Neill et al. 2016), so every family has one vote per "
        f"scenario ({m['forecast_rows_per_ssp'].split('/')[0]} projections per "
        "SSP). Two sensitivity rules are shown. Pooled takes the median over "
        f"all family–RCP realizations ({rows[0]} for SSP1, SSP4 and SSP5; "
        f"{rows[1]} for SSP2 and SSP3), so these families vote twice in three "
        "scenarios. Family-first takes the median over RCP variants within "
        f"each family, then over families. The rule {above_effect(every)} "
        "(above / within / below: "
        f"{_counts(m)} in the main text, {_counts(p)} pooled, {_counts(f)} "
        "family-first); across the three rules and all single-RCP combinations "
        f"(panel D) it spans {_span([s['above'] for s in every])} of "
        f"{m['n_countries']} countries, "
        f"{_span([s['pop_above_2050_bn'] for s in every], '{:.2f}')} billion "
        f"people in 2050 and {_span([s['africa_above'] for s in every])} of "
        f"{m['africa_n']} African countries. Excluding China, the "
        "severe-under-capture set is also stable across the three rules "
        f"({_span([s['severe_n_ex_china'] for s in rules])} countries; "
        "2050 urban population "
        f"{_span([s['severe_urban_lower_ex_china_bn'] for s in rules], '{:.2f}')}"
        " billion at the lower bound and "
        f"{_span([s['severe_urban_upper_ex_china_bn'] for s in rules], '{:.2f}')}"
        " billion at the upper bound). China's 2050 capture "
        f"ratio sits at {_span([s['china_cap50'] for s in every], '{:.2f}')}, "
        f"around the {poprange.SEVERE_CAPTURE:.2f} threshold "
        f"({m['china_cap50']:.3f} in the main text, {p['china_cap50']:.3f} "
        f"pooled, {f['china_cap50']:.3f} family-first), so whether its "
        f"{china['lower']:.2f}–{china['upper']:.2f} billion urban residents "
        "count as severe depends on the rule: the severe urban population is "
        f"{_bounds(m)} billion ({m['severe_n']} countries) in the main text, "
        f"{_bounds(p)} billion ({p['severe_n']}) pooled and {_bounds(f)} "
        f"billion ({f['severe_n']}) family-first."
    )


def caption_warnings(summ: dict, sweep: list[dict]) -> list[str]:
    """Premises of the fixed caption wording that the data do not meet."""
    warnings = []
    main = summ[MAIN_RULE]
    for key in ("severe_urban_lower_ex_china_bn", "severe_urban_upper_ex_china_bn"):
        vals = [s[key] for s in summ.values()]
        if max(vals) - min(vals) > CAPTION_MAX_EX_CHINA_REL_SPREAD * main[key]:
            warnings.append(f"{key} spans {min(vals):.2f}–{max(vals):.2f} across "
                            "rules, but the caption calls it stable")
    thr = poprange.SEVERE_CAPTURE
    cn = {k: s["china_cap50"] for k, s in summ.items()}
    if not min(cn.values()) < thr <= max(cn.values()):
        warnings.append("China's severe status does not depend on the rule "
                        f"(capture ratios {cn})")
    return warnings


NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
                6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
PRODUCT_LABELS = {"WSF_1985_2015": "WSF 1985–2015", "GLCFCS": "GLC-FCS30"}


def _label(product: str) -> str:
    return PRODUCT_LABELS.get(product, product.replace("_", " "))


def _years_text(years: list[int]) -> str:
    """'2010–2015' for a run of years, else '2010, 2015 and 2020'."""
    if years == list(range(years[0], years[-1] + 1)):
        return f"{years[0]}–{years[-1]}"
    return _and([str(y) for y in years])


def observed_basis(cur: pd.DataFrame) -> dict:
    """Canonical products behind obs_2050, from the CURRENT table (columns product, year).

    level: products observed in BASELINE_YEARS; slope: products with at least
    three years in the observed slope window, with those years; last_year: the
    final year of the slope products that have no baseline level
    (WSF 1985-2015 enters the slope but not the 2018-2020 level).
    """
    c = cur[(cur["year"] <= cfg.OBS_END_YEAR) & ~cur["product"].isin(cfg.EXCLUDE_CURRENT)]
    lo, hi = cfg.OBS_SLOPE_WINDOW_MAIN
    in_window = c[c["year"].between(lo, hi)].groupby("product")["year"].unique()
    slope = {p: sorted(int(y) for y in ys) for p, ys in in_window.items() if len(ys) >= 3}
    level = sorted(c.loc[c["year"].isin(cfg.BASELINE_YEARS), "product"].unique())
    last = c.groupby("product")["year"].max()
    return {"level": level, "slope": slope, "window": (lo, hi),
            "last_year": {p: int(last[p]) for p in slope if p not in level}}


def _basis_text(basis: dict) -> str:
    b0, b1 = min(cfg.BASELINE_YEARS), max(cfg.BASELINE_YEARS)
    lo, hi = basis["window"]
    ends = [f"{_label(p)} ends in {y}" for p, y in sorted(basis["last_year"].items())]
    partial: dict[str, list[str]] = {}
    for p, years in sorted(basis["slope"].items()):
        if years != list(range(lo, hi + 1)):
            partial.setdefault(_years_text(years), []).append(_label(p))
    detail = "; ".join(f"{_and(names)}: {txt}" for txt, names in partial.items())
    n_level, n_slope = len(basis["level"]), len(basis["slope"])
    return (f"the median {b0}–{b1} level of the {NUMBER_WORDS.get(n_level, n_level)} "
            f"canonical satellite products observed in {b0}–{b1}"
            + (f" ({'; '.join(ends)})" if ends else "")
            + f" plus {poprange.OBS_YEARS_TO_TARGET:g} × the median of the "
            f"{NUMBER_WORDS.get(n_slope, n_slope)} products' Theil–Sen slopes, "
            f"each over its years within {lo}–{hi}"
            + (f" ({detail})" if detail else ""))


def notes(worst: float, basis: dict) -> list[str]:
    return [
        "Classification: above if obs_2050 > max_k SSP_k(2050), below if "
        "obs_2050 < min_k SSP_k(2050), within otherwise. obs_2050 is "
        f"{_basis_text(basis)}. The 2018–2020 level is centred on 2019; "
        "obs_2050 does not depend on the rule.",
        "Each rule is applied to the country-level projection trajectories of "
        "all family–RCP products before any aggregation, so it also changes "
        "the projected baseline (per-SSP median at 2020, then the median over "
        "SSPs; ZHANG and HUANG have no 2020 layer) and the projected growth "
        "rate (Theil–Sen 2020–2050 per product with at least three layers in "
        "that window, then the median over products within each SSP and over "
        "SSPs; for family-first the within-family median trajectory is one "
        "product). Both are recomputed with the main-text code.",
        "Population: UN World Population Prospects 2024, Medium variant, 2050.",
        "Severe under-capture: 2050 capture ratio = max(projected baseline + "
        f"projected growth rate × {poprange.FCAST_YEARS_TO_TARGET:g}, 0) / "
        "max(observed baseline + observed growth rate × "
        f"{poprange.OBS_YEARS_TO_TARGET:g}, 0) < {poprange.SEVERE_CAPTURE:.2f}. "
        "Urban population: "
        "lower bound = 2050 population × World Bank 2024 urban share; upper "
        "bound = 2050 population × UN World Urbanization Prospects 2025 "
        "projected 2050 urban share (national definitions).",
        "The main-text column reproduces the main-text country table to "
        "machine precision (checked at run time on all countries of the main "
        "analysis set; max "
        f"|difference| {worst:.1e}) and the headline counts.",
        "Panel B lists countries whose above / within / below status differs "
        "from the main text; panel C countries whose severe-under-capture "
        "status differs; panel D all single-RCP combinations, where the ★ row "
        "is the main-text rule.",
        "Reference: O'Neill, B. C. et al. The Scenario Model Intercomparison "
        "Project (ScenarioMIP) for CMIP6. Geosci. Model Dev. 9, 3461–3482 "
        "(2016), doi:10.5194/gmd-9-3461-2016.",
    ]


def _decimals(col: pd.Series) -> int:
    """Decimals needed to show every (already rounded) value of a float column."""
    return max((len(np.format_float_positional(v, trim="-").partition(".")[2])
                for v in col.dropna()), default=0)


def _md_table(df: pd.DataFrame) -> str:
    """Markdown table; float columns share one number of decimals."""
    places = {c: _decimals(df[c]) for c in df.columns if df[c].dtype.kind == "f"}

    def cell(col: str, v) -> str:
        if col not in places:
            return str(v)
        return "" if np.isnan(v) else f"{v:.{places[col]}f}"

    out = "| " + " | ".join(map(str, df.columns)) + " |\n"
    out += "|" + "|".join(["---"] * len(df.columns)) + "|\n"
    for row in df.itertuples(index=False):
        cells = (cell(c, v) for c, v in zip(df.columns, row, strict=True))
        out += "| " + " | ".join(cells) + " |\n"
    return out


def _check_line(warnings: list[str]) -> str:
    return "CAPTION CHECK FAILED: " + "; ".join(warnings) + ". Revise the caption."


def render_md(cap: str, primary: pd.DataFrame, note_lines: list[str],
              panels: dict[str, pd.DataFrame], warnings: list[str]) -> str:
    parts = [f"# {TITLE} ({ROLE})\n"]
    if warnings:
        parts.append(f"> {_check_line(warnings)}\n")
    parts += [cap + "\n", "## Primary table\n", _md_table(primary), "## Notes\n"]
    parts += [f"{i}. {line}" for i, line in enumerate(note_lines, 1)]
    parts.append("")
    for name, df in panels.items():
        parts += [f"## Panel {name}\n",
                  _md_table(df) if len(df) else "(no countries)\n"]
    parts.append(f"Generated by `{SCRIPT_REL}`.\n")
    return "\n".join(parts)


# ── Writers ────────────────────────────────────────────────────────────────
def load_master() -> pd.DataFrame:
    """country_table.csv indexed by wb_a3, floats parsed exactly."""
    master = pd.read_csv(bam.OUT_CSV, float_precision="round_trip").set_index("wb_a3")
    if master.index.duplicated().any():
        raise ValueError(f"duplicate wb_a3 rows in {bam.OUT_CSV}")
    return master


def main() -> None:
    print("=" * 72)
    print("SSP aggregation-rule sensitivity (main: one RCP per SSP; pooled; family-first)")
    print("=" * 72)
    master = load_master()
    fut = load_forecasts()
    wup = (pd.read_csv(poprange.WUP_CSV)
           .drop_duplicates("iso3", keep="last").set_index("iso3"))
    print(f"  country table: {bam.OUT_CSV}\n  future: {FUT_ALL_CSV}")

    frames, summ, sweep, worst = run_rules(master, fut, wup)

    panel_b, panel_c = status_changes(frames), severe_changes(frames, wup)
    summ = {r: {**summ[r],
                "n_status_changed": _n_rows(panel_b, RULE_LABELS[r]),
                "n_severe_changed": _n_rows(panel_c, RULE_LABELS[r])}
            for r in RULE_LABELS}
    doubled = sorted(fut.dropna(subset=["rcp"])["family"].unique())
    cn = severe_table(main_set_rows(frames[MAIN_RULE]), wup).loc[CHINA]
    china = {"lower": cn["urban_lower"] / 1e9, "upper": cn["urban_upper"] / 1e9}
    cap = caption(summ, sweep, doubled, china)
    warnings = caption_warnings(summ, sweep)
    primary = primary_table(summ)
    note_lines = notes(worst, observed_basis(
        pd.read_csv(bam.CUR_CSV, usecols=["product", "year"])))
    panels = {SHEET_B: panel_b, SHEET_C: panel_c, SHEET_D: sweep_panel(sweep)}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / f"{STEM}.csv"
    md_path = OUT_DIR / f"{STEM}.md"
    pd.DataFrame([summ[r] for r in RULE_LABELS]).to_csv(csv_path, index=False)
    md_path.write_text(render_md(cap, primary, note_lines, panels, warnings),
                       encoding="utf-8")

    print("\n" + _md_table(primary))
    for w in warnings:
        print(f"  [caption check] {w}")
    print("Written files:")
    for p in (csv_path, md_path):
        print(f"  {p}")


if __name__ == "__main__":
    main()
