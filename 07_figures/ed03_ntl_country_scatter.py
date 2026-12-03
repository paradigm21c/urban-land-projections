"""
Extended Data Fig. 3 — Night-time light trends independently support the
above-range signal. Output base `ed03_ntl_country_scatter`.

Three panels:
  (a) S_obs-binned NTL distribution: each S_obs bin
      (pp/yr, urban land fraction Theil-Sen slope) gets a vertical box over the
      main-set countries in it plus jittered dots coloured by env_cat; the
      extreme-NTL countries are labelled inline; statistically significant
      dimmers (Mann-Kendall p < 0.05) carry grey rings.
  (b) Baseline-normalized growth rates (%/yr), urban land fraction vs NTL, per
      SSP-range class. Urban: slope_obs / obs_baseline (2018-2020 baseline).
      NTL: Theil-Sen slope / fitted 2019 level, the midpoint of the
      2014-2024 window (see ntl_relative_growth). The fitted 2014 and 2024
      levels are written as a sensitivity.
  (c) NTL Theil-Sen slope by SSP-range class (boxplot, full main analysis set).

Primary set: all countries of the main analysis set, no exclusion (Haiti and
Iraq from their ISO_A3 polygons, see Source note). Robustness set
("LED-clean"): statistically significant country-mean dimmers excluded,
i.e. high-income countries whose country-mean VIIRS NTL declines with
Mann-Kendall p < 0.05 over 2014-2024. The phenomenon is documented with daily
imagery of the same VIIRS Black Marble record by Li, Wang, Kyba, Román, Seto et al. (2026),
*Nature* 652, 379–386, and in the broader LED-transition literature (Kyba
et al. 2017 *Sci. Adv.* 3 e1701528; Sánchez de Miguel et al. 2022
*Sci. Adv.* 8 eabl6891); we use those works as references for the
*mechanism*, not as a published country list.

Statistics, printed and written to ed03_night_lights_summary.csv for both sets:
Pearson (with 95 % CI) and Spearman r of S_obs vs S_NTL; median relative
growth (urban, NTL) and median absolute NTL slope for all, above-range and
not-above countries with the above / not-above ratios (NTL also with the
fitted 2014 and 2024 levels as the base); and the annual (VNP46A4) vs
monthly (VNP46A3, 2017-01 to 2024-12) NTL slope correlation on the plotted
countries.

Window: annual VIIRS VNP46A4 2014–2024 (skipping 2012–2013 sensor-
instability years per Li et al. 2026 baseline).

Consistency check: Li et al. 2026 Supplementary Table 3
(12_Auxdata/01_NTL/Li_2026/Zhu_SItable3.xlsx; third-party, not deposited)
gives each country's cumulative 2014-2022 radiance change from daily VIIRS
imagery, split into abrupt and gradual change. With it, ed03 writes
ed03_night_lights_li2026_comparison.csv: the correlation of that change (% of
the 2014 radiance) with the relative NTL growth here, its median by
SSP-range class, and the gradual (LED-type) part for the significant
dimmers. Without it, ed03 rewrites the deposited comparison table
unchanged after checking that it was computed on the same country frame,
and skips the comparison when there is no deposited copy either.

Source: country_table.csv + 04_independent_evidence/night_lights_annual_slope.csv +
        04_independent_evidence/night_lights_monthly_slope.csv +
        04_independent_evidence/night_lights_annual_mann_kendall.csv (+ the optional Li table).
Note: HTI/IRQ carry null WB_A3 in the WB ADM0 shapefile and have no zone in
        the ADM0 RID grid; 01_night_lights_annual and 02_night_lights_monthly
        compute their VIIRS series from the ISO_A3 polygons with the same
        area-weighted Theil-Sen / Mann-Kendall method
        (urban_land_projections.night_lights), so this figure's universe matches
        Fig 4 exactly (main analysis set, N = 177). The script stops if a
        main-set country has no NTL slope.
Output: ed03_ntl_country_scatter.{jpg,pdf} (07_figures/extended_data);
        ed03_night_lights_by_country.csv, ed03_night_lights_summary.csv and
        ed03_night_lights_li2026_comparison.csv in 07_figures/source_data.
"""
from __future__ import annotations

import hashlib
import io
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, spearmanr, pearsonr

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

from urban_land_projections.figstyle._style import (
    apply_nature_style,
    SINGLE_COL,
    DOUBLE_COL,
    DPI,
    nature_axes,
    add_panel_label,
    save_fig,
    bottom_legend,
    ENV_ABOVE, ENV_WITHIN, ENV_BELOW,
    NAT_GREY,
    SCATTER_S, SCATTER_S_RING,
)
from urban_land_projections.paths import fig_dir, ensure_dir
from urban_land_projections import pipeline_config as cfg
from urban_land_projections.pipeline_config import ANCHOR_TO_WB

# ── Inputs ───────────────────────────────────────────────────────────
COUNTRY_TABLE_CSV = Path(cfg.OUT_ROOT) / "06_country_table" / "country_table.csv"
NTL_SLOPE = Path(cfg.OUT_ROOT) / "04_independent_evidence" / "night_lights_annual_slope.csv"
NTL_SLOPE_MONTHLY = Path(cfg.OUT_ROOT) / "04_independent_evidence" / "night_lights_monthly_slope.csv"
NTL_MK = Path(cfg.OUT_ROOT) / "04_independent_evidence" / "night_lights_annual_mann_kendall.csv"
LI_SI_TABLE3 = Path(cfg.aux_path("12_Auxdata", "01_NTL", "Li_2026", "Zhu_SItable3.xlsx"))
OUT_BASENAME = "ed03_ntl_country_scatter"
OUT_DATA_NAME = "ed03_night_lights_by_country.csv"
OUT_SUMMARY_NAME = "ed03_night_lights_summary.csv"
OUT_LI_NAME = "ed03_night_lights_li2026_comparison.csv"
# Every table goes to the figure source-data folder.
OUT_DIRS = (Path(cfg.FIGURE_DATA_DIR),)

# Mann-Kendall significance threshold for country-mean-dimmer flagging
MK_PVALUE_THRESHOLD = 0.05
# Unit of the NTL Theil-Sen slope, on the panel a and panel c axes
NTL_SLOPE_UNIT = r"nW cm$^{-2}$ sr$^{-1}$ /yr"

# Annual NTL window of 01_night_lights_annual (VNP46A4).
NTL_FIRST_YEAR = 2014
NTL_LAST_YEAR = 2024
# Relative NTL growth divides the Theil-Sen slope by the fitted level at the
# window midpoint; the window edges are a sensitivity.
NTL_BASE_YEAR = (NTL_FIRST_YEAR + NTL_LAST_YEAR) // 2          # 2019
NTL_BASE_YEARS_SENSITIVITY = (NTL_FIRST_YEAR, NTL_LAST_YEAR)
NTL_TREND_COL = f"ntl_trend_{NTL_BASE_YEAR}"

# Li et al. 2026 SI Table 3: region, 2014 radiance, then net / brightening /
# dimming radiance change 2014-2022 for all, abrupt and gradual change.
LI_SI3_SHEET = "CumulativeRadianceChange"
LI_SI3_COLUMNS = ["Region", "initial", "all_net", "all_bright", "all_dim",
                  "abrupt_net", "abrupt_bright", "abrupt_dim",
                  "gradual_net", "gradual_bright", "gradual_dim"]
# World Bank names that Li et al. spell differently; every other main-set name
# matches once the published table's mis-encoded accents are repaired.
_LI_REGION_NAMES = {
    "BHS": "Bahamas, The", "COD": "Congo, Democratic Republic of",
    "COG": "Congo, Rep. of", "EGY": "Egypt, Arab Republic of", "GMB": "Gambia, The",
    "IRN": "Iran, Islamic Republic of", "KOR": "Korea, Republic of", "SWZ": "eSwatini",
    "TUR": "Turkey", "VEN": "Venezuela, Republica Bolivariana de", "VNM": "Vietnam",
    "YEM": "Yemen, Republic of",
}
LI_TABLE_COLUMNS = ["block", "item", "n", "quantity", "value"]

# SSP-range class colours, as in the caption.
C_ABOVE  = "#b71c1c"   # deep red
C_WITHIN = "#009E73"   # green
C_BELOW  = "#0072B2"   # blue
C_LED    = NAT_GREY

def repair_mojibake(name: str) -> str:
    """Undo the UTF-8-read-as-Mac-Roman accents of the published Li table
    ("C√¥te d'Ivoire" -> "Côte d'Ivoire"); any other name passes unchanged."""
    try:
        return name.encode("mac_roman").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return name


def li_region_name(wb_a3: str, country_name: str) -> str:
    """The Li et al. 2026 region name of a World Bank country."""
    return _LI_REGION_NAMES.get(wb_a3, country_name)


def load_li_si_table3(path: Path) -> pd.DataFrame:
    """Li et al. 2026 SI Table 3, one row per region: the net, gradual and
    abrupt radiance change 2014-2022 in % of the 2014 radiance.

    Stops on another layout (header cells other than Region, Initial and
    All / Abrupt / Gradual Change with net, brightening and dimming each; a
    non-numeric value; brightening below zero, dimming above zero, or net
    change other than brightening + dimming) and on a duplicated region."""
    raw = pd.read_excel(path, sheet_name=LI_SI3_SHEET, header=None)
    width = len(LI_SI3_COLUMNS)

    def head(r: int, c: int) -> str:
        return str(raw.iat[r, c]).strip() if raw.shape[1] > c else ""

    ok = (raw.shape[0] > 3 and raw.shape[1] >= width
          and head(1, 0) == "Region" and head(1, 1).startswith("Initial")
          and [head(1, c) for c in (2, 5, 8)] == ["All Change", "Abrupt Change", "Gradual Change"]
          and all(head(2, c + k).startswith(word) for c in (2, 5, 8)
                  for k, word in enumerate(("Net", "Brightening", "Dimming"))))
    if ok:
        li = raw.iloc[3:, :width].set_axis(LI_SI3_COLUMNS, axis=1).dropna(subset=["Region"])
        v = li[LI_SI3_COLUMNS[1:]].apply(pd.to_numeric, errors="coerce")
        bright = v[[f"{g}_bright" for g in ("all", "abrupt", "gradual")]]
        dim = v[[f"{g}_dim" for g in ("all", "abrupt", "gradual")]]
        ok = (not v.isna().any().any() and not (bright < 0).any().any()
              and not (dim > 0).any().any()
              and np.allclose(v["all_net"], v["all_bright"] + v["all_dim"], rtol=1e-6))
    if not ok:
        raise ValueError(f"{path}: unexpected layout of sheet {LI_SI3_SHEET!r} (header cells, "
                         "non-numeric values, brightening < 0, dimming > 0 or net change "
                         "other than brightening + dimming)")
    region = li["Region"].astype(str).str.strip().map(repair_mojibake)
    if region.duplicated().any():
        raise ValueError(f"{path}: duplicated regions {sorted(region[region.duplicated()])}")
    base = v["initial"].where(v["initial"] > 0)
    return pd.DataFrame({"Region": region.to_numpy(),
                         "li_net_pct": (100 * v["all_net"] / base).to_numpy(),
                         "li_gradual_pct": (100 * v["gradual_net"] / base).to_numpy(),
                         "li_abrupt_pct": (100 * v["abrupt_net"] / base).to_numpy()})


def frame_fingerprint(mg: pd.DataFrame) -> str:
    """Countries, names, income groups, SSP-range classes and dimmer flags of a
    country frame: everything the Li comparison matches or groups on."""
    keys = sorted(f"{a}|{n}|{i}|{c}|{bool(d)}" for a, n, i, c, d in
                  zip(mg["wb_a3"], mg["country_name"], mg["income_group"],
                      mg["env_cat"], mg["sig_dimmer"]))
    return "sha256:" + hashlib.sha256("\n".join(keys).encode()).hexdigest()[:16]


def _rel_ntl_moments(mg: pd.DataFrame) -> tuple[int, float, float]:
    """Count, sum and sum of squares of the finite relative NTL growth."""
    r = mg["rel_NTL_pct"].dropna()
    return len(r), float(r.sum()), float((r ** 2).sum())


def li_comparison_table(mg: pd.DataFrame, li: pd.DataFrame, li_sha: str) -> pd.DataFrame:
    """Li et al. 2026 net change vs this study's relative NTL growth.

    Long format (LI_TABLE_COLUMNS): coverage, Pearson / Spearman agreement
    and sign agreement, median Li net change by SSP-range class with the
    Mann-Whitney P of above vs not above, and for each significant dimmer the
    net, gradual and abrupt change with the rank of the gradual part among
    the high-income countries (1 = largest decline). `n` counts the countries
    behind a value: those with a relative NTL growth for the agreement rows,
    1 for a dimmer's own values, the high-income countries for its rank.
    The meta rows fingerprint the country frame and the relative NTL growth
    (checked when the table is reused) and record the Li file read.

    Stops when a main-set country is not in the Li table or has no positive
    2014 radiance there: the comparison covers every country and dimmer."""
    names = [li_region_name(a, n) for a, n in zip(mg["wb_a3"], mg["country_name"])]
    m = mg.assign(Region=names).merge(li, on="Region", how="left",
                                      validate="many_to_one", indicator=True)
    absent = sorted(m.loc[m["_merge"] == "left_only", "wb_a3"])
    if absent:
        raise ValueError(f"main-set countries not in Li et al. 2026 SI Table 3: {absent} "
                         "(add their Li names to _LI_REGION_NAMES)")
    no_base = sorted(m.loc[m["li_net_pct"].isna(), "wb_a3"])
    if no_base:
        raise ValueError(f"no positive 2014 radiance in Li et al. 2026 SI Table 3: {no_base}")
    n_rel, rel_sum, rel_sumsq = _rel_ntl_moments(mg)
    rows = [("meta", frame_fingerprint(mg), len(mg), "country_frame_sha256", np.nan),
            ("meta", "rel_ntl_pct", n_rel, "rel_ntl_pct_sum", rel_sum),
            ("meta", "rel_ntl_pct", n_rel, "rel_ntl_pct_sumsq", rel_sumsq),
            ("meta", li_sha, len(li), "li_si_table3_sha256", np.nan),
            ("coverage", "all", len(mg), "n_matched", len(m))]

    pair = m.dropna(subset=["rel_NTL_pct"])
    x, y = pair["rel_NTL_pct"], pair["li_net_pct"]
    r, rho = pearsonr(x, y), spearmanr(x, y)
    rows += [("agreement", "all", len(pair), q, float(v)) for q, v in (
        ("pearson_r", r.statistic), ("pearson_p", r.pvalue),
        ("spearman_rho", rho.statistic), ("spearman_p", rho.pvalue),
        ("sign_agreement_share", (np.sign(x) == np.sign(y)).mean()))]

    above = m["env_cat"] == "above"
    groups = {"above": m[above], "within": m[m["env_cat"] == "within"],
              "below": m[m["env_cat"] == "below"], "not_above": m[~above]}
    rows += [("by_class", k, len(g), "median_li_net_pct", g["li_net_pct"].median())
             for k, g in groups.items()]
    rows.append(("by_class", "above_vs_not_above", len(m), "mannwhitney_p",
                 mannwhitneyu(groups["above"]["li_net_pct"],
                              groups["not_above"]["li_net_pct"]).pvalue))

    hi = m[m["income_group"] == "High_income"]
    rank = hi["li_gradual_pct"].rank(method="min")
    for i, d in hi[hi["sig_dimmer"]].sort_values("wb_a3").iterrows():
        rows += [("dimmer", d["wb_a3"], 1, q, d[q])
                 for q in ("li_net_pct", "li_gradual_pct", "li_abrupt_pct")]
        rows.append(("dimmer", d["wb_a3"], len(hi), "gradual_rank_high_income", rank[i]))
    rows += [("high_income", "all", len(hi), "share_gradual_negative",
              (hi["li_gradual_pct"] < 0).mean()),
             ("high_income", "all", len(hi), "median_li_gradual_pct",
              hi["li_gradual_pct"].median())]
    print(f"  Li et al. 2026 (n={len(pair)}): Pearson r = {r.statistic:.3f}, "
          f"Spearman rho = {rho.statistic:.3f}; median net change 2014-2022 (%): "
          + ", ".join(f"{k} {g['li_net_pct'].median():.1f}" for k, g in groups.items()))
    return pd.DataFrame(rows, columns=LI_TABLE_COLUMNS)


def _check_deposit(raw: bytes, mg: pd.DataFrame, path: Path) -> None:
    """Stop unless the deposited Li comparison was computed on this country
    frame: the same fingerprint and the same relative NTL growth (count,
    sum and sum of squares within 1e-6, robust to last-digit noise)."""
    try:
        meta = pd.read_csv(io.BytesIO(raw)).set_index("quantity")
        stored = str(meta.loc["country_frame_sha256", "item"])
        n_dep = int(meta.loc["rel_ntl_pct_sum", "n"])
        dep = (float(meta.loc["rel_ntl_pct_sum", "value"]),
               float(meta.loc["rel_ntl_pct_sumsq", "value"]))
    except (KeyError, ValueError, TypeError) as err:
        raise ValueError(f"{path} is malformed ({err!r}); supply Li et al. 2026 SI Table 3 "
                         f"({LI_SI_TABLE3}) to recompute it") from err
    current = frame_fingerprint(mg)
    n_rel, rel_sum, rel_sumsq = _rel_ntl_moments(mg)
    if (stored != current or n_dep != n_rel
            or not np.allclose(dep, (rel_sum, rel_sumsq), rtol=1e-6)):
        raise ValueError(f"{path} was computed on another country frame (fingerprint {stored} "
                         f"vs {current}; relative NTL growth n/sum {n_dep}/{dep[0]:.6g} vs "
                         f"{n_rel}/{rel_sum:.6g}); supply Li et al. 2026 SI Table 3 "
                         f"({LI_SI_TABLE3}) to recompute it")


def li_comparison(mg: pd.DataFrame) -> bytes | None:
    """The Li et al. 2026 comparison table as CSV bytes: computed when SI
    Table 3 is present, else the deposited copy after checking it was
    computed on this country frame; None when neither exists."""
    if LI_SI_TABLE3.is_file():
        li_sha = "sha256:" + hashlib.sha256(LI_SI_TABLE3.read_bytes()).hexdigest()[:16]
        table = li_comparison_table(mg, load_li_si_table3(LI_SI_TABLE3), li_sha)
        return table.to_csv(index=False).encode("utf-8")
    deposited = OUT_DIRS[-1] / OUT_LI_NAME
    if not deposited.is_file():
        print(f"  [WARN] Li et al. 2026 SI Table 3 not found ({LI_SI_TABLE3}) and no "
              f"deposited {OUT_LI_NAME}: the Li comparison is skipped")
        return None
    raw = deposited.read_bytes()
    _check_deposit(raw, mg, deposited)
    print(f"  Li et al. 2026 SI Table 3 not found: deposited {OUT_LI_NAME} kept "
          "(same country frame)")
    return raw


def _flag_sig_dimmer(df: pd.DataFrame) -> pd.Series:
    """Statistically significant country-mean dimmer: a high-income country
    (LED-retrofit context: Li et al. 2026 *Nature* 652, 379–386, Kyba et al.
    2017 *Sci. Adv.* 3, e1701528 and Sánchez de Miguel et al. 2022 *Sci. Adv.*
    8, eabl6891 document the HPS-to-LED transition as the main driver of
    dimming in high-income countries) whose Theil-Sen NTL slope is negative
    with Mann-Kendall P < MK_PVALUE_THRESHOLD.

    These countries are ringed in panel a and left out of the 'led_clean'
    set of the summary table; the full set is the primary result.
    """
    return ((df["income_group"] == "High_income")
            & (df["slope_NTL_per_yr"] < 0)
            & (df["mk_pvalue"] < MK_PVALUE_THRESHOLD))


def ntl_relative_growth(slope: pd.Series, intercept: pd.Series,
                        year: int = NTL_BASE_YEAR) -> pd.Series:
    """Relative NTL growth per year (fraction): the Theil-Sen slope over the
    value of the Theil-Sen line in `year` (01_night_lights_annual fits on calendar years, so
    that value is intercept + slope * year). NaN where it is not positive.

    Same estimator as S_NTL, and robust to a single anomalous year, unlike
    the endpoint change (NTL_last - NTL_first) / NTL_first / years.
    The default base is the window midpoint: a base at the first year blows
    up the growth of countries that start near zero radiance.
    """
    base = intercept + slope * year
    return (slope / base).where(base > 0)


def _read_ntl_table(path: Path) -> pd.DataFrame:
    """One 04_independent_evidence table with WB codes (trajectory codes remapped)."""
    df = pd.read_csv(path)
    df["wb_a3"] = df["wb_a3"].map(lambda c: ANCHOR_TO_WB.get(c, c))
    return df.drop_duplicates("wb_a3")


def load_country_frame() -> pd.DataFrame:
    """Main-set countries with their NTL slopes, Mann-Kendall test, SSP-range
    class and relative growth rates.

    Stops if a main-set country has no observed or annual NTL slope, rather
    than dropping it from the set.
    """
    m = pd.read_csv(COUNTRY_TABLE_CSV)
    b = m[m["in_main_set"]].copy()
    sl = _read_ntl_table(NTL_SLOPE)
    sl_m = _read_ntl_table(NTL_SLOPE_MONTHLY).rename(
        columns={"slope_NTL_monthly_per_yr": "slope_NTL_monthly"})
    mk = _read_ntl_table(NTL_MK)

    first, last = f"ntl_{NTL_FIRST_YEAR}", f"ntl_{NTL_LAST_YEAR}"
    mg = b.merge(sl[["wb_a3", "slope_NTL_per_yr", "intercept_NTL", "frac_change",
                     first, last]], on="wb_a3", how="left")
    mg = mg.merge(sl_m[["wb_a3", "slope_NTL_monthly", "n_months"]],
                  on="wb_a3", how="left")
    mg = mg.merge(mk[["wb_a3", "mk_tau", "mk_pvalue"]], on="wb_a3", how="left")
    missing = mg.loc[mg["slope_obs"].isna() | mg["slope_NTL_per_yr"].isna(), "wb_a3"]
    if len(missing):
        raise ValueError(f"main-set countries without slope_obs or an NTL slope: "
                         f"{sorted(missing)}; rerun 01_night_lights_annual")

    mg["sig_dimmer"] = _flag_sig_dimmer(mg)
    # Same flag under the name the source-data table and ST12 show
    mg["led_retrofit"] = mg["sig_dimmer"]
    mg["env_cat"] = np.where(mg["beyond_high"], "above",
                              np.where(mg["beyond_low"], "below", "within"))
    mg[NTL_TREND_COL] = mg["intercept_NTL"] + mg["slope_NTL_per_yr"] * NTL_BASE_YEAR
    mg["rel_obs_pct"] = (mg["slope_obs"] / mg["obs_baseline"]).clip(lower=-0.1, upper=0.2) * 100
    mg["rel_NTL_pct"] = _rel_ntl_pct(mg, NTL_BASE_YEAR)
    no_base = mg.loc[mg["rel_NTL_pct"].isna(), "wb_a3"].tolist()
    if no_base:
        print(f"  [WARN] trend value in {NTL_BASE_YEAR} not positive, relative "
              f"NTL growth undefined: {no_base}")
    return mg


def _rel_ntl_pct(mg: pd.DataFrame, year: int) -> pd.Series:
    """Relative NTL growth in %/yr with base `year`, clipped as plotted."""
    return (ntl_relative_growth(mg["slope_NTL_per_yr"], mg["intercept_NTL"], year)
            .clip(lower=-0.1, upper=0.6) * 100)


def summary_table(mg: pd.DataFrame) -> pd.DataFrame:
    """ED 3 / ST12 statistics for the full set and the LED-clean set.

    Long format: set, n, quantity, value. Relative growth in %/yr (NTL base:
    the fitted NTL_BASE_YEAR level; the *_base<year> rows use the fitted
    2014 and 2024 levels instead), absolute NTL slope in nW cm-2 sr-1 per
    yr; "above" = above the SSP range, "not_above" = within or below. The
    annual-vs-monthly correlation uses the plotted countries with a monthly
    slope.
    """
    rows = []
    for name, df in (("full", mg), ("led_clean", mg[~mg["sig_dimmer"]])):
        above = (df["env_cat"] == "above").to_numpy()
        r = pearsonr(df["slope_obs"], df["slope_NTL_per_yr"])
        ci = r.confidence_interval(confidence_level=0.95)
        am = df.dropna(subset=["slope_NTL_monthly"])
        r_am = pearsonr(am["slope_NTL_per_yr"], am["slope_NTL_monthly"])
        stats = {
            "ntl_base_year": NTL_BASE_YEAR,
            "pearson_r_urban_vs_ntl_slope": r.statistic,
            "pearson_r_urban_vs_ntl_slope_ci95_low": ci.low,
            "pearson_r_urban_vs_ntl_slope_ci95_high": ci.high,
            "pearson_p_urban_vs_ntl_slope": r.pvalue,
            "spearman_r_urban_vs_ntl_slope":
                spearmanr(df["slope_obs"], df["slope_NTL_per_yr"]).statistic,
            "n_annual_vs_monthly": len(am),
            "pearson_r_annual_vs_monthly_ntl_slope": r_am.statistic,
            "spearman_r_annual_vs_monthly_ntl_slope":
                spearmanr(am["slope_NTL_per_yr"], am["slope_NTL_monthly"]).statistic,
            "n_above": int(above.sum()),
            "n_not_above": int((~above).sum()),
        }
        columns = {"rel_urban": df["rel_obs_pct"], "rel_ntl": df["rel_NTL_pct"],
                   "abs_ntl": df["slope_NTL_per_yr"],
                   **{f"rel_ntl_base{y}": _rel_ntl_pct(df, y)
                      for y in NTL_BASE_YEARS_SENSITIVITY}}
        for key, values in columns.items():
            stem, _, base = key.partition("_base")
            suffix = f"_base{base}" if base else ""
            med_above = values[above].median()
            med_not = values[~above].median()
            stats[f"median_{stem}_all{suffix}"] = values.median()
            stats[f"median_{stem}_above{suffix}"] = med_above
            stats[f"median_{stem}_not_above{suffix}"] = med_not
            stats[f"ratio_{stem}_above_vs_not_above{suffix}"] = med_above / med_not
        rows += [{"set": name, "n": len(df), "quantity": k, "value": float(v)}
                 for k, v in stats.items()]
    return pd.DataFrame(rows)


def _print_summary(summary: pd.DataFrame, mg: pd.DataFrame) -> None:
    q = summary.set_index(["set", "quantity"])["value"]
    n = summary.drop_duplicates("set").set_index("set")["n"]
    dimmers = sorted(mg.loc[mg["sig_dimmer"], "wb_a3"])
    labels = {"full": "PRIMARY (no exclusion)",
              "led_clean": f"ROBUSTNESS (LED-clean, excluding {dimmers})"}
    for name, label in labels.items():
        print(f"\n  {label}, n={n[name]}:")
        print(f"    Pearson r = {q[(name, 'pearson_r_urban_vs_ntl_slope')]:.3f} "
              f"(95% CI {q[(name, 'pearson_r_urban_vs_ntl_slope_ci95_low')]:.2f}-"
              f"{q[(name, 'pearson_r_urban_vs_ntl_slope_ci95_high')]:.2f}; "
              f"p = {q[(name, 'pearson_p_urban_vs_ntl_slope')]:.1e})")
        print(f"    Spearman r = {q[(name, 'spearman_r_urban_vs_ntl_slope')]:.3f}")
        print(f"    above / non-above NTL abs = "
              f"{q[(name, 'ratio_abs_ntl_above_vs_not_above')]:.2f}×, NTL rel = "
              f"{q[(name, 'ratio_rel_ntl_above_vs_not_above')]:.2f}×, urban land fraction rel = "
              f"{q[(name, 'ratio_rel_urban_above_vs_not_above')]:.2f}×")
        print(f"    median relative growth %/yr (all / above / non-above): NTL "
              f"{q[(name, 'median_rel_ntl_all')]:.2f} / {q[(name, 'median_rel_ntl_above')]:.2f} / "
              f"{q[(name, 'median_rel_ntl_not_above')]:.2f} (base: fitted "
              f"{NTL_BASE_YEAR} level); urban "
              f"{q[(name, 'median_rel_urban_all')]:.2f} / {q[(name, 'median_rel_urban_above')]:.2f} / "
              f"{q[(name, 'median_rel_urban_not_above')]:.2f}")
        print("    NTL relative ratio with the fitted level of another base year: "
              + ", ".join(f"{y} {q[(name, f'ratio_rel_ntl_above_vs_not_above_base{y}')]:.2f}×"
                          for y in NTL_BASE_YEARS_SENSITIVITY))
        print(f"    annual vs monthly NTL slope (n={q[(name, 'n_annual_vs_monthly')]:.0f}): "
              f"Pearson r = {q[(name, 'pearson_r_annual_vs_monthly_ntl_slope')]:.3f}, "
              f"Spearman r = {q[(name, 'spearman_r_annual_vs_monthly_ntl_slope')]:.3f}")


def write_table(df: pd.DataFrame, name: str) -> None:
    """Write df under `name` to every OUT_DIRS folder."""
    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / name, index=False)
        print(f"  Saved data: {out_dir / name}")


def write_csv_bytes(data: bytes, name: str) -> None:
    """Write CSV bytes under `name` to every OUT_DIRS folder: the Li
    comparison, kept byte for byte when it is the deposited copy. Each copy
    is written to a temporary file and moved into place, so an interrupted
    run never leaves a truncated deposit."""
    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = out_dir / f"{name}.tmp"
        tmp.write_bytes(data)
        os.replace(tmp, out_dir / name)
        print(f"  Saved data: {out_dir / name}")


def render(mg: pd.DataFrame, n_dim: int) -> None:
    """The 3-panel ED 3 figure."""
    # Width 0.978 x DOUBLE_COL keeps the tight-cropped output under the
    # 180 mm Extended Data limit.
    fig = plt.figure(figsize=(DOUBLE_COL * 0.978, DOUBLE_COL * 0.30))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.2, 0.8],
                            wspace=0.55, left=0.10, right=0.99,
                            top=0.86, bottom=0.30)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel a: NTL slope by urban land growth bin. Each fixed-edge bin
    # (S_OBS_BINS, pp/yr) gets one vertical box over the main-set countries in
    # it plus jittered dots coloured by SSP-range class. A bin maximum is
    # labelled when it exceeds EXTREME_NTL_THRESHOLD.
    nature_axes(ax_a)
    cat_color = {"above": C_ABOVE, "within": C_WITHIN, "below": C_BELOW}
    mg = mg.assign(slope_obs_pp=mg["slope_obs"] * 100)
    S_OBS_BINS = [0.0, 0.005, 0.015, 0.030, np.inf]
    S_OBS_LABELS = ["<0.005", "0.005–0.015", "0.015–0.030", ">0.030"]
    mg = mg.assign(s_obs_bin=pd.cut(mg["slope_obs_pp"], bins=S_OBS_BINS,
                                       labels=S_OBS_LABELS, right=False))
    bin_pos = np.arange(len(S_OBS_LABELS))
    rng = np.random.default_rng(42)
    bin_data, n_per_bin = [], []
    for lab in S_OBS_LABELS:
        sub = mg[mg["s_obs_bin"] == lab].dropna(subset=["slope_NTL_per_yr"])
        bin_data.append(sub["slope_NTL_per_yr"].values if len(sub) else np.array([np.nan]))
        n_per_bin.append(len(sub))
    print(f"  S_obs-bin n (for caption): {dict(zip(S_OBS_LABELS, n_per_bin))}")
    bp_a = ax_a.boxplot(bin_data, positions=bin_pos, widths=0.55,
                         patch_artist=True, showfliers=False, zorder=2)
    for patch in bp_a["boxes"]:
        patch.set_facecolor("none"); patch.set_edgecolor(NAT_GREY); patch.set_linewidth(0.5)
    for elem in ("whiskers", "caps"):
        for line in bp_a[elem]:
            line.set_linewidth(0.4); line.set_color(NAT_GREY)
    for line in bp_a["medians"]:
        line.set_linewidth(0.8); line.set_color("black")
    for i, lab in enumerate(S_OBS_LABELS):
        sub = mg[mg["s_obs_bin"] == lab].dropna(subset=["slope_NTL_per_yr"])
        for cat, color in [("above", C_ABOVE), ("within", C_WITHIN), ("below", C_BELOW)]:
            cat_sub = sub[sub["env_cat"] == cat]
            if not len(cat_sub):
                continue
            jitter = rng.uniform(-0.18, 0.18, len(cat_sub))
            ax_a.scatter(bin_pos[i] + jitter, cat_sub["slope_NTL_per_yr"],
                         s=8, color=color, alpha=0.7,
                         edgecolor="white", linewidth=0.3, zorder=3)
        led = sub[sub["sig_dimmer"]]
        if len(led):
            jitter_led = rng.uniform(-0.18, 0.18, len(led))
            ax_a.scatter(bin_pos[i] + jitter_led, led["slope_NTL_per_yr"],
                         s=22, facecolor="none", edgecolor=C_LED,
                         linewidth=0.6, zorder=4)
    ax_a.axhline(0, color=NAT_GREY, lw=0.3, ls="-", zorder=1)
    ax_a.set_xticks(bin_pos)
    ax_a.set_xticklabels(S_OBS_LABELS, fontsize=5)
    ax_a.set_xlabel(r"Urban land growth rate (pp/yr)", fontsize=6)
    ax_a.set_ylabel(f"NTL growth rate ({NTL_SLOPE_UNIT})", fontsize=6)
    ax_a.tick_params(labelsize=5)
    y_hi_a = np.nanpercentile(mg["slope_NTL_per_yr"], 98)
    y_lo_a = max(np.nanpercentile(mg["slope_NTL_per_yr"], 1), -0.4)
    ax_a.set_ylim(y_lo_a, y_hi_a)
    # Label only per-bin maxima above an absolute threshold (S_NTL > 0.15
    # nW cm-2 sr-1 /yr, about 20x the median): noisy maxima of the low bins
    # stay unlabelled, and each bin gets at most one label.
    EXTREME_NTL_THRESHOLD = 0.15
    cand = mg.dropna(subset=["s_obs_bin"])
    top_outliers = cand.loc[
        cand.groupby("s_obs_bin", observed=True)["slope_NTL_per_yr"].idxmax()
    ]
    top_outliers = top_outliers[top_outliers["slope_NTL_per_yr"] > EXTREME_NTL_THRESHOLD]
    # Off-scale outliers: label centred above the bin column with a short
    # vertical leader below the top spine (the dot is off-scale).
    # In-scale outliers: label offset to one side, horizontal leader to the dot.
    y_span_a = y_hi_a - y_lo_a
    for _, row in top_outliers.iterrows():
        bin_idx = S_OBS_LABELS.index(row["s_obs_bin"])
        x_pos = bin_pos[bin_idx]
        s_ntl = row["slope_NTL_per_yr"]
        label = row["country_name"] if pd.notna(row["country_name"]) else row["wb_a3"]
        if s_ntl > y_hi_a:
            y_anchor = y_hi_a - y_span_a * 0.02
            y_text = y_hi_a - y_span_a * 0.08
            ax_a.annotate(f"{label} ({s_ntl:.2f}) ↑",
                          xy=(x_pos, y_anchor),
                          xytext=(x_pos, y_text),
                          textcoords="data", fontsize=5,
                          color="black", ha="center", va="top",
                          arrowprops=dict(arrowstyle="-", lw=0.3,
                                          color=NAT_GREY,
                                          shrinkA=0, shrinkB=0))
        else:
            ha = "right" if bin_idx == len(S_OBS_LABELS) - 1 else "left"
            x_off = -0.35 if ha == "right" else 0.35
            ax_a.annotate(label, xy=(x_pos, s_ntl),
                          xytext=(x_pos + x_off, s_ntl),
                          textcoords="data", fontsize=5,
                          color="black", ha=ha, va="center",
                          arrowprops=dict(arrowstyle="-", lw=0.3, color=NAT_GREY))
    add_panel_label(ax_a, "a", x=-0.24, y=1.16)

    # Panel b: grouped boxplot, 2 metrics x 3 SSP-range classes, both in %/yr
    # on one y axis.
    nature_axes(ax_b)
    metric_specs = [
        ("Urban land fraction\nrelative growth", "rel_obs_pct"),
        ("NTL\nrelative growth", "rel_NTL_pct"),
    ]
    env_specs = [
        ("above", C_ABOVE),
        ("within", C_WITHIN),
        ("below", C_BELOW),
    ]
    box_data, box_colors, positions = [], [], []
    metric_centers = []
    x = 0
    for m_name, col in metric_specs:
        metric_start = x
        for cat, color in env_specs:
            sub = mg[mg["env_cat"] == cat][col].dropna().values
            box_data.append(sub if len(sub) else np.array([np.nan]))
            box_colors.append(color)
            positions.append(x)
            x += 1
        metric_centers.append((metric_start + x - 1) / 2)
        x += 0.8
    bp_b = ax_b.boxplot(box_data, positions=positions, widths=0.7,
                         patch_artist=True, showfliers=False)
    for patch, color in zip(bp_b["boxes"], box_colors):
        patch.set_facecolor(color); patch.set_alpha(0.7); patch.set_linewidth(0.4)
    for elem in ("whiskers", "caps"):
        for line in bp_b[elem]:
            line.set_linewidth(0.4)
    for line in bp_b["medians"]:
        line.set_linewidth(0.7); line.set_color("black")
    ax_b.axhline(0, color=NAT_GREY, lw=0.3, ls="-", zorder=1)
    ax_b.set_xticks(metric_centers)
    ax_b.set_xticklabels([m[0] for m in metric_specs], fontsize=5)
    ax_b.set_ylabel(r"Baseline-normalized growth rate (%/yr)", fontsize=6)
    ax_b.tick_params(labelsize=5)
    # The y range holds every whisker end, so no whisker runs off the axes.
    all_vals = np.concatenate([d for d in box_data if len(d)])
    caps = np.concatenate([line.get_ydata() for line in bp_b["caps"]]).astype(float)
    y_hi_b = max(np.nanpercentile(all_vals, 95), np.nanmax(caps))
    y_lo_b = min(np.nanpercentile(all_vals, 5), -5, np.nanmin(caps))
    buf_b = (y_hi_b - y_lo_b) * 0.10
    ax_b.set_ylim(y_lo_b - buf_b, y_hi_b + buf_b)
    add_panel_label(ax_b, "b", x=-0.22, y=1.12)

    # Panel c: boxplot of S_NTL by SSP-range class (full main analysis set).
    nature_axes(ax_c)
    groups = ["above", "within", "below"]
    data = [mg[mg["env_cat"] == g]["slope_NTL_per_yr"].values for g in groups]
    colors = [cat_color[g] for g in groups]
    pos = np.arange(len(groups))
    bp = ax_c.boxplot(data, positions=pos, widths=0.55,
                       patch_artist=True, showfliers=False)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)
        patch.set_linewidth(0.4)
    for elem in ("whiskers", "caps"):
        for line in bp[elem]:
            line.set_linewidth(0.4)
    for line in bp["medians"]:
        line.set_linewidth(0.7)
        line.set_color("black")
    ax_c.axhline(0, color=NAT_GREY, lw=0.3, ls="-", zorder=1)
    ax_c.set_xticks(pos)
    ax_c.set_xticklabels(["Above\nrange", "Within\nrange", "Below\nrange"],
                          fontsize=5)
    ax_c.set_ylabel(r"$S_\mathrm{NTL}$" + f" ({NTL_SLOPE_UNIT})", fontsize=6)
    ax_c.tick_params(labelsize=5)
    ax_c.set_ylim(-0.05, 0.10)
    add_panel_label(ax_c, "c", x=-0.26, y=1.12)

    # Shared bottom legend: the class colours appear in all three panels;
    # the dimmer ring appears in panel a only.
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([], [], marker="o", color="none", markerfacecolor=C_ABOVE,
               markeredgecolor="white", markeredgewidth=0.4, markersize=4.5,
               label=f"Above the SSP range (n={(mg.env_cat=='above').sum()})"),
        Line2D([], [], marker="o", color="none", markerfacecolor=C_WITHIN,
               markeredgecolor="white", markeredgewidth=0.4, markersize=4.5,
               label=f"Within the SSP range (n={(mg.env_cat=='within').sum()})"),
        Line2D([], [], marker="o", color="none", markerfacecolor=C_BELOW,
               markeredgecolor="white", markeredgewidth=0.4, markersize=4.5,
               label=f"Below the SSP range (n={(mg.env_cat=='below').sum()})"),
        Line2D([], [], marker="o", color="none", markerfacecolor="none",
               markeredgecolor=C_LED, markeredgewidth=0.7, markersize=5.5,
               label=f"Significant NTL decline (n={n_dim}; "
                     f"Mann–Kendall P < {MK_PVALUE_THRESHOLD})"),
    ]
    bottom_legend(fig, legend_handles, ncol=4, y=0.04, fontsize=5)

    save_fig(fig, f"{OUT_BASENAME}.jpg", is_ed=True)


def main() -> None:
    apply_nature_style()
    print("=" * 70)
    print("ED 3 — Country-level NTL × urban land fraction (no-filter primary + MK robustness)")
    print("=" * 70, flush=True)

    mg = load_country_frame()
    n_dim = int(mg["sig_dimmer"].sum())
    print(f"  Full N = {len(mg)}  (primary, no exclusion)")
    print(f"  Significant NTL declines (Mann-Kendall P<{MK_PVALUE_THRESHOLD}) = "
          f"{n_dim}; LED-clean N = {len(mg) - n_dim} (robustness)")
    summary = summary_table(mg)
    _print_summary(summary, mg)
    li_csv = li_comparison(mg)

    render(mg, n_dim)

    out = mg[["wb_a3", "country_name", "income_group", "climate_zone",
              "slope_obs", "slope_NTL_per_yr", "slope_NTL_monthly",
              "mk_tau", "mk_pvalue",
              "frac_change", f"ntl_{NTL_FIRST_YEAR}", f"ntl_{NTL_LAST_YEAR}",
              NTL_TREND_COL,
              "rel_obs_pct", "rel_NTL_pct",
              "beyond_high", "beyond_low", "within", "env_cat",
              "sig_dimmer", "led_retrofit", "pop_2050"]].copy()
    write_table(out, OUT_DATA_NAME)
    write_table(summary, OUT_SUMMARY_NAME)
    if li_csv is not None:
        write_csv_bytes(li_csv, OUT_LI_NAME)
    print("Done.")


if __name__ == "__main__":
    main()
