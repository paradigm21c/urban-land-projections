"""
Extended Data Fig. 5 — Correlates of severe projection under-capture at
the country level.

Input: `06_country_table/country_table.csv` (main analysis set, N = 177).
The figure fits its own models on the fly.

Three panels (double column):
  (a) Model A: OLS(u_norm) ~ income + climate + baseline_z
      (HC3 robust SE). Effect on u_norm per predictor vs reference
      (Low income / A-Tropical), with 95 % CI. u_norm = the baseline
      (2020) projected-to-observed ratio of the country table,
      fcast_baseline / obs_baseline; higher = less under-projection.
  (b) Order-independent Shapley decomposition of the OLS R², Model A
      (baseline urban land fraction) and Model B (urban population share).
  (c) Share of countries with severe baseline under-capture (u_norm < 0.50)
      per income x climate cell; cells with fewer than five countries are
      hatched, empty cells grey.

Companion: Firth penalised logistic regression of 1[u_norm < 0.50]
(Methods; separation-robust; implemented here as Firth-IRLS). main()
prints its odds ratios and P values; they are not deposited.

Built-form control (ST19): national WSF3D built-up volume density (m³ of
building volume per m² of WSF settlement-pixel ground area; building
fraction 0-1; building height in m) from the wide zonal table WSF3D_ZONAL
(one row per ADM0, written by 03_building_volume.py). The
table must cover every main-set country.

Output: ed05_bias_drivers.{jpg,pdf}
        source_data/ed05_driver_decomposition.csv  (Shapley, block tests,
                                                    separability; ST6)
        source_data/ed05_model_tests.csv            (Model A / B overall
                                                    OLS F tests; ST6)
        source_data/ed05_builtform_control.csv   (built-form control,
                                                    nested F test; ST19)
"""
from __future__ import annotations

import os
import sys
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy.stats import norm, chi2_contingency, mannwhitneyu, rankdata
from scipy.stats import t as t_dist

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

from urban_land_projections.figstyle._style import (
    apply_nature_style,
    nature_axes,
    add_panel_label,
    get_batlow,
    save_fig,
    NAT_BLUE, NAT_VERMILLION, NAT_GREEN, NAT_BLACK, NAT_PURPLE,
)
from urban_land_projections import pipeline_config as cfg

COUNTRY_TABLE_CSV = (Path(cfg.OUT_ROOT) / "06_country_table" / "country_table.csv")
WSF3D_ZONAL = (Path(cfg.OUT_ROOT) / "04_independent_evidence"
               / "building_volume_by_country.csv")
# WSF3D zonal columns (one row per ADM0, area-weighted over 1-km cells):
# built-up volume per m² of WSF settlement-pixel ground area, building
# fraction 0-1, building height (m) over cells with buildings. Long-layout
# tables (variable/value_mean: volume per native pixel, fraction in %, height
# in dm) are rejected.
WSF3D_BV = "WSF3D_BV_density_m3_per_m2"
WSF3D_COLUMNS = [WSF3D_BV, "WSF3D_BF", "WSF3D_BH_m"]

INCOME_ORDER = ["Low_income", "LowerMiddle_income",
                "UpperMiddle_income", "High_income"]
INCOME_LABEL = ["Low", "Lower-mid", "Upper-mid", "High"]
# E_Polar (n=2, perfectly separated) merged into D_Cold; reference =
# A_Tropical for climate, Low_income for income.
CLIMATE_ORDER = ["A_Tropical", "B_Arid", "C_Temperate", "D_Cold"]
CLIMATE_LABEL = ["Tropical", "Arid", "Temperate", "Cold"]

SEVERE_THR = 0.50          # severe under-capture: u_norm < 0.50 (the capture-class threshold of Fig 4)
RATE_COL = "urban_pct_2024"   # WB 2024 urban-population share (% of population urban)
GROUP_COLOR = {"baseline": NAT_GREEN, "income": NAT_BLUE,
               "climate": NAT_VERMILLION, "rate": NAT_PURPLE}
# Output names of Model B and its groups. The group "rate" is the urban
# population share, a level, so the deposited tables call it that.
MODEL_B = "B_urban_pop_share"
B_NAMES = {"rate": "urban_pop_share", "income": "income", "climate": "climate"}


# ── Model ────────────────────────────────────────────────────────────
def _design(pb: pd.DataFrame):
    clim = pb["climate_zone"].replace({"E_Polar": "D_Cold"})
    inc = pd.get_dummies(pd.Categorical(pb["income_group"], INCOME_ORDER),
                         prefix="inc", dtype=float).drop(
                             columns=["inc_Low_income"])
    cl = pd.get_dummies(pd.Categorical(clim, CLIMATE_ORDER),
                        prefix="kg", dtype=float).drop(
                            columns=["kg_A_Tropical"])
    bz = ((pb["obs_baseline"] - pb["obs_baseline"].mean())
          / pb["obs_baseline"].std()).rename("baseline_z")
    X = pd.concat([bz.reset_index(drop=True),
                   inc.reset_index(drop=True),
                   cl.reset_index(drop=True)], axis=1).astype(float)
    return sm.add_constant(X), list(inc.columns), list(cl.columns)


def _firth(Xv: np.ndarray, y: np.ndarray, maxit: int = 200,
           tol: float = 1e-8):
    """Firth (Jeffreys-penalised) logistic regression via Firth-IRLS
    (Heinze-Schemper penalised-score iteration); firthlogist and logistf
    are not dependencies of this repository.
    """
    n, p = Xv.shape
    b = np.zeros(p)
    for _ in range(maxit):
        eta = Xv @ b
        pr = 1.0 / (1.0 + np.exp(-eta))
        w = pr * (1.0 - pr)
        WX = Xv * w[:, None]
        XtWX = Xv.T @ WX
        inv = np.linalg.pinv(XtWX)
        hat = (WX @ inv * Xv).sum(1)
        U = Xv.T @ (y - pr + hat * (0.5 - pr))
        step = inv @ U
        b = b + step
        if np.max(np.abs(step)) < tol:
            break
    eta = Xv @ b
    w = (1.0 / (1.0 + np.exp(-eta)))
    w = w * (1.0 - w)
    cov = np.linalg.pinv(Xv.T @ (Xv * w[:, None]))
    se = np.sqrt(np.diag(cov))
    pval = 2.0 * (1.0 - norm.cdf(np.abs(b / se)))
    return b, se, pval


def fit_country_model(pb: pd.DataFrame) -> dict:
    Xc, inc_cols, kg_cols = _design(pb)
    un = pb["u_norm"].values.astype(float)
    y = (un < SEVERE_THR).astype(float)

    ols = sm.OLS(un, Xc).fit(cov_type="HC3")
    ci = ols.conf_int()

    groups = {"baseline": ["baseline_z"], "income": inc_cols,
              "climate": kg_cols}

    def r2(sub):
        cols = ["const"] + [c for g in sub for c in groups[g]]
        return sm.OLS(un, Xc[cols]).fit().rsquared if len(cols) > 1 else 0.0

    gnames = list(groups)
    full_r2 = r2(gnames)
    shap = {g: 0.0 for g in gnames}
    for g in gnames:
        rest = [x for x in gnames if x != g]
        for k in range(len(rest) + 1):
            for S in itertools.combinations(rest, k):
                S = list(S)
                w = (math.factorial(len(S))
                     * math.factorial(len(gnames) - len(S) - 1)
                     / math.factorial(len(gnames)))
                shap[g] += w * (r2(S + [g]) - r2(S))

    fb, fse, fp = _firth(Xc.values, y)
    firth = pd.DataFrame({"coef": fb, "OR": np.exp(fb), "p": fp},
                         index=Xc.columns)

    return {
        "n": len(pb),
        "ols": ols,
        "ci": ci,
        "inc_cols": inc_cols,
        "kg_cols": kg_cols,
        "shap": shap,
        "full_r2": full_r2,
        "firth": firth,
        "severe_prev": float(y.mean()),
    }


# ── Deposited driver decomposition: Model A vs Model B ───────────────
# Model A (panel b, Methods): u_norm ~ income + climate + baseline urban land
#   fraction (baseline_z).
# Model B: the baseline term is replaced by the 2024 urban population share
#   (urban_pct_2024).
# Shapley shares of both models and the separability statistics (max VIF,
# GVIF, Cramér's V of income x climate) go to ed05_driver_decomposition.csv,
# so the Results and Methods numbers can be reproduced from this script.
def _shapley(y: np.ndarray, Xc: pd.DataFrame, groups: dict) -> tuple[dict, float]:
    gnames = list(groups)

    def r2(sub):
        cols = ["const"] + [c for g in sub for c in groups[g]]
        return sm.OLS(y, Xc[cols]).fit().rsquared if len(cols) > 1 else 0.0

    full = r2(gnames)
    shap = {g: 0.0 for g in gnames}
    for g in gnames:
        rest = [x for x in gnames if x != g]
        for k in range(len(rest) + 1):
            for S in itertools.combinations(rest, k):
                S = list(S)
                w = (math.factorial(len(S))
                     * math.factorial(len(gnames) - len(S) - 1)
                     / math.factorial(len(gnames)))
                shap[g] += w * (r2(S + [g]) - r2(S))
    return shap, full


def _design_rate(pb: pd.DataFrame):
    """Model B design: urban-population share (z) + income + climate."""
    clim = pb["climate_zone"].replace({"E_Polar": "D_Cold"})
    inc = pd.get_dummies(pd.Categorical(pb["income_group"], INCOME_ORDER),
                         prefix="inc", dtype=float).drop(
                             columns=["inc_Low_income"])
    cl = pd.get_dummies(pd.Categorical(clim, CLIMATE_ORDER),
                        prefix="kg", dtype=float).drop(
                            columns=["kg_A_Tropical"])
    rz = ((pb[RATE_COL] - pb[RATE_COL].mean())
          / pb[RATE_COL].std()).rename("rate_z")
    X = pd.concat([rz.reset_index(drop=True),
                   inc.reset_index(drop=True),
                   cl.reset_index(drop=True)], axis=1).astype(float)
    return sm.add_constant(X), list(inc.columns), list(cl.columns)


def _gvif(Xv: pd.DataFrame, cols: list) -> tuple[float, float]:
    """Generalized VIF (Fox & Monette 1992) for a block of columns + the
    scale-comparable GVIF^(1/(2*df)). The correct collinearity measure for a
    multi-level categorical (income, climate), where per-dummy VIFs are
    reference-coding-dependent."""
    R = np.corrcoef(Xv.values, rowvar=False)
    idx = {c: i for i, c in enumerate(Xv.columns)}
    bi = [idx[c] for c in cols]
    oi = [idx[c] for c in Xv.columns if c not in cols]
    g = (np.linalg.det(R[np.ix_(bi, bi)]) * np.linalg.det(R[np.ix_(oi, oi)])
         / np.linalg.det(R))
    return float(g), float(g ** (1.0 / (2 * len(cols))))


def _vifs(X: pd.DataFrame) -> pd.Series:
    """Per-predictor variance-inflation factors of a design that carries the
    intercept column 'const'. statsmodels' variance_inflation_factor regresses
    column i on the other columns it is given, so the intercept must be among
    them: without it the auxiliary R² is uncentred and the result is not the
    standard VIF. One value per
    non-constant column; equals the diagonal of the inverse correlation matrix."""
    if "const" not in X.columns:
        raise ValueError("_vifs needs the intercept column 'const' in the design")
    vals = X.to_numpy(dtype=float)
    return pd.Series({c: float(variance_inflation_factor(vals, i))
                      for i, c in enumerate(X.columns) if c != "const"})


def _partial_spearman(y, x, controls: pd.DataFrame) -> tuple[float, float]:
    """Partial Spearman correlation of y and x given the controls, and its P.

    Rank-based, as ppcor / pingouin partial_corr(method='spearman'): every
    variable is replaced by its ranks, the ranks of y and of x are each
    regressed on the ranks of the controls (with intercept), and the two
    residual series are Pearson-correlated. P: two-sided t test with
    n - 2 - k df (k controls)."""
    ranks = np.column_stack([rankdata(controls[c]) for c in controls.columns])
    Z = sm.add_constant(ranks, has_constant="add")
    ey = sm.OLS(rankdata(y), Z).fit().resid
    ex = sm.OLS(rankdata(x), Z).fit().resid
    rho = float(np.corrcoef(ey, ex)[0, 1])
    df = len(ey) - 2 - ranks.shape[1]
    t_stat = rho * math.sqrt(df / max(1.0 - rho * rho, np.finfo(float).tiny))
    return rho, float(2.0 * t_dist.sf(abs(t_stat), df))


def deposit_decomposition(pb: pd.DataFrame, R: dict, out_path: Path) -> dict:
    """Compute the Model-B (urban-population share) Shapley + separability stats
    and deposit both decompositions to a CSV (reproducibility)."""
    un = pb["u_norm"].values.astype(float)
    Xc, inc_cols, kg_cols = _design_rate(pb)
    shapB, fullB = _shapley(un, Xc, {"rate": ["rate_z"], "income": inc_cols,
                                     "climate": kg_cols})
    Xv = Xc.drop(columns=["const"])
    vif_max = float(_vifs(Xc).max())      # with the intercept
    clim = pb["climate_zone"].replace({"E_Polar": "D_Cold"})
    ct = pd.crosstab(pb["income_group"], clim)
    chi2 = chi2_contingency(ct)[0]
    nn = ct.values.sum()
    cramers_v = (chi2 / (nn * (min(*ct.shape) - 1))) ** 0.5
    gvif_inc = _gvif(Xv, inc_cols)
    gvif_clim = _gvif(Xv, kg_cols)

    # Conditional-independence evidence: the income-block joint F test and
    # the High-income coefficient in the income + climate model, Model A and
    # Model B; the asymmetry (the urban population share keeps its effect
    # given income and climate, income does not keep its effect given the
    # share); and corr(share, income). The Shapley share alone is not used
    # because it renormalises as R² grows.
    base_z = ((pb["obs_baseline"] - pb["obs_baseline"].mean())
              / pb["obs_baseline"].std()).rename("baseline_z").reset_index(drop=True)

    def _inc_block(design):
        f = sm.OLS(un, design).fit(cov_type="HC3")
        fp = float(f.f_test(",".join(f"{c}=0" for c in inc_cols)).pvalue)
        hb = float(f.params.get("inc_High_income", np.nan))
        return fp, hb, f

    X_m0 = sm.add_constant(pd.concat([Xc[inc_cols], Xc[kg_cols]], axis=1))
    X_mA = sm.add_constant(pd.concat([base_z, Xc[inc_cols], Xc[kg_cols]], axis=1))
    p_m0, hb_m0, _ = _inc_block(X_m0)
    p_mA, hb_mA, _ = _inc_block(X_mA)
    p_mB, hb_mB, fB = _inc_block(Xc)
    rate_beta = float(fB.params["rate_z"]); rate_p = float(fB.pvalues["rate_z"])
    inc_codes = pd.Categorical(pb["income_group"], INCOME_ORDER).codes
    corr_rate_inc = float(np.corrcoef(pb[RATE_COL].values, inc_codes)[0, 1])

    fa = R["full_r2"]
    rows = [("A_builtup_level", g, round(100 * R["shap"][g] / fa, 1))
            for g in ("income", "climate", "baseline")]
    rows.append(("A_builtup_level", "R2", round(fa, 4)))
    # absolute Shapley contributions (denominator-free; share is renormalised)
    rows += [("A_builtup_level", f"{g}_abs", round(R["shap"][g], 4))
             for g in ("income", "climate", "baseline")]
    rows += [(MODEL_B, B_NAMES[g], round(100 * shapB[g] / fullB, 1))
             for g in ("rate", "income", "climate")]
    rows.append((MODEL_B, "R2", round(fullB, 4)))
    rows += [(MODEL_B, f"{B_NAMES[g]}_abs", round(shapB[g], 4))
             for g in ("rate", "income", "climate")]
    # nested income-block joint-F ladder + High-income beta trajectory
    rows.append(("conditional_independence", "income_block_p_inc_clim",
                 round(p_m0, 4)))
    rows.append(("conditional_independence", "income_block_p_plus_level",
                 round(p_mA, 4)))
    rows.append(("conditional_independence", "income_block_p_plus_share",
                 round(p_mB, 4)))
    rows.append(("conditional_independence", "highinc_beta_inc_clim",
                 round(hb_m0, 3)))
    rows.append(("conditional_independence", "highinc_beta_plus_level",
                 round(hb_mA, 3)))
    rows.append(("conditional_independence", "highinc_beta_plus_share",
                 round(hb_mB, 3)))
    # asymmetry: urban population share coefficient given income + climate
    rows.append(("conditional_independence", "share_beta_given_inc_clim",
                 round(rate_beta, 3)))
    rows.append(("conditional_independence", "share_p_given_inc_clim", rate_p))
    rows.append(("separability", "VIF_max", round(vif_max, 2)))
    rows.append(("separability", "CramersV_income_climate",
                 round(cramers_v, 3)))
    rows.append(("separability", "GVIF_income_sqrt2df", round(gvif_inc[1], 2)))
    rows.append(("separability", "GVIF_climate_sqrt2df",
                 round(gvif_clim[1], 2)))
    rows.append(("separability", "corr_share_income_ordinal",
                 round(corr_rate_inc, 3)))
    pd.DataFrame(rows, columns=["model", "quantity", "value"]).to_csv(
        out_path, index=False)
    return {"shapB": shapB, "fullB": fullB, "vif_max": vif_max,
            "cramers_v": cramers_v, "gvif_inc": gvif_inc[1],
            "gvif_clim": gvif_clim[1], "out": out_path,
            "p_m0": p_m0, "p_mA": p_mA, "p_mB": p_mB,
            "hb_m0": hb_m0, "hb_mA": hb_mA, "hb_mB": hb_mB,
            "rate_beta": rate_beta, "rate_p": rate_p,
            "corr_rate_inc": corr_rate_inc}


# ── Built-form robustness control (a confound check, not a mechanism) ──
# Tests whether the tropical concentration of under-capture is a built-form
# artifact: whether tropical countries differ in WSF3D built-up volume
# density (Mann-Whitney), how much it adds to the model R² (HC3 Wald F
# test of its coefficient), its association with u_norm given baseline and urbanization stage
# (rank-based partial Spearman, see _partial_spearman), and whether the
# arid-tropical contrast survives controlling for it. The numbers are
# deposited whatever their direction.
# The zonal step (03_building_volume.py) fills a null WB_A3 from ISO_A3, so
# Haiti and Iraq have rows and the control runs on all 177 countries.


def _load_builtform(pb: pd.DataFrame) -> pd.DataFrame:
    """Merge the WSF3D country built-form columns (WSF3D_COLUMNS) onto pb.

    Codes are remapped to WB codes BEFORE the merge, or the trajectory
    codes (ADO/DRC/ROM/TMP/WBG) would silently drop. Stops on the long
    layout, on duplicate codes, and on a country of pb without built-form
    values (none may drop silently).
    """
    w = pd.read_csv(WSF3D_ZONAL)
    missing_cols = [c for c in ["wb_a3", *WSF3D_COLUMNS] if c not in w.columns]
    if missing_cols:
        raise ValueError(
            f"{WSF3D_ZONAL} has no {missing_cols} columns: it is not the wide WSF3D "
            "zonal table (m³ per m², fraction 0-1, height in m). "
            "Rerun the WSF3D zonal step (03_building_volume.py).")
    bf = w[["wb_a3", *WSF3D_COLUMNS]].assign(wb_a3=cfg.remap_wb_a3(w["wb_a3"]))
    dup = sorted(bf.loc[bf["wb_a3"].duplicated(), "wb_a3"])
    if dup:
        raise ValueError(f"{WSF3D_ZONAL}: duplicate country codes {dup}")
    out = pb.merge(bf, on="wb_a3", how="left")
    lacking = sorted(out.loc[out[WSF3D_BV].isna(), "wb_a3"])
    if lacking:
        raise ValueError(f"no WSF3D built-form values for {lacking} in {WSF3D_ZONAL}")
    return out


def deposit_builtform_robustness(pb: pd.DataFrame, out_path: Path) -> dict:
    """Built-form confound control (ST19).

    Deposits the Mann-Whitney tests of tropical vs other built-up volume
    density and building height, the incremental R² with the HC3 Wald F
    test of the added coefficient, the partial Spearman correlation of built-form and u_norm given
    baseline and stage, and the arid-tropical coefficient with built-form in
    the model, so Supplementary Table 19 and the Methods are reproducible
    from this script. Volume-density medians in m³ per m² of
    settlement-pixel ground area (3 dp).
    """
    d = (_load_builtform(pb)
         .dropna(subset=["u_norm", "obs_baseline", "urban_pct_2024",
                         "income_group", "climate_zone", WSF3D_BV]))
    d = d[d[WSF3D_BV] > 0].reset_index(drop=True)
    n = len(d)
    clim = d["climate_zone"].replace({"E_Polar": "D_Cold"})
    trop = (clim == "A_Tropical").values
    un = d["u_norm"].values.astype(float)

    def _z(s: pd.Series) -> pd.Series:
        return (s - s.mean()) / s.std()

    form = _z(np.log(d[WSF3D_BV])).rename("form_z")
    rate = _z(d["urban_pct_2024"]).rename("rate_z")
    base = _z(d["obs_baseline"]).rename("base_z")
    inc = pd.get_dummies(pd.Categorical(d["income_group"], INCOME_ORDER),
                         prefix="inc", dtype=float).drop(
                             columns=["inc_Low_income"])
    cl = pd.get_dummies(pd.Categorical(clim, CLIMATE_ORDER),
                        prefix="kg", dtype=float).drop(
                            columns=["kg_A_Tropical"])

    def _ols(cols: list, **fit_kw):
        X = sm.add_constant(pd.concat(cols, axis=1)
                            .reset_index(drop=True).astype(float))
        return sm.OLS(un, X).fit(**fit_kw)

    fit_rate = _ols([rate, inc, cl])
    fit_rate_form = _ols([rate, inc, cl, form])
    r2_rate, r2_rate_form = fit_rate.rsquared, fit_rate_form.rsquared
    # HC3 Wald F test of the added built-form coefficient (F = W/q against
    # F(1, df_resid)), the standard errors the driver models use
    wald = _ols([rate, inc, cl, form], cov_type="HC3").f_test("form_z = 0")
    f_val, f_p = float(np.squeeze(wald.fvalue)), float(wald.pvalue)
    f_df1, f_df2 = int(wald.df_num), int(wald.df_denom)

    # Tropical vs other built-form (Mann-Whitney, rank-based)
    bv_p = mannwhitneyu(d.loc[trop, WSF3D_BV],
                        d.loc[~trop, WSF3D_BV]).pvalue
    bh_p = mannwhitneyu(d.loc[trop, "WSF3D_BH_m"],
                        d.loc[~trop, "WSF3D_BH_m"]).pvalue
    trop_med = float(d.loc[trop, WSF3D_BV].median())
    other_med = float(d.loc[~trop, WSF3D_BV].median())

    # stage redundancy: rank-based partial Spearman(form, u_norm | baseline,
    # rate), df = n - 4
    pr, pp = _partial_spearman(un, form.to_numpy(),
                               pd.concat([base, rate], axis=1))

    # tropical survival: climate coefs controlling built-form + income (HC3)
    Xs = sm.add_constant(pd.concat([form, inc, cl], axis=1)
                         .reset_index(drop=True).astype(float))
    surv = sm.OLS(un, Xs).fit(cov_type="HC3")

    # separability: VIF of built-form in the rate model (with intercept)
    Xv = sm.add_constant(pd.concat([rate, form, inc, cl], axis=1)
                         .reset_index(drop=True).astype(float))
    vif_form = _vifs(Xv)["form_z"]

    rows = [
        ("builtform_robustness", "N", n),
        ("builtform_robustness", "trop_BV_median", round(trop_med, 3)),
        ("builtform_robustness", "other_BV_median", round(other_med, 3)),
        ("builtform_robustness", "apath_BV_MWU_p", round(float(bv_p), 4)),
        ("builtform_robustness", "apath_BH_MWU_p", round(float(bh_p), 4)),
        ("builtform_robustness", "R2_share_inc_clim", round(r2_rate, 4)),
        ("builtform_robustness", "R2_plus_builtform", round(r2_rate_form, 4)),
        ("builtform_robustness", "delta_R2_pp",
         round(100 * (r2_rate_form - r2_rate), 2)),
        ("builtform_robustness", "wald_F_hc3", round(f_val, 3)),
        ("builtform_robustness", "wald_F_hc3_df1", f_df1),
        ("builtform_robustness", "wald_F_hc3_df2", f_df2),
        ("builtform_robustness", "wald_F_hc3_p", round(f_p, 4)),
        ("builtform_robustness", "partial_rho_form_unorm_given_stage",
         round(float(pr), 3)),
        ("builtform_robustness", "partial_p", round(float(pp), 4)),
        ("builtform_robustness", "arid_vs_tropical_beta",
         round(float(surv.params["kg_B_Arid"]), 3)),
        ("builtform_robustness", "arid_vs_tropical_p",
         round(float(surv.pvalues["kg_B_Arid"]), 4)),
        ("builtform_robustness", "VIF_builtform", round(float(vif_form), 2)),
    ]
    pd.DataFrame(rows, columns=["model", "quantity", "value"]).to_csv(
        out_path, index=False)
    return {"n": n, "delta_r2_pp": 100 * (r2_rate_form - r2_rate),
            "wald_F": f_val, "wald_F_p": f_p,
            "partial_rho": float(pr), "partial_p": float(pp),
            "arid_beta": float(surv.params["kg_B_Arid"]),
            "arid_p": float(surv.pvalues["kg_B_Arid"]),
            "bv_p": float(bv_p), "trop_bv_median": trop_med,
            "other_bv_median": other_med, "out": out_path}


def deposit_model_tests(pb: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    """Overall OLS F test of Model A (baseline urban land fraction) and Model B
    (urban population share): the "model fit" F(df1, df2) and P of ST6 and
    Methods (classical F; the panel (a) intervals use HC3 errors)."""
    un = pb["u_norm"].values.astype(float)
    rows = []
    for model, design in (("A_builtup_level", _design),
                          (MODEL_B, _design_rate)):
        fit = sm.OLS(un, design(pb)[0]).fit()
        rows.append({"model": model, "F": fit.fvalue, "df1": fit.df_model,
                     "df2": fit.df_resid, "P": fit.f_pvalue,
                     "R2": fit.rsquared, "n": int(fit.nobs)})
    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    return out


# ── Panels ───────────────────────────────────────────────────────────
def _pretty(f: str) -> str:
    if f == "baseline_z":
        return "Baseline urban (z)"
    if f.startswith("inc_"):
        nm = {"LowerMiddle": "Lower-mid", "UpperMiddle": "Upper-mid",
              "High": "High"}.get(f.replace("inc_", "").replace("_income", ""),
                                   f)
        return f"Income: {nm}"
    if f.startswith("kg_"):
        return "Climate: " + f.replace("kg_", "").split("_", 1)[1]
    return f


def _grp(f: str) -> str:
    return ("baseline" if f == "baseline_z"
            else "income" if f.startswith("inc_") else "climate")


def _panel_a_effects(ax, R) -> None:
    """OLS effect on u_norm per predictor vs reference, 95% CI."""
    nature_axes(ax)
    ols, ci = R["ols"], R["ci"]
    feats = [f for f in ols.params.index if f != "const"]
    order = (["baseline_z"]
             + [c for c in R["inc_cols"]] + [c for c in R["kg_cols"]])
    feats = [f for f in order if f in feats]
    y_pos = np.arange(len(feats))[::-1]
    for i, f in enumerate(feats):
        y = y_pos[i]
        b = ols.params[f]
        lo, hi = ci.loc[f, 0], ci.loc[f, 1]
        c = GROUP_COLOR[_grp(f)]
        ax.plot([lo, hi], [y, y], color=c, lw=0.9,
                solid_capstyle="round", zorder=2)
        ax.plot(b, y, "o", color=c, ms=4.5, zorder=3)
        off = 0.012 if b >= 0 else -0.012
        ha = "left" if b >= 0 else "right"
        ax.text(hi + 0.008 if b >= 0 else lo - 0.008, y,
                f"{b:+.2f}", fontsize=5, color=NAT_BLACK,
                ha=ha, va="center")
    ax.axvline(0, color="#444444", lw=0.4, zorder=0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([_pretty(f) for f in feats], fontsize=5)
    ax.set_xlabel("Change in projected-to-observed ratio", fontsize=6)
    ax.tick_params(axis="x", labelsize=5)
    ax.margins(x=0.22)


def _panel_b_shapley(ax, R, dep) -> None:
    """Shapley shares of R² for Model A (baseline urban land fraction) and
    Model B (urban population share), on one axis."""
    nature_axes(ax)
    labels = {"baseline": "Baseline urban", "income": "Income",
              "climate": "Climate", "rate": "Urban pop. share"}

    shA = {g: 100 * v / R["full_r2"] for g, v in R["shap"].items()}
    shB = {g: 100 * v / dep["fullB"] for g, v in dep["shapB"].items()}
    rowsA = sorted(shA.items(), key=lambda kv: kv[1])          # asc → top=max
    rowsB = sorted(shB.items(), key=lambda kv: kv[1])

    yB = [0.0, 0.9, 1.8]            # bottom cluster: Model B
    yA = [3.4, 4.3, 5.2]            # top cluster: Model A
    for (g, pct), y in list(zip(rowsB, yB)) + list(zip(rowsA, yA)):
        ax.barh(y, pct, color=GROUP_COLOR[g], height=0.58,
                linewidth=0, zorder=2)
        ax.text(pct + 1.5, y, f"{pct:.0f} %", fontsize=5,
                va="center", ha="left", color=NAT_BLACK)
    ax.set_yticks(yB + yA)
    ax.set_yticklabels([labels[g] for g, _ in rowsB]
                       + [labels[g] for g, _ in rowsA], fontsize=5)
    ax.text(0, 6.05, f"Model A — baseline level   "
            f"(R² = {R['full_r2']:.2f})", fontsize=5, color=NAT_BLACK,
            ha="left", va="bottom")
    ax.text(0, 2.55, f"Model B — urban pop. share   "
            f"(R² = {dep['fullB']:.2f})", fontsize=5, color=NAT_BLACK,
            ha="left", va="bottom")
    ax.set_ylim(-0.55, 6.75)
    ax.set_xlim(0, 92)
    ax.set_xlabel("Share of model R²  (Shapley, %)", fontsize=6)
    ax.tick_params(axis="x", labelsize=5)


def _panel_c_prevalence(ax, pb, fig) -> None:
    """Severe (u_norm<0.50) rate per income × climate, country-level."""
    nature_axes(ax)
    clim = pb["climate_zone"].replace({"E_Polar": "D_Cold"})
    d = pb.assign(_clim=clim, _sev=(pb["u_norm"] < SEVERE_THR).astype(int))
    rate = (d.pivot_table("_sev", "income_group", "_clim", "mean")
            .reindex(INCOME_ORDER).reindex(CLIMATE_ORDER, axis=1))
    n = (d.pivot_table("_sev", "income_group", "_clim", "size")
         .reindex(INCOME_ORDER).reindex(CLIMATE_ORDER, axis=1))
    arr = rate.values * 100.0
    im = ax.imshow(arr, cmap=get_batlow(), vmin=0, vmax=65,
                   aspect="auto")
    ax.set_xticks(range(len(CLIMATE_ORDER)))
    ax.set_xticklabels(CLIMATE_LABEL, fontsize=5, rotation=30, ha="right")
    ax.set_yticks(range(len(INCOME_ORDER)))
    ax.set_yticklabels(INCOME_LABEL, fontsize=5)
    ax.tick_params(length=0)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = arr[i, j]
            nij = n.values[i, j]
            if np.isnan(v):
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1,
                             facecolor="#e8e8e8", edgecolor="none",
                             zorder=1))
                continue
            t = np.clip(v / 65.0, 0, 1)
            low = (not np.isnan(nij)) and nij < 5
            if low:                                  # mask low-n
                hatch_ec = "white" if t < 0.5 else "#222222"
                ax.add_patch(plt.Rectangle(
                    (j - .5, i - .5), 1, 1, fill=False,
                    hatch="////", edgecolor=hatch_ec, lw=0.3, zorder=4))
            # batlow's mid-band (t≈0.45–0.55) is its low-contrast zone;
            # switch white→black at 0.42 so both text bands clear 4.5:1
            # across the full ramp.
            tc = "white" if t < 0.42 else "black"
            # In a hatched cell the number sits on a box of the cell's own
            # colour: the hatch stays visible around it but does not run
            # through the digits.
            box = (dict(boxstyle="square,pad=0.2", facecolor=im.cmap(im.norm(v)),
                        edgecolor="none") if low else None)
            ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                    fontsize=5, color=tc, zorder=5, bbox=box)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("Severe under-capture rate\n(% of countries)",
                 fontsize=5)
    cb.ax.tick_params(labelsize=5, width=0.3)
    cb.outline.set_linewidth(0.3)


# ── Main ─────────────────────────────────────────────────────────────
def main() -> None:
    apply_nature_style()
    print("=" * 70)
    print("ED 5 --- country-level projection under-capture drivers (OLS + Shapley "
          "+ Firth)")
    print("=" * 70, flush=True)

    if not COUNTRY_TABLE_CSV.is_file():
        raise FileNotFoundError(COUNTRY_TABLE_CSV)
    m = pd.read_csv(COUNTRY_TABLE_CSV)
    pb = (m[m["in_main_set"].astype(str) == "True"]
          .dropna(subset=["u_norm", "obs_baseline",
                          "income_group", "climate_zone"])
          .reset_index(drop=True))
    R = fit_country_model(pb)

    print(f"  N = {R['n']}  | OLS R² = {R['ols'].rsquared:.4f} "
          f"(adj {R['ols'].rsquared_adj:.4f})")
    print(f"  Shapley: " + " / ".join(
        f"{g} {100*v/R['full_r2']:.1f}%" for g, v in R["shap"].items()))
    print(f"  severe (u_norm<{SEVERE_THR}) prevalence "
          f"{R['severe_prev']*100:.1f}%")
    fh = R["firth"]
    print("  Firth OR  income:High = "
          f"{fh.loc['inc_High_income','OR']:.3f} "
          f"(p={fh.loc['inc_High_income','p']:.3f}); "
          f"baseline_z = {fh.loc['baseline_z','OR']:.3f} "
          f"(p={fh.loc['baseline_z','p']:.3f})")

    dep = deposit_decomposition(
        pb, R, Path(cfg.FIGURE_DATA_DIR) / "ed05_driver_decomposition.csv")
    print("  Model B (urban-population share) R² = "
          f"{dep['fullB']:.4f}  Shapley: "
          + " / ".join(f"{g} {100*v/dep['fullB']:.1f}%"
                       for g, v in dep["shapB"].items()))
    print(f"  separability: VIF_max = {dep['vif_max']:.2f}  "
          f"Cramer's V(income x climate) = {dep['cramers_v']:.3f}  "
          f"corr(rate,income) = {dep['corr_rate_inc']:.3f}")
    print(f"  marker test: income-block joint p {dep['p_m0']:.4f} (inc+clim) -> "
          f"{dep['p_mA']:.4f} (+level) -> {dep['p_mB']:.4f} (+share); "
          f"High-income beta {dep['hb_m0']:+.3f} -> {dep['hb_mB']:+.3f}")
    print(f"  asymmetry: share given inc+clim beta={dep['rate_beta']:+.3f} "
          f"p={dep['rate_p']:.1e}; income given share+clim p={dep['p_mB']:.2f}")
    print(f"  [deposited] {dep['out']}")

    tests = deposit_model_tests(pb, Path(cfg.FIGURE_DATA_DIR) / "ed05_model_tests.csv")
    for r in tests.itertuples(index=False):
        print(f"  model fit {r.model}: R² = {r.R2:.4f}, "
              f"F({r.df1:.0f},{r.df2:.0f}) = {r.F:.2f}, P = {r.P:.2e}")
    print(f"  [deposited] {Path(cfg.FIGURE_DATA_DIR) / 'ed05_model_tests.csv'}")

    bfr = deposit_builtform_robustness(
        pb, Path(cfg.FIGURE_DATA_DIR) / "ed05_builtform_control.csv")
    print(f"  built-form control (N={bfr['n']}): BV density median "
          f"tropical {bfr['trop_bv_median']:.3f} vs other "
          f"{bfr['other_bv_median']:.3f} m3/m2, MWU p={bfr['bv_p']:.4f}; "
          f"ΔR²={bfr['delta_r2_pp']:.2f}pp, HC3 Wald F={bfr['wald_F']:.2f} "
          f"(p={bfr['wald_F_p']:.3f}); partial "
          f"ρ(form,u_norm|stage)={bfr['partial_rho']:+.3f} "
          f"(p={bfr['partial_p']:.3f}); arid vs tropical β="
          f"{bfr['arid_beta']:+.3f} (p={bfr['arid_p']:.3f})")
    print(f"  [deposited] {bfr['out']}")

    # 178 mm canvas so the tight-bbox export stays within the 180 mm ED limit.
    _W = 178.0 / 25.4
    fig = plt.figure(figsize=(_W, _W * 0.25))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 0.78, 1.07],
                          wspace=0.62, left=0.135, right=0.945,
                          top=0.95, bottom=0.155)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    _panel_a_effects(ax_a, R)
    _panel_b_shapley(ax_b, R, dep)
    _panel_c_prevalence(ax_c, pb, fig)

    add_panel_label(ax_a, "a", x=-0.16)
    add_panel_label(ax_b, "b", x=-0.16)
    add_panel_label(ax_c, "c", x=-0.16)
    # No figure legend: group colours are read from the panel a and b
    # labels; the key for panel c (grey = no countries, hatching = fewer
    # than five countries) is in the caption.

    save_fig(fig, "ed05_bias_drivers.jpg",
             is_ed=True)
    print("Done.")


if __name__ == "__main__":
    main()
