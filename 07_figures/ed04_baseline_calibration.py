"""
Extended Data Fig. 4 — Country-level baseline calibration
============================================================

Calibrating the projected baseline to the observed 2020 level lowers the
above-range share and the severe-2050 count, but a set of countries stays
above the calibrated range under all three schemes. Counts, shares and
populations are printed by main() and written to
ed04_baseline_calibration_by_country.csv.

Three calibration schemes are tested on the main analysis set (N = 177):
  1. Global affine: f' = a + b * f (single (a,b) on all 177 countries)
  2. Income-group affine: (a,b) fit separately per WB 2024 income group
  3. Isotonic monotonic: monotonic regression o ~ f on all 177 countries.
     Outside the fit support [f_min, f_max] (the smallest and largest
     forecast_2020) the map is continued with slope 1, a shift:
     iso(f_max) + (f - f_max) above and iso(f_min) + (f - f_min) below,
     which keeps the SSP spread of countries beyond the fit support.

Leave-one-continent-out: the global affine fit is repeated with
each continent left out (Africa = the country table's is_africa set; the other
continents from Natural Earth, CONTINENT_OF) and applied to all countries.
Two counts per refit are printed and written, with every fitted (a, b), to
ed04_calibration_params.csv: countries above the calibrated range among all
countries, and among the held-out continent only (a transfer test: its
countries classified with parameters fitted without them), next to the same
continent's count under the full fit.

Fit matches forecast_2020 to the observed level in 2020: the 2018-2020
baseline mean (centred on 2019) advanced one year along the observed
slope. The calibrated values and obs_2050 (baseline + 31 years) are then
all 2050 values. The script stops unless country_table
carries that 31-year obs_2050.
The map is applied to the projected 2020 baseline and to each of the five
2050 SSP endpoints, so an affine map rescales implied growth as well as
shifting levels. The calibrated capture ratio is the mapped 2020 baseline
plus 30 times the unchanged projected slope, divided by obs_2050. The
above-range and severe-2050 classifications are then re-evaluated.

Two-panel figure (Nature ED, double-column):
  (a) Observation-based 2050 urban land fraction vs the SSP upper bound
      (maximum of SSP1-SSP5), uncalibrated vs global-affine calibrated; a
      country is above range where its point lies below the 1:1 line, and
      calibration lifts the bound.
  (b) Above-range share (bars) for Uncalibrated and the three schemes, the
      2050 population in above-range countries labelled per bar, a dashed
      line at the share above range under all schemes, and an inset with
      the income composition of those countries.

Output: ed04_baseline_calibration.{jpg,pdf}
        ed04_baseline_calibration_by_country.csv  (per-scheme counts, ST18)
        ed04_calibration_params.csv           (fitted a, b; isotonic
                                               support; LOCO rows)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

from urban_land_projections.figstyle._style import (
    apply_nature_style, DOUBLE_COL, DPI, nature_axes, add_panel_label, save_fig,
    NAT_BLUE, NAT_ORANGE, NAT_PURPLE,
)
from urban_land_projections.paths import fig_dir, ensure_dir
from urban_land_projections import pipeline_config as cfg
# Calibration target (observed 2020 level) and obs_2050 horizon guard,
# shared with the ST3, ST4 and ST9 re-fits of these schemes.
from urban_land_projections.pipeline_config import (
    check_obs_2050_horizon, observed_at_forecast_base,
)
from urban_land_projections.calibration import fit_isotonic  # shared with the ST3 and ST4 re-fits

COUNTRY_TABLE_CSV = Path(cfg.OUT_ROOT) / "06_country_table" / "country_table.csv"
OUT_BASENAME = "ed04_baseline_calibration"
OUT_DATA = Path(cfg.FIGURE_DATA_DIR) / "ed04_baseline_calibration_by_country.csv"
OUT_PARAMS = Path(cfg.FIGURE_DATA_DIR) / "ed04_calibration_params.csv"

# Scheme palette (sourced from _style.py)
C_GREY   = "#808080"
C_CAL1   = NAT_BLUE        # global affine
C_CAL2   = NAT_ORANGE      # income-group affine
C_CAL3   = NAT_PURPLE      # isotonic monotonic

# Continent of every non-African main-set country for the leave-one-continent-
# out check: the Natural Earth 1:50m admin-0 CONTINENT field (Kosovo, which
# has no Natural Earth ISO code, is Europe). Africa is the country table's
# is_africa set, the paper's Africa definition; a main-set country in neither
# stops the run (country_continents).
_CONTINENT_MEMBERS = {
    "Asia": ("AFG", "ARE", "ARM", "AZE", "BGD", "BHR", "BRN", "BTN", "CHN",
             "CYP", "GEO", "IDN", "IND", "IRN", "IRQ", "ISR", "JOR", "JPN",
             "KAZ", "KGZ", "KHM", "KOR", "KWT", "LAO", "LBN", "LKA", "MMR",
             "MNG", "MYS", "NPL", "OMN", "PAK", "PHL", "QAT", "SAU", "SGP",
             "SYR", "THA", "TJK", "TKM", "TLS", "TUR", "UZB", "VNM", "YEM"),
    "Europe": ("ALB", "AND", "AUT", "BEL", "BGR", "BIH", "BLR", "CHE", "CZE",
               "DEU", "DNK", "ESP", "EST", "FIN", "FRA", "GBR", "GRC", "HRV",
               "HUN", "IRL", "ISL", "ITA", "LTU", "LUX", "LVA", "MDA", "MKD",
               "MLT", "MNE", "NLD", "NOR", "POL", "PRT", "ROU", "RUS", "SMR",
               "SRB", "SVK", "SVN", "SWE", "UKR", "XKX"),
    "North America": ("ATG", "BHS", "BLZ", "BRB", "CAN", "CRI", "DMA", "DOM",
                      "GRD", "GTM", "HND", "HTI", "JAM", "KNA", "LCA", "MEX",
                      "NIC", "PAN", "SLV", "TTO", "USA", "VCT"),
    "South America": ("ARG", "BOL", "BRA", "CHL", "COL", "ECU", "GUY", "PER",
                      "PRY", "SUR", "URY", "VEN"),
    "Oceania": ("AUS", "NZL", "PNG"),
}
CONTINENT_OF = {code: continent
                for continent, codes in _CONTINENT_MEMBERS.items()
                for code in codes}


def fit_global_affine(f: np.ndarray, o: np.ndarray) -> tuple[float, float]:
    """Fit f' = a + b * f to minimise sum((f' - o)^2). Returns (a, b)."""
    A = np.column_stack([np.ones_like(f), f])
    coef, *_ = np.linalg.lstsq(A, o, rcond=None)
    return float(coef[0]), float(coef[1])


def apply_calibration(f_values: np.ndarray, scheme: str,
                       df_train: pd.DataFrame,
                       params: dict | None = None) -> np.ndarray:
    """Apply a fitted calibration scheme to projected values."""
    if scheme == "global":
        a, b = params["global"]
        return a + b * f_values
    elif scheme == "income":
        out = np.copy(f_values)
        for ig in df_train["income_group"].unique():
            mask = (df_train["income_group"] == ig).values
            a, b = params["income"][ig]
            out[mask] = a + b * f_values[mask]
        return out
    elif scheme == "isotonic":
        return params["isotonic"](f_values)
    else:
        raise ValueError(scheme)


def fit_schemes(b: pd.DataFrame) -> dict:
    """Fit the three calibration schemes: forecast_2020 -> observed 2020 level."""
    check_obs_2050_horizon(b)
    f = b["fcast_baseline"].values
    o = observed_at_forecast_base(b)

    # 1. Global affine
    a_g, b_g = fit_global_affine(f, o)
    print(f"\n  [Scheme 1] Global affine: f' = {a_g:.5f} + {b_g:.4f} * f")

    # 2. Income-group affine
    income_params = {}
    for ig in b["income_group"].unique():
        if pd.isna(ig):
            continue
        mask = (b["income_group"] == ig).values
        a_i, b_i = fit_global_affine(f[mask], o[mask])
        income_params[ig] = (a_i, b_i)
        print(f"  [Scheme 2] Income {ig}: f' = {a_i:.5f} + {b_i:.4f} * f (n={mask.sum()})")

    # 3. Isotonic (shift continuation outside the fit support)
    iso = fit_isotonic(f, o)
    support = (float(f.min()), float(f.max()))
    print(f"  [Scheme 3] Isotonic monotonic fit on all {len(b)} countries; "
          f"support f in [{support[0]:.4g}, {support[1]:.4g}], slope-1 shift outside")

    return {"global": (a_g, b_g), "income": income_params, "isotonic": iso,
            "isotonic_support": support}


def classify_scheme(b: pd.DataFrame, s: str, params: dict) -> dict:
    """Above-range and severe-2050 status of every country under scheme s.

    The baseline AND the SSP endpoints at 2050 are re-mapped by the same
    calibration, so the post-calibration above-range classification is
    internally consistent.
    """
    f = b["fcast_baseline"].values
    if s == "uncalibrated":
        f_cal_base = f.copy()
        ssp_cols_cal = {c: b[c].values.copy() for c in ["SSP1", "SSP2", "SSP3", "SSP4", "SSP5"]}
    else:
        f_cal_base = apply_calibration(f, s, b, params)
        ssp_cols_cal = {}
        for c in ["SSP1", "SSP2", "SSP3", "SSP4", "SSP5"]:
            ssp_cols_cal[c] = apply_calibration(b[c].values, s, b, params)

    # Calibrated 2050 capture numerator: mapped 2020 baseline plus the
    # unchanged projected slope times FCAST_YEARS_TO_TARGET (30). The SSP
    # endpoints above are mapped directly, not rebuilt from this baseline.
    # obs_2050 below is read from country_table (2018-2020 baseline +
    # OBS_YEARS_TO_TARGET years).
    f_cal_2050 = f_cal_base + b["slope_fut"].values * cfg.FCAST_YEARS_TO_TARGET

    ssp_arr = np.column_stack([ssp_cols_cal[c] for c in ["SSP1", "SSP2", "SSP3", "SSP4", "SSP5"]])
    ssp_max_cal = ssp_arr.max(axis=1)
    ssp_min_cal = ssp_arr.min(axis=1)

    obs_2050 = b["obs_2050"].values

    above_cal = obs_2050 > ssp_max_cal

    # Severe-2050: u_norm_2050 < 0.5 (capture < 50%)
    u_norm_2050_cal = np.where(obs_2050 > 0, f_cal_2050 / obs_2050, np.nan)
    severe_cal = u_norm_2050_cal < 0.5

    return {
        "f_cal_base": f_cal_base,
        "f_cal_2050": f_cal_2050,
        "ssp_max_cal": ssp_max_cal,
        "ssp_min_cal": ssp_min_cal,
        "obs_2050": obs_2050,
        "above_cal": above_cal,
        "severe_cal": severe_cal,
        "u_norm_2050_cal": u_norm_2050_cal,
        "n_above": int(above_cal.sum()),
        "n_severe": int(severe_cal.sum()),
        "pop_above": float(b.loc[above_cal, "pop_2050"].sum()),
        "pop_severe": float(b.loc[severe_cal, "pop_2050"].sum()),
    }


def country_continents(b: pd.DataFrame) -> pd.Series:
    """Continent of every country in b: Africa where the country table's
    is_africa is set, otherwise CONTINENT_OF. Stops if a country has neither."""
    african = b["is_africa"].eq(True)
    cont = b["wb_a3"].map(CONTINENT_OF).where(~african, "Africa")
    missing = b.loc[cont.isna(), "wb_a3"].tolist()
    if missing:
        raise ValueError(f"no continent for {missing}; add them to "
                         "_CONTINENT_MEMBERS (Natural Earth CONTINENT)")
    return cont


def leave_one_continent_out(b: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Global affine refitted with each continent left out.

    Each refit uses the countries of the other continents and is applied to
    every country, as the full fit is; the "none" row is the full fit.
    n_above / share / population count all countries. The held-out columns
    count the left-out continent only: its countries above the range under
    the refit (fitted without them; a transfer test) and under the full fit.
    """
    continent = country_continents(b).to_numpy()
    f = b["fcast_baseline"].to_numpy()
    o = observed_at_forecast_base(b)
    above_full = classify_scheme(b, "global", params)["above_cal"]
    rows = []
    for left_out in ["none"] + sorted(set(continent)):
        keep = continent != left_out
        held = ~keep
        a_g, b_g = fit_global_affine(f[keep], o[keep])
        res = classify_scheme(b, "global", {**params, "global": (a_g, b_g)})
        rows.append({"left_out": left_out, "n_fit": int(keep.sum()),
                     "alpha": a_g, "beta": b_g, "n_above": res["n_above"],
                     "share_above_pct": res["n_above"] / len(b) * 100,
                     "pop_above_B": res["pop_above"] / 1e9,
                     "n_heldout": int(held.sum()) if held.any() else np.nan,
                     "n_heldout_above": (int(res["above_cal"][held].sum())
                                         if held.any() else np.nan),
                     "n_heldout_above_full_fit": (int(above_full[held].sum())
                                                  if held.any() else np.nan)})
    return pd.DataFrame(rows)


def calibration_params(b: pd.DataFrame, params: dict,
                       loco: pd.DataFrame) -> pd.DataFrame:
    """Fitted parameters of every scheme plus the LOCO rows (ST18 source).

    alpha / beta: f' = alpha + beta * f. Isotonic has none; its fit support
    (support_min, support_max) bounds the slope-1 shift continuation.
    """
    rows = [{"scheme": "global", "group": "all", **r}
            for r in loco.to_dict("records")]
    for group, (a_i, b_i) in sorted(params["income"].items()):
        rows.append({"scheme": "income", "group": group, "left_out": "none",
                     "n_fit": int((b["income_group"] == group).sum()),
                     "alpha": a_i, "beta": b_i})
    rows.append({"scheme": "isotonic", "group": "all", "left_out": "none",
                 "n_fit": len(b), "support_min": params["isotonic_support"][0],
                 "support_max": params["isotonic_support"][1]})
    counts = ["n_heldout", "n_heldout_above", "n_heldout_above_full_fit"]
    cols = ["scheme", "group", "left_out", "n_fit", "alpha", "beta",
            "support_min", "support_max", "n_above", "share_above_pct",
            "pop_above_B", *counts]
    return (pd.DataFrame(rows).reindex(columns=cols)
            .astype({c: "Int64" for c in ["n_fit", "n_above", *counts]}))


def main():
    apply_nature_style()
    print("=" * 70)
    print("ED 4 — Country-level calibration (main set N=177)")
    print("=" * 70, flush=True)

    df = pd.read_csv(COUNTRY_TABLE_CSV)
    b = df[df["in_main_set"]].copy().reset_index(drop=True)
    n_total = len(b)
    print(f"  Main-set countries: {n_total}")

    params = fit_schemes(b)

    schemes = ["uncalibrated", "global", "income", "isotonic"]
    scheme_labels = {
        "uncalibrated": "Uncalibrated",
        "global": "Global affine",
        "income": "Income-group affine",
        "isotonic": "Isotonic monotonic",
    }

    # Apply each scheme: calibrate baseline AND the SSP at 2050 by the same map.
    results = {}
    for s in schemes:
        results[s] = classify_scheme(b, s, params)
        print(f"  [{s:12s}] above range: {results[s]['n_above']}/{n_total} "
              f"({results[s]['n_above']/n_total*100:.1f}%); "
              f"pop_2050 = {results[s]['pop_above']/1e9:.2f} B; "
              f"severe-2050: {results[s]['n_severe']}/{n_total}")

    # Per scheme: countries that stay in, leave or join the above-range and
    # severe classes.
    above_un = results["uncalibrated"]["above_cal"]
    severe_un = results["uncalibrated"]["severe_cal"]
    print(f"\n  Country flow analysis (vs uncalibrated):")
    for s in ["global", "income", "isotonic"]:
        above_now = results[s]["above_cal"]
        severe_now = results[s]["severe_cal"]
        stay_above = int((above_un & above_now).sum())
        flip_above = int((above_un & ~above_now).sum())
        new_above = int((~above_un & above_now).sum())
        stay_severe = int((severe_un & severe_now).sum())
        flip_severe = int((severe_un & ~severe_now).sum())
        new_severe = int((~severe_un & severe_now).sum())
        results[s]["stay_above"] = stay_above
        results[s]["flip_above"] = flip_above
        results[s]["new_above"] = new_above
        results[s]["stay_severe"] = stay_severe
        results[s]["flip_severe"] = flip_severe
        results[s]["new_severe"] = new_severe
        print(f"    [{s:12s}] above range: stay {stay_above}, flip-out {flip_above}, new {new_above}; "
              f"severe: stay {stay_severe}, flip-out {flip_severe}, new {new_severe}")

    # Persistent set: above range uncalibrated and under all three schemes
    # (stricter than any single-scheme residual).
    irr_mask = (results["uncalibrated"]["above_cal"]
                & results["global"]["above_cal"]
                & results["income"]["above_cal"]
                & results["isotonic"]["above_cal"])
    n_irr = int(irr_mask.sum())
    irr_pop = float(b.loc[irr_mask, "pop_2050"].sum())
    INCOME_ORDER = ["Low_income", "LowerMiddle_income",
                    "UpperMiddle_income", "High_income"]
    irr_by_income = (b.loc[irr_mask, "income_group"]
                     .value_counts().reindex(INCOME_ORDER).fillna(0).astype(int))
    print(f"\n  Persistent set (above range under all 3 schemes): n={n_irr}, "
          f"pop_2050={irr_pop/1e9:.2f} B, by income={irr_by_income.to_dict()}")

    # Leave-one-continent-out refits of the global affine scheme
    loco = leave_one_continent_out(b, params)
    print("\n  Leave-one-continent-out (global affine, applied to all "
          f"{n_total} countries; held out = the left-out continent only):")
    for r in loco.itertuples(index=False):
        held = ("" if r.left_out == "none" else
                f"; held out {r.n_heldout_above:.0f}/{r.n_heldout:.0f} above "
                f"(full fit {r.n_heldout_above_full_fit:.0f})")
        print(f"    left out {r.left_out:14s} n_fit={r.n_fit:3d}  "
              f"f' = {r.alpha:.5f} + {r.beta:.4f} * f  above {r.n_above}/{n_total} "
              f"({r.share_above_pct:.1f}%), pop_2050 = {r.pop_above_B:.2f} B{held}")
    refits = loco[loco["left_out"] != "none"]
    print(f"    range over refits: {refits['n_above'].min()}-{refits['n_above'].max()} "
          f"countries ({refits['share_above_pct'].min():.1f}-"
          f"{refits['share_above_pct'].max():.1f}%)")
    print(f"    held-out countries above, pooled over the refits: "
          f"{refits['n_heldout_above'].sum():.0f}/{refits['n_heldout'].sum():.0f} "
          f"({refits['n_heldout_above'].sum() / refits['n_heldout'].sum() * 100:.1f}%); "
          f"full fit {refits['n_heldout_above_full_fit'].sum():.0f}")

    # ───────────────────────────── Figure ──────────────────────────────
    # Width 0.95 x DOUBLE_COL (about 174 mm), within the 180 mm Extended
    # Data limit; all text is at least 5 pt.
    FIG_W = DOUBLE_COL * 0.95
    fig = plt.figure(figsize=(FIG_W, DOUBLE_COL * 0.42))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.30, 0.78],
                            wspace=0.24, left=0.07, right=0.91,
                            top=0.87, bottom=0.20)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel a: obs_2050 (x) vs the SSP upper bound (y); below the 1:1 line =
    # above range.
    nature_axes(ax_a)
    o2050   = b["obs_2050"].values
    ceil_un = results["uncalibrated"]["ssp_max_cal"]
    ceil_g  = results["global"]["ssp_max_cal"]
    # Zoom to where 95 % of the mass lives (urban land fractions are small);
    # a few countries with high fractions sit off-scale (named in the caption).
    hi = max(float(np.nanpercentile(np.r_[o2050, ceil_un, ceil_g], 95)), 0.30)
    ax_a.plot([0, hi], [0, hi], color="#555555", lw=0.7, ls="--",
              zorder=4, label="1:1 (obs = SSP upper bound)")
    # One segment per country from the uncalibrated to the calibrated bound.
    for xo, yu, yg in zip(o2050, ceil_un, ceil_g):
        if xo <= hi:
            ax_a.plot([xo, xo], [yu, yg], color="#bbbbbb", lw=0.3,
                      zorder=1)
    ax_a.scatter(o2050, ceil_un, s=7, color=C_GREY, alpha=0.55,
                 edgecolor="white", linewidth=0.2, zorder=2,
                 label="Uncalibrated SSP upper bound")
    ax_a.scatter(o2050, ceil_g, s=7, color=C_CAL1, alpha=0.65,
                 edgecolor="white", linewidth=0.2, zorder=3,
                 label="Global-affine calibrated")
    ax_a.text(0.04, 0.98, "within / below SSP range",
              transform=ax_a.transAxes, ha="left", va="top",
              fontsize=5, color="#444444")
    ax_a.text(0.95, 0.06, "above SSP range",
              transform=ax_a.transAxes, ha="right", va="bottom",
              fontsize=5, color="#444444")
    ax_a.set_xlabel("Extrapolated observed urban land fraction, 2050", fontsize=6)
    ax_a.set_ylabel("SSP upper bound, 2050", fontsize=6)
    ax_a.set_xlim(0, hi); ax_a.set_ylim(0, hi)
    ax_a.tick_params(labelsize=5)
    ax_a.legend(loc="upper left", fontsize=5, frameon=False,
                handlelength=1.3, labelspacing=0.3,
                bbox_to_anchor=(0.0, 0.80))
    add_panel_label(ax_a, "a", x=-0.10, y=1.10)

    # Panel b: above-range share by scheme, 2050 population labelled per bar.
    nature_axes(ax_b)
    cal_labels = ["Uncalibrated", "Global affine",
                  "Income-group affine", "Isotonic monotonic"]
    cal_keys = ["uncalibrated", "global", "income", "isotonic"]
    shares = [results[k]["n_above"] / n_total * 100 for k in cal_keys]
    pops = [results[k]["pop_above"] / 1e9 for k in cal_keys]
    colors_b = [C_GREY, C_CAL1, C_CAL2, C_CAL3]
    x = np.arange(len(cal_labels))
    # Dashed line = share above range under all schemes.
    ax_b.bar(x, shares, color=colors_b, width=1.0,
             edgecolor="white", linewidth=0.8, zorder=2)
    for i, pp in enumerate(pops):
        ax_b.text(i, shares[i] + 1.5, f"{pp:.1f} B", ha="center",
                  va="bottom", fontsize=5.5, color="#000000")
    irr_share = n_irr / n_total * 100.0
    ax_b.axhline(irr_share, color="#555555", lw=0.7, ls="--", zorder=3)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(cal_labels, fontsize=5.5, rotation=20,
                         ha="right", rotation_mode="anchor")
    ax_b.set_xlim(-0.5, 4.2)
    ax_b.text(3.58, irr_share - 4.0,
              f"floor\n{n_irr} ctry · {irr_pop/1e9:.2f} B",
              ha="left", va="top", fontsize=5, color="#555555",
              linespacing=1.1)
    ax_b.set_ylabel("Above-range share (%)", fontsize=6)
    ax_b.set_ylim(0, 90)
    ax_b.tick_params(labelsize=5)
    add_panel_label(ax_b, "b", x=-0.10, y=1.10)

    # Inset: one stacked bar with the income composition of the countries
    # above range under all schemes.
    INC_COLORS = ["#fdbe85", "#fd8d3c", "#e6550d", "#a63603"]  # Low→High
    ax_ins = ax_b.inset_axes([0.50, 0.70, 0.48, 0.26])
    left = 0.0
    for v, c in zip(irr_by_income.values, INC_COLORS):
        if v <= 0:
            continue
        ax_ins.barh(0, v, left=left, color=c, height=0.8,
                    edgecolor="white", linewidth=0.5)
        txt_c = "white" if c in ("#e6550d", "#a63603") else "#000000"
        ax_ins.text(left + v / 2.0, 0, f"{int(v)}", ha="center",
                    va="center", fontsize=5, color=txt_c)
        left += v
    ax_ins.text(left * 1.04, 0, f"n={n_irr}", ha="left", va="center",
                fontsize=5, color="#333333")
    ax_ins.text(left / 2.0, -0.85, "Low → High income", ha="center",
                va="center", fontsize=5, color="#555555")
    ax_ins.set_xlim(0, left * 1.22)
    ax_ins.set_ylim(-1.1, 0.5)
    ax_ins.set_xticks([]); ax_ins.set_yticks([])
    for sp in ("top", "right", "bottom", "left"):
        ax_ins.spines[sp].set_visible(False)
    ax_ins.set_title("Above SSP range under all schemes",
                     fontsize=5, pad=2, color="#333333")

    save_fig(fig, f"{OUT_BASENAME}.jpg", is_ed=True)

    # Save source data
    out_rows = []
    for s in cal_keys:
        out_rows.append({
            "scheme": s,
            "n_above_SSP5": results[s]["n_above"],
            "share_above_SSP5_pct": results[s]["n_above"] / n_total * 100,
            "pop_above_SSP5_B": results[s]["pop_above"] / 1e9,
            "n_severe_2050": results[s]["n_severe"],
            "pop_severe_2050_B": results[s]["pop_severe"] / 1e9,
        })
    pd.DataFrame(out_rows).to_csv(OUT_DATA, index=False)
    print(f"  Saved data: {OUT_DATA}")
    calibration_params(b, params, loco).to_csv(OUT_PARAMS, index=False)
    print(f"  Saved data: {OUT_PARAMS}")
    print("Done.")

    return results, n_total


if __name__ == "__main__":
    main()
