"""
Supplementary Fig. 6 — Projected minus observed urban land fraction (pp) by
income group (output base `si06_bias_absolute_pp`).

Companion to Fig. 3a (relative bias, %): the same SSP2 baseline difference
in percentage points. The relative bias of low-income countries reflects
denominator scaling from small observed fractions; in percentage points the
median difference is negative in every income group.

Layout: (a) strip + box by income group (as Fig. 3a); (b) mean and
bootstrap 95 % CI by group.
"""
import matplotlib
matplotlib.use("Agg")

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from urban_land_projections.figstyle._style import (apply_nature_style, SINGLE_COL, DPI, nature_axes,
                    add_panel_label, save_fig, placeholder,
                    INCOME_COLORS, URBAN_GROUPS,
                    NAT_VERMILLION, NAT_BLUE)

INCOME_ORDER = ["Low", "LowerMiddle", "UpperMiddle", "High"]
from urban_land_projections.paths import _FIG, _OUT, COMPARISON_DIR, GROUPING_DIR, fig_dir, ensure_dir, try_load_csv
from urban_land_projections.pipeline_config import (
    OBS_END_YEAR, CANONICAL_CURRENT_PRODUCTS, remap_wb_a3,
)


SSP_FILTER = "SSP2"


def _load_income_groups(grouping_dir):
    csv = os.path.join(grouping_dir, "income_urbanization_groups_2024.csv")
    df = try_load_csv(csv)
    if df is None:
        return None
    df = df.rename(columns={"CountryCode": "wb_a3"})
    _map = {"low_income": "Low", "lowermiddle_income": "LowerMiddle",
            "uppermiddle_income": "UpperMiddle", "high_income": "High"}
    df["income"] = df["IncomeGroup"].apply(
        lambda x: _map.get(str(x).strip().lower().replace(" ", "").replace("-", ""), x))
    return df[["wb_a3", "income"]]


def _compute_anchor_ssp(ssp_label=SSP_FILTER):
    traj_dir = os.path.join(_OUT, "03_country_series", "ADM0")
    cur_files = sorted(glob.glob(os.path.join(traj_dir, "urban_land_observed.csv")))
    fut_files = sorted(glob.glob(os.path.join(traj_dir, "urban_land_projected.csv")))  # not *_all_rcp.csv
    if not cur_files or not fut_files:
        return None

    current = pd.read_csv(cur_files[0])
    future = pd.read_csv(fut_files[0])

    # Observed side: the canonical 6-product subset (as Fig. 3 and 01_projection_vs_observation).
    # The full CURRENT table also holds ESRI (~2x over-count), NLCD (0 outside
    # the US) and short-coverage products.
    current = current[current["product"].isin(CANONICAL_CURRENT_PRODUCTS)]

    # Clip observed to pipeline cutoff (pipeline_config.OBS_END_YEAR)
    current = current[current["year"] <= OBS_END_YEAR]

    if ssp_label:
        future = future[future["product"].str.contains(ssp_label, case=False)]
    if future.empty:
        return None

    # Same method as 01_projection_vs_observation / fig03 / fig02:
    # baseline = per-product mean over BASELINE_YEARS [2018, 2019,
    # 2020], median across products. Fcast = year=2020 single-year median
    # across the families' one-RCP realizations of the filtered SSP
    # (projections start at 2020).
    from urban_land_projections.pipeline_config import BASELINE_YEARS as _BL
    recent = current[current["year"].isin(_BL)]
    obs_per_prod = recent.groupby(["wb_a3", "product"])["u_mean_area"].mean().reset_index()
    obs_baseline = obs_per_prod.groupby("wb_a3")["u_mean_area"].median().reset_index()
    obs_baseline.columns = ["wb_a3", "obs_baseline"]

    fut_2020 = future[future["year"] == 2020]
    fct_baseline = fut_2020.groupby("wb_a3")["u_mean_area"].median().reset_index()
    fct_baseline.columns = ["wb_a3", "fcast_baseline"]

    df = obs_baseline.merge(fct_baseline, on="wb_a3", how="inner")
    df = df[df["fcast_baseline"] > 0].copy()

    # Main analysis set (N=177), as in the main figures.
    from urban_land_projections.country_sets import load_paper_countries
    canonical = load_paper_countries()
    df = df[df["wb_a3"].isin(canonical)].copy()

    # Absolute bias in percentage points
    df["bias_pp"] = (df["fcast_baseline"] - df["obs_baseline"]) * 100
    return df


def _attach_income(anchor, income_df):
    """Baseline rows with their income group, limited to INCOME_ORDER.

    The income CSV keys on AND/COD/ROU/TLS/PSE, the baseline rows on the
    trajectory codes ADO/DRC/ROM/TMP/WBG: remap before the merge, or those
    countries drop out.
    """
    merged = anchor.copy()
    if income_df is not None:
        merged["_iso3"] = remap_wb_a3(merged["wb_a3"])
        merged = merged.merge(income_df.rename(columns={"wb_a3": "_iso3"}),
                              on="_iso3", how="left").drop(columns="_iso3")
    else:
        merged["income"] = "Unknown"
    merged["income"] = merged["income"].fillna("Unknown")
    return merged[merged["income"].isin(INCOME_ORDER)]


def main():
    apply_nature_style()
    print("=" * 60)
    print("Supplementary Fig. 6 --- Projected minus observed urban land fraction by income group")
    print("=" * 60, flush=True)

    anchor = _compute_anchor_ssp()
    income_df = _load_income_groups(GROUPING_DIR)

    if anchor is None:
        print("  ERROR: no baseline data")
        return

    merged = _attach_income(anchor, income_df)

    if len(merged) == 0:
        print("  ERROR: no valid countries")
        return
    print(f"  Countries: {len(merged)}")
    for inc in INCOME_ORDER:
        n_ig = (merged["income"] == inc).sum()
        print(f"    {inc:<15} n={n_ig}")

    # DOUBLE_COL width (183 mm): strip plot on the left, mean ± 95% CI by
    # group on the right (1/4 width).
    from urban_land_projections.figstyle._style import DOUBLE_COL, add_panel_label
    fig, (ax, ax_ci) = plt.subplots(
        1, 2, figsize=(DOUBLE_COL, DOUBLE_COL * 0.40),
        gridspec_kw={"width_ratios": [3.0, 1.0], "wspace": 0.32},
    )
    nature_axes(ax)
    nature_axes(ax_ci)

    ax.axvline(0, color="#333333", linewidth=0.6, zorder=1)
    ax.axvspan(-100, 0, color="#fee0d2", alpha=0.2, zorder=0)

    y_positions = np.arange(len(INCOME_ORDER))[::-1]
    income_y = {inc: y_positions[i] for i, inc in enumerate(INCOME_ORDER)}

    rng = np.random.default_rng(42)
    merged["_jy"] = np.nan
    for inc in INCOME_ORDER:
        mask = merged["income"] == inc
        n = mask.sum()
        if n > 0:
            merged.loc[mask, "_jy"] = income_y[inc] + rng.uniform(-0.25, 0.25, n)

    for inc in INCOME_ORDER:
        sub = merged[merged["income"] == inc]
        if len(sub) == 0:
            continue
        ax.scatter(sub["bias_pp"], sub["_jy"],
                   s=12, c=INCOME_COLORS[inc], alpha=0.55,
                   edgecolors="#444", linewidths=0.2, zorder=3)

    box_data = [merged.loc[merged["income"] == inc, "bias_pp"].dropna().values
                for inc in INCOME_ORDER]
    bp = ax.boxplot(box_data, positions=y_positions, widths=0.45,
                    patch_artist=True, showfliers=False, vert=False, zorder=4)
    for patch, inc in zip(bp["boxes"], INCOME_ORDER):
        patch.set_facecolor(INCOME_COLORS[inc])
        patch.set_alpha(0.22)
        patch.set_linewidth(0.6)
        patch.set_edgecolor("#333")
    for el in ("whiskers", "caps"):
        for line in bp[el]:
            line.set_linewidth(0.5)
            line.set_color("#555")
    for line in bp["medians"]:
        line.set_linewidth(1.2)
        line.set_color("#111")

    for inc in INCOME_ORDER:
        sub = merged[merged["income"] == inc]
        med = sub["bias_pp"].median()
        ax.text(med, income_y[inc] - 0.32, f"{med:.1f}pp",
                fontsize=6, color="#333",
                ha="center", va="top")

    _labels = {"Low": "Low", "LowerMiddle": "Lower-\nmiddle",
               "UpperMiddle": "Upper-\nmiddle", "High": "High"}
    ax.set_yticks(y_positions)
    ax.set_yticklabels([_labels[i] for i in INCOME_ORDER], fontsize=6.5)
    ax.set_xlabel("Projected − observed urban land fraction (pp)", fontsize=7)
    ax.set_ylabel("Income group", fontsize=7)
    ax.set_ylim(-0.7, len(INCOME_ORDER) - 0.3)
    vals = merged["bias_pp"].dropna()
    ax.set_xlim(vals.min() - 2, max(vals.max() + 2, 10))
    ax.tick_params(axis="y", length=0)

    # Black italic labels; the tint of the axvspan marks the underestimate
    # side (no coloured text).
    ax.text(0.01, 0.99, "Underestimate", transform=ax.transAxes,
            fontsize=5, color="black", alpha=1.0, va="top", style="italic")
    ax.text(0.99, 0.99, "Overestimate", transform=ax.transAxes,
            fontsize=5, color="black", alpha=1.0, va="top",
            ha="right", style="italic")

    for inc in INCOME_ORDER:
        n = (merged["income"] == inc).sum()
        ax.text(1.02, income_y[inc], f"n={n}",
                transform=ax.get_yaxis_transform(),
                fontsize=5, color="#888", va="center", ha="left")

    # ── Companion panel: mean ± 95% CI per income group ────────────
    ax_ci.axvline(0, color="#333", linewidth=0.5, zorder=1)
    for inc in INCOME_ORDER:
        sub = merged.loc[merged["income"] == inc, "bias_pp"].dropna().values
        if len(sub) == 0:
            continue
        mu = float(np.mean(sub))
        # Bootstrap (2000 resamples) 95% CI of the group mean
        rng_b = np.random.default_rng(7)
        boot = rng_b.choice(sub, size=(2000, len(sub)), replace=True).mean(axis=1)
        lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
        y = income_y[inc]
        ax_ci.errorbar([mu], [y], xerr=[[mu - lo], [hi - mu]],
                       fmt="o", ms=4.5, color=INCOME_COLORS[inc],
                       ecolor=INCOME_COLORS[inc], elinewidth=0.8,
                       capsize=2.5, capthick=0.5, zorder=3)
        ax_ci.text(mu, y + 0.32, f"{mu:+.1f}pp",
                   fontsize=5.5, color="#333",
                   ha="center", va="bottom")
    ax_ci.set_yticks(list(income_y.values()))
    ax_ci.set_yticklabels([])  # share visual axis with the strip plot
    ax_ci.set_ylim(-0.7, len(INCOME_ORDER) - 0.3)
    ax_ci.set_xlabel("Mean ± 95% CI", fontsize=7)
    ax_ci.tick_params(axis="y", length=0)
    add_panel_label(ax, "a")
    add_panel_label(ax_ci, "b")

    fig.subplots_adjust(left=0.075, right=0.985, top=0.92, bottom=0.18)
    # Save at fixed size (183 mm); bbox_inches="tight" would trim the width
    # to 176 mm.
    ensure_dir(fig_dir("si"))
    base = "si06_bias_absolute_pp"
    for ext in ["pdf", "png"]:
        out = os.path.join(fig_dir("si"), f"{base}.{ext}")
        fig.savefig(out, dpi=DPI, facecolor="white")
        print(f"  Saved: {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
