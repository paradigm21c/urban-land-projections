"""
Supplementary Fig. 10 — Country-set sensitivity (sets A/B/C/D).

Repeats the headline statistics on four country sets. Letters are the
figure's display letters; each N is computed from ``load_canonical_countries``
(see src/urban_land_projections/country_sets.py for the definitions):
    A: main analysis set, WB Member States (in_main_set, N = 177;
       country_sets option "B")
    B: full coverage set, every country with a satellite baseline and a
       projected baseline > 0 (in_full_coverage_set, N = 196; option "A")
    C: countries in the WB income classification (N = 191; option "C")
    D: UN-member approximation (N = 181; option "D")

Panels
------
    a: Bar chart — N by income group under each set
    b: Bar — urban population of the Fig 4 severe class (2020 capture
       ratio u_norm < 0.5; 2050 capture ratio < 0.5) under each set
    c: Boxplot — projection bias % distribution by set

Output: si10_sensitivity_country_set.{pdf,png}
"""
import matplotlib
matplotlib.use("Agg")

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from urban_land_projections.figstyle._style import (apply_nature_style, DOUBLE_COL, nature_axes,
                    add_panel_label, save_fig,
                    INCOME_ORDER, INCOME_LABELS, INCOME_COLORS,
                    NAT_BLUE, NAT_GREEN, NAT_ORANGE, NAT_PURPLE,
                    NAT_SKYBLUE, NAT_VERMILLION,
                    bottom_legend)
from urban_land_projections.paths import _FIG, _OUT, ensure_dir
from urban_land_projections.country_sets import load_canonical_countries
from fig04_capture_class_population import _stakes_inputs, _stakes_frame
from urban_land_projections import pipeline_config as cfg

# The figure letters differ from the load_canonical_countries options for
# the first two sets; this map turns a display letter into a loader option:
#   display A = main analysis set (in_main_set, N = 177)      -> option "B"
#   display B = full coverage set (in_full_coverage_set, 196) -> option "A"
#   display C = WB income classification (N = 191)            -> option "C"
#   display D = UN-member approximation (N = 181)             -> option "D"
DISPLAY_TO_INTERNAL = {"A": "B", "B": "A", "C": "C", "D": "D"}
OPTIONS = ["A", "B", "C", "D"]   # display letters, in plotting order


def _make_option_labels() -> dict:
    """Per-option labels with live N."""
    base = {
        "A": "A: Main analysis set\n(N={n})",
        "B": "B: Full coverage set\n(N={n})",
        "C": "C: WB-income\nclassification (N={n})",
        "D": "D: UN-member\n(N={n})",
    }
    return {k: v.format(
        n=len(load_canonical_countries(DISPLAY_TO_INTERNAL[k])))
        for k, v in base.items()}


OPTION_LABELS = _make_option_labels()
OPTION_COLORS = {       # keyed by display letter
    "A": NAT_BLUE,    # main analysis set
    "B": NAT_GREEN,   # full coverage set
    "C": NAT_ORANGE,  # WB income classification
    "D": NAT_PURPLE,  # UN-member approximation
}


def _load_base_tables():
    """Load shared tables once so each option reuses the same data sources.

    Returns (anchor, grouping, wpp, urb, pop_ghs); the last four are the
    Fig 4 population inputs (fig04._stakes_inputs).
    """
    anchor = pd.read_csv(os.path.join(
        _OUT, "05_country_comparison", "adm0_projection_vs_observation.csv"))
    return (anchor, *_stakes_inputs())


def _income_by_code(grouping):
    """One income-group row per grouping code, keyed as `_iso3`.

    country_groups.csv can repeat a code once per shapefile polygon (ESP x6,
    PRT x3, ZWE x2, ...); every copy carries the same income group, so
    keeping the first is exact.
    """
    return (grouping[["wb_a3", "income_group"]].drop_duplicates("wb_a3")
            .rename(columns={"wb_a3": "_iso3"}))


def _compute_option_stats(anchor, grouping, wpp, urb, option, pop_ghs=None):
    """For a given option, return a dict of key metrics."""
    canonical = load_canonical_countries(DISPLAY_TO_INTERNAL[option])
    a = anchor[anchor["wb_a3"].isin(canonical)].copy()
    n_total = len(a)

    # Panel b: urban population of the Fig 4 severe class (2020: u_norm < 0.5;
    # 2050: capture ratio < 0.5), with the Fig 4 population and grouping
    # filter, so each year uses its own capture class and over-projecting
    # countries are not counted.
    stakes = _stakes_frame(a, grouping, wpp, urb, pop_ghs)
    severe_2020 = float(stakes.loc[stakes["sev_2020"] == "severe",
                                   "urban_pop_2020"].sum()) / 1e9
    severe_2050 = float(stakes.loc[stakes["sev_2050"] == "severe",
                                   "urban_pop_2050"].sum()) / 1e9

    # The grouping, WPP and WB urban-share tables key on AND/COD/ROU/TLS/PSE,
    # the ADM0 projection table on the trajectory codes ADO/DRC/ROM/TMP/WBG. Remap
    # first and merge one row per code, so no country is lost or counted twice
    # in panels a-c.
    a["_iso3"] = cfg.remap_wb_a3(a["wb_a3"])
    m = a.merge(_income_by_code(grouping), on="_iso3", how="left",
                validate="many_to_one")
    income_counts = {
        ig: int((m["income_group"] == ig).sum()) for ig in INCOME_ORDER
    }

    # Bias %: (projected - obs) / obs * 100
    m["bias_pct"] = np.where(
        m["obs_baseline"] > 0,
        (m["fcast_baseline"] - m["obs_baseline"]) / m["obs_baseline"] * 100,
        np.nan,
    )
    bias_vals = m["bias_pct"].dropna().values
    median_bias = float(np.nanmedian(bias_vals)) if len(bias_vals) else np.nan

    return {
        "option": option,
        "n": n_total,
        "income_counts": income_counts,
        "bias_vals": bias_vals,
        "median_bias": median_bias,
        "severe_2020_B": severe_2020,
        "severe_2050_B": severe_2050,
    }


def main():
    os.environ.setdefault("PAPER_SCOPE", "ed")
    apply_nature_style()

    print("=" * 70)
    print("Supplementary Fig. 10 --- Country-set sensitivity (A/B/C/D)")
    print("=" * 70, flush=True)

    anchor, grouping, wpp, urb, pop_ghs = _load_base_tables()

    stats = {opt: _compute_option_stats(anchor, grouping, wpp, urb, opt,
                                        pop_ghs=pop_ghs)
             for opt in OPTIONS}
    for opt, s in stats.items():
        print(f"  {opt}: N={s['n']}  median_bias={s['median_bias']:+.1f}%  "
              f"severe_2020={s['severe_2020_B']:.2f}B  "
              f"severe_2050={s['severe_2050_B']:.2f}B")

    # ── Figure ─────────────────────────────────────────
    fig, axes = plt.subplots(
        1, 3,
        figsize=(DOUBLE_COL, DOUBLE_COL * 0.40),
        gridspec_kw={"wspace": 0.38,
                     "left": 0.07, "right": 0.985,
                     "top": 0.84, "bottom": 0.26},
    )

    # ── Panel a: N by income group × option ────────────
    ax = axes[0]
    nature_axes(ax)
    x = np.arange(len(INCOME_ORDER))
    width = 0.20
    for i, opt in enumerate(OPTIONS):
        vals = [stats[opt]["income_counts"][ig] for ig in INCOME_ORDER]
        ax.bar(x + (i - 1.5) * width, vals, width,
               color=OPTION_COLORS[opt], edgecolor="white",
               linewidth=0.3, label=OPTION_LABELS[opt].replace("\n", " "))
    ax.set_xticks(x)
    ax.set_xticklabels(INCOME_LABELS, fontsize=6, rotation=15, ha="right")
    ax.set_ylabel("Number of countries", fontsize=7)
    ax.tick_params(axis="y", labelsize=6)
    ax.legend(fontsize=5, frameon=False, ncol=1,
              loc="upper left", bbox_to_anchor=(0.0, 1.01),
              handlelength=1.2, labelspacing=0.32,
              handletextpad=0.35, borderpad=0.3)
    add_panel_label(ax, "a", x=-0.14, y=1.08)

    # ── Panel b: Severe population stakes 2020/2050 ────
    ax = axes[1]
    nature_axes(ax)
    opt_x = np.arange(len(OPTIONS))
    width_b = 0.35
    vals_2020 = [stats[opt]["severe_2020_B"] for opt in OPTIONS]
    vals_2050 = [stats[opt]["severe_2050_B"] for opt in OPTIONS]
    ax.bar(opt_x - width_b/2, vals_2020, width_b,
           color=NAT_SKYBLUE, edgecolor="white", linewidth=0.3, label="2020")
    ax.bar(opt_x + width_b/2, vals_2050, width_b,
           color=NAT_VERMILLION, edgecolor="white", linewidth=0.3, label="2050")
    for i, (v20, v50) in enumerate(zip(vals_2020, vals_2050)):
        if np.isfinite(v20):
            ax.text(i - width_b/2, v20 + 0.05, f"{v20:.2f}",
                    ha="center", fontsize=5, color="#333")
        if np.isfinite(v50):
            ax.text(i + width_b/2, v50 + 0.05, f"{v50:.2f}",
                    ha="center", fontsize=5, color="#333")
    ax.set_xticks(opt_x)
    ax.set_xticklabels(OPTIONS, fontsize=7)
    ax.set_ylabel("Severe-class urban pop (B)", fontsize=7)
    ax.tick_params(axis="y", labelsize=6)
    ax.legend(fontsize=6, frameon=False, loc="lower center",
              bbox_to_anchor=(0.5, 1.01), ncol=2, columnspacing=1.4,
              handlelength=1.2)
    add_panel_label(ax, "b", x=-0.14, y=1.08)

    # ── Panel c: Bias distribution (boxplot) ───────────
    ax = axes[2]
    nature_axes(ax)
    box_data = [stats[opt]["bias_vals"] for opt in OPTIONS]
    bp = ax.boxplot(
        box_data, positions=opt_x,
        widths=0.55, patch_artist=True, showfliers=False,
        medianprops={"color": "black", "linewidth": 0.8},
        whiskerprops={"linewidth": 0.4},
        capprops={"linewidth": 0.4},
        boxprops={"linewidth": 0.4},
    )
    for patch, opt in zip(bp["boxes"], OPTIONS):
        patch.set_facecolor(OPTION_COLORS[opt])
        patch.set_alpha(1.0)
    ax.axhline(0, color="#555", linewidth=0.4, linestyle="--")
    ax.set_xticks(opt_x)
    ax.set_xticklabels(OPTIONS, fontsize=7)
    ax.set_ylabel("Baseline projection bias (%)", fontsize=7)
    ax.tick_params(axis="y", labelsize=6)
    ax.set_ylim(-100, 60)
    add_panel_label(ax, "c", x=-0.14, y=1.08)

    save_fig(fig, "si10_sensitivity_country_set.pdf", is_si=True)
    print("Done.")


if __name__ == "__main__":
    main()
