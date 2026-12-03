"""
Supplementary Fig. 5 — Baseline-mismatch estimates are insensitive to
threshold choice (output base `si05_baseline_threshold_sensitivity`).

  (a) Share of countries whose baseline mismatch abs(projection/observed - 1)
      exceeds a threshold swept from 0.5 % to 100 %: main analysis set
      (N = 177, solid black) and all projectable countries (N = 196, dashed
      blue). Dots mark 2, 5, 10, 20 and 50 % with the main-set share; the
      vertical line is the ±2 % threshold of the main analysis.
  (b) Distribution of the baseline mismatch in the main analysis set.

Double-column width (183 mm).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from urban_land_projections.figstyle._style import (
    apply_nature_style,
    SINGLE_COL,
    DOUBLE_COL,
    DPI,
    nature_axes,
    add_panel_label,
    save_fig,
    corner_badge,
    NAT_BLACK, NAT_SKYBLUE, NAT_VERMILLION,
)
from urban_land_projections.paths import fig_dir, ensure_dir
from urban_land_projections.country_sets import (
    load_paper_countries,
    load_canonical_countries,
)

from urban_land_projections import pipeline_config as cfg

# ── Inputs ───────────────────────────────────────────────────────────
ANCHOR_CSV = Path(cfg.OUT_ROOT) / "05_country_comparison" / "adm0_projection_vs_observation.csv"

# Reference thresholds to highlight (in %)
REF_THRESHOLDS: list[int] = [2, 5, 10, 20, 50]

# Paper threshold (used in main figures)
PAPER_THR = 2

# Continuous sweep range (%)
SWEEP_MIN: float = 0.5
SWEEP_MAX: float = 100.0


def _share_above(bias_abs_pct: pd.Series, thr_pct: float) -> float:
    """Fraction of countries with |u_norm-1|*100 > thr_pct."""
    valid = bias_abs_pct.dropna()
    if len(valid) == 0:
        return float("nan")
    return float((valid > thr_pct).sum()) / float(len(valid))


def main() -> None:
    apply_nature_style()
    print("=" * 70)
    print("Supplementary Fig. 5 --- Baseline threshold sensitivity")
    print("=" * 70, flush=True)

    if not ANCHOR_CSV.is_file():
        raise FileNotFoundError(f"Required input not found: {ANCHOR_CSV}")
    df = pd.read_csv(ANCHOR_CSV)
    df["bias_abs_pct"] = (df["u_norm"] - 1.0).abs() * 100.0

    # Apply same WB-A3 remap as upstream so subsetting matches
    df["wb_a3"] = df["wb_a3"].map(lambda c: cfg.ANCHOR_TO_WB.get(c, c))

    main_set = set(load_paper_countries())
    canonical_set = set(load_canonical_countries("A"))
    main_set = {cfg.ANCHOR_TO_WB.get(c, c) for c in main_set}
    canonical_set = {cfg.ANCHOR_TO_WB.get(c, c) for c in canonical_set}

    df_b = df[df["wb_a3"].isin(main_set)].copy()
    df_a = df[df["wb_a3"].isin(canonical_set)].copy()
    n_b = int(df_b["bias_abs_pct"].notna().sum())
    n_a = int(df_a["bias_abs_pct"].notna().sum())
    print(f"  main-set effective N={n_b}; full-coverage-set effective N={n_a}")

    # Sweep curves
    sweep = np.geomspace(SWEEP_MIN, SWEEP_MAX, 240)
    share_b = np.array([_share_above(df_b["bias_abs_pct"], t) for t in sweep])
    share_a = np.array([_share_above(df_a["bias_abs_pct"], t) for t in sweep])

    # ── Plot ───────────────────────────────────────────────────────
    fig, (ax, ax_b) = plt.subplots(
        1, 2, figsize=(DOUBLE_COL, SINGLE_COL * 0.62),
        gridspec_kw={"width_ratios": [1.75, 1.0], "wspace": 0.28,
                     "left": 0.085, "right": 0.985,
                     "top": 0.90, "bottom": 0.17},
    )
    nature_axes(ax)
    nature_axes(ax_b)

    # Robustness curve first, main analysis set on top.
    ax.plot(
        sweep, share_a * 100,
        color=NAT_SKYBLUE, lw=0.9, ls="--",
        label=f"Robustness, all countries with projections (N={n_a})",
        zorder=2,
    )
    ax.plot(
        sweep, share_b * 100,
        color=NAT_BLACK, lw=1.0,
        label=f"Main paper (N={n_b}, WB-member set)",
        zorder=3,
    )

    # Vertical reference for the main-analysis threshold. The ±2% label
    # sits at mid-height, clear of the legend.
    ax.axvline(PAPER_THR, color=NAT_VERMILLION, lw=0.6, ls=":", zorder=0)
    ax.text(
        PAPER_THR * 1.12, 55, f"Paper baseline\n±{PAPER_THR}%",
        fontsize=5.5, color="black", ha="left", va="center",
    )

    # Reference dots with the main-set share labelled above each dot.
    for thr in REF_THRESHOLDS:
        s_b = _share_above(df_b["bias_abs_pct"], thr) * 100
        ax.plot(thr, s_b, "o", color=NAT_BLACK, ms=3.5, zorder=4)
        ax.annotate(
            f"{s_b:.0f}%", xy=(thr, s_b),
            xytext=(0, 7), textcoords="offset points",
            fontsize=6, color=NAT_BLACK, ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                      edgecolor="none", alpha=1.0),
            zorder=5,
        )

    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100"])
    ax.set_xlim(SWEEP_MIN, SWEEP_MAX)
    ax.set_ylim(0, 108)
    ax.set_xlabel("Baseline threshold |projection/observed − 1| (%)", fontsize=7)
    ax.set_ylabel("Countries beyond threshold (%)", fontsize=7)
    add_panel_label(ax, "a")
    ax.legend(loc="lower left", bbox_to_anchor=(0.02, 0.02),
              frameon=False, fontsize=6, handlelength=2.2)

    # ── Panel b: histogram of |u_norm − 1| (main-set distribution) ──
    # Values are clipped to the sweep
    # range at both ends, so every country is counted: values below 0.5 %
    # fall in the lowest bin, whose edge is labelled "≤0.5%".
    vals_b = df_b["bias_abs_pct"].dropna().clip(lower=SWEEP_MIN,
                                                upper=SWEEP_MAX).values
    ax_b.hist(vals_b, bins=np.geomspace(SWEEP_MIN, SWEEP_MAX, 22),
              color=NAT_BLACK, alpha=0.7, edgecolor="white", linewidth=0.3)
    ax_b.axvline(PAPER_THR, color=NAT_VERMILLION, lw=0.6, ls=":")
    ax_b.set_xscale("log")
    ax_b.set_xlim(SWEEP_MIN, SWEEP_MAX)
    ax_b.set_xticks([SWEEP_MIN, 1, 10, 100])
    ax_b.set_xticklabels([f"≤{SWEEP_MIN:g}%", "1%", "10%", "100%"],
                         fontsize=6)
    ax_b.tick_params(axis="y", labelsize=6)
    ax_b.set_xlabel("|projection/observed − 1| (%)", fontsize=7)
    ax_b.set_ylabel("Countries", fontsize=7)
    add_panel_label(ax_b, "b")

    save_fig(fig, "si05_baseline_threshold_sensitivity.pdf", is_si=True)
    print("Done.")


if __name__ == "__main__":
    main()
