"""
Extended Data Fig. 2 — Robustness of headline estimates to alternative extrapolation choices.

Tests whether the headline would change if the 2018-2020 anchor, the
2010-2020 slope window or the Theil-Sen trend were replaced by other
reasonable choices.

Single-panel strip of four headline metrics, left to right:
  above-range country share (observation-based 2050 above the SSP upper
    bound, the maximum of SSP1-SSP5)
  2050 population in those countries (B)
  African above-range share (%)
  severe-under-capture country count (projected 2050 below 50% of the
    observation-based value)
Each metric is plotted as % deviation from the adopted specification (pinned
at 0). Dots are coloured by slope window and shaped by trend method; each
metric carries an IQR box and a min–max whisker. The metrics are not
point-invariant, and the adopted specification is not the maximum for any
metric. main() prints the range and the adopted value of each metric.

Short slope window: 2015-2020 is a 6-year window (15 pairwise slopes per
annual product, against 55 for the 11-year 2010-2020 window). A product
needs >= 3 points in the window, so only the annual products C3S, GISA
and GLCFCS enter it (GHSL and GISD30 have 2 epochs, 2015 and 2020;
WSF_1985_2015 has 1).

Anchor composition: a product enters a window's
anchor if it has an observation in the window, so the windows also change
the product set. GHSL and GISD30 are observed only at their epochs (2015,
2020) and WSF_1985_2015 ends in 2015: 2014-2018 and 2015-2019 use six
products, 2017-2019 only C3S/GISA/GLCFCS, 2018-2020 and 2020 five. The
sweep table records the set of each variant (anchor_products,
n_anchor_products). composition_check() repeats the five anchor windows
with the anchor held at C3S/GISA/GLCFCS (ANNUAL_ANCHOR_PRODUCTS) and the
adopted slope, separating the window effect from the composition effect.

Variants tested:
  Anchor windows  (5): 2014-2018 / 2015-2019 / 2017-2019 / 2018-2020 (adopted) / single-2020
  Slope windows   (3): 2000-2020 / 2010-2020 (adopted) / 2015-2020
  Slope methods   (2): OLS (np.polyfit) / Theil-Sen (adopted)
Total: 5 × 3 × 2 = 30 combinations. The adopted entry is highlighted ★.

Horizon: each anchor window is extrapolated to 2050 from its own centre
(pipeline_config.years_to_target: 2014-2018 -> 34 yr, 2015-2019 -> 33,
2017-2019 -> 32, 2018-2020 -> 31, 2020 only -> 30); the projection is its
2020 value + 30 yr. Severe-2050 follows 04_severe_population_range: obs_2050
is clipped at 0 and a country with obs_2050 <= 0 gets no capture ratio.

The 2017-2019 and 2018-2020 windows also differ in product composition
(three vs five products); composition_check compares them on the same three
products (Supplementary Methods S4).

Source: <OUT_ROOT>/03_country_series/ADM0/
        urban_land_{observed,projected}.csv
        + UN WPP 2024 for population stake aggregation.

Output: ed02_extrapolation_robustness.{jpg,pdf}
        (single panel, % deviation from the adopted specification)
        + ed02_extrapolation_robustness.csv (30 variants)
        + ed02_matched_composition.csv (composition-matched check),
        in 07_figures/source_data
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import theilslopes

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

from urban_land_projections.figstyle._style import (
    apply_nature_style,
    SINGLE_COL,
    DOUBLE_COL,
    DPI,
    nature_axes,
    save_fig,
    bottom_legend,
    NAT_GREY, NAT_VERMILLION, NAT_BLUE, NAT_GREEN, NAT_ORANGE, NAT_BLACK,
)
from urban_land_projections.paths import fig_dir, ensure_dir
from urban_land_projections.country_sets import load_paper_countries, load_canonical_countries
from urban_land_projections import pipeline_config as cfg
from urban_land_projections.pipeline_config import (
    EXCLUDE_CURRENT,
    OBS_END_YEAR,
    BASELINE_YEARS,
    OBS_SLOPE_WINDOW_MAIN,
    ANCHOR_TO_WB,
    FCAST_YEARS_TO_TARGET,
    years_to_target,
)
from urban_land_projections.regions import AFRICA_ISO

# ── Variants ────────────────────────────────────────────────────────
ANCHOR_VARIANTS = [
    ("2014-2018",   list(range(2014, 2019))),    # 5-yr fully pre-COVID
    ("2015-2019",   list(range(2015, 2020))),    # 5-yr extended
    ("2017-2019",   list(range(2017, 2020))),    # 3-yr pre-COVID
    ("2018-2020 ★", list(range(2018, 2021))),    # adopted (anchor includes projection year)
    ("2020 only",   [2020]),                      # single year
]
SLOPE_VARIANTS = [
    ("2000-2020",   (2000, 2020)),  # longer window
    ("2010-2020 ★", (2010, 2020)),  # adopted
    ("2015-2020",   (2015, 2020)),  # shorter window
]
METHOD_VARIANTS = [
    ("OLS",            "ols"),
    ("Theil-Sen ★",   "theil_sen"),
]
CANONICAL_KEY = ("2018-2020 ★", "2010-2020 ★", "Theil-Sen ★")
# Products observed in every year of every anchor window: the fixed anchor
# of the composition-matched check.
ANNUAL_ANCHOR_PRODUCTS = ("C3S", "GISA", "GLCFCS")

TRAJ = Path(cfg.OUT_ROOT) / "03_country_series" / "ADM0"
WPP = cfg.aux_path("12_Auxdata", "09_Population", "UN_WPP", "wpp2024_pop_2020_2050.csv")

OUT_BASE = "ed02_extrapolation_robustness"
OUT_CSV_NAME = "ed02_extrapolation_robustness.csv"
OUT_COMPOSITION_NAME = "ed02_matched_composition.csv"
# Every table goes to the figure source-data folder.
OUT_DIRS = (Path(cfg.FIGURE_DATA_DIR),)


def _slope(x: np.ndarray, y: np.ndarray, method: str) -> float:
    if method == "theil_sen":
        return float(theilslopes(y, x)[0])
    return float(np.polyfit(x, y, 1)[0])


def compute_headlines(
    cur: pd.DataFrame,
    fut_2050: pd.DataFrame,
    fcast_2020: pd.DataFrame,
    main_set: set,
    anchor_yrs: list,
    slope_window: tuple,
    method: str,
    africa: set,
    pop: pd.DataFrame,
    anchor_products: tuple | None = None,
) -> dict:
    """Compute the 4 headline metrics for a single variant.

    Uses the adopted aggregation (per-product anchor + slope, then median
    across products), as in 01_projection_vs_observation / fig02.

    The observed anchor is extrapolated to 2050 from the centre of
    `anchor_yrs` (years_to_target), the projection from its 2020 value
    (FCAST_YEARS_TO_TARGET years).

    anchor_products restricts the anchor median to those products (None:
    every product observed in the window); slopes always use every product.
    The result also names the products that entered an anchor
    (anchor_products, ";"-joined) and their number.
    """
    horizon = years_to_target(anchor_yrs)
    rows = []
    used: set[str] = set()
    for wb, grp in cur.groupby("wb_a3"):
        # Anchor: per-product mean, then median
        anchors = []
        for prod, pg in grp.groupby("product"):
            if anchor_products is not None and prod not in anchor_products:
                continue
            bl = pg[pg["year"].isin(anchor_yrs)]["u_mean_area"]
            if len(bl) > 0:
                anchors.append(float(bl.mean()))
                used.add(prod)
        if not anchors:
            continue
        # Slope: per-product slope, then median
        slopes = []
        for prod, pg in grp.groupby("product"):
            sw = pg[pg["year"].between(*slope_window)].sort_values("year")
            if len(sw) < 3:
                continue
            slopes.append(_slope(sw["year"].values.astype(float),
                                  sw["u_mean_area"].values, method))
        if not slopes:
            continue
        anchor = float(np.median(anchors))
        slope_med = float(np.median(slopes))
        rows.append({"wb_a3": wb,
                      "obs_baseline": anchor,
                      "slope_obs": slope_med,
                      "obs_2050": float(anchor + slope_med * horizon)})
    obs = pd.DataFrame(rows)
    products = {"n_anchor_products": len(used),
                "anchor_products": ";".join(sorted(used))}
    if obs.empty:
        return {"above_pct": np.nan, "above_pop_B": np.nan,
                "africa_pct": np.nan, "severe_n": np.nan, **products}

    m = obs.merge(fut_2050, on="wb_a3", how="inner")
    m = m.merge(fcast_2020, on="wb_a3", how="inner")
    m = m.merge(pop, left_on="wb_a3", right_on="iso3", how="left")

    ssp_cols = ["SSP1", "SSP2", "SSP3", "SSP4", "SSP5"]
    m["ssp_max"] = m[ssp_cols].max(axis=1)
    m["beyond"] = m["obs_2050"] > m["ssp_max"]
    m["fct_2050"] = (m["fcast_baseline"]
                     + m["slope_fut"] * FCAST_YEARS_TO_TARGET).clip(lower=0)
    # Severe rule as in 04_severe_population_range: obs_2050 clipped at 0 and no ratio when it
    # is 0 (a negative obs_2050 would give a negative "severe" ratio).
    obs50 = m["obs_2050"].clip(lower=0)
    m["u_norm_2050"] = np.where(obs50 > 0, m["fct_2050"] / obs50, np.nan)

    m_pb = m[m["wb_a3"].isin(main_set)]
    m_af = m[m["wb_a3"].isin(africa)]

    return {
        "above_pct":   float(m_pb["beyond"].mean() * 100),
        "above_pop_B": float(m_pb.loc[m_pb["beyond"], "pop_2050"].sum() / 1e9),
        "africa_pct":  float(m_af["beyond"].mean() * 100),
        "severe_n":    int(((m_pb["u_norm_2050"] < 0.5)).sum()),
        **products,
    }


def composition_check(
    cur: pd.DataFrame,
    fut_2050: pd.DataFrame,
    fcast_2020: pd.DataFrame,
    main_set: set,
    africa: set,
    pop: pd.DataFrame,
) -> pd.DataFrame:
    """Every anchor window with the anchor held at ANNUAL_ANCHOR_PRODUCTS
    and the adopted slope window and method.

    The sweep lets the anchor product set change with the window; holding it
    fixed isolates the effect of the window itself, e.g. the pre-COVID
    2017-2019 vs the adopted 2018-2020 anchor. Stops if a fixed product lacks
    a value for any year of any window in any country of main_set: the
    country's anchor set would otherwise change quietly.
    """
    years = sorted({y for _, yrs in ANCHOR_VARIANTS for y in yrs})
    obs = cur.loc[cur["wb_a3"].isin(main_set)
                  & cur["product"].isin(ANNUAL_ANCHOR_PRODUCTS)
                  & cur["year"].isin(years)
                  & cur["u_mean_area"].notna(), ["wb_a3", "product", "year"]]
    have = set(obs.itertuples(index=False, name=None))
    gaps = [(wb, prod, y) for wb in sorted(main_set)
            for prod in ANNUAL_ANCHOR_PRODUCTS for y in years
            if (wb, prod, y) not in have]
    if gaps:
        raise ValueError(f"composition check: {len(gaps)} country-product-years "
                         f"missing for the fixed anchor products, e.g. {gaps[:5]}")
    _, s_label, m_label = CANONICAL_KEY
    s_win = dict(SLOPE_VARIANTS)[s_label]
    m_key = dict(METHOD_VARIANTS)[m_label]
    rows = []
    for a_label, a_yrs in ANCHOR_VARIANTS:
        hl = compute_headlines(cur, fut_2050, fcast_2020, main_set, a_yrs,
                               s_win, m_key, africa, pop,
                               anchor_products=ANNUAL_ANCHOR_PRODUCTS)
        rows.append({"anchor": a_label, "slope_window": s_label,
                     "slope_method": m_label, **hl})
    return pd.DataFrame(rows)


def write_table(df: pd.DataFrame, name: str) -> None:
    """Write df under `name` to every OUT_DIRS folder."""
    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / name, index=False)
        print(f"  Saved CSV: {out_dir / name}")


def main() -> None:
    apply_nature_style()
    print("=" * 70)
    print("ED 2 — Baseline window × slope window × method robustness sweep")
    print("=" * 70, flush=True)

    # Load trajectory data
    cur = pd.read_csv(TRAJ / "urban_land_observed.csv",
                       usecols=["wb_a3", "product", "year", "u_mean_area"])
    cur = cur[~cur["product"].isin(EXCLUDE_CURRENT)]
    cur = cur[cur["year"] <= OBS_END_YEAR]
    cur["wb_a3"] = cur["wb_a3"].map(lambda c: ANCHOR_TO_WB.get(c, c))
    print(f"  Loaded CURRENT: {cur['wb_a3'].nunique()} countries, "
          f"{cur['product'].nunique()} products")

    fut = pd.read_csv(TRAJ / "urban_land_projected.csv",
                       usecols=["wb_a3", "product", "year", "u_mean_area"])
    fut["ssp"] = fut["product"].str.extract(r"(SSP[1-5])")[0]
    fut["wb_a3"] = fut["wb_a3"].map(lambda c: ANCHOR_TO_WB.get(c, c))

    # Projected 2050 envelope (single-year, all SSPs): per-SSP median across
    # the seven families (urban_land_projected.csv holds one RCP per SSP)
    fct50 = (fut[fut["year"] == 2050]
              .groupby(["wb_a3", "ssp"])["u_mean_area"].median()
              .reset_index()
              .pivot(index="wb_a3", columns="ssp", values="u_mean_area")
              .reset_index())

    # Projected slope (adopted FUT_SLOPE_WINDOW=2020-2050): Theil-Sen per
    # product, median across products within each SSP, then across SSPs; read
    # from adm0_projection_vs_observation.csv, the same in every sweep variant.
    anchor_csv = Path(cfg.OUT_ROOT) / "05_country_comparison" / "adm0_projection_vs_observation.csv"
    s19 = pd.read_csv(anchor_csv)[["wb_a3", "fcast_baseline", "slope_fut"]]
    s19["wb_a3"] = s19["wb_a3"].map(lambda c: ANCHOR_TO_WB.get(c, c))
    s19 = s19.drop_duplicates("wb_a3")

    pop = pd.read_csv(WPP)[["iso3", "pop_2050"]]
    pop["iso3"] = pop["iso3"].map(lambda c: ANCHOR_TO_WB.get(c, c))

    main_set = {ANCHOR_TO_WB.get(c, c) for c in load_paper_countries()}
    africa = {ANCHOR_TO_WB.get(c, c) for c in AFRICA_ISO}

    # Sweep
    rows = []
    for a_label, a_yrs in ANCHOR_VARIANTS:
        for s_label, s_win in SLOPE_VARIANTS:
            for m_label, m_key in METHOD_VARIANTS:
                key = (a_label, s_label, m_label)
                hl = compute_headlines(
                    cur, fct50, s19, main_set,
                    a_yrs, s_win, m_key, africa, pop,
                )
                is_canonical = (key == CANONICAL_KEY)
                rows.append({
                    "anchor": a_label,
                    "slope_window": s_label,
                    "slope_method": m_label,
                    "is_canonical": is_canonical,
                    **hl,
                })
                tag = " ★" if is_canonical else ""
                print(f"  {a_label:14s} | {s_label:14s} | {m_label:12s}: "
                      f"above {hl['above_pct']:5.1f}% / "
                      f"pop {hl['above_pop_B']:4.1f}B / "
                      f"africa {hl['africa_pct']:4.0f}% / "
                      f"severe {hl['severe_n']:3d} / "
                      f"anchor {hl['n_anchor_products']} products{tag}")

    df = pd.DataFrame(rows)
    print()
    write_table(df, OUT_CSV_NAME)

    # Composition-matched check: anchor held at the annual products
    comp = composition_check(cur, fct50, s19, main_set, africa, pop)
    print(f"\n  === Composition-matched anchor ({', '.join(ANNUAL_ANCHOR_PRODUCTS)}; "
          f"slope {CANONICAL_KEY[1]}, {CANONICAL_KEY[2]}) ===")
    for r in comp.itertuples(index=False):
        print(f"    {r.anchor:14s}: above {r.above_pct:5.1f}% / pop {r.above_pop_B:4.2f}B"
              f" / africa {r.africa_pct:4.1f}% / severe {r.severe_n:3d}")
    sweep_tsen = df[(df["slope_window"] == CANONICAL_KEY[1])
                    & (df["slope_method"] == CANONICAL_KEY[2])].set_index("anchor")
    comp_idx = comp.set_index("anchor")
    pre, adopted = "2017-2019", CANONICAL_KEY[0]
    print(f"    pre-COVID {pre} minus adopted {adopted.rstrip(' ★')}, above-range share: "
          f"{comp_idx.loc[pre, 'above_pct'] - comp_idx.loc[adopted, 'above_pct']:+.1f} pp "
          f"with the anchor products fixed, "
          f"{sweep_tsen.loc[pre, 'above_pct'] - sweep_tsen.loc[adopted, 'above_pct']:+.1f} pp "
          f"in the sweep ({sweep_tsen.loc[pre, 'n_anchor_products']} vs "
          f"{sweep_tsen.loc[adopted, 'n_anchor_products']} anchor products)")
    write_table(comp, OUT_COMPOSITION_NAME)

    # Headline range across all variants
    print(f"\n  === Variation across {len(df)} variants ===")
    for col, fmt, unit in [("above_pct", "{:.1f}", "%"),
                             ("above_pop_B", "{:.2f}", "B"),
                             ("africa_pct", "{:.0f}", "%"),
                             ("severe_n", "{:.0f}", "")]:
        v = df[col].dropna()
        print(f"    {col:14s}: range "
              f"{fmt.format(v.min())}{unit} – {fmt.format(v.max())}{unit}; "
              f"adopted = {fmt.format(df.loc[df['is_canonical'], col].iloc[0])}{unit}")

    # ── Single-panel deviation-from-adopted strip ──
    # y = 100·(variant − adopted)/adopted, so the adopted specification sits at
    # 0 by construction. Colour = slope window, marker = trend method; each
    # metric has an IQR box and a min–max whisker.
    df_plot = df.copy()
    canon_row = df_plot[df_plot["is_canonical"]].iloc[0]

    # key, x-tick label, unit, adopted absolute value
    METRICS = [
        ("above_pct",   "Above-range\n(%)",  "%", float(canon_row["above_pct"])),
        ("above_pop_B", "Above-range\npop 2050 (B)", " B", float(canon_row["above_pop_B"])),
        ("africa_pct",  "Africa above-\nrange (%)",  "%", float(canon_row["africa_pct"])),
        ("severe_n",    "Severe-2050\n(# countries)", "", float(canon_row["severe_n"])),
    ]

    SLOPE_COLOR = {
        "2000-2020":    NAT_BLUE,
        "2010-2020 ★": NAT_GREEN,
        "2015-2020":    NAT_ORANGE,
    }
    METHOD_MARKER = {"OLS": "o", "Theil-Sen ★": "*"}

    fig, ax = plt.subplots(
        1, 1, figsize=(DOUBLE_COL * 0.82, DOUBLE_COL * 0.44),
        gridspec_kw={"left": 0.095, "right": 0.985,
                     "top": 0.955, "bottom": 0.215},
    )
    nature_axes(ax)
    rng = np.random.default_rng(42)

    all_dev = []
    for xi, (col, xlbl, _unit, cv) in enumerate(METRICS):
        v = df_plot[col].astype(float)
        dev = (v - cv) / cv * 100.0
        all_dev.append(dev.values)

        # IQR box + min–max whisker (grey, behind the dots)
        bp = ax.boxplot(
            dev.values, positions=[xi], widths=0.62, whis=(0, 100),
            showfliers=False, patch_artist=True, zorder=1,
        )
        for b in bp["boxes"]:
            b.set(facecolor=NAT_GREY, alpha=0.16, edgecolor=NAT_GREY,
                  linewidth=0.5)
        for el in ("whiskers", "caps"):
            for ln in bp[el]:
                ln.set(color=NAT_GREY, linewidth=0.5)
        for md in bp["medians"]:
            md.set(color=NAT_GREY, linewidth=0.7)

        # Variant dots: colour = slope window, marker = method
        for _, r in df_plot.iterrows():
            if r["is_canonical"]:
                continue
            dv = (float(r[col]) - cv) / cv * 100.0
            mk = METHOD_MARKER[r["slope_method"]]
            ax.scatter(xi + rng.uniform(-0.20, 0.20), dv, marker=mk,
                       s=34 if mk == "*" else 15,
                       c=SLOPE_COLOR[r["slope_window"]], alpha=0.85,
                       edgecolors=NAT_BLACK, linewidths=0.18, zorder=3)

        # Adopted ★ pinned at 0 (vermillion)
        ax.scatter([xi], [0], marker="*", s=135, c=NAT_VERMILLION,
                   edgecolors=NAT_BLACK, linewidths=0.45, zorder=5)

    # 0 reference = adopted specification
    ax.axhline(0, color=NAT_VERMILLION, lw=0.6, ls=(0, (4, 3)),
               alpha=0.7, zorder=2)

    devs = np.concatenate(all_dev)
    ymax = np.ceil(devs.max() / 5) * 5 + 4
    ymin = np.floor(devs.min() / 5) * 5 - 2
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(-0.55, len(METRICS) - 0.45)
    ax.set_xticks(range(len(METRICS)))
    ax.set_xticklabels([m[1] for m in METRICS], fontsize=6)
    ax.set_ylabel("Deviation from adopted specification (%)", fontsize=7)
    ax.tick_params(axis="y", labelsize=6)

    # ── Bottom legend: slope window (colour) and trend method (marker) ──
    # ncol = len(handles) keeps one row in handle order (slope windows, then
    # methods).
    leg_handles = [
        Line2D([0], [0], marker="s", ls="none", color=NAT_BLUE,
               mec=NAT_BLACK, mew=0.2, ms=4, label="slope 2000–2020"),
        Line2D([0], [0], marker="s", ls="none", color=NAT_GREEN,
               mec=NAT_BLACK, mew=0.2, ms=4, label="slope 2010–2020 ★"),
        Line2D([0], [0], marker="s", ls="none", color=NAT_ORANGE,
               mec=NAT_BLACK, mew=0.2, ms=4, label="slope 2015–2020"),
        Line2D([0], [0], marker="o", ls="none", color=NAT_GREY,
               mec=NAT_BLACK, mew=0.2, ms=3.5, label="OLS"),
        Line2D([0], [0], marker="*", ls="none", color=NAT_GREY,
               mec=NAT_BLACK, mew=0.2, ms=7, label="Theil–Sen"),
    ]
    bottom_legend(fig, leg_handles, ncol=len(leg_handles),
                   y=0.055, fontsize=5)

    save_fig(fig, f"{OUT_BASE}.jpg", is_ed=True)
    print("Done.")


if __name__ == "__main__":
    main()
