"""
Supplementary Figs. 13-15 — Projection bias from country to district.

One analysis, three stratifier views, written as three separate
supplementary figures (4 columns each):
  SI13 — by income group        (file suffix a_income)
  SI14 — by urbanization stage  (b_urban; urban population share cut at 40,
                                 60 and 80 %)
  SI15 — by climate zone        (c_climate)

3-row (ADM0 / ADM1 / ADM2) tiled panels per dimension, lettered a-l. Each
panel: violin + box of u_norm with batlow background.

Universe and badges:
- Every row is the main analysis set (N=177): ADM0 countries, and ADM1/ADM2
  units whose country is in that set, matched on the ANCHOR_TO_WB-remapped
  code. A unit's country is the wb_a3 column 01_projection_vs_observation
  writes per unit, not the unit_id prefix.
- A unit is dropped only when it has no projected value. A covered unit whose
  projected median is 0 stays in with u_norm = 0.
- Badges per panel: median u_norm, n, and the share of units below parity
  (u_norm < 1, projection below observations; label '93% <1×'), over the
  plotted units (u_norm 0-3).
- Badge text is black or white, whichever has the higher contrast on the
  panel's median-bin colour (at least 5.2:1 on every batlow bin).
"""
import matplotlib
matplotlib.use("Agg")

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from urban_land_projections.figstyle._style import (apply_nature_style, DOUBLE_COL, DPI, nature_axes,
                    get_batlow, INCOME_ORDER, INCOME_LABELS,
                    CLIMATE_ORDER, CLIMATE_LABELS,
                    URBAN_ORDER_ASC, URBAN_LABELS_ASC,
                    NAT_BLUE, NAT_BLACK,
                    nature_violin_box, bottom_legend, add_panel_label)
from urban_land_projections.paths import _FIG, _OUT, COMPARISON_DIR, ensure_dir
from urban_land_projections.country_sets import load_canonical_countries
from urban_land_projections.pipeline_config import remap_wb_a3

# ── Shared constants ─────────────────────────────────────────────────
ADM_LEVELS = ["ADM0", "ADM1", "ADM2"]
ADM_LABELS = ["Country\n(ADM0)", "Province\n(ADM1)", "District\n(ADM2)"]
PARITY = 1.0   # u_norm = projected / observed; below 1 = projection below observations
# Country code of each projection-vs-observation row; 01_projection_vs_observation writes it for ADM1/ADM2 units
# too. Without it the unit_id prefix is the fallback.
UNIT_COUNTRY_COL = "wb_a3"

# ── Grouping dimension configs ───────────────────────────────────────
DIMENSIONS = {
    "income": {
        "col_field": "income_group",
        "col_order": INCOME_ORDER,
        "col_labels": INCOME_LABELS,
        "suptitle": "Income group",
        "suffix": "a_income",
    },
    "urban": {
        "col_field": "urban_group",
        "col_order": URBAN_ORDER_ASC,
        "col_labels": URBAN_LABELS_ASC,
        "suptitle": "Urbanization stage",
        "suffix": "b_urban",
    },
    "climate": {
        "col_field": "kg_dominant_zone",
        "col_order": CLIMATE_ORDER,
        "col_labels": CLIMATE_LABELS,
        "suptitle": "Climate zone",
        "suffix": "c_climate",
    },
}

# ── Discrete batlow ──────────────────────────────────────────────────
_batlow_full = get_batlow()

_UNORM_EDGES  = [0.0, 0.15, 0.25, 0.40, 0.55, 2.0]
_UNORM_COLORS = [_batlow_full(p) for p in [0.95, 0.75, 0.50, 0.25, 0.05]]
_UNORM_LABELS = ["<0.15", "0.15–0.24", "0.25–0.39", "0.40–0.54", "≥0.55"]


def _bin_index(med_unorm: float) -> int:
    if np.isnan(med_unorm):
        return -1
    idx = int(np.searchsorted(_UNORM_EDGES[1:], np.clip(med_unorm, 0, 2.0)))
    return min(idx, len(_UNORM_COLORS) - 1)


# Black and white text have equal WCAG contrast on a background of this
# relative luminance: darker bins get white badge text, lighter bins black.
_BLACK_TEXT_MIN_LUMINANCE = (1.05 * 0.05) ** 0.5 - 0.05   # 0.179


def _relative_luminance(color) -> float:
    """WCAG 2 relative luminance of a matplotlib colour."""
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
               for c in to_rgb(color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _is_dark(bi: int) -> bool:
    """True when bin `bi` needs white badge text.

    Read from the bin colour so the rule follows _UNORM_COLORS: on batlow,
    white on the teal and navy bins (3, 4) and black on the pink, salmon and
    olive bins (0-2), at least 5.2:1 everywhere.
    """
    return bi >= 0 and _relative_luminance(_UNORM_COLORS[bi]) < _BLACK_TEXT_MIN_LUMINANCE


def _share_below_parity(vals: pd.Series) -> float:
    """Share (%) of the plotted units with u_norm below parity."""
    return 100.0 * float((vals < PARITY).mean()) if len(vals) else np.nan


# ── Data preparation ─────────────────────────────────────────────────

def _load_grouping(grp_csv: str) -> pd.DataFrame:
    """One grouping row per remapped country code.

    country_groups.csv can repeat a code; the first row is kept, as
    01_country_table does, so ADM0 groups match the country table.
    """
    grp = pd.read_csv(grp_csv)[["wb_a3", "income_group", "urban_group",
                                "kg_dominant_zone"]]
    grp["wb_a3"] = remap_wb_a3(grp["wb_a3"])
    return grp.drop_duplicates("wb_a3")


def _unit_countries(out: pd.DataFrame, level: str) -> pd.Series:
    """Country code of each unit: the UNIT_COUNTRY_COL column 01_projection_vs_observation writes.

    The unit_id prefix is the unit's ISO code, which differs from its country
    for overseas or disputed units (TWN in CHN, GLP in FRA, ALA in FIN, ...)
    and would drop them from the main set. It is used only, with a warning,
    for a table without that column.
    """
    if UNIT_COUNTRY_COL in out.columns:
        n_none = int(out[UNIT_COUNTRY_COL].isna().sum())
        if n_none:
            print(f"  [WARN] {level}: {n_none} {level} unit(s) without a "
                  f"{UNIT_COUNTRY_COL} country code are left out")
        return out[UNIT_COUNTRY_COL]
    print(f"  [WARN] {level}: projection-vs-observation table has no {UNIT_COUNTRY_COL} column; "
          f"countries taken from the unit_id prefix (rerun 01_projection_vs_observation for this level)")
    return out["unit_id"].str[:3]


def _prepare_level(df: pd.DataFrame, level: str, grp: pd.DataFrame,
                   main_set_codes: set) -> pd.DataFrame:
    """Main-set units of one ADM level with their country groups.

    Countries come from the wb_a3 column (WB alternate codes such as DRC,
    ROM at every level); they are remapped and kept only for main-set
    countries. A unit is dropped only when it has no
    projected value: a covered unit whose projected median is 0 stays in with
    u_norm = 0, the strongest under-capture, not a coverage gap.
    """
    out = df[df["fcast_baseline"].notna()].copy()
    out["_a3"] = remap_wb_a3(_unit_countries(out, level))
    out = out[out["_a3"].isin(main_set_codes)]
    return out.merge(grp, left_on="_a3", right_on="wb_a3",
                     how="left", suffixes=("", "_grp"))


# ── Reusable figure builder ─────────────────────────────────────────

def build_figure(frames, dim_cfg):
    """Build one 3×4 tiled figure for a given grouping dimension."""
    col_field  = dim_cfg["col_field"]
    col_order  = dim_cfg["col_order"]
    col_labels = dim_cfg["col_labels"]
    suffix     = dim_cfg["suffix"]
    suptitle   = dim_cfg["suptitle"]

    nrows, ncols = len(ADM_LEVELS), len(col_order)
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(DOUBLE_COL, DOUBLE_COL * 0.55),
        gridspec_kw={"hspace": 0.12, "wspace": 0.06,
                     "left": 0.10, "right": 0.86,
                     "top": 0.88, "bottom": 0.10},
    )

    panel_idx = 0
    for ri, level in enumerate(ADM_LEVELS):
        df = frames[level]
        for ci, grp_val in enumerate(col_order):
            ax = axes[ri, ci]
            nature_axes(ax)
            label = chr(ord("a") + panel_idx)
            panel_idx += 1

            subset = df[df[col_field] == grp_val]
            vals = subset["u_norm"].dropna()
            vals = vals[vals.between(0, 3)]

            med = vals.median() if len(vals) > 0 else np.nan
            n = len(vals)
            pct_below = _share_below_parity(vals)
            print(f"    {level} | {grp_val}: median {med:.2f}x, n={n}, "
                  f"{pct_below:.0f}% below parity")

            # Background
            bi = _bin_index(med)
            dark = _is_dark(bi)
            ax.set_facecolor(_UNORM_COLORS[bi] if bi >= 0 else "#f0f0f0")

            # Violin + box composite (nature_violin_box)
            nature_violin_box(ax, vals, x=0.5, width_v=0.65, width_b=0.18,
                              median_color=NAT_BLUE, line_color=NAT_BLACK)

            # Reference line
            ax.axhline(1.0, color=NAT_BLACK, linewidth=0.6,
                       linestyle="--", alpha=0.5, zorder=3)

            # Badges
            tc = "white" if dark else NAT_BLACK
            # Tile letter (a-l)
            ax.text(0.05, 0.95, label, transform=ax.transAxes,
                    fontsize=6, va="top", color=tc,
                    zorder=10)

            if n > 0:
                ax.text(0.95, 0.95, f"{med:.2f}×",
                        transform=ax.transAxes, fontsize=7,
                        color=tc,
                        ha="right", va="top", zorder=10)
                ax.text(0.95, 0.82, f"{pct_below:.0f}% <1×",
                        transform=ax.transAxes, fontsize=5.5,
                        color=tc, ha="right", va="top", zorder=10)
                n_str = f"n={n/1000:.1f}k" if n >= 1000 else f"n={n}"
                ax.text(0.05, 0.05, n_str,
                        transform=ax.transAxes, fontsize=5,
                        color=tc, ha="left", va="bottom", zorder=10)
            else:
                ax.text(0.5, 0.5, "NO DATA", transform=ax.transAxes,
                        ha="center", va="center", fontsize=7,
                        color="#999999")

            # Axis formatting
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.6)
            ax.set_xticks([])
            ax.set_yticks([0, 0.5, 1.0, 1.5])
            if ci == ncols - 1:
                ax.yaxis.tick_right()
                ax.set_yticklabels(["0", "0.5", "1.0", "1.5"],
                                   fontsize=5.5)
            else:
                ax.set_yticklabels([])

    # Column headers (individual category labels — close to axes)
    for ci, cl in enumerate(col_labels):
        axes[0, ci].annotate(
            cl, xy=(0.5, 1.08), xycoords="axes fraction",
            ha="center", va="bottom", fontsize=7,
            linespacing=1.1)

    # Row headers (individual ADM scale labels — close to axes)
    for ri, al in enumerate(ADM_LABELS):
        axes[ri, 0].annotate(
            al, xy=(-0.18, 0.5), xycoords="axes fraction",
            ha="center", va="center", fontsize=7,
            rotation=90, linespacing=1.15)

    # ── Super-headers with separator lines ──────────────────────────
    # Column super-header above the individual labels; row super-header on
    # the left, with a separator line bracketing the grid.
    bbox_tl = axes[0, 0].get_position()
    bbox_tr = axes[0, -1].get_position()
    bbox_bl = axes[-1, 0].get_position()

    if suptitle:
        x_left  = bbox_tl.x0
        x_right = bbox_tr.x1
        x_mid   = (x_left + x_right) / 2
        y_underline_col   = bbox_tl.y1 + 0.055
        y_superlabel_col  = y_underline_col + 0.018
        fig.add_artist(Line2D(
            [x_left, x_right], [y_underline_col, y_underline_col],
            color="#000000", linewidth=0.6,
            transform=fig.transFigure))
        fig.text(x_mid, y_superlabel_col, suptitle,
                 ha="center", va="bottom", fontsize=7)

    # Row super-header ("Administrative scale")
    y_top_row    = bbox_tl.y1
    y_bottom_row = bbox_bl.y0
    y_mid_row    = (y_top_row + y_bottom_row) / 2
    x_underline_row   = bbox_tl.x0 - 0.060
    x_superlabel_row  = x_underline_row - 0.020
    fig.add_artist(Line2D(
        [x_underline_row, x_underline_row],
        [y_bottom_row, y_top_row],
        color="#000000", linewidth=0.6,
        transform=fig.transFigure))
    fig.text(x_superlabel_row, y_mid_row, "Administrative scale",
             ha="center", va="center", fontsize=7,
             rotation=90)

    # Y-label (right, axis units)
    fig.text(0.935, 0.5, "Projected / observed urban land fraction",
             fontsize=7, va="center", ha="center", rotation=-90)

    # ── Bottom legend: median projected/observed colour bins.
    median_handles = [
        Patch(facecolor=_UNORM_COLORS[i], edgecolor="#666666",
              linewidth=0.3, label=_UNORM_LABELS[i])
        for i in range(len(_UNORM_COLORS))
    ]
    bottom_legend(fig, median_handles, ncol=5, y=0.01,
                  title="Median projected / observed urban land fraction",
                  handlelength=1.4, columnspacing=1.2)

    # save_fig writes the PDF and PNG of a .pdf name (SI 13/14/15 outputs).
    from urban_land_projections.figstyle._style import save_fig
    panel_letter, section = suffix.split("_", 1)
    si_number_by_panel = {"a": 13, "b": 14, "c": 15}
    si_num = si_number_by_panel[panel_letter]
    base = f"si{si_num:02d}_admin_level_{section}"
    save_fig(fig, f"{base}.pdf", is_si=True)


# ── Main ─────────────────────────────────────────────────────────────

def main():
    apply_nature_style()

    print("=" * 70)
    print("Supplementary Figs. 13-15 --- Projection bias from country to district")
    print("=" * 70, flush=True)

    # Load grouping (all three dimensions), one row per remapped code
    grp_csv = os.path.join(_OUT, "02_groupings",
                           "country_groups.csv")
    grp = _load_grouping(grp_csv)
    print(f"  Grouping: {len(grp)} countries")

    # Main analysis set (N=177) for every row. Loader option "B" is named
    # explicitly: the scope-aware load_paper_countries() returns the full
    # coverage set (option "A") under PAPER_SCOPE=si.
    main_set_codes = set(remap_wb_a3(pd.Series(sorted(load_canonical_countries("B")))))

    # Load the projection-vs-observation tables and merge all grouping fields
    frames = {}
    for level in ADM_LEVELS:
        csv_path = os.path.join(COMPARISON_DIR,
                                f"{level.lower()}_projection_vs_observation.csv")
        df = _prepare_level(pd.read_csv(csv_path), level, grp, main_set_codes)
        frames[level] = df
        n_matched = df["income_group"].notna().sum()
        n_zero = int((df["fcast_baseline"] == 0).sum())
        print(f"  {level}: {len(df)} units in {df['_a3'].nunique()} main-set "
              f"countries, {n_matched} with grouping, {n_zero} with a zero "
              f"projection (kept, u_norm = 0)")

    grouped = frames["ADM0"].dropna(
        subset=["income_group", "urban_group", "kg_dominant_zone"])
    missing = sorted(main_set_codes - set(grouped["_a3"]))
    if missing:
        raise ValueError(f"ADM0 row lacks {len(missing)} main-set countries "
                         f"(no ADM0 row or no group): {missing}")

    # Build one figure per dimension
    for dim_name, dim_cfg in DIMENSIONS.items():
        print(f"\n  Building the figure for {dim_name} ...")
        build_figure(frames, dim_cfg)

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
