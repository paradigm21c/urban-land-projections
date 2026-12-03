"""
Figure 1 — Observed and projected urban land trajectories across country groups (SSP2).

Reads the group trajectories written by 05_country_comparison/02_group_trajectories.py
for SSP2, the scenario used in Figs 1 and 3. The same grid under SSP3 is
Supplementary Fig. 7 (si07_ssp3_trajectories).

Background = 4 batlow colours (navy, green, olive, salmon) binned by
|relative bias| of the 2020 projection (<30, 30-40, 40-50, >50 %); the
upper-right value is that bias.

Y-axis: urban land fraction (%), not WB urban population share. Each line is
the median, across satellite products (observed) or projection families
(projected), of that product's or family's land-area-weighted urban land
fraction for the countries in an income × urbanization-stage cell; shading is
the interquartile range. All panels share a 0-4% y-axis.
"""
import matplotlib
matplotlib.use("Agg")

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import (BoundaryNorm, LinearSegmentedColormap,
                               ListedColormap, to_rgb)
from matplotlib.font_manager import FontProperties
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.textpath import TextPath
from matplotlib.transforms import ScaledTranslation
import matplotlib.patheffects as pe

from urban_land_projections.figstyle._style import (apply_nature_style, DOUBLE_COL, DPI, nature_axes)
from urban_land_projections.paths import fig_dir, ensure_dir
from urban_land_projections import pipeline_config as cfg
from urban_land_projections.pipeline_config import OBS_END_YEAR

OUT = str(cfg.OUT_ROOT)
CONV_DIR = os.path.join(OUT, "05_country_comparison")

INCOME_ORDER = ["Low_income", "LowerMiddle_income", "UpperMiddle_income", "High_income"]
INCOME_LABELS = ["Low", "Lower-middle", "Upper-middle", "High"]
URBAN_ORDER = ["High_urban", "UpperMid_urban", "LowerMid_urban", "Low_urban"]
URBAN_LABELS = ["High", "Upper-middle", "Lower-middle", "Low"]

# Nature color-blind safe palette (doi:10.1038/nmeth.1618)
NAT_BLUE       = "#0072B2"
NAT_SKYBLUE    = "#56B4E9"
NAT_VERMILLION = "#D55E00"
NAT_ORANGE     = "#E69F00"
NAT_BLACK      = "#000000"

OBS_COLOR     = NAT_BLUE
FCT_COLOR     = NAT_VERMILLION
OBS_IQR_COLOR = "#B5DFF5"   # light sky blue (tint of #56B4E9)
FCT_IQR_COLOR = "#EAAF80"   # light vermillion (tint of #D55E00)

# ── Discrete batlow from ScientificColorMaps (Crameri 2018) ──
try:
    import cmcrameri  # noqa: F401
    _batlow_full = plt.get_cmap("cmc.batlow")
except ImportError:
    try:
        _batlow_full = plt.get_cmap("batlow")
    except ValueError:
        _batlow_full = LinearSegmentedColormap.from_list(
            "batlow_approx",
            ["#011959", "#0E4B6E", "#38836E", "#7CB950", "#C8D439",
             "#F5E663", "#FABA39", "#F07E2B", "#C4451C", "#8B1A1A"],
            N=256,
        )

# Batlow position per bias bin, best → worst: navy, green, olive, salmon.
# Adjacent bins differ by CIEDE2000 ≥ 15.8 in normal, deuteranope and
# protanope vision (Machado 2009, severity 1); text keeps ≥ 5.9:1 (white
# on navy and green, black on olive and salmon).
BIAS_BATLOW = [0.10, 0.33, 0.55, 0.78]
BASELINE_BAND_ALPHA = 0.25   # baseline band = white wash over the panel
Y_MAX = 4.0                  # fixed y-axis top (urban land fraction, %)
X_WINDOW = (1985, 2055)
LEGEND_FS = 6.0              # text in the legend panel (a), as the Fig 4 key
OVERFLOW_MS = 4.0            # off-scale arrowhead size (pt)
OVERFLOW_FS = 6              # off-scale peak label (pt)
# Top corners kept clear of off-scale markers (axes fraction): the panel
# letter and n at top left, the bias value at top right.
LETTER_ZONE_RIGHT = 0.12
BADGE_ZONE_LEFT = 0.75
# Legend-panel layout (axes fraction)
LEGEND_TOP = 0.79
BIAS_HEADER_TOP = 0.41
CBAR_RECT = [0.04, 0.115, 0.92, 0.065]   # x0, y0, width, height

# Base grid on a 183 × 131.8 mm page; _grid_geometry() trims the header
# margins from it and returns the final page size and grid fractions.
FIG_H_RATIO = 0.72
BASE_GRID_KW = {"hspace": 0.08, "wspace": 0.06, "left": 0.095, "right": 0.925,
                "top": 0.90, "bottom": 0.085}
HEADER_FS = 7
HEADER_RULE_LW = 0.6         # pt, "Income" / "Urbanization stage" rules
# Header gaps, mm between inked edges: super-label → rule, rule → group
# labels, group labels → panels (same targets as Fig 4).
GAP_SUPER_RULE_MM = 1.0
GAP_RULE_LABEL_MM = 1.0
GAP_LABEL_PANEL_MM = 1.5
# Outer margins, mm to the ink: page left edge → "Urbanization stage",
# page top → "Income".
MARGIN_LEFT_MM = 3.03
MARGIN_TOP_MM = 1.23
MM = 1 / 25.4                # inches per mm
PT = 1 / 72                  # inches per pt


def _rel_luminance(color) -> float:
    """WCAG 2 relative luminance of a matplotlib colour."""
    c = np.asarray(to_rgb(color), dtype=float)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])


def _contrast(c1, c2) -> float:
    """WCAG 2 contrast ratio between two colours (1–21)."""
    lo, hi = sorted([_rel_luminance(c1), _rel_luminance(c2)])
    return (hi + 0.05) / (lo + 0.05)


# Bins by |bias %|: <30, 30-40, 40-50, >50. Bins are closed on the upper
# edge (searchsorted side="left"), so |bias| = 40 exactly (panel f) falls
# in 30-40.
_BIAS_EDGES = [0, 30, 40, 50, 200]
_DEV_COLORS = [_batlow_full(p) for p in BIAS_BATLOW]
_DEV_LABELS = ["< 30%", "30–40%", "40–50%", "> 50%"]

OVERLAP_YEAR = 2020

# Variant "main": the five SSP2 projection families with a 2020 value (CHEN, GAO, HE, HOU, LI).
# Variant "continuous" (Supplementary Fig. 8): GAO and HE only; HUANG has 2050 values only.
# Set VARIANT externally or call main("continuous"); "grouping_2021" is Supplementary Fig. 4.
VARIANT = "main"


def _variant_config(variant: str):
    """Return (traj_csv_name, diag_csv_name, out_basename,
    title_suffix, print_banner) for a variant."""
    if variant == "continuous":
        return (
            "group_trajectories_continuous.csv",
            "group_summary_continuous.csv",
            "si08_continuous_fig1",
            "  (continuous-only projection families: GAO/HE)",
            "Supplementary Fig 8 --- Trajectory grid (continuous-only families)",
        )
    if variant == "grouping_2021":
        return (
            "group_trajectories_grouping2021.csv",
            "group_summary_grouping2021.csv",
            "si04_grouping_vintage_2021",
            "  (2021-vintage WB income + urban classification)",
            "Supplementary Fig 4 --- Trajectory grid (2021 grouping sensitivity)",
        )
    return (
        "group_trajectories.csv",
        "group_summary.csv",
        "fig01_group_trajectories",
        "",
        "Figure 1 --- Trajectory grid (SSP2)",
    )


def _bin_index(bias_pct: float) -> int:
    """Map |bias %| to discrete bin index (0 .. len(_DEV_COLORS)-1)."""
    if np.isnan(bias_pct):
        return -1
    dev = abs(bias_pct)
    idx = np.searchsorted(_BIAS_EDGES[1:], np.clip(dev, 0, 200))
    return min(idx, len(_DEV_COLORS) - 1)


def _panel_face(bi: int):
    """Panel background for bias bin `bi` (light grey when undefined)."""
    return _DEV_COLORS[bi] if bi >= 0 else "#f0f0f0"


def _is_dark(bi: int) -> bool:
    """Return True if panel background needs white (not black) text/lines.

    Picks whichever of white/black text has the higher WCAG contrast on
    the bin colour: white on navy and green, black on olive and salmon.
    """
    face = _panel_face(bi)
    return _contrast(face, "white") > _contrast(face, "black")


def _mark_overflow(ax, series: pd.DataFrame, color, text_color) -> None:
    """Arrowhead where a median line leaves the top of the fixed y-axis.

    The arrowhead tip touches the top spine at the x where the median
    first crosses Y_MAX inside X_WINDOW; the small number next to it is the
    median's peak in that window. Only the median is checked: an IQR band
    running off-axis is not marked. Markers keep clear of the panel letter
    and the bias value in the top corners.
    """
    vis = series[series["year"].between(*X_WINDOW)]
    if vis.empty or vis["median"].max() <= Y_MAX:
        return
    years = vis["year"].to_numpy(dtype=float)
    med = vis["median"].to_numpy(dtype=float)
    span = X_WINDOW[1] - X_WINDOW[0]
    k = int(np.argmax(med > Y_MAX))
    if k == 0:
        # Off-scale from its first visible year, so there is no crossing:
        # put the arrowhead just clear of the panel letter if the line is
        # still off-scale there.
        x_clear = X_WINDOW[0] + LETTER_ZONE_RIGHT * span
        still_off = np.interp(x_clear, years, med) > Y_MAX
        x_exit = max(years[0], x_clear) if still_off else years[0]
    else:
        frac = (Y_MAX - med[k - 1]) / (med[k] - med[k - 1])
        x_exit = years[k - 1] + frac * (years[k] - years[k - 1])
    # '^' is centred on its anchor: shift down by half its size so the
    # tip sits on the spine instead of poking into the row above.
    tip_shift = ScaledTranslation(0, -OVERFLOW_MS / 2 / 72,
                                  ax.figure.dpi_scale_trans)
    ax.plot([x_exit], [Y_MAX], marker="^", markersize=OVERFLOW_MS,
            color=color, markeredgecolor="white", markeredgewidth=0.4,
            linestyle="none", transform=ax.transData + tip_shift,
            clip_on=False, zorder=12)

    # Peak label right of the arrowhead, or left of it when it would run
    # into the bias value at top right.
    label = f"{vis['median'].max():.1f}%"
    offset = OVERFLOW_MS / 2 + 1.5                        # pt
    ax_width = ax.get_position().width * ax.figure.get_figwidth() * 72
    label_width = TextPath((0, 0), label, size=OVERFLOW_FS,
                           prop=FontProperties()).get_extents().width
    right_end = (x_exit - X_WINDOW[0]) / span + (offset + label_width) / ax_width
    on_right = right_end <= BADGE_ZONE_LEFT
    ax.annotate(label, xy=(x_exit, Y_MAX),
                xytext=(offset if on_right else -offset, -0.8),
                textcoords="offset points",
                ha="left" if on_right else "right", va="top",
                fontsize=OVERFLOW_FS, color=text_color, zorder=12)


def _minus(v: float) -> str:
    """Integer tick label with a true minus sign."""
    return f"{v:.0f}".replace("-", "−")


def _draw_bias_key(fig, legend_ax, biases) -> None:
    """Bias key in the legend panel, below the line legend.

    Discrete horizontal colour bar (BoundaryNorm on the bin edges, equal-
    width bins, ticks only at the inner edges). The bar is drawn on the
    signed scale (−50 … −30) so a reader can match the upper-right value
    of a panel to its background directly. Its top bin (≥ −30) is open-
    ended, so a positive bias in the first |bias| bin sits in it (SI 8
    panel b, +7 %). Only a positive bias in a higher |bias| bin, whose
    colour the signed bar shows below −30, makes the key fall back to
    |bias|.
    """
    is_signed = all(b <= 0 or _bin_index(b) == 0 for b in biases)
    edges = np.asarray(_BIAS_EDGES, dtype=float)
    colors = list(_DEV_COLORS)
    if is_signed:
        edges, colors = -edges[::-1], colors[::-1]
        header = "Relative bias of 2020 projection\n(%; value at upper right)"
    else:
        header = "|Relative bias| of 2020 projection\n(%; value at upper right)"
    legend_ax.text(
        0.04, BIAS_HEADER_TOP, header,
        transform=legend_ax.transAxes, ha="left", va="top",
        fontsize=LEGEND_FS, color=NAT_BLACK, linespacing=1.15)

    inner = edges[1:-1]
    cmap = ListedColormap(colors)
    cax = legend_ax.inset_axes(CBAR_RECT)
    cb = fig.colorbar(
        ScalarMappable(norm=BoundaryNorm(edges, cmap.N), cmap=cmap),
        cax=cax, orientation="horizontal", spacing="uniform",
        ticks=inner)
    cb.set_ticklabels([_minus(t) for t in inner])
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=6, length=2.0, width=0.4, pad=1.0)
    cb.outline.set_linewidth(0.4)


def _ink_y(text: str, size: float = HEADER_FS) -> tuple[float, float]:
    """Glyph ink extent (bottom, top) in pt relative to the baseline."""
    ext = TextPath((0, 0), text, size=size, prop=FontProperties()).get_extents()
    return ext.y0, ext.y1


def _grid_geometry() -> dict:
    """Page size, grid fractions and header anchors.

    Builds the two header stacks outward from the panels in inches, using
    glyph ink extents so each gap holds between inked edges. The page is
    183 mm wide with fixed outer margins: the left header stack sets where
    the four (equal) columns start, the column gap stays that of the base
    grid, and the top header stack sets the page height above the panels
    (panels, bottom margin and the y-axis label keep their base positions).
    """
    width, height0 = DOUBLE_COL, DOUBLE_COL * FIG_H_RATIO
    spine = plt.rcParams["axes.linewidth"] * PT / 2    # frame ink overhang
    rule = HEADER_RULE_LW * PT
    us_y0, us_y1 = _ink_y("Urbanization stage")
    row_ink = [_ink_y(t) for t in URBAN_LABELS]
    row_y0, row_y1 = min(r[0] for r in row_ink), max(r[1] for r in row_ink)
    inc_y0, inc_y1 = _ink_y("Income")
    col_ink = [_ink_y(t) for t in INCOME_LABELS]
    col_y0, col_y1 = min(c[0] for c in col_ink), max(c[1] for c in col_ink)

    # Left stack, inches from the page's left edge. The labels are rotated
    # 90°, so glyph tops face left and descenders face right.
    us_x = MARGIN_LEFT_MM * MM + us_y1 * PT
    vrule_x = us_x - us_y0 * PT + GAP_SUPER_RULE_MM * MM + rule / 2
    row_x = vrule_x + rule / 2 + GAP_RULE_LABEL_MM * MM + row_y1 * PT
    grid_left = row_x - row_y0 * PT + GAP_LABEL_PANEL_MM * MM + spine

    # Top stack, inches down from the page's top edge.
    inc_y = MARGIN_TOP_MM * MM + inc_y1 * PT
    hrule_y = inc_y - inc_y0 * PT + GAP_SUPER_RULE_MM * MM + rule / 2
    col_y = hrule_y + rule / 2 + GAP_RULE_LABEL_MM * MM + col_y1 * PT
    grid_top = col_y - col_y0 * PT + GAP_LABEL_PANEL_MM * MM + spine

    base = BASE_GRID_KW
    panel_top = base["top"] * height0           # inches above page bottom
    height = panel_top + grid_top
    ncols = len(INCOME_ORDER)
    base_span = (base["right"] - base["left"]) * width
    col_gap = base["wspace"] * base_span / (ncols + (ncols - 1) * base["wspace"])
    col_width = (base["right"] * width - grid_left - (ncols - 1) * col_gap) / ncols
    grid_kw = {**base,
               "left": grid_left / width,
               "wspace": col_gap / col_width,
               "top": panel_top / height,
               "bottom": base["bottom"] * height0 / height}
    return {"figsize": (width, height), "grid_kw": grid_kw,
            "us_x": us_x / width, "vrule_x": vrule_x / width,
            "row_x": row_x / width,
            "inc_y": 1 - inc_y / height, "hrule_y": 1 - hrule_y / height,
            "col_y": 1 - col_y / height,
            "year_y": 0.02 * height0 / height,
            "ylabel_y": 0.5 * height0 / height}


def _place_headers(fig, axes, geo: dict) -> None:
    """Two-level headers: group labels next to the panels, then a rule,
    then the super-label ("Income" over the columns, "Urbanization stage"
    left of the rows). Text sits on glyph baselines at the anchors
    computed by _grid_geometry()."""
    for ci, il in enumerate(INCOME_LABELS):
        axes[0, ci].annotate(
            il, xy=(0.5, geo["col_y"]),
            xycoords=("axes fraction", "figure fraction"),
            ha="center", va="baseline", fontsize=HEADER_FS)
    for ri, ul in enumerate(URBAN_LABELS):
        axes[ri, 0].annotate(
            ul, xy=(geo["row_x"], 0.5),
            xycoords=("figure fraction", "axes fraction"),
            ha="center", va="baseline", fontsize=HEADER_FS,
            rotation=90, rotation_mode="anchor")

    grid_top = axes[0, 0].get_position().y1
    grid_bottom = axes[-1, 0].get_position().y0
    grid_left = axes[0, 0].get_position().x0
    grid_right = axes[0, -1].get_position().x1
    fig.add_artist(Line2D(
        [grid_left, grid_right], [geo["hrule_y"], geo["hrule_y"]],
        color="#000000", linewidth=HEADER_RULE_LW,
        transform=fig.transFigure))
    fig.text((grid_left + grid_right) / 2, geo["inc_y"], "Income",
             ha="center", va="baseline", fontsize=HEADER_FS)
    fig.add_artist(Line2D(
        [geo["vrule_x"], geo["vrule_x"]], [grid_bottom, grid_top],
        color="#000000", linewidth=HEADER_RULE_LW,
        transform=fig.transFigure))
    fig.text(geo["us_x"], (grid_top + grid_bottom) / 2, "Urbanization stage",
             ha="center", va="baseline", fontsize=HEADER_FS,
             rotation=90, rotation_mode="anchor")


def _draw_panel(ax, label, ig, ug, df_traj, bias_map, n_map,
                is_legend_tile, is_last_row, is_last_col) -> None:
    """One (income × urbanization-stage) panel: coloured background,
    baseline band, observed and projected trajectories, badges, ticks."""
    nature_axes(ax)

    # ── Solid batlow background from the 2020 bias class ──
    bias = bias_map.get((ig, ug), np.nan)
    bi = _bin_index(bias)
    is_dark = _is_dark(bi)
    face = _panel_face(bi)
    ax.set_facecolor(face)

    # ── Baseline band: cfg.BASELINE_YEARS (2018-2020) ──
    # Not drawn on the legend tile (a), where it would cut through the key.
    if not is_legend_tile:
        ax.axvspan(min(cfg.BASELINE_YEARS), max(cfg.BASELINE_YEARS),
                   color="white", alpha=BASELINE_BAND_ALPHA, linewidth=0,
                   zorder=1)

    # ── Trajectories with white halo for contrast ─────
    line_pe = [pe.Stroke(linewidth=2.0, foreground="white", alpha=0.9),
               pe.Normal()]
    cur = df_traj[
        (df_traj["income_group"] == ig) & (df_traj["urban_group"] == ug)
        & (df_traj["source"] == "CURRENT")
    ].sort_values("year")
    fut = df_traj[
        (df_traj["income_group"] == ig) & (df_traj["urban_group"] == ug)
        & (df_traj["source"] == "FUTURE")
    ].sort_values("year")

    if len(cur) > 0:
        ax.fill_between(cur["year"], cur["q25"], cur["q75"],
                        color=OBS_IQR_COLOR, alpha=0.85, linewidth=0, zorder=2)
        ax.plot(cur["year"], cur["median"], color=OBS_COLOR,
                linewidth=1.0, zorder=4, path_effects=line_pe)
    if len(fut) > 0:
        ax.fill_between(fut["year"], fut["q25"], fut["q75"],
                        color=FCT_IQR_COLOR, alpha=0.85, linewidth=0, zorder=2)
        ax.plot(fut["year"], fut["median"], color=FCT_COLOR,
                linewidth=1.0, linestyle="--", zorder=4, path_effects=line_pe)

    # ── Country count + badge ────────────────────────
    n_c = n_map.get((ig, ug), 0)

    if n_c == 0:
        ax.set_title("", fontsize=6, pad=4)
        # Panel a is empty (Low income x High urban) and holds the key.
        if is_legend_tile:
            ax.set_facecolor("white")
            for spine in ax.spines.values():
                spine.set_edgecolor("#cccccc")
                spine.set_linewidth(0.4)
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.text(0.5, 0.5, "NO DATA", transform=ax.transAxes,
                    ha="center", va="center", fontsize=7,
                    color=NAT_BLACK)
    else:
        ax.set_title("", fontsize=6, pad=4)
        text_color = "white" if is_dark else NAT_BLACK

        # Bias badge (top-right); true minus sign (U+2212) so it
        # matches the colour-bar tick labels in panel a.
        if np.isfinite(bias):
            ax.text(0.97, 0.94,
                    f"{bias:+.0f}%".replace("-", "−"),
                    transform=ax.transAxes, fontsize=7,
                    color=text_color,
                    ha="right", va="top", zorder=10)

        # Country count (top-left, below panel label)
        ax.text(0.03, 0.83, f"$n$={n_c}",
                transform=ax.transAxes, fontsize=5,
                color=text_color, ha="left", va="top",
                zorder=10)

        # Arrowhead and peak value where a median leaves the 0-4% y-axis
        # (panel o: observed 6.9%).
        _mark_overflow(ax, cur, OBS_COLOR, text_color)
        _mark_overflow(ax, fut, FCT_COLOR, text_color)

    # Panel label — pushed to the top of the z-order so it paints
    # over any trajectory bands crossing the upper-left corner.
    # Nature spec: 8 pt bold.
    label_color = "white" if is_dark else NAT_BLACK
    halo_color = NAT_BLACK if is_dark else "white"
    ax.text(0.03, 0.95, label, transform=ax.transAxes,
            fontsize=8, fontweight="bold", va="top",
            color=label_color, zorder=100)

    ax.set_xlim(*X_WINDOW)
    ax.set_ylim(0, Y_MAX)
    # No "4" label: it would collide with the "0" of the row above.
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xticks([1990, 2000, 2010, 2020, 2030, 2040, 2050])
    ax.tick_params(axis="both", labelsize=6)
    # y-ticks on right side, labels only on rightmost column
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    if is_last_row:
        ax.set_xticklabels(["'90", "'00", "'10", "'20", "'30", "'40", "'50"],
                           fontsize=6)
    else:
        ax.set_xticklabels([])
    if not is_last_col:
        ax.tick_params(axis="y", labelright=False)


def _draw_legend_panel(fig, legend_ax, biases, fct_name: str) -> None:
    """Key in the empty panel a: line/IQR legend, then the bias colour bar."""
    legend_ax.set_facecolor("white")

    for spine in legend_ax.spines.values():
        spine.set_edgecolor("#C7C7C7")
        spine.set_linewidth(0.4)

    legend_ax.set_xticks([])
    legend_ax.set_yticks([])
    legend_ax.tick_params(length=0)

    # The note shares the top line with the panel label "a".
    legend_ax.text(
        0.97, 0.95,
        "No countries ($n$ = 0)",
        transform=legend_ax.transAxes,
        ha="right", va="top",
        fontsize=LEGEND_FS, color=NAT_BLACK
    )

    # One entry per series, median line drawn over its IQR band: four
    # separate spelled-out entries do not fit the panel width at LEGEND_FS.
    traj_handles = [
        (Patch(facecolor=OBS_IQR_COLOR, edgecolor="none"),
         Line2D([0], [0], color=OBS_COLOR, linewidth=1.2)),
        (Patch(facecolor=FCT_IQR_COLOR, edgecolor="none"),
         Line2D([0], [0], color=FCT_COLOR, linewidth=1.2, linestyle="--")),
        Patch(facecolor="#EEEEEE", edgecolor="#888888", linewidth=0.5),
    ]
    traj_labels = ["Observed median and IQR",
                   f"{fct_name} median and IQR",
                   "Baseline period"]

    # The only legend() call on panel a; the bias key is a colour bar.
    legend_ax.legend(
        handles=traj_handles,
        labels=traj_labels,
        handler_map={tuple: HandlerTuple(ndivide=1)},
        loc="upper left",
        bbox_to_anchor=(0.04, LEGEND_TOP),
        fontsize=LEGEND_FS,
        frameon=False,
        handlelength=1.6,
        handleheight=0.9,
        handletextpad=0.45,
        labelspacing=0.30,
        borderaxespad=0.0,
        borderpad=0.0,
    )

    _draw_bias_key(fig, legend_ax, biases)


def render_grid(df_traj: pd.DataFrame, bias_map: dict, n_map: dict,
                out_dir: str, out_basename: str,
                fct_name: str = "Projected") -> None:
    """Draw the 4 × 4 income × urbanization-stage trajectory grid and save
    it as PDF and PNG. Shared by Fig 1 (SSP2) and SI 7 (SSP3); `fct_name`
    names the projected series in the key."""
    nrows, ncols = len(URBAN_ORDER), len(INCOME_ORDER)
    geo = _grid_geometry()
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=geo["figsize"],
        sharex=False, sharey=False,
        gridspec_kw=geo["grid_kw"],
    )

    panel_idx = 0
    for ri, ug in enumerate(URBAN_ORDER):
        for ci, ig in enumerate(INCOME_ORDER):
            label = chr(ord("a") + panel_idx)
            panel_idx += 1
            _draw_panel(axes[ri, ci], label, ig, ug, df_traj, bias_map, n_map,
                        is_legend_tile=(ri == 0 and ci == 0),
                        is_last_row=(ri == nrows - 1),
                        is_last_col=(ci == ncols - 1))

    _place_headers(fig, axes, geo)

    # ── Shared axis labels ───────────────────────────────────
    fig.supxlabel("Year", fontsize=7, y=geo["year_y"])
    fig.supylabel("Urban land fraction (%)", fontsize=7, x=0.965,
                  y=geo["ylabel_y"])

    # ── Key in empty panel a ──
    _draw_legend_panel(fig, axes[0, 0], list(bias_map.values()), fct_name)

    # ── Save ─────────────────────────────────────────────────
    ensure_dir(out_dir)
    for ext in ["pdf", "png"]:
        out_path = os.path.join(out_dir, f"{out_basename}.{ext}")
        # No bbox_inches="tight": it would crop the page below the fixed
        # 183 mm width. Layout comes from the gridspec_kw margins above.
        fig.savefig(out_path, dpi=DPI, facecolor="white")
        print(f"  Saved: {out_path}")
    plt.close(fig)


def main(variant: str | None = None):
    apply_nature_style()

    variant = variant or VARIANT
    (traj_name, diag_name, out_basename, _title_tail, banner) = (
        _variant_config(variant)
    )

    print("=" * 70)
    print(banner)
    print("=" * 70, flush=True)

    # ── Load 02_group_trajectories data ─────────────────────────────────────
    traj_csv = os.path.join(CONV_DIR, traj_name)
    diag_csv = os.path.join(CONV_DIR, diag_name)

    for p in [traj_csv, diag_csv]:
        if not os.path.isfile(p):
            raise FileNotFoundError(
                f"Required: {p}. Run 05_country_comparison/02_group_trajectories.py first.")

    df_traj = pd.read_csv(traj_csv)
    df_diag = pd.read_csv(diag_csv)

    # These CSVs are group-level (no wb_a3 column); the country filter is
    # applied upstream in 02_group_trajectories.

    # Clip observed series to OBS_END_YEAR (projection series kept intact)
    n_before = len(df_traj)
    df_traj = df_traj[
        (df_traj["source"] != "CURRENT") | (df_traj["year"] <= OBS_END_YEAR)
    ].copy()
    print(f"  Trajectories: {len(df_traj)} rows "
          f"(clipped {n_before - len(df_traj)} CURRENT rows post-{OBS_END_YEAR})")
    print(f"  Diagnostic:   {len(df_diag)} groups")

    # ── Compute bias % from diagnostic CSV ──────────────────
    bias_map = {}
    n_map = {}
    for _, row in df_diag.iterrows():
        ig, ug = row["income_group"], row["urban_group"]
        n_map[(ig, ug)] = int(row["n_countries"])
        obs = row["obs_2020_pct"]
        fct = row["forecast_2020_pct"]
        if pd.notna(obs) and pd.notna(fct) and obs > 0:
            bias_map[(ig, ug)] = (fct - obs) / obs * 100.0

    for (ig, ug), b in sorted(bias_map.items()):
        print(f"    {ig:25s} x {ug:18s}  bias={b:+.0f}%  "
              f"n={n_map[(ig,ug)]}")

    render_grid(df_traj, bias_map, n_map, fig_dir(), out_basename)
    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
