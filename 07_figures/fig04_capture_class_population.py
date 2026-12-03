"""
Figure 4 — Population distribution of projection capture classes by 2050.

Same 4×4 income × urbanization-stage grid as fig01.  Each cell (a–p) shows the
urban residents of one income group × urbanization stage in 2020 and 2050
as two full-width bars, split into the three projection-capture classes
(severe < 50%, moderate 50–80%, adequate ≥ 80% of the observation-based
urban land area); every class segment of at least 14% carries its share. The cell
header gives the population-weighted mean capture ratio (u_norm) in 2020
and 2050, "captures X% → Y%". Panel a holds no country and carries the
key. The margins pool the cells in 2050 urban residents
(billion): q by income group, r by urbanization stage, s all countries
(own scale). A black tick marks the 2020 severe-class value.

Urban population = UN WPP 2024 Medium variant population × World Bank 2024
urban population share. 2050 u_norm is projected using observed and
projected slopes from adm0_projection_vs_observation.csv (linear extrapolation to
2050: 31 years from the 2018-2020 observed anchor, 30 years from the 2020
projected baseline).
"""
import matplotlib
matplotlib.use("Agg")

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.textpath import TextPath

from urban_land_projections.figstyle._style import (apply_nature_style, DOUBLE_COL, DPI, nature_axes,
                    INCOME_ORDER, URBAN_ORDER)

# Cell labels as in fig01; the super-headers "Income" and "Urbanization
# stage" carry the context.
INCOME_LABELS = ["Low", "Lower-middle", "Upper-middle", "High"]
URBAN_LABELS  = ["High", "Upper-middle", "Lower-middle", "Low"]
from urban_land_projections.paths import _OUT, COMPARISON_DIR, ensure_dir
from urban_land_projections.paths import fig_dir
from urban_land_projections import pipeline_config as cfg

NAT_BLACK = "#000000"

SEV_KEYS   = ["severe", "moderate", "adequate"]
SEV_COLORS = ["#D55E00", "#E69F00", "#C9CED6"]   # adequate = light grey
SEV_LEGEND = ["<50% (severe)", "50–80% (moderate)", "≥80% (adequate)"]
SEV_BINS   = [0.0, 0.5, 0.8, 999]

BG_COLOR = "#f7f7f7"
ALL_BG = "#E3E8EF"   # panel s: all countries pooled

# UN WPP 2024 Medium variant — independent of SSP framework (avoids circular validation)
UN_WPP_CSV = cfg.aux_path("12_Auxdata", "09_Population", "UN_WPP", "wpp2024_pop_2020_2050.csv")

# ── Variant "main": five families with a 2020 value; "continuous"
#    (Supplementary Fig. 1): GAO and HE ──
# Override externally via: fig04_capture_class_population.VARIANT = "continuous"
VARIANT = "main"

def _variant_config(variant: str):
    """Return (anchor_csv_name, output_suffix, label) for variant."""
    if variant == "continuous":
        return (
            "adm0_projection_vs_observation_continuous.csv",
            "__continuous",
            "CONTINUOUS (GAO/HE)",
        )
    return ("adm0_projection_vs_observation.csv", "", "MAIN 2010-2020 Theil-Sen")


def _classify(series):
    out = pd.cut(series, bins=SEV_BINS, labels=SEV_KEYS,
                 right=False, include_lowest=True)
    return out.fillna("adequate")


def _project_2050(df):
    """Return a copy of `df` with obs_2050, fct_2050 and u_norm_2050.

    Linear extrapolation to 2050. The observed anchor (obs_baseline) is the
    BASELINE_YEARS mean, centred on 2019, so it is extrapolated
    OBS_YEARS_TO_TARGET (31) years; the projected baseline is its 2020 value,
    extrapolated FCAST_YEARS_TO_TARGET (30) years. Both 2050
    values are clipped at 0, and u_norm_2050 is NaN when obs_2050 is 0.
    """
    out = df.copy()
    out["obs_2050"] = (out["obs_baseline"]
                       + out["slope_obs"] * cfg.OBS_YEARS_TO_TARGET).clip(lower=0)
    out["fct_2050"] = (out["fcast_baseline"]
                       + out["slope_fut"] * cfg.FCAST_YEARS_TO_TARGET).clip(lower=0)
    out["u_norm_2050"] = np.where(
        out["obs_2050"] > 0, out["fct_2050"] / out["obs_2050"], np.nan)
    return out


def _main_set_anchor(anchor_csv):
    """Projection-vs-observation rows of the main-analysis-set countries (N=177).

    Pinned to loader option "B" whatever PAPER_SCOPE says: the SI 1 wrapper
    sets PAPER_SCOPE=si, under which the scope-aware load_paper_countries()
    would return the full coverage set (N=196).
    """
    from urban_land_projections.country_sets import load_canonical_countries
    canonical = load_canonical_countries("B")
    anchor = pd.read_csv(os.path.join(COMPARISON_DIR, anchor_csv))
    anchor = anchor[anchor["wb_a3"].isin(canonical)].copy()
    print(f"  [main set] Anchor rows: {len(anchor)} of the {len(canonical)} "
          f"main-set countries")
    return anchor


def _stakes_inputs():
    """(grouping, wpp, urb, pop_ghs): the tables behind the Fig 4 urban
    population, shared with SI 10.

    grouping = country_groups.csv; wpp = UN WPP 2024 population 2020
    and 2050; urb = WB 2024 urban population share; pop_ghs = GHS-POP 2020
    country totals, the fallback for countries missing from UN WPP (None
    when the file is absent).
    """
    grouping = pd.read_csv(os.path.join(
        _OUT, "02_groupings", "country_groups.csv"))
    # UN WPP 2024: independent population projection (avoids SSP circularity)
    wpp = pd.read_csv(UN_WPP_CSV)  # columns: iso3, pop_2020, pop_2050
    urb_csv = os.path.join(str(cfg.GROUPING_DIR), "income_urbanization_groups_2024.csv")
    urb = pd.read_csv(urb_csv)[["CountryCode", "UrbPct_2024"]]
    pop_ghs_path = os.path.join(_OUT, "03_country_series", "adm0_pop_2020.csv")
    pop_ghs = (pd.read_csv(pop_ghs_path)[["wb_a3", "pop_total"]]
               if os.path.isfile(pop_ghs_path) else None)
    return grouping, wpp, urb, pop_ghs


def _stakes_frame(anchor, grouping, wpp, urb, pop_ghs=None):
    """One row per country with an income group and a population: urban
    population in 2020 and 2050 and the capture class in both years.

    sev_2020 classifies u_norm and sev_2050 the 2050 capture ratio
    (_project_2050); severe = below 0.5. SI 10 reuses this frame so its
    severe class is the Fig 4 class.
    """
    grp = grouping[["wb_a3", "income_group", "urban_group", "CountryName"]]
    # Dedup grouping CSV (some countries have multi-zone rows)
    grp = grp.drop_duplicates("wb_a3")

    # Remap anchor codes (ADO/DRC/ROM/TMP/WBG) → ISO3 (AND/COD/ROU/TLS/PSE)
    # BEFORE any merge, since both grouping CSV and UN WPP key on ISO3.
    # Without this remap, four countries (AND, COD, ROU, TLS) silently drop
    # from the merges.
    ANCHOR_TO_WB = {"ADO": "AND", "DRC": "COD", "ROM": "ROU",
                    "TMP": "TLS", "WBG": "PSE"}
    anchor = anchor.copy()
    anchor["_iso3"] = anchor["wb_a3"].map(ANCHOR_TO_WB).fillna(anchor["wb_a3"])

    # Grouping merge on ISO3 key (grp.wb_a3 stores ISO3 codes)
    df = anchor.merge(grp.rename(columns={"wb_a3": "_iso3"}),
                      on="_iso3", how="left")

    # UN WPP merge on the same ISO3 key
    df = df.merge(wpp, left_on="_iso3", right_on="iso3", how="left")
    df.drop(columns=["_iso3", "iso3"], inplace=True)

    # Urban population: WPP total pop × WB urban population share
    urb_df = urb[["CountryCode", "UrbPct_2024"]].rename(
        columns={"CountryCode": "_cc", "UrbPct_2024": "urb_pct"})
    df["_cc"] = df["wb_a3"].map(ANCHOR_TO_WB).fillna(df["wb_a3"])
    df = df.merge(urb_df, on="_cc", how="left")
    df.drop(columns=["_cc"], inplace=True)
    df["urb_pct"] = df["urb_pct"].fillna(50.0)

    df["urban_pop_2020"] = df["pop_2020"] * df["urb_pct"] / 100
    df["urban_pop_2050"] = df["pop_2050"] * df["urb_pct"] / 100

    # Fall back to GHS-POP for countries missing from UN WPP
    if pop_ghs is not None:
        df = df.merge(pop_ghs, on="wb_a3", how="left")
        df["pop_2020"] = df["pop_2020"].fillna(df["pop_total"])
        df["pop_2050"] = df["pop_2050"].fillna(df["pop_total"])
        df["urban_pop_2020"] = df["urban_pop_2020"].fillna(
            df["pop_total"] * df["urb_pct"] / 100)
        df["urban_pop_2050"] = df["urban_pop_2050"].fillna(
            df["pop_total"] * df["urb_pct"] / 100)

    df = df[df.income_group.notna() & df.pop_2020.notna()].copy()
    # Drop any remaining duplicates introduced by left merges
    df = df.drop_duplicates("wb_a3").copy()

    # Project u_norm to 2050
    df = _project_2050(df)

    df["sev_2020"] = _classify(df["u_norm"])
    df["sev_2050"] = _classify(df["u_norm_2050"])
    return df


# ── Layout (mm) ──────────────────────────────────────────────────────
MM = 1 / 25.4   # inches per mm
# Cell data units: bars 0.18 thick with a 0.06 gap around y = 0.5 (2020
# above, 2050 below). A cell is CELL_H_MM tall at CELL_UNIT_MM per data
# unit, cut at the bottom so the 2050 bar sits BAR_CLEAR_MM above the axis.
CELL_BAR_H, CELL_BAR_GAP = 0.18, 0.06
Y_2050 = 0.5 - CELL_BAR_GAP / 2 - CELL_BAR_H / 2
CELL_UNIT_MM = 22.0 / (1 - 0.21)
CELL_H_MM, ROW_GAP_MM, BAR_CLEAR_MM = 17.4, 4.5, 1.05
# The grid's right edge is fixed at 136.1 mm (four 28 mm cells from
# 17.385 mm, with gaps); the header depth sets the left edge and the four
# columns share the width between, with fixed 2.24 mm gaps (_page_layout).
BASE_LEFT_MM, BASE_CELL_W_MM = 0.095 * 183, 28.0
COL_GAP_MM = 0.08 * BASE_CELL_W_MM
YEAR_GAP_MM = 7.0     # grid right edge to the r and s columns
# Bottom stack under the grid: % axis, q header, q (0-2 B), bottom pad
PCT_AXIS_MM, Q_HEAD_MM, Q_H_MM, BOTTOM_PAD_MM = 8.0, 6.0, 22.0, 7.5
R_W_MM = 22.0         # r and s width; q is as tall
MARGIN_MAX_B = 2.0    # q and r scale (billion)
CORNER_MAX_B = 6.0    # s scale (billion), widened if the total exceeds it
BAND_MM = 10.0        # margin bar thickness
VALUE_PAD_MM = (1.35, 2.79)   # swatch centre, text start past a bar end
VALUE_ABOVE_MM = 1.8          # q values above the bar top
TICK_OVER_MM = 0.8            # 2020 tick overshoot beyond a margin bar
SWATCH_PT = 3.5               # severe swatch in front of each margin value
# Grid headers set by ink gaps (mm), outward from the grid: labels, rule,
# super-label. The page edges sit HEADER_EDGE_MM beyond the outermost ink.
HEADER_GAPS_MM = {"cols_grid": 1.5, "rule_cols": 1.0, "income_rule": 1.0,
                  "rows_grid": 1.5, "rule_rows": 1.0, "stage_rule": 1.0}
HEADER_EDGE_MM = {"top": 1.86, "left": 3.05}
HEADER_RULE_PT = 0.6
GRID_SPINE_PT = 0.5   # nature_axes left spine: half its width lies outside
# Panel-a key, positions in mm from the cell's left and top edges
KEY_HEADER = "Projected urban land area as %\nof observation-based estimate"
KEY_HEADER_X_MM, KEY_HEADER_TOP_MM, KEY_TOP_MM = 1.12, 3.55, 7.8
KEY_FS = 6.0
LABEL_MIN = 0.14   # a class segment of at least this share gets a % label
                   # (compared before rounding)
LABEL_FS = 5       # in-bar % labels
CAPTURES_FS = 6    # "captures X% → Y%" cell header
AXIS_LABEL = "Urban residents (billion)"
CELL_PCT_LABEL = "Urban residents in each class (%)"


def _luminance(hex_color):
    """WCAG relative luminance of a #RRGGBB colour."""
    rgb = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
           for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _text_on(fill):
    """Black text on `fill` when its contrast is at least 4.5:1, else white."""
    return NAT_BLACK if (_luminance(fill) + 0.05) / 0.05 >= 4.5 else "white"


def _draw_bar(ax, sev_fracs, y_center, bar_h):
    """Draw one full-width stacked class bar; every segment of at least
    LABEL_MIN carries its share, centred, black or white by contrast."""
    left = 0.0
    for frac, color in zip(sev_fracs, SEV_COLORS):
        if frac < 0.003:
            left += frac
            continue
        ax.barh(y_center, frac, left=left, height=bar_h,
                color=color, edgecolor="white", linewidth=0.5,
                zorder=4)
        if frac >= LABEL_MIN:
            ax.text(left + frac / 2, y_center, f"{100*frac:.0f}%",
                    ha="center", va="center", fontsize=LABEL_FS,
                    color=_text_on(color), zorder=5)
        left += frac


def _popwt(x, w):
    """Mean of x weighted by w over the finite pairs with w > 0."""
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    return (x[m] * w[m]).sum() / w[m].sum() if m.any() else np.nan


def _cell_fit():
    """The cell's y-limit and the bar shift (data units) that put the 2050
    bar BAR_CLEAR_MM above the axis of a CELL_H_MM cell."""
    cell_y0 = 1 - CELL_H_MM / CELL_UNIT_MM
    shift = cell_y0 + BAR_CLEAR_MM / CELL_UNIT_MM - (Y_2050 - CELL_BAR_H / 2)
    return cell_y0, shift


def _ink_mm(text, size=7):
    """Glyph ink of `text` around its baseline origin in mm: (x0, y0, x1,
    y1), y0 < 0 below the baseline."""
    ext = TextPath((0, 0), text, size=size,
                   prop=FontProperties(size=size)).get_extents()
    return tuple(v * 25.4 / 72 for v in (ext.x0, ext.y0, ext.x1, ext.y1))


def _header_offsets(gaps):
    """Grid headers in mm outward from the grid edge, built from the grid
    by ink gaps: label baseline, rule centre, super-label baseline and the
    depth to the outermost ink. Labels share one baseline; the deepest
    descender sets the gap to the grid, the tallest ascender the gap to
    the rule. Rotated row labels read upward, so their descenders face the
    grid as the column labels' do. The grid's ink edge is the cell fill at
    the top (no top spine) and the left spine on the left."""
    rule = HEADER_RULE_PT * 25.4 / 72
    sides = {"top": (INCOME_LABELS, "Income", 0.0,
                     ("cols_grid", "rule_cols", "income_rule")),
             "left": (URBAN_LABELS, "Urbanization stage",
                      GRID_SPINE_PT * 25.4 / 72 / 2,
                      ("rows_grid", "rule_rows", "stage_rule"))}
    out = {}
    for side, (labels, title, edge, (g_grid, g_rule, g_title)) in sides.items():
        inks = [_ink_mm(label) for label in labels]
        asc, desc = max(i[3] for i in inks), max(-i[1] for i in inks)
        t_ink = _ink_mm(title)
        base = edge + gaps[g_grid] + desc
        rule_c = base + asc + gaps[g_rule] + rule / 2
        title_base = rule_c + rule / 2 + gaps[g_title] - t_ink[1]
        out[side] = {"label": base, "rule": rule_c, "title": title_base,
                     "depth": title_base + t_ink[3]}
    return out


def _page_layout(nrows, ncols):
    """Page size, grid and margin positions (mm) and the gridspec.

    The header depth plus HEADER_EDGE_MM sets the grid's left edge and the
    page top; the width saved against the 17.385 mm left edge widens the
    columns, so the grid's right edge, r and s stay put.
    """
    off = _header_offsets(HEADER_GAPS_MM)
    left = HEADER_EDGE_MM["left"] + off["left"]["depth"]
    top = HEADER_EDGE_MM["top"] + off["top"]["depth"]
    cell_w = BASE_CELL_W_MM + (BASE_LEFT_MM - left) / ncols
    wspace = COL_GAP_MM / cell_w
    width = DOUBLE_COL * 25.4
    grid_w = cell_w * (ncols + (ncols - 1) * wspace)
    grid_bottom = sum([PCT_AXIS_MM, Q_HEAD_MM, Q_H_MM, BOTTOM_PAD_MM])
    height = (top + nrows * CELL_H_MM + (nrows - 1) * ROW_GAP_MM
              + grid_bottom)
    cell_y0, bar_shift = _cell_fit()
    gridspec = {"wspace": wspace, "hspace": ROW_GAP_MM / CELL_H_MM,
                "left": left / width, "right": (left + grid_w) / width,
                "top": 1 - top / height, "bottom": grid_bottom / height}
    return {"gridspec": gridspec, "width": width, "height": height,
            "left": left, "cell_w": cell_w, "grid_w": grid_w,
            "grid_bottom": grid_bottom, "r_x": left + grid_w + YEAR_GAP_MM,
            "q_y": BOTTOM_PAD_MM, "cell_y0": cell_y0, "bar_shift": bar_shift,
            "offsets": off}


def _grid_headers(fig, axes, geom):
    """Column and row labels, the two rules and the "Income" /
    "Urbanization stage" super-labels, placed by baseline at the offsets
    of geom["offsets"]."""
    fw, fh = geom["width"], geom["height"]
    off = geom["offsets"]
    top, left = axes[0, 0].get_position().y1, axes[0, 0].get_position().x0
    right = axes[0, -1].get_position().x1
    bottom = axes[-1, 0].get_position().y0
    text = dict(fontsize=7, ha="center", va="baseline",
                rotation_mode="anchor")
    for ci, label in enumerate(INCOME_LABELS):
        pos = axes[0, ci].get_position()
        fig.text((pos.x0 + pos.x1) / 2, top + off["top"]["label"] / fh,
                 label, **text)
    for ri, label in enumerate(URBAN_LABELS):
        pos = axes[ri, 0].get_position()
        fig.text(left - off["left"]["label"] / fw, (pos.y0 + pos.y1) / 2,
                 label, rotation=90, **text)
    y_rule = top + off["top"]["rule"] / fh
    x_rule = left - off["left"]["rule"] / fw
    for xs, ys in (([left, right], [y_rule, y_rule]),
                   ([x_rule, x_rule], [bottom, top])):
        fig.add_artist(Line2D(xs, ys, color=NAT_BLACK,
                              linewidth=HEADER_RULE_PT,
                              transform=fig.transFigure))
    fig.text((left + right) / 2, top + off["top"]["title"] / fh, "Income",
             **text)
    fig.text(left - off["left"]["title"] / fw, (top + bottom) / 2,
             "Urbanization stage", rotation=90, **text)


def _draw_key(legend_ax, top, cell_w):
    """Panel-a key: "No countries" on the letter's line, a two-line
    header, the three class swatches and the 2020-severe tick."""
    legend_ax.set_facecolor("white")
    for spine in legend_ax.spines.values():
        spine.set_edgecolor("#C7C7C7")
        spine.set_linewidth(0.4)
    legend_ax.text(0.97, top, "No countries", transform=legend_ax.transAxes,
                   ha="right", va="top", fontsize=KEY_FS, color=NAT_BLACK)
    legend_ax.text(KEY_HEADER_X_MM / cell_w, 1 - KEY_HEADER_TOP_MM / CELL_H_MM,
                   KEY_HEADER, transform=legend_ax.transAxes, ha="left",
                   va="top", fontsize=KEY_FS, color=NAT_BLACK, linespacing=1.0)
    handles = [Patch(facecolor=c, edgecolor="none", label=lab)
               for c, lab in zip(SEV_COLORS, SEV_LEGEND)]
    tick_2020 = Line2D([], [], linestyle="none", marker="|", markersize=7,
                       markeredgewidth=0.8, color=NAT_BLACK,
                       label="Severe, 2020")
    legend_ax.legend(
        handles=handles + [tick_2020], loc="upper left",
        bbox_to_anchor=(0.04, 1 - KEY_TOP_MM / CELL_H_MM),
        fontsize=KEY_FS, frameon=False,
        handlelength=1.6, handleheight=0.7,
        handletextpad=0.45, labelspacing=0.10,
        borderaxespad=0.0, borderpad=0.0,
    )


def _draw_cells(axes, df, geom):
    """Cells a–p: the 2020 and 2050 class bars of each income group ×
    urbanization stage with a % label on every segment of >= LABEL_MIN,
    the mean capture ratio 2020 → 2050, the panel letter and, on the
    right column, the years."""
    cell_y0, bar_shift = geom["cell_y0"], geom["bar_shift"]
    # Axes-fraction y of a point that sat at `v` in the uncut cell
    fy = lambda v: 1 - (1 - v) / (1 - cell_y0)
    ncols = len(INCOME_ORDER)
    panel_idx = 0
    for ri, ug in enumerate(URBAN_ORDER):
        for ci, ig in enumerate(INCOME_ORDER):
            ax = axes[ri, ci]
            nature_axes(ax)
            lbl = chr(ord("a") + panel_idx)
            panel_idx += 1

            sub = df[(df.income_group == ig) & (df.urban_group == ug)]
            n_c = len(sub)
            total_pop_20 = sub.urban_pop_2020.sum()
            total_pop_50 = sub.urban_pop_2050.sum()

            ax.set_facecolor(BG_COLOR)
            ax.set_xlim(0, 1)
            ax.set_ylim(cell_y0, 1)
            ax.set_xticks([])
            ax.set_yticks([])

            if ri == 0 and ci == 0:
                # Panel a (Low income × High urban) holds no country and
                # carries the key (_draw_key).
                if n_c:
                    raise ValueError(f"panel a holds {n_c} countries; "
                                     "it must stay empty for the key")
                ax.text(0.04, fy(0.96), lbl, transform=ax.transAxes,
                        fontsize=8, fontweight="bold", va="top",
                        color=NAT_BLACK, zorder=11)
                continue
            if n_c == 0:
                ax.text(0.5, 0.5, "NO DATA", transform=ax.transAxes,
                        ha="center", va="center", fontsize=7,
                        color=NAT_BLACK)
                ax.text(0.04, fy(0.96), lbl, transform=ax.transAxes,
                        fontsize=8, fontweight="bold", va="top",
                        color=NAT_BLACK)
                continue

            # Severity fractions for 2 bars
            # Bar 1: 2020 severity, 2020 urban pop
            fracs_b1 = ([sub[sub.sev_2020 == k].urban_pop_2020.sum() / total_pop_20
                         for k in SEV_KEYS] if total_pop_20 > 0 else [0, 0, 1])
            # Bar 2: 2050 severity, 2050 urban pop
            fracs_b2 = ([sub[sub.sev_2050 == k].urban_pop_2050.sum() / total_pop_50
                         for k in SEV_KEYS] if total_pop_50 > 0 else [0, 0, 1])

            # ── Two bars ─────────────────────────────────
            bar_h = CELL_BAR_H
            gap   = CELL_BAR_GAP
            y_b1  = 0.5 + gap / 2 + bar_h / 2 + bar_shift   # top:    2020
            y_b2  = 0.5 - gap / 2 - bar_h / 2 + bar_shift   # bottom: 2050

            _draw_bar(ax, fracs_b1, y_b1, bar_h)
            _draw_bar(ax, fracs_b2, y_b2, bar_h)

            # ── Thin separator ───────────────────────────
            ax.axhline(0.5 + bar_shift, color="#dddddd", linewidth=0.3,
                       linestyle="-", zorder=2)

            # ── Year labels: only on rightmost column ────
            if ci == ncols - 1:
                ax.text(1.02, y_b1, "2020", transform=ax.transData,
                        fontsize=5.5, color=NAT_BLACK,
                        ha="left", va="center", clip_on=False)
                ax.text(1.02, y_b2, "2050", transform=ax.transData,
                        fontsize=5.5, color=NAT_BLACK,
                        ha="left", va="center", clip_on=False)

            # ── Header: population-weighted mean capture ratio ──
            cap_20 = _popwt(sub.u_norm, sub.urban_pop_2020)
            cap_50 = _popwt(sub.u_norm_2050, sub.urban_pop_2050)
            if np.isfinite(cap_20) and np.isfinite(cap_50):
                ax.text(0.50, fy(0.97),
                        f"captures {100*cap_20:.0f}% → {100*cap_50:.0f}%",
                        transform=ax.transAxes, fontsize=CAPTURES_FS,
                        color=NAT_BLACK, ha="center", va="top", zorder=10)

            # ── Panel letter ──
            ax.text(0.04, fy(0.96), lbl, transform=ax.transAxes,
                    fontsize=8, fontweight="bold", va="top",
                    color=NAT_BLACK, zorder=10)
    return fy


def _class_billions(df, col, order, year):
    """Urban residents (billion) per capture class in `year`, by group."""
    pop, sev = df[f"urban_pop_{year}"], df[f"sev_{year}"]
    return pd.DataFrame.from_dict(
        {key: {k: pop[(df[col] == key) & (sev == k)].sum() / 1e9
               for k in SEV_KEYS} for key in order}, orient="index")


def _stack(ax, pos, row, thick, vertical):
    """One stacked class bar (billion) at `pos`; returns its end."""
    draw = ax.bar if vertical else ax.barh
    end = 0.0
    for k, color in zip(SEV_KEYS, SEV_COLORS):
        if row[k] > 0:
            draw(pos, row[k], thick, end, color=color, edgecolor="white",
                 linewidth=0.4, zorder=3)
        end += row[k]
    return end


def _swatch_value(ax, x_swatch, x_text, y, value):
    """A severe value on white, keyed by a severe swatch."""
    ax.plot(x_swatch, y, marker="s", markersize=SWATCH_PT,
            color=SEV_COLORS[0], linestyle="none", clip_on=False, zorder=5)
    ax.text(x_text, y, f"{value:.2f} B", ha="left", va="center",
            fontsize=6, color=NAT_BLACK, zorder=5, clip_on=False)


def _margin_axis(ax, axis, label):
    """Billion axis of q (y) or r (x): ticks 0, 1, 2 and a label."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if axis == "x":
        ax.set_yticks([])
        ax.set_xticks([0, 1, 2], ["0", "1", "2"])
        ax.set_xlabel(label, fontsize=7, labelpad=2)
    else:
        ax.set_xticks([])
        ax.set_yticks([0, 1, 2], ["0", "1", "2"])
        ax.set_ylabel(label, fontsize=7, labelpad=2, linespacing=1.1)
    ax.tick_params(axis=axis, labelsize=6, length=2.5, width=0.4, pad=1.5)


def _margin_header(fig, geom, x_mm, y, letter, title, va="bottom"):
    """Margin title: 8 pt bold letter, 7 pt text 3.5 mm to its right, on
    y (their bottom, or their baseline with va="baseline")."""
    fw = geom["width"]
    fig.text(x_mm / fw, y, letter, fontsize=8, fontweight="bold",
             va=va, ha="left")
    fig.text((x_mm + 3.5) / fw, y, title, fontsize=7, va=va, ha="left")


def _r_bars(ax_r, axes, stage, geom):
    """r: one 2050 bar per urbanization stage, centred on its row's
    2020-2050 band, with the 2020-severe tick and the severe value."""
    fh = geom["height"]
    mm_per_b = R_W_MM / MARGIN_MAX_B
    lim0, shift = geom["cell_y0"], geom["bar_shift"]
    y0 = axes[-1, -1].get_position().y0
    for ri, key in enumerate(URBAN_ORDER):
        cell_y0 = (axes[ri, -1].get_position().y0 - y0) * fh
        y_mm = cell_y0 + (0.5 + shift - lim0) / (1 - lim0) * CELL_H_MM
        end = _stack(ax_r, y_mm, stage[2050].loc[key], BAND_MM,
                     vertical=False)
        half = BAND_MM / 2 + TICK_OVER_MM
        ax_r.vlines(stage[2020].loc[key, "severe"], y_mm - half,
                    y_mm + half, color=NAT_BLACK, linewidth=0.8, zorder=4)
        _swatch_value(ax_r, end + VALUE_PAD_MM[0] / mm_per_b,
                      end + VALUE_PAD_MM[1] / mm_per_b, y_mm,
                      stage[2050].loc[key, "severe"])


def _q_bars(ax_q, axes, income, geom):
    """q: one 2050 bar per income group, centred under its column, with
    the 2020-severe tick and the severe value above it."""
    fw = geom["width"]
    mm_per_b = R_W_MM / MARGIN_MAX_B
    for ci, key in enumerate(INCOME_ORDER):
        pos = axes[-1, ci].get_position()
        xc = (pos.x0 + pos.x1) / 2 * fw - geom["left"]
        top = _stack(ax_q, xc, income[2050].loc[key], BAND_MM,
                     vertical=True)
        over = BAND_MM / 2 + TICK_OVER_MM
        ax_q.hlines(income[2020].loc[key, "severe"], xc - over, xc + over,
                    color=NAT_BLACK, linewidth=0.8, zorder=4)
        x_swatch = xc - 4.0
        _swatch_value(ax_q, x_swatch, x_swatch + 1.1,
                      top + VALUE_ABOVE_MM / mm_per_b,
                      income[2050].loc[key, "severe"])


def _s_bar(fig, df, geom):
    """s: all countries as one 2050 class bar in billions on its own
    0-s_max scale (CORNER_MAX_B, or the next even billion above the
    total), with the 2020-severe tick and the severe value past the bar
    end, on the All ground under r."""
    fw, fh = geom["width"], geom["height"]
    row = {k: df.loc[df.sev_2050 == k, "urban_pop_2050"].sum() / 1e9
           for k in SEV_KEYS}
    sev_2020 = df.loc[df.sev_2020 == "severe", "urban_pop_2020"].sum() / 1e9
    total = sum(row.values())
    s_max = max(CORNER_MAX_B, 2 * np.ceil(total / 2))
    print(f"  s: total {total:.3f} B, severe 2050 {row['severe']:.3f} B, "
          f"severe 2020 {sev_2020:.3f} B (scale 0-{s_max:.0f} B)")
    ax = fig.add_axes([geom["r_x"] / fw, geom["q_y"] / fh, R_W_MM / fw,
                       Q_H_MM / fh])
    nature_axes(ax)
    ax.set_facecolor(ALL_BG)
    ax.set_ylim(0, Q_H_MM)
    ax.set_xlim(0, s_max)
    mm_per_b = R_W_MM / s_max
    y = Q_H_MM / 2
    end = _stack(ax, y, row, BAND_MM, vertical=False)
    half = BAND_MM / 2 + TICK_OVER_MM
    ax.vlines(sev_2020, y - half, y + half, color=NAT_BLACK, linewidth=0.8,
              zorder=4)
    _swatch_value(ax, end + VALUE_PAD_MM[0] / mm_per_b,
                  end + VALUE_PAD_MM[1] / mm_per_b, y, row["severe"])
    ax.set_yticks([])
    ticks = np.arange(0, s_max + 1, 2)
    ax.set_xticks(ticks, [f"{t:.0f}" for t in ticks])
    ax.tick_params(axis="x", labelsize=6, length=2.5, width=0.4, pad=1.5)
    ax.set_xlabel(AXIS_LABEL, fontsize=7, labelpad=2)
    _margin_header(fig, geom, geom["r_x"], (geom["q_y"] + Q_H_MM + 1.0) / fh,
                   "s", "All countries, 2050")


def _draw_margins(fig, axes, df, geom, col_label_y):
    """q, r and s: the cells pooled in 2050 urban residents (billion). q
    and r share one 0-2 B scale (q as tall as r is wide); s has its own."""
    fw, fh = geom["width"], geom["height"]
    stage = {y: _class_billions(df, "urban_group", URBAN_ORDER, y)
             for y in (2020, 2050)}
    income = {y: _class_billions(df, "income_group", INCOME_ORDER, y)
              for y in (2020, 2050)}
    peak = max(t.sum(axis=1).max() for t in [*stage.values(), *income.values()])
    if peak > MARGIN_MAX_B:
        raise ValueError(f"margin bar {peak:.2f} B exceeds the "
                         f"{MARGIN_MAX_B} B scale")
    for y in (2020, 2050):
        print(f"  severe {y}: r {stage[y].severe.sum():.3f} B, "
              f"q {income[y].severe.sum():.3f} B")
    head_y = (axes[0, 0].get_position().y0
              + col_label_y * axes[0, 0].get_position().height)

    # r: y in mm above the grid bottom; title on the column labels' baseline
    y0, y1 = axes[-1, -1].get_position().y0, axes[0, -1].get_position().y1
    ax_r = fig.add_axes([geom["r_x"] / fw, y0, R_W_MM / fw, y1 - y0])
    ax_r.set_xlim(0, MARGIN_MAX_B)
    ax_r.set_ylim(0, (y1 - y0) * fh)
    _r_bars(ax_r, axes, stage, geom)
    _margin_axis(ax_r, "x", AXIS_LABEL)
    _margin_header(fig, geom, geom["r_x"], head_y, "r",
                   "By urbanization stage, 2050", va="baseline")

    # q: x in mm from the grid's left edge
    ax_q = fig.add_axes([geom["left"] / fw, geom["q_y"] / fh,
                         geom["grid_w"] / fw, Q_H_MM / fh])
    ax_q.set_xlim(0, geom["grid_w"])
    ax_q.set_ylim(0, MARGIN_MAX_B)
    _q_bars(ax_q, axes, income, geom)
    _margin_axis(ax_q, "y", AXIS_LABEL.replace("residents ", "residents\n", 1))
    _margin_header(fig, geom, geom["left"], (geom["q_y"] + Q_H_MM + 1.0) / fh,
                   "q", "By income group, 2050")

    _s_bar(fig, df, geom)


def _figure(df):
    """The 4×4 grid (income × urbanization stage) with its key in panel a,
    the % axis under the bottom row and the q, r and s margins."""
    nrows, ncols = len(URBAN_ORDER), len(INCOME_ORDER)
    geom = _page_layout(nrows, ncols)
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(DOUBLE_COL, geom["height"] * MM),
        gridspec_kw=geom["gridspec"],
    )
    fy = _draw_cells(axes, df, geom)

    # ── Column / row headers (two-level hierarchy, matches fig01)
    _grid_headers(fig, axes, geom)
    _draw_key(axes[0, 0], fy(0.96), geom["cell_w"])

    for ax in axes[-1, :]:
        ax.set_xticks([0, 0.5, 1], ["0", "50", "100"])
        ax.tick_params(axis="x", labelsize=6, length=2.5, width=0.4,
                       pad=1.5)
        # Edge labels inward so "100" and the next cell's "0" never touch
        ticks = ax.get_xticklabels()
        ticks[0].set_ha("left")
        ticks[-1].set_ha("right")
    fig.text((geom["left"] + geom["grid_w"] / 2) / geom["width"],
             (geom["grid_bottom"] - 4.4) / geom["height"],
             CELL_PCT_LABEL, ha="center", va="top", fontsize=7)
    col_label_y = 1 + geom["offsets"]["top"]["label"] / CELL_H_MM
    _draw_margins(fig, axes, df, geom, col_label_y)
    return fig


def main(variant: str | None = None):
    apply_nature_style()

    variant = variant or VARIANT
    anchor_csv, out_suffix, variant_label = _variant_config(variant)

    print("=" * 70)
    print(f"Figure 4 --- Population distribution of projection capture classes [{variant_label}]")
    print("=" * 70, flush=True)

    # ── Load ─────────────────────────────────────────────
    anchor = _main_set_anchor(anchor_csv)
    df = _stakes_frame(anchor, *_stakes_inputs())

    n_wpp = df["pop_2020"].notna().sum()
    print(f"  Countries with a population (UN WPP, GHS-POP fallback): {n_wpp}/{len(df)}")

    print(f"  Countries: {len(df)}")

    # Headline numbers (urban population)
    sev20_u = df[df.sev_2020 == "severe"].urban_pop_2020.sum()
    sev50_u = df[df.sev_2050 == "severe"].urban_pop_2050.sum()
    print(f"  Severe 2020 (urban): {sev20_u/1e9:.2f}B")
    print(f"  Severe 2050 (urban): {sev50_u/1e9:.2f}B")
    print(f"  Severe 2050 countries: {(df.sev_2050 == 'severe').sum()}")

    fig = _figure(df)

    # ── Save ─────────────────────────────────────────────
    # The continuous variant is saved as si01_continuous_fig4 (Fig 4 with
    # continuous families only).
    out_basename = (
        "si01_continuous_fig4" if variant == "continuous"
        else f"fig04_capture_class_population{out_suffix}"
    )
    ensure_dir(fig_dir())
    for ext in ["pdf", "png"]:
        out = os.path.join(fig_dir(), f"{out_basename}.{ext}")
        # No bbox_inches="tight": it would crop the page below the fixed
        # 183 mm width. The layout is set in mm (_page_layout).
        fig.savefig(out, dpi=DPI, facecolor="white")
        print(f"  Saved: {out}")
    plt.close(fig)
    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
