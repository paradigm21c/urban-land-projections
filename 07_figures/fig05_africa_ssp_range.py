"""
Figure 5 — African countries relative to the SSP range.

The figure plots R_c, the SSP-upper-bound ratio: the observation-based 2050
urban land fraction divided by the SSP upper bound (the maximum over
SSP1-SSP5; 1x = top of the SSP range), on a log2 axis. R_c divides by ssp_max
(> 0), so it stays defined where the SSP range is near zero. The above /
within / below class comes from the raw SSP-range test (`_ssp_range_position`).
Renderers: `_panel_a_ratio` / `_panel_b_ratio`.

Dots and map share one class colour key: "above" split at R_c 1.5x and 2x,
"within" grey, "below" blue. Names sit beside their own dots; dots sized by
2050 population. Log2 axis from 0.4x to just past the largest R_c below 8x
(Rwanda), ticks 0.5x-4x; Comoros and Cabo Verde are arrowheads at the axis
end. All keys form one column (Fig 2-style colour key) in the empty upper
left; the dispersion box plot sits above map b in the empty lower right.

Panels
------
a — Dot plot of R_c per African country, sorted descending. Marker
    size scales with projected 2050 population; colour by SSP-range class
    (above, split at R_c 1.5x and 2x; within; below). Countries with a
    near-zero SSP range are ringed.
b — Africa choropleth (inset in panel a) in the same class colours.

Output: fig05_africa_ssp_range.{png,pdf}; si12_continuous_fig5 for the
continuous-only variant.
"""
import matplotlib
matplotlib.use("Agg")

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch, Rectangle

from urban_land_projections.figstyle._style import apply_nature_style, DOUBLE_COL, DPI, nature_axes
from urban_land_projections.paths import fig_dir, ensure_dir
from urban_land_projections.country_sets import load_paper_countries
from urban_land_projections.pipeline_config import aux_path, DEGENERATE_ENVELOPE_EPS

# Range computation and Africa country set come from si02_africa_ssp_range_asymmetry.
from si02_africa_ssp_range_asymmetry import (
    _compute_ssp_range, AFRICA_ISO, NAME,
)

C_BEYOND = "#b71c1c"  # deep red     — above the SSP range (matches fig02)
C_WITHIN = "#8C98A6"  # grey         — within the SSP range
C_BELOW  = "#0072B2"  # blue         — below the SSP range
# Class colours (as Fig 2): red side = above the SSP range, blue side =
# below; "within" is grey (no green, for red-green colour-blind readers).
# "Above" is split into R_c steps 1–1.5×, 1.5–2×, ≥2×.
# (lowest R_c in the step, colour), high → low
C_ABOVE_STEPS = ((2.0, "#b71c1c"), (1.5, "#D6604D"), (1.0, "#F4A582"))
C_MAP_EMPTY_FACE = "#FFFFFF"   # non-African land and African no-data countries
C_MAP_EMPTY_EDGE = "#BDBDBD"


# ── SSP-range position ────────────────────────────────────────────

# SSP range width at or below which the range counts as near zero:
# pipeline_config.DEGENERATE_ENVELOPE_EPS (1e-5), the value 01_country_table
# uses too. Units are urban land fraction (0–1).
# The African SSP range width has median ~0.0007 and p90 ~0.002, well above
# 1e-5, so the threshold catches only the countries where every SSP returns
# the same value (COM and CPV in the main run; the continuous-only SI 12
# variant adds DJI and STP; the run log lists them).


def _ssp_range_position(df):
    """Add `ssp_range_width`, `near_zero_ssp_range`, `ssp_range_status` and
    `lr` (log2 R_c).

    `ssp_range_status ∈ {"beyond", "within", "below"}` comes from the raw
    SSP-range test (Obs vs SSP min/max). Countries whose SSP range width is at
    or below ``DEGENERATE_ENVELOPE_EPS`` keep their status and are flagged
    ``near_zero_ssp_range=True`` (ringed in the figure).
    """
    out = df.copy()
    width = out["ssp_max"] - out["ssp_min"]
    out["ssp_range_width"] = width
    out["near_zero_ssp_range"] = ~(width > DEGENERATE_ENVELOPE_EPS)

    def _status(row):
        if row["obs_2050"] > row["ssp_max"]:
            return "beyond"
        if row["obs_2050"] < row["ssp_min"]:
            return "below"
        return "within"

    out["ssp_range_status"] = out.apply(_status, axis=1)
    # R_c = SSP-upper-bound ratio = observation-based 2050 ÷ SSP upper bound (max SSP1-5).
    # log2 so 0 = at the upper bound (1×), +1 = 2× the upper bound. Used by the
    # ratio panels.
    out["lr"] = np.log2(out["obs_2050"] / out["ssp_max"].where(out["ssp_max"] > 0))
    return out


# ── Ratio-axis panels (main Fig 5): R_c = obs ÷ SSP upper bound ───────
# Log2 axis from 0.4× (no tick) to just past the largest R_c at
# or below 8× (Rwanda, 4.9×; see _axis_end), ticks 0.5×–4×. Ratios above 8×
# (Cabo Verde 9.2× and Comoros 53×, both with a near-zero SSP range) are
# arrowheads at the axis end. Their labels, the axis-end dot's label and the
# below-range countries' labels carry the R_c value.
RX_MIN = float(np.log2(0.4))               # 0.4× (log2)
RX_CAP = 3.0                               # 8×: higher ratios are drawn as arrowheads
RX_TICKS = [-1, 0, 1, 2]
RX_LBL = ["0.5×", "1×", "2×", "4×"]
RX_EDGE_INSET = 0.05                       # arrowhead offset from the axis edge (log2 units)
RX_END_PAD_MM = 1.0                        # axis-end dot edge → axis end

# Direct country labels: each name sits beside its own
# dot, on the left unless a neighbouring dot or an inset is in the way.
LABEL_PT = 6.0                             # country-name font size
LABEL_PAD_PT = 1.5                         # gap between dot edge and its name
LINE_CLEAR_PT = 2.0                        # min gap between a name and the 1× line centre
LABEL_BOX_FRAC = 0.85                      # text-box height used for collision tests
GUIDE_KW = dict(color="#BDBDBD", linewidth=0.25, linestyle=(0, (1, 1.2)),
                zorder=1.5)

# Map extent [lon0, lon1, lat0, lat1]; keeps Cabo Verde and Mauritius in view.
MAP_EXTENT = [-26, 60, -36, 38.5]
# Natural Earth draws Somaliland as its own record (ISO -99); the World Bank
# ADM0 layer used for the analysis counts it as part of Somalia.
NE_ADM0_TO_ISO = {"SOL": "SOM"}


def _msize_pop(pop):
    """Marker size ~ projected 2050 population (sqrt area scaling).

    The floor and intercept keep the smallest islands visible:
        0.4 M → 4.5 pt (floor), 10 M → 5.5, 100 M → 8.1, 300 M → 10.9,
        Nigeria (359 M) → 11.5 (cap).
    """
    if not np.isfinite(pop) or pop <= 0:
        return 4.5
    return float(np.clip(4.3 + 0.38 * np.sqrt(pop / 1e6), 4.5, 11.5))


def _rc_classes():
    """Ordered (key, colour, key label), highest R_c first. Labels follow the
    shared Fig 2/Fig 5 key."""
    return [("above_2", C_ABOVE_STEPS[0][1], "≥2×"),
            ("above_15", C_ABOVE_STEPS[1][1], "1.5–2×"),
            ("above_1", C_ABOVE_STEPS[2][1], "1–1.5×"),
            ("within", C_WITHIN, "Within"),
            ("below", C_BELOW, "Below")]


def _rc_class(status, lr):
    """Colour class of one country: SSP-range status, with 'above' split into
    R_c steps (status comes from the raw range test). Above the range with an
    SSP upper bound of 0 (R_c undefined; the ratio is unbounded) is ≥2×."""
    if status != "beyond":
        return status
    ratio = 2.0 ** lr
    if not np.isfinite(ratio) or ratio >= C_ABOVE_STEPS[0][0]:
        return "above_2"
    if ratio >= C_ABOVE_STEPS[1][0]:
        return "above_15"
    return "above_1"


def _with_rc_class(df):
    """Copy of df with an `rc_class` column (see _rc_class)."""
    out = df.copy()
    out["rc_class"] = [_rc_class(s, v) for s, v in zip(out["ssp_range_status"], out["lr"])]
    return out


def _ratio_tag(ratio):
    if ratio >= 10:
        return f"{ratio:.0f}×"
    if ratio >= 1:
        return f"{ratio:.1f}×"
    return f"{ratio:.2f}×"


def _label_text(row):
    """Country name; rows flagged `tag` by _panel_a_ratio (off-scale
    arrowheads, the below-range countries and the dot that sets the axis end)
    also carry their R_c value."""
    name = NAME.get(row["wb_a3"], row["wb_a3"])
    if row["tag"]:
        return f"{name} ({_ratio_tag(2.0 ** row['lr'])})"
    return name


def _spread_inset(ax_parent, m, rect):
    """Spread inset: R_c of African versus non-African countries. Box = IQR,
    whiskers = 5th-95th percentiles, outliers hidden. Computed from the
    variant's own per-country frame `m` (main analysis set), so the
    continuous-only variant shows its own dispersion. The wider African spread
    is not statistically significant (Fligner and Levene tests,
    Supplementary Table 9), so no statistic is drawn on the figure."""
    from scipy.stats import fligner, iqr, levene
    gg = m[(m["ssp_max"] > 0) & (m["obs_2050"] > 0)].copy()
    gg["lr"] = np.log2(gg["obs_2050"] / gg["ssp_max"])
    is_afr = gg["wb_a3"].isin(AFRICA_ISO)
    afr = gg[is_afr]["lr"].values
    rest = gg[~is_afr]["lr"].values
    afr_all = set(m[m["wb_a3"].isin(AFRICA_ISO)]["wb_a3"])
    dropped = sorted(afr_all - set(gg.loc[is_afr, "wb_a3"]))
    print(f"  [Fig5 inset] African in universe: {len(afr_all)}; plotted: "
          f"{len(afr)}; omitted (no valid projection): {dropped or 'none'}")
    ratio = iqr(afr) / iqr(rest)
    pval = fligner(afr, rest).pvalue
    lev_p = levene(afr, rest, center="mean").pvalue
    sd_ratio = float(np.std(afr, ddof=1) / np.std(rest, ddof=1))
    print(f"  [Fig5 inset] IQR ratio {ratio:.2f}x (Fligner P={pval:.3f}); SD ratio "
          f"{sd_ratio:.2f}x (Levene P={lev_p:.3f}); n={len(afr)} vs "
          f"{len(rest)}; boxes=IQR, whiskers 5-95th pct, outliers omitted.")

    ax = ax_parent.inset_axes(rect)
    bp = ax.boxplot([rest, afr], vert=False, positions=[1.0, 1.62],
                    widths=0.42, whis=(5, 95), patch_artist=True,
                    showfliers=False, medianprops=dict(lw=0.9),
                    boxprops=dict(lw=0.4), whiskerprops=dict(lw=0.5),
                    capprops=dict(lw=0.5))
    # Greyscale pair: the inset shows dispersion, not SSP status; Africa is the
    # darker box.
    for patch, c in zip(bp["boxes"], ["#C8C8C8", "#4D4D4D"]):
        patch.set_facecolor(c); patch.set_alpha(0.7); patch.set_edgecolor(c)
    bp["medians"][0].set_color("#222222")
    bp["medians"][1].set_color("#FFFFFF")
    # 1× reference in neutral dark grey: red is reserved for R_c ≥ 2×.
    ax.axvline(0, color="#333333", lw=0.5, ls="--", zorder=1)
    # Row labels on the right, n on a second line for both groups.
    ax.set_yticks([1.0, 1.62])
    ax.set_yticklabels([f"Non-African\n($n$ = {len(rest)})",
                        f"African\n($n$ = {len(afr)})"],
                       fontsize=5, color="black", linespacing=1.0)
    ax.yaxis.set_ticks_position("right")
    ax.yaxis.set_label_position("right")
    ax.set_xticks([-1, 0, 1, 2])
    ax.set_xticklabels(["0.5×", "1×", "2×", "4×"], fontsize=5)
    ax.set_xlim(-1.15, 2.15)
    ax.set_xlabel(r"$R_{\mathrm{c}}$ ($\times$)", fontsize=5, labelpad=1.5)
    ax.tick_params(length=1.5, pad=1)
    ax.tick_params(axis="y", length=0, pad=2)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.4)
    ax.set_facecolor("white"); ax.patch.set_alpha(0.85)
    return ax


# Keys: one left-aligned column in the empty upper left of panel a, top to
# bottom: the SSP-position colour key (as Fig 2a), the 2050-population key and
# the near-zero SSP range key, with equal gaps.
KEY_PT = 6.0                               # key labels
KEY_TITLE_PT = 6.5                         # block titles
KEY_INK = "#333333"                        # bracket and swatch edges
KEY_SW_MM = (4.2, 2.5)                     # swatch width, height (as Fig 2)
KEY_HEAD_MM = 2.2                          # R_c header row above the strip
KEY_GAP_MM = 3.0                           # ink gap between the column blocks


def _ink_ascent_mm(s, size):
    """Height of the glyph ink of `s` above its baseline (mm)."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    return TextPath((0, 0), s, size=size,
                    prop=FontProperties(size=size)).get_extents().y1 * 25.4 / 72


def _column_key(ax, d, rect, d_all):
    """Colour key, 2050-population key and near-zero key in one left-aligned
    column, drawn top-down in an unframed inset of panel a whose data units
    are millimetres. Class counts come from every country (`d_all`, with
    `rc_class`), the ring count from the drawn rows `d`. Returns the drawn
    artists (used as label-placement obstacles)."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    pos = ax.get_position()
    w_mm = rect[2] * pos.width * fig.get_figwidth() * 25.4
    h_mm = rect[3] * pos.height * fig.get_figheight() * 25.4
    kax = ax.inset_axes(rect)
    kax.set_xlim(0, w_mm)
    kax.set_ylim(0, h_mm)
    kax.axis("off")
    pt_mm = 25.4 / 72.0

    def _text(x, y, s, size=KEY_PT, **kw):
        return kax.text(x, y, s, fontsize=size, color="black", **kw)

    def _width_mm(s, size=KEY_PT):
        probe = kax.text(0, 0, s, fontsize=size, linespacing=1.0)
        w = probe.get_window_extent(renderer).width * 25.4 / fig.dpi
        probe.remove()
        return w

    counts = d_all["rc_class"].value_counts()
    n = {k: int(counts.get(k, 0)) for k, _, _ in _rc_classes()}
    classes = _rc_classes()                    # top → bottom of the strip
    steps = [(k, f"{lbl} ({n[k]})") for k, _, lbl in classes
             if k.startswith("above_")]
    above = f"Above the\nSSP range\n({sum(n[k] for k, _ in steps)})"
    sw, sh = KEY_SW_MM
    step_w = max(_width_mm(s) for _, s in steps)
    x_s = 1.0 + step_w                         # column left edge = 0
    x_step = x_s - 1.0                         # step labels end here
    x_word = x_s + sw + 1.6                    # word labels start here

    # Colour key: strip top to bottom, ≥2× first
    strip_top = h_mm - KEY_HEAD_MM
    y_mid = {}
    for i, (k, c, lbl) in enumerate(classes):
        y0 = strip_top - (i + 1) * sh
        kax.add_patch(Rectangle((x_s, y0), sw, sh, facecolor=c,
                                edgecolor=KEY_INK, linewidth=0.25))
        y_mid[k] = y0 + sh / 2
        if k.startswith("above_"):
            _text(x_step, y_mid[k], f"{lbl} ({n[k]})", ha="right", va="center")
        else:
            _text(x_word, y_mid[k], f"{lbl} ({n[k]})", ha="left", va="center")
    strip_bottom = strip_top - len(classes) * sh
    _text(x_step - step_w / 2, strip_top + 0.1, r"$R_{\mathrm{c}}$",
          ha="center", va="bottom")
    lo = min(y_mid[k] for k, _ in steps) - sh / 2 + 0.3
    hi = max(y_mid[k] for k, _ in steps) + sh / 2 - 0.3
    xb = x_s + sw + 0.9
    kax.plot([xb - 0.5, xb, xb, xb - 0.5], [lo, lo, hi, hi], color=KEY_INK,
             linewidth=0.5, solid_joinstyle="miter")
    _text(x_word, (lo + hi) / 2, above, ha="left", va="center", linespacing=1.0)

    # 2050 population: title, then circles stacked 10 → 300 M
    title = "2050 population"
    y = strip_bottom - KEY_GAP_MM - _ink_ascent_mm(title, KEY_TITLE_PT)
    _text(0, y, title, size=KEY_TITLE_PT, ha="left", va="baseline")
    sizes = [(p, _msize_pop(p * 1e6)) for p in (10, 100, 300)]
    r_max = max(ms for _, ms in sizes) / 2 * pt_mm
    y -= 1.0 + 0.5                             # baseline → top of the first row
    for p, ms in sizes:
        r = max(ms / 2 * pt_mm, 1.1)           # at least one text line high
        kax.plot(r_max, y - r, marker="o", markersize=ms, color="#888888",
                 markeredgecolor="white", markeredgewidth=0.4, linewidth=0)
        _text(2 * r_max + 0.8, y - r, f"{p} M", ha="left", va="center")
        y_ink_bottom = y - r - ms / 2 * pt_mm   # circle centre minus radius
        y -= 2 * r + 0.9

    # Near-zero SSP range: title, then the ringed dot
    title = "Near-zero SSP range"
    y = y_ink_bottom - KEY_GAP_MM - _ink_ascent_mm(title, KEY_TITLE_PT)
    _text(0, y, title, size=KEY_TITLE_PT, ha="left", va="baseline")
    ring_ms, dot_ms = 7.0, 4.5
    r = ring_ms / 2 * pt_mm
    y_ring = y - 1.0 - 0.5 - r
    for ms, kw in ((dot_ms, dict(color="#888888", markeredgecolor="white",
                                 markeredgewidth=0.4)),
                   (ring_ms, dict(markerfacecolor="none",
                                  markeredgecolor="#222222",
                                  markeredgewidth=0.5))):
        kax.plot(r + 0.1, y_ring, marker="o", markersize=ms, linewidth=0, **kw)
    _text(2 * r + 0.9, y_ring, f"({int(d['near_zero_ssp_range'].sum())})",
          ha="left", va="center")
    return list(kax.texts) + list(kax.patches) + list(kax.lines)


def _axis_end(ax, d):
    """Right axis limit (log2): the largest R_c at or below RX_CAP plus that
    dot's radius and RX_END_PAD_MM. Solves
    end - lr = (r + pad) * (end - RX_MIN) / width for `end`."""
    on = d[d["lr"] <= RX_CAP]
    row = on.loc[on["lr"].idxmax()]
    r_pt = _msize_pop(row.get("pop_2050", np.nan)) / 2 + 0.2   # + white edge
    if row["near_zero_ssp_range"]:
        r_pt = (_msize_pop(row.get("pop_2050", np.nan)) + 2.5) / 2 + 0.25
    fig = ax.figure
    w_mm = ax.get_position().width * fig.get_figwidth() * 25.4
    k = (r_pt * 25.4 / 72 + RX_END_PAD_MM) / w_mm
    end = (row["lr"] - k * RX_MIN) / (1 - k)
    print(f"  [Fig5 axis] axis end {2 ** end:.2f}× set by {row['wb_a3']} "
          f"(R_c {2 ** row['lr']:.3f}×, dot radius {r_pt * 25.4 / 72:.2f} mm)")
    return end


def _panel_a_ratio(ax, df):
    """Dot plot of R_c, one row per country (sorted high → low), coloured by
    the shared class key. Countries whose R_c is undefined (SSP upper bound 0;
    Comoros and São Tomé in the continuous-only SI variant) are counted in the
    key but not drawn. Returns the drawn rows, sorted, and the dot geometry
    [(x, y, radius_pt)] for label placement."""
    nature_axes(ax)
    ax.spines["left"].set_visible(False)
    d = _with_rc_class(df)
    d = d[np.isfinite(d["lr"])].sort_values("lr", ascending=False)
    d = d.reset_index(drop=True)
    colours = {k: c for k, c, _ in _rc_classes()}
    x_max = _axis_end(ax, d)
    d["tag"] = (d["lr"] > x_max) | (d["lr"] < RX_MIN) | (d["ssp_range_status"] == "below")
    # the dot that sets the axis end also carries its value
    d.loc[d["lr"] == d.loc[d["lr"] <= x_max, "lr"].max(), "tag"] = True
    ax.set_xlim(RX_MIN, x_max)
    ax.set_ylim(-0.5, len(d) - 0.5)
    ax.invert_yaxis()
    ax.set_yticks([])
    ax.axvline(0, color="#333333", lw=0.7, zorder=2)          # 1× upper bound
    dots = []
    for i, row in d.iterrows():
        c = colours[row["rc_class"]]
        m = _msize_pop(row.get("pop_2050", np.nan))
        lr = row["lr"]
        if lr > x_max or lr < RX_MIN:                          # off-scale arrowhead
            xp = x_max - RX_EDGE_INSET if lr > x_max else RX_MIN + RX_EDGE_INSET
            ax.plot(xp, i, marker=">" if lr > x_max else "<", markersize=m,
                    color=c, markeredgecolor="#222222", markeredgewidth=0.3,
                    linewidth=0, zorder=4, clip_on=False)
        else:
            xp = lr
            ax.plot(xp, i, marker="o", markersize=m, color=c,
                    markeredgecolor="white", markeredgewidth=0.4,
                    linewidth=0, zorder=4)
        radius = m / 2
        if row["near_zero_ssp_range"]:                               # near-zero range
            ax.plot(xp, i, marker="o", markerfacecolor="none",
                    markeredgecolor="#222222", markeredgewidth=0.5,
                    markersize=m + 2.5, linewidth=0, zorder=5, clip_on=False)
            radius = (m + 2.5) / 2 + 0.25
        dots.append((xp, i, radius))
    # only the ticks inside the axis: set_xticks would widen the view to 4×
    # when the axis ends below it (continuous-only SI variant)
    ticks = [(t, s) for t, s in zip(RX_TICKS, RX_LBL) if RX_MIN <= t <= x_max]
    ax.set_xticks([t for t, _ in ticks])
    ax.set_xticklabels([s for _, s in ticks])
    ax.set_xlabel(r"SSP-upper-bound ratio, $R_{\mathrm{c}}$  ($\times$, log$_2$ scale)")
    ax.annotate(r"SSP upper bound ($R_{\mathrm{c}}$=1)", xy=(0, -0.6),
                xytext=(2, 0), textcoords="offset points", fontsize=7,
                color="black", ha="left", va="bottom",
                annotation_clip=False)
    ax.text(-0.022, 1.005, "a", transform=ax.transAxes, fontsize=8,
            fontweight="bold", ha="left", va="top")
    return d, dots


def _box_hits_circle(box, cx, cy, r):
    x0, y0, x1, y1 = box
    nx, ny = min(max(cx, x0), x1), min(max(cy, y0), y1)
    return (nx - cx) ** 2 + (ny - cy) ** 2 < r * r


def _boxes_overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _artist_boxes(artists, renderer):
    """Display-space (x0, y0, x1, y1) of each artist, tick labels included."""
    out = []
    for a in artists:
        # plain axes: include tick labels; map (GeoAxes) and legends: frame
        bb = (a.get_tightbbox(renderer)
              if getattr(a, "name", "") == "rectilinear"
              else a.get_window_extent(renderer))
        out.append((bb.x0, bb.y0, bb.x1, bb.y1))
    return out


def _label_dots(ax, d, dots, obstacles):
    """Write each country name beside its own dot.

    Below-range countries go right of the dot (they sit at the left axis
    edge). Others go left of the dot by default; right of the dot when the left side is
    blocked by another dot or an obstacle (inset, map, legend) or would cross
    the R_c = 1 line. If neither side is clean, a side that only crosses the
    line is used and the line is broken behind the text; failing that, the
    name is pushed left past the blocker and joined to its dot by a faint
    dotted guide. Returns {side: [country, ...]}."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pt = fig.dpi / 72.0
    xy = ax.transData.transform([(x, y) for x, y, _ in dots])
    rad = np.array([r for _, _, r in dots]) * pt
    pad = LABEL_PAD_PT * pt
    blocked = _artist_boxes(obstacles, renderer)
    ax_box = ax.get_window_extent(renderer)
    x_line = ax.transData.transform((0, 0))[0]
    clear = LINE_CLEAR_PT * pt
    to_data = ax.transData.inverted()
    placed, sides = [], {"left": [], "right": [], "guide": []}

    def _hits(box, i):
        hit_dots = [j for j in range(len(dots))
                    if j != i and _box_hits_circle(box, xy[j][0], xy[j][1], rad[j])]
        hit_boxes = [b for b in blocked + placed if _boxes_overlap(box, b)]
        return hit_dots, hit_boxes

    for i, row in d.iterrows():
        text = _label_text(row)
        probe = ax.text(0, 0, text, fontsize=LABEL_PT)
        bb = probe.get_window_extent(renderer)
        probe.remove()
        w, h = bb.width, LABEL_BOX_FRAC * bb.height
        cx, cy, r = xy[i][0], xy[i][1], rad[i]
        left = (cx - r - pad - w, cy - h / 2, cx - r - pad, cy + h / 2)
        right = (cx + r + pad, cy - h / 2, cx + r + pad + w, cy + h / 2)
        box = side = None
        for allow_cross in (False, True):
            sides_order = ((right, "right"), (left, "left")) \
                if row["ssp_range_status"] == "below" else ((left, "left"), (right, "right"))
            for cand, cand_side in sides_order:
                fits = cand[0] >= ax_box.x0 and cand[2] <= ax_box.x1
                crosses = cand[0] - clear < x_line < cand[2] + clear
                if fits and not any(_hits(cand, i)) and (allow_cross or not crosses):
                    box, side = cand, cand_side
                    break
            if box is not None:
                break
        if box is None:
            box, side = left, "guide"
            for _ in range(20):
                hit_dots, hit_boxes = _hits(box, i)
                if not hit_dots and not hit_boxes:
                    break
                x_right = min([xy[j][0] - rad[j] - pad for j in hit_dots]
                              + [b[0] - pad for b in hit_boxes])
                box = (x_right - w, box[1], x_right, box[3])
        placed.append(box)
        sides[side].append(row["wb_a3"])
        if side == "right":
            off, ha = (box[0] - cx) / pt, "left"
        else:
            off, ha = (box[2] - cx) / pt, "right"
        ax.annotate(text, xy=(dots[i][0], dots[i][1]), xytext=(off, 0),
                    textcoords="offset points", fontsize=LABEL_PT,
                    ha=ha, va="center", zorder=3, annotation_clip=False)
        if side == "guide":
            (gx0, gy), (gx1, _) = to_data.transform(
                [(box[2] + 0.5 * pt, cy), (cx - r, cy)])
            ax.plot([gx0, gx1], [gy, gy], **GUIDE_KW)
        if box[0] - clear < x_line < box[2] + clear:          # break the 1× line
            (lx0, ly0), (lx1, ly1) = to_data.transform(
                [(x_line - 1.2 * pt, cy - h / 2), (x_line + 1.2 * pt, cy + h / 2)])
            ax.add_patch(Rectangle((lx0, ly0), lx1 - lx0, ly1 - ly0,
                                   facecolor="white", edgecolor="none",
                                   zorder=2.5))
    print(f"  [Fig5 labels] left: {len(sides['left'])}  right: "
          f"{len(sides['right'])} {sides['right']}  guide: {sides['guide']}")
    return sides


def _report_label_overlaps(ax, dots, obstacles):
    """Self-check after layout: count name labels that touch another label,
    another country's dot, or an inset/legend (prints; never raises)."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pt = fig.dpi / 72.0
    xy = ax.transData.transform([(x, y) for x, y, _ in dots])
    rad = np.array([r for _, _, r in dots]) * pt
    labels = [t for t in ax.texts if t.get_fontsize() == LABEL_PT
              and t.get_zorder() == 3]
    boxes = []
    for t in labels:
        bb = t.get_window_extent(renderer)
        shrink = (1 - LABEL_BOX_FRAC) / 2 * bb.height
        boxes.append((bb.x0, bb.y0 + shrink, bb.x1, bb.y1 - shrink))
    own = {id(t): i for i, t in enumerate(labels)}
    blocked = _artist_boxes(obstacles, renderer)
    issues = []
    for k, (t, box) in enumerate(zip(labels, boxes)):
        i = own[id(t)]
        for j in range(len(dots)):
            if j != i and _box_hits_circle(box, xy[j][0], xy[j][1], rad[j]):
                issues.append(f"{t.get_text()!r} x dot#{j}")
        for k2 in range(k + 1, len(boxes)):
            if _boxes_overlap(box, boxes[k2]):
                issues.append(f"{t.get_text()!r} x {labels[k2].get_text()!r}")
        for b in blocked:
            if _boxes_overlap(box, b):
                issues.append(f"{t.get_text()!r} x inset/legend")
    print(f"  [Fig5 label check] {len(labels)} labels; overlaps: "
          f"{issues if issues else 'none'}")


def _report_block_overlaps(ax, blocks):
    """Self-check: do the key, box plot and map footprints touch each other,
    or any dot? (prints; never raises)"""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    hulls = {}
    for name, artists in blocks.items():
        b = np.array(_artist_boxes(artists, renderer))
        hulls[name] = (b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max())
    names = list(hulls)
    hits = [f"{a} x {b}" for i, a in enumerate(names) for b in names[i + 1:]
            if _boxes_overlap(hulls[a], hulls[b])]
    mm = 25.4 / fig.dpi
    for name in ("key", "map", "box plot"):
        if name in hulls:
            h = hulls[name]
            print(f"  [Fig5 {name}] {(h[2] - h[0]) * mm:.1f} x "
                  f"{(h[3] - h[1]) * mm:.1f} mm")
    if "box plot" in hulls and "map" in hulls:
        bp, mp = hulls["box plot"], hulls["map"]
        if bp[1] >= mp[3]:
            print(f"  [Fig5 box plot] {(bp[1] - mp[3]) * mm:.1f} mm above the "
                  f"map frame; right edge offset {(mp[2] - bp[2]) * mm:.1f} mm")
    print(f"  [Fig5 block check] overlaps: {hits if hits else 'none'}")


def _ne_iso(attrs):
    """ISO3 of a Natural Earth admin-0 record, matched to the analysis units."""
    iso = attrs.get("ISO_A3", "")
    if iso in ("", "-99"):
        iso = attrs.get("ISO_A3_EH", "")
    if iso in ("", "-99"):
        adm = attrs.get("ADM0_A3", "")
        iso = NE_ADM0_TO_ISO.get(adm, adm)
    return iso


def _panel_b_ratio(ax, df):
    """Africa map in the panel-a class colours (one colour key for both
    panels). Non-African land and African countries without data
    are white with a light grey edge."""
    import cartopy.crs as ccrs
    import cartopy.io.shapereader as shpreader
    ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
    reader = shpreader.Reader(shpreader.natural_earth(
        resolution="50m", category="cultural", name="admin_0_countries"))
    colours = {k: c for k, c, _ in _rc_classes()}
    d = _with_rc_class(df)
    fill = dict(zip(d["wb_a3"], d["rc_class"].map(colours)))
    lon0, lon1, lat0, lat1 = MAP_EXTENT
    for rec in reader.records():
        bx0, by0, bx1, by1 = rec.bounds
        if bx1 < lon0 or bx0 > lon1 or by1 < lat0 or by0 > lat1:
            continue
        iso = _ne_iso(rec.attributes)
        if iso in fill and iso in AFRICA_ISO:
            style = dict(facecolor=fill[iso], edgecolor="#666666", zorder=3)
        else:
            style = dict(facecolor=C_MAP_EMPTY_FACE, edgecolor=C_MAP_EMPTY_EDGE,
                         zorder=2)
        ax.add_geometries([rec.geometry], ccrs.PlateCarree(), linewidth=0.3,
                          **style)
    ax.spines["geo"].set_linewidth(0.4)
    ax.spines["geo"].set_edgecolor("#666666")
    ax.text(0.02, 0.97, "b", transform=ax.transAxes, fontsize=8,
            fontweight="bold", ha="left", va="top",
            bbox=dict(boxstyle="square,pad=0.15", facecolor="white",
                      edgecolor="none", alpha=0.9))


# Panel geometry for the main R_c figure, in panel-a axes fractions.
# Dots run from upper right to lower left, leaving an empty
# upper-left and an empty lower-right triangle: the key column sits in the
# upper left; the dispersion box plot directly above map b in the lower
# right, right-aligned with the map frame.
RATIO_MARGINS = dict(left=0.03, right=0.99, top=0.965, bottom=0.075)
KEY_RECT = [0.02, 0.55, 0.27, 0.42]     # key column, top left, left of R_c = 1
MAP_RECT = [0.652, 0.01, 0.348, 0.46]   # map b, ≈61 mm wide, lower right
SPREAD_RECT = [0.66, 0.50, 0.255, 0.095]  # box-plot size; position set later
SPREAD_GAP_MM = 3.5                     # box plot (labels incl.) → map


def _shift_inset(inset, dx_px, dy_px):
    """Move an inset axes by (dx, dy) display pixels; it keeps its size."""
    fig = inset.figure
    pos = inset.get_position()
    inset.set_axes_locator(None)
    inset.set_position([pos.x0 + dx_px / fig.bbox.width,
                        pos.y0 + dy_px / fig.bbox.height, pos.width, pos.height])


def _place_above(inset, anchor, gap_mm):
    """Move `inset` so that its outline including tick labels ends at the right
    edge of `anchor`'s frame and sits `gap_mm` above it."""
    fig = inset.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tight = inset.get_tightbbox(renderer)
    frame = anchor.get_window_extent(renderer)
    _shift_inset(inset, frame.x1 - tight.x1,
                 frame.y1 + gap_mm / 25.4 * fig.dpi - tight.y0)


def _layout_ratio(ax_a, africa, m, with_spread):
    """Main Fig 5: panel a dot plot, key column, dispersion box plot, map b
    and the country labels."""
    import cartopy.crs as ccrs
    fig = ax_a.figure
    fig.subplots_adjust(**RATIO_MARGINS)
    d, dots = _panel_a_ratio(ax_a, africa)
    key = _column_key(ax_a, d, KEY_RECT, _with_rc_class(africa))
    ax_map = ax_a.inset_axes(MAP_RECT, projection=ccrs.PlateCarree())
    ax_map.set_anchor("SE")
    _panel_b_ratio(ax_map, africa)
    blocks = {"key": key, "map": [ax_map]}
    if with_spread:
        spread = _spread_inset(ax_a, m, SPREAD_RECT)
        blocks["box plot"] = [spread]
        _place_above(spread, ax_map, SPREAD_GAP_MM)
    obstacles = [a for group in blocks.values() for a in group]
    _label_dots(ax_a, d, dots, obstacles)
    _report_label_overlaps(ax_a, dots, obstacles)
    _report_block_overlaps(ax_a, blocks)


# ── Main ──────────────────────────────────────────────────────────

def main(continuous_only=False):
    """Render Figure 5 (African countries relative to the SSP range) on the
    main analysis set (N=177).

    `continuous_only=True` propagates to `_compute_ssp_range` so the
    projected SSP range is built only from the continuous families
    (GAO/HE/HUANG); CHEN/LI/HOU/ZHANG are dropped (SI 12).
    """
    apply_nature_style()

    print("=" * 70)
    banner = "Africa SSP-range position (R_c)"
    if continuous_only:
        banner += "  (continuous-only families)"
    print(banner)
    print("=" * 70, flush=True)

    from urban_land_projections.country_sets import load_canonical_countries
    # Always the main analysis set (177, loader option "B"): the SI 12 wrapper
    # sets PAPER_SCOPE="si", under which load_paper_countries() would return
    # the full coverage set (196).
    canonical = set(load_canonical_countries("B"))
    m = _compute_ssp_range(canonical, continuous_only=continuous_only)
    # Normalise wb_a3 to ISO3 so DRC (anchor="DRC", iso="COD") and
    # the four other remap pairs match both AFRICA_ISO and the
    # Natural Earth shapefile used by panel b. Without this, DRC
    # would drop out of africa silently and show grey on the map.
    ANCHOR_TO_ISO = {"ADO": "AND", "DRC": "COD", "ROM": "ROU",
                     "TMP": "TLS", "WBG": "PSE"}
    m["wb_a3"] = m["wb_a3"].map(ANCHOR_TO_ISO).fillna(m["wb_a3"])
    africa = m[m["wb_a3"].isin(AFRICA_ISO)].copy()
    africa = _ssp_range_position(africa)

    # UN WPP 2024 Medium variant: 2050 population for marker size (as in
    # fig02 and fig04).
    wpp_csv = aux_path("12_Auxdata", "09_Population", "UN_WPP",
                       "wpp2024_pop_2020_2050.csv")
    if not os.path.isfile(wpp_csv):
        raise FileNotFoundError(
            f"UN WPP 2024 population table not found: {wpp_csv} "
            f"(needed for the population-scaled markers)")
    wpp = pd.read_csv(wpp_csv)[["iso3", "pop_2050"]]
    africa = africa.merge(wpp, left_on="wb_a3", right_on="iso3", how="left")
    africa.drop(columns=["iso3"], inplace=True, errors="ignore")

    n_all = len(africa)
    n_beyond = int((africa.ssp_range_status == "beyond").sum())
    n_within = int((africa.ssp_range_status == "within").sum())
    n_below  = int((africa.ssp_range_status == "below").sum())
    n_deg    = int(africa["near_zero_ssp_range"].sum())
    print(f"  African main-set countries: {n_all}")
    print(f"  Above the SSP range: {n_beyond}   Within: {n_within}   "
          f"Below: {n_below}   (of which near-zero range: {n_deg})")
    if n_deg > 0:
        print("  Near-zero SSP range (width <= "
              f"{DEGENERATE_ENVELOPE_EPS}), ringed: " +
              ", ".join(africa.loc[africa["near_zero_ssp_range"],
                                    "wb_a3"].tolist()))

    # ── Layout: dot plot (a) at full width, map (b) as an inset in the empty
    # lower right (below-range rows sit at the left, so that corner has no
    # data). 53 rows at ~2.3 mm each; page height 137 mm (limit 170 mm). ──
    fig = plt.figure(figsize=(DOUBLE_COL, DOUBLE_COL * 0.75))
    ax_a = fig.add_subplot(111)

    # Dispersion inset (R_c spread, Africa vs non-African) shown on the main
    # figure and the SI continuous-only variant.
    _layout_ratio(ax_a, africa, m, with_spread=True)

    # ── Save ──
    out_dir = fig_dir()
    ensure_dir(out_dir)
    # Continuous-only branch: SI 12 (Fig 5 with continuous families only).
    base = "si12_continuous_fig5" if continuous_only else "fig05_africa_ssp_range"
    for ext in ("png", "pdf"):
        out_path = os.path.join(out_dir, f"{base}.{ext}")
        # No bbox_inches="tight": it would crop the page below the fixed
        # 183 mm width. Layout comes from the subplots_adjust margins
        # (RATIO_MARGINS).
        fig.savefig(out_path, dpi=DPI, facecolor="white")
        print(f"  Saved -> {out_path}")
    plt.close(fig)
    print("\nDone.")


if __name__ == "__main__":
    main()
