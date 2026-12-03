"""
Figure 2 — Country-level positions relative to the SSP range in 2050.

The above / within / below counts of the main run are checked against
pipeline_config.HEADLINE_GATE before the figure is drawn.

Three panels:
  (a) World map — each country coloured by its observation-based 2050
      urban land fraction against the SSP1–SSP5 range (above, split
      into three R_c steps / within / below), with the class key and the
      class-coloured R_c histogram as unlettered insets
  (b) Scatter (inset of a) — observation-based 2050 vs SSP median, with
      the SSP range as whiskers
  (c) Bars — share of countries above / within / below the SSP range by
      income, urbanization stage and climate

Output: fig02_ssp_range_position.{png,pdf}
"""
import matplotlib
matplotlib.use("Agg")

import math
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

from urban_land_projections.figstyle._style import (apply_nature_style, nature_axes, DOUBLE_COL, DPI,
                    add_panel_label, NAT_BLACK)
from urban_land_projections.paths import fig_dir, _OUT, ensure_dir
from urban_land_projections.pipeline_config import HEADLINE_GATE, OBS_END_YEAR, aux_path

SSP_COLORS = {
    "SSP1": "#009E73", "SSP2": "#0072B2", "SSP3": "#E69F00",
    "SSP4": "#CC79A7", "SSP5": "#D55E00",
}
# One palette shared across panels a, b, c (and Fig. 5), colour-blind safe
# without a red-green pair: deep red above / neutral blue-grey within / blue
# below — a diverging key with a grey middle.
C_BEYOND = "#b71c1c"   # above the SSP range (obs > all SSPs)
C_WITHIN = "#8C98A6"   # within the SSP range
C_BELOW = "#0072B2"    # below the SSP range (obs < all SSPs)
# Countries outside the analysis set: unfilled, keyline only, so they cannot
# be read as a filled class colour.
C_NODATA = "white"
C_NODATA_EDGE = "#BDBDBD"
NODATA_EDGE_LW = 0.3
# "Above" is split by R_c (= observation-based 2050 / SSP upper bound) into
# three steps, light to dark in the above hue family (the darkest step is the
# above colour itself). Each step is (lower bound, upper bound, colour, key
# label); bounds are on R_c, lower bound inclusive except the first (R_c > 1
# is "above" by definition).
RC_STEPS = [(1.0, 1.5, "#F4A582", "1–1.5×"),
            (1.5, 2.0, "#D6604D", "1.5–2×"),
            (2.0, np.inf, "#b71c1c", "≥2×")]
CLASS_COLOR = {"beyond": C_BEYOND, "within": C_WITHIN, "below": C_BELOW,
               **{f"beyond{k}": c for k, (_, _, c, _) in enumerate(RC_STEPS)}}

NE_TO_WB = {"ROU": "ROM", "TLS": "TMP", "COD": "DRC",
            "AND": "ADO", "PSE": "WBG", "KOS": "XKX", "PSX": "WBG"}

# ── Panel c groups ──
# Group orders and display labels for income, urbanization stage and climate.
# E_Polar (two countries) is absent from CLIMATE_SET: the polar zone is
# excluded from the climate groups.
INCOME_ORDER = ["Low_income", "LowerMiddle_income",
                "UpperMiddle_income", "High_income"]
URBAN_ORDER = ["Low_urban", "LowerMid_urban", "UpperMid_urban", "High_urban"]
CLIMATE_SET = ["A_Tropical", "B_Arid", "C_Temperate", "D_Cold"]
NICE = {"Low_income": "Low", "LowerMiddle_income": "Lower-mid",
        "UpperMiddle_income": "Upper-mid", "High_income": "High",
        "Low_urban": "Low", "LowerMid_urban": "Lower-mid",
        "UpperMid_urban": "Upper-mid", "High_urban": "High",
        "A_Tropical": "Tropical", "B_Arid": "Arid", "C_Temperate": "Temperate",
        "D_Cold": "Cold"}
# Map latitude window (degrees). Antarctica is dropped and the south cropped
# just below Tierra del Fuego (55.9° S); the north keeps Greenland (83.6° N).
MAP_SOUTH, MAP_NORTH = -57.0, 84.0
# Panel c y-axis floor: this many percentage points below the longest
# down-bar (share within + below the SSP range) of any group.
BAR_FLOOR_PAD = 3.0
# Panel c labels, offset in points so they cannot touch at any y scale: the
# % above sits PCT_PAD_PT over its CI cap, the "n = ..." row N_ROW_PT over
# 100 % (the highest a CI cap reaches).
PCT_PAD_PT = 1.5
N_ROW_PT = 9.0
# A % label whose usual spot comes within PCT_LINE_CLEAR_MM of the dashed
# global-average line (AVG_LINE_LW pt) is lifted to sit that far above it,
# ink to line; the line itself stops that
# far short of the "Global average" labels in the inter-block gaps.
PCT_LINE_CLEAR_MM = 0.5
AVG_LINE_LW = 0.6
# Page layout (mm): a full-width map (a) with panel b as an inset in the empty
# south-east Pacific, the R_c histogram above b and the class key in the North
# Pacific (both unlettered parts of a), then panel c. The page height follows
# from the map's aspect.
MAP_W_MM = 181.0                 # map width (page is DOUBLE_COL = 183 mm)
MAP_TOP_MM = 3.0                 # page top to map top (room for label a)
C_GAP_MM = 12.5                  # map bottom to panel c axes top
C_H_MM = 28.0                    # panel c axes height
BOTTOM_MM = 8.5                  # panel c axes bottom to page bottom
EDGE_LW = 0.25                   # country borders at Nature's 0.25-pt minimum
# Map detail: Natural Earth 50 m (110 m drops 15 analysed small countries).
# Analysed countries whose largest landmass prints smaller than DOT_MAX_MM2
# (the circle itself is ≈0.5 mm²) get a DOT_PT-wide circle on that landmass,
# nudged apart by at least DOT_GAP_MM where circles would overlap.
MAP_RESOLUTION = "50m"
DOT_MAX_MM2 = 0.1
DOT_PT = 2.25
DOT_GAP_MM = 0.15
# The R_c histogram and panel b share one column COL_W_MM wide, its left edge
# at COL_X (map-axes fraction); other lengths are page mm.
COL_X = 0.065
COL_W_MM = 27.0
HIST_TOP_MM = 38.4
HIST_H_MM = 8.0
HIST_B_GAP_MM = 10.2             # histogram axes bottom to b's axes top
B_H_MM = 22.0
# Panel c: its left spine at the column's left edge (the page x of b's and
# the histogram's left spines), the three blocks C_BLOCK_W_MM wide with the
# right edge at C_RIGHT (page fraction), so the two inter-block gaps take up
# the difference. Labels a and c sit at PANEL_LABEL_X_MM from the left edge.
C_BLOCK_W_MM = 51.26
C_RIGHT = 0.985
PANEL_LABEL_X_MM = 2.9
# Label b sits at PANEL_LABEL_X_MM like labels a and c, a fixed 0.10 x
# LABEL_B_REF_H (map-axes fraction) above b's top edge, so its height does
# not change with the size of b.
LABEL_B_REF_H = 0.42
# Class-coloured R_c histogram: log2 R_c from 0.25x to 8x in 0.25-wide bins
# (edges fall on 1x and 2x; the 1.5x step boundary lies inside the
# 1.41-1.68x bin, which then stacks both step colours), plus one overflow bar
# for R_c > 8x set apart at HIST_OVF_X past a break in the axis line.
HIST_LO, HIST_HI, HIST_BW = -2.0, 3.0, 0.25
HIST_OVF_X = 3.5
# Class key (page mm, North Pacific), drawn by _class_key.
KEY_STRIP_X_MM = 14.8            # strip left edge
KEY_TOP_MM = 17.8                # top of the R_c header row
KEY_HEAD_MM = 2.2                # header row height above the strip
KEY_SW_MM = (4.2, 2.5)           # swatch width, height
KEY_NA_GAP_MM = 1.0              # strip bottom to the "Not analysed" swatch
KEY_INK = "#333333"              # Fig. 5 key ink: swatch edges and bracket


def _scol(s):
    """Map a colour class (`cls`: within / below, or beyond0/1/2 for the
    R_c steps of "above") to the shared figure palette."""
    return CLASS_COLOR[s]


def _colour_class(d):
    """Per-country colour class: countries above the range get their R_c
    step, R_c = 2**lr (lr = log2(obs_2050 / ssp_max));
    within and below keep their status. The last step is open-ended: R_c is
    infinite where every SSP projects 0 (two small islands in the SI 9
    continuous-only set)."""
    rc = np.power(2.0, d["lr"])
    cls = d["status"].copy()
    for k, (lo, hi, _, _) in enumerate(RC_STEPS):
        under = (rc < hi) | (hi == np.inf)
        in_step = under if k == 0 else ((rc >= lo) & under)
        cls[(d["status"] == "beyond") & in_step] = f"beyond{k}"
    if (cls == "beyond").any():
        raise ValueError("an above-range country fell outside every R_c step")
    return cls


def _wilson(k, n, z=1.96):
    """Wilson 95% score interval for a binomial proportion, in percent."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0, c - h) * 100, min(1, c + h) * 100


def _hist_classes():
    """Colour classes in stacking order, bottom up: below, within, then the
    R_c steps of above."""
    return ["below", "within"] + [f"beyond{k}" for k in range(len(RC_STEPS))]


def _rc_hist_classes(ax, d, fs_tick, fs_lab):
    """Class-coloured R_c histogram: countries per 0.25-wide log2 R_c bin
    from 0.25x to 8x, each bar stacked by colour class in position order
    (below, within, then the above steps), one overflow bar for R_c > 8x
    past a break in the axis line, and a dashed line at R_c = 1. Returns the
    tallest bar's count."""
    from matplotlib.transforms import blended_transform_factory
    lr = d["lr"].to_numpy()
    cls = d["cls"].to_numpy()
    edges = np.arange(HIST_LO, HIST_HI + HIST_BW / 2, HIST_BW)
    n_low = int((lr < HIST_LO).sum())
    if n_low:
        print(f"  [hist] {n_low} countries below 0.25x drawn in the first bin")
    idx = np.clip(np.searchsorted(edges, lr, side="right") - 1, 0, len(edges) - 2)
    x_left = np.where(lr > HIST_HI, HIST_OVF_X, edges[idx])
    height = {}
    for c in _hist_classes():
        xs, counts = np.unique(x_left[cls == c], return_counts=True)
        if len(xs) == 0:
            continue
        ax.bar(xs, counts, width=HIST_BW, align="edge",
               bottom=[height.get(x, 0) for x in xs], color=_scol(c),
               edgecolor="white", linewidth=0.25, zorder=2)
        for x, n in zip(xs, counts):
            height[x] = height.get(x, 0) + int(n)
    if sum(height.values()) != len(d):
        raise ValueError("histogram bars do not add up to the country count")
    top = max(height.values())
    ax.axvline(0, color="#333333", lw=0.6, ls=(0, (2.0, 1.5)), zorder=3)
    ovf_mid = HIST_OVF_X + HIST_BW / 2
    ax.set_xticks([-2, -1, 0, 1, 2, 3, ovf_mid])
    ax.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8", ">8"], fontsize=fs_tick)
    ax.set_xlim(HIST_LO - 0.1, HIST_OVF_X + HIST_BW + 0.1)
    # Three count ticks on the smallest round step whose last tick reaches
    # the tallest bar; the y spine runs to that tick (34 -> 0/20/40).
    step = next(st for st in (5, 10, 15, 20, 25, 50, 100) if -(-top // st) <= 2)
    yt = np.arange(0, step * -(-top // step) + 1, step)
    ax.set_yticks(yt)
    ax.set_yticklabels([str(int(t)) for t in yt], fontsize=fs_tick)
    ax.set_ylim(0, max(yt[-1], top))
    ax.tick_params(length=2.0, pad=1.5)
    ax.tick_params(axis="y", length=1.5, pad=1.0)
    ax.set_ylabel("Countries", fontsize=fs_lab, labelpad=1.0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("bottom", "left"):
        ax.spines[s].set_linewidth(0.4)
    ax.spines["left"].set_bounds(0, yt[-1])
    # Axis line stops at 8x and resumes under the overflow bar (axis break).
    ax.spines["bottom"].set_bounds(HIST_LO, HIST_HI)
    ax.plot([HIST_OVF_X, HIST_OVF_X + HIST_BW], [0, 0], color="black",
            lw=0.4, solid_capstyle="butt", clip_on=False,
            transform=blended_transform_factory(ax.transData, ax.transAxes))
    ax.set_xlabel(r"$R_{\mathrm{c}}$", fontsize=fs_lab, labelpad=1.5)
    ax.set_facecolor("white")
    return top


def _column(map_bot_mm, map_h_mm):
    """Rects (map-axes fraction) of the R_c histogram and of panel b, stacked
    in one COL_W_MM-wide column at COL_X (lengths in the constants above).
    Returns (histogram rect, b rect)."""
    w = COL_W_MM / MAP_W_MM
    hist_bot = HIST_TOP_MM + HIST_H_MM
    b_y0 = (map_bot_mm - (hist_bot + HIST_B_GAP_MM + B_H_MM)) / map_h_mm
    return ([COL_X, (map_bot_mm - hist_bot) / map_h_mm, w, HIST_H_MM / map_h_mm],
            [COL_X, b_y0, w, B_H_MM / map_h_mm])


def _rc_hist(ax_map, d, rect):
    """The class-coloured R_c histogram as an unlettered inset of the map
    directly above panel b (rect from `_column`). No header: the class key's
    counts give n. Returns the inset axes."""
    ax = ax_map.inset_axes(rect)
    _rc_hist_classes(ax, d, 5.5, 6.0)
    return ax


def _map_aspect():
    """Width / height of the cropped Robinson map, so a layout can size the
    page around it. Read from the limits cartopy's own set_extent gives."""
    import cartopy.crs as ccrs
    tmp = plt.figure()
    ax = tmp.add_subplot(projection=ccrs.Robinson())
    ax.set_extent([-180, 180, MAP_SOUTH, MAP_NORTH], crs=ccrs.PlateCarree())
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    plt.close(tmp)
    return (x1 - x0) / (y1 - y0)


def _rec_code(rec, smap):
    """wb_a3 key in `smap` that one Natural Earth country record matches,
    or None when the country is not in the analysis set."""
    # Natural Earth quirks: France & Norway carry ISO_A3 = "-99" (fall back
    # to ISO_A3_EH / ADM0_A3); and the data may key on the raw ISO (e.g.
    # COD = DR Congo) rather than the NE_TO_WB-remapped code, so try the raw
    # code first, then the remap, on both ISO_A3 and ADM0_A3.
    iso = rec.attributes.get("ISO_A3", "")
    adm = rec.attributes.get("ADM0_A3", "")
    if iso in ("", "-99"):
        iso = rec.attributes.get("ISO_A3_EH", "") or adm
    for code in (iso, adm, NE_TO_WB.get(iso, ""), NE_TO_WB.get(adm, "")):
        if code and code in smap:
            return code
    return None


def _rec_class(rec, smap):
    """Colour class of one Natural Earth country record, or None when the
    country is not in the analysis set (`smap`: wb_a3 -> class)."""
    code = _rec_code(rec, smap)
    return smap[code] if code else None


def _small_country_dots(ax, recs, smap, max_mm2):
    """Circles for analysed countries too small to see in print: those
    whose largest landmass (the largest part over all of the country's
    Natural Earth records) prints smaller than `max_mm2` (the circle itself
    is ≈0.5 mm²). Each circle sits on that landmass's representative point,
    a point inside the landmass (not its centroid, which can fall in the
    sea); circles closer than a circle width are nudged apart (≤ about
    0.5 mm) so each stays visible. Returns [(code, name, x, y, class)] in
    map (Robinson) coordinates."""
    import cartopy.crs as ccrs
    fig = ax.figure
    map_w_mm = ax.get_position().width * fig.get_figwidth() * 25.4
    x0, x1 = ax.get_xlim()
    mm_per_m = map_w_mm / (x1 - x0)
    largest = {}   # code -> (area m², representative point, name)
    for rec in recs:
        code = _rec_code(rec, smap)
        if code is None:
            continue
        geom = ax.projection.project_geometry(rec.geometry, ccrs.PlateCarree())
        part = max(getattr(geom, "geoms", [geom]), key=lambda p: p.area)
        if code not in largest or part.area > largest[code][0]:
            largest[code] = (part.area, part.representative_point(),
                             rec.attributes.get("NAME", code))
    dots = [[code, name, pt.x, pt.y, smap[code]]
            for code, (area, pt, name) in largest.items()
            if area * mm_per_m ** 2 < max_mm2]
    min_d = (DOT_PT * 25.4 / 72 + DOT_GAP_MM) / mm_per_m
    start = [(t[2], t[3]) for t in dots]
    for _ in range(50):   # simple pairwise repulsion
        moved = False
        for i in range(len(dots)):
            for j in range(i + 1, len(dots)):
                dx = dots[j][2] - dots[i][2]
                dy = dots[j][3] - dots[i][3]
                dist = math.hypot(dx, dy)
                if dist >= min_d:
                    continue
                ux, uy = (dx / dist, dy / dist) if dist > 0 else (0.0, 1.0)
                push = (min_d - dist) / 2
                dots[i][2] -= ux * push; dots[i][3] -= uy * push
                dots[j][2] += ux * push; dots[j][3] += uy * push
                moved = True
        if not moved:
            break
    nudge = max((math.hypot(t[2] - x, t[3] - y) for t, (x, y)
                 in zip(dots, start)), default=0.0) * mm_per_m
    print(f"  dot nudge: max {nudge:.2f} mm")
    ax.scatter([t[2] for t in dots], [t[3] for t in dots], s=DOT_PT ** 2,
               c=[_scol(t[4]) for t in dots], edgecolors="#333333",
               linewidths=0.25, zorder=4, transform=ax.projection)
    return [tuple(t) for t in dots]


def _map(ax, d, label_x=0.02):
    """World map (Robinson, Natural Earth MAP_RESOLUTION, Antarctica dropped
    and the south cropped at MAP_SOUTH) coloured by colour class, with
    EDGE_LW-pt country borders and a circle for each analysed country too
    small to print (_small_country_dots). `label_x` places label a (axes
    fraction). Returns the circles."""
    import cartopy.crs as ccrs
    import cartopy.io.shapereader as shpreader
    ax.set_extent([-180, 180, MAP_SOUTH, MAP_NORTH], crs=ccrs.PlateCarree())
    reader = shpreader.Reader(shpreader.natural_earth(
        resolution=MAP_RESOLUTION, category="cultural", name="admin_0_countries"))
    smap = dict(zip(d.wb_a3, d.cls))
    recs = [rec for rec in reader.records()
            # Antarctica: no urban land, not in the analysis set
            if rec.attributes.get("ADM0_A3", "") != "ATA"]
    for rec in recs:
        st = _rec_class(rec, smap)
        if st:
            ax.add_geometries([rec.geometry], ccrs.PlateCarree(),
                              facecolor=_scol(st), edgecolor="#888888",
                              linewidth=EDGE_LW, zorder=3)
        else:
            ax.add_geometries([rec.geometry], ccrs.PlateCarree(),
                              facecolor=C_NODATA, edgecolor=C_NODATA_EDGE,
                              linewidth=NODATA_EDGE_LW, zorder=3)
    dots = _small_country_dots(ax, recs, smap, DOT_MAX_MM2)
    # No frame: with the south cropped, the Robinson outline would be cut
    # into a half-ellipse; the land shapes alone delimit the panel.
    ax.spines["geo"].set_visible(False)
    add_panel_label(ax, "a", x=label_x, y=1.02)
    return dots


def _scatter(ax, d, label_xy=(-0.27, 1.10)):
    """Panel b, an inset of the map: observation-based 2050 vs SSP median
    with SSP1–SSP5 whiskers and the 1:1 line, coloured by colour class. The
    axes box is set by the caller; `label_xy` places label b (axes
    fraction)."""
    fs_tick, fs_lab, fs_leg = 5.5, 6.0, 5.5
    nature_axes(ax)
    AX = 20.0
    for _, r in d.iterrows():
        x = r.ssp_med * 100
        lo, hi = r.ssp_min * 100, r.ssp_max * 100
        ax.plot([x, x], [lo, hi], color="#bbbbbb", lw=0.35, alpha=0.8, zorder=2)
        ax.scatter(x, r.obs_2050 * 100, s=8, c=_scol(r.cls), alpha=0.85,
                   edgecolors="white", linewidths=0.25, zorder=3)
    ax.plot([0, AX], [0, AX], color="#333333", lw=0.5, ls="--", alpha=0.5, zorder=1)
    ax.set_xlim(0, AX); ax.set_ylim(0, AX)
    # Whole-number ticks: the panel has no room for decimal labels.
    ax.set_xticks(np.arange(0, AX + 1, 5)); ax.set_yticks(np.arange(0, AX + 1, 5))
    ax.tick_params(labelsize=fs_tick)
    ax.tick_params(length=2.0, pad=1.5)
    # Two-line labels fit the panel.
    ax.set_xlabel("SSP median projected 2050\nurban land fraction (%)",
                  fontsize=fs_lab, linespacing=1.0, labelpad=2.0)
    ax.set_ylabel("Observation-based 2050\nurban land fraction (%)",
                  fontsize=fs_lab, linespacing=1.0, labelpad=2.0)
    add_panel_label(ax, "b", x=label_xy[0], y=label_xy[1])
    # Status colours are keyed once, in the class key of panel a. Panel b
    # only explains the grey SSP1–SSP5 whisker — its own glyph.
    leg = [Line2D([0], [0], color="#bbbbbb", lw=0.9, label="SSP range")]
    ax.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.02, 1.00),
              ncol=1, frameon=False, handlelength=1.1, handletextpad=0.4,
              borderaxespad=0.2, fontsize=fs_leg)


def _bar_floor(d, blocks):
    """Bottom of panel c's shared y-axis: BAR_FLOOR_PAD below the longest
    down-bar (share within + below the SSP range, %) of any group in
    `blocks`, so no bar is clipped in any variant."""
    shares = [(d.loc[d[col] == g, "status"] != "beyond").mean() * 100
              for col, order in blocks for g in order if (d[col] == g).any()]
    return -(max(shares, default=0.0) + BAR_FLOOR_PAD)


def _bars(ax, d, col, order, overall, first, title, floor):
    """One grouped vertical bar block: per-category share above (the R_c
    steps) / within (grey) / below (blue) the SSP range, Wilson CI whiskers,
    n labels on a fixed row, % above on top, and the shared Global-average
    line. `floor` is the bottom of the shared y-axis (_bar_floor). Returns
    [(% label, n label, "block category")] for _clear_avg_line."""
    nature_axes(ax)
    ax.spines["bottom"].set_visible(False)
    labels = []
    for i, g in enumerate(order):
        sub = d[d[col] == g]; n = len(sub)
        if n == 0:
            continue
        k = int((sub.status == "beyond").sum())
        pb, pw, pl = k / n * 100, (sub.status == "within").mean() * 100, (sub.status == "below").mean() * 100
        # R_c steps stacked outward from zero, lightest first, so the
        # darkest (R_c >= 2x) sits at the bar end, mirroring blue
        # (furthest below) at the end of the down-bar.
        base = 0.0
        for s in range(len(RC_STEPS)):
            ps = (sub.cls == f"beyond{s}").mean() * 100
            ax.bar(i, ps, width=0.64, bottom=base, color=_scol(f"beyond{s}"),
                   zorder=3)
            base += ps
        ax.bar(i, -pw, width=0.64, color=C_WITHIN, zorder=3)
        ax.bar(i, -pl, width=0.64, bottom=-pw, color=C_BELOW, zorder=3)
        lo, hi = _wilson(k, n)
        ax.plot([i, i], [lo, hi], color="#222", lw=0.7, zorder=5)
        for yy in (lo, hi):
            ax.plot([i - 0.09, i + 0.09], [yy, yy], color="#222", lw=0.7, zorder=5)
        # Black labels (no coloured text); each % label sits directly above its bar.
        pct = ax.annotate(f"{pb:.0f}", (i, hi), xytext=(0, PCT_PAD_PT),
                          textcoords="offset points", ha="center",
                          va="bottom", fontsize=5.8, color="black", zorder=6)
        # Group size on a FIXED row (above any % label) so the n labels
        # align across bars instead of tracking each CI top.
        n_row = ax.annotate(f"$n$ = {n}", (i, 100), xytext=(0, N_ROW_PT),
                            textcoords="offset points", ha="center",
                            va="bottom", fontsize=6.0, color="black", zorder=6)
        labels.append((pct, n_row, f"{title} {NICE[g]}"))
    ax.axhline(0, color="#222", lw=0.7, zorder=4)
    ax.axhline(overall, color="#777", lw=AVG_LINE_LW, ls="--", zorder=2)
    # Bottom limit from the data (just below the longest down-bar).
    ax.set_xlim(-0.6, len(order) - 0.4); ax.set_ylim(floor, 116)
    ax.set_xticks(range(len(order)))
    # Horizontal (un-rotated) category labels, centred under each bar.
    ax.set_xticklabels([NICE[g] for g in order], rotation=0, ha="center", fontsize=5.8)
    ax.tick_params(axis="x", length=0)
    # Separator rule under the category labels, then the dimension name below
    # it — both pulled up close to the bars (not a panel title).
    ax.plot([0.0, 1.0], [-0.11, -0.11], transform=ax.transAxes, color="#999999",
            lw=0.6, clip_on=False, zorder=5)
    ax.text(0.5, -0.16, title, transform=ax.transAxes, ha="center", va="top",
            fontsize=6.5)
    ticks = [t for t in range(-100, 101, 25) if t >= floor]
    ax.set_yticks(ticks)
    if first:
        ax.set_yticklabels([f"{abs(t)}" for t in ticks], fontsize=6.0)
        ax.tick_params(axis="y", length=2.5, labelleft=True)
        ax.set_ylabel("Share of countries (%)", fontsize=6.5)
    else:
        # Shared y-axis: hide this block's tick labels via labelleft=False
        # (not set_yticklabels([]) — that overwrites the formatter shared by
        # the sharey siblings and would wipe panel c's numbers too) + drop the
        # left spine/ticks so the three blocks read as one shared-y multiple.
        ax.tick_params(axis="y", labelleft=False, length=0)
        ax.spines["left"].set_visible(False)
    return labels


def _ink_pt(t, renderer):
    """Ink bottom and top of the one-line annotation `t` (va "bottom" or
    "baseline"), in points above its anchor point. TextPath gives the glyph
    outline about the baseline; with va="bottom" matplotlib puts the baseline
    one descent (at least that of "lp") over the box bottom, a value the
    raster and PDF backends round differently (≈0.1 pt)."""
    from matplotlib.textpath import TextPath
    prop, s = t.get_fontproperties(), t.get_text()
    ink = TextPath((0, 0), s, prop=prop).get_extents()
    base = t.xyann[1]
    if t.get_verticalalignment() == "bottom":
        base += max(renderer.get_text_width_height_descent(
            x, prop, ismath=x.count("$") >= 2)[2]
            for x in (s, "lp")) / renderer.points_to_pixels(1.0)
    return base + ink.y0, base + ink.y1


def _ink_x(t, renderer):
    """Ink left and right of the centred (multi-line) text `t`, in display
    pixels: each line's TextPath outline about that line's centre."""
    from matplotlib.textpath import TextPath
    prop, pt = t.get_fontproperties(), renderer.points_to_pixels(1.0)
    box = t.get_window_extent(renderer)
    mid = (box.x0 + box.x1) / 2
    xs = []
    for s in t.get_text().split("\n"):
        adv = renderer.get_text_width_height_descent(s, prop, ismath=False)[0]
        ink = TextPath((0, 0), s, prop=prop).get_extents()
        xs += [mid - adv / 2 + ink.x0 * pt, mid - adv / 2 + ink.x1 * pt]
    return min(xs), max(xs)


def _clear_avg_line(fig, labels, overall):
    """Lift each % label of panel c whose usual spot lies within
    PCT_LINE_CLEAR_MM of the dashed global-average line so its ink bottom sits
    that far above the line; the others stay. A lifted label is anchored at
    its baseline so the clearance is the same in the PNG and the PDF. Prints
    the moved labels with their clearance (ink, mm) to the line and to the n
    row above."""
    r = fig.canvas.get_renderer()
    pt = r.points_to_pixels(1.0)
    clear = PCT_LINE_CLEAR_MM * 72 / 25.4
    mm = 25.4 / 72
    moved = []
    for pct, n_row, name in labels:
        tr = pct.axes.transData
        anchor = tr.transform((0, pct.xy[1]))[1]
        line = (tr.transform((0, overall))[1] - anchor) / pt   # pt above anchor
        lo, hi = line - AVG_LINE_LW / 2, line + AVG_LINE_LW / 2
        bot, top = _ink_pt(pct, r)
        if bot >= hi + clear or top <= lo - clear:
            continue
        pct.set_verticalalignment("baseline")
        pct.xyann = (0, 0.0)
        pct.xyann = (0, hi + clear - _ink_pt(pct, r)[0])
        bot, top = _ink_pt(pct, r)
        n_bot = (tr.transform((0, n_row.xy[1]))[1] - anchor) / pt + _ink_pt(n_row, r)[0]
        moved.append(f"{name} \"{pct.get_text()}\" (line {(bot - hi) * mm:.2f}, "
                     f"n row {(n_bot - top) * mm:.2f})")
    print("  panel c % labels lifted off the global-average line (ink clearance, mm): "
          + ("; ".join(moved) or "none"))


def _observed_2050(cur):
    """Per-country observed anchor, slope and 2050 value (per-product aggregation).

    Anchor: per-product mean over BASELINE_YEARS, then median across products
            (matches 01_projection_vs_observation).
    Slope:  per-product Theil-Sen over OBS_SLOPE_WINDOW_MAIN, then median
            across products (matches 01_projection_vs_observation).
    Per-product first is the primary aggregation (Methods): the year-by-year
    cross-product median can shift when a product enters or exits the
    ensemble.

    Horizon: the anchor is the BASELINE_YEARS (2018-2020) mean, centred on
    2019, so the observation-based 2050 value lies OBS_YEARS_TO_TARGET (31) years
    ahead of it (30 years would give a 2049 value).
    """
    from urban_land_projections.pipeline_config import (BASELINE_YEARS as _BL,
                                          OBS_SLOPE_WINDOW_MAIN as _OBS_W,
                                          OBS_YEARS_TO_TARGET)
    from scipy.stats import theilslopes as _ts
    obs_rows = []
    for wb, grp in cur.groupby("wb_a3"):
        # Slope: per-product TS, then median across products
        slopes = []
        for prod, pg in grp.groupby("product"):
            sw = pg[pg["year"].between(*_OBS_W)].sort_values("year")
            if len(sw) < 3:
                continue
            slopes.append(float(_ts(sw["u_mean_area"].values,
                                     sw["year"].values.astype(float))[0]))
        if not slopes:
            continue
        slope_med = float(np.median(slopes))
        # Anchor: per-product mean over BASELINE_YEARS, then median
        anchors = []
        for prod, pg in grp.groupby("product"):
            bl = pg[pg["year"].isin(_BL)]["u_mean_area"]
            if len(bl) > 0:
                anchors.append(float(bl.mean()))
        if not anchors:
            continue
        obs_baseline = float(np.median(anchors))
        obs_rows.append({"wb_a3": wb,
                          "obs_2050": float(obs_baseline + slope_med * OBS_YEARS_TO_TARGET),
                          "obs_2020": obs_baseline,
                          "obs_baseline": obs_baseline,
                          "slope_obs": slope_med})
    return pd.DataFrame(obs_rows)


def _country_universe():
    """(country codes, log label) of the universe every variant runs on.

    The main analysis set (N=177, loader option "B") whatever PAPER_SCOPE
    says. The SI 9 wrapper sets PAPER_SCOPE=si, under which the scope-aware
    load_paper_countries() would return the full coverage set (N=196).
    """
    from urban_land_projections.country_sets import load_canonical_countries
    return set(load_canonical_countries("B")), "main set"


def _build_table(continuous_only=False):
    """Per-country SSP-range table of one variant: (merged, canonical, cs_label).

    `merged` has one row per country of the universe with observation-based 2050,
    the SSP1-SSP5 projections, the range status, R_c, the stratification
    groups and the UN WPP population.
    """
    traj_dir = os.path.join(_OUT, "03_country_series", "ADM0")
    cur = pd.read_csv(os.path.join(traj_dir,
        "urban_land_observed.csv"))
    # Restrict observations to the canonical 6-product subset (EXCLUDE_CURRENT
    # removes the other products); the anchor and slope in _observed_2050 are
    # per product. Matches fig01 / fig05 / ed06.
    from urban_land_projections.pipeline_config import EXCLUDE_CURRENT, is_binary_product
    cur = cur[(cur["year"] <= OBS_END_YEAR) &
              (~cur["product"].isin(EXCLUDE_CURRENT))].copy()
    fut = pd.read_csv(os.path.join(traj_dir,
        "urban_land_projected.csv"))
    if continuous_only:
        n_pre = fut["product"].nunique()
        fut = fut[~fut["product"].apply(is_binary_product)].copy()
        n_post = fut["product"].nunique()
        print(f"  [continuous_only] Future products: {n_pre} -> {n_post} "
              f"(dropped CHEN/LI/HOU/ZHANG binary families)")
    fut["ssp"] = fut["product"].str.extract(r"(SSP[1-5])")[0]

    # Country filter: main analysis set (N=177), shared with fig03 / fig01 / fig04.
    canonical, cs_label = _country_universe()
    n_cur_pre, n_fut_pre = cur["wb_a3"].nunique(), fut["wb_a3"].nunique()
    cur = cur[cur["wb_a3"].isin(canonical)].copy()
    fut = fut[fut["wb_a3"].isin(canonical)].copy()
    tag = f"[{cs_label}, N={len(canonical)}]"
    print(f"  {tag} CURRENT countries: {n_cur_pre} -> "
          f"{cur['wb_a3'].nunique()}")
    print(f"  {tag} FUTURE countries:  {n_fut_pre} -> "
          f"{fut['wb_a3'].nunique()}")

    # Observed slope + anchor → 2050 (per-product aggregation; see _observed_2050)
    obs_df = _observed_2050(cur)

    # SSP projections at 2050: per-SSP median across the projection families
    # (urban_land_projected.csv holds one RCP per SSP, pipeline_config.SCENARIO_RCP)
    fct = (fut[fut.year == 2050].groupby(["wb_a3", "ssp"])["u_mean_area"]
           .median().reset_index()
           .pivot(index="wb_a3", columns="ssp", values="u_mean_area"))
    ssp_cols = ["SSP1", "SSP2", "SSP3", "SSP4", "SSP5"]
    merged = obs_df.merge(fct, on="wb_a3", how="inner")

    # SSP range
    merged["ssp_min"] = merged[ssp_cols].min(axis=1)
    merged["ssp_max"] = merged[ssp_cols].max(axis=1)
    # Cross-SSP median per country, the middle of the SSP range. SSP2 is not
    # used as the middle scenario because, model by model, it often sits at
    # the upper edge of the range.
    merged["ssp_med"] = merged[ssp_cols].median(axis=1)
    merged["beyond_high"] = merged["obs_2050"] > merged["ssp_max"]
    merged["beyond_low"] = merged["obs_2050"] < merged["ssp_min"]
    merged["within"] = ~merged["beyond_high"] & ~merged["beyond_low"]

    # `status` (beyond / within / below) is computed from this variant's own
    # obs_2050 and SSP range, not read from country_table.csv.
    merged["status"] = np.where(
        merged["obs_2050"] > merged["ssp_max"], "beyond",
        np.where(merged["obs_2050"] < merged["ssp_min"], "below", "within"))
    # R_c = log2(obs_2050 / ssp_max) — the R_c steps and histogram.
    merged["lr"] = np.log2(merged["obs_2050"] / merged["ssp_max"])
    # Colour class: the R_c steps of "above"; within / below as the status.
    merged["cls"] = _colour_class(merged)

    # Income, urbanization-stage and climate groups come from the country
    # table; the trajectory codes ADO/DRC/ROM/TMP/WBG are remapped to the
    # table's AND/COD/ROU/TLS/PSE for the join.
    _STRAT_REMAP = {"ADO": "AND", "DRC": "COD", "ROM": "ROU",
                    "TMP": "TLS", "WBG": "PSE"}
    # 01_country_table writes country_table.csv under OUT_ROOT/06_country_table.
    _master_csv = os.path.join(
        _OUT, "06_country_table", "country_table.csv")
    if not os.path.isfile(_master_csv):
        raise FileNotFoundError(
            f"country_table.csv not found at {_master_csv}; run "
            f"01_country_table.py first (panel c needs its income / urban / "
            f"climate groups).")
    _strat_cols = ["income_group", "urban_group", "climate_zone"]
    _mst = pd.read_csv(_master_csv)[["wb_a3"] + _strat_cols].copy()
    _mst = _mst.rename(columns={"wb_a3": "_strat_key"})
    merged["_strat_key"] = merged["wb_a3"].map(_STRAT_REMAP).fillna(
        merged["wb_a3"])
    merged = merged.merge(_mst, on="_strat_key", how="left")
    merged.drop(columns=["_strat_key"], errors="ignore", inplace=True)
    _miss = int(merged["income_group"].isna().sum())
    if _miss:
        print(f"  [WARN] {_miss} countries missing stratification group "
              f"(absent from country_table) — excluded from panel c bars")

    n_beyond = merged["beyond_high"].sum()
    n_within = merged["within"].sum()
    n_below = merged["beyond_low"].sum()
    print(f"  Above the SSP range (obs > all SSPs): {n_beyond} ({100*n_beyond/len(merged):.0f}%)")
    print(f"  Within the SSP range:                 {n_within} ({100*n_within/len(merged):.0f}%)")
    print(f"  Below the SSP range (obs < all SSPs): {n_below} ({100*n_below/len(merged):.0f}%)")
    for k, (_, _, _, lab) in enumerate(RC_STEPS):
        print(f"    above, R_c {lab}: {int((merged.cls == f'beyond{k}').sum())}")

    # UN WPP population
    REMAP = {"ADO": "AND", "DRC": "COD", "ROM": "ROU", "TMP": "TLS", "WBG": "PSE"}
    _AUX = aux_path("12_Auxdata", "09_Population", "UN_WPP",
                    "wpp2024_pop_2020_2050.csv")
    if not os.path.isfile(_AUX):
        raise FileNotFoundError(f"UN WPP 2024 population table not found: {_AUX}")
    wpp = pd.read_csv(_AUX)
    merged["_iso3"] = merged["wb_a3"].map(REMAP).fillna(merged["wb_a3"])
    merged = merged.merge(wpp, left_on="_iso3", right_on="iso3", how="left")
    merged.drop(columns=["_iso3", "iso3"], errors="ignore", inplace=True)
    merged["pop_2020"] = merged.get("pop_2020", pd.Series(dtype=float)).fillna(1e6)
    merged["pop_2050"] = merged.get("pop_2050", pd.Series(dtype=float)).fillna(1e6)
    return merged, canonical, cs_label


def _check_headline_gate(d):
    """Stop unless the main-figure counts equal pipeline_config.HEADLINE_GATE."""
    got = {"n": len(d),
           "above": int((d.status == "beyond").sum()),
           "within": int((d.status == "within").sum()),
           "below": int((d.status == "below").sum())}
    want = {k: HEADLINE_GATE[k] for k in got}
    if got != want:
        raise RuntimeError(f"Fig 2 counts {got} != HEADLINE_GATE {want}")
    print(f"  HEADLINE_GATE ok: {got}")


def _bar_row(fig, gs, d, blocks, overall, floor, label_x):
    """Panel c: the three shared-y bar blocks in GridSpec `gs` (1 x 3), with
    the dashed global-average line labelled in both inter-block gaps.
    `label_x` places label c (axes fraction of the first block)."""
    titles = ["Income", "Urbanization stage", "Climate"]
    axes_c = []
    aL = None
    labels = []
    for j, (col, order) in enumerate(blocks):
        ax = fig.add_subplot(gs[0, j], sharey=aL)
        axes_c.append(ax)
        if aL is None:
            aL = ax
        labels += _bars(ax, d, col, order, overall, first=(j == 0),
                        title=titles[j], floor=floor)
        if j == 0:
            add_panel_label(ax, "c", x=label_x, y=1.06)
    _clear_avg_line(fig, labels, overall)

    # Label the dashed global-average line in both inter-block gaps; the line
    # stops PCT_LINE_CLEAR_MM short of each label's ink.
    from matplotlib.transforms import blended_transform_factory
    r = fig.canvas.get_renderer()
    clear = PCT_LINE_CLEAR_MM * fig.dpi / 25.4
    for j in (0, 1):
        x_mid = (axes_c[j].get_position().x1 + axes_c[j + 1].get_position().x0) / 2
        t = axes_c[j].text(x_mid, overall, "Global\naverage", ha="center",
                           va="center", fontsize=5.0, color=NAT_BLACK,
                           linespacing=0.9, clip_on=False, zorder=7,
                           transform=blended_transform_factory(
                               fig.transFigure, axes_c[j].transData))
        x0, x1 = _ink_x(t, r)
        for ax, end, x in ((axes_c[j], 1, x0 - clear), (axes_c[j + 1], 0, x1 + clear)):
            (line,) = [ln for ln in ax.lines if ln.get_linestyle() == "--"]
            xs = list(line.get_xdata())
            xs[end] = ax.transAxes.inverted().transform((x, 0))[0]
            line.set_xdata(xs)
    return axes_c


def _class_key(fig, d, fig_h):
    """The class key, an unlettered part of panel a (KEY_* page mm): strip
    bottom to top Below | Within | the three R_c steps, "Not analysed" a
    little under it. The R_c header and step labels with counts sit
    right-aligned left of the strip; a bracket with "Above the SSP range
    (n)", then Within, Below and Not analysed sit right of it. Returns the
    key axes (full page width, y in page mm)."""
    page_w = DOUBLE_COL * 25.4
    x_s, (sw, sh) = KEY_STRIP_X_MM, KEY_SW_MM
    strip_top = KEY_TOP_MM + KEY_HEAD_MM
    na_top = strip_top + 5 * sh + KEY_NA_GAP_MM
    bottom = na_top + sh
    ax = fig.add_axes([0.0, 1.0 - bottom / fig_h, 1.0,
                       (bottom - KEY_TOP_MM) / fig_h])
    ax.set_xlim(0, page_w); ax.set_ylim(bottom, KEY_TOP_MM)   # page mm
    ax.set_axis_off()
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    txt = dict(fontsize=6.0, color="black")
    x_r, x_l = x_s + sw + 1.0, x_s - 1.6     # label anchors right / left of the strip

    def count(c):
        return int((d.cls == c).sum())

    rows = ([(c, f"{lab} ({count(f'beyond{k}')})")
             for k, (_, _, c, lab) in reversed(list(enumerate(RC_STEPS)))]
            + [(C_WITHIN, f"Within ({count('within')})"),
               (C_BELOW, f"Below ({count('below')})"),
               (C_NODATA, "Not analysed")])
    steps = []
    for i, (colour, label) in enumerate(rows):                # top to bottom
        y0 = strip_top + i * sh + (KEY_NA_GAP_MM if i == 5 else 0.0)
        ax.add_patch(Rectangle((x_s, y0), sw, sh, facecolor=colour,
                               edgecolor=KEY_INK, linewidth=0.25))
        left = i < 3                                          # the R_c steps
        t = ax.text(x_l if left else x_r, y0 + sh / 2, label,
                    ha="right" if left else "left", va="center", **txt)
        if left:
            steps.append(t)
    # R_c header centred over the step labels.
    x0 = inv.transform((min(t.get_window_extent(r).x0 for t in steps), 0))[0]
    ax.text((x0 + x_l) / 2, strip_top - 0.1, r"$R_{\mathrm{c}}$",
            ha="center", va="bottom", **txt)
    xb = x_s + sw + 0.9                                      # bracket on the steps
    lo, hi = strip_top + 0.3, strip_top + 3 * sh - 0.3
    ax.plot([xb - 0.5, xb, xb, xb - 0.5], [lo, lo, hi, hi],
            color=KEY_INK, linewidth=0.5, solid_joinstyle="miter")
    ax.text(xb + 0.7, (lo + hi) / 2, "Above the\nSSP range\n"
            f"({int((d.status == 'beyond').sum())})", ha="left",
            va="center", linespacing=1.0, **txt)
    return ax


def _figure(d, blocks, overall, floor):
    """Full-width map (a) with the scatter (b) and the R_c histogram stacked
    in one column of map insets in the Pacific, the class key in the North
    Pacific, then the bars (c). The page height follows from the map's
    aspect. Returns (fig, page height mm, map axes, scatter axes, bar axes,
    [(name, inset axes) placed over the map])."""
    import cartopy.crs as ccrs
    page_w = DOUBLE_COL * 25.4
    map_h = MAP_W_MM / _map_aspect()
    map_bot = MAP_TOP_MM + map_h
    c_top = map_bot + C_GAP_MM
    c_bot = c_top + C_H_MM
    fig_h = c_bot + BOTTOM_MM
    fig = plt.figure(figsize=(DOUBLE_COL, fig_h / 25.4))

    def fy(mm_from_top):
        """Figure-fraction y of a line `mm_from_top` below the top edge."""
        return 1.0 - mm_from_top / fig_h

    x_left = (page_w - MAP_W_MM) / 2 / page_w
    ax_map = fig.add_axes([x_left, fy(map_bot), MAP_W_MM / page_w,
                           map_h / fig_h], projection=ccrs.Robinson())
    # Label a sits at the same page x as label c (PANEL_LABEL_X_MM).
    dots = _map(ax_map, d, label_x=(PANEL_LABEL_X_MM - x_left * page_w) / MAP_W_MM)
    print(f"  small-country dots ({len(dots)}): "
          + ", ".join(f"{name} [{cls}]" for _, name, _, _, cls in dots))
    hist_rect, b_rect = _column(map_bot, map_h)
    col_left = x_left * page_w + COL_X * MAP_W_MM   # histogram, b and c left spines, mm
    b_label = ((PANEL_LABEL_X_MM - col_left) / COL_W_MM,
               1.0 + 0.10 * LABEL_B_REF_H * map_h / B_H_MM)
    # Scatter inset: its own axes on a white patch, above the map shapes.
    ax_sc = ax_map.inset_axes(b_rect)
    ax_sc.set_facecolor("white")
    _scatter(ax_sc, d, label_xy=b_label)
    insets = [("inset b", ax_sc), ("R_c histogram", _rc_hist(ax_map, d, hist_rect))]

    gap = (C_RIGHT * page_w - col_left - 3 * C_BLOCK_W_MM) / 2
    bot = gridspec.GridSpec(1, 3, wspace=gap / C_BLOCK_W_MM,
                            left=col_left / page_w, right=C_RIGHT,
                            top=fy(c_top), bottom=fy(c_bot))
    axes_c = _bar_row(fig, bot, d, blocks, overall, floor,
                      label_x=(PANEL_LABEL_X_MM - col_left) / C_BLOCK_W_MM)
    _class_key(fig, d, fig_h)
    return fig, fig_h, ax_map, ax_sc, axes_c, insets


def main(continuous_only=False):
    """Render Figure 2 (country positions relative to the SSP range) on the
    main analysis set (N=177).

    `continuous_only=True` drops the binary projection families (CHEN, LI,
    HOU, ZHANG) and writes Supplementary Fig. 9.
    """
    apply_nature_style()

    banner = "Figure 2 --- Country positions relative to the SSP range"
    if continuous_only:
        banner += "  (continuous-only families)"
    print("=" * 70)
    print(banner)
    print("=" * 70, flush=True)

    merged, canonical, _ = _build_table(continuous_only)
    if not continuous_only:
        _check_headline_gate(merged)

    # `overall` and the key counts come from this variant's own table.
    overall = (merged.status == "beyond").mean() * 100
    # Climate sub-panel ordered by descending % beyond (most-affected zone
    # leftmost). E_Polar is excluded by CLIMATE_SET (n=2).
    cl = sorted(CLIMATE_SET,
                key=lambda g: (merged[merged.climate_zone == g].status
                               == "beyond").mean(), reverse=True)
    blocks = [("income_group", INCOME_ORDER), ("urban_group", URBAN_ORDER),
              ("climate_zone", cl)]
    floor = _bar_floor(merged, blocks)

    fig, fig_h_mm, ax_map, ax_sc, axes_c, insets = _figure(
        merged, blocks, overall, floor)

    # Panel sizes as drawn (after the map aspect is applied).
    fig.canvas.draw()
    print(f"  page: {DOUBLE_COL * 25.4:.1f} x {fig_h_mm:.1f} mm")
    for name, ax in (("a (map)", ax_map), ("c (bars, 1 block)", axes_c[0])):
        bb = ax.get_position()
        print(f"  panel {name}: {bb.width * DOUBLE_COL * 25.4:.1f} x "
              f"{bb.height * fig_h_mm:.1f} mm")
    for name, ax in insets:
        bb = ax.get_position()
        print(f"  {name}: axes {bb.width * DOUBLE_COL * 25.4:.1f} x "
              f"{bb.height * fig_h_mm:.1f} mm at {bb.x0 * DOUBLE_COL * 25.4:.1f}"
              f"-{bb.x1 * DOUBLE_COL * 25.4:.1f} mm from the left, "
              f"{(1 - bb.y1) * fig_h_mm:.1f}-{(1 - bb.y0) * fig_h_mm:.1f} mm "
              f"from the top")

    # ── Save ──
    ensure_dir(fig_dir())
    if continuous_only:
        # Continuous-only branch: SI 9 (Fig 2 with continuous families only).
        base = "si09_continuous_fig2"
    else:
        base = "fig02_ssp_range_position"
    for ext in ["pdf", "png"]:
        out = os.path.join(fig_dir(), f"{base}.{ext}")
        # No bbox_inches="tight": it would widen the page beyond the 183 mm
        # figsize to include outside-axes artists (panel-label offsets).
        # Layout is set in page mm above.
        fig.savefig(out, dpi=DPI, facecolor="white")
        print(f"  Saved: {out}")
    plt.close(fig)
    print("Done.")


if __name__ == "__main__":
    main()
