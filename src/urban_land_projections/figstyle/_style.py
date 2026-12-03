"""
Nature-style formatting constants and helper functions.

Provides consistent styling across the figure scripts:
  - Helvetica/Arial 7–8 pt, thin spines, no top/right
  - Publication-ready dimensions (89 mm single, 183 mm double)
  - Colorblind-safe palettes
  - Panel labels, badges, legends, ADM0 choropleth
"""
import os
import matplotlib
import matplotlib.pyplot as plt
from urban_land_projections.paths import ensure_dir

# ── Dimensions (Nature specs) ─────────────────────────────────────────
# https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/
SINGLE_COL = 89 / 25.4     # 89 mm = 3.504 in
DOUBLE_COL = 183 / 25.4    # 183 mm = 7.205 in
DPI = 450                  # Nature: minimum 450 dpi for main figures
DPI_ED = 300               # Extended Data: maximum 300 dpi
DPI_SCREEN = 200           # Screen preview

# ── Font (Nature specs) ──────────────────────────────────────────────
# Panel labels: 8pt bold lowercase upright
# All other text: max 7pt, min 5pt
# Typeface: Helvetica or Arial (sans-serif)
PANEL_LABEL_SIZE = 8

# ── Wong palette (Nature color-blind safe; doi:10.1038/nmeth.1618) ────
NAT_BLUE       = "#0072B2"
NAT_SKYBLUE    = "#56B4E9"
NAT_VERMILLION = "#D55E00"
NAT_ORANGE     = "#E69F00"
NAT_GREEN      = "#009E73"
NAT_PURPLE     = "#CC79A7"
NAT_BLACK      = "#000000"
NAT_GREY       = "#888888"

# Categorical above/within/below the SSP range shorthand (ed03, si02)
ENV_ABOVE  = NAT_VERMILLION
ENV_WITHIN = NAT_SKYBLUE
ENV_BELOW  = NAT_GREEN

# Scatter marker sizing (default sets used across standalone ED/SI)
SCATTER_S        = 14   # standard dot
SCATTER_S_RING   = 36   # outlined highlight ring

# Annotation badge box style — match across all standalone figures
BADGE_BBOX = dict(boxstyle="round,pad=0.2",
                  facecolor="white", edgecolor="#bbbbbb", linewidth=0.3)

# ── rcParams ──────────────────────────────────────────────────────────

def nature_rc():
    """Return a dict of matplotlib rcParams for Nature-style figures.

    Spec source: https://research-figure-guide.nature.com/figures/
    - Font: Helvetica/Arial, 5-7pt body, 8pt panel labels
    - pdf.fonttype=42: TrueType embedding (not Type 3)
    - No top/right spines, no gridlines
    - RGB colour space (not CMYK)
    """
    return {
        # Glyphs missing from the first sans-serif font found (Nimbus Sans has
        # no U+2605 star, used in ED 2) are drawn from DejaVu Sans, which ships
        # with matplotlib. All other glyphs keep the first font.
        "font.family":       ["sans-serif", "DejaVu Sans"],
        "font.sans-serif":   ["Nimbus Sans", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset":  "custom",   # use Nimbus Sans (Helvetica-clone) for math
        "mathtext.rm":       "Nimbus Sans",
        "mathtext.it":       "Nimbus Sans:italic",
        "mathtext.bf":       "Nimbus Sans:bold",
        # No figure uses \mathcal; naming a sans font here stops the
        # "cursive font not found" lookup that the default value triggers.
        "mathtext.cal":      "Nimbus Sans",
        "mathtext.fallback": "None",
        "font.size":         7,            # max for body text
        "axes.titlesize":    7,            # ≤ 7pt (not 8, that's for panel labels only)
        "axes.labelsize":    7,
        "xtick.labelsize":   6,
        "ytick.labelsize":   6,
        "legend.fontsize":   6,
        "figure.dpi":        DPI_SCREEN,   # screen preview
        "savefig.dpi":       DPI,          # 450 for main figures
        "axes.linewidth":    0.5,
        "xtick.major.width": 0.4,
        "ytick.major.width": 0.4,
        "xtick.major.size":  2.5,
        "ytick.major.size":  2.5,
        "xtick.minor.size":  1.5,
        "ytick.minor.size":  1.5,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "lines.linewidth":   0.75,          # Nature: 0.25–1pt
        "axes.grid":         False,        # no background gridlines
        "pdf.fonttype":      42,           # TrueType (NOT Type 3)
        "ps.fonttype":       42,
        "figure.facecolor":  "white",
        "savefig.facecolor": "white",
    }


def apply_nature_style():
    """Apply Nature-style rcParams globally."""
    matplotlib.rcParams.update(nature_rc())


# ── Axes helpers ──────────────────────────────────────────────────────

def nature_axes(ax):
    """Remove top/right spines and thin remaining."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_linewidth(0.5)
    ax.tick_params(width=0.4)


def add_panel_label(ax, label, x=-0.08, y=1.05):
    """Add bold panel label, e.g. a, b, c.

    Nature spec: 8pt bold, lowercase, upright (not italic).
    """
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=PANEL_LABEL_SIZE, fontweight="bold",
            va="top", ha="right", style="normal")  # upright, not italic


# ── Grouping constants (shared across tiled figures) ─────────────────

INCOME_ORDER  = ["Low_income", "LowerMiddle_income",
                 "UpperMiddle_income", "High_income"]
INCOME_LABELS = ["Low", "Lower-middle", "Upper-middle", "High"]

URBAN_ORDER   = ["High_urban", "UpperMid_urban",
                 "LowerMid_urban", "Low_urban"]
URBAN_LABELS  = ["High urban\n(>80%)", "Upper-mid\n(60–80%)",
                 "Lower-mid\n(40–60%)", "Low urban\n(<40%)"]

# Ascending order (Low→High) for the left-to-right administrative-level grids
URBAN_ORDER_ASC  = ["Low_urban", "LowerMid_urban",
                    "UpperMid_urban", "High_urban"]
URBAN_LABELS_ASC = ["Low", "Lower-mid", "Upper-mid", "High"]

# Short-name income constants (used by fig03 and SI variants)
INCOME_COLORS = {
    "Low":         "#D55E00",   # Vermillion
    "LowerMiddle": "#E69F00",   # Orange
    "UpperMiddle": "#0072B2",   # Blue
    "High":        "#009E73",   # Bluish green
}

# Urban population share groups: (label, lo, hi, marker, size)
URBAN_GROUPS = [
    ("<40%",        0,  40, "v",  16),   # down-triangle
    ("40\u201360%", 40,  60, "D",  13),   # diamond
    ("60\u201380%", 60,  80, "s",  15),   # square
    (">80%",       80, 101, "o",  20),   # circle
]

CLIMATE_ORDER  = ["A_Tropical", "B_Arid", "C_Temperate", "D_Cold"]
CLIMATE_LABELS = ["Tropical", "Arid", "Temperate", "Cold"]


# ── Batlow colormap loader ───────────────────────────────────────────

def get_batlow():
    """Return the batlow colormap (Crameri 2018), with fallback."""
    from matplotlib.colors import LinearSegmentedColormap
    try:
        import cmcrameri  # noqa: F401
        return plt.get_cmap("cmc.batlow")
    except ImportError:
        pass
    try:
        return plt.get_cmap("batlow")
    except ValueError:
        return LinearSegmentedColormap.from_list(
            "batlow_approx",
            ["#011959", "#0E4B6E", "#38836E", "#7CB950", "#C8D439",
             "#F5E663", "#FABA39", "#F07E2B", "#C4451C", "#8B1A1A"],
            N=256,
        )


# ── Save helper ───────────────────────────────────────────────────────

def save_fig(fig, name, is_ed=False, is_si=False):
    """Save figure to scope-aware output directory.

    Scope precedence: is_ed > is_si > PAPER_SCOPE env > "main".
      "main" → 07_figures/main/   PDF (vector) + PNG @ 450 dpi
      "ed"   → 07_figures/extended_data/ PDF (vector) + JPEG @ 300 dpi (Nature ED spec)
      "si"   → 07_figures/supplementary/ PDF (vector) + PNG @ 450 dpi
    """
    from urban_land_projections.paths import fig_dir
    if is_ed:
        scope = "ed"
    elif is_si:
        scope = "si"
    else:
        scope = ""  # falls through to PAPER_SCOPE / "main"
    out = fig_dir(scope)
    ensure_dir(out)
    basename = os.path.splitext(os.path.basename(name))[0]

    if is_ed:
        # Nature ED submission: JPEG primary + PDF for archival/editing
        jpg_path = os.path.join(out, f"{basename}.jpg")
        fig.savefig(jpg_path, dpi=DPI_ED, bbox_inches="tight",
                    facecolor="white", format="jpeg",
                    pil_kwargs={"quality": 95})
        print(f"[save_fig] Saved (ED JPEG 300dpi) -> {jpg_path}")
        pdf_path = os.path.join(out, f"{basename}.pdf")
        fig.savefig(pdf_path, dpi=DPI, bbox_inches="tight", facecolor="white")
        print(f"[save_fig] Saved (ED PDF vector)  -> {pdf_path}")
        plt.close(fig)
        return jpg_path

    # main + si: PDF (vector) + PNG @ DPI
    path = os.path.join(out, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    print(f"[save_fig] Saved -> {path}")
    if name.endswith(".pdf"):
        png_path = os.path.join(out, name.replace(".pdf", ".png"))
        fig.savefig(png_path, dpi=DPI, bbox_inches="tight", facecolor="white")
        print(f"[save_fig] Saved -> {png_path}")
    plt.close(fig)
    return path


# ── Shared annotation / legend helpers ────────────────────────────────
# Used by standalone ED/SI scripts to keep stat callouts, legends, and
# corner badges visually aligned with the main figures.

_CORNER_COORDS = {
    "ne": (0.97, 0.97, "right", "top"),
    "nw": (0.03, 0.97, "left",  "top"),
    "se": (0.97, 0.03, "right", "bottom"),
    "sw": (0.03, 0.03, "left",  "bottom"),
}


def corner_badge(ax, text, corner="ne", fontsize=5.5, color="#333333",
                 fontweight="normal", boxed=True):
    """Place an annotation badge at a corner of *ax* (axes-fraction coords).

    Parameters
    ----------
    corner : {"ne","nw","se","sw"}
    boxed  : draw the rounded white BADGE_BBOX background.

    Returns the matplotlib Text artist so callers can adjust if needed.
    """
    if corner not in _CORNER_COORDS:
        raise ValueError(f"corner must be one of {list(_CORNER_COORDS)}")
    x, y, ha, va = _CORNER_COORDS[corner]
    bbox = BADGE_BBOX if boxed else None
    return ax.text(x, y, text, transform=ax.transAxes,
                   fontsize=fontsize, color=color, fontweight=fontweight,
                   ha=ha, va=va, linespacing=1.3, bbox=bbox, zorder=10)


def add_stat_badge(ax, lines, corner="nw", fontsize=5,
                   color="#444444", boxed=True):
    """Multi-line stats badge (e.g. 'r = 0.46 (n = 177)\\nr = 0.49 (n = 172)').

    Boxed by default (BADGE_BBOX) for legibility against dense scatter; pass
    boxed=False for a Nature-minimal plain-text annotation.
    """
    if isinstance(lines, (list, tuple)):
        text = "\n".join(str(s) for s in lines)
    else:
        text = str(lines)
    return corner_badge(ax, text, corner=corner, fontsize=fontsize,
                        color=color, boxed=boxed)


def bottom_legend(fig, handles, ncol, y=-0.02, title=None, fontsize=5.5,
                  handletextpad=0.4, columnspacing=1.2,
                  handlelength=1.6):
    """Centered bottom legend — Nature-style spacing, no frame."""
    leg = fig.legend(
        handles=handles, loc="lower center", ncol=ncol,
        fontsize=fontsize, frameon=False,
        bbox_to_anchor=(0.5, y),
        handletextpad=handletextpad, columnspacing=columnspacing,
        handlelength=handlelength,
        title=title, title_fontsize=max(fontsize, 6),
    )
    return leg


def adm0_choropleth(ax, value_map, color_fn, ne_to_wb=None,
                    edgecolor="#666666", linewidth=0.15,
                    nodata_color="#FFFFFF"):
    """Paint a Robinson choropleth from {wb_a3 → value} + categorical color_fn.

    *ax* must already be a cartopy GeoAxes.

    Parameters
    ----------
    value_map : {wb_a3: value} dict
    color_fn  : value → hex color (None → nodata_color)
    ne_to_wb  : optional ISO→WB code remap (Natural Earth quirks)
    """
    import cartopy.crs as ccrs
    import cartopy.io.shapereader as shpreader
    ne_to_wb = ne_to_wb or {}
    reader = shpreader.Reader(shpreader.natural_earth(
        resolution="110m", category="cultural", name="admin_0_countries"))
    ax.set_global()
    for rec in reader.records():
        iso  = rec.attributes.get("ISO_A3", "")
        adm0 = rec.attributes.get("ADM0_A3", "")
        val = None
        for code in (iso, adm0, ne_to_wb.get(iso, ""), ne_to_wb.get(adm0, "")):
            if code and code in value_map:
                val = value_map[code]
                break
        face = color_fn(val) if val is not None else nodata_color
        ax.add_geometries([rec.geometry], ccrs.PlateCarree(),
                          facecolor=face, edgecolor=edgecolor,
                          linewidth=linewidth, zorder=3)
    ax.coastlines(linewidth=0.2, color="#444444", zorder=4)


def nature_violin_box(ax, vals, x=0.5, width_v=0.65, width_b=0.18,
                      box_color="white", box_alpha=0.80,
                      median_color=NAT_BLUE, line_color=NAT_BLACK):
    """Dual violin+box composite (used by si13_15_admin_level_sensitivity.py).

    Returns (vp, bp) artists so callers can override defaults if needed.
    """
    if len(vals) < 5:
        return None, None
    vp = ax.violinplot(vals, positions=[x], vert=True,
                       showmedians=False, showextrema=False,
                       widths=width_v)
    for body in vp["bodies"]:
        body.set_facecolor("white")
        body.set_alpha(0.55)
        body.set_edgecolor("white")
        body.set_linewidth(0.6)
    bp = ax.boxplot(vals, positions=[x], widths=width_b,
                    patch_artist=True, showfliers=False, zorder=5)
    for patch in bp["boxes"]:
        patch.set_facecolor(box_color)
        patch.set_alpha(box_alpha)
        patch.set_linewidth(0.5)
        patch.set_edgecolor(line_color)
    for el in ("whiskers", "caps"):
        for line in bp[el]:
            line.set_color(line_color)
            line.set_linewidth(0.5)
    for line in bp["medians"]:
        line.set_color(median_color)
        line.set_linewidth(1.0)
    return vp, bp


# ── Placeholder panel ─────────────────────────────────────────────────

def placeholder(ax, msg):
    """Fill a panel with a grey placeholder message."""
    ax.text(0.5, 0.5, msg, ha="center", va="center",
            transform=ax.transAxes, fontsize=7, color="grey",
            style="italic")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
