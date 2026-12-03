"""
Supplementary Fig. 2 — Asymmetry of SSP-range mismatch across Africa.

Observation-based 2050 urban land fractions of the African countries of the
main analysis set (N = 53) against the SSP1-SSP5 range:
  (a) Strip chart ranked by the observation-based value: grey bar = SSP
      range at 2050 (ssp_min to ssp_max), tick = median across SSP1-SSP5,
      dot = observation-based 2050 urban land fraction (red above, grey
      within, blue below the range). The x axis is broken.
  (b) Map of the observation-based value minus the SSP median (percentage
      points; diverging scale -2 to +2).

Output: si02_africa_ssp_range_asymmetry.{png,pdf}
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
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from urban_land_projections.figstyle._style import (apply_nature_style, DOUBLE_COL, DPI, add_panel_label,
                    nature_axes, save_fig,
                    ENV_ABOVE, ENV_WITHIN, ENV_BELOW)
from urban_land_projections.paths import fig_dir, _OUT, ensure_dir
from urban_land_projections.country_sets import load_paper_countries
from urban_land_projections.pipeline_config import (EXCLUDE_CURRENT, OBS_END_YEAR, OBS_YEARS_TO_TARGET,
                                      remap_wb_a3)


from urban_land_projections.regions import AFRICA_ISO  # noqa: E402  (UN M.49 Africa: 54 states plus Western Sahara, ESH)

# Short country-code → display name
NAME = {
    "DZA": "Algeria", "EGY": "Egypt", "LBY": "Libya", "MAR": "Morocco",
    "SDN": "Sudan", "SSD": "S. Sudan", "TUN": "Tunisia",
    "BDI": "Burundi", "COM": "Comoros", "DJI": "Djibouti", "ERI": "Eritrea",
    "ETH": "Ethiopia", "KEN": "Kenya", "MDG": "Madagascar", "MWI": "Malawi",
    "MUS": "Mauritius", "MOZ": "Mozambique", "RWA": "Rwanda", "SYC": "Seychelles",
    "SOM": "Somalia", "TZA": "Tanzania", "UGA": "Uganda", "ZMB": "Zambia",
    "ZWE": "Zimbabwe",
    "AGO": "Angola", "CMR": "Cameroon", "CAF": "C. African Rep.", "TCD": "Chad",
    "COG": "Congo, Rep.", "COD": "Congo, DR", "GNQ": "Eq. Guinea",
    "GAB": "Gabon", "STP": "São Tomé",
    "BEN": "Benin", "BFA": "Burkina Faso", "CIV": "Côte d'Ivoire",
    "CPV": "Cabo Verde", "GMB": "Gambia", "GHA": "Ghana",
    "GIN": "Guinea", "GNB": "Guinea-Bissau", "LBR": "Liberia",
    "MLI": "Mali", "MRT": "Mauritania", "NER": "Niger", "NGA": "Nigeria",
    "SEN": "Senegal", "SLE": "Sierra Leone", "TGO": "Togo",
    "BWA": "Botswana", "LSO": "Lesotho", "NAM": "Namibia",
    "ZAF": "South Africa", "SWZ": "Eswatini",
}

# SSP-range class colours, as in Fig 2 and Fig 5 (within is grey, for
# red-green colour-blind readers).
C_BEYOND = "#b71c1c"   # above the SSP upper bound
C_WITHIN = "#8C98A6"   # within the SSP range
C_BELOW  = "#0072B2"   # below the SSP lower bound


def _compute_ssp_range(canonical, continuous_only=False):
    """Per-country obs_2050, SSP1-SSP5 projections, SSP range bounds,
    status flags and deviations from the cross-SSP median and the range
    top (pp).

    `continuous_only=True` drops the binary projection families (CHEN, LI,
    HOU, ZHANG) before the per-country aggregation (used by SI 12 through
    fig05).

    Rows are keyed by ISO3: the trajectory tables' WB codes are remapped
    with pipeline_config.remap_wb_a3 (DRC -> COD, ROM -> ROU, ...) so that
    AFRICA_ISO and the Natural Earth lookup match every country and all
    callers (SI 2, Fig 5, SI 12) count DR Congo.
    """
    from urban_land_projections.pipeline_config import is_binary_product
    traj_dir = os.path.join(_OUT, "03_country_series", "ADM0")
    cur = pd.read_csv(os.path.join(traj_dir,
        "urban_land_observed.csv"))
    cur = cur[(cur["year"] <= OBS_END_YEAR) &
              (~cur["product"].isin(EXCLUDE_CURRENT))]
    fut = pd.read_csv(os.path.join(traj_dir,
        "urban_land_projected.csv"))
    if continuous_only:
        n_pre = fut["product"].nunique()
        fut = fut[~fut["product"].apply(is_binary_product)].copy()
        n_post = fut["product"].nunique()
        print(f"  [continuous_only] Future products: {n_pre} -> {n_post} "
              f"(dropped binary families CHEN/LI/HOU/ZHANG)")
    fut["ssp"] = fut["product"].str.extract(r"(SSP[1-5])")[0]

    cur = cur[cur["wb_a3"].isin(canonical)]
    fut = fut[fut["wb_a3"].isin(canonical)]

    # Per-product aggregation. Baseline = per-product mean over
    # BASELINE_YEARS, then median across products. Slope = per-product
    # Theil-Sen over OBS_SLOPE_WINDOW_MAIN, then median across products.
    # Matches 01_projection_vs_observation and fig02 (Methods).
    # The baseline is centred on 2019, so 2050 lies OBS_YEARS_TO_TARGET (31)
    # years ahead of it.
    from urban_land_projections.pipeline_config import BASELINE_YEARS as _BL, OBS_SLOPE_WINDOW_MAIN as _OBS_W
    from scipy.stats import theilslopes as _ts
    rows = []
    for wb, grp in cur.groupby("wb_a3"):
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
        anchors = []
        for prod, pg in grp.groupby("product"):
            bl = pg[pg["year"].isin(_BL)]["u_mean_area"]
            if len(bl) > 0:
                anchors.append(float(bl.mean()))
        if not anchors:
            continue
        obs_baseline = float(np.median(anchors))
        rows.append({"wb_a3": wb,
                     "obs_2050": float(obs_baseline + slope_med * OBS_YEARS_TO_TARGET),
                     "obs_baseline": obs_baseline,
                     "slope_obs": slope_med})
    obs_df = pd.DataFrame(rows)

    # Per-SSP 2050 median across the projection families (urban_land_projected.csv holds one
    # RCP per SSP, pipeline_config.SCENARIO_RCP).
    fct = (fut[fut.year == 2050]
           .groupby(["wb_a3", "ssp"])["u_mean_area"].median()
           .reset_index()
           .pivot(index="wb_a3", columns="ssp", values="u_mean_area"))
    ssp_cols = ["SSP1", "SSP2", "SSP3", "SSP4", "SSP5"]
    m = obs_df.merge(fct, on="wb_a3", how="inner")
    m["wb_a3"] = remap_wb_a3(m["wb_a3"])   # WB -> ISO3 keys (see docstring)
    m["ssp_min"] = m[ssp_cols].min(axis=1)
    m["ssp_max"] = m[ssp_cols].max(axis=1)
    m["beyond_high"] = m["obs_2050"] > m["ssp_max"]
    m["beyond_low"] = m["obs_2050"] < m["ssp_min"]
    m["within"] = ~m["beyond_high"] & ~m["beyond_low"]

    # Median across SSP1-SSP5 (see _plot_map)
    m["ssp_med"] = m[ssp_cols].median(axis=1)

    # Deviations in percentage points for the plots
    m["dev_vs_median_pp"] = (m["obs_2050"] - m["ssp_med"]) * 100
    m["dev_vs_SSP5_pp"] = (m["obs_2050"] - m["ssp_max"]) * 100
    m["obs_2050_pp"] = m["obs_2050"] * 100
    m["ssp_min_pp"] = m["ssp_min"] * 100
    m["ssp_max_pp"] = m["ssp_max"] * 100
    m["ssp_med_pp"] = m["ssp_med"] * 100
    return m


def _status_color(row):
    if row["beyond_high"]:
        return C_BEYOND
    if row["beyond_low"]:
        return C_BELOW
    return C_WITHIN


def _plot_map(ax, africa_df):
    """Africa-only choropleth colored by obs_2050 − SSP median (pp).

    The reference is the cross-scenario median (median of SSP1–SSP5
    per country), not SSP2 alone — because SSP2's position in the
    SSP range is model-dependent and should not be treated as the
    "middle" scenario.

    Uses the perceptually uniform Crameri `vik` diverging palette on
    a symmetric −2 → +2 pp scale.
    """
    import cartopy.crs as ccrs
    import cartopy.io.shapereader as shpreader

    ax.set_extent([-22, 55, -38, 40], crs=ccrs.PlateCarree())
    shpname = shpreader.natural_earth(
        resolution="110m", category="cultural", name="admin_0_countries")
    reader = shpreader.Reader(shpname)
    dev_map = dict(zip(africa_df.wb_a3, africa_df.dev_vs_median_pp))

    vmin, vmax = -2.0, 2.0
    try:
        import cmcrameri.cm as cmc
        cmap = cmc.vik
    except ImportError:
        cmap = plt.get_cmap("RdBu_r")
    norm = plt.Normalize(vmin=vmin, vmax=vmax)

    for record in reader.records():
        iso = record.attributes.get("ISO_A3", "") or record.attributes.get("ADM0_A3", "")
        if iso not in AFRICA_ISO:
            continue
        dev = dev_map.get(iso, np.nan)
        color = cmap(norm(dev)) if np.isfinite(dev) else "#eeeeee"
        ax.add_geometries(
            [record.geometry], ccrs.PlateCarree(),
            facecolor=color, edgecolor="#666666",
            linewidth=0.25, zorder=3,     # Nature min line weight
        )

    ax.coastlines(linewidth=0.3, color="#333333", zorder=4)
    ax.spines["geo"].set_linewidth(0.4)

    # Horizontal colorbar with its label above the bar, inside the inset;
    # ticks below the bar.
    cax = ax.inset_axes([0.04, 0.07, 0.35, 0.030])
    import matplotlib as mpl
    cb = mpl.colorbar.ColorbarBase(
        cax, cmap=cmap, norm=norm,
        orientation="horizontal",
        ticks=[-2, -1, 0, 1, 2],
    )
    cb.ax.tick_params(labelsize=5, length=2.5, pad=1.5)
    cb.ax.set_xticks([-1.5, -0.5, 0.5, 1.5], minor=True)
    cb.ax.tick_params(which="minor", length=1.2)
    cb.outline.set_linewidth(0.4)
    cb.ax.xaxis.set_label_position("top")
    cb.set_label(
        "Obs − SSP median (pp)",
        fontsize=5.5, fontweight="normal", labelpad=1.5,
    )

    # Thin 0.3 pt grey border around panel b, visually separating it
    # from panel a.
    for spine in ax.spines.values():
        spine.set_edgecolor("#777777")
        spine.set_linewidth(0.3)


def _plot_strip_broken(ax_main, ax_zoom, africa_df):
    """Ranked per-country SSP range and observation-based point as a strip
    chart with a broken x axis."""
    nature_axes(ax_main)
    nature_axes(ax_zoom)

    # Hide inner spines so the break reads as one plot
    ax_main.spines["right"].set_visible(False)
    ax_zoom.spines["left"].set_visible(False)
    ax_zoom.tick_params(axis="y", left=False, labelleft=False, length=0)
    ax_main.tick_params(axis="y", length=0)
    ax_main.spines["left"].set_visible(False)

    df = africa_df.sort_values("obs_2050_pp",
                                ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df))

    for ax in (ax_main, ax_zoom):
        for i, row in df.iterrows():
            ax.plot(
                [row["ssp_min_pp"], row["ssp_max_pp"]], [i, i],
                color="#bbbbbb", linewidth=1.0,
                solid_capstyle="butt", zorder=2,
            )
            ax.plot(
                row["ssp_med_pp"], i, marker="|", markersize=5,
                color="#555555", linewidth=0, zorder=3,
            )
            ax.plot(
                row["obs_2050_pp"], i, marker="o", markersize=4,
                color=_status_color(row), markeredgecolor="white",
                markeredgewidth=0.4, linewidth=0, zorder=4,
            )

    # y-axis (country labels) — 5.5 pt roman so 53 rows fit inside
    # Nature's 170 mm height cap with comfortable spacing.
    ax_main.set_yticks(y_pos)
    ax_main.set_yticklabels([NAME.get(c, c) for c in df["wb_a3"]],
                             fontsize=5.5)
    for ax in (ax_main, ax_zoom):
        ax.set_ylim(-0.5, len(df) - 0.5)

    # x ranges (the break)
    ax_main.set_xlim(0, 2.2)
    ax_zoom.set_xlim(2.5, 6.6)
    ax_main.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    ax_zoom.set_xticks([3, 4, 5, 6])

    for ax in (ax_main, ax_zoom):
        ax.tick_params(axis="x", labelsize=7)

    # Break marks on both inner edges (0.6 pt)
    d = 0.012
    kwargs = dict(color="#333333", clip_on=False, linewidth=0.6)
    trans = ax_main.transAxes
    ax_main.plot((1 - d, 1 + d), (-d, +d), transform=trans, **kwargs)
    ax_main.plot((1 - d, 1 + d), (1 - d, 1 + d), transform=trans, **kwargs)
    trans = ax_zoom.transAxes
    ax_zoom.plot((-d, +d), (-d, +d), transform=trans, **kwargs)
    ax_zoom.plot((-d, +d), (1 - d, 1 + d), transform=trans, **kwargs)

    # Axis title — 7 pt roman (body max), centred on the main panel
    # where the bulk of the data live.
    ax_main.set_xlabel(
        "Urban land fraction at 2050 (% of country area)",
        fontsize=7, fontweight="normal", x=0.5, ha="center",
    )
    ax_zoom.set_xlabel("")

    # Panel label a — 8 pt bold lowercase (Nature canonical size)
    add_panel_label(ax_main, "a", x=-0.14, y=1.005)

    return df



def main():
    apply_nature_style()

    print("=" * 70)
    print("Africa SSP-range asymmetry")
    print("=" * 70, flush=True)

    canonical = set(load_paper_countries())
    m = _compute_ssp_range(canonical)

    africa = m[m["wb_a3"].isin(AFRICA_ISO)].copy()
    print(f"  Main-set total: {len(m)}  |  African main-set: {len(africa)}")
    print(f"  Beyond: {africa.beyond_high.sum()}  "
          f"Within: {africa.within.sum()}  Below: {africa.beyond_low.sum()}")

    print("\n  Deviation quantiles (pp) — Africa:")
    print(f"    obs − SSP median:  "
          f"median={africa.dev_vs_median_pp.median():+.2f},  "
          f"P10={africa.dev_vs_median_pp.quantile(.1):+.2f},  "
          f"P90={africa.dev_vs_median_pp.quantile(.9):+.2f}")
    print(f"    obs − range top:    "
          f"median={africa.dev_vs_SSP5_pp.median():+.2f},  "
          f"P10={africa.dev_vs_SSP5_pp.quantile(.1):+.2f},  "
          f"P90={africa.dev_vs_SSP5_pp.quantile(.9):+.2f}")

    # ── Figure: strip chart (panel a) on one GridSpec, Africa map
    # (panel b) as an inset axes ──
    try:
        import cartopy.crs as ccrs
    except ImportError:
        ccrs = None

    # Figure: 183 × ~159 mm, within the 170 mm height limit; 53 country rows
    # fit at 5.5 pt labels.
    fig = plt.figure(figsize=(DOUBLE_COL, DOUBLE_COL * 0.87))

    # The legend sits in the empty zone of panel a, directly above the map.
    gs_strip = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[3.0, 1.0],
        wspace=0.035,
        left=0.13, right=0.995, top=0.98, bottom=0.065,
    )
    ax_main = fig.add_subplot(gs_strip[0, 0])
    ax_zoom = fig.add_subplot(gs_strip[0, 1], sharey=ax_main)

    df_sorted = _plot_strip_broken(ax_main, ax_zoom, africa)

    # Africa map inset in the bottom-right corner of the strip chart (x from
    # 0.58 of ax_main to the right edge of ax_zoom, y up to 0.58 of ax_main).
    fig.canvas.draw()
    pm, pz = ax_main.get_position(), ax_zoom.get_position()
    map_x0 = pm.x0 + 0.58 * pm.width
    map_x1 = pz.x1
    map_y0 = pm.y0 + 0.02 * pm.height
    map_y1 = pm.y0 + 0.58 * pm.height
    map_rect = [map_x0, map_y0, map_x1 - map_x0, map_y1 - map_y0]

    if ccrs is not None:
        inset_ax = fig.add_axes(map_rect, projection=ccrs.PlateCarree())
        _plot_map(inset_ax, africa)
    else:
        inset_ax = fig.add_axes(map_rect)
        inset_ax.text(0.5, 0.5, "[cartopy not installed]",
                      ha="center", va="center",
                      transform=inset_ax.transAxes)
        inset_ax.axis("off")

    # Panel label 'b' — 8 pt bold lowercase (Nature canonical size),
    # flush-left at the top-left of the inset with a white bbox so it
    # clears the strip chart below.
    inset_ax.text(
        0.02, 0.97, "b",
        transform=inset_ax.transAxes,
        fontsize=8, fontweight="bold", ha="left", va="top",
        bbox=dict(boxstyle="square,pad=0.15", facecolor="white",
                  edgecolor="none", alpha=0.9),
    )

    # ---------- Legend (inside the plot) ----------
    # Two legend blocks (Projection; Observation-based status), left-aligned
    # above the map, in the empty upper-right zone of panel a.
    leg_forecast = [
        Line2D([0], [0], linewidth=1.0, color="#bbbbbb",
               label="SSP1–SSP5 range"),
        Line2D([0], [0], marker="|", color="#555555",
               markersize=7.5, linestyle="none",
               markeredgewidth=1.5, label="Median of SSP1–SSP5"),
    ]
    leg_status = [
        Line2D([0], [0], marker="o", color=C_BEYOND,
               markeredgecolor="white", markeredgewidth=0.6,
               markersize=5, linestyle="none",
               label="Above the SSP range"),
        Line2D([0], [0], marker="o", color=C_WITHIN,
               markeredgecolor="white", markeredgewidth=0.6,
               markersize=5, linestyle="none",
               label="Within the SSP range"),
        Line2D([0], [0], marker="o", color=C_BELOW,
               markeredgecolor="white", markeredgewidth=0.6,
               markersize=5, linestyle="none",
               label="Below the SSP range"),
    ]

    # Two groups stacked vertically and left-aligned, far enough apart that
    # the Projection block does not touch the status block below.
    leg_left_x = map_x0                  # left edge flush with map
    leg_bottom_y = map_y1 + 0.020        # about 3 mm gap above the map
    leg_top_y = leg_bottom_y + 0.050

    # Row 2 (just above the map): observation-based status. Tight spacing
    # keeps the three "... the SSP range" entries inside panel a's right edge.
    fig.legend(
        handles=leg_status, fontsize=7,
        title="Observation-based (2050)",
        loc="lower left", bbox_to_anchor=(leg_left_x, leg_bottom_y),
        ncol=3, frameon=False,
        handlelength=1.0, handletextpad=0.3,
        columnspacing=0.8,
        title_fontproperties={"weight": "normal", "size": 7},
        alignment="left",
    )
    # Row 1 (above the status row): Projection elements
    fig.legend(
        handles=leg_forecast, fontsize=7,
        title="Projection",
        loc="lower left", bbox_to_anchor=(leg_left_x, leg_top_y),
        ncol=2, frameon=False,
        handlelength=1.6, handletextpad=0.45,
        columnspacing=1.6,
        title_fontproperties={"weight": "normal", "size": 7},
        alignment="left",
    )

    # Save at fixed size without bbox_inches="tight", which would enlarge the
    # page past the 170 mm height limit; GridSpec margins set the layout.
    ensure_dir(fig_dir("si"))
    base = "si02_africa_ssp_range_asymmetry"
    for ext in ["pdf", "png"]:
        out = os.path.join(fig_dir("si"), f"{base}.{ext}")
        fig.savefig(out, dpi=DPI, facecolor="white")
        print(f"  Saved: {out}")
    plt.close(fig)
    print("\nDone.")


if __name__ == "__main__":
    main()
