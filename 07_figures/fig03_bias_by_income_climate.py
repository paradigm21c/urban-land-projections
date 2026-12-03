"""
Figure 3 — Country-level projection bias and growth-rate ratios by income and climate.

Four-panel figure (double-column, 183 mm):
  (a) Baseline (2020) projection bias (%) per country by income group:
      jittered strip with a box plot; marker shape = urban population share
      group.
  (b) Growth-rate ratio per country by income group, same layout
      (GR = projected / observed growth rate; 1 = equal growth rates).
  (c) Heatmap: climate zone x income group, cell = median baseline bias (%).
  (d) Heatmap: climate zone x income group, cell = median GR.

Data:
  - 03_country_series/ADM0/urban_land_{observed,projected}.csv  (main
    variant: SSP2 baseline bias and GR recomputed here)
  - COMPARISON_DIR / adm0_projection_vs_observation_continuous.csv
    (continuous-only variant, SI 11)
  - 02_groupings / country_groups.csv  (climate zone)
  - GROUPING_DIR / income_urbanization_groups_2024.csv  (income group,
    urban population share)
"""
matplotlib_backend = "Agg"
import matplotlib
matplotlib.use(matplotlib_backend)

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from urban_land_projections.paths import (
    COMPARISON_DIR, GROUPING_DIR,
    try_load_csv, ensure_dir, _OUT, _FIG,
)
from urban_land_projections.figstyle._style import (
    apply_nature_style, DOUBLE_COL, DPI, NAT_BLACK, PANEL_LABEL_SIZE,
    add_panel_label, save_fig, placeholder, nature_axes,
)
from urban_land_projections.pipeline_config import (
    OBS_END_YEAR, CANONICAL_CURRENT_PRODUCTS, remap_wb_a3,
)


# ── Nature colorblind-safe palette (Wong 2011, doi:10.1038/nmeth.1618) ──

INCOME_ORDER = ["Low", "LowerMiddle", "UpperMiddle", "High"]
INCOME_LABELS = ["Low", "Lower-\nmiddle", "Upper-\nmiddle", "High"]

# Urban population share groups
# (label, lo, hi, marker, size)
# Marker shape encodes the urban population share group: triangle, diamond,
# square, circle for rising share.
URB_GROUPS = [
    ("<40%",        0,  40, "v",  16),   # down-triangle (lightest)
    ("40\u201360%", 40,  60, "D",  13),   # diamond
    ("60\u201380%", 60,  80, "s",  15),   # square
    (">80%",       80, 101, "o",  20),   # circle (heaviest)
]
INCOME_COLORS = {
    "Low":         "#D55E00",   # Vermillion
    "LowerMiddle": "#E69F00",   # Orange
    "UpperMiddle": "#0072B2",   # Blue
    "High":        "#009E73",   # Bluish green
}

# ── Variant "main": SSP2, median across the five families with a 2020 value;
#    "continuous" (Supplementary Fig. 11): GAO and HE, median across SSP1–SSP5 ──
# fig03 recomputes slope_obs internally over the variant's obs window.
VARIANT = "main"


def _variant_config(variant: str):
    """Return (out_suffix, obs_window, obs_method, label, anchor_csv).

    The anchor_csv field tells the main() loader which precomputed
    anchor table to read. For the "main" variant we recompute
    SSP-filtered anchor from raw trajectories (_compute_anchor_ssp);
    for "continuous" we read the precomputed continuous-only CSV
    produced by 01_projection_vs_observation variant=continuous (SSP-median
    over the continuous families, one RCP per SSP; GAO and HE supply the 2020
    baseline and the slopes, HUANG has 2050 only).
    """
    if variant == "continuous":
        return ("__continuous", (2010, 2020), "theil_sen",
                "CONTINUOUS (GAO/HE)",
                "adm0_projection_vs_observation_continuous.csv")
    return ("", (2010, 2020), "theil_sen", "MAIN 2010-2020 Theil-Sen",
            "adm0_projection_vs_observation.csv")


def _fit_slope(x, y, method):
    if method == "theil_sen":
        from scipy.stats import theilslopes
        return theilslopes(y, x)[0]
    return np.polyfit(x, y, 1)[0]

CLIMATE_ORDER = ["A_Tropical", "B_Arid", "C_Temperate", "D_Cold", "E_Polar"]
CLIMATE_LABELS = ["Tropical", "Arid", "Temperate", "Cold", "Polar"]

# Heatmaps c and d leave out the polar zone (two countries, Tajikistan and
# Iceland), as Figure 2c does.
HEATMAP_CLIMATES = CLIMATE_ORDER[:4]
HEATMAP_CLIMATE_LABELS = CLIMATE_LABELS[:4]

# ── Country labels in a and b: one rule ──
# Fig 3 and SI 11, each on its own data: the lowest and
# highest country of every income row in a (baseline bias) and in b
# (growth-rate ratio), leaving out small island states and microstates
# (SKIP_SMALL_STATES; the next country of the row is taken), plus the highest
# baseline bias of all countries (Fig 3: São Tomé and Príncipe; SI 11:
# Somalia, also its row's highest). Ties (GR exactly 0) go to the faster
# observed growth. A country labelled in either panel is labelled in both,
# at its own position (São Tomé and Príncipe has no GR, so a only).
# Off-scale countries keep their name at the panel edge, rule or not.
# UN-OHRLLS small island developing states (UN members) that are islands,
# i.e. without the continental Belize, Guinea-Bissau, Guyana and Suriname.
SMALL_ISLAND_STATES = {
    "ATG", "BHS", "BHR", "BRB", "CPV", "COM", "CUB", "DMA", "DOM", "FJI",
    "GRD", "HTI", "JAM", "KIR", "MDV", "MHL", "FSM", "MUS", "NRU", "PLW",
    "PNG", "KNA", "LCA", "VCT", "WSM", "STP", "SYC", "SGP", "SLB", "TLS",
    "TON", "TTO", "TUV", "VUT",
}
# European microstates (ISO codes); Andorra, Malta and San Marino are among
# the 177 countries.
MICROSTATES = {"AND", "LIE", "MCO", "SMR", "MLT", "VAT"}
SKIP_SMALL_STATES = SMALL_ISLAND_STATES | MICROSTATES
# Keyed by the anchor-table code (wb_a3: ADO = Andorra).
COUNTRY_NAMES = {
    "STP": "S\u00e3o Tom\u00e9 and Pr\u00edncipe", "SOM": "Somalia",
    "KGZ": "Kyrgyzstan", "TJK": "Tajikistan", "ISL": "Iceland",
    "RWA": "Rwanda", "LBR": "Liberia", "SSD": "South Sudan",
    "BTN": "Bhutan", "MAR": "Morocco", "SWZ": "Eswatini",
    "BLZ": "Belize", "DZA": "Algeria", "XKX": "Kosovo", "SUR": "Suriname",
    "ARE": "United Arab Emirates", "NLD": "Netherlands",
    # SI 11 picks
    "MDG": "Madagascar", "NAM": "Namibia", "ZAF": "South Africa",
    "TKM": "Turkmenistan", "MDA": "Moldova", "OMN": "Oman",
    "PRT": "Portugal", "SVN": "Slovenia",
}

# Leader-line offsets (dx, dy[, ha]) in points per labelled country.
# Countries without an entry use DEFAULT_LABEL_OFFSET.
DEFAULT_LABEL_OFFSET = (0, 12)
# Fig 3: every name stays >= 0.5 mm from other text, points, whiskers and
# box edges.
LABEL_OFFSETS = {
    "a": {"ARE": (6, 10), "BLZ": (-5, -4), "BTN": (2, 7), "DZA": (5, 4),
          "ISL": (0, 14), "LBR": (0, -7), "MAR": (5, 4), "NLD": (5, 4),
          "RWA": (-4, -5), "SOM": (-1, 7), "SSD": (-5, 13, "right"),
          "STP": (-4, 5, "right"), "SUR": (4, 5), "SWZ": (9, 15),
          "XKX": (0, 9)},
    "b": {"ARE": (2, 14, "left"), "BLZ": (-11, -13), "BTN": (7, 12),
          "DZA": (9, -11, "left"), "ISL": (3, -8, "left"), "LBR": (12, 7),
          "MAR": (0, 7), "NLD": (5, 4), "RWA": (15, -9),
          "SSD": (10, 28, "left"), "SUR": (5, 4), "SWZ": (5, 4),
          "XKX": (2, 9)},
}
# SI 11 (variant "continuous"), same rule.
LABEL_OFFSETS_CONTINUOUS = {
    "a": {"BLZ": (4, -5), "BTN": (1, 7), "MDA": (13, -5), "MDG": (0, -7),
          "NAM": (5, 4), "OMN": (5, 4), "PRT": (5, 4),
          "SSD": (-6, 7, "right"), "SVN": (11, -13, "left"), "SWZ": (0, -7),
          "TKM": (-5, -13, "right"), "ZAF": (5, 4)},
    "b": {"BLZ": (-4, 10), "BTN": (4, 10), "MDA": (5, 4), "MDG": (-4, 5),
          "NAM": (0, 7), "OMN": (4, -5), "PRT": (7, -8, "left"),
          "SSD": (-4, -5), "SVN": (3, 8), "SWZ": (5, 4), "TKM": (5, -13),
          "ZAF": (4, -5, "left")},
}


def _label_offset(panel, code):
    """Leader-line offset of `code` in panel a or b for the active VARIANT."""
    offsets = LABEL_OFFSETS_CONTINUOUS if VARIANT == "continuous" else LABEL_OFFSETS
    return offsets[panel].get(code, DEFAULT_LABEL_OFFSET)


# Off-scale labels sit beside their edge arrow. In SI 11 some would run
# through a whisker cap, a point or another label; these move up (+) or down
# (-) by the given points, and a label moved this far gets a leader.
OFFSCALE_YOFF_CONTINUOUS = {
    "a": {"SOM": 11, "LBR": -10},
    "b": {"KNA": 14, "ATG": -14},
}
OFFSCALE_LEADER_MIN_PT = 8


def _offscale_yoff(panel, code, default=0):
    """Vertical offset (pt) of an off-scale label for the active VARIANT."""
    if VARIANT == "continuous":
        return OFFSCALE_YOFF_CONTINUOUS[panel].get(code, default)
    return default


def _offscale_leader(y_off):
    """Leader from a moved off-scale label (ha="right") to its edge arrow."""
    if abs(y_off) < OFFSCALE_LEADER_MIN_PT:
        return {}
    # patchA=None: start at the text corner facing the arrow, not at a
    # 2-pt padded box around the text (no bbox patch here).
    return {"arrowprops": dict(arrowstyle="-", color="#666666", lw=0.4,
                               patchA=None, shrinkA=1, shrinkB=2.5,
                               relpos=(1.0, 0.0 if y_off > 0 else 1.0))}


# ── Data loading helpers ────────────────────────────────────────────────


def _resolve_run_root(run_root):
    if run_root is not None:
        return str(run_root)
    return _OUT


def _normalise_income(raw):
    mapping = {
        "low_income": "Low", "low income": "Low",
        "lowermiddle_income": "LowerMiddle", "lower middle income": "LowerMiddle",
        "lowermiddle income": "LowerMiddle",
        "uppermiddle_income": "UpperMiddle", "upper middle income": "UpperMiddle",
        "uppermiddle income": "UpperMiddle",
        "high_income": "High", "high income": "High",
    }
    key = str(raw).strip().lower().replace("-", "")
    return mapping.get(key, raw)


def _normalise_climate(raw):
    s = str(raw).strip()
    for canon in CLIMATE_ORDER:
        if s.lower().replace(" ", "_") == canon.lower():
            return canon
        if s.lower().startswith(canon[0:2].lower()):
            return canon
    return s


def _main_set_countries():
    """Main-analysis-set codes (N=177, loader option "B") for every variant,
    whatever PAPER_SCOPE says.

    The SI 11 wrapper sets PAPER_SCOPE=si, under which the scope-aware
    load_paper_countries() would return the full coverage set (N=196).
    """
    from urban_land_projections.country_sets import load_canonical_countries
    return set(load_canonical_countries("B"))


def _load_adm_projection_vs_observation(run_root):
    """Load the ADM0 projection-vs-observation table (adm0_projection_vs_observation.csv)."""
    csv_path = os.path.join(run_root, "05_country_comparison",
                            "adm0_projection_vs_observation.csv")
    df = try_load_csv(csv_path)
    if df is None:
        return None
    # Exclude territories with no SSP projection coverage
    df = df[df["fcast_baseline"] > 0].copy()
    df = df[df["wb_a3"].isin(_main_set_countries())].copy()
    df["abs_bias_pct"] = df["bias_pct"].abs()
    return df


# SSP filter for main figure (set to None for all SSPs)
SSP_FILTER = "SSP2"


def _compute_anchor_ssp(run_root, ssp_label=SSP_FILTER):
    """Recompute anchor bias + GR from raw trajectories, filtered to one SSP.

    Returns DataFrame with columns matching _load_adm_projection_vs_observation output:
      wb_a3, obs_baseline, fcast_baseline, bias_pct, abs_bias_pct,
      slope_obs, slope_fut, GR
    """
    traj_dir = os.path.join(run_root, "03_country_series", "ADM0")
    cur_files = sorted(glob.glob(os.path.join(traj_dir, "urban_land_observed.csv")))
    fut_files = sorted(glob.glob(os.path.join(traj_dir, "urban_land_projected.csv")))  # not *_all_rcp.csv
    if not cur_files or not fut_files:
        return None

    current = pd.read_csv(cur_files[0])
    future = pd.read_csv(fut_files[0])

    # Main-analysis-set country filter (N=177), whatever PAPER_SCOPE says
    canonical = _main_set_countries()
    current = current[current["wb_a3"].isin(canonical)]
    future = future[future["wb_a3"].isin(canonical)]

    # Observed side: the canonical 6-product subset, as in 01_projection_vs_observation / fig02 /
    # 01_country_table. The other CURRENT products (ESRI's ~2x over-count,
    # CONUS-only NLCD, short or single-year products) must not enter the
    # cross-product median.
    current = current[current["product"].isin(CANONICAL_CURRENT_PRODUCTS)]

    # Clip observed to pipeline cutoff (pipeline_config.OBS_END_YEAR)
    current = current[current["year"] <= OBS_END_YEAR]

    # Filter future to SSP
    if ssp_label is not None:
        future = future[future["product"].str.contains(ssp_label, case=False)].copy()
    if future.empty:
        return None

    # ── Observed baseline: per-product mean over BASELINE_YEARS (2018-2020),
    #    then the median across products ──
    # Matches 01_projection_vs_observation / 02_group_trajectories / fig02 / fig05.
    # The window includes the 2020 projection anchor year.
    from urban_land_projections.pipeline_config import BASELINE_YEARS as _BL
    recent = current[current["year"].isin(_BL)]
    obs_per_prod = recent.groupby(["wb_a3", "product"])["u_mean_area"].mean().reset_index()
    obs_baseline = obs_per_prod.groupby("wb_a3")["u_mean_area"].median().reset_index()
    obs_baseline.columns = ["wb_a3", "obs_baseline"]

    # ── Projected baseline at 2020: median across the families' one-RCP realizations ──
    fut_2020 = future[future["year"] == 2020].copy()
    if fut_2020.empty:
        fut_2020 = future[future["year"] <= 2025].copy()
        if not fut_2020.empty:
            fut_2020 = fut_2020.loc[fut_2020.groupby("wb_a3")["year"].idxmin()]
    if fut_2020.empty:
        return None
    fcast_baseline = fut_2020.groupby("wb_a3")["u_mean_area"].median().reset_index()
    fcast_baseline.columns = ["wb_a3", "fcast_baseline"]

    # ── Merge and compute bias ──
    merged = obs_baseline.merge(fcast_baseline, on="wb_a3", how="inner").copy()
    # Relative bias: NaN where the observed baseline is <= 1e-6 (near-zero
    # denominator); such countries drop out of the bias panels.
    merged["bias_pct"] = np.where(
        merged["obs_baseline"] > 1e-6,
        (merged["fcast_baseline"] - merged["obs_baseline"])
        / merged["obs_baseline"] * 100,
        np.nan,
    )
    merged["abs_bias_pct"] = merged["bias_pct"].abs()

    # ── Observed slope (variant-matched) ──────────────────
    _out_suffix, _obs_window, _obs_method, _, _ = _variant_config(VARIANT)
    _y0, _y1 = _obs_window
    obs_slope_data = current[(current["year"] >= _y0) & (current["year"] <= _y1)]
    slopes_obs = []
    for (wb, prod), grp in obs_slope_data.groupby(["wb_a3", "product"]):
        g = grp.sort_values("year")
        if len(g) < 3:
            continue
        x = g["year"].values.astype(float)
        y = g["u_mean_area"].values.astype(float)
        if np.std(x) == 0:
            continue
        slopes_obs.append({"wb_a3": wb, "slope_obs": _fit_slope(x, y, _obs_method)})
    if slopes_obs:
        s_obs = pd.DataFrame(slopes_obs).groupby("wb_a3")["slope_obs"].median().reset_index()
    else:
        s_obs = pd.DataFrame(columns=["wb_a3", "slope_obs"])

    # ── Projected slope (2020-2050, variant-matched method) ─
    fut_slope_data = future[(future["year"] >= 2020) & (future["year"] <= 2050)]
    slopes_fut = []
    for (wb, prod), grp in fut_slope_data.groupby(["wb_a3", "product"]):
        g = grp.sort_values("year")
        if len(g) < 3:
            continue
        x = g["year"].values.astype(float)
        y = g["u_mean_area"].values.astype(float)
        if np.std(x) == 0:
            continue
        slopes_fut.append({"wb_a3": wb, "slope_fut": _fit_slope(x, y, _obs_method)})
    if slopes_fut:
        s_fut = pd.DataFrame(slopes_fut).groupby("wb_a3")["slope_fut"].median().reset_index()
    else:
        s_fut = pd.DataFrame(columns=["wb_a3", "slope_fut"])

    # ── Merge slopes and compute GR ──
    if not s_obs.empty:
        merged = merged.merge(s_obs, on="wb_a3", how="left")
    else:
        merged["slope_obs"] = np.nan
    if not s_fut.empty:
        merged = merged.merge(s_fut, on="wb_a3", how="left")
    else:
        merged["slope_fut"] = np.nan

    merged["GR"] = np.where(
        merged["slope_obs"].notna() & (merged["slope_obs"].abs() > 1e-8),
        merged["slope_fut"] / merged["slope_obs"],
        np.nan,
    )

    return merged


def _load_income_groups(grouping_dir):
    csv_path = os.path.join(grouping_dir, "income_urbanization_groups_2024.csv")
    df = try_load_csv(csv_path)
    if df is None:
        return None
    out = df[["CountryCode", "IncomeGroup"]].copy()
    out = out.rename(columns={"CountryCode": "wb_a3"})
    out["income"] = out["IncomeGroup"].apply(_normalise_income)
    return out[["wb_a3", "income"]]


def _load_climate_grouping(run_root):
    csv_path = os.path.join(run_root, "02_groupings",
                            "country_groups.csv")
    df = try_load_csv(csv_path)
    if df is None:
        return None
    col_map = {}
    for c in df.columns:
        cl = c.lower().strip()
        if cl in ("countrycode", "wb_a3"):
            col_map[c] = "wb_a3"
        elif "income" in cl and "urb" not in cl and "group" in cl:
            col_map[c] = "income_group"
        elif "kg_dominant_zone" == cl:
            col_map[c] = "climate_zone"
    df = df.rename(columns=col_map)
    if "income_group" in df.columns:
        df["income"] = df["income_group"].apply(_normalise_income)
    if "climate_zone" in df.columns:
        df["climate"] = df["climate_zone"].apply(_normalise_climate)
    return df


def _load_urban_pct():
    """Load WB urban population share (%) per country."""
    csv_path = os.path.join(GROUPING_DIR, "income_urbanization_groups_2024.csv")
    df = try_load_csv(csv_path)
    if df is None:
        return None
    col = [c for c in df.columns if "urbpct" in c.lower()]
    if not col:
        return None
    out = df[["CountryCode", col[0]]].copy()
    out.columns = ["wb_a3", "urban_pct"]
    out["urban_pct"] = pd.to_numeric(out["urban_pct"], errors="coerce")
    return out


def _with_grouping_key(anchor_df, value_col):
    """Anchor rows with `_iso3`, the code the grouping CSVs key on.

    The anchor table keys on trajectory codes (ADO/DRC/ROM/TMP/WBG), the
    grouping CSVs on AND/COD/ROU/TLS/PSE; merging on the raw code would drop
    AND, COD, ROU and TLS from panels c and d.
    """
    merged = anchor_df[["wb_a3", value_col]].copy()
    merged["_iso3"] = remap_wb_a3(merged["wb_a3"])
    return merged


def _drop_undefined_gr(merged, panel):
    """Rows with a defined growth-rate ratio; log the countries left out.

    GR is undefined when the observed slope is 0 (STP in the main run).
    Panels b and d leave such a country out of the medians and n, as
    the country table, ST 15 and the 'faster' count do.
    """
    ok = merged["GR"].notna()
    if not ok.all():
        print(f"[fig03] panel {panel}: undefined growth-rate ratio, left out: "
              + ", ".join(sorted(merged.loc[~ok, "wb_a3"].astype(str))))
    return merged[ok].copy()


def _keep_grouped(merged, panel):
    """Rows with a heatmap climate zone and income group; print n.

    The polar zone is not a heatmap row (HEATMAP_CLIMATES); its countries
    are listed with those that have no climate or income group.
    """
    ok = merged["climate"].isin(HEATMAP_CLIMATES) & merged["income"].isin(INCOME_ORDER)
    dropped = sorted(merged.loc[~ok, "wb_a3"].astype(str))
    print(f"[fig03] panel {panel}: n={int(ok.sum())} countries"
          + (f"; polar or no climate/income group: {', '.join(dropped)}" if dropped else ""))
    return merged[ok]


def _ranked(df, col, lowest):
    """Rows by `col`, extreme first; ties go to the faster observed growth."""
    s = df.dropna(subset=[col])
    if "slope_obs" not in s.columns:
        return s.sort_values(col, ascending=lowest, kind="mergesort")
    return s.sort_values([col, "slope_obs"], ascending=[lowest, False], kind="mergesort")


def _row_extreme_reasons(df):
    """Label rule (above SMALL_ISLAND_STATES): row extremes in a and b
    without small island states and microstates, plus the highest baseline
    bias of all countries."""
    reasons = {}
    for inc_name in INCOME_ORDER:
        sub = df[df["income"] == inc_name]
        for col, panel, fmt in (("bias_pct", "a", "{:+.1f}%"), ("GR", "b", "{:.2f}")):
            for lowest in (True, False):
                ranked = _ranked(sub, col, lowest)
                row = ranked[~ranked["_iso3"].isin(SKIP_SMALL_STATES)].iloc[0]
                reasons.setdefault(row["wb_a3"], []).append(
                    f"{'lowest' if lowest else 'highest'} in {panel}, {inc_name} "
                    f"({fmt.format(row[col])})")
    row = _ranked(df, "bias_pct", lowest=False).iloc[0]
    reasons.setdefault(row["wb_a3"], []).append(
        f"highest in a, all countries ({row['bias_pct']:+.1f}%)")
    return reasons


def _label_codes(anchor_df):
    """Codes labelled in panels a and b, each with the reasons it qualifies
    (the rule above SMALL_ISLAND_STATES)."""
    cols = ["wb_a3", "bias_pct", "GR"] + (["slope_obs"] if "slope_obs" in anchor_df else [])
    df = anchor_df[cols].dropna(subset=["bias_pct"]).copy()
    df["_iso3"] = remap_wb_a3(df["wb_a3"])
    inc = _load_income_groups(GROUPING_DIR)
    df = df.merge(inc.rename(columns={"wb_a3": "_iso3"}), on="_iso3", how="left")
    df = df[df["income"].isin(INCOME_ORDER)].copy()
    reasons = _row_extreme_reasons(df)
    for code, why in reasons.items():
        print(f"[fig03] label {code} ({COUNTRY_NAMES.get(code, code)}): "
              + "; ".join(why))
    return reasons


def _minus(text):
    """Typographic minus sign (U+2212), as on the axes and colour bars."""
    return text.replace("-", "\u2212")


def _annotate_country(ax, code, x_pt, y_pt, offset):
    """Country name with a short leader line; offset = (dx, dy[, ha]) in pt.

    Without ha, mostly vertical offsets centre the text over or under the
    point and mostly horizontal ones put it to the left or right. With
    ha="left"/"right" the text starts/ends at the offset, centred on it
    vertically.
    """
    x_off, y_off = offset[:2]
    if len(offset) == 3:
        ha, va = offset[2], "center"
    elif abs(x_off) > abs(y_off):
        ha, va = ("left" if x_off > 0 else "right"), "center"
    else:
        ha, va = "center", ("top" if y_off < 0 else "bottom")
    # Leader meets the text at the edge or corner facing the point.
    rel_x = {"left": 0.0, "center": 0.5, "right": 1.0}[ha]
    rel_y = 0.5 if abs(y_off) <= abs(x_off) else (0.0 if y_off > 0 else 1.0)
    ax.annotate(
        COUNTRY_NAMES.get(code, code), xy=(x_pt, y_pt),
        xytext=(x_off, y_off), textcoords="offset points",
        fontsize=5, color=NAT_BLACK, ha=ha, va=va,
        arrowprops=dict(arrowstyle="-", color="#666666", lw=0.4,
                        shrinkA=1, shrinkB=2, relpos=(rel_x, rel_y)),
        annotation_clip=False, zorder=6,
        bbox=dict(boxstyle="round,pad=0.12", fc="white",
                  ec="none", alpha=0.8),
    )


def _small_cell_label(ax, ci, ri, codes):
    """Cell with too few countries to colour: the name if n = 1, else n."""
    if len(codes) == 1:
        label = COUNTRY_NAMES.get(codes[0], codes[0])
    else:
        label = f"$n$={len(codes)}" if codes else "—"
    ax.text(ci, ri, label, ha="center", va="center", fontsize=5, color=NAT_BLACK)


# ── Heatmap headers (c, d) ──────────────────────────────────────────────
# Offsets in points from the cell edges, for ink gaps of: super-label -> rule
# 1.0 mm, rule -> tick labels 1.0 mm, tick labels -> cells 1.5 mm (descenders
# count as ink).
HDR_TICK_PAD_PT = 3.765      # tick labels -> cell edge (both axes)
HDR_HRULE_PT = 19.12         # cell top -> horizontal rule
HDR_INCOME_PT = 22.19        # cell top -> "Income group" (bottom anchor)
HDR_VRULE_PT = 12.58         # cell left -> vertical rule
HDR_CLIMATE_PT = 17.63       # cell left -> "Climate zone" (centre)
# Width and height the point-placed headers leave free: the width goes to
# the cells, the height comes off the page.
HDR_FREED_LEFT_MM = 4.23
HDR_FREED_TOP_MM = 1.29

# c/d rows and placement: rows only as tall as the rotated row labels need
# to stay >= 1.0 mm apart. c and d move right by HEAT_SHIFT_MM with their
# colour bars HEAT_BAR_GAP_MM from the cells, and the cells give up
# HEAT_TRIM_LEFT_MM on the left, so their left edge sits on the a/b left spine.
HEAT_ROW_MM = 8.2
HEAT_SHIFT_MM = 3.4
HEAT_BAR_GAP_MM = 2.05
HEAT_TRIM_LEFT_MM = 0.64
# a/b: a rule between "Income group" and the income labels, as the c/d rule
# beside "Climate zone"; points from the axes left, for ink gaps of 1.0 mm
# on both sides.
AB_RULE_PT = 24.40           # axes left -> rule
AB_YLABEL_PAD_PT = 5.70      # income labels -> "Income group" (labelpad)


def _heatmap_headers(ax):
    """Column labels under a rule with "Income group" above; row labels
    past a vertical rule with "Climate zone" outside (Fig 1 style)."""
    from matplotlib.lines import Line2D
    from matplotlib.transforms import offset_copy
    fig = ax.figure
    ax.set_xticks(range(len(INCOME_ORDER)))
    ax.set_xticklabels(["Low", "Lower-\nmiddle", "Upper-\nmiddle", "High"], ha="center")
    ax.set_yticks(range(len(HEATMAP_CLIMATES)))
    ax.set_yticklabels(HEATMAP_CLIMATE_LABELS, rotation=90, va="center")
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.tick_params(axis="both", length=0, pad=HDR_TICK_PAD_PT)
    ax.add_line(Line2D(
        [0, 1], [1, 1], color=NAT_BLACK, linewidth=0.5, clip_on=False, zorder=5,
        transform=offset_copy(ax.transAxes, fig=fig, y=HDR_HRULE_PT, units="points")))
    ax.annotate("Income group", xy=(0.5, 1), xycoords="axes fraction",
                xytext=(0, HDR_INCOME_PT), textcoords="offset points",
                ha="center", va="bottom")
    ax.add_line(Line2D(
        [0, 0], [0, 1], color=NAT_BLACK, linewidth=0.5, clip_on=False, zorder=5,
        transform=offset_copy(ax.transAxes, fig=fig, x=-HDR_VRULE_PT, units="points")))
    ax.annotate("Climate zone", xy=(0, 0.5), xycoords="axes fraction",
                xytext=(-HDR_CLIMATE_PT, 0), textcoords="offset points",
                ha="center", va="center", rotation=90)


def _income_axis_rule(ax):
    """Panel a/b: a rule over the full plot height between "Income group"
    and the income labels, styled as the c/d rule."""
    from matplotlib.transforms import offset_copy
    ax.add_line(Line2D(
        [0, 0], [0, 1], color=NAT_BLACK, linewidth=0.5, clip_on=False, zorder=5,
        transform=offset_copy(ax.transAxes, fig=ax.figure, x=-AB_RULE_PT, units="points")))
    ax.yaxis.labelpad = AB_YLABEL_PAD_PT


def _tighten_heatmap_layout(fig, top_axes, heat_axes):
    """Give the header width saved on the left to the c/d cells and take
    the height saved on top off the page.

    Panels a/b keep their distance from the page top; c/d and the colour
    bars keep theirs from the page bottom and right. The c/d letters keep
    their x and drop with the "Income group" header.
    """
    w_in, h_in = fig.get_size_inches()
    mm = 1 / 25.4
    for ax, letter in zip(heat_axes, "cd"):
        p = ax.get_position()
        h_pt = p.height * h_in * 72
        ax.annotate(letter, xy=(p.x0 - 0.15 * p.width, 1),
                    xycoords=("figure fraction", "axes fraction"),
                    xytext=(0, 0.22 * h_pt - HDR_FREED_TOP_MM * mm * 72),
                    textcoords="offset points", fontsize=PANEL_LABEL_SIZE, fontweight="bold",
                    va="top", ha="right")
        dx = HDR_FREED_LEFT_MM * mm / w_in
        ax.set_position([p.x0 - dx, p.y0, p.width + dx, p.height])
    dh = HDR_FREED_TOP_MM * mm
    boxes = [(ax, ax.get_position()) for ax in fig.axes]
    fig.set_size_inches(w_in, h_in - dh)
    for ax, p in boxes:
        y0_in = p.y0 * h_in - (dh if ax in top_axes else 0)
        ax.set_position([p.x0, y0_in / (h_in - dh), p.width, p.height * h_in / (h_in - dh)])


# Cell text: value over n as one block centred on the cell, baselines 7 pt
# apart; offsets in points from the cell centre so the ink block is centred.
CELL_VALUE_BASE_PT = 1.14
CELL_N_BASE_PT = CELL_VALUE_BASE_PT - 7.0


def _cell_text(ax, ci, ri, value_text, n_c, color):
    """Value (6 pt) over n (5 pt), one block centred on cell (ci, ri)."""
    from matplotlib.transforms import offset_copy
    for text, size, dy in ((value_text, 6, CELL_VALUE_BASE_PT),
                           (f"$n$={n_c}", 5, CELL_N_BASE_PT)):
        ax.text(ci, ri, text, ha="center", va="baseline", fontsize=size, color=color,
                transform=offset_copy(ax.transData, fig=ax.figure, y=dy, units="points"))


def _fit_heatmap_block(fig, heat_axes, row_mm, shift_mm, bar_gap_mm, trim_left_mm):
    """Set the c/d rows to `row_mm` each, anchored at the top; the cells move
    right by `shift_mm` and give up `trim_left_mm` on the left (right edge
    kept), with their colour bar `bar_gap_mm` from them.

    Headers are offsets in points from the cells, so their gaps hold. Colour
    bars keep their drawn width, shrink in height with the block and stay
    centred on it. The freed height comes off the page bottom; panels a/b
    and the letters do not move.
    """
    w_in, h_in = fig.get_size_inches()
    mm = 1 / 25.4
    saved = 0.0
    for ax in heat_axes:
        p = ax.get_position()
        h = len(HEATMAP_CLIMATES) * row_mm * mm / h_in
        dx = shift_mm * mm / w_in
        trim = trim_left_mm * mm / w_in
        ax.set_position([p.x0 + dx + trim, p.y1 - h, p.width - trim, h])
        # The colour bar's box aspect (re-applied by its extend locator in d)
        # would narrow it with its height: take its drawn box, drop aspect
        # and locator, and set width and gap explicitly. The extend
        # triangles stay outside the bar, as drawn.
        cax = ax.images[0].colorbar.ax
        loc = cax.get_axes_locator()
        cax.apply_aspect(loc(cax, None) if loc is not None else None)
        q = cax.get_position(original=False)
        cax.set_axes_locator(None)
        cax.set_box_aspect(None)
        ch = q.height * h / p.height
        cax.set_position([p.x1 + dx + bar_gap_mm * mm / w_in, p.y1 - h / 2 - ch / 2,
                          q.width, ch])
        saved = max(saved, (p.height - h) * h_in)
    boxes = [(ax, ax.get_position()) for ax in fig.axes]
    fig.set_size_inches(w_in, h_in - saved)
    for ax, p in boxes:
        y0_in = p.y0 * h_in - saved
        ax.set_position([p.x0, y0_in / (h_in - saved), p.width,
                         p.height * h_in / (h_in - saved)])


# ── Panel builders ──────────────────────────────────────────────────────


def _panel_a(ax, run_root, anchor_df_override=None, label_codes=None):
    """Horizontal box and strip plot: signed baseline projection bias (%) by
    income group; marker shape = urban population share group."""
    nature_axes(ax)

    anchor_df = anchor_df_override if anchor_df_override is not None else _load_adm_projection_vs_observation(run_root)
    income_df = _load_income_groups(GROUPING_DIR)
    urb_df = _load_urban_pct()

    if anchor_df is None:
        placeholder(ax, "adm0_projection_vs_observation.csv\nnot available")
        add_panel_label(ax, "a")
        return

    # Remap anchor codes (ADO/DRC/ROM/TMP/WBG) → ISO3 (AND/COD/ROU/TLS/PSE)
    # BEFORE the income/urban merges, since those CSVs key on ISO3.
    # Without this remap, four countries (AND, COD, ROU, TLS) silently drop at
    # the INCOME_ORDER filter when their income maps to NaN/"Unknown".
    ANCHOR_TO_WB = {"ADO": "AND", "DRC": "COD", "ROM": "ROU",
                    "TMP": "TLS", "WBG": "PSE"}
    merged = anchor_df.copy()
    merged["_iso3"] = merged["wb_a3"].map(ANCHOR_TO_WB).fillna(merged["wb_a3"])
    if income_df is not None:
        inc = income_df.rename(columns={"wb_a3": "_iso3"})
        merged = merged.merge(inc, on="_iso3", how="left")
    else:
        merged["income"] = "Unknown"
    if urb_df is not None:
        urb = urb_df.rename(columns={"wb_a3": "_iso3"})
        merged = merged.merge(urb, on="_iso3", how="left")
    else:
        merged["urban_pct"] = np.nan
    merged.drop(columns=["_iso3"], inplace=True, errors="ignore")

    merged = merged.dropna(subset=["bias_pct"])
    merged["income"] = merged["income"].fillna("Unknown")
    merged = merged[merged["income"].isin(INCOME_ORDER)]
    print(f"[fig03] panel a: n={len(merged)} countries")
    if len(merged) == 0:
        placeholder(ax, "No valid countries\nafter merging")
        add_panel_label(ax, "a")
        return

    # ── Zero-bias reference line (vertical at x=0) ──
    ax.axvline(0, color="#333333", linewidth=0.6, linestyle="-", zorder=1)

    # ── Light underestimation shading (left of 0) ──
    ax.axvspan(-200, 0, color="#fee0d2", alpha=0.2, zorder=0)

    # ── Assign urban group ──
    merged["urban_pct"] = merged["urban_pct"].fillna(50)
    merged["_urb_grp"] = ""
    for label, lo, hi, _, _ in URB_GROUPS:
        mask_u = (merged["urban_pct"] >= lo) & (merged["urban_pct"] < hi)
        merged.loc[mask_u, "_urb_grp"] = label

    # Reversed y-positions: Low at top (y=3), High at bottom (y=0)
    y_positions = np.arange(len(INCOME_ORDER))[::-1]
    income_y = {inc: y_positions[i] for i, inc in enumerate(INCOME_ORDER)}

    # ── Pre-compute jitter ──
    rng = np.random.default_rng(42)
    merged["_jitter_y"] = np.nan
    for inc in INCOME_ORDER:
        mask = merged["income"] == inc
        n_pts = mask.sum()
        if n_pts == 0:
            continue
        jitter = rng.uniform(-0.25, 0.25, n_pts)
        merged.loc[mask, "_jitter_y"] = income_y[inc] + jitter

    # ── Fixed x-range; off-scale points are drawn at the edge and annotated ──
    X_MIN, X_MAX = -100.0, 80.0
    merged["_clipped"] = (merged["bias_pct"] < X_MIN) | (merged["bias_pct"] > X_MAX)
    merged["_bias_plot"] = merged["bias_pct"].clip(lower=X_MIN + 2, upper=X_MAX - 2)

    # Country labels for off-scale annotations
    _LABEL_MAP = {
        "BTN": "Bhutan", "STP": "São Tomé", "VCT": "St. Vincent",
        "ARE": "UAE", "SSD": "S. Sudan", "ISL": "Iceland",
        "CAF": "C.A.R.", "MRT": "Mauritania", "TCD": "Chad",
        "NER": "Niger", "ERI": "Eritrea", "SOM": "Somalia",
        "PNG": "Papua New Guinea", "MNG": "Mongolia", "GUY": "Guyana",
        "NAM": "Namibia", "LBR": "Liberia",
    }

    # ── Jittered strip: in-range points only ──
    for inc in INCOME_ORDER:
        for label, lo, hi, marker, msz in URB_GROUPS:
            mask = ((merged["income"] == inc) & (merged["_urb_grp"] == label)
                    & (~merged["_clipped"]))
            sub = merged[mask]
            if len(sub) == 0:
                continue
            ax.scatter(
                sub["bias_pct"].values,
                sub["_jitter_y"].values,
                s=msz, c=INCOME_COLORS[inc], marker=marker,
                alpha=0.55, edgecolors="#444444", linewidths=0.2,
                zorder=3,
            )

    # ── Off-scale markers: triangle arrows at axis edge + annotation ──
    clipped = merged[merged["_clipped"]]
    for _, row in clipped.iterrows():
        edge_x = X_MAX - 2 if row["bias_pct"] > X_MAX else X_MIN + 2
        arrow = ">" if row["bias_pct"] > X_MAX else "<"
        ax.scatter(
            [edge_x], [row["_jitter_y"]],
            s=20, c=INCOME_COLORS.get(row["income"], "#888888"),
            marker=arrow,
            edgecolors="#222222", linewidths=0.4, zorder=5)
        name = _LABEL_MAP.get(row["wb_a3"], row["wb_a3"])
        y_off = _offscale_yoff("a", row["wb_a3"])
        ax.annotate(
            _minus(f"{name} {row['bias_pct']:+.0f}%"),
            xy=(edge_x, row["_jitter_y"]),
            xytext=(-4 if row["bias_pct"] > X_MAX else 4, y_off),
            textcoords="offset points",
            fontsize=5.0, color="black", style="normal",
            ha="right" if row["bias_pct"] > X_MAX else "left",
            va="center", zorder=6, **_offscale_leader(y_off))

    # ── Horizontal boxplot overlay (uses full bias_pct, not clipped) ──
    box_data = [merged.loc[merged["income"] == inc, "bias_pct"].dropna().values
                for inc in INCOME_ORDER]
    bp = ax.boxplot(
        box_data, positions=y_positions, widths=0.45,
        patch_artist=True, showfliers=False, vert=False, zorder=4,
    )
    for patch, inc in zip(bp["boxes"], INCOME_ORDER):
        patch.set_facecolor(INCOME_COLORS[inc])
        patch.set_alpha(0.22)
        patch.set_linewidth(0.6)
        patch.set_edgecolor("#333333")
    for element in ("whiskers", "caps"):
        for line in bp[element]:
            line.set_linewidth(0.5)
            line.set_color("#555555")
    for line in bp["medians"]:
        line.set_linewidth(1.2)
        line.set_color("#111111")

    # ── Median annotations (below each box) ──
    for inc in INCOME_ORDER:
        sub = merged[merged["income"] == inc]
        med = sub["bias_pct"].median()
        y_pos = income_y[inc]
        ax.text(med, y_pos - 0.32, _minus(f"{med:.0f}%"),
                fontsize=6, color=NAT_BLACK,
                ha="center", va="top")

    # ── Y-axis labels ──
    _inc_labels = {"Low": "Low", "LowerMiddle": "Lower-\nmiddle",
                   "UpperMiddle": "Upper-\nmiddle", "High": "High"}
    ax.set_yticks(y_positions)
    ax.set_yticklabels([_inc_labels[inc] for inc in INCOME_ORDER])
    ax.set_xlabel("Baseline bias (%)")
    ax.set_ylim(-0.7, len(INCOME_ORDER) - 0.3)
    ax.set_xlim(X_MIN, X_MAX)
    ax.tick_params(axis="y", length=0)

    # ── n-counts on right side ──
    for inc in INCOME_ORDER:
        n = (merged["income"] == inc).sum()
        ax.text(1.02, income_y[inc], f"$n$={n}",
                transform=ax.get_yaxis_transform(),
                fontsize=5, color=NAT_BLACK, va="center", ha="left")

    # ── Direction labels ──
    ax.text(0.01, 0.99, "Underestimate", transform=ax.transAxes,
            fontsize=5, color="black", alpha=1.0, va="top",
            ha="left", style="normal")
    ax.text(0.99, 0.99, "Overestimate", transform=ax.transAxes,
            fontsize=5, color="black", alpha=1.0, va="top",
            ha="right", style="normal")

    # ── Country labels: the rule in _label_codes ──
    # Off-scale countries already carry their name at the panel edge.
    codes = label_codes if label_codes is not None else _label_codes(anchor_df)
    on_scale = merged["wb_a3"].isin(codes) & ~merged["_clipped"]
    for _, row in merged[on_scale].iterrows():
        if np.isnan(row["_jitter_y"]):
            continue
        _annotate_country(ax, row["wb_a3"], row["bias_pct"], row["_jitter_y"],
                          _label_offset("a", row["wb_a3"]))

    # ── Y-axis title ──
    ax.set_ylabel("Income group")
    _income_axis_rule(ax)

    # Match x with panels c/d (-0.15) for column-alignment across rows.
    # y is lower than c/d (1.08 vs 1.22) because panels a/b have no
    # "Income group" super-header and a y of 1.22 would clip the figure top.
    add_panel_label(ax, "a", x=-0.15, y=1.08)


def _panel_b(ax, run_root, anchor_df_override=None, label_codes=None):
    """Horizontal box and strip plot: growth-rate ratio (GR = projected /
    observed growth rate) by income group. GR = 1: equal rates; GR < 1: the
    projection grows more slowly. Same layout as panel a."""
    nature_axes(ax)

    anchor_df = anchor_df_override if anchor_df_override is not None else _load_adm_projection_vs_observation(run_root)
    income_df = _load_income_groups(GROUPING_DIR)
    urb_df = _load_urban_pct()

    if anchor_df is None:
        placeholder(ax, "adm0_projection_vs_observation.csv\nnot available")
        add_panel_label(ax, "b")
        return

    # Remap anchor codes (ADO/DRC/ROM/TMP/WBG) → ISO3 (AND/COD/ROU/TLS/PSE)
    # BEFORE the income/urban merges, since those CSVs key on ISO3.
    # Without this remap, four countries (AND, COD, ROU, TLS) silently drop at
    # the INCOME_ORDER filter when their income maps to NaN/"Unknown".
    ANCHOR_TO_WB = {"ADO": "AND", "DRC": "COD", "ROM": "ROU",
                    "TMP": "TLS", "WBG": "PSE"}
    merged = anchor_df.copy()
    merged["_iso3"] = merged["wb_a3"].map(ANCHOR_TO_WB).fillna(merged["wb_a3"])
    if income_df is not None:
        inc = income_df.rename(columns={"wb_a3": "_iso3"})
        merged = merged.merge(inc, on="_iso3", how="left")
    else:
        merged["income"] = "Unknown"
    if urb_df is not None:
        urb = urb_df.rename(columns={"wb_a3": "_iso3"})
        merged = merged.merge(urb, on="_iso3", how="left")
    else:
        merged["urban_pct"] = np.nan
    merged.drop(columns=["_iso3"], inplace=True, errors="ignore")
    merged["income"] = merged["income"].fillna("Unknown")

    # Keep countries with an income group
    merged = merged[merged["income"].isin(INCOME_ORDER)].copy()

    # Reversed y-positions: Low at top (worst), High at bottom
    y_positions = np.arange(len(INCOME_ORDER))[::-1]
    income_y = {inc: y_positions[i] for i, inc in enumerate(INCOME_ORDER)}

    # ── Pre-compute jitter ──
    # Drawn before the countries with an undefined GR are dropped, so the
    # point positions, and the label offsets set for them, do not depend on it.
    rng = np.random.default_rng(99)
    merged["_jitter_y"] = np.nan
    for inc in INCOME_ORDER:
        mask = merged["income"] == inc
        n_pts = mask.sum()
        if n_pts == 0:
            continue
        jitter = rng.uniform(-0.25, 0.25, n_pts)
        merged.loc[mask, "_jitter_y"] = income_y[inc] + jitter

    merged = _drop_undefined_gr(merged, "b")
    merged["GR"] = merged["GR"].clip(lower=0)
    print(f"[fig03] panel b: n={len(merged)} countries")

    if len(merged) == 0:
        placeholder(ax, "No valid GR data")
        add_panel_label(ax, "b")
        return

    # ── Assign urban group ──
    merged["urban_pct"] = merged["urban_pct"].fillna(50)
    merged["_urb_grp"] = ""
    for label, lo, hi, _, _ in URB_GROUPS:
        mask_u = (merged["urban_pct"] >= lo) & (merged["urban_pct"] < hi)
        merged.loc[mask_u, "_urb_grp"] = label

    # ── Reference line at GR = 1 (equal growth rates) ──
    ax.axvline(1, color="#333333", linewidth=0.6, linestyle="-", zorder=1)

    # ── Shading: underestimate region (left of 1) ──
    ax.axvspan(-1, 1, color="#fee0d2", alpha=0.2, zorder=0)

    # ── Fixed x-range; clip GR > 3 to edge + annotate ──
    GR_MIN, GR_MAX = -0.05, 3.0
    merged["_gr_clipped"] = merged["GR"] > GR_MAX
    merged["_gr_plot"] = merged["GR"].clip(lower=0, upper=GR_MAX - 0.08)

    _GR_LABEL_MAP = {
        "NLD": "Netherlands",
        "DEU": "Germany", "USA": "USA", "EGY": "Egypt",
        "GBR": "UK", "JPN": "Japan", "KOR": "S. Korea",
        "ZAF": "S. Africa", "CHN": "China", "IND": "India",
        "NGA": "Nigeria", "BRA": "Brazil", "ARE": "UAE",
        "SAU": "Saudi Arabia", "AUS": "Australia",
        "SOM": "Somalia", "MLD": "Maldives", "SDN": "Sudan",
        "ETH": "Ethiopia", "MDG": "Madagascar", "COM": "Comoros",
        "GAB": "Gabon", "STP": "S\u00e3o Tom\u00e9",
        "MNG": "Mongolia", "ISL": "Iceland", "BTN": "Bhutan",
        "TCD": "Chad", "NER": "Niger", "SSD": "S. Sudan",
        "ERI": "Eritrea", "CAF": "C.A.R.", "NAM": "Namibia",
        "MRT": "Mauritania", "GUY": "Guyana", "PNG": "Papua New Guinea",
        "VCT": "St. Vincent", "RUS": "Russia", "MEX": "Mexico",
        "IDN": "Indonesia", "PAK": "Pakistan", "TUR": "Turkey",
        "KNA": "Saint Kitts and Nevis", "ATG": "Antigua and Barbuda",
    }

    # ── Jittered strip: in-range points only ──
    for inc in INCOME_ORDER:
        for label, lo, hi, marker, msz in URB_GROUPS:
            mask = ((merged["income"] == inc) & (merged["_urb_grp"] == label)
                    & (~merged["_gr_clipped"]))
            sub = merged[mask]
            if len(sub) == 0:
                continue
            ax.scatter(
                sub["GR"].values,
                sub["_jitter_y"].values,
                s=msz, c=INCOME_COLORS[inc], marker=marker,
                alpha=0.55, edgecolors="#444444", linewidths=0.2,
                zorder=3,
            )

    # ── Off-scale markers: GR > 3 get triangle arrows at right edge ──
    # Per-country y-offset (pt) for clipped labels: Netherlands is lifted to
    # clear its neighbouring label. SI 11
    # (KNA and ATG in the High row) uses OFFSCALE_YOFF_CONTINUOUS.
    _CLIP_YOFF = {"NLD": 6}
    clipped_gr = merged[merged["_gr_clipped"]]
    for _, row in clipped_gr.iterrows():
        edge_x = GR_MAX - 0.08
        ax.scatter(
            [edge_x], [row["_jitter_y"]],
            s=20, c=INCOME_COLORS.get(row["income"], "#888888"),
            marker=">",
            edgecolors="#222222", linewidths=0.4, zorder=5)
        name = COUNTRY_NAMES.get(row["wb_a3"],
                                 _GR_LABEL_MAP.get(row["wb_a3"], row["wb_a3"]))
        y_off = _offscale_yoff("b", row["wb_a3"], _CLIP_YOFF.get(row["wb_a3"], 0))
        ax.annotate(
            f"{name} {row['GR']:.1f}\u00d7",
            xy=(edge_x, row["_jitter_y"]),
            xytext=(-4, y_off),
            textcoords="offset points",
            fontsize=5.0, color="black", style="normal",
            ha="right", va="center", zorder=6, **_offscale_leader(y_off))

    # ── Horizontal boxplot overlay (uses full GR, not clipped) ──
    box_data = [merged.loc[merged["income"] == inc, "GR"].dropna().values
                for inc in INCOME_ORDER]
    bp = ax.boxplot(
        box_data, positions=y_positions, widths=0.45,
        patch_artist=True, showfliers=False, vert=False, zorder=4,
    )
    for patch, inc in zip(bp["boxes"], INCOME_ORDER):
        patch.set_facecolor(INCOME_COLORS[inc])
        patch.set_alpha(0.22)
        patch.set_linewidth(0.6)
        patch.set_edgecolor("#333333")
    for element in ("whiskers", "caps"):
        for line in bp[element]:
            line.set_linewidth(0.5)
            line.set_color("#555555")
    for line in bp["medians"]:
        line.set_linewidth(1.2)
        line.set_color("#111111")

    # ── Median annotations ──
    for inc in INCOME_ORDER:
        sub = merged[merged["income"] == inc]
        med = sub["GR"].median()
        y_pos = income_y[inc]
        ax.text(med, y_pos - 0.32,
                f"{med:.2f}",
                fontsize=6, color=NAT_BLACK,
                ha="center", va="top")

    # ── Axis labels ──
    _inc_labels = {"Low": "Low", "LowerMiddle": "Lower-\nmiddle",
                   "UpperMiddle": "Upper-\nmiddle", "High": "High"}
    ax.set_yticks(y_positions)
    ax.set_yticklabels([_inc_labels[inc] for inc in INCOME_ORDER])
    ax.set_ylabel("Income group")
    _income_axis_rule(ax)
    ax.set_xlabel("Growth-rate ratio (projected / observed)")
    ax.set_ylim(-0.7, len(INCOME_ORDER) - 0.3)
    ax.set_xlim(GR_MIN, GR_MAX)
    ax.tick_params(axis="y", length=0)

    # ── Direction labels ──
    ax.text(0.01, 0.99, "Underestimate", transform=ax.transAxes,
            fontsize=5, color="black", alpha=1.0, va="top",
            ha="left", style="normal")
    ax.text(0.99, 0.99, "Overestimate", transform=ax.transAxes,
            fontsize=5, color="black", alpha=1.0, va="top",
            ha="right", style="normal")

    # ── n-counts on right side ──
    for inc in INCOME_ORDER:
        n = (merged["income"] == inc).sum()
        ax.text(1.02, income_y[inc], f"$n$={n}",
                transform=ax.get_yaxis_transform(),
                fontsize=5, color=NAT_BLACK, va="center", ha="left")

    # ── Country labels: the rule in _label_codes ──
    # Off-scale countries already carry their name at the right edge.
    codes = label_codes if label_codes is not None else _label_codes(anchor_df)
    on_scale = merged["wb_a3"].isin(codes) & ~merged["_gr_clipped"]
    for _, row in merged[on_scale].iterrows():
        _annotate_country(ax, row["wb_a3"], row["GR"], row["_jitter_y"],
                          _label_offset("b", row["wb_a3"]))

    # Match panel a placement.
    add_panel_label(ax, "b", x=-0.15, y=1.08)


def _panel_c(ax, run_root, anchor_df_override=None):
    """Heatmap: climate x income, cell = median baseline bias (%).

    The signed median, coloured in the same direction as d (low = pink =
    larger shortfall).
    """
    nature_axes(ax)

    anchor_df = anchor_df_override if anchor_df_override is not None else _load_adm_projection_vs_observation(run_root)
    climate_df = _load_climate_grouping(run_root)
    income_df = _load_income_groups(GROUPING_DIR)

    if anchor_df is None or climate_df is None:
        placeholder(ax, "Data not available")
        add_panel_label(ax, "c")
        return

    merged = _with_grouping_key(anchor_df, "bias_pct")

    if "wb_a3" in climate_df.columns and "climate" in climate_df.columns:
        clim_slim = (climate_df[["wb_a3", "climate"]].drop_duplicates("wb_a3")
                     .rename(columns={"wb_a3": "_iso3"}))
        merged = merged.merge(clim_slim, on="_iso3", how="left")
    else:
        placeholder(ax, "Climate column not found")
        add_panel_label(ax, "c")
        return

    if income_df is not None:
        merged = merged.merge(income_df.rename(columns={"wb_a3": "_iso3"}),
                              on="_iso3", how="left")
    else:
        merged["income"] = "Unknown"

    merged = _keep_grouped(merged, "c")

    if len(merged) == 0:
        placeholder(ax, "No valid countries")
        add_panel_label(ax, "c")
        return

    # Build grid: median baseline bias per climate x income
    n_rows, n_cols = len(HEATMAP_CLIMATES), len(INCOME_ORDER)
    grid = np.full((n_rows, n_cols), np.nan)
    n_countries = np.zeros((n_rows, n_cols), dtype=int)
    cell_codes = {}

    for (clim, inc), sub in merged.groupby(["climate", "income"]):
        ri = HEATMAP_CLIMATES.index(clim)
        ci = INCOME_ORDER.index(inc)
        grid[ri, ci] = sub["bias_pct"].median()
        n_countries[ri, ci] = len(sub)
        cell_codes[ri, ci] = list(sub["_iso3"])

    # Batlow reversed (Crameri 2018 perceptually uniform), as in d: the most
    # negative median (largest shortfall) is pink, the smallest dark blue.
    try:
        import cmcrameri  # noqa: F401
        _cmap = plt.get_cmap("cmc.batlow_r")
    except ImportError:
        _cmap = "YlOrRd_r"

    # Mask cells with n < 3 as unreliable
    MIN_N = 3
    grid_display = grid.copy()
    grid_display[n_countries < MIN_N] = np.nan

    valid_c = grid_display[np.isfinite(grid_display)]
    if len(valid_c) > 0:
        # 1.10 x the largest shortfall to 0.85 x the smallest.
        vmin_c = max(-100, valid_c.min() * 1.10)
        vmax = valid_c.max() * (0.85 if valid_c.max() < 0 else 1.10)
    else:
        vmin_c, vmax = -100, 0
    im = ax.imshow(grid_display, cmap=_cmap, aspect="auto", vmin=vmin_c, vmax=vmax)
    # Text contrast on the magnitude: white text on the dark (small-
    # shortfall) cells.
    mag_max = max(abs(vmin_c), abs(vmax))

    # Cell annotations with adaptive contrast
    for ri in range(n_rows):
        for ci in range(n_cols):
            val = grid[ri, ci]
            n_c = n_countries[ri, ci]
            if n_c < MIN_N:
                # Insufficient data: country name if n = 1
                _small_cell_label(ax, ci, ri, cell_codes.get((ri, ci), []))
            else:
                frac = abs(val) / mag_max if mag_max > 0 else 0
                text_color = "white" if frac < 0.45 else NAT_BLACK
                _cell_text(ax, ci, ri, _minus(f"{val:.0f}%"), n_c, text_color)

    # Thin grid lines between cells
    # Unclipped, so the outer border also covers the image's last pixel
    # column/row, which the raster can draw past the axes edge.
    for ri in range(n_rows + 1):
        ax.axhline(ri - 0.5, color="white", linewidth=1.0, clip_on=False)
    for ci in range(n_cols + 1):
        ax.axvline(ci - 0.5, color="white", linewidth=1.0, clip_on=False)

    _heatmap_headers(ax)

    # Tick labels carry a minus sign; 5-pt ticks (as d) and a tight label
    # keep the label clear of d's "Climate zone".
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.06, shrink=0.85)
    cb.set_label("Median baseline bias (%)", fontsize=6, labelpad=2)
    cb.ax.tick_params(width=0.3, labelsize=5)
    cb.outline.set_linewidth(0.3)

    for spine in ax.spines.values():
        spine.set_visible(False)

    # Panel letter: drawn in main() by _tighten_heatmap_layout.


def _panel_d(ax, run_root, anchor_df_override=None):
    """Heatmap: climate x income, cell = median growth-rate ratio (GR)."""
    nature_axes(ax)

    anchor_df = anchor_df_override if anchor_df_override is not None else _load_adm_projection_vs_observation(run_root)
    climate_df = _load_climate_grouping(run_root)
    income_df = _load_income_groups(GROUPING_DIR)

    if anchor_df is None or climate_df is None:
        placeholder(ax, "Data not available")
        add_panel_label(ax, "d")
        return

    merged = _drop_undefined_gr(_with_grouping_key(anchor_df, "GR"), "d")
    merged["GR"] = merged["GR"].clip(lower=0)

    if "wb_a3" in climate_df.columns and "climate" in climate_df.columns:
        clim_slim = (climate_df[["wb_a3", "climate"]].drop_duplicates("wb_a3")
                     .rename(columns={"wb_a3": "_iso3"}))
        merged = merged.merge(clim_slim, on="_iso3", how="left")
    else:
        placeholder(ax, "Climate column not found")
        add_panel_label(ax, "d")
        return

    if income_df is not None:
        merged = merged.merge(income_df.rename(columns={"wb_a3": "_iso3"}),
                              on="_iso3", how="left")
    else:
        merged["income"] = "Unknown"

    merged = _keep_grouped(merged, "d")

    if len(merged) == 0:
        placeholder(ax, "No valid countries")
        add_panel_label(ax, "d")
        return

    # Build grid: median growth-rate ratio per climate x income
    n_rows, n_cols = len(HEATMAP_CLIMATES), len(INCOME_ORDER)
    grid = np.full((n_rows, n_cols), np.nan)
    n_countries = np.zeros((n_rows, n_cols), dtype=int)
    cell_codes = {}

    for (clim, inc), sub in merged.groupby(["climate", "income"]):
        ri = HEATMAP_CLIMATES.index(clim)
        ci = INCOME_ORDER.index(inc)
        grid[ri, ci] = sub["GR"].median()
        n_countries[ri, ci] = len(sub)
        cell_codes[ri, ci] = list(sub["_iso3"])

    # Reversed batlow: lower GR is pink (slower projected growth), higher GR
    # dark blue. The range [0.2, 0.8] spans the cell medians; GR = 1 lies
    # beyond the colour bar (extend arrows).
    try:
        import cmcrameri  # noqa: F401
        _cmap = plt.get_cmap("cmc.batlow_r")
    except ImportError:
        _cmap = "YlOrRd_r"

    # Mask cells with n < 3
    MIN_N = 3
    grid_display = grid.copy()
    grid_display[n_countries < MIN_N] = np.nan

    VMIN_D, VMAX_D = 0.2, 0.8
    im = ax.imshow(grid_display, cmap=_cmap, aspect="auto",
                   vmin=VMIN_D, vmax=VMAX_D)

    # Cell annotations — white text on dark (higher GR) backgrounds,
    # dark text on bright (lower GR) backgrounds. Normalise val within
    # [VMIN_D, VMAX_D] so clipped extremes use the endpoint colors.
    for ri in range(n_rows):
        for ci in range(n_cols):
            val = grid[ri, ci]
            n_c = n_countries[ri, ci]
            if n_c < MIN_N:
                _small_cell_label(ax, ci, ri, cell_codes.get((ri, ci), []))
            else:
                frac = (np.clip(val, VMIN_D, VMAX_D) - VMIN_D) / (VMAX_D - VMIN_D) \
                    if not np.isnan(val) else 0
                text_color = "white" if frac > 0.55 else NAT_BLACK
                _cell_text(ax, ci, ri, f"{val:.2f}", n_c, text_color)

    # Grid lines
    # Unclipped, so the outer border also covers the image's last pixel
    # column/row, which the raster can draw past the axes edge.
    for ri in range(n_rows + 1):
        ax.axhline(ri - 0.5, color="white", linewidth=1.0, clip_on=False)
    for ci in range(n_cols + 1):
        ax.axvline(ci - 0.5, color="white", linewidth=1.0, clip_on=False)

    _heatmap_headers(ax)

    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.06, shrink=0.85,
                      ticks=[0.2, 0.4, 0.6, 0.8], extend="both")
    cb.set_label("Median growth-rate ratio", fontsize=6)
    cb.ax.tick_params(width=0.3, labelsize=5)
    cb.outline.set_linewidth(0.3)

    for spine in ax.spines.values():
        spine.set_visible(False)

    # Panel letter: drawn in main() by _tighten_heatmap_layout.


# ── Main ────────────────────────────────────────────────────────────────


def _variant_anchor(rr):
    """Anchor table of the active VARIANT, on the main analysis set (N=177).

    "continuous": the precomputed continuous-only table from
    01_projection_vs_observation (SSP-median over the continuous families;
    GAO and HE supply the baseline and slopes). main: recomputed for SSP2 by
    _compute_anchor_ssp.
    """
    _, _, _, _, anchor_csv_name = _variant_config(VARIANT)
    main_set = _main_set_countries()
    universe = f"main set, N={len(main_set)}"
    if VARIANT == "continuous":
        csv_path = os.path.join(rr, "05_country_comparison", anchor_csv_name)
        anchor_ssp = try_load_csv(csv_path)
        if anchor_ssp is not None:
            anchor_ssp = anchor_ssp[anchor_ssp["fcast_baseline"] > 0].copy()
            anchor_ssp = anchor_ssp[anchor_ssp["wb_a3"].isin(main_set)].copy()
            anchor_ssp["abs_bias_pct"] = anchor_ssp["bias_pct"].abs()
            print(f"[fig03] Loaded precomputed continuous anchor: "
                  f"{len(anchor_ssp)} countries ({universe})")
        return anchor_ssp
    print(f"[fig03] Computing anchor metrics for SSP_FILTER={SSP_FILTER!r} ...")
    anchor_ssp = _compute_anchor_ssp(rr, ssp_label=SSP_FILTER)
    if anchor_ssp is None:
        raise RuntimeError(
            f"[fig03] {SSP_FILTER} recompute failed: 03_country_series/ADM0 trajectories "
            f"missing, or no {SSP_FILTER} projection rows near 2020. Fig. 3 shows "
            f"{SSP_FILTER}; it is not drawn from the SSP1-SSP5 median table instead.")
    print(f"[fig03] SSP-filtered anchor: {len(anchor_ssp)} countries ({universe})")
    return anchor_ssp


def main(run_root=None, variant: str | None = None):
    apply_nature_style()

    global VARIANT
    if variant is not None:
        VARIANT = variant
    _, _, _, variant_label, _ = _variant_config(VARIANT)

    rr = _resolve_run_root(run_root)

    import matplotlib.gridspec as gridspec

    # Height multiplier 0.92 → 183 × 168.4 mm figsize, under Nature's
    # 170 mm ceiling. Explicit gridspec margins (left/right/top/bottom)
    # let a no-tight save fill the full 183 mm width (see save block).
    fig = plt.figure(figsize=(DOUBLE_COL, DOUBLE_COL * 0.92))
    gs = gridspec.GridSpec(
        2, 2,
        figure=fig,
        height_ratios=[1.0, 1.0],
        width_ratios=[1.0, 1.0],
        hspace=0.34,
        wspace=0.30,
        left=0.07, right=0.935,
        top=0.95, bottom=0.045,
    )

    ax_a = fig.add_subplot(gs[0, 0])   # top left
    ax_b = fig.add_subplot(gs[0, 1])   # top right
    ax_c = fig.add_subplot(gs[1, 0])   # bottom left
    ax_d = fig.add_subplot(gs[1, 1])   # bottom right

    print(f"[fig03] Variant: {variant_label}")
    anchor_ssp = _variant_anchor(rr)

    label_codes = _label_codes(anchor_ssp)
    _panel_a(ax_a, rr, anchor_df_override=anchor_ssp, label_codes=label_codes)
    _panel_b(ax_b, rr, anchor_df_override=anchor_ssp, label_codes=label_codes)
    _panel_c(ax_c, rr, anchor_df_override=anchor_ssp)
    _panel_d(ax_d, rr, anchor_df_override=anchor_ssp)
    _tighten_heatmap_layout(fig, (ax_a, ax_b), (ax_c, ax_d))
    _fit_heatmap_block(fig, (ax_c, ax_d), HEAT_ROW_MM, HEAT_SHIFT_MM,
                       HEAT_BAR_GAP_MM, HEAT_TRIM_LEFT_MM)

    # ── Marker key (shared by a and b) in panel a's top-right corner, below
    #    the Underestimate/Overestimate labels ──
    from matplotlib.lines import Line2D as _L2D
    urb_handles = [
        _L2D([], [], marker=m, color="none", markersize=4,
             markerfacecolor="#888888", markeredgecolor="#444444",
             markeredgewidth=0.3, label=lab)
        for lab, _, _, m, _ in URB_GROUPS
    ]
    if VARIANT == "continuous":
        # SI 11: off-scale labels occupy panel a's right edge, so the key sits
        # above the panel in one row.
        ax_a.legend(handles=urb_handles, frameon=False,
                    loc="lower right", bbox_to_anchor=(1.0, 1.01),
                    ncol=len(urb_handles), handletextpad=0.25,
                    columnspacing=0.8, borderpad=0.0, borderaxespad=0.0,
                    fontsize=5, title="Urban pop share", title_fontsize=5)
    else:
        ax_a.legend(handles=urb_handles,
                    frameon=True, facecolor="white", edgecolor="#cccccc",
                    framealpha=0.85,
                    loc="upper right", bbox_to_anchor=(0.99, 0.92),
                    ncol=2, handletextpad=0.25, columnspacing=0.6,
                    labelspacing=0.25, borderpad=0.3,
                    fontsize=5, title="Urban pop share", title_fontsize=5)

    ssp_tag = SSP_FILTER if SSP_FILTER else "all-SSP"
    out_suffix, _, _, _, _ = _variant_config(VARIANT)
    # The continuous variant is saved as si11_continuous_fig3 (Fig 3 with
    # continuous families only).
    basename = (
        "si11_continuous_fig3" if VARIANT == "continuous"
        else f"fig03_bias_by_income_climate{out_suffix}"
    )
    # Direct save, not save_fig(): save_fig injects bbox_inches="tight", which
    # crops the page below the fixed 183 mm width. Layout comes from the
    # gridspec margins above.
    from urban_land_projections.paths import fig_dir as _fig_dir
    _out_dir = _fig_dir()
    ensure_dir(_out_dir)
    for _ext in ["pdf", "png"]:
        _out = os.path.join(_out_dir, f"{basename}.{_ext}")
        fig.savefig(_out, dpi=DPI, facecolor="white")
        print(f"[fig03] Saved -> {_out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
