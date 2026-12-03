#!/usr/bin/env python3
"""
Figure text: keys, axes and terms match the manuscript legends.

- Fig 2 / SI 9, Fig 5 / SI 12 and SI 2 key the three classes "Above /
  Within / Below the SSP range"; the grey of the Fig 2 / SI 9 map is
  "Not analysed".
- Fig 2 / SI 9 panel b axes use "urban land fraction (%)",
  and the y-axis says "Observation-based"; the panel c y-axis floor
  follows the data, so no down-bar is clipped.
- ED 3: "Below the SSP range" (key and panel c), the panel c y-axis
  carries the panel a radiance unit, "normalized", and the significant
  NTL declines are keyed in plain words.
- ED 5 panel c colour bar: "Severe under-capture rate".
- ED 6 offsets are in percentage points.
- SI 7 shades its panels with the Fig 1 |bias| bins and colours.
- SI 10 panel b prints the severe-class population to two decimals.
- SI 3: orange keys every SSP2 projection bar; "continuous" names only
  the dashed median, which leaves the binary families out.
- Fig 4 / SI 1: the adequate key matches the classification
  (capture >= 0.8); the cells show no country code or count, the cell
  header's mean capture ratio joins DR Congo by its ISO3 code (COD, not
  the trajectory code DRC) and every class segment of >= 14% carries its
  share.
- SI 17: the y-label is R_c.

The satellite and projection quantity is "urban land" everywhere, so figure
text says "urban land fraction", never "built-up land fraction", a bare
"urban fraction" (read as the World Bank urban population share) or the
hyphenated "urban-land"; an amount is "urban land area", never
"observation-based extent".

The figure scripts are imported, never run against the pipeline outputs:
renders use synthetic tables and are captured in memory. Key and label text
is also checked in the source: every string a label, title or text call
prints.
"""

import ast
import importlib
import importlib.util
import re
import sys
from pathlib import Path

import matplotlib
import matplotlib.figure
import matplotlib.legend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import QuadMesh
from matplotlib.colors import to_rgba

matplotlib.use("Agg")

REPO = Path(__file__).resolve().parent.parent            # release root

FIGS = REPO / "07_figures"

sys.path.insert(0, str(REPO / "src"))                    # urban_land_projections package

COUNTRY_SETS = "urban_land_projections.country_sets"

SSP_RANGE_KEY = ("Above the SSP range", "Within the SSP range",
                 "Below the SSP range")


def _load(stem):
    """Fresh import of a figure script by path, without running main()."""
    name = f"_figlabels_{stem}"
    spec = importlib.util.spec_from_file_location(name, FIGS / f"{stem}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # register before exec (Python 3.13 dataclass rule)
    spec.loader.exec_module(mod)
    return mod


def _literals(stem):
    """Every string literal of a figure script, f-string pieces included."""
    tree = ast.parse((FIGS / f"{stem}.py").read_text(encoding="utf-8"))
    return [n.value for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def _legends(artist):
    """Every legend under `artist` (axes or figure), once each: a legend that
    is both the axes legend and an added artist is found twice."""
    found = artist.findobj(matplotlib.legend.Legend)
    return [leg for i, leg in enumerate(found)
            if not any(leg is other for other in found[:i])]


def _legend_texts(artist):
    """Texts of every legend under `artist` (axes or figure)."""
    return [t.get_text() for leg in _legends(artist) for t in leg.get_texts()]


@pytest.fixture
def saved_figures(monkeypatch):
    """Figures passed to Figure.savefig, which writes nothing."""
    figs = []
    monkeypatch.setattr(matplotlib.figure.Figure, "savefig",
                        lambda self, *a, **k: figs.append(self))
    yield figs
    plt.close("all")


# The map keys of Fig 2 / SI 9 and SI 2 need cartopy and the full inputs to
# render, so their text is checked in the source. Fig 2 / SI 9 use the
# Fig 5-style vertical class key: "Above the SSP range (n)" on three lines
# over a bracket, then "Within (n)", "Below (n)" and "Not analysed".
KEY_TEXT = [
    ("fig02_ssp_range_position", "Above the\nSSP range\n("),
    ("fig02_ssp_range_position", "Within ("),
    ("fig02_ssp_range_position", "Below ("),
    ("fig02_ssp_range_position", "Not analysed"),
    ("si02_africa_ssp_range_asymmetry", SSP_RANGE_KEY[0]),
    ("si02_africa_ssp_range_asymmetry", SSP_RANGE_KEY[1]),
    ("si02_africa_ssp_range_asymmetry", SSP_RANGE_KEY[2]),
]


@pytest.mark.parametrize("stem, text", KEY_TEXT)
def test_key_text_is_the_legend_term(stem, text):
    assert text in _literals(stem)


# ── Fig 2 / SI 9 (panel c floor and panel b y-label) ─────────────────────────

def test_fig02_scatter_axes_use_the_locked_built_up_term():
    fig02 = _load("fig02_ssp_range_position")
    d = pd.DataFrame({"ssp_min": [0.02, 0.03, 0.05, 0.04],
                      "ssp_max": [0.04, 0.05, 0.08, 0.06],
                      "ssp_med": [0.03, 0.04, 0.06, 0.05],
                      "obs_2050": [0.06, 0.045, 0.03, 0.09],
                      "status": ["beyond", "within", "below", "beyond"]})
    d["lr"] = np.log2(d["obs_2050"] / d["ssp_max"])
    d["cls"] = fig02._colour_class(d)
    fig, ax = plt.subplots()
    try:
        fig02._scatter(ax, d)
        # Two lines in the panel b inset.
        assert ax.get_ylabel() == "Observation-based 2050\nurban land fraction (%)"
        assert ax.get_xlabel() == "SSP median projected 2050\nurban land fraction (%)"
    finally:
        plt.close(fig)


def test_fig02_panel_c_floor_holds_every_down_bar():
    """SI 9c: a group with 36 % within and 36 % below needs a 72 % down-bar,
    which a fixed floor at -44 would cut. The floor sits below the longest
    down-bar."""
    fig02 = _load("fig02_ssp_range_position")
    d = pd.DataFrame({"status": ["beyond"] * 7 + ["within"] * 9 + ["below"] * 9,
                      "income_group": "Low_income", "urban_group": "Low_urban",
                      "climate_zone": "A_Tropical"})
    d["cls"] = d["status"].replace({"beyond": "beyond0"})   # one R_c step
    blocks = [("income_group", fig02.INCOME_ORDER),
              ("urban_group", fig02.URBAN_ORDER),
              ("climate_zone", fig02.CLIMATE_SET)]
    floor = fig02._bar_floor(d, blocks)
    fig, axes = plt.subplots(1, 3, sharey=True)
    try:
        for j, (ax, (col, order)) in enumerate(zip(axes, blocks)):
            fig02._bars(ax, d, col, order, 28.0, j == 0, col, floor)
        lowest = min(min(p.get_y(), p.get_y() + p.get_height())
                     for ax in axes for p in ax.patches)
        assert lowest == pytest.approx(-72.0)
        assert axes[0].get_ylim()[0] == floor < lowest
        ticks = axes[0].get_yticks()
        assert ticks.min() >= floor and -50 in ticks
        labels = [t.get_text() for t in axes[0].get_yticklabels()]
        assert all(not s.startswith(("-", "−")) for s in labels)
    finally:
        plt.close(fig)


# ── Fig 5 / SI 12 ────────────────────────────────────────────────────────────

def _africa(fig05):
    """Three countries above the SSP range (COM with a zero-width range), two
    within and one below."""
    m = pd.DataFrame({"wb_a3": ["NGA", "ETH", "EGY", "ZAF", "KEN", "COM"],
                      "obs_2050": [0.10, 0.05, 0.06, 0.02, 0.04, 0.03],
                      "ssp_min": [0.03, 0.04, 0.05, 0.03, 0.01, 0.02],
                      "ssp_max": [0.05, 0.06, 0.07, 0.04, 0.03, 0.02],
                      "SSP2": [0.04, 0.05, 0.06, 0.035, 0.02, 0.02],
                      "pop_2050": [3.7e8, 2.1e8, 1.6e8, 7e7, 8.5e7, 1e6]})
    return fig05._ssp_range_position(m)


def test_fig05_key_names_the_three_ssp_range_classes():
    fig05 = _load("fig05_africa_ssp_range")
    df = _africa(fig05)
    fig, ax = plt.subplots()
    try:
        # The Fig 2-style key column is drawn as text in an inset, not as
        # a legend; "above" is split into R_c steps under a bracket
        # labelled with the class total.
        d, _ = fig05._panel_a_ratio(ax, df)
        fig05._column_key(ax, d, fig05.KEY_RECT, fig05._with_rc_class(df))
        texts = [t.get_text() for kax in ax.child_axes for t in kax.texts]
    finally:
        plt.close(fig)
    assert {"Above the\nSSP range\n(3)", "Within (2)", "Below (1)",
            "≥2× (1)", "1.5–2× (1)", "1–1.5× (1)"} <= set(texts)


# ── Fig 4 / SI 1 ─────────────────────────────────────────────────────────────

def test_fig04_adequate_key_matches_the_classification():
    fig04 = _load("fig04_capture_class_population")
    got = fig04._classify(pd.Series([0.49, 0.5, 0.79, 0.8, 1.3])).astype(str)
    assert got.tolist() == ["severe", "moderate", "moderate", "adequate", "adequate"]
    severe, moderate, adequate = fig04.SEV_LEGEND
    assert "<50%" in severe and "50–80%" in moderate
    assert "≥80%" in adequate                  # a capture of 0.8 is adequate


def _render_fig04_two_countries(tmp_path, monkeypatch, saved_figures):
    """Fig 4 of DR Congo (anchor code DRC, capture 0.3, 45M urban residents
    in 2020) and AAA (0.6, 5M), both low income at the low stage (cell m).
    Returns the cell texts and the anchor table."""
    fig04 = _load("fig04_capture_class_population")
    anchor = pd.DataFrame({"wb_a3": ["DRC", "AAA"], "obs_baseline": 0.10,
                           "fcast_baseline": [0.03, 0.06], "u_norm": [0.3, 0.6],
                           "slope_obs": 0.001, "slope_fut": 0.0005})
    grouping = pd.DataFrame({"wb_a3": ["COD", "AAA"], "CountryName": ["DR Congo", "A"],
                             "income_group": "Low_income", "urban_group": "Low_urban"})
    wpp = pd.DataFrame({"iso3": ["COD", "AAA"], "pop_2020": [9e7, 1e7],
                        "pop_2050": [2e8, 2e7]})
    urb = pd.DataFrame({"CountryCode": ["COD", "AAA"], "UrbPct_2024": 50.0})
    monkeypatch.setattr(fig04, "_main_set_anchor", lambda csv: anchor)
    monkeypatch.setattr(fig04, "_stakes_inputs", lambda: (grouping, wpp, urb, None))
    monkeypatch.setattr(fig04, "fig_dir", lambda scope="": str(tmp_path))

    fig04.main()

    return [t.get_text() for ax in saved_figures[0].axes for t in ax.texts], anchor


def test_fig04_cells_show_no_country_code(tmp_path, monkeypatch,
                                          saved_figures):
    """The anchor table keys DR Congo as DRC (trajectory code). The cells
    show no country code or count; the header's population-weighted mean
    capture ratio holds DR Congo, so its population joins on the ISO3 code
    COD; and the data key is left alone."""
    texts, anchor = _render_fig04_two_countries(tmp_path, monkeypatch,
                                                saved_figures)
    assert [t for t in texts
            if t.startswith("n=") or "COD" in t or "DRC" in t] == []
    assert "captures 33% → 36%" in texts       # AAA alone: 60% → 57%
    assert anchor["wb_a3"].tolist() == ["DRC", "AAA"]


def test_fig04_labels_every_segment_of_at_least_14_percent(tmp_path, monkeypatch,
                                                         saved_figures):
    """Every class segment of >= 14% carries its share, in both bars; the
    moderate segments of 10% (2020) and 9% (2050) stay unlabelled."""
    texts, _ = _render_fig04_two_countries(tmp_path, monkeypatch,
                                           saved_figures)
    assert [t for t in texts if t[:-1].isdigit() and t.endswith("%")] == ["90%", "91%"]


# ── ED 3 ─────────────────────────────────────────────────────────────────────

def _ntl_frame():
    """Twelve countries, four per SSP-range class; two significant declines."""
    rng = np.random.default_rng(11)
    n = 12
    return pd.DataFrame({
        "wb_a3": [f"C{i:02d}" for i in range(n)],
        "country_name": [f"Country {i}" for i in range(n)],
        "slope_obs": rng.uniform(0.00002, 0.0004, n),
        "slope_NTL_per_yr": rng.uniform(-0.03, 0.08, n),
        "env_cat": np.array(["above", "within", "below"])[np.arange(n) % 3],
        "sig_dimmer": np.arange(n) < 2,
        "rel_obs_pct": rng.uniform(0.0, 4.0, n),
        "rel_NTL_pct": rng.uniform(-3.0, 12.0, n)})


def test_ed03_keys_and_axes_follow_the_legend(monkeypatch):
    ed03 = _load("ed03_ntl_country_scatter")
    figs = []
    monkeypatch.setattr(ed03, "save_fig", lambda fig, name, **kw: figs.append(fig))
    ed03.render(_ntl_frame(), 2)
    fig = figs[0]
    try:
        ax_a, ax_b, ax_c = fig.axes[:3]
        assert [t.get_text() for t in fig.legends[0].get_texts()] == [
            f"{SSP_RANGE_KEY[0]} (n=4)", f"{SSP_RANGE_KEY[1]} (n=4)",
            f"{SSP_RANGE_KEY[2]} (n=4)",
            "Significant NTL decline (n=2; Mann–Kendall P < 0.05)"]
        assert [t.get_text() for t in ax_c.get_xticklabels()] == \
            ["Above\nrange", "Within\nrange", "Below\nrange"]
        assert ax_c.get_ylabel().endswith(f"({ed03.NTL_SLOPE_UNIT})")
        assert ax_a.get_ylabel().endswith(f"({ed03.NTL_SLOPE_UNIT})")
        assert ax_b.get_ylabel() == "Baseline-normalized growth rate (%/yr)"
    finally:
        plt.close("all")


# ── ED 5 ─────────────────────────────────────────────────────────────────────

def test_ed05_panel_c_colour_bar_names_severe_under_capture():
    ed05 = _load("ed05_bias_drivers")
    pb = pd.DataFrame({
        "income_group": ["Low_income", "High_income"] * 4,
        "climate_zone": ["A_Tropical", "A_Tropical", "C_Temperate", "C_Temperate"] * 2,
        "u_norm": [0.3, 0.9, 0.4, 1.1, 0.2, 0.7, 0.6, 0.45]})
    fig, ax = plt.subplots()
    try:
        ed05._panel_c_prevalence(ax, pb, fig)
        assert fig.axes[-1].get_ylabel() == "Severe under-capture rate\n(% of countries)"
    finally:
        plt.close(fig)


# ── ED 6 ─────────────────────────────────────────────────────────────────────

def test_ed06_offset_axis_is_in_percentage_points(monkeypatch):
    ed06 = _load("ed06_regional_reference")
    figs = []
    monkeypatch.setattr(ed06, "save_fig", lambda fig, name, **kw: figs.append(fig))
    sat = pd.DataFrame({"year": [2018, 2021], "median": [2.0, 2.1], "q25": [1.8, 1.9],
                        "q75": [2.2, 2.3], "n_products": [3, 3]})
    gt = pd.DataFrame({"year": [2018, 2021], "gt": [3.4, 3.5]})
    ed06.render(sat, gt, sat, gt, sat, gt)
    try:
        assert figs[0].axes[1].get_ylabel() == "Offset (percentage points)"
    finally:
        plt.close("all")


# ── SI 3 ─────────────────────────────────────────────────────────────────────

def test_si03_key_calls_only_the_median_continuous(tmp_path, monkeypatch,
                                                   saved_figures):
    si03 = _load("si03_regional_reference_single_year")
    results = [
        {"product": "GHSL", "type": "observation", "binary": False, "mean_bias_pp": -1.0},
        {"product": "GAO_SSP2", "type": "forecast", "binary": False, "mean_bias_pp": -2.0},
        {"product": "CHEN_SSP2", "type": "forecast", "binary": True, "mean_bias_pp": -3.0},
    ]
    monkeypatch.setattr(si03, "_compute_all_from_raw",
                        lambda: {region: list(results) for region in si03.REGIONS})
    monkeypatch.setattr(si03, "CACHE_CSV", tmp_path / "cache.csv")
    monkeypatch.setattr(si03, "fig_dir", lambda scope="": str(tmp_path))
    monkeypatch.setenv("PAPER_SCOPE", "si")

    si03.main()

    texts = _legend_texts(saved_figures[0])
    assert "Projection (SSP2)" in texts
    assert "Continuous-projection median" in texts
    assert [t for t in texts if "continuous" in t.lower() and "median" not in t] == []


# ── SI 7 ─────────────────────────────────────────────────────────────────────

def _write_conv(conv_dir, suffix, forecast_pct):
    """One populated 02_group_trajectories cell (High income x High urban), observed 2 %."""
    conv_dir.mkdir(parents=True, exist_ok=True)
    cell = {"income_group": "High_income", "urban_group": "High_urban"}
    traj = [{**cell, "source": src, "year": y, "median": 2.0, "q25": 1.5, "q75": 2.5}
            for src, years in (("CURRENT", range(1990, 2021)),
                               ("FUTURE", range(2020, 2051, 5)))
            for y in years]
    pd.DataFrame(traj).to_csv(
        conv_dir / f"group_trajectories{suffix}.csv", index=False)
    pd.DataFrame([{**cell, "n_countries": 3, "obs_2020_pct": 2.0,
                   "forecast_2020_pct": forecast_pct}]).to_csv(
        conv_dir / f"group_summary{suffix}.csv", index=False)


def _bias_key(fig):
    """(tick labels, bin colours) of the bias key in the legend panel: a
    discrete colour bar drawn in an inset axes of panel a."""
    (cax,) = fig.axes[0].child_axes
    (mesh,) = [c for c in cax.collections if isinstance(c, QuadMesh)]
    return ([t.get_text() for t in cax.get_xticklabels()],
            [tuple(c) for c in mesh.get_cmap().colors])


def test_si07_shades_with_the_fig1_bias_bins(tmp_path, monkeypatch, saved_figures):
    """SI 7 uses the Fig 1 bias bins and colours: a -45 % cell falls in the
    40-50 bin."""
    fig01 = _load("fig01_group_trajectories")
    si07 = _load("si07_ssp3_trajectories")
    for mod, suffix in ((fig01, ""), (si07, "_ssp3")):
        _write_conv(tmp_path / f"conv{suffix}", suffix, forecast_pct=1.1)
        monkeypatch.setattr(mod, "CONV_DIR", str(tmp_path / f"conv{suffix}"))
        monkeypatch.setattr(mod, "fig_dir", lambda scope="": str(tmp_path))

    fig01.main()
    n_fig1 = len(saved_figures)
    si07._render_one_ssp("SSP3")
    f1, f7 = saved_figures[0], saved_figures[n_fig1]

    assert f7 is not f1
    assert _bias_key(f7) == _bias_key(f1)
    np.testing.assert_allclose(f7.axes[3].get_facecolor(), to_rgba(fig01._DEV_COLORS[2]))
    np.testing.assert_allclose(f1.axes[3].get_facecolor(), to_rgba(fig01._DEV_COLORS[2]))
    for bias in (-75.0, -59.9, -45.0, -30.0, -12.0, 0.0, 8.0, np.nan):
        assert si07._bin_index(bias) == fig01._bin_index(bias)


# ── SI 10 ────────────────────────────────────────────────────────────────────

def test_si10_panel_b_prints_two_decimals(monkeypatch):
    monkeypatch.syspath_prepend(str(FIGS))
    cs = importlib.import_module(COUNTRY_SETS)
    monkeypatch.setattr(cs, "load_canonical_countries",
                        lambda option="A", out_dir=None: {"AAA"})
    si10 = _load("si10_sensitivity_country_set")
    severe_2050 = {"A": 0.851, "B": 0.856, "C": 0.858, "D": 0.862}
    stats = {opt: {"option": opt, "n": 1,
                   "income_counts": {ig: 1 for ig in si10.INCOME_ORDER},
                   "bias_vals": np.array([-50.0, -40.0, -30.0]), "median_bias": -40.0,
                   "severe_2020_B": 0.554, "severe_2050_B": severe_2050[opt]}
             for opt in si10.OPTIONS}
    monkeypatch.setattr(si10, "_load_base_tables", lambda: (None,) * 5)
    monkeypatch.setattr(si10, "_compute_option_stats",
                        lambda anchor, grouping, wpp, urb, opt, pop_ghs=None: stats[opt])
    figs = []
    monkeypatch.setattr(si10, "save_fig", lambda fig, name, **kw: figs.append(fig))
    monkeypatch.setenv("PAPER_SCOPE", "si")

    si10.main()

    try:
        values = sorted(t.get_text() for t in figs[0].axes[1].texts
                        if t.get_text()[:1].isdigit())
        assert values == ["0.55"] * 4 + ["0.85", "0.86", "0.86", "0.86"]
    finally:
        plt.close("all")


# ── SI 17 ────────────────────────────────────────────────────────────────────

def test_si17_ratio_axis_is_r_c(tmp_path, monkeypatch, saved_figures):
    si17 = _load("si17_ssp_magnitude")
    rng = np.random.default_rng(7)
    n = 32
    d = pd.DataFrame({
        "in_main_set": True,
        "income_group": [si17.INCOME_ORDER[i % 4] for i in range(n)],
        "urban_group": [si17.URBAN_ORDER[(i // 8) % 4] for i in range(n)],
        "climate_zone": [si17.CLIMATE_SET[(i // 2) % 4] for i in range(n)],
        "ssp_min": 0.01, "ssp_max": 0.05,
        "obs_2050": 0.05 + rng.uniform(-0.02, 0.06, n)})
    csv = tmp_path / "country_table.csv"
    d.to_csv(csv, index=False)
    monkeypatch.setattr(si17, "CSV", str(csv))
    monkeypatch.setattr(si17, "fig_dir", lambda scope="": str(tmp_path))

    si17.main("B")

    ylabels = {ax.get_ylabel() for ax in saved_figures[0].axes}
    assert r"$R_\mathrm{c}$" in ylabels

TEXT_CALLS = {"set_xlabel", "set_ylabel", "supxlabel", "supylabel", "set_title",
              "suptitle", "text", "annotate", "legend", "bottom_legend"}

OLD_TERMS = re.compile(r"built-up land|(?<!land )urban fraction|urban-land|"
                       r"observation-based extent", re.I)

# script -> a label it must print
EXPECTED = {
    "fig01_group_trajectories": "Urban land fraction (%)",
    "fig02_ssp_range_position": "Observation-based 2050\nurban land fraction (%)",
    "fig04_capture_class_population": "Projected urban land area as %\nof observation-based estimate",
    "ed03_ntl_country_scatter": "Urban land growth rate (pp/yr)",
    "ed04_baseline_calibration": "Extrapolated observed urban land fraction, 2050",
    "ed06_regional_reference": "Urban land fraction (%)",
    "si06_bias_absolute_pp": "Projected − observed urban land fraction (pp)",
    "si13_15_admin_level_sensitivity": "Median projected / observed urban land fraction",
}


def _printed_strings(path):
    """String constants passed to text-drawing calls (args and keywords), plus
    module-level string constants (labels kept in a constant, e.g. KEY_HEADER)."""
    tree = ast.parse(path.read_text())
    out = [n.value.value for n in tree.body
           if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
           and isinstance(n.value.value, str)]
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
        if name not in TEXT_CALLS:
            continue
        for arg in list(node.args) + [k.value for k in node.keywords]:
            for sub in ast.walk(arg):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    out.append(sub.value)
    return out


@pytest.mark.parametrize("stem", sorted(EXPECTED))
def test_figure_text_uses_urban_land(stem):
    printed = _printed_strings(FIGS / f"{stem}.py")
    old = [s for s in printed if OLD_TERMS.search(s)]
    assert not old, f"{stem} still prints {old}"
    assert EXPECTED[stem] in printed
