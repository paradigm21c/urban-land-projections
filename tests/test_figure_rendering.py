#!/usr/bin/env python3
"""
Figure rendering: SI 3 and SI 16 without ESRI, figure layout and labels, and
the column labels of two deposited tables.

A. ESRI 10 m is left out of Supplementary Figs 3 and 16: its urban estimates
   are about twice the ensemble median. SI 3 compares every CURRENT product
   except NLCD (the USA reference) and ESRI, also when its cache holds ESRI
   rows; SI 16 builds the inter-product spread without ESRI. Both print the
   numbers their legends quote (SI 3 the dashed-line medians per region,
   SI 16 the two shares).
B. Figure layout and labels:
   - Fig 2 / SI 9: the % labels clear the "n = ..." row and the dashed
     global-average line; the R_c histogram sits above panel b; panels b and
     c line up.
   - ED 5c: a hatched cell's number sits on a box in the cell colour.
   - SI 17: the violins are drawn whole (not computed on clipped values).
   - SI 7: the "Baseline period" key of Fig 1.
   - SI 2: the status legend title says "Observation-based (2050)".
   - SI 16: axes in percentage points (per year in b), the legend's terms, and
     no point is clipped (off-scale points sit on the edge).
C. The ST8 workbook and the crosstab Markdown use "Above / Within / Below the
   SSP range".

The figure scripts are imported, never run against the deposited outputs:
renders use synthetic tables and rasters and are captured in memory.
"""

import ast
import importlib.util
import re
import sys
from pathlib import Path

import matplotlib
import matplotlib.collections
import matplotlib.figure
import matplotlib.legend
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

matplotlib.use("Agg")

REPO = Path(__file__).resolve().parent.parent            # release root

FIGS = REPO / "07_figures"

CROSSTAB = REPO / "08_tables" / "08_st08_severity_vs_ssp_range.py"

XLSX_TABLES = REPO / "09_supplementary_data" / "workbook_tables.py"

sys.path.insert(0, str(REPO / "src"))                    # urban_land_projections package

SSP_RANGE_KEY = ("Above the SSP range", "Within the SSP range",
                 "Below the SSP range")


def _load_path(name, path):
    """Fresh import of a script by path, without running main()."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # register before exec (Python 3.13 dataclass rule)
    spec.loader.exec_module(mod)
    return mod


def _load(stem):
    return _load_path(f"_rendering_{stem}", FIGS / f"{stem}.py")


def _literals(stem):
    """Every string literal of a figure script, f-string pieces included."""
    tree = ast.parse((FIGS / f"{stem}.py").read_text(encoding="utf-8"))
    return [n.value for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def _legends(artist):
    """Every legend under `artist`, once each."""
    found = artist.findobj(matplotlib.legend.Legend)
    return [leg for i, leg in enumerate(found)
            if not any(leg is other for other in found[:i])]


def _overlap(a, b):
    """True if two display-space bounding boxes intersect."""
    return not (a.x1 <= b.x0 or b.x1 <= a.x0 or a.y1 <= b.y0 or b.y1 <= a.y0)


@pytest.fixture
def saved_figures(monkeypatch):
    """Figures passed to Figure.savefig, which writes nothing."""
    figs = []
    monkeypatch.setattr(matplotlib.figure.Figure, "savefig",
                        lambda self, *a, **k: figs.append(self))
    yield figs
    plt.close("all")


# ── A. SI 3 without ESRI ──────────────────────────────────────────────────────

def test_si03_compares_every_current_product_but_nlcd_and_esri():
    si03 = _load("si03_regional_reference_single_year")
    names = [name for name, _ in si03._observation_products()]
    assert names == sorted(set(si03.CURRENT_PRODUCTS) - {"NLCD", "ESRI"})


def _tiny_raster(path, data, nodata=None, description="2020"):
    """A one-band GeoTIFF on the 1/120-degree grid, top-left at 10E 50N."""
    import rasterio
    from rasterio.transform import from_origin
    with rasterio.open(path, "w", driver="GTiff", height=data.shape[0],
                       width=data.shape[1], count=1, dtype=data.dtype,
                       crs="EPSG:4326", nodata=nodata,
                       transform=from_origin(10.0, 50.0, 1 / 120, 1 / 120)) as dst:
        dst.write(data, 1)
        dst.set_band_description(1, description)
    return str(path)


def test_si03_raw_bias_table_has_no_esri_bar(tmp_path, monkeypatch):
    si03 = _load("si03_regional_reference_single_year")
    rng = np.random.default_rng(3)
    ref = rng.uniform(0.0, 0.5, (20, 20)).astype(np.float32)
    product = np.round(ref * 10000).astype(np.uint16)
    cfg = {"lat": (50.0 - 20 / 120, 50.0), "lon": (10.0, 10.0 + 20 / 120),
           "ref_path": _tiny_raster(tmp_path / "ref.tif", ref, nodata=-9999),
           "ref_year": 2020, "ref_name": "CLCD", "ref_scale": 1.0, "ref_nodata": -9999}
    monkeypatch.setattr(si03, "CURRENT_PRODUCTS", {
        "ESRI": _tiny_raster(tmp_path / "esri.tif", product * 2),
        "GHSL": _tiny_raster(tmp_path / "ghsl.tif", product),
        "NLCD": _tiny_raster(tmp_path / "nlcd.tif", product)})
    monkeypatch.setattr(si03, "SSP2_PRODUCTS", {})

    results = si03.compute_biases("Test", cfg)

    assert [r["product"] for r in results] == ["GHSL"]
    assert results[0]["mean_bias_pp"] == pytest.approx(0.0, abs=0.01)


def test_si03_drops_esri_rows_of_an_older_cache(tmp_path, monkeypatch):
    si03 = _load("si03_regional_reference_single_year")
    rows = [{"region": region, "product": product, "type": "observation",
             "binary": False, "mean_bias_pp": bias, "mae_pp": 1.0,
             "n_pixels": 1000, "r": 0.9}
            for region in si03.REGIONS
            for product, bias in (("ESRI", 2.9), ("GHSL", -1.8), ("GISA", -0.1))]
    cache = tmp_path / "si03_product_bias.csv"
    pd.DataFrame(rows, columns=si03.CACHE_COLS).to_csv(cache, index=False)
    monkeypatch.setattr(si03, "CACHE_CSV", cache)

    results = si03._load_all_from_cache()

    assert {region: [r["product"] for r in res] for region, res in results.items()} \
        == {region: ["GHSL", "GISA"] for region in si03.REGIONS}


def test_si03_prints_the_medians_its_dashed_lines_draw(tmp_path, monkeypatch,
                                                      saved_figures, capsys):
    si03 = _load("si03_regional_reference_single_year")
    results = [
        {"product": "C3S", "type": "observation", "binary": False, "mean_bias_pp": -3.0},
        {"product": "GHSL", "type": "observation", "binary": False, "mean_bias_pp": -1.0},
        {"product": "GISA", "type": "observation", "binary": False, "mean_bias_pp": 0.5},
        {"product": "GAO_SSP2", "type": "forecast", "binary": False, "mean_bias_pp": -2.0},
        {"product": "HE_SSP2", "type": "forecast", "binary": False, "mean_bias_pp": -1.0},
        {"product": "CHEN_SSP2", "type": "forecast", "binary": True, "mean_bias_pp": -9.0},
    ]
    monkeypatch.setattr(si03, "_compute_all_from_raw",
                        lambda: {region: list(results) for region in si03.REGIONS})
    monkeypatch.setattr(si03, "CACHE_CSV", tmp_path / "cache.csv")
    monkeypatch.setattr(si03, "fig_dir", lambda scope="": str(tmp_path))

    si03.main()

    out = capsys.readouterr().out
    for region in si03.REGIONS:
        line = next(s for s in out.splitlines() if s.strip().startswith(f"{region}:"))
        assert re.search(r"-1\.00 pp\b.*3 observation", line), line
        assert re.search(r"-1\.50 pp\b.*2 continuous projection", line), line
    ax = saved_figures[0].axes[0]
    dashed = sorted(round(float(line.get_xdata()[0]), 6) for line in ax.lines
                    if line.get_linestyle() == "--")
    assert dashed == [-1.5, -1.0]


# ── A + B. SI 16 without ESRI; units; nothing clipped ─────────────────────────

SI16_PRODUCTS = {"C3S": (0.0, 0.0), "GHSL": (0.0005, 1e-5), "GISA": (-0.0005, -1e-5)}


def _si16_inputs(tmp_path):
    """Twenty countries. Three products agree closely (s.d. 0.0005 in level and
    1e-5 per year in slope); ESRI reports twice their level and slope. C00-C09
    have gaps between the two spreads (C00 far off-scale), C10-C19 below both."""
    adm0 = tmp_path / "03_country_series" / "ADM0"
    adm0.mkdir(parents=True)
    codes = [f"C{i:02d}" for i in range(20)]
    rows, anchor = [], []
    for i, code in enumerate(codes):
        level, slope = 0.02 + 0.001 * i, 3e-4
        series = {**{p: (level + dl, slope + ds) for p, (dl, ds) in SI16_PRODUCTS.items()},
                  "ESRI": (2 * level, 2 * slope)}
        for product, (lv, sl) in series.items():
            rows += [{"product": product, "wb_a3": code, "year": y,
                      "u_mean_area": lv + sl * (y - 2019), "urban_area_km2": 1.0,
                      "land_area_km2": 10.0, "valid_area_km2": 10.0,
                      "coverage_ratio": 1.0} for y in range(2005, 2022)]
        gap_level, gap_slope = (0.003, 5e-5) if i < 10 else (0.0001, 2e-6)
        if i == 0:
            gap_level, gap_slope = 0.06, 3e-3
        anchor.append({"wb_a3": code, "obs_baseline": level,
                       "fcast_baseline": level - gap_level, "slope_obs": slope,
                       "slope_fut": slope - gap_slope})
    pd.DataFrame(rows).to_csv(
        adm0 / "urban_land_observed.csv", index=False)
    comparison_dir = tmp_path / "05_country_comparison"
    comparison_dir.mkdir()
    pd.DataFrame(anchor).to_csv(comparison_dir / "adm0_projection_vs_observation.csv", index=False)
    grouping = tmp_path / "02_groupings"
    grouping.mkdir()
    incomes = ["Low_income", "LowerMiddle_income", "UpperMiddle_income", "High_income"]
    pd.DataFrame({"wb_a3": codes, "income_group": [incomes[i % 4] for i in range(20)]}
                 ).to_csv(grouping / "country_groups.csv", index=False)
    return codes, str(comparison_dir)


@pytest.fixture
def si16_render(tmp_path, monkeypatch, capsys):
    """(figure, stdout) of SI 16 on the synthetic inputs."""
    si16 = _load("si16_product_agreement")
    codes, comparison_dir = _si16_inputs(tmp_path)
    monkeypatch.setattr(si16, "_OUT", str(tmp_path))
    monkeypatch.setattr(si16, "COMPARISON_DIR", comparison_dir)
    monkeypatch.setattr(si16, "load_canonical_countries", lambda option: set(codes))
    figs = []
    monkeypatch.setattr(si16, "save_fig", lambda fig, name, **kw: figs.append(fig))
    si16.main()
    yield figs[0], capsys.readouterr().out
    plt.close("all")


def test_si16_spread_leaves_esri_out_and_prints_the_legend_shares(si16_render):
    """With ESRI in the spread no synthetic gap except C00's exceeds it (1/20)."""
    fig, out = si16_render
    assert re.search(r"Baseline\b.*gap > spread in 10/20 countries \(50%\)", out)
    assert re.search(r"Growth rate\b.*gap > spread in 10/20 countries \(50%\)", out)
    badges = [t.get_text() for ax in fig.axes[:2] for t in ax.texts
              if t.get_text().startswith("Gap > spread")]
    assert badges == ["Gap > spread:\n50% of countries"] * 2


def test_si16_axes_name_the_legend_terms_with_units(si16_render):
    fig, _ = si16_render
    ax_a, ax_b = fig.axes[:2]
    assert (ax_a.get_xlabel(), ax_a.get_ylabel()) == (
        "Inter-product standard deviation (pp)", "Baseline-level gap (pp)")
    assert (ax_b.get_xlabel(), ax_b.get_ylabel()) == (
        "Inter-product standard deviation (pp/yr)", "Growth-rate gap (pp/yr)")
    # values are drawn in percentage points: C10-C19 = (s.d. 0.0005, gap 0.0001)
    offsets = np.vstack([c.get_offsets() for c in ax_a.collections])
    assert np.isclose(offsets, [0.05, 0.01]).all(axis=1).sum() == 10


def test_si16_draws_every_country_whole_inside_the_axes(si16_render):
    """C00 is far beyond the axis limits: it sits on the edge, on its side of
    the 1:1 line; no marker is clipped."""
    fig, _ = si16_render
    for ax in fig.axes[:2]:
        scat = [c for c in ax.collections if len(c.get_offsets())]
        offsets = np.vstack([c.get_offsets() for c in scat])
        assert len(offsets) == 20
        lim = ax.get_xlim()[1]
        assert ax.get_ylim()[1] == lim
        assert (offsets >= 0).all() and (offsets <= lim * (1 + 1e-9)).all()
        assert all(not c.get_clip_on() for c in scat)
        edge = offsets[np.isclose(offsets, lim).any(axis=1)]
        assert len(edge) == 1 and edge[0, 1] > edge[0, 0]      # gap > spread


# ── B. Fig 2 / SI 9 ───────────────────────────────────────────────────────────

def _fig02_table():
    """177 countries; Upper-mid income (44/48) and Low urbanization stage
    (33/36) are 92 % above the range; one within-range country sits at
    SSP median 10.95 %, observed 8.60 %."""
    blocks = [(33, "beyond", "UpperMiddle_income", "Low_urban", "A_Tropical"),
              (3, "within", "UpperMiddle_income", "Low_urban", "A_Tropical"),
              (11, "beyond", "UpperMiddle_income", "High_urban", "B_Arid"),
              (1, "within", "UpperMiddle_income", "High_urban", "B_Arid"),
              (19, "beyond", "Low_income", "LowerMid_urban", "B_Arid"),
              (6, "within", "Low_income", "LowerMid_urban", "C_Temperate"),
              (39, "beyond", "LowerMiddle_income", "UpperMid_urban", "C_Temperate"),
              (6, "below", "LowerMiddle_income", "UpperMid_urban", "D_Cold"),
              (38, "beyond", "High_income", "High_urban", "D_Cold"),
              (21, "within", "High_income", "High_urban", "C_Temperate")]
    d = pd.DataFrame([dict(status=s, income_group=i, urban_group=u, climate_zone=c)
                      for n, s, i, u, c in blocks for _ in range(n)])
    d["wb_a3"] = [f"C{i:03d}" for i in range(len(d))]
    med = 0.002 + 0.058 * ((np.arange(len(d)) * 37) % len(d)) / len(d)
    factor = d["status"].map({"beyond": 1.3, "within": 0.97, "below": 0.6})
    d = d.assign(ssp_med=med, ssp_min=med * 0.9, ssp_max=med * 1.1, obs_2050=med * factor)
    d.loc[d.index[33], ["ssp_med", "ssp_min", "ssp_max", "obs_2050"]] = \
        [0.10950, 0.0800, 0.1420, 0.08601]
    return d.assign(lr=np.log2(d["obs_2050"] / d["ssp_max"]))


@pytest.fixture
def fig02_render(tmp_path, monkeypatch, saved_figures):
    fig02 = _load("fig02_ssp_range_position")
    table = _fig02_table()
    table = table.assign(cls=fig02._colour_class(table))   # as _build_table adds it
    monkeypatch.setattr(fig02, "_build_table",
                        lambda continuous_only=False, country_set=None:
                        (table, set(table["wb_a3"]), "main set"))
    import cartopy.crs as ccrs
    # No shapes, but the real map's crop, so the map axes (and the insets
    # placed in its fraction) keep the figure's page geometry.
    monkeypatch.setattr(fig02, "_map",
                        lambda ax, d, label_x=0.02: ax.set_extent(
                            [-180, 180, fig02.MAP_SOUTH, fig02.MAP_NORTH],
                            crs=ccrs.PlateCarree()) or [])
    monkeypatch.setattr(fig02, "fig_dir", lambda scope="": str(tmp_path))
    # Synthetic table: not the run's 140/29/8, so the headline gate is off.
    monkeypatch.setattr(fig02, "_check_headline_gate", lambda d: None)
    fig02.main()
    fig = saved_figures[0]
    return fig, _agg_renderer(fig), fig02, table


def _fig02_bar_axes(fig):
    """Panel c's three bar blocks: the axes carrying the "n = ..." row."""
    return [ax for ax in fig.axes
            if any(t.get_text().startswith("$n$") for t in ax.texts)]


def test_fig02_percent_labels_clear_the_n_row(fig02_render):
    fig, renderer, _, _ = fig02_render
    pairs = 0
    bar_axes = _fig02_bar_axes(fig)
    assert len(bar_axes) == 3
    for ax in bar_axes:
        pct = [t.get_window_extent(renderer) for t in ax.texts if t.get_text().isdigit()]
        n_row = [t.get_window_extent(renderer) for t in ax.texts
                 if t.get_text().startswith("$n$")]
        assert len(pct) == len(n_row) == 4
        for p in pct:
            n = min(n_row, key=lambda b: abs((b.x0 + b.x1) - (p.x0 + p.x1)))
            assert p.y1 + 1.0 <= n.y0, (p, n)
            pairs += 1
    assert pairs == 12


def test_fig02_percent_labels_clear_the_average_line(fig02_render):
    """A % label never sits on the dashed global-average line: its ink is
    at least PCT_LINE_CLEAR_MM above or below the line."""
    fig, renderer, fig02, table = fig02_render
    overall = (table["status"] == "beyond").mean() * 100
    pt = renderer.points_to_pixels(1.0)
    clear = fig02.PCT_LINE_CLEAR_MM * 72 / 25.4 - 0.01        # pt, float slack
    half = fig02.AVG_LINE_LW / 2
    for ax in _fig02_bar_axes(fig):
        for t in [t for t in ax.texts if t.get_text().isdigit()]:
            tr = ax.transData
            line = (tr.transform((0, overall))[1] - tr.transform((0, t.xy[1]))[1]) / pt
            bot, top = fig02._ink_pt(t, renderer)
            assert bot >= line + half + clear or top <= line - half - clear, t.get_text()


def test_fig02_histogram_sits_clear_above_panel_b(fig02_render):
    """The R_c histogram (an inset of the map, no header)
    stacks above panel b: its tick and R_c labels end above label b and
    above b's axes."""
    fig, renderer, _, _ = fig02_render
    insets = fig.axes[0].child_axes
    (hist,) = [ax for ax in insets if ax.get_ylabel() == "Countries"]
    (ax_b,) = [ax for ax in insets if any(t.get_text() == "b" for t in ax.texts)]
    assert not [t for t in hist.texts if t.get_text().startswith("All countries")]
    (label_b,) = [t for t in ax_b.texts if t.get_text() == "b"]
    hist_bottom = hist.get_tightbbox(renderer).y0
    assert hist_bottom > label_b.get_window_extent(renderer).y1
    assert hist_bottom > ax_b.get_window_extent(renderer).y1


def test_fig02_panel_c_and_labels_line_up_with_b(fig02_render):
    """Panel c's left spine sits under panel b's (same page x), its three
    blocks keep one width, and labels b and c end at PANEL_LABEL_X_MM from
    the page edge like label a."""
    fig, renderer, fig02, _ = fig02_render
    px_mm = renderer.points_to_pixels(72.0) / 25.4
    (ax_b,) = [ax for ax in fig.axes[0].child_axes
               if any(t.get_text() == "b" for t in ax.texts)]
    bar_axes = _fig02_bar_axes(fig)
    x_b = ax_b.get_window_extent(renderer).x0 / px_mm
    x_c = bar_axes[0].get_window_extent(renderer).x0 / px_mm
    assert x_c == pytest.approx(x_b, abs=0.01)
    widths = [ax.get_window_extent(renderer).width / px_mm for ax in bar_axes]
    assert max(widths) - min(widths) < 0.01
    for ax, name in ((ax_b, "b"), (bar_axes[0], "c")):
        (label,) = [t for t in ax.texts if t.get_text() == name]
        right = label.get_window_extent(renderer).x1 / px_mm
        assert right == pytest.approx(fig02.PANEL_LABEL_X_MM, abs=0.02), name


def test_fig02_average_line_stops_short_of_its_labels(fig02_render):
    """In both inter-block gaps the dashed global-average line ends at least
    PCT_LINE_CLEAR_MM from the "Global average" ink and still runs on both
    sides of the label."""
    fig, renderer, fig02, _ = fig02_render
    px_mm = renderer.points_to_pixels(72.0) / 25.4
    bar_axes = _fig02_bar_axes(fig)
    labels = [t for ax in bar_axes for t in ax.texts if t.get_text() == "Global\naverage"]
    assert len(labels) == 2

    def line_end(ax, k):
        (line,) = [ln for ln in ax.lines if ln.get_linestyle() == "--"]
        return ax.transAxes.transform((line.get_xdata()[k], 0))[0]

    for j, label in enumerate(labels):
        ink_left, ink_right = fig02._ink_x(label, renderer)
        left_end, right_end = line_end(bar_axes[j], 1), line_end(bar_axes[j + 1], 0)
        assert (ink_left - left_end) / px_mm >= fig02.PCT_LINE_CLEAR_MM - 0.005
        assert (right_end - ink_right) / px_mm >= fig02.PCT_LINE_CLEAR_MM - 0.005
        assert left_end - bar_axes[j].get_window_extent(renderer).x0 > 10 * px_mm
        assert bar_axes[j + 1].get_window_extent(renderer).x1 - right_end > 10 * px_mm


# ── B. ED 5 panel c ───────────────────────────────────────────────────────────

def test_ed05_hatched_cell_number_sits_on_a_cell_coloured_box():
    """Lower-mid x Cold: 2 countries, both severe (100 %, hatched as n < 5)."""
    ed05 = _load("ed05_bias_drivers")
    rows = [(inc, clim, u) for inc in ed05.INCOME_ORDER for clim in ed05.CLIMATE_ORDER
            if (inc, clim) != ("LowerMiddle_income", "D_Cold")
            for u in (0.3, 0.6, 0.9, 1.1, 0.4)]
    rows += [("LowerMiddle_income", "D_Cold", 0.2), ("LowerMiddle_income", "D_Cold", 0.3)]
    pb = pd.DataFrame(rows, columns=["income_group", "climate_zone", "u_norm"])
    fig, ax = plt.subplots()
    try:
        ed05._panel_c_prevalence(ax, pb, fig)
        im = ax.images[0]
        i, j = ed05.INCOME_ORDER.index("LowerMiddle_income"), ed05.CLIMATE_ORDER.index("D_Cold")
        (cell,) = [t for t in ax.texts if t.get_position() == (j, i)]
        assert cell.get_text() == "100"
        box = cell.get_bbox_patch()
        assert box is not None
        np.testing.assert_allclose(box.get_facecolor(), im.cmap(im.norm(100.0)))
        hatched = [p for p in ax.patches if p.get_hatch()]
        assert [(p.get_x(), p.get_y()) for p in hatched] == [(j - 0.5, i - 0.5)]
        assert cell.get_zorder() > hatched[0].get_zorder()
        assert [t.get_text() for t in ax.texts if t.get_bbox_patch() is not None] == ["100"]
    finally:
        plt.close(fig)


# ── B. SI 17 ──────────────────────────────────────────────────────────────────

def test_si17_violins_are_whole(tmp_path, monkeypatch, saved_figures):
    """One country 9.2 pp below the range top and one at R_c = 60: fixed
    limits of -7 pp and 16x would clip both and cut the violins at the frame."""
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
    d.loc[0, ["ssp_min", "ssp_max", "obs_2050"]] = [0.20, 0.227, 0.135]
    d.loc[1, ["ssp_min", "ssp_max", "obs_2050"]] = [0.0005, 0.001, 0.060]
    csv = tmp_path / "country_table.csv"
    d.to_csv(csv, index=False)
    monkeypatch.setattr(si17, "CSV", str(csv))
    monkeypatch.setattr(si17, "fig_dir", lambda scope="": str(tmp_path))
    pp = (d["obs_2050"] - d["ssp_max"]) * 100
    lr = np.log2(d["obs_2050"] / d["ssp_max"])

    si17.main("B")

    axes = saved_figures[0].axes
    rows = {"pp": axes[0::2], "lr": axes[1::2]}
    for key, values in (("pp", pp), ("lr", lr)):
        lo = hi = None
        for ax in rows[key]:
            y0, y1 = ax.get_ylim()
            bodies = [c for c in ax.collections
                      if isinstance(c, matplotlib.collections.PolyCollection)
                      and not isinstance(c, matplotlib.collections.PathCollection)]
            ys = np.concatenate([p.vertices[:, 1] for b in bodies for p in b.get_paths()])
            pts = np.concatenate([c.get_offsets()[:, 1] for c in ax.collections
                                  if isinstance(c, matplotlib.collections.PathCollection)])
            assert y0 < ys.min() and ys.max() < y1
            assert y0 < pts.min() and pts.max() < y1
            lo = ys.min() if lo is None else min(lo, ys.min())
            hi = ys.max() if hi is None else max(hi, ys.max())
        assert lo == pytest.approx(values.min()) and hi == pytest.approx(values.max())


# ── B. SI 7 ───────────────────────────────────────────────────────────────────

def _write_conv(conv_dir, suffix):
    """One populated 02_group_trajectories cell (High income x High urban)."""
    conv_dir.mkdir(parents=True, exist_ok=True)
    cell = {"income_group": "High_income", "urban_group": "High_urban"}
    traj = [{**cell, "source": src, "year": y, "median": 2.0, "q25": 1.5, "q75": 2.5}
            for src, years in (("CURRENT", range(1990, 2021)),
                               ("FUTURE", range(2020, 2051, 5)))
            for y in years]
    pd.DataFrame(traj).to_csv(
        conv_dir / f"group_trajectories{suffix}.csv", index=False)
    pd.DataFrame([{**cell, "n_countries": 3, "obs_2020_pct": 2.0,
                   "forecast_2020_pct": 1.1}]).to_csv(
        conv_dir / f"group_summary{suffix}.csv", index=False)


def _trajectory_key(fig):
    """(labels, handles) of the line/IQR key in panel a."""
    (leg,) = [leg for leg in _legends(fig.axes[0])
              if "Observed median and IQR" in [t.get_text() for t in leg.get_texts()]]
    return [t.get_text() for t in leg.get_texts()], leg.legend_handles


def test_si07_keys_the_baseline_period_as_fig1(tmp_path, monkeypatch, saved_figures):
    fig01 = _load("fig01_group_trajectories")
    si07 = _load("si07_ssp3_trajectories")
    for mod, suffix in ((fig01, ""), (si07, "_ssp3")):
        _write_conv(tmp_path / f"conv{suffix}", suffix)
        monkeypatch.setattr(mod, "CONV_DIR", str(tmp_path / f"conv{suffix}"))
        monkeypatch.setattr(mod, "fig_dir", lambda scope="": str(tmp_path))

    fig01.main()
    n_fig1 = len(saved_figures)
    si07._render_one_ssp("SSP3")
    labels1, handles1 = _trajectory_key(saved_figures[0])
    labels7, handles7 = _trajectory_key(saved_figures[n_fig1])

    assert labels7 == [s.replace("Projected median", "SSP3 median") for s in labels1]
    b1, b7 = (h[labels.index("Baseline period")]
              for h, labels in ((handles1, labels1), (handles7, labels7)))
    np.testing.assert_allclose(b7.get_facecolor(), b1.get_facecolor())
    np.testing.assert_allclose(b7.get_edgecolor(), b1.get_edgecolor())


# ── B. SI 2 ───────────────────────────────────────────────────────────────────

def test_si02_status_legend_title_is_observation_based():
    texts = _literals("si02_africa_ssp_range_asymmetry")
    assert "Observation-based (2050)" in texts
    assert [s for s in texts if "Observed (2050" in s] == []


# ── C. Deposited-table labels ─────────────────────────────────────────────────

def test_crosstab_markdown_names_the_three_ssp_range_columns():
    mod = _load_path("_rendering_crosstab", CROSSTAB)
    ct = pd.DataFrame([[3, 1, 0], [2, 4, 1]], index=["Severe", "Moderate"],
                      columns=["Beyond", "Within", "Below"])
    header = mod.render_crosstab_md(ct).splitlines()[0]
    assert header == ("| Projection-capture class in 2050 | " + " | ".join(SSP_RANGE_KEY)
                      + " | Row total |")


def test_st8_workbook_names_the_three_ssp_range_columns():
    st = _load_path("_rendering_si_xlsx_tables", XLSX_TABLES)
    crosstab = pd.DataFrame({
        "capture_class_2050": ["severe", "moderate", "adequate", "column_total"],
        "above": [3, 2, 0, 5], "within": [1, 4, 0, 5], "below": [0, 1, 0, 1],
        "row_total": [4, 7, 0, 11]})
    countries = pd.DataFrame({
        "wb_a3": ["AAA"], "ssp_range_status": ["Beyond"], "obs_2050": [0.1], "ssp_min": [0.02],
        "ssp_max": [0.05], "severity": ["Severe"], "u_norm_2050": [0.3],
        "obs_baseline": [0.08], "fcast_baseline": [0.03]})
    book = st.build_st8({"crosstab": crosstab, "countries": countries})
    assert list(book.primary.columns) == (["Projection-capture class in 2050"]
                                          + list(SSP_RANGE_KEY) + ["Row total"])
    assert list(book.panels["Row shares"].columns)[1:] == \
        [f"{label} (% of row)" for label in SSP_RANGE_KEY]


def _agg_renderer(fig):
    """Renderer of the drawn figure. From matplotlib 3.11 pyplot.close() leaves
    the figure a bare FigureCanvasBase (no get_renderer), so draw it on its own
    Agg canvas."""
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return canvas.get_renderer()
