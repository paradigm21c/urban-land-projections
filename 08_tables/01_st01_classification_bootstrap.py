#!/usr/bin/env python
"""
01_st01_classification_bootstrap.py — Supplementary Table 1: bootstrap
uncertainty band for the manuscript's headline classification count: the
number of the 177 main-set countries above the SSP range by 2050 (expected
point value: pipeline_config.HEADLINE_GATE).

The observation-based 2050 side of the SSP-range classification is a point
estimate; this script propagates observed-slope estimation uncertainty into
the classification counts. The projection side (per-SSP cross-family
medians at 2050, one RCP per SSP) stays fixed; the ensembling design is
not varied here.

Adopted-spec point classification (mirrors
07_figures/fig02_ssp_range_position.py exactly)
----------------------------------------------------------------------
* Obs: canonical 6-product subset (pipeline_config.EXCLUDE_CURRENT
  complement = C3S, GHSL, GISA, GISD30, GLCFCS, WSF_1985_2015),
  year <= OBS_END_YEAR (2021), main analysis set (N=177).
* Baseline (per-product first): per-product mean over BASELINE_YEARS (2018-2020),
  then median across products. (WSF_1985_2015 ends 2015 -> 5 anchor
  products everywhere.)
* Slope (per-product first): per-product Theil-Sen over OBS_SLOPE_WINDOW_MAIN
  (2010-2020, >=3 obs required), then median across products.
* obs_2050 = baseline + slope * 31 (pipeline_config.OBS_YEARS_TO_TARGET:
  the 2018-2020 anchor is centred on 2019, 31 years before 2050).
* SSP range: per-SSP median of u_mean_area at 2050 across the seven
  families' one-RCP realizations (urban_land_projected.csv; pipeline_config.SCENARIO_RCP);
  above if obs_2050 > max(SSP1..SSP5 medians), below if < min.

Validation gate: the script stops unless the point classification equals
pipeline_config.HEADLINE_GATE (above / within / below on N=177 and the
Africa above count) before any bootstrap runs; the pop_2050 total of the
above class is printed for reference.

Bootstrap design (B=1000, seed=42)
----------------------------------------------------------------------
Two-way cluster bootstrap of the observation side only:

1. Product level: per replicate, draw 6 products from the 6 canonical
   products with replacement. The same draw applies to every country
   (product bias is a globally systematic error — sharing the draw
   preserves cross-country error correlation, which widens the global
   count band; independent per-country draws would let product errors
   cancel across 177 countries).
2. Year level: moving-block bootstrap (block length 3) over each
   product's own observed years in the slope window 2010-2020: 11 annual
   values (C3S, GISA, GLCFCS), 2010-2015 (WSF_1985_2015), the
   2010/2015/2020 epochs (GHSL, GISD30). ceil(n/3) blocks of 3 consecutive observations (9 admissible
   starts for 11 annual values), concatenated and truncated to n, so every
   product keeps its full observation count in every replicate; a product
   with only 3 observations is one block and is always drawn whole (it
   keeps its point slope). Respects the serial autocorrelation that makes
   nominal Theil-Sen CIs untrustworthy (Methods). The block starts are
   shared across countries and products: each replicate draws one uniform
   per block slot and every product maps it onto its own admissible starts
   (year shocks — sensor transitions, product revisions — are global).
   A single draw of calendar years applied to every product would leave
   GHSL without a slope (< 3 values or a single distinct year) in about
   76% of replicates and drop it from the cross-product median.
3. Per replicate, per country: per drawn product, Theil-Sen slope on
   that product's resampled (year, value) pairs (>=3 finite values
   required, as in the >=3-obs rule; if a country's resampled values
   still fall short, the product's point slope is used and counted, so no
   product leaves a replicate); cross-product median with multiplicity ->
   slope_rep.
4. Baseline: per-product 2018-2020 anchors are computed once on the
   original years and only product-resampled (median over the drawn
   multiset). Reasons: (i) the baseline is a 3-year level
   average, not a trend — block-resampling inside a 3-year window is
   near-degenerate; (ii) product spread dominates baseline uncertainty,
   so resampling products for the baseline captures
   the dominant term; (iii) 2018-2020 is partly outside the 2010-2020
   slope panel anyway.
5. obs_2050_rep = baseline_rep + slope_rep*31 -> classify against the
   fixed per-country SSP range -> count above/within/below.
6. Fallback: if a country's replicate slope (or baseline) is undefined
   (all drawn products invalid), its point value is substituted; the
   occurrences are counted and reported (expected ~0; an all-WSF
   product draw has probability 6^-6 ~ 2e-5 per replicate). The
   per-product slope substitutions of step 3 are reported as
   n_fallback_product_slope_cells (expected 0 when every country has
   each product's full calendar).

Variants (paired via two independent RNG streams, both seeded):
  full       — products + year blocks resampled (headline band)
  prod_only  — products resampled, years fixed (sensitivity)
  year_only  — year blocks resampled, products fixed (attribution)
The prod_only product draws are identical to the full draws (stream
rng_p, seed=42); year_only uses the same year draws as full (stream
rng_y, seed=43). This makes the variance attribution paired.

Outputs
----------------------------------------------------------------------
  <OUT_ROOT>/08_tables/table_st01_country_probabilities.csv
      per-country P(above/within/below)
  <OUT_ROOT>/08_tables/table_st01_band_summary.csv
      point + band per metric x variant

OUT_ROOT defaults to the repo-local data/derived/ (pipeline_config.OUT_ROOT);
override with PROJ_OUT_ROOT.

Run:  PYTHONPATH=src python 08_tables/\
01_st01_classification_bootstrap.py
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

# ── Project package on the path ──────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

from scipy.stats import theilslopes  # noqa: E402
from urban_land_projections import pipeline_config as cfg  # noqa: E402
from urban_land_projections.pipeline_config import (  # noqa: E402
    BASELINE_YEARS, EXCLUDE_CURRENT, HEADLINE_GATE, OBS_END_YEAR,
    OBS_SLOPE_WINDOW_MAIN, OBS_YEARS_TO_TARGET)
from urban_land_projections.country_sets import load_canonical_countries  # noqa: E402

# ── Constants ────────────────────────────────────────────────────────
SEED = 42
B = 1000
BLOCK_LEN = 3
PRODUCTS = ["C3S", "GHSL", "GISA", "GISD30", "GLCFCS", "WSF_1985_2015"]
SSP_COLS = ["SSP1", "SSP2", "SSP3", "SSP4", "SSP5"]
HORIZON_YEARS = OBS_YEARS_TO_TARGET      # 31: 2019 anchor centre -> 2050
MIN_OBS_FOR_SLOPE = 3                    # mirrors reference >=3-obs rule
EXPECTED = HEADLINE_GATE                 # validation gate (pipeline_config)
ROBUST_P = 0.95                          # P(above) >= 0.95 -> robustly above
UNSTABLE_LO, UNSTABLE_HI = 0.05, 0.95    # boundary-unstable window
REMAP = {"ADO": "AND", "DRC": "COD", "ROM": "ROU",
         "TMP": "TLS", "WBG": "PSE"}     # trajectory wb_a3 -> country-table key

TRAJ_DIR = os.path.join(str(cfg.OUT_ROOT),
                        "03_country_series", "ADM0")
COUNTRY_TABLE_CSV = os.path.join(str(cfg.OUT_ROOT), "06_country_table", "country_table.csv")
OUT_DIR = os.path.join(str(cfg.OUT_ROOT), "08_tables")

YEARS = np.arange(OBS_SLOPE_WINDOW_MAIN[0],
                  OBS_SLOPE_WINDOW_MAIN[1] + 1)          # 2010..2020
N_YEARS = len(YEARS)                                     # 11
N_BLOCKS = int(np.ceil(N_YEARS / BLOCK_LEN))             # 4 block slots (max)


# ── Data loading + adopted-spec point estimate ───────────────────────
def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load CURRENT/FUTURE long CSVs (main set, canonical products) + the country table."""
    cur = pd.read_csv(os.path.join(
        TRAJ_DIR, "urban_land_observed.csv"))
    cur = cur[(cur["year"] <= OBS_END_YEAR) &
              (~cur["product"].isin(EXCLUDE_CURRENT))].copy()
    fut = pd.read_csv(os.path.join(
        TRAJ_DIR, "urban_land_projected.csv"))
    fut["ssp"] = fut["product"].str.extract(r"(SSP[1-5])")[0]
    # Loader option "B" (main analysis set, N = 177) whatever PAPER_SCOPE
    # says: the scope-aware load_paper_countries() returns the full coverage
    # set (196) under PAPER_SCOPE=si.
    main_set = set(load_canonical_countries("B"))
    cur = cur[cur["wb_a3"].isin(main_set)].copy()
    fut = fut[fut["wb_a3"].isin(main_set)].copy()
    assert not cur.duplicated(["product", "wb_a3", "year"]).any(), \
        "duplicate (product, wb_a3, year) rows in CURRENT csv"
    master = pd.read_csv(COUNTRY_TABLE_CSV)
    return cur, fut, master


def point_estimate(cur: pd.DataFrame, fut: pd.DataFrame) -> pd.DataFrame:
    """Adopted-spec classification, mirroring fig02_ssp_range_position."""
    obs_rows = []
    for wb, grp in cur.groupby("wb_a3"):
        slopes = []
        for _, pg in grp.groupby("product"):
            sw = pg[pg["year"].between(*OBS_SLOPE_WINDOW_MAIN)].sort_values("year")
            if len(sw) < MIN_OBS_FOR_SLOPE:
                continue
            slopes.append(float(theilslopes(
                sw["u_mean_area"].values, sw["year"].values.astype(float))[0]))
        if not slopes:
            continue
        anchors = []
        for _, pg in grp.groupby("product"):
            bl = pg[pg["year"].isin(BASELINE_YEARS)]["u_mean_area"]
            if len(bl) > 0:
                anchors.append(float(bl.mean()))
        if not anchors:
            continue
        slope_med = float(np.median(slopes))
        baseline = float(np.median(anchors))
        obs_rows.append({"wb_a3": wb, "slope_obs": slope_med,
                         "obs_baseline": baseline,
                         "obs_2050": baseline + slope_med * HORIZON_YEARS})
    obs_df = pd.DataFrame(obs_rows)

    fct = (fut[fut["year"] == 2050]
           .groupby(["wb_a3", "ssp"])["u_mean_area"].median()
           .reset_index()
           .pivot(index="wb_a3", columns="ssp", values="u_mean_area"))
    merged = obs_df.merge(fct, on="wb_a3", how="inner")
    merged["ssp_min"] = merged[SSP_COLS].min(axis=1)
    merged["ssp_max"] = merged[SSP_COLS].max(axis=1)
    merged["status"] = np.where(
        merged["obs_2050"] > merged["ssp_max"], "above",
        np.where(merged["obs_2050"] < merged["ssp_min"], "below", "within"))
    return merged.sort_values("wb_a3").reset_index(drop=True)


def join_master(merged: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    """Attach is_africa / pop_2050 / country_name via the wb_a3 bridge."""
    keep = ["wb_a3", "country_name", "is_africa", "pop_2050", "in_main_set"]
    mst = master[keep].rename(columns={"wb_a3": "_k"})
    out = merged.copy()
    out["_k"] = out["wb_a3"].map(REMAP).fillna(out["wb_a3"])
    out = out.merge(mst, on="_k", how="left").drop(columns=["_k"])
    assert out["is_africa"].notna().all(), "country table join dropped countries"
    assert out["pop_2050"].notna().all(), "missing pop_2050 after country table join"
    assert bool(out["in_main_set"].all()), "country outside the main set slipped through"
    return out


def validation_gate(d: pd.DataFrame) -> None:
    """Hard-stop unless the point classification reproduces HEADLINE_GATE."""
    got = {"above": int((d["status"] == "above").sum()),
           "within": int((d["status"] == "within").sum()),
           "below": int((d["status"] == "below").sum()),
           "n": len(d),
           "africa_above": int(((d["status"] == "above") &
                                d["is_africa"]).sum()),
           "africa_n": int(d["is_africa"].sum())}
    pop_above = d.loc[d["status"] == "above", "pop_2050"].sum() / 1e9
    print("[GATE] point classification:", got,
          f"| pop_2050(above) = {pop_above:.3f}B")
    if got != EXPECTED:
        raise SystemExit(
            f"VALIDATION GATE FAILED: expected {EXPECTED}, got {got}. "
            "STOP — do not interpret bootstrap results.")
    print(f"[GATE] PASSED — matches HEADLINE_GATE "
          f"{EXPECTED['above']}/{EXPECTED['within']}/{EXPECTED['below']} "
          f"on N={EXPECTED['n']}, Africa "
          f"{EXPECTED['africa_above']}/{EXPECTED['africa_n']}.")


# ── Bootstrap machinery ──────────────────────────────────────────────
def build_matrices(cur: pd.DataFrame, countries: list[str]
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Build the slope-window value cube and the fixed anchor matrix.

    Returns
      V: (n_country, 6, 11) u_mean_area at YEARS, NaN where missing
      A: (n_country, 6) per-product 2018-2020 anchor, NaN where missing
    """
    c_idx = {c: i for i, c in enumerate(countries)}
    p_idx = {p: j for j, p in enumerate(PRODUCTS)}
    y_idx = {int(y): k for k, y in enumerate(YEARS)}
    nc = len(countries)

    V = np.full((nc, len(PRODUCTS), N_YEARS), np.nan)
    w = cur[cur["year"].between(*OBS_SLOPE_WINDOW_MAIN)]
    V[w["wb_a3"].map(c_idx).values,
      w["product"].map(p_idx).values,
      w["year"].map(y_idx).values] = w["u_mean_area"].values

    A = np.full((nc, len(PRODUCTS)), np.nan)
    bl = (cur[cur["year"].isin(BASELINE_YEARS)]
          .groupby(["wb_a3", "product"])["u_mean_area"].mean().reset_index())
    A[bl["wb_a3"].map(c_idx).values,
      bl["product"].map(p_idx).values] = bl["u_mean_area"].values
    return V, A


def ts_slopes_for_yearset(V: np.ndarray, year_pos: np.ndarray) -> np.ndarray:
    """Vectorised Theil-Sen per (country, product) for one year multiset.

    V: (nc, np_, 11) value cube; year_pos: positions (any length, may
    repeat) into YEARS. Returns (nc, np_) slope matrix; NaN where the series
    has <MIN_OBS_FOR_SLOPE finite values or no finite distinct-year pair.
    """
    y = YEARS[year_pos].astype(float)                    # (len(year_pos),)
    vb = V[:, :, year_pos]                               # (nc, np_, len)
    ii, jj = np.triu_indices(len(year_pos), k=1)
    dx = y[jj] - y[ii]
    ok = dx != 0.0                                       # distinct-year pairs
    ii, jj, dx = ii[ok], jj[ok], dx[ok]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        slopes = (vb[:, :, jj] - vb[:, :, ii]) / dx      # (nc, np_, npairs)
        med = np.nanmedian(slopes, axis=2)               # all-NaN -> NaN
    n_finite = np.isfinite(vb).sum(axis=2)
    med[n_finite < MIN_OBS_FOR_SLOPE] = np.nan
    return med


def own_year_positions(V: np.ndarray) -> list[np.ndarray]:
    """Positions into YEARS of each product's observed years in the window.

    A product's calendar is the set of window years at which any country has
    a finite value (GHSL: its 2010/2015/2020 epochs; WSF_1985_2015:
    2010-2015; annual products: all 11 years).
    """
    return [np.flatnonzero(np.isfinite(V[:, j, :]).any(axis=0))
            for j in range(V.shape[1])]


def block_draw(n_obs: int, u: np.ndarray) -> np.ndarray:
    """Moving-block bootstrap indices into one product's n_obs own years.

    Block length min(BLOCK_LEN, n_obs); ceil(n_obs / length) blocks whose
    starts are floor(u * n_starts), u = the replicate's shared block
    uniforms; concatenated and truncated to n_obs. A product with no more
    observations than one block (GHSL's three epochs) is drawn whole.
    """
    if n_obs == 0:
        return np.empty(0, dtype=int)
    length = min(BLOCK_LEN, n_obs)
    n_blocks = int(np.ceil(n_obs / length))
    starts = np.floor(u[:n_blocks] * (n_obs - length + 1)).astype(int)
    return (starts[:, None] + np.arange(length)).ravel()[:n_obs]


def resampled_slopes(V: np.ndarray, own_pos: list[np.ndarray],
                     u: np.ndarray) -> np.ndarray:
    """(nc, np_) Theil-Sen slopes, each product on its own resampled years."""
    return np.column_stack([
        ts_slopes_for_yearset(V[:, [j], :], pos[block_draw(len(pos), u)])[:, 0]
        for j, pos in enumerate(own_pos)])


def median_over_draw(M: np.ndarray, draw: np.ndarray) -> np.ndarray:
    """nanmedian across a drawn product multiset (with multiplicity)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmedian(M[:, draw], axis=1)


def run_bootstrap(V: np.ndarray, A: np.ndarray, point: pd.DataFrame,
                  prod_draws: np.ndarray, year_draws: np.ndarray,
                  variant: str) -> dict:
    """One bootstrap variant. Returns per-replicate + per-country stats.

    variant: 'full' (products + years), 'prod_only', 'year_only'.
    year_draws: (B, N_BLOCKS) shared block uniforms (see block_draw).
    """
    nc = V.shape[0]
    ssp_max = point["ssp_max"].values
    ssp_min = point["ssp_min"].values
    pt_slope = point["slope_obs"].values
    pt_base = point["obs_baseline"].values
    is_afr = point["is_africa"].values.astype(bool)
    pop50 = point["pop_2050"].values.astype(float)

    identity_pos = np.arange(N_YEARS)
    S_point = ts_slopes_for_yearset(V, identity_pos)     # fixed-year slopes
    identity_draw = np.arange(len(PRODUCTS))
    own_pos = own_year_positions(V)

    cnt = {k: np.zeros(nc, dtype=np.int64) for k in ("above", "within", "below")}
    n_above = np.zeros(B, dtype=np.int64)
    n_below = np.zeros(B, dtype=np.int64)
    n_afr_above = np.zeros(B, dtype=np.int64)
    pop_above = np.zeros(B)
    n_fallback_slope = 0
    n_fallback_base = 0
    n_fallback_product = 0

    for b in range(B):
        draw = prod_draws[b] if variant != "year_only" else identity_draw
        if variant == "prod_only":
            S = S_point
        else:
            S = resampled_slopes(V, own_pos, year_draws[b])
            lost = np.isfinite(S_point) & ~np.isfinite(S)   # keep every product
            n_fallback_product += int(lost.sum())
            S = np.where(lost, S_point, S)
        slope_rep = median_over_draw(S, draw)
        base_rep = median_over_draw(A, draw)

        bad_s = ~np.isfinite(slope_rep)
        bad_b = ~np.isfinite(base_rep)
        n_fallback_slope += int(bad_s.sum())
        n_fallback_base += int(bad_b.sum())
        slope_rep[bad_s] = pt_slope[bad_s]
        base_rep[bad_b] = pt_base[bad_b]

        obs50 = base_rep + slope_rep * HORIZON_YEARS
        above = obs50 > ssp_max
        below = obs50 < ssp_min
        within = ~above & ~below
        cnt["above"] += above
        cnt["within"] += within
        cnt["below"] += below
        n_above[b] = above.sum()
        n_below[b] = below.sum()
        n_afr_above[b] = (above & is_afr).sum()
        pop_above[b] = pop50[above].sum()

    return {"variant": variant,
            "p_above": cnt["above"] / B, "p_within": cnt["within"] / B,
            "p_below": cnt["below"] / B,
            "n_above": n_above, "n_within": nc - n_above - n_below,
            "n_below": n_below, "n_afr_above": n_afr_above,
            "pop_above": pop_above,
            "n_fallback_slope": n_fallback_slope,
            "n_fallback_base": n_fallback_base,
            "n_fallback_product_slope": n_fallback_product}


def verify_vectorised_ts(V: np.ndarray, point: pd.DataFrame) -> None:
    """Identity-yearset vectorised TS must equal the scipy point slopes."""
    S = ts_slopes_for_yearset(V, np.arange(N_YEARS))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        med = np.nanmedian(S, axis=1)
    diff = np.abs(med - point["slope_obs"].values)
    assert np.nanmax(diff) < 1e-12, \
        f"vectorised Theil-Sen mismatch vs scipy: max diff {np.nanmax(diff)}"
    print(f"[CHECK] vectorised Theil-Sen == scipy point slopes "
          f"(max diff {np.nanmax(diff):.2e})")


# ── Reporting helpers ────────────────────────────────────────────────
def band_row(metric: str, variant: str, point_val: float,
             arr: np.ndarray) -> dict:
    return {"metric": metric, "variant": variant, "point": point_val,
            "mean": float(np.mean(arr)), "median": float(np.median(arr)),
            "p2_5": float(np.percentile(arr, 2.5)),
            "p97_5": float(np.percentile(arr, 97.5))}


def scalar_row(metric: str, variant: str, value: float) -> dict:
    return {"metric": metric, "variant": variant, "point": value,
            "mean": np.nan, "median": np.nan, "p2_5": np.nan,
            "p97_5": np.nan}


def loo_rows(V: np.ndarray, A: np.ndarray, point: pd.DataFrame) -> list[dict]:
    """Leave-one-product-out classification counts (fixed years).

    Deterministic complement to the bootstrap: quantifies how much any
    single product (esp. GHSL, the low-slope outlier) moves the count.
    """
    S_point = ts_slopes_for_yearset(V, np.arange(N_YEARS))
    ssp_max = point["ssp_max"].values
    ssp_min = point["ssp_min"].values
    is_afr = point["is_africa"].values.astype(bool)
    rows = []
    for j, prod in enumerate(PRODUCTS):
        draw = np.array([k for k in range(len(PRODUCTS)) if k != j])
        slope = median_over_draw(S_point, draw)
        base = median_over_draw(A, draw)
        bad = ~np.isfinite(base)
        base[bad] = point["obs_baseline"].values[bad]
        bad = ~np.isfinite(slope)
        slope[bad] = point["slope_obs"].values[bad]
        obs50 = base + slope * HORIZON_YEARS
        above = obs50 > ssp_max
        rows.append(scalar_row("n_above_global", f"loo_drop_{prod}",
                               int(above.sum())))
        rows.append(scalar_row("n_below_global", f"loo_drop_{prod}",
                               int((obs50 < ssp_min).sum())))
        rows.append(scalar_row("n_above_africa", f"loo_drop_{prod}",
                               int((above & is_afr).sum())))
    return rows


def main() -> None:
    print("=" * 70)
    print(f"Supplementary Table 1 — bootstrap band for the {EXPECTED['above']}/{EXPECTED['n']} "
          "above-SSP-range headline")
    print(f"    B={B}, seed={SEED}, block length={BLOCK_LEN}")
    print("=" * 70, flush=True)

    cur, fut, master = load_inputs()
    point = point_estimate(cur, fut)
    point = join_master(point, master)
    validation_gate(point)

    countries = point["wb_a3"].tolist()
    V, A = build_matrices(cur, countries)
    verify_vectorised_ts(V, point)

    # Paired RNG streams: products (seed) and year blocks (seed+1). The year
    # stream holds one uniform per block slot and replicate; every product
    # maps it onto its own observed years (block_draw), so year shocks are
    # shared across products and countries.
    rng_p = np.random.default_rng(SEED)
    rng_y = np.random.default_rng(SEED + 1)
    prod_draws = rng_p.integers(0, len(PRODUCTS), size=(B, len(PRODUCTS)))
    year_draws = rng_y.random(size=(B, N_BLOCKS))         # (B, 4) uniforms

    results = {}
    for variant in ("full", "prod_only", "year_only"):
        res = run_bootstrap(V, A, point, prod_draws, year_draws, variant)
        results[variant] = res
        lo, hi = np.percentile(res["n_above"], [2.5, 97.5])
        print(f"[{variant:9s}] above-count band: median "
              f"{np.median(res['n_above']):.0f}, 95% [{lo:.0f}, {hi:.0f}] "
              f"| fallbacks slope={res['n_fallback_slope']}, "
              f"base={res['n_fallback_base']}, "
              f"product slope cells={res['n_fallback_product_slope']}")

    # ── Per-country probabilities (full variant + prod-only reference) ──
    full = results["full"]
    out = point[["wb_a3", "country_name", "is_africa", "pop_2050",
                 "slope_obs", "obs_baseline", "obs_2050",
                 "ssp_min", "ssp_max", "status"]].copy()
    out["p_above"] = full["p_above"]
    out["p_within"] = full["p_within"]
    out["p_below"] = full["p_below"]
    out["p_above_prod_only"] = results["prod_only"]["p_above"]
    out["robust_above"] = out["p_above"] >= ROBUST_P
    out["boundary_unstable"] = ((out["p_above"] > UNSTABLE_LO) &
                                (out["p_above"] < UNSTABLE_HI))
    os.makedirs(OUT_DIR, exist_ok=True)
    f1 = os.path.join(OUT_DIR, "table_st01_country_probabilities.csv")
    out.to_csv(f1, index=False)
    print(f"[OUT] {f1}")

    # ── Band summary table ──
    pt_above = int((point["status"] == "above").sum())
    pt_below = int((point["status"] == "below").sum())
    pt_within = len(point) - pt_above - pt_below
    pt_afr = int(((point["status"] == "above") & point["is_africa"]).sum())
    pt_pop = point.loc[point["status"] == "above", "pop_2050"].sum() / 1e9
    rows = []
    for variant, res in results.items():
        rows.append(band_row("n_above_global", variant, pt_above,
                             res["n_above"]))
        rows.append(band_row("n_within_global", variant, pt_within,
                             len(point) - res["n_above"] - res["n_below"]))
        rows.append(band_row("n_below_global", variant, pt_below,
                             res["n_below"]))
        rows.append(band_row("n_above_africa", variant, pt_afr,
                             res["n_afr_above"]))
        rows.append(band_row("pop2050_above_billion", variant, pt_pop,
                             res["pop_above"] / 1e9))
    summ = pd.DataFrame(rows)
    # scalar diagnostics appended as their own metric rows (full variant)
    n_above_full = results["full"]["n_above"]
    extra = [
        scalar_row("n_robust_above_p95", "full",
                   int(out["robust_above"].sum())),
        scalar_row("n_above_p90", "full",
                   int((out["p_above"] >= 0.90).sum())),
        scalar_row("n_boundary_unstable", "full",
                   int(out["boundary_unstable"].sum())),
        scalar_row("min_n_above_any_replicate", "full",
                   int(n_above_full.min())),
        scalar_row("frac_reps_majority_above", "full",
                   float((n_above_full > len(point) / 2).mean())),
        scalar_row("n_fallback_slope_country_reps", "full",
                   results["full"]["n_fallback_slope"]),
        scalar_row("n_fallback_base_country_reps", "full",
                   results["full"]["n_fallback_base"]),
        scalar_row("n_fallback_product_slope_cells", "full",
                   results["full"]["n_fallback_product_slope"]),
    ]
    extra.extend(loo_rows(V, A, point))
    summ = pd.concat([summ, pd.DataFrame(extra)], ignore_index=True)
    f2 = os.path.join(OUT_DIR, "table_st01_band_summary.csv")
    summ.to_csv(f2, index=False)
    print(f"[OUT] {f2}")

    # ── Console digest ──
    ub = out[out["boundary_unstable"]].sort_values("p_above")
    print(f"\nRobustly above (P>=0.95):  {int(out['robust_above'].sum())}")
    print(f"Boundary-unstable (0.05<P<0.95): {len(ub)}")
    for _, r in ub.iterrows():
        print(f"   {r.wb_a3} {r.country_name:30s} P(above)={r.p_above:.3f} "
              f"point={r.status}")
    print("\nDone.")


if __name__ == "__main__":
    main()
