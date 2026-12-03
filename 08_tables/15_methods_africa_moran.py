"""Moran's I of the income-and-climate residuals of log2(Rc) for the 53 African
countries (Supplementary Methods S6; Supplementary Note 2).

Queen-contiguity weights from a country-centroid Voronoi tessellation,
999 permutations, on residuals of log2(Rc) ~ income + climate for the 53
African countries in the main analysis set, where Rc is the
SSP-upper-bound ratio of Fig. 5, read from country_table.csv:
Rc = obs_2050 / ssp_max (obs_2050: per-product 2018-2020 anchors and
2010-2020 Theil-Sen slopes, medians across products, extrapolated
31 years from the 2019-centred anchor; ssp_max = max over the five
cross-family median SSP endpoints at 2050).

All 53 countries enter; a non-positive or non-finite Rc stops the script.

Output: 08_tables/methods_africa_moran.csv
"""
import os
import warnings

import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import Voronoi

from urban_land_projections import pipeline_config as cfg

# Repo-local data/derived/ by default; override with PROJ_OUT_ROOT.
RUN = str(cfg.OUT_ROOT)
OUT_DIR = os.path.join(RUN, "08_tables")
COUNTRY_TABLE_CSV = os.path.join(RUN, "06_country_table", "country_table.csv")

SEED = 42
N_PERM = 999


def africa_rc(master: pd.DataFrame) -> pd.DataFrame:
    """African rows of the main analysis set with Rc = obs_2050 / ssp_max and
    y = log2(Rc); raises if any Rc is not positive and finite (log2(Rc)
    undefined or infinite, e.g. ssp_max = 0)."""
    m = master[(master["in_main_set"].astype(str) == "True")
               & (master["is_africa"].astype(str) == "True")].copy()
    m["Rc"] = m["obs_2050"] / m["ssp_max"]
    bad = m.loc[~(np.isfinite(m["Rc"]) & (m["Rc"] > 0)), "wb_a3"].tolist()
    if bad:
        raise ValueError(f"Rc = obs_2050 / ssp_max is not positive and finite "
                         f"for {bad}; log2(Rc) is undefined")
    m["y"] = np.log2(m["Rc"])
    return m


def driver_residuals(m: pd.DataFrame):
    """OLS of y ~ income + climate dummies; returns (residuals, fit).

    The design holds a constant plus one dummy for every income level and
    every climate zone, so it is rank-deficient (7 columns, rank 5 for the
    53 African countries) and statsmodels solves it by pseudo-inverse. The
    coefficients are not unique, but the fitted values, residuals and R2
    used here equal those of a full-rank coding, so the
    SingularMatrixWarning is silenced.
    """
    X = pd.get_dummies(m[["income_group", "climate_zone"]], dtype=float)
    X = X.loc[:, X.std() > 0]
    import statsmodels.api as sm
    from statsmodels.tools.sm_exceptions import SingularMatrixWarning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SingularMatrixWarning)
        fit = sm.OLS(m["y"].values, sm.add_constant(X.values)).fit()
    return fit.resid, fit


def voronoi_queen_weights(codes: pd.Series) -> np.ndarray:
    """Row-standardised queen contiguity from a Voronoi tessellation of
    equal-area (EPSG:6933) representative points of the countries."""
    # Boundaries live under DATA_ROOT (data/inputs), not under the output root.
    shp = gpd.read_file(str(cfg.aux_path(
        "03_Boundary_data", "01_WorldBank",
        "World Bank Official Boundaries - Admin 0", "WB_GAD_ADM0.shp")))
    code_col = next(c for c in ("WB_A3", "ISO_A3", "ADM0_CODE", "WB_ADM0_CO")
                    if c in shp.columns)
    shp = shp[[code_col, "geometry"]].rename(columns={code_col: "wb_a3"})
    shp["wb_a3"] = cfg.remap_wb_a3(shp["wb_a3"])
    shp = shp.dissolve(by="wb_a3").reset_index()
    geo = pd.DataFrame({"wb_a3": codes.values}).merge(shp, on="wb_a3",
                                                      how="left")
    assert geo["geometry"].notna().all(), \
        f"missing geom: {geo.loc[geo['geometry'].isna(), 'wb_a3'].tolist()}"
    pts = (gpd.GeoDataFrame(geo, geometry="geometry", crs=shp.crs)
           .to_crs("EPSG:6933").geometry.representative_point())
    xy = np.c_[pts.x.values, pts.y.values]

    vor = Voronoi(xy)
    n = len(xy)
    W = np.zeros((n, n))
    for a, b in vor.ridge_points:
        W[a, b] = W[b, a] = 1.0
    return W / W.sum(axis=1, keepdims=True)          # row-standardized


def moran(z: np.ndarray, W: np.ndarray) -> float:
    zc = z - z.mean()
    return (len(z) / W.sum()) * (zc @ W @ zc) / (zc @ zc)


def main() -> None:
    m = africa_rc(pd.read_csv(COUNTRY_TABLE_CSV))
    assert len(m) == cfg.HEADLINE_GATE["africa_n"], len(m)
    resid, fit = driver_residuals(m)
    W = voronoi_queen_weights(m["wb_a3"])
    n = len(resid)

    I_obs = moran(resid, W)
    rng = np.random.default_rng(SEED)
    perms = np.array([moran(rng.permutation(resid), W) for _ in range(N_PERM)])
    p_one = (1 + (perms >= I_obs).sum()) / (N_PERM + 1.0)   # one-sided (positive)
    p_two = (1 + (np.abs(perms) >= abs(I_obs)).sum()) / (N_PERM + 1.0)
    EI = -1.0 / (n - 1)

    print(f"n = {n} African countries | model R2 = {fit.rsquared:.3f}")
    print(f"Moran's I (residuals) = {I_obs:.3f}  E[I] = {EI:.3f}")
    print(f"one-sided (positive) p = {p_one:.3f} | two-sided p = {p_two:.3f}")

    os.makedirs(OUT_DIR, exist_ok=True)
    pd.DataFrame([{
        "n": n, "model_r2": fit.rsquared, "moran_I": I_obs, "expected_I": EI,
        "p_onesided_pos": p_one, "p_twosided": p_two, "n_perm": N_PERM,
        "weights": "queen-contiguity via Voronoi of EPSG:6933 centroids, "
                   "row-standardized",
    }]).to_csv(os.path.join(OUT_DIR, "methods_africa_moran.csv"), index=False)
    print(f"[wrote] {os.path.join(OUT_DIR, 'methods_africa_moran.csv')}")


if __name__ == "__main__":
    main()
