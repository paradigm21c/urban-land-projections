"""
06_st06_driver_diagnostics.py
===============================
Spatial-dependence diagnostics for the country-level driver regression:
the Moran / region-clustered / spatial-filter rows of Supplementary Table 6
and the residual Moran's I and effective n behind the Supplementary Table 22
interval deflator.

Model B (ED 5 / ST 6): u_norm ~ urban-population share (z) + income
(3 dummies) + climate (3 dummies), OLS, main analysis set (N = 177).
Countries are not spatially independent, so this script

1. tests the OLS residuals for spatial autocorrelation: Moran's I under
   row-standardised k-nearest-neighbour weights (k = 6 primary, 5-8
   sensitivity), 999-permutation pseudo P values;
2. refits with World Bank region-clustered standard errors. There are only
   G = 7 regions, so the P values come from a wild-cluster restricted
   bootstrap of the cluster-robust t statistic (Webb six-point weights,
   9,999 draws, fixed seed); the t(G - 1) reference is reported alongside;
3. refits with a Moran-eigenvector spatial filter (up to 8 eigenvectors,
   "MEMs") and splits the R2 gained over the MEMs among the three driver
   groups (MEM-conditional Shapley). The unfiltered Shapley is written too.

Notes:
  * each country is located at the equal-area centroid of its largest
    polygon (the mainland) and takes WB_REGION from its largest-area
    shapefile row (see country_points);
  * the spatial-filter Shapley holds the MEMs in every sub-model (a split
    without them would repeat the unfiltered Shapley);
  * effective n = n (1 - I) / (1 + I), the formula of the ST22
    Wilson-interval deflator.

Inputs:  <OUT_ROOT>/06_country_table/country_table.csv
         03_Boundary_data/01_WorldBank/.../WB_GAD_ADM0.shp (cfg.aux_path)
Output:  <OUT_ROOT>/08_tables/table_st06_driver_diagnostics.csv
         (long format: block, quantity, value)
"""
from __future__ import annotations

import itertools
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.neighbors import NearestNeighbors

from urban_land_projections import pipeline_config as cfg

ADM0 = Path(cfg.COUNTRY_TABLE_CSV)
SHP = cfg.aux_path("03_Boundary_data", "01_WorldBank",
                   "World Bank Official Boundaries - Admin 0", "WB_GAD_ADM0.shp")
OUT = Path(cfg.TABLES_DIR) / "table_st06_driver_diagnostics.csv"

INCOME_ORDER = ["Low_income", "LowerMiddle_income", "UpperMiddle_income", "High_income"]
CLIMATE_ORDER = ["A_Tropical", "B_Arid", "C_Temperate", "D_Cold"]
K_NN = 6                      # primary k-nearest-neighbour weights (k = 5..8 reported)
K_SENSITIVITY = (5, 6, 7, 8)
N_PERM = 999                  # Moran permutation draws
PERM_SEED = 20260601
N_MEM_MAX = 8                 # Moran eigenvectors kept by the spatial filter
EQUAL_AREA_CRS = "ESRI:54009"  # Mollweide: areas and centroids
# Wild-cluster bootstrap (few-cluster inference; MacKinnon & Webb). Webb's
# six-point weights: with G = 7 clusters Rademacher signs give only 2^7 draws.
WEBB_WEIGHTS = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5),
                         math.sqrt(0.5), 1.0, math.sqrt(1.5)])
WCB_DRAWS = 9999
WCB_SEED = 20260930
CLUSTER_COEFS = ("rate_z", "inc_High_income", "kg_B_Arid")


# ── Model B design (same as ed05_bias_drivers._design_rate) ────────
def design_rate(pb: pd.DataFrame):
    clim = pb["climate_zone"].replace({"E_Polar": "D_Cold"})
    inc = pd.get_dummies(pd.Categorical(pb["income_group"], INCOME_ORDER),
                         prefix="inc", dtype=float).drop(columns=["inc_Low_income"])
    cl = pd.get_dummies(pd.Categorical(clim, CLIMATE_ORDER),
                        prefix="kg", dtype=float).drop(columns=["kg_A_Tropical"])
    rz = ((pb["urban_pct_2024"] - pb["urban_pct_2024"].mean())
          / pb["urban_pct_2024"].std()).rename("rate_z")
    X = pd.concat([rz.reset_index(drop=True), inc.reset_index(drop=True),
                   cl.reset_index(drop=True)], axis=1).astype(float)
    return sm.add_constant(X), list(inc.columns), list(cl.columns)


def shapley(y, X: pd.DataFrame, groups: dict, base=()) -> tuple[dict, float, float]:
    """Shapley split of R2 among predictor groups.

    Every sub-model holds the intercept plus the `base` columns, so the groups
    share R2(all) - R2(base): with the Moran eigenvectors as `base` this is the
    MEM-conditional Shapley of the spatial-filter refit. Returns
    (shap, gain, r2_base); sum(shap.values()) == gain.
    """
    gnames = list(groups)
    base = list(base)

    def r2(sub):
        cols = ["const"] + base + [c for g in sub for c in groups[g]]
        return sm.OLS(y, X[cols]).fit().rsquared if len(cols) > 1 else 0.0

    r2_base = r2([])
    shap = {g: 0.0 for g in gnames}
    for g in gnames:
        rest = [x for x in gnames if x != g]
        for k in range(len(rest) + 1):
            for S in itertools.combinations(rest, k):
                S = list(S)
                w = (math.factorial(len(S)) * math.factorial(len(gnames) - len(S) - 1)
                     / math.factorial(len(gnames)))
                shap[g] += w * (r2(S + [g]) - r2(S))
    return shap, r2(gnames) - r2_base, r2_base


# ── Country locations and regions ────────────────────────────────────────────
def _largest_polygon(geom):
    """The largest Polygon of a (Multi)Polygon, by area in the geometry's CRS."""
    if geom.geom_type == "Polygon":
        return geom
    if geom.geom_type == "MultiPolygon":
        return max(geom.geoms, key=lambda part: part.area)
    raise ValueError(f"unexpected boundary geometry type: {geom.geom_type}")


def country_points(g: gpd.GeoDataFrame) -> pd.DataFrame:
    """One point and one World Bank region per WB_A3 code.

    Point: equal-area centroid of the country's largest polygon (its
    mainland). The centroid of all parts would let overseas departments,
    exclaves and remote islands drag the point away (France's would fall in
    Spain). Region: WB_REGION of the code's largest-area shapefile row, the
    sovereign mainland row (taking the first row would put Spain in MENA
    through Ceuta).
    """
    g = g.assign(WB_A3=cfg.remap_wb_a3(g["WB_A3"].fillna(g["ISO_A3"])))  # remap before the join
    row_area = g.geometry.to_crs(EQUAL_AREA_CRS).area.to_numpy()
    region = (g.assign(_area=row_area)
              .sort_values("_area", ascending=False, kind="mergesort")
              .drop_duplicates("WB_A3")
              .set_index("WB_A3")["WB_REGION"])
    parts = g[["WB_A3", "geometry"]].dissolve(by="WB_A3").to_crs(EQUAL_AREA_CRS)
    mainland = gpd.GeoSeries([_largest_polygon(geom) for geom in parts.geometry],
                             index=parts.index, crs=EQUAL_AREA_CRS)
    pts = mainland.centroid.to_crs("EPSG:4326")
    return pd.DataFrame({"wb_a3": parts.index.to_numpy(),
                         "WB_REGION": region.reindex(parts.index).to_numpy(),
                         "cx": pts.x.to_numpy(), "cy": pts.y.to_numpy()})


def load_countries(adm0=None, shp=None) -> pd.DataFrame:
    """Main-set countries of the country table (default ADM0) with a point and
    a WB region from the boundary shapefile (default SHP)."""
    adm0 = Path(ADM0 if adm0 is None else adm0)
    if not adm0.is_file():
        raise FileNotFoundError(f"{adm0} not found (01_country_table.py writes it)")
    m = pd.read_csv(adm0)
    pb = (m[m["in_main_set"].astype(str) == "True"]
          .dropna(subset=["u_norm", "obs_baseline", "income_group", "climate_zone"])
          .reset_index(drop=True))
    d = pb.merge(country_points(gpd.read_file(SHP if shp is None else shp)),
                 on="wb_a3", how="left")
    missing = d.loc[d["cx"].isna(), "wb_a3"].tolist()
    if missing:
        raise ValueError(f"{len(missing)} countries lack a boundary point: {missing}")
    return d


# ── Spatial weights and Moran's I ────────────────────────────────────────────
def knn_W(xy: np.ndarray, k: int):
    """Row-standardized k-nearest-neighbour weight matrix (great-circle).
    xy = (lon, lat) degrees. Returns dense W (n×n), row-sums = 1."""
    lon = np.radians(xy[:, 0]); lat = np.radians(xy[:, 1])
    # unit sphere xyz -> chordal distance is monotone in great-circle dist
    P = np.column_stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(P)
    _, idx = nn.kneighbors(P)
    n = len(xy); W = np.zeros((n, n))
    for i in range(n):
        nbr = idx[i, 1:]            # drop self
        W[i, nbr] = 1.0 / k
    return W


def morans_I(z: np.ndarray, W: np.ndarray):
    """Moran's I for variable z (already mean-centred ok or not) under W
    (row-standardized). Returns I, and analytic E[I], plus the lag vector."""
    n = len(z); x = z - z.mean()
    S0 = W.sum()
    lag = W @ x
    I = (n / S0) * (x @ lag) / (x @ x)
    EI = -1.0 / (n - 1)
    return I, EI, lag


def perm_pvalue(z: np.ndarray, W: np.ndarray, I_obs: float, rng, nperm=N_PERM):
    """Conditional-randomization (permutation) inference: permute residual
    labels across fixed locations, recompute I. Two-sided + one-sided>."""
    n = len(z); x = z - z.mean(); denom = x @ x
    S0 = W.sum()
    sims = np.empty(nperm)
    for b in range(nperm):
        xp = rng.permutation(x)
        sims[b] = (n / S0) * (xp @ (W @ xp)) / denom
    # pysal-style pseudo p (greater): (#{|sim|>=|obs|}+1)/(nperm+1)
    ge = np.sum(sims >= I_obs) + 1
    p_greater = ge / (nperm + 1)
    p_two = (np.sum(np.abs(sims - sims.mean()) >= abs(I_obs - sims.mean())) + 1) / (nperm + 1)
    z_score = (I_obs - sims.mean()) / sims.std(ddof=0)
    return p_greater, p_two, z_score, sims


def effective_n(n: int, moran_i: float) -> float:
    """Effective sample size n (1 - I) / (1 + I) for positive residual
    autocorrelation, n otherwise. Same formula as the ST22 Wilson
    deflator."""
    if moran_i <= 0:
        return float(n)
    return n * (1.0 - moran_i) / (1.0 + moran_i)


def moran_rows(resid: np.ndarray, un: np.ndarray, xy: np.ndarray, rng):
    """Moran's I of the residuals for k = 5..8 and of the raw response.
    Returns (rows, primary) with primary = the k = K_NN results incl. W."""
    rows, primary = [], {}
    print("\nMoran's I on OLS residuals (KNN row-standardized W, 999 perms):")
    print(f"  {'k':>3} {'I':>9} {'E[I]':>9} {'z':>7} {'p_perm(>)':>11} {'p_two':>9}")
    for k in K_SENSITIVITY:
        W = knn_W(xy, k)
        I, EI, _ = morans_I(resid, W)
        pg, p2, zs, _ = perm_pvalue(resid, W, I, rng)
        print(f"  {k:>3} {I:>9.4f} {EI:>9.4f} {zs:>7.3f} {pg:>11.4f} {p2:>9.4f}")
        rows += [("moran_resid", f"I_knn{k}", round(I, 4)),
                 ("moran_resid", f"p_perm_greater_knn{k}", round(pg, 4)),
                 ("moran_resid", f"p_perm_two_knn{k}", round(p2, 4)),
                 ("moran_resid", f"z_knn{k}", round(zs, 3))]
        if k == K_NN:
            primary = dict(I=I, EI=EI, pg=pg, p2=p2, W=W)
    # Moran's I of the raw response (for context: how much structure OLS removed)
    I_raw, _, _ = morans_I(un, primary["W"])
    _, p2_raw, _, _ = perm_pvalue(un, primary["W"], I_raw, rng)
    print(f"\n  (context) Moran's I of raw u_norm @k={K_NN}: I={I_raw:.4f} "
          f"p_two={p2_raw:.4f}  -> residual I={primary['I']:.4f} p_two={primary['p2']:.4f}")
    rows += [("moran_raw_response", f"I_knn{K_NN}", round(I_raw, 4)),
             ("moran_raw_response", f"p_perm_two_knn{K_NN}", round(p2_raw, 4))]
    n_eff = effective_n(len(resid), primary["I"])
    print(f"\nResidual Moran's I (k = {K_NN}) = {primary['I']:.4f} "
          f"(E[I]={primary['EI']:.4f}), perm p(two-sided)={primary['p2']:.4f}, "
          f"p(greater)={primary['pg']:.4f}; effective n = n(1-I)/(1+I) = {n_eff:.1f}")
    rows.append(("moran_resid", "n_effective_approx", round(n_eff, 1)))
    return rows, primary


# ── Refit (1): region-clustered SEs, wild-cluster bootstrap P ────────────────
def _cluster_t(Y: np.ndarray, X: np.ndarray, XtX_inv: np.ndarray, j: int,
               members: list, corr: float) -> np.ndarray:
    """Cluster-robust (CR1, statsmodels' default) t statistic of coefficient j
    for every row of Y (draws x n)."""
    beta = Y @ (X @ XtX_inv)                 # (draws x k) = Y X (X'X)^-1
    U = Y - beta @ X.T
    a = X @ XtX_inv[:, j]                    # sandwich weights for coefficient j
    score = np.stack([U[:, idx] @ a[idx] for idx in members], axis=1)
    return beta[:, j] / np.sqrt(corr * (score ** 2).sum(axis=1))


def wild_cluster_p(y: np.ndarray, X: pd.DataFrame, col: str, clusters,
                   draws: int = WCB_DRAWS, seed: int = WCB_SEED) -> tuple[float, float, float]:
    """Wild-cluster restricted bootstrap P for H0: coefficient `col` = 0.

    The model is refitted without `col`; its residuals are multiplied by one
    Webb weight per cluster, added back to its fitted values, and the
    cluster-robust t of `col` is recomputed on each draw. P is the symmetric
    two-sided (1 + #{|t*| >= |t|}) / (draws + 1). Also returns the observed
    cluster t and the two-sided P under t(G - 1).
    """
    Xv = X.to_numpy(dtype=float)
    j = list(X.columns).index(col)
    gid = pd.factorize(np.asarray(clusters))[0]
    G = int(gid.max()) + 1
    members = [np.flatnonzero(gid == g) for g in range(G)]
    n, k = Xv.shape
    XtX_inv = np.linalg.inv(Xv.T @ Xv)
    corr = G / (G - 1) * (n - 1) / (n - k)
    t_obs = float(_cluster_t(y[None, :], Xv, XtX_inv, j, members, corr)[0])
    Xr = np.delete(Xv, j, axis=1)
    fit_r = Xr @ np.linalg.lstsq(Xr, y, rcond=None)[0]
    weights = np.random.default_rng(seed).choice(WEBB_WEIGHTS, size=(draws, G))
    Y = fit_r[None, :] + (y - fit_r)[None, :] * weights[:, gid]
    t_star = _cluster_t(Y, Xv, XtX_inv, j, members, corr)
    p_boot = (1 + np.sum(np.abs(t_star) >= abs(t_obs))) / (draws + 1)
    p_t = 2.0 * stats.t.sf(abs(t_obs), G - 1)
    return t_obs, float(p_boot), float(p_t)


def cluster_rows(un: np.ndarray, Xc: pd.DataFrame, regions: pd.Series, ols, olsh):
    grp = regions.fillna("Other").to_numpy()
    G = len(pd.unique(grp))
    ols_cl = sm.OLS(un, Xc).fit(cov_type="cluster",
                                cov_kwds={"groups": pd.factorize(grp)[0]})
    print(f"\n--- Refit (1): WB-region-clustered SEs ({G} regions; "
          f"wild-cluster bootstrap, Webb weights, B={WCB_DRAWS}) ---")
    rows = [("refit_region_cluster", "n_clusters", G)]
    res = {}
    for col in CLUSTER_COEFS:
        t_obs, p_boot, p_t = wild_cluster_p(un, Xc, col, grp)
        res[col] = (t_obs, p_boot, p_t)
        print(f"  {col}: cluster t = {t_obs:.3f}; P bootstrap = {p_boot:.4f}, "
              f"t(G-1) = {p_t:.4f} (normal reference {float(ols_cl.pvalues[col]):.1e})")
        print(f"    SE[{col}]: OLS {ols.bse[col]:.4f} | HC3 {olsh.bse[col]:.4f} "
              f"| cluster {ols_cl.bse[col]:.4f}")
    rows += [("refit_region_cluster", "share_z_t_cluster", round(res["rate_z"][0], 3)),
             ("refit_region_cluster", "share_z_p", round(res["rate_z"][1], 4)),
             ("refit_region_cluster", "share_z_p_t_Gminus1", round(res["rate_z"][2], 4)),
             ("refit_region_cluster", "inc_High_income_p", round(res["inc_High_income"][1], 4)),
             ("refit_region_cluster", "kg_B_Arid_p", round(res["kg_B_Arid"][1], 4)),
             ("refit_region_cluster", "p_method",
              f"wild_cluster_restricted_bootstrap_webb_B{WCB_DRAWS}_seed{WCB_SEED}")]
    return rows


# ── Refit (2): Moran-eigenvector spatial filter ──────────────────────────────
def moran_eigenvectors(W: np.ndarray, resid: np.ndarray, n_max: int = N_MEM_MAX) -> np.ndarray:
    """Moran eigenvector (MEM) spatial filters (Griffith 2003): eigenvectors of
    the doubly-centred symmetric binary kNN connectivity with positive
    eigenvalues (positive spatial autocorrelation); keep the n_max that
    correlate most strongly with the OLS residual."""
    n = W.shape[0]
    Wsym = ((W > 0) | (W.T > 0)).astype(float)
    centre = np.eye(n) - np.ones((n, n)) / n
    evals, evecs = np.linalg.eigh(centre @ Wsym @ centre)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    pos = np.where(evals > 1e-8)[0]
    cors = np.array([abs(np.corrcoef(evecs[:, j], resid)[0, 1]) for j in pos])
    return evecs[:, pos[np.argsort(cors)[::-1][:n_max]]]


def filter_rows(un, Xc, groups, W, resid, I_before, rng):
    E = moran_eigenvectors(W, resid)
    mem_cols = [f"mem{j}" for j in range(E.shape[1])]
    Xf = pd.concat([Xc.reset_index(drop=True), pd.DataFrame(E, columns=mem_cols)], axis=1)
    ols_f = sm.OLS(un, Xf).fit()
    resid_f = np.asarray(ols_f.resid, dtype=float)
    I_f, _, _ = morans_I(resid_f, W)
    _, p2_f, _, _ = perm_pvalue(resid_f, W, I_f, rng)
    struct = [c for c in Xc.columns if c != "const"]
    f_struct = ols_f.f_test(", ".join(f"{c}=0" for c in struct))
    shap_f, gain_f, r2_mem = shapley(un, Xf, groups, base=mem_cols)
    pct = {g: 100 * v / gain_f for g, v in shap_f.items()}
    print(f"\n--- Refit (2): Moran-eigenvector spatial filter (+{E.shape[1]} MEMs) ---")
    print(f"  residual Moran's I after filtering: {I_f:.4f} (p_two={p2_f:.4f})  [was {I_before:.4f}]")
    print(f"  structural-block F = {float(f_struct.fvalue):.3f} df=({len(struct)},"
          f"{int(ols_f.df_resid)}) p={float(f_struct.pvalue):.2e}; "
          f"rate_z p = {float(ols_f.pvalues['rate_z']):.1e}")
    print(f"  MEM-conditional Shapley of R2 {ols_f.rsquared:.4f} - {r2_mem:.4f} (MEMs only): "
          f"rate {pct['rate']:.1f}% / income {pct['income']:.1f}% / climate {pct['climate']:.1f}%")
    return [("refit_spatial_filter", "n_mem", E.shape[1]),
            ("refit_spatial_filter", "resid_I_after", round(I_f, 4)),
            ("refit_spatial_filter", "resid_p_two_after", round(p2_f, 4)),
            ("refit_spatial_filter", "structural_F", round(float(f_struct.fvalue), 3)),
            ("refit_spatial_filter", "structural_F_p", float(f_struct.pvalue)),
            ("refit_spatial_filter", "share_z_p", float(ols_f.pvalues["rate_z"])),
            ("refit_spatial_filter", "R2_mem_only", round(r2_mem, 4)),
            ("refit_spatial_filter", "R2_filtered", round(ols_f.rsquared, 4)),
            ("refit_spatial_filter", "shap_basis", "mem_conditional"),
            ("refit_spatial_filter", "shap_share_pct", round(pct["rate"], 1)),
            ("refit_spatial_filter", "shap_income_pct", round(pct["income"], 1)),
            ("refit_spatial_filter", "shap_climate_pct", round(pct["climate"], 1))]


def spatial_rows(d: pd.DataFrame) -> list:
    """Every ST 6 spatial-diagnostic row (block, quantity, value) for the
    main-set table d from load_countries(); prints the report on the way."""
    n = len(d)
    rng = np.random.default_rng(PERM_SEED)

    # ── Fit Model B (classical F; HC3 = manuscript SEs) ──
    Xc, inc_cols, kg_cols = design_rate(d)
    groups = {"rate": ["rate_z"], "income": inc_cols, "climate": kg_cols}
    un = d["u_norm"].to_numpy(dtype=float)
    ols = sm.OLS(un, Xc).fit()
    olsh = sm.OLS(un, Xc).fit(cov_type="HC3")
    resid = np.asarray(ols.resid, dtype=float)
    shapB, fullB, _ = shapley(un, Xc, groups)
    shareB = {g: 100 * v / fullB for g, v in shapB.items()}

    print("=" * 72)
    print("Moran's I on the Model B OLS residuals (Extended Data Fig. 5 / Supplementary Table 6 spatial rows)")
    print("=" * 72)
    print(f"Model B: u_norm ~ urban_pct_2024(z) + income(3) + climate(3)   n={n}")
    print(f"  classical F = {ols.fvalue:.3f}  df=({int(ols.df_model)},{int(ols.df_resid)})  "
          f"p={ols.f_pvalue:.2e}  R2={ols.rsquared:.4f} (adj {ols.rsquared_adj:.4f})")
    print(f"  HC3 Wald F  = {olsh.fvalue:.3f}  p={olsh.f_pvalue:.2e}")
    print(f"  Shapley     = rate {shareB['rate']:.1f}% / income {shareB['income']:.1f}% / "
          f"climate {shareB['climate']:.1f}%")

    rows, primary = moran_rows(resid, un, d[["cx", "cy"]].to_numpy(), rng)
    rows += cluster_rows(un, Xc, d["WB_REGION"], ols, olsh)
    rows += filter_rows(un, Xc, groups, primary["W"], resid, primary["I"], rng)
    rows += [("model", "F_classical", round(ols.fvalue, 3)),
             ("model", "R2", round(ols.rsquared, 4)),
             ("model", "n", n),
             ("model", "shap_share_pct", round(shareB["rate"], 1)),
             ("model", "shap_income_pct", round(shareB["income"], 1)),
             ("model", "shap_climate_pct", round(shareB["climate"], 1)),
             ("model", "weights", f"knn{K_NN}_rowstd_equalarea_largest_polygon_centroids")]
    return rows


def main():
    rows = spatial_rows(load_countries())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["block", "quantity", "value"]).to_csv(OUT, index=False)
    print(f"\n[wrote] {OUT}")


if __name__ == "__main__":
    main()
