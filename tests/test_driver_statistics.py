#!/usr/bin/env python3
"""
Extended Data Fig. 5 and Supplementary Table 6 statistics, and the producer of
the ST 6 spatial rows.

- VIFs are computed with the intercept (standard VIF)
- the partial Spearman is rank-based (ranks of y, x and the controls)
- the spatial-filter Shapley holds the Moran eigenvectors in every
  sub-model (MEM-conditional); the unfiltered split is kept too
- region-clustered P values come from a wild-cluster restricted
  bootstrap (Webb weights, >= 9999 draws, fixed seed); no joint Wald F
- the release ships, registers and runs the Moran producer
- country points sit on the largest polygon; WB region from the
  largest (sovereign mainland) shapefile row
- a failing ED 5 fails the figures stage of run_all.sh
"""

import importlib.util
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(REPO))

ED05 = REPO / "07_figures" / "ed05_bias_drivers.py"

ST06 = REPO / "08_tables" / "06_st06_driver_diagnostics.py"

ST06_REL_PATH = "08_tables/06_st06_driver_diagnostics.py"

INCOME_ORDER = ["Low_income", "LowerMiddle_income", "UpperMiddle_income", "High_income"]

CLIMATES = ["A_Tropical", "B_Arid", "C_Temperate", "D_Cold", "E_Polar"]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # register before exec (Python 3.13 dataclass rule)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ed05():
    return _load("drivers_ed05_under_test", ED05)


@pytest.fixture(scope="module")
def st06():
    return _load("drivers_st06_under_test", ST06)


# ── synthetic inputs ─────────────────────────────────────────────────────────
def _correlated_design(n=240, seed=0):
    """Correlated, non-centred predictors (where the uncentred VIF is wrong)."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    b = 0.7 * a + rng.normal(scale=0.6, size=n) + 3.0
    c = (a + rng.normal(size=n) > 0.5).astype(float)
    e = rng.normal(size=n) + 5.0
    return pd.DataFrame({"a": a, "b": b, "c": c, "e": e})


def _inverse_correlation_vif(X):
    return np.diag(np.linalg.inv(np.corrcoef(X.to_numpy(dtype=float), rowvar=False)))


def _ppcor_rank_partial(y, x, controls):
    """Partial Spearman via the inverse of the rank-correlation matrix (ppcor)."""
    R = np.column_stack([rankdata(v) for v in (y, x, *np.asarray(controls).T)])
    P = np.linalg.inv(np.corrcoef(R, rowvar=False))
    return -P[0, 1] / np.sqrt(P[0, 0] * P[1, 1])


def _synthetic_master(n=120, seed=3):
    """Main-analysis-set country table with every income and climate class."""
    rng = np.random.default_rng(seed)
    urban = rng.uniform(10, 95, n)
    return pd.DataFrame({
        "wb_a3": [f"C{i:03d}" for i in range(n)],
        "in_main_set": True,
        "u_norm": 0.3 + 0.006 * urban + rng.normal(scale=0.15, size=n),
        "obs_baseline": rng.uniform(0.01, 0.3, n),
        "income_group": [INCOME_ORDER[i % 4] for i in range(n)],
        "climate_zone": [CLIMATES[(i // 4) % 5] for i in range(n)],
        "urban_pct_2024": urban,
    })


# ── VIF with the intercept ───────────────────────────────────────────────────
class TestVif:

    def test_vifs_equal_the_inverse_correlation_diagonal(self, ed05):
        X = _correlated_design()
        got = ed05._vifs(sm.add_constant(X))
        assert list(got.index) == list(X.columns)
        np.testing.assert_allclose(got.to_numpy(), _inverse_correlation_vif(X), rtol=1e-8)

    def test_design_without_the_intercept_is_rejected(self, ed05):
        with pytest.raises(ValueError, match="const"):
            ed05._vifs(_correlated_design())

    def test_deposited_vifs_are_the_standard_ones(self, ed05, tmp_path, monkeypatch):
        pb = _synthetic_master()
        dep = ed05.deposit_decomposition(pb, ed05.fit_country_model(pb), tmp_path / "dec.csv")
        Xc, _, _ = ed05._design_rate(pb)
        expected = _inverse_correlation_vif(Xc.drop(columns=["const"])).max()
        assert dep["vif_max"] == pytest.approx(expected, rel=1e-8)
        rows = pd.read_csv(tmp_path / "dec.csv").set_index("quantity")["value"]
        assert float(rows["VIF_max"]) == pytest.approx(round(expected, 2))

        bf = _builtform_deposit(ed05, pb, tmp_path, monkeypatch)
        form, rate, base = bf["form_z"], bf["rate_z"], bf["base_z"]
        d = pd.concat([rate, form, base], axis=1)
        X = pd.concat([d[["rate_z", "form_z"]], _dummies(bf["pb"])], axis=1)
        expected_form = _inverse_correlation_vif(X)[list(X.columns).index("form_z")]
        assert float(bf["rows"]["VIF_builtform"]) == pytest.approx(round(expected_form, 2))


def _dummies(pb):
    clim = pb["climate_zone"].replace({"E_Polar": "D_Cold"})
    inc = pd.get_dummies(pd.Categorical(pb["income_group"], INCOME_ORDER),
                         prefix="inc", dtype=float).drop(columns=["inc_Low_income"])
    cl = pd.get_dummies(pd.Categorical(clim, ["A_Tropical", "B_Arid", "C_Temperate", "D_Cold"]),
                        prefix="kg", dtype=float).drop(columns=["kg_A_Tropical"])
    return pd.concat([inc, cl], axis=1)


def _builtform_deposit(ed05, pb, tmp_path, monkeypatch):
    """Run deposit_builtform_robustness on pb with a synthetic WSF3D zonal table."""
    rng = np.random.default_rng(11)
    bv = np.exp(rng.normal(6.5, 0.6, len(pb)) + 0.01 * pb["urban_pct_2024"].to_numpy())
    # wide layout, one row per country
    zonal = pd.DataFrame({"wb_a3": pb["wb_a3"], "WSF3D_BV_density_m3_per_m2": bv,
                          "WSF3D_BH_m": rng.uniform(5, 30, len(pb)),
                          "WSF3D_BF": rng.uniform(0.1, 0.9, len(pb))})
    zonal_csv = tmp_path / "building_volume_by_country.csv"
    zonal.to_csv(zonal_csv, index=False)
    monkeypatch.setattr(ed05, "WSF3D_ZONAL", zonal_csv)
    res = ed05.deposit_builtform_robustness(pb, tmp_path / "bf.csv")

    def z(s):
        return (s - s.mean()) / s.std()
    pb = pb.reset_index(drop=True)
    return {"res": res, "pb": pb, "bv": bv,
            "rows": pd.read_csv(tmp_path / "bf.csv").set_index("quantity")["value"],
            "form_z": z(pd.Series(np.log(bv))).rename("form_z"),
            "rate_z": z(pb["urban_pct_2024"]).rename("rate_z"),
            "base_z": z(pb["obs_baseline"]).rename("base_z")}


# ── Rank-based partial Spearman ──────────────────────────────────────────────
class TestPartialSpearman:

    @staticmethod
    def _data(n=177, seed=1):
        rng = np.random.default_rng(seed)
        z1 = rng.normal(size=n)
        z2 = rng.lognormal(size=n)
        x = np.exp(0.5 * z1 + rng.normal(size=n))
        y = z2 ** 2 + 0.3 * np.log(x) + rng.normal(size=n)
        return y, x, pd.DataFrame({"z1": z1, "z2": z2})

    def test_matches_the_inverse_rank_correlation_partial_with_n_minus_4_df(self, ed05):
        y, x, controls = self._data()
        rho, p = ed05._partial_spearman(y, x, controls)
        expected = _ppcor_rank_partial(y, x, controls)
        assert rho == pytest.approx(expected, abs=1e-10)
        df = len(y) - 4
        t = expected * np.sqrt(df / (1 - expected ** 2))
        assert p == pytest.approx(2 * stats.t.sf(abs(t), df), rel=1e-8)

    def test_is_invariant_to_monotone_transforms(self, ed05):
        y, x, controls = self._data()
        rho, p = ed05._partial_spearman(y, x, controls)
        moved = pd.DataFrame({"z1": np.arctan(controls["z1"]), "z2": np.log(controls["z2"])})
        rho2, p2 = ed05._partial_spearman(np.exp(y / 10), np.cbrt(x), moved)
        assert (rho2, p2) == pytest.approx((rho, p), abs=1e-12)

    def test_the_deposit_uses_the_rank_partial(self, ed05, tmp_path, monkeypatch):
        pb = _synthetic_master()
        bf = _builtform_deposit(ed05, pb, tmp_path, monkeypatch)
        expected = _ppcor_rank_partial(bf["pb"]["u_norm"], bf["bv"],
                                       bf["pb"][["obs_baseline", "urban_pct_2024"]])
        assert bf["res"]["partial_rho"] == pytest.approx(expected, abs=1e-10)
        assert float(bf["rows"]["partial_rho_form_unorm_given_stage"]) == pytest.approx(
            round(expected, 3))


# ── MEM-conditional Shapley ──────────────────────────────────────────────────
def _toy_regression(n=300, seed=4):
    rng = np.random.default_rng(seed)
    g1 = rng.normal(size=n)
    g2 = rng.normal(size=n)
    m0 = g1 + 0.5 * rng.normal(size=n)        # base column overlapping group g1
    m1 = rng.normal(size=n)
    y = g1 + 0.5 * g2 + 0.8 * m0 + 0.4 * m1 + rng.normal(size=n)
    X = sm.add_constant(pd.DataFrame({"g1": g1, "g2": g2, "m0": m0, "m1": m1}))
    return y, X, {"g1": ["g1"], "g2": ["g2"]}


class TestMemConditionalShapley:

    def test_without_a_base_the_split_is_the_plain_r2_split(self, st06):
        y, X, groups = _toy_regression()
        X = X[["const", "g1", "g2"]]
        shap, gain, r2_base = st06.shapley(y, X, groups)
        assert r2_base == 0.0
        assert gain == pytest.approx(sm.OLS(y, X).fit().rsquared)
        assert sum(shap.values()) == pytest.approx(gain)

    def test_with_a_base_the_groups_share_the_gain_over_the_base(self, st06):
        y, X, groups = _toy_regression()
        shap, gain, r2_base = st06.shapley(y, X, groups, base=["m0", "m1"])
        full = sm.OLS(y, X).fit().rsquared
        base_only = sm.OLS(y, X[["const", "m0", "m1"]]).fit().rsquared
        assert r2_base == pytest.approx(base_only)
        assert gain == pytest.approx(full - base_only)
        assert sum(shap.values()) == pytest.approx(gain)

    def test_conditioning_moves_the_split_when_the_base_overlaps_a_group(self, st06):
        y, X, groups = _toy_regression()
        plain, plain_gain, _ = st06.shapley(y, X[["const", "g1", "g2"]], groups)
        cond, cond_gain, _ = st06.shapley(y, X, groups, base=["m0", "m1"])
        share_plain = plain["g1"] / plain_gain
        share_cond = cond["g1"] / cond_gain
        assert share_cond < share_plain - 0.05


# ── Wild-cluster restricted bootstrap ────────────────────────────────────────
def _clustered_data(effect, seed, G=7, per=20):
    rng = np.random.default_rng(seed)
    gid = np.repeat(np.arange(G), per)
    n = G * per
    x = rng.normal(size=n) + rng.normal(size=G)[gid]
    z = rng.normal(size=n)
    y = effect * x + 0.3 * z + rng.normal(size=G)[gid] + rng.normal(size=n)
    X = sm.add_constant(pd.DataFrame({"x": x, "z": z}))
    return y, X, np.array([f"R{g}" for g in gid])


class TestWildClusterBootstrap:

    def test_observed_t_is_the_statsmodels_cluster_t(self, st06):
        y, X, grp = _clustered_data(0.5, 0)
        t_obs, _, _ = st06.wild_cluster_p(y, X, "x", grp, draws=99)
        ref = sm.OLS(y, X).fit(cov_type="cluster",
                               cov_kwds={"groups": pd.factorize(grp)[0]}).tvalues["x"]
        assert t_obs == pytest.approx(ref, rel=1e-10)

    def test_t_reference_uses_G_minus_1_df(self, st06):
        y, X, grp = _clustered_data(0.5, 0)
        t_obs, _, p_t = st06.wild_cluster_p(y, X, "x", grp, draws=99)
        assert p_t == pytest.approx(2 * stats.t.sf(abs(t_obs), 6))

    def test_bootstrap_p_matches_a_statsmodels_reference_loop(self, st06):
        y, X, grp = _clustered_data(0.4, 5)
        gid = pd.factorize(grp)[0]
        draws, seed = 199, 123
        _, p, _ = st06.wild_cluster_p(y, X, "x", grp, draws=draws, seed=seed)
        # independent WCR: restricted fit without x, Webb weights per cluster,
        # statsmodels cluster-robust t on every draw (same random stream)
        fit_r = sm.OLS(y, X.drop(columns=["x"])).fit()
        weights = np.random.default_rng(seed).choice(st06.WEBB_WEIGHTS, size=(draws, 7))
        t_obs = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": gid}).tvalues["x"]
        t_star = [sm.OLS(fit_r.fittedvalues + fit_r.resid * weights[b, gid], X)
                  .fit(cov_type="cluster", cov_kwds={"groups": gid}).tvalues["x"]
                  for b in range(draws)]
        expected = (1 + np.sum(np.abs(t_star) >= abs(t_obs))) / (draws + 1)
        assert p == pytest.approx(expected)
        # with 7 clusters the normal reference is anti-conservative
        assert p > 2 * stats.norm.sf(abs(t_obs))

    def test_fixed_seed_is_reproducible(self, st06):
        y, X, grp = _clustered_data(0.5, 0)
        assert st06.wild_cluster_p(y, X, "x", grp) == st06.wild_cluster_p(y, X, "x", grp)

    def test_defaults_are_webb_weights_and_at_least_9999_draws(self, st06):
        w = st06.WEBB_WEIGHTS
        assert len(w) == 6
        assert w.mean() == pytest.approx(0.0, abs=1e-12)
        assert (w ** 2).mean() == pytest.approx(1.0)
        assert st06.WCB_DRAWS >= 9999

    def test_a_strong_effect_is_significant_and_a_null_one_is_not(self, st06):
        y, X, grp = _clustered_data(2.0, 1)
        assert st06.wild_cluster_p(y, X, "x", grp)[1] < 0.05
        y, X, grp = _clustered_data(0.0, 2)
        assert st06.wild_cluster_p(y, X, "x", grp)[1] > 0.05


# ── Country points and regions ───────────────────────────────────────────────
def _square(x0, y0, size):
    from shapely.geometry import Polygon
    return Polygon([(x0, y0), (x0 + size, y0), (x0 + size, y0 + size), (x0, y0 + size)])


class TestCountryPoints:

    @staticmethod
    def _frame():
        import geopandas as gpd
        return gpd.GeoDataFrame({
            "WB_A3": ["AAA", "AAA", "BBB", None],
            "ISO_A3": ["AAA", "AAA", "BBB", "ADO"],
            "WB_REGION": ["MENA", "Other", "AFR", "ECA"],
        }, geometry=[_square(100, -10, 3),   # overseas part, listed first
                     _square(0, 40, 10),     # mainland
                     _square(20, 0, 4),
                     _square(30, 30, 1)],    # null WB_A3: ISO 'ADO' -> remapped 'AND'
            crs="EPSG:4326")

    def test_point_is_on_the_mainland_and_region_from_the_largest_row(self, st06):
        pts = st06.country_points(self._frame()).set_index("wb_a3")
        assert pts.loc["AAA", "WB_REGION"] == "Other"
        assert 0 < pts.loc["AAA", "cx"] < 10 and 40 < pts.loc["AAA", "cy"] < 50
        assert pts.loc["BBB", "WB_REGION"] == "AFR"
        assert "AND" in pts.index and "ADO" not in pts.index

    def test_input_frame_is_not_modified(self, st06):
        g = self._frame()
        before = g.copy()
        st06.country_points(g)
        assert g["WB_A3"].isna().sum() == 1
        assert g.drop(columns="geometry").equals(before.drop(columns="geometry"))


def test_effective_n_formula(st06):
    assert st06.effective_n(177, 0.1859) == pytest.approx(177 * (1 - 0.1859) / (1 + 0.1859))
    assert st06.effective_n(177, -0.01) == 177.0


# ── End to end: the producer computes the ST 6 rows ──────────────────────────
def _synthetic_world(tmp_path, n=56, seed=7):
    import geopandas as gpd
    rng = np.random.default_rng(seed)
    codes = [f"Q{i:02d}" for i in range(n)]
    geoms = [_square(-150 + 40 * (i % 8) + rng.uniform(0, 5),
                     -40 + 12 * (i // 8) + rng.uniform(0, 3), 4) for i in range(n)]
    regions = [f"REG{i // 8}" for i in range(n)]          # 7 regions
    shp = tmp_path / "bnd" / "WB_GAD_ADM0.shp"
    shp.parent.mkdir()
    gpd.GeoDataFrame({"WB_A3": codes, "ISO_A3": codes, "WB_REGION": regions},
                     geometry=geoms, crs="EPSG:4326").to_file(shp)
    master = _synthetic_master(n=n, seed=seed).assign(wb_a3=codes)
    adm0 = tmp_path / "country_table.csv"
    master.to_csv(adm0, index=False)
    return adm0, shp


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return _synthetic_world(tmp_path_factory.mktemp("world"))


@pytest.fixture(scope="module")
def st6_rows(st06, world):
    rows = st06.spatial_rows(st06.load_countries(*world))
    return pd.DataFrame(rows, columns=["block", "quantity", "value"])


def test_spatial_rows_carry_the_fixed_st6_statistics(st06, world, st6_rows):
    q = st6_rows.set_index(["block", "quantity"])["value"]
    assert q.index.is_unique            # ST22 reads exactly one moran_resid/I_knn6 row
    assert not st6_rows["quantity"].isin(["WaldF", "WaldF_p"]).any()
    assert 0 < float(q["refit_region_cluster", "share_z_p"]) <= 1
    assert int(q["refit_region_cluster", "n_clusters"]) == 7
    assert "webb" in q["refit_region_cluster", "p_method"]
    assert q["refit_spatial_filter", "shap_basis"] == "mem_conditional"
    for block in ("refit_spatial_filter", "model"):
        shares = [float(q[block, f"shap_{g}_pct"]) for g in ("share", "income", "climate")]
        assert sum(shares) == pytest.approx(100.0, abs=0.2)
    n = int(q["model", "n"])
    I6 = float(q["moran_resid", "I_knn6"])
    assert float(q["moran_resid", "n_effective_approx"]) == pytest.approx(
        st06.effective_n(n, I6), abs=0.1)
    assert "largest_polygon" in q["model", "weights"]
    # the spatial-filter split is the MEM-conditional one (independent FWL check)
    expected = _fwl_mem_conditional_shares(st06, *world)
    for g, share in expected.items():
        name = {"rate": "share"}.get(g, g)          # deposited name of the rate group
        assert float(q["refit_spatial_filter", f"shap_{name}_pct"]) == pytest.approx(share, abs=0.051)


def _fwl_mem_conditional_shares(st06, adm0, shp):
    """Shapley shares of the R2 gain over the MEMs, computed independently by
    Frisch-Waugh-Lovell: partial the intercept + MEMs out of y and of every
    driver column, then split the R2 of the residualised regression."""
    d = st06.load_countries(adm0, shp)
    Xc, inc_cols, kg_cols = st06.design_rate(d)
    y = d["u_norm"].to_numpy(dtype=float)
    resid = np.asarray(sm.OLS(y, Xc).fit().resid, dtype=float)
    E = st06.moran_eigenvectors(st06.knn_W(d[["cx", "cy"]].to_numpy(), st06.K_NN), resid)
    B = np.column_stack([np.ones(len(y)), E])
    H = B @ np.linalg.pinv(B)
    y_r = y - H @ y
    Xr = {c: Xc[c].to_numpy() - H @ Xc[c].to_numpy() for c in Xc.columns if c != "const"}
    groups = {"rate": ["rate_z"], "income": inc_cols, "climate": kg_cols}

    def v(players):
        cols = [c for p in players for c in groups[p]]
        if not cols:
            return 0.0
        Z = np.column_stack([Xr[c] for c in cols])
        fit = Z @ np.linalg.lstsq(Z, y_r, rcond=None)[0]
        return 1 - ((y_r - fit) ** 2).sum() / (y_r ** 2).sum()

    names = list(groups)
    phi = {}
    for p in names:
        others = [q for q in names if q != p]
        phi[p] = sum(
            (math.factorial(k) * math.factorial(len(names) - k - 1) / math.factorial(len(names)))
            * (v(list(S) + [p]) - v(list(S)))
            for k in range(len(others) + 1) for S in itertools.combinations(others, k))
    total = sum(phi.values())
    return {p: 100 * val / total for p, val in phi.items()}


# ── Release wiring ───────────────────────────────────────────────────────────
class TestReleaseWiring:

    def test_moran_producer_is_registered_before_the_st22_producer(self):
        # The ST22 script reads the residual Moran's I this producer writes, so
        # the producer runs before it and after the country table is built.
        from urban_land_projections import pipeline_config as cfg
        assert ST06_REL_PATH in cfg.STEP_EXPECTED_OUTPUTS
        assert (REPO / ST06_REL_PATH).is_file()
        order = _run_order()
        st22 = [s for s in order if s.endswith("13_st22_effective_n_wilson.py")]
        assert len(st22) == 1
        assert (order.index("06_country_table/01_country_table.py")
                < order.index(ST06_REL_PATH) < order.index(st22[0]))

    def test_main_writes_the_rows_to_out(self, st06, world, st6_rows, tmp_path, monkeypatch):
        adm0, shp = world
        out = tmp_path / "out" / "table_st06_driver_diagnostics.csv"
        monkeypatch.setattr(st06, "ADM0", adm0)
        monkeypatch.setattr(st06, "SHP", shp)
        monkeypatch.setattr(st06, "OUT", out)
        st06.main()
        written = pd.read_csv(out, dtype=str)
        assert list(written.columns) == ["block", "quantity", "value"]
        assert written["quantity"].tolist() == st6_rows["quantity"].tolist()
        assert written["value"].tolist() == st6_rows["value"].astype(str).tolist()

    def test_producer_writes_next_to_the_master_under_out_root(self, st06):
        from urban_land_projections import pipeline_config as cfg
        assert st06.OUT == Path(cfg.OUT_ROOT) / "08_tables" / "table_st06_driver_diagnostics.csv"
        assert st06.ADM0 == Path(cfg.OUT_ROOT) / "06_country_table" / "country_table.csv"
        assert st06.SHP == cfg.aux_path("03_Boundary_data", "01_WorldBank",
                                        "World Bank Official Boundaries - Admin 0",
                                        "WB_GAD_ADM0.shp")

    def test_run_all_runs_it_before_the_st22_producer(self):
        assert ST06.parent == REPO / "08_tables"
        order = _run_order()
        assert order.index(ST06_REL_PATH) < order.index("08_tables/13_st22_effective_n_wilson.py")

    def test_ed05_is_a_regular_step(self):
        # A failing ED 5 fails the figures stage.
        assert "SOFT_FAIL" not in (REPO / "run_all.sh").read_text()
        assert "07_figures/ed05_bias_drivers.py" in _run_order()


def _run_order():
    """The step scripts run_all.sh runs for every stage, in run order."""
    import subprocess
    res = subprocess.run(["bash", str(REPO / "run_all.sh"), "--list", "--full"], cwd=REPO,
                         capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    return res.stdout.split()
