"""
Supplementary Table 20 — Leave-training-product-out robustness for the
above-SSP-range headline.

Several SSP projection families were built on satellite products that are
also inside the 6-product observation ensemble. The source product of each
family (from the primary papers) is listed in FAMILY_SOURCE_PRODUCT:
CHEN and ZHANG build on ESA-CCI/C3S land cover (C3S), GAO and HUANG on
GHSL; LI (DMSP/OLS night-light extent), HE (GAIA 30 m impervious surface)
and HOU (MODIS land cover) have no source in the ensemble. This script
tests whether the headline count of countries above the SSP1-5 range is
partly a definitional self-comparison by re-running the Fig. 2
classification with the linked products removed from one side, the
other, or both:

  BASELINE : obs = canonical 6 products; projection = all 7 families
  A (obs)  : obs = 6 minus {C3S, GHSL} -> {GISA, GISD30, GLCFCS,
             WSF_1985_2015}; projection unchanged   [cleaner test]
  B (fct)  : projection = 7 minus {CHEN, ZHANG, GAO, HUANG} -> {HE, HOU,
             LI}; obs unchanged                   [also changes the
             binary/continuous family mix]
  C (joint): A obs-side x B projection-side

Classification spec as in 07_figures/fig02_ssp_range_position.py: canonical
product filter via EXCLUDE_CURRENT, year <= OBS_END_YEAR, main analysis set
(N=177), per-product aggregation (per-product
Theil-Sen slope over OBS_SLOPE_WINDOW_MAIN then cross-product median;
per-product mean over BASELINE_YEARS then cross-product median), obs_2050 =
baseline + slope*31, per-SSP cross-family medians at 2050 (one RCP per
SSP), above if obs_2050 > max(per-SSP medians), below if < min.

Validation gate: the baseline variant must reproduce
pipeline_config.HEADLINE_GATE (above / within / below on N=177 and the Africa
above count) before any leave-out variant is reported.

Outputs (<OUT_ROOT>/08_tables/):
  table_st20_leave_product_out_counts.csv — per-variant counts + overlap with baseline
  table_st20_leave_product_out_flips.csv  — per-country status under each variant + flip flags

OUT_ROOT defaults to the repo-local data/derived/ (pipeline_config.OUT_ROOT);
override with PROJ_OUT_ROOT.

Run:
  PYTHONPATH=src python 08_tables/11_st20_leave_product_out.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import theilslopes

# ── Project package on the path ───────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

from urban_land_projections import pipeline_config as cfg              # noqa: E402
from urban_land_projections.country_sets import load_canonical_countries  # noqa: E402
from urban_land_projections.pipeline_config import (                  # noqa: E402
    BASELINE_YEARS,
    EXCLUDE_CURRENT,
    HEADLINE_GATE,
    MODEL_FAMILIES,
    OBS_END_YEAR,
    OBS_SLOPE_WINDOW_MAIN,
    OBS_YEARS_TO_TARGET,
)

_OUT = str(cfg.OUT_ROOT)                                 # data root (data/derived)

# ── Constants ─────────────────────────────────────────────────────────
SSP_COLS = ["SSP1", "SSP2", "SSP3", "SSP4", "SSP5"]

# Projection family -> observational product it was built on, restricted to
# products in the 6-product ensemble (None = its source is outside the
# ensemble). Sources: Chen, Li &
# Liu 2022 Sci Data; Zhang, Cheng & Wu 2023 Sci Data; Gao & Pesaresi 2021
# Sci Data; Huang et al. 2019 ERL; Li et al. 2021 CEE; He et al. 2023 ESSD.
FAMILY_SOURCE_PRODUCT = {
    "CHEN":  "C3S",    # ESA-CCI land cover 2015 base map
    "ZHANG": "C3S",    # ESA-CCI/C3S land cover 2000 & 2020 baseline
    "GAO":   "GHSL",   # GHS-BUILT R2018A
    "HUANG": "GHSL",   # GHSL urban extent
    "LI":    None,     # DMSP/OLS night-light urban extent
    "HE":    None,     # GAIA 30 m impervious surface (not GISA)
    "HOU":   None,     # MODIS land cover
}
OBS_TRAINING_LINKED = {p for p in FAMILY_SOURCE_PRODUCT.values() if p}
FCT_TRAINING_LINKED = {f for f, p in FAMILY_SOURCE_PRODUCT.items() if p}

# Trajectory wb_a3 (WB-form) -> country_table wb_a3 (ISO-form) bridge,
# identical to fig02's _STRAT_REMAP.
STRAT_REMAP = {"ADO": "AND", "DRC": "COD", "ROM": "ROU",
               "TMP": "TLS", "WBG": "PSE"}

OUT_DIR = os.path.join(str(cfg.OUT_ROOT), "08_tables")

# Expected headline (validation gate; same keys as counts())
EXPECT = HEADLINE_GATE


# ── Core classification (parameterised) ─────────────────
def classify(cur: pd.DataFrame, fut: pd.DataFrame,
             obs_products: set[str] | None = None,
             drop_families: set[str] | None = None) -> pd.DataFrame:
    """One run of the Fig. 2 SSP-range classification.

    Parameters
    ----------
    cur : CURRENT long table, already canonical-6 + year + country filtered.
    fut : FUTURE long table, already country filtered, with `ssp`/`family`.
    obs_products : keep only these obs products (None = all canonical 6).
    drop_families : drop these projection families (None = keep all 7).

    Returns
    -------
    DataFrame indexed-by-row with wb_a3, obs_2050, ssp_min/max, status.
    """
    if obs_products is not None:
        cur = cur[cur["product"].isin(obs_products)].copy()
    if drop_families is not None:
        fut = fut[~fut["family"].isin(drop_families)].copy()

    # Observed slope + anchor -> 2050 (per-product aggregation, verbatim from fig02)
    obs_rows = []
    for wb, grp in cur.groupby("wb_a3"):
        # Slope: per-product Theil-Sen over OBS_SLOPE_WINDOW_MAIN,
        # then median across products
        slopes = []
        for _prod, pg in grp.groupby("product"):
            sw = pg[pg["year"].between(*OBS_SLOPE_WINDOW_MAIN)].sort_values("year")
            if len(sw) < 3:
                continue
            slopes.append(float(theilslopes(
                sw["u_mean_area"].values, sw["year"].values.astype(float))[0]))
        if not slopes:
            continue
        slope_med = float(np.median(slopes))
        # Anchor: per-product mean over BASELINE_YEARS, then median
        anchors = []
        for _prod, pg in grp.groupby("product"):
            bl = pg[pg["year"].isin(BASELINE_YEARS)]["u_mean_area"]
            if len(bl) > 0:
                anchors.append(float(bl.mean()))
        if not anchors:
            continue
        obs_baseline = float(np.median(anchors))
        # 2050 is OBS_YEARS_TO_TARGET (31) years after the 2019-centred anchor
        obs_rows.append({"wb_a3": wb,
                         "obs_2050": float(obs_baseline
                                           + slope_med * OBS_YEARS_TO_TARGET),
                         "obs_baseline": obs_baseline,
                         "slope_obs": slope_med})
    obs_df = pd.DataFrame(obs_rows)

    # SSP projections at 2050: per-SSP cross-family median (urban_land_projected.csv holds
    # one RCP per SSP, so each family contributes one product)
    fct = (fut[fut["year"] == 2050]
           .groupby(["wb_a3", "ssp"])["u_mean_area"]
           .median().reset_index()
           .pivot(index="wb_a3", columns="ssp", values="u_mean_area"))
    merged = obs_df.merge(fct, on="wb_a3", how="inner")

    merged["ssp_min"] = merged[SSP_COLS].min(axis=1)
    merged["ssp_max"] = merged[SSP_COLS].max(axis=1)
    merged["status"] = np.where(
        merged["obs_2050"] > merged["ssp_max"], "above",
        np.where(merged["obs_2050"] < merged["ssp_min"], "below", "within"))
    return merged[["wb_a3", "obs_2050", "obs_baseline", "slope_obs",
                   "ssp_min", "ssp_max", "status"]]


def counts(df: pd.DataFrame) -> dict:
    """Above/within/below counts plus Africa subset counts."""
    c = df["status"].value_counts()
    af = df[df["is_africa"] == True]  # noqa: E712
    return {
        "n": len(df),
        "above": int(c.get("above", 0)),
        "within": int(c.get("within", 0)),
        "below": int(c.get("below", 0)),
        "africa_n": len(af),
        "africa_above": int((af["status"] == "above").sum()),
    }


def main() -> None:
    print("=" * 72)
    print("Leave-training-product-out robustness "
          f"({EXPECT['above']}/{EXPECT['n']} headline)")
    print("=" * 72)

    traj_dir = os.path.join(_OUT, "03_country_series", "ADM0")
    cur = pd.read_csv(os.path.join(
        traj_dir, "urban_land_observed.csv"))
    fut = pd.read_csv(os.path.join(
        traj_dir, "urban_land_projected.csv"))

    # Canonical 6-product obs filter + year clip (mirror fig02)
    cur = cur[(cur["year"] <= OBS_END_YEAR) &
              (~cur["product"].isin(EXCLUDE_CURRENT))].copy()
    canon6 = sorted(cur["product"].unique())
    print(f"  Canonical obs products ({len(canon6)}): {canon6}")
    assert len(canon6) == 6, "expected exactly 6 canonical obs products"
    assert OBS_TRAINING_LINKED <= set(canon6), \
        "training-linked obs products not all present in canonical 6"

    fut["ssp"] = fut["product"].str.extract(r"(SSP[1-5])")[0]
    fut["family"] = fut["product"].str.split("_").str[0]
    fams = sorted(fut["family"].unique())
    print(f"  Projection families ({len(fams)}): {fams}")
    assert set(fams) == set(MODEL_FAMILIES), "family set != MODEL_FAMILIES"
    assert set(FAMILY_SOURCE_PRODUCT) == set(MODEL_FAMILIES), \
        "FAMILY_SOURCE_PRODUCT must map every projection family"

    # Main analysis set (N=177), mirror fig02. Loader option "B" whatever
    # PAPER_SCOPE says: the scope-aware load_paper_countries() returns the
    # full coverage set (196) under PAPER_SCOPE=si.
    main_set = set(load_canonical_countries("B"))
    cur = cur[cur["wb_a3"].isin(main_set)].copy()
    fut = fut[fut["wb_a3"].isin(main_set)].copy()
    print(f"  Main-set universe: {len(main_set)} countries; "
          f"CURRENT={cur['wb_a3'].nunique()}, FUTURE={fut['wb_a3'].nunique()}")

    # Africa flag + names from the country table (ISO-form bridge)
    master = pd.read_csv(os.path.join(
        _OUT, "06_country_table", "country_table.csv"))
    meta = master[["wb_a3", "country_name", "is_africa"]].rename(
        columns={"wb_a3": "_mkey"})

    def attach_meta(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["_mkey"] = out["wb_a3"].map(STRAT_REMAP).fillna(out["wb_a3"])
        out = out.merge(meta, on="_mkey", how="left").drop(columns="_mkey")
        return out

    # ── Variants ──────────────────────────────────────────────────────
    obs_loo = set(canon6) - OBS_TRAINING_LINKED  # {GISA, GISD30, GLCFCS, WSF}
    variants = {
        "baseline": dict(obs_products=None, drop_families=None),
        "A_obs_leaveout": dict(obs_products=obs_loo, drop_families=None),
        "B_fct_leaveout": dict(obs_products=None,
                               drop_families=FCT_TRAINING_LINKED),
        "C_joint": dict(obs_products=obs_loo,
                        drop_families=FCT_TRAINING_LINKED),
    }
    links = [f"{f}->{p}" for f, p in sorted(FAMILY_SOURCE_PRODUCT.items())
             if p is not None]
    print(f"  Source-product links    : {', '.join(links)}")
    print(f"  Variant A obs ensemble  : {sorted(obs_loo)}")
    print(f"  Variant B fct ensemble  : "
          f"{sorted(set(MODEL_FAMILIES) - FCT_TRAINING_LINKED)}")

    results: dict[str, pd.DataFrame] = {}
    for name, kw in variants.items():
        res = attach_meta(classify(cur, fut, **kw))
        results[name] = res
        c = counts(res)
        print(f"  [{name:>15}] n={c['n']:3d}  above={c['above']:3d}  "
              f"within={c['within']:3d}  below={c['below']:3d}  "
              f"Africa {c['africa_above']}/{c['africa_n']}")

    # ── Validation gate ───────────────────────────────────────────────
    base = counts(results["baseline"])
    gate = (f"{EXPECT['above']} above / {EXPECT['within']} within / "
            f"{EXPECT['below']} below (N={EXPECT['n']}); Africa "
            f"{EXPECT['africa_above']}/{EXPECT['africa_n']} above")
    if base != EXPECT:
        print(f"\n[FAIL] VALIDATION GATE: baseline does not reproduce {gate} "
              f"(got {base}). STOP.")
        sys.exit(1)
    print(f"\n[OK] VALIDATION GATE passed: baseline = {gate}.")

    # ── Flip analysis ─────────────────────────────────────────────────
    wide = results["baseline"][["wb_a3", "country_name", "is_africa",
                                "status"]].rename(
        columns={"status": "status_baseline"})
    for name in ["A_obs_leaveout", "B_fct_leaveout", "C_joint"]:
        wide = wide.merge(
            results[name][["wb_a3", "status"]].rename(
                columns={"status": f"status_{name}"}),
            on="wb_a3", how="outer")
    for name in ["A_obs_leaveout", "B_fct_leaveout", "C_joint"]:
        wide[f"flip_{name}"] = (wide["status_baseline"]
                                != wide[f"status_{name}"])
    wide = wide.sort_values("wb_a3").reset_index(drop=True)

    base_above = set(results["baseline"].loc[
        results["baseline"]["status"] == "above", "wb_a3"])

    rows = []
    for name in ["baseline", "A_obs_leaveout", "B_fct_leaveout", "C_joint"]:
        c = counts(results[name])
        var_above = set(results[name].loc[
            results[name]["status"] == "above", "wb_a3"])
        c.update({
            "variant": name,
            "above_overlap_with_baseline": len(var_above & base_above),
            "lost_from_baseline_above": len(base_above - var_above),
            "gained_vs_baseline_above": len(var_above - base_above),
            "n_status_flips": (0 if name == "baseline"
                               else int(wide[f"flip_{name}"].sum())),
        })
        rows.append(c)
    counts_df = pd.DataFrame(rows)[[
        "variant", "n", "above", "within", "below",
        "above_overlap_with_baseline", "lost_from_baseline_above",
        "gained_vs_baseline_above", "n_status_flips",
        "africa_above", "africa_n"]]

    os.makedirs(OUT_DIR, exist_ok=True)
    counts_csv = os.path.join(OUT_DIR, "table_st20_leave_product_out_counts.csv")
    flips_csv = os.path.join(OUT_DIR, "table_st20_leave_product_out_flips.csv")
    counts_df.to_csv(counts_csv, index=False)
    wide.to_csv(flips_csv, index=False)
    print(f"\n  Saved: {counts_csv}")
    print(f"  Saved: {flips_csv}")

    print("\n" + counts_df.to_string(index=False))

    # Flip detail to stdout
    for name in ["A_obs_leaveout", "B_fct_leaveout", "C_joint"]:
        f = wide[wide[f"flip_{name}"]]
        moves = [f"{r.wb_a3}({r.status_baseline}->"
                 f"{getattr(r, f'status_{name}')})"
                 for r in f.itertuples()]
        print(f"\n  Flips {name} (n={len(f)}): {', '.join(moves) or 'none'}")

    print("\nDone.")


if __name__ == "__main__":
    main()
