"""Supplementary Table 1 full-spread panel — fully symmetric full-spread variant
of the SSP-range exceedance test (Supplementary Note 1).

The headline range test compares median with median. The full-spread
alternative widens both sides: the entire five-product observation envelope
(WSF has no 2018-2020 baseline) against the entire (family x SSP) projection
envelope. A country is strictly above only if its lowest product trajectory
exceeds the highest projection member.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from urban_land_projections import pipeline_config as cfg

# Repo-local data/derived/ by default; override with PROJ_OUT_ROOT.
RUN = str(cfg.OUT_ROOT)

OBS_END_YEAR = 2021
T = os.path.join(RUN, "03_country_series", "ADM0")
OUT_DIR = os.path.join(RUN, "08_tables")


def product_obs_2050(cur: pd.DataFrame) -> pd.DataFrame:
    """Per-(country, product) observation-based 2050 urban land fraction (un-collapsed obs side).

    2018-2020 mean + 2010-2020 Theil-Sen slope x OBS_YEARS_TO_TARGET (31:
    the 2018-2020 anchor is centred on 2019), floored at 0.
    """
    rows = []
    for (c, p), g in cur.groupby(["wb_a3", "product"]):
        base = g.loc[g["year"].between(2018, 2020), "u_mean_area"]
        sl = g[g["year"].between(2010, 2020)]
        if len(base) < 1 or sl["year"].nunique() < 3:
            continue                     # product cannot support the recipe
        slope = theilslopes(sl["u_mean_area"].values, sl["year"].values)[0]
        rows.append({"wb_a3": c, "product": p,
                     "obs50": max(base.mean() + slope * cfg.OBS_YEARS_TO_TARGET,
                                  0.0)})
    return pd.DataFrame(rows)


def main() -> None:
    m = pd.read_csv(os.path.join(RUN, "06_country_table", "country_table.csv"))
    main_set = set(m.loc[m["in_main_set"].astype(str) == "True", "wb_a3"])

    # ── per-product observation-based 2050 (un-collapsed obs side) ────────────
    cur = pd.read_csv(os.path.join(T, "urban_land_observed.csv"))
    cur["wb_a3"] = cfg.remap_wb_a3(cur["wb_a3"])
    cur = cur[(cur["year"] <= OBS_END_YEAR)
              & (~cur["product"].isin(cfg.EXCLUDE_CURRENT))
              & (cur["wb_a3"].isin(main_set))]
    op = product_obs_2050(cur)
    obs_env = op.groupby("wb_a3")["obs50"].agg(obs_min="min", obs_max="max",
                                               n_prod="count")

    # ── per-(family x SSP) projected 2050 (un-collapsed projection side) ─
    fut = pd.read_csv(os.path.join(T, "urban_land_projected.csv"))
    fut["wb_a3"] = cfg.remap_wb_a3(fut["wb_a3"])
    fut = fut[(fut["year"] == 2050) & (fut["wb_a3"].isin(main_set))]
    fut["family"] = fut["product"].str.split("_").str[0]
    fut["ssp"] = fut["product"].str.extract(r"(SSP[1-5])")
    fct_env = (fut.groupby("wb_a3")["u_mean_area"]
               .agg(fct_min="min", fct_max="max", n_member="count"))

    d = obs_env.join(fct_env, how="inner")
    print(f"N countries with both envelopes: {len(d)} "
          f"(median obs products {d['n_prod'].median():.0f}, "
          f"median projection members {d['n_member'].median():.0f})")

    d["strict_above"] = d["obs_min"] > d["fct_max"]
    d["strict_below"] = d["obs_max"] < d["fct_min"]
    d["overlap"] = ~(d["strict_above"] | d["strict_below"])
    n = len(d)
    a, b, o = int(d["strict_above"].sum()), int(d["strict_below"].sum()), int(d["overlap"].sum())
    print(f"Strict symmetric full-spread: above {a} ({100*a/n:.1f}%) | "
          f"overlap {o} | below {b}")

    # of the median-test above countries, how many stay strictly above?
    med_above = set(m.loc[(m["in_main_set"].astype(str) == "True"), "wb_a3"])
    flips = pd.read_csv(os.path.join(OUT_DIR, "table_st20_leave_product_out_flips.csv"))[["wb_a3", "status_baseline"]]
    flips["wb_a3"] = cfg.remap_wb_a3(flips["wb_a3"])  # 11_st20 writes WB codes (DRC/ROM/TMP); d is ISO-remapped
    d = d.join(flips.set_index("wb_a3"), how="left")
    in_above = d[d["status_baseline"] == "above"]
    print(f"of the {len(in_above)} median-above: strictly above under full "
          f"spread = {int(in_above['strict_above'].sum())}")

    # asymmetric variant: observation median above the projection maximum
    om = op.groupby("wb_a3")["obs50"].median().rename("obs_med")
    d = d.join(om)
    d["med_above_fullmax"] = d["obs_med"] > d["fct_max"]
    print(f"obs-median above the full projection maximum (asymmetric "
          f"variant): {int(d['med_above_fullmax'].sum())}")

    d.reset_index().to_csv(os.path.join(OUT_DIR, "table_st01_full_spread.csv"), index=False)
    print(f"[wrote] {os.path.join(OUT_DIR, 'table_st01_full_spread.csv')}")


if __name__ == "__main__":
    main()
