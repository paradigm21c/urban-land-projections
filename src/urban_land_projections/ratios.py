"""Observed-to-projected ratios of one country group (Supplementary Table 5).

Shared by 08_tables/05_st05_ratios_by_group.py (the table) and
06_country_table/05_main_text_numbers.py ("larger" and "faster" in the text).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def growth_ratio(sub: pd.DataFrame) -> tuple[float, int]:
    """`faster` = 1 / median(GR) over the countries with a defined GR, and their count.

    GR (country_table) = slope_fut / slope_obs, NaN where the observed slope is ~0.
    Zero projected growth gives GR = 0, which is counted; a median GR of 0 gives inf.
    """
    gr = sub["GR"].to_numpy(dtype=float)
    gr = gr[np.isfinite(gr)]
    if gr.size == 0:
        return float("nan"), 0
    median_gr = float(np.median(gr))
    return (float("inf") if median_gr == 0 else 1.0 / median_gr), int(gr.size)


def ratios(sub: pd.DataFrame) -> dict:
    if len(sub) == 0:
        return dict(n=0)
    valid = sub[(sub.fcast_baseline > 0) & (sub.obs_baseline > 0)]
    larger_baseline = (valid.obs_baseline / valid.fcast_baseline).median()
    # Area-weighted aggregate = Σ(obs urban km²) / Σ(projected urban km²) over the group.
    aw = valid.dropna(subset=["land_area_km2"])
    larger_baseline_aw = ((aw.obs_baseline * aw.land_area_km2).sum()
                          / (aw.fcast_baseline * aw.land_area_km2).sum())
    larger_2050 = (sub.obs_2050 / sub.ssp_med.replace(0, np.nan)).median()
    faster, n_faster = growth_ratio(sub)
    return dict(n=len(sub),
                larger_baseline=round(float(larger_baseline), 3),
                larger_baseline_aw=round(float(larger_baseline_aw), 3),
                larger_2050=round(float(larger_2050), 3),
                faster=round(faster, 3),
                n_faster=n_faster)
