"""
Extended Data Fig. 1 — Inter-family disagreement in closest-SSP assignments.

For each country, each of the 7 projection families independently picks the
SSP whose 2050 urban land fraction is closest to the observation-based value.
Each family votes separately, so inter-family disagreement is shown instead of
being averaged into one closest-SSP label.
Each family has one realization per SSP (urban_land_projected.csv keeps one
RCP per SSP for CHEN, HE and HOU: SSP1-2.6, SSP2-4.5, SSP3-7.0, SSP4-3.4,
SSP5-8.5). The map then summarizes:

    (a) Agreement on the modal SSP: k, the number of the 7 families that
        pick it. k <= 1 means no consensus; k = 7 would be unanimous.
    (b) Number of distinct SSPs receiving at least one family vote. A
        country where all voting families pick the same SSP shows 1; a
        country where every SSP is picked by at least one family shows 5.

Observation baseline
--------------------
obs_2050 is the observation-based 2050 urban land fraction from
country_table.csv (01_country_table.py: per-product 2018-2020 anchor and
per-product 2010-2020 Theil-Sen slope, each summarized by the median across
products), the value that defines Fig. 2. It is read, not re-derived, here.

Votes
-----
A family votes for the SSP whose 2050 value is closest to obs_2050. A family
whose closest SSP is tied (most often identical values for all five SSPs,
e.g. all zero) casts no vote, so ties are not handed to SSP1.
n_families_voting gives the number of families that voted. Panel (a) is
coloured by k, the number of the 7 families that pick the modal SSP, in
classes binned on the integer k (k <= 1, 2, 3, 4-5, >= 6).

Inputs
------
    {_OUT}/03_country_series/ADM0/
        urban_land_projected.csv
    {_OUT}/06_country_table/country_table.csv

Outputs
-------
    {_OUT}/07_figures/extended_data/ed01_ssp_disagreement.{jpg,pdf}
                                                2-panel Robinson map
    ed01_ssp_disagreement_by_country.csv
                                                per-country vote summary, in
                                                07_figures/source_data

Urban land fractions are in percent.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from urban_land_projections.figstyle._style import (apply_nature_style, DOUBLE_COL, DPI, save_fig,
                    add_panel_label, bottom_legend, adm0_choropleth)
from urban_land_projections.paths import fig_dir, _OUT, ensure_dir
from urban_land_projections.country_sets import load_paper_countries
from urban_land_projections.pipeline_config import ANCHOR_TO_WB, MODEL_FAMILIES

OUT_CSV_NAME = "ed01_ssp_disagreement_by_country.csv"

NE_TO_WB: dict[str, str] = {
    "ROU": "ROM", "TLS": "TMP", "COD": "DRC",
    "AND": "ADO", "PSE": "WBG", "KOS": "XKX", "PSX": "WBG",
}


# ── Panel (a): agreement on the modal SSP ─────────────────
# 5 classes of k = the number of the 7 families that pick the modal SSP
# (k <= 1, 2, 3, 4-5, >= 6), binned on the integer k.
# Vermillion (no consensus) to bluish green (strong consensus).
N_FAMILIES: int = len(MODEL_FAMILIES)  # 7
SHARE_COLORS: tuple[str, ...] = (
    "#D55E00",  # <=1/7  no consensus
    "#E69F00",  # 2/7
    "#F0E442",  # 3/7    plurality
    "#56B4E9",  # 4-5/7  majority
    "#009E73",  # >=6/7  strong consensus
)
SHARE_LABELS: tuple[str, ...] = (
    "≤1/7 (no consensus)",
    "2/7",
    "3/7 (plurality)",
    "4-5/7 (majority)",
    "≥6/7 (strong)",
)


# ── Panel (b): number of distinct SSPs picked ────────────
UNIQUE_COLORS: dict[int, str] = {
    1: "#009E73",  # consensus
    2: "#56B4E9",
    3: "#F0E442",
    4: "#E69F00",
    5: "#D55E00",  # every SSP picked
}
UNIQUE_LABELS: dict[int, str] = {
    1: "1 SSP (consensus)",
    2: "2 SSPs",
    3: "3 SSPs",
    4: "4 SSPs",
    5: "5 SSPs (all represented)",
}


# ── Observation baseline ─────────────────────────────────
def _load_obs_2050() -> dict[str, float]:
    """Observation-based 2050 urban land fraction (%) per country-table code (AND/COD/...)."""
    master_csv = os.path.join(
        _OUT, "06_country_table", "country_table.csv")
    if not os.path.isfile(master_csv):
        raise FileNotFoundError(
            f"country_table.csv not found at {master_csv}; run "
            f"01_country_table.py first (ED 1 uses its obs_2050).")
    master = pd.read_csv(master_csv, usecols=["wb_a3", "obs_2050"])
    return dict(zip(master["wb_a3"], master["obs_2050"] * 100.0))


def closest_ssp(obs: float, values: dict[int, float]) -> int | None:
    """SSP whose value is closest to obs, or None when the closest is tied.

    A family whose closest SSP is not unique cannot tell the SSPs apart in
    that country (most often its five SSP values are identical), so it casts
    no vote instead of handing the tie to the lowest SSP number.
    """
    diffs = sorted((abs(obs - v), k) for k, v in values.items())
    if len(diffs) > 1 and diffs[0][0] == diffs[1][0]:
        return None
    return diffs[0][1]


# ── Per-country vote computation ─────────────────────────
def compute_family_votes() -> pd.DataFrame:
    """Return the per-country family-vote summary for the paper country set."""
    future_csv = os.path.join(
        _OUT, "03_country_series", "ADM0",
        "urban_land_projected.csv",
    )

    fut = pd.read_csv(
        future_csv, usecols=["product", "wb_a3", "year", "u_mean_area"],
    )
    fut["u_pct"] = fut["u_mean_area"] * 100.0
    fut["ssp"] = fut["product"].str.extract(r"SSP(\d)").astype(float)
    fut = fut.dropna(subset=["ssp"])
    fut["ssp"] = fut["ssp"].astype(int)
    fut["family"] = fut["product"].str.extract(r"^([A-Z]+)_SSP")
    fut_2050 = fut[fut["year"] == 2050].copy()

    # The country table keys AND/COD/ROU/TLS/PSE; the trajectories ADO/DRC/ROM/TMP/WBG.
    obs_2050 = _load_obs_2050()
    countries = sorted(load_paper_countries())
    families = sorted(fut_2050["family"].dropna().unique())

    rows: list[dict] = []
    no_obs: list[str] = []
    no_vote: list[str] = []
    for wb in countries:
        obs50 = obs_2050.get(ANCHOR_TO_WB.get(wb, wb), float("nan"))
        if not np.isfinite(obs50):
            no_obs.append(wb)
            continue

        family_closest: dict[str, int] = {}
        n_with_values = 0
        country_fut = fut_2050[fut_2050["wb_a3"] == wb]
        for fam in families:
            fam_vals: dict[int, float] = {}
            fam_sub = country_fut[country_fut["family"] == fam]
            for k in range(1, 6):
                ssp_sub = fam_sub[fam_sub["ssp"] == k]
                if len(ssp_sub):
                    fam_vals[k] = float(ssp_sub["u_pct"].iloc[0])
            if not fam_vals:
                continue
            n_with_values += 1
            vote = closest_ssp(obs50, fam_vals)
            if vote is not None:
                family_closest[fam] = vote

        if not family_closest:
            no_vote.append(wb)
            continue

        votes = Counter(family_closest.values())
        n_vote = sum(votes.values())
        mode_ssp, mode_n = votes.most_common(1)[0]

        rows.append({
            "wb_a3": wb,
            "obs_2050": obs50,
            "n_families": n_with_values,
            "n_families_voting": n_vote,
            "mode_ssp": int(mode_ssp),
            "mode_votes": int(mode_n),
            "max_share": mode_n / n_vote,
            "n_unique_ssps": len(votes),
            **{f"votes_ssp{k}": votes.get(k, 0) for k in range(1, 6)},
        })

    if no_obs:
        print(f"  [WARN] no obs_2050 in country_table.csv, skipped: {', '.join(no_obs)}")
    if no_vote:
        print(f"  [WARN] no family casts a vote (tied or no 2050 values): "
              f"{', '.join(no_vote)}")
    return pd.DataFrame(rows)


# ── Rendering ────────────────────────────────────────────
def share_class(k: float) -> int | None:
    """Panel (a) class of k agreeing families: <=1, 2, 3, 4-5, >=6 -> 0..4."""
    if k is None or not np.isfinite(k):
        return None
    k = int(k)
    if k <= 1:
        return 0
    if k <= 3:
        return k - 1
    return 3 if k <= 5 else 4


def _share_color(k: float) -> str:
    cls = share_class(k)
    return "#FFFFFF" if cls is None else SHARE_COLORS[cls]


def _unique_color(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "#FFFFFF"
    return UNIQUE_COLORS.get(int(value), "#E8E8E8")


def render(df: pd.DataFrame) -> None:
    apply_nature_style()
    ensure_dir(fig_dir())

    import cartopy.crs as ccrs

    share_map = dict(zip(df["wb_a3"], df["mode_votes"]))
    unique_map = dict(zip(df["wb_a3"], df["n_unique_ssps"]))

    fig = plt.figure(figsize=(DOUBLE_COL, DOUBLE_COL * 0.55))
    ax_a = fig.add_subplot(1, 2, 1, projection=ccrs.Robinson())
    ax_b = fig.add_subplot(1, 2, 2, projection=ccrs.Robinson())

    adm0_choropleth(ax_a, share_map, _share_color, ne_to_wb=NE_TO_WB)
    adm0_choropleth(ax_b, unique_map, _unique_color, ne_to_wb=NE_TO_WB)
    add_panel_label(ax_a, "a", x=-0.02, y=1.05)
    add_panel_label(ax_b, "b", x=-0.02, y=1.05)

    a_handles = [
        Patch(
            facecolor=SHARE_COLORS[i], edgecolor="#666666",
            linewidth=0.3, label=SHARE_LABELS[i],
        )
        for i in range(len(SHARE_COLORS))
    ]
    # One sub-legend below each map, next to its own colour scheme.
    ax_a.legend(handles=a_handles, loc="upper center",
                bbox_to_anchor=(0.5, -0.05),
                fontsize=5, frameon=False, ncol=3, handlelength=1.2,
                columnspacing=1.0, handletextpad=0.4)

    b_handles = [
        Patch(
            facecolor=UNIQUE_COLORS[k], edgecolor="#666666",
            linewidth=0.3, label=UNIQUE_LABELS[k],
        )
        for k in sorted(UNIQUE_COLORS)
    ]
    ax_b.legend(handles=b_handles, loc="upper center",
                bbox_to_anchor=(0.5, -0.05),
                fontsize=5, frameon=False, ncol=3, handlelength=1.2,
                columnspacing=1.0, handletextpad=0.4)

    # Inset: countries per n_unique_ssps bucket, in the empty Pacific west of
    # South America.
    ins = ax_b.inset_axes([0.12, 0.30, 0.17, 0.22])
    ins.set_facecolor("none")
    ins.patch.set_alpha(0.0)
    counts = (df["n_unique_ssps"].value_counts()
              .reindex(sorted(UNIQUE_COLORS), fill_value=0))
    bar_colors = [UNIQUE_COLORS[k] for k in counts.index]
    ins.bar(counts.index.astype(int), counts.values,
            color=bar_colors, edgecolor="white", linewidth=0.3)
    ins.set_xticks(list(counts.index))
    ins.set_xticklabels([str(k) for k in counts.index], fontsize=5.0)
    ins.tick_params(axis="x", labelsize=5.0, width=0.3, pad=1)
    ins.tick_params(axis="y", labelsize=5.0, width=0.3, pad=1)
    ins.set_xlabel("# SSPs picked", fontsize=5, labelpad=1)
    ins.set_ylabel("Countries", fontsize=5, labelpad=1)
    for spine in ("top", "right"):
        ins.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ins.spines[spine].set_linewidth(0.4)

    save_fig(fig, "ed01_ssp_disagreement.pdf", is_ed=True)


def write_outputs(df: pd.DataFrame) -> None:
    """Write the vote table to the figure source-data folder."""
    source_data = os.path.join(_OUT, "07_figures", "source_data")
    for out_dir in (source_data,):
        ensure_dir(out_dir)
        out_csv = os.path.join(out_dir, OUT_CSV_NAME)
        df.to_csv(out_csv, index=False)
        print(f"Saved CSV: {out_csv}")


def main() -> None:
    print("Computing per-family SSP votes…", flush=True)
    df = compute_family_votes()
    print(f"  Countries classified: {len(df)}", flush=True)

    # Headline diagnostics
    n = len(df)
    abstain = df["n_families"] - df["n_families_voting"]
    print(
        "  Family abstentions (closest SSP tied):           "
        f"{int(abstain.sum())} family-country pairs in "
        f"{int((abstain > 0).sum())} countries"
    )
    print(
        "  Median max vote share (of voting families):      "
        f"{df['max_share'].median():.3f}"
    )
    print(
        f"  Unanimous countries (n_unique_ssps=1):            "
        f"{(df['n_unique_ssps'] == 1).sum()}/{n}"
    )
    print(
        f"  Countries with >=4 of {N_FAMILIES} families on one SSP:     "
        f"{(df['mode_votes'] >= 4).sum()}/{n}"
    )
    print(
        f"  Countries with a majority of voting families:     "
        f"{(df['max_share'] > 0.5).sum()}/{n}"
    )
    print(
        f"  Countries with >=4 distinct SSPs picked:          "
        f"{(df['n_unique_ssps'] >= 4).sum()}/{n}"
    )
    print(
        f"  Countries where all 5 SSPs are picked:            "
        f"{(df['n_unique_ssps'] == 5).sum()}/{n}"
    )
    print("  n_unique_ssps distribution:")
    print(
        df["n_unique_ssps"].value_counts().sort_index().to_string()
    )
    classes = df["mode_votes"].map(share_class).value_counts()
    print("  Panel (a) classes: " + ", ".join(
        f"{SHARE_LABELS[i]} {int(classes.get(i, 0))}"
        for i in range(len(SHARE_LABELS))))

    render(df)
    write_outputs(df)


if __name__ == "__main__":
    main()
