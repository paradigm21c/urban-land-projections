"""
Supplementary Table 8 — Relationship between severe under-capture and
SSP-range status in 2050.

Cross-tabulates severe under-capture in Fig 4
(`fig04_capture_class_population`, u_norm_2050 < 0.5) against above-range
status in Fig 2 (`fig02_ssp_range_position`, obs_2050 > max(SSP1..5)).

Method
------
1. Load fig02's SSP-range categories (Beyond / Within / Below)
   by replicating its 2050 obs + per-SSP-projection logic.
2. Load fig04's u_norm_2050 from `adm0_projection_vs_observation.csv` and apply the
   same severity bins (Severe / Moderate / Adequate).
3. Inner-join on wb_a3 (main analysis set, N=177, pinned whatever PAPER_SCOPE
   says); stop unless the join holds HEADLINE_GATE n countries.
4. Cross-tab the two classifications and report:
     * raw counts
     * row / column conditional probabilities
     * the headline statistics each figure reports

Inputs (resolved via urban_land_projections.paths._OUT == str(cfg.OUT_ROOT),
which defaults to <repo>/data/derived after `bash fetch_data.sh`):
  _OUT/03_country_series/ADM0/urban_land_observed.csv
  _OUT/03_country_series/ADM0/urban_land_projected.csv
  _OUT/05_country_comparison/adm0_projection_vs_observation.csv

Outputs under _OUT/08_tables/ (read by the Supplementary Data builder):
  table_st08_severity_vs_ssp_range.csv   counts with row/column totals
  table_st08_severity_vs_ssp_range.md    rendered as Supplementary Table 8
  table_st08_severity_vs_ssp_range_countries.csv         per-country labels
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from urban_land_projections.paths import _OUT
from urban_land_projections.country_sets import load_canonical_countries
from urban_land_projections.pipeline_config import (HEADLINE_GATE, OBS_END_YEAR, EXCLUDE_CURRENT,
                                      OBS_YEARS_TO_TARGET, FCAST_YEARS_TO_TARGET)


# ── Severity bins identical to fig04_capture_class_population ─────────────────
SEV_BINS = [0.0, 0.5, 0.8, 999]
SEV_KEYS = ["severe", "moderate", "adequate"]

# ── Display layer: title and row/column wording of the printed
# Supplementary Table 8 (rendered .md only; the CSV keeps the internal keys).
DOCX_TITLE = ("# Supplementary Table 8. Relationship between severe "
              "under-capture and SSP-range status in 2050")
# Row index header (printed column 1) and per-row display labels.
DOCX_ROW_INDEX = "Projection-capture class in 2050"
DOCX_ROW_LABELS = {
    "Severe": "Severe under-capture",
    "Moderate": "Moderate under-capture",
    "Adequate": "Adequate capture",
}
DOCX_ROW_TOTAL = "Column total"
# Column headers: internal SSP-range key → display wording (printed columns 2-4),
# the figure keys' "Above / Within / Below the SSP range".
DOCX_COL_LABELS = {
    "Beyond": "Above the SSP range",
    "Within": "Within the SSP range",
    "Below": "Below the SSP range",
}
DOCX_COL_TOTAL = "Row total"


def render_crosstab_md(ct: pd.DataFrame) -> str:
    """Render ``ct`` as the Supplementary Table 8 Markdown table.

    Display-only: relabels the severity rows and SSP-range columns to the
    printed wording and appends the "Row total" column and "Column total" row.
    """
    # Severity rows / SSP-range columns in printed order (intersect with ct).
    row_keys = [k for k in ["Severe", "Moderate", "Adequate"] if k in ct.index]
    col_keys = [k for k in ["Beyond", "Within", "Below"] if k in ct.columns]

    headers = ([DOCX_ROW_INDEX]
               + [DOCX_COL_LABELS[c] for c in col_keys]
               + [DOCX_COL_TOTAL])
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")

    col_totals = [0] * len(col_keys)
    for rk in row_keys:
        vals = [int(ct.loc[rk, ck]) for ck in col_keys]
        col_totals = [a + b for a, b in zip(col_totals, vals)]
        cells = ([DOCX_ROW_LABELS[rk]]
                 + [str(v) for v in vals]
                 + [str(sum(vals))])
        lines.append("| " + " | ".join(cells) + " |")

    total_row = ([DOCX_ROW_TOTAL]
                 + [str(v) for v in col_totals]
                 + [str(sum(col_totals))])
    lines.append("| " + " | ".join(total_row) + " |")
    return "\n".join(lines)


def crosstab_table(ct: pd.DataFrame) -> pd.DataFrame:
    """Supplementary Table 8 counts with row and column totals.

    One row per 2050 capture class (severe / moderate / adequate) plus a
    ``column_total`` row; columns above / within / below the SSP range and
    ``row_total``.
    """
    counts = (ct.reindex(index=["Severe", "Moderate", "Adequate"],
                         columns=["Beyond", "Within", "Below"], fill_value=0)
              .astype(int)
              .rename(index=str.lower,
                      columns={"Beyond": "above", "Within": "within",
                               "Below": "below"}))
    table = pd.concat([counts, counts.sum().to_frame("column_total").T])
    table = table.assign(row_total=table.sum(axis=1))
    return table.rename_axis("capture_class_2050").reset_index()


def envelope_categories(canonical):
    """Replicate the fig02 2050 SSP-range classification."""
    traj_dir = os.path.join(_OUT, "03_country_series", "ADM0")
    cur = pd.read_csv(os.path.join(
        traj_dir, "urban_land_observed.csv"))
    cur = cur[(cur["year"] <= OBS_END_YEAR) &
              (~cur["product"].isin(EXCLUDE_CURRENT))].copy()
    fut = pd.read_csv(os.path.join(
        traj_dir, "urban_land_projected.csv"))
    fut["ssp"] = fut["product"].str.extract(r"(SSP[1-5])")[0]

    cur = cur[cur["wb_a3"].isin(canonical)].copy()
    fut = fut[fut["wb_a3"].isin(canonical)].copy()

    # Per-product spec (as in 01_country_table, fig02 and Methods):
    # per-product Theil-Sen slope over OBS_SLOPE_WINDOW_MAIN and per-product
    # mean over BASELINE_YEARS, each collapsed by the cross-product median;
    # obs_2050 = baseline + slope * OBS_YEARS_TO_TARGET (31: the 2018-2020
    # baseline is centred on 2019).
    from urban_land_projections.pipeline_config import (BASELINE_YEARS as _BL,
                                          OBS_SLOPE_WINDOW_MAIN as _OBS_W)
    rows = []
    for wb, grp in cur.groupby("wb_a3"):
        slopes, anchors = [], []
        for _, pg in grp.groupby("product"):
            sw = pg[pg["year"].between(*_OBS_W)].sort_values("year")
            if len(sw) >= 3:
                slopes.append(float(theilslopes(
                    sw["u_mean_area"].values,
                    sw["year"].values.astype(float))[0]))
            bl = pg[pg["year"].isin(_BL)]["u_mean_area"]
            if len(bl) > 0:
                anchors.append(float(bl.mean()))
        if not slopes or not anchors:
            continue
        rows.append({"wb_a3": wb,
                     "obs_2050": float(np.median(anchors)
                                       + np.median(slopes) * OBS_YEARS_TO_TARGET)})
    obs_df = pd.DataFrame(rows)

    # Per-SSP 2050 median across the seven families (urban_land_projected.csv holds one
    # RCP per SSP, pipeline_config.SCENARIO_RCP).
    fct = (fut[fut.year == 2050]
           .groupby(["wb_a3", "ssp"])["u_mean_area"].median()
           .reset_index()
           .pivot(index="wb_a3", columns="ssp", values="u_mean_area"))
    ssp_cols = ["SSP1", "SSP2", "SSP3", "SSP4", "SSP5"]
    m = obs_df.merge(fct, on="wb_a3", how="inner")
    m["ssp_min"] = m[ssp_cols].min(axis=1)
    m["ssp_max"] = m[ssp_cols].max(axis=1)
    m["ssp_range_status"] = np.where(
        m["obs_2050"] > m["ssp_max"], "Beyond",
        np.where(m["obs_2050"] < m["ssp_min"], "Below", "Within"),
    )
    return m[["wb_a3", "ssp_range_status", "obs_2050",
             "ssp_min", "ssp_max"]]


def severity_categories(canonical):
    """Replicate the fig04 2050 severity classification."""
    aux = os.path.join(_OUT, "05_country_comparison", "adm0_projection_vs_observation.csv")
    df = pd.read_csv(aux)
    df = df[df["wb_a3"].isin(canonical)].copy()
    # Observed side from the 2018-2020 baseline (centred on 2019): 31 years;
    # projection side from its 2020 value: 30 years.
    df["obs_2050"] = (df["obs_baseline"]
                      + df["slope_obs"] * OBS_YEARS_TO_TARGET).clip(lower=0)
    df["fct_2050"] = (df["fcast_baseline"]
                      + df["slope_fut"] * FCAST_YEARS_TO_TARGET).clip(lower=0)
    df["u_norm_2050"] = np.where(
        df["obs_2050"] > 0, df["fct_2050"] / df["obs_2050"], np.nan)
    df["severity"] = pd.cut(
        df["u_norm_2050"], bins=SEV_BINS, labels=SEV_KEYS,
        right=False, include_lowest=True,
    )
    df["severity"] = df["severity"].astype(str).str.title()
    return df[["wb_a3", "severity", "u_norm_2050",
              "obs_baseline", "fcast_baseline"]]


def main():
    # Loader option "B" (main analysis set, N = 177) whatever PAPER_SCOPE
    # says: the scope-aware load_paper_countries() returns the full coverage
    # set (196) under PAPER_SCOPE=si (fig04_capture_class_population._main_set_anchor
    # pins "B" the same way).
    canonical = set(load_canonical_countries("B"))
    env = envelope_categories(canonical)
    sev = severity_categories(canonical)

    print(f"  SSP-range rows (main set): {len(env)}")
    print(f"  severity rows (main set): {len(sev)}")

    merged = env.merge(sev, on="wb_a3", how="inner")
    print(f"  merged (intersection):   {len(merged)}")
    if len(merged) != HEADLINE_GATE["n"]:
        raise SystemExit(
            f"ST8: {len(merged)} countries carry both classifications, but "
            f"HEADLINE_GATE n = {HEADLINE_GATE['n']}; nothing written (check the "
            "wb_a3 join keys and the trajectory / anchor-test inputs)")

    # ── Cross-tab counts ────────────────────────────────────────
    sev_order = ["Severe", "Moderate", "Adequate"]
    env_order = ["Beyond", "Within", "Below"]
    ct = pd.crosstab(merged["severity"], merged["ssp_range_status"]).reindex(
        index=sev_order, columns=env_order, fill_value=0)
    print("\n  Counts (severity × SSP-range status):")
    print(ct.to_string())

    # ── Conditional probabilities ───────────────────────────────
    print("\n  P(SSP-range status | severity):")
    p_env_given_sev = ct.div(ct.sum(axis=1), axis=0).fillna(0)
    print((p_env_given_sev * 100).round(1).to_string())

    print("\n  P(severity | SSP-range status):")
    p_sev_given_env = ct.div(ct.sum(axis=0), axis=1).fillna(0)
    print((p_sev_given_env * 100).round(1).to_string())

    # ── Headline alignment ──────────────────────────────────────
    n_severe = int((merged["severity"] == "Severe").sum())
    n_beyond = int((merged["ssp_range_status"] == "Beyond").sum())
    n_severe_and_beyond = int(((merged["severity"] == "Severe") &
                                (merged["ssp_range_status"] == "Beyond")).sum())
    print("\n  ── Headline alignment ─────────────────────────────")
    print(f"  Severe (Fig 4 metric):         {n_severe}")
    print(f"  Above the SSP range (Fig 2):   {n_beyond}")
    print(f"  Severe ∩ Beyond:               {n_severe_and_beyond}")
    if n_severe > 0:
        f_sub = 100 * n_severe_and_beyond / n_severe
        print(f"  P(Beyond | Severe):            {f_sub:.1f}%")
        print(f"    {f_sub:.0f}% of {n_severe} severe-2050 countries are also "
              "above the SSP range")
    if n_beyond > 0:
        f_super = 100 * n_severe_and_beyond / n_beyond
        print(f"  P(Severe | Beyond):            {f_super:.1f}%")
        print(f"    {f_super:.0f}% of {n_beyond} above-range countries are "
              "severe (u_norm_2050 < 0.5)")

    # ── Misclassification examples ──────────────────────────────
    sev_not_beyond = merged[(merged["severity"] == "Severe") &
                             (merged["ssp_range_status"] != "Beyond")]
    if len(sev_not_beyond) > 0:
        print(f"\n  Severe but not above-range countries ({len(sev_not_beyond)}):")
        print("  " + ", ".join(sev_not_beyond["wb_a3"].tolist()))

    not_severe_but_beyond = merged[(merged["severity"] != "Severe") &
                                    (merged["ssp_range_status"] == "Beyond")]
    if len(not_severe_but_beyond) > 0:
        n_show = min(15, len(not_severe_but_beyond))
        print(f"\n  Above-range but not severe countries "
              f"({len(not_severe_but_beyond)}; showing up to 15):")
        print("  " + ", ".join(
            not_severe_but_beyond["wb_a3"].head(n_show).tolist()))

    # ── Supplementary Table 8 (csv + md) next to the other table producers' outputs
    si_dir = os.path.join(_OUT, "08_tables")
    os.makedirs(si_dir, exist_ok=True)
    st8_csv = os.path.join(si_dir, "table_st08_severity_vs_ssp_range.csv")
    crosstab_table(ct).to_csv(st8_csv, index=False)
    st8_country = os.path.join(
        si_dir, "table_st08_severity_vs_ssp_range_countries.csv")
    merged.to_csv(st8_country, index=False)
    # The rendered table is the printed Supplementary Table 8: caption title and
    # row/column wording in the header; values come from ``ct``.
    md_path = os.path.join(si_dir, "table_st08_severity_vs_ssp_range.md")
    with open(md_path, "w") as fh:
        fh.write(DOCX_TITLE + "\n\n" + render_crosstab_md(ct) + "\n")
    print(f"  Wrote ST8 table:           {st8_csv}")
    print(f"  Wrote ST8 country labels:  {st8_country}")
    print(f"  Wrote ST8 markdown:        {md_path}")

    return ct, merged


if __name__ == "__main__":
    main()
