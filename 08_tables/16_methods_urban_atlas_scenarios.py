"""
16_methods_urban_atlas_scenarios.py
=============================
Urban Atlas (UA) definition checks: how much of the regional offset between
Urban Atlas 2018 and the satellite median (ED 6, Europe) comes from which UA
classes count as urban land.

Supplementary Methods S8: "UA definition checks use a systematic sample of 39 of
the 764 Functional Urban Areas mapped in 2018. We recalculate the offset after
excluding roads, railways, ports and airports, and after weighting urban-fabric
classes by documented sealing degree." In that sample (Supplementary Note 3),
transport classes (12210 fast transit roads, 12220 other roads, 12230 railways,
12300 port areas, 12400 airports) comprise about 21 % of urban land, 16.4 % of it roads (12210 +
12220), and discontinuous fabric (11210-11240) about 45 %. Excluding transport
reduces the offset to 1.5 percentage points and weighting fabric by sealing
degree reduces it to 0.8.

Method. The UA 2018 mean urban land fraction of Europe (ED 6) covers the 12 UA
urban classes. Scenario s keeps the classes it does not drop, each multiplied
by its weight, so on the pooled sample

    factor_s = sum_c weight_s(c) * area(c) / sum_c area(c)      (c: 12 classes)

and the scenario mean is UA_mean * factor_s. The offset is reported as
UA - satellite median (positive: UA above the satellite median, the sign of the
paper) and, for the sign of the ED 6 bias, as satellite - UA.

  S0  the 12 UA urban classes (as in ED 6)
  S1  drop roads, railways, ports and airports (12210, 12220, 12230, 12300, 12400)
  S2  S1, and drop very-low-density fabric (11240, sealing < 10 %)
  S3  weight fabric by the midpoint of its documented sealing degree
      (11100 0.90, 11210 0.65, 11220 0.40, 11230 0.20, 11240 0.05); other classes 1
  S4  S3 and the S1 drop

Input:  <DATA_ROOT>/14_UrbanAtlas/urban_atlas_class_areas_2018.csv
            city, cls, km2   (11_urban_atlas_class_areas.py; deposited)
        <OUT_ROOT>/07_figures/source_data/ed06_regional_reference.csv
            region, year, source, value_pct, ...   (ED 6; Europe 2018 rows of
            UrbanAtlas and sat_median)
Output: <OUT_ROOT>/08_tables/methods_urban_atlas_scenarios.{csv,md}
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from urban_land_projections.pipeline_config import DATA_ROOT, OUT_ROOT

# ── Inputs ───────────────────────────────────────────────────────────
# 01_download/11_urban_atlas_class_areas writes the class areas under DATA_ROOT
# (deposited: data/inputs/14_UrbanAtlas), ED 6 its source data under OUT_ROOT
# (deposited: data/derived/07_figures/source_data).
SHARES_CSV = Path(DATA_ROOT) / "14_UrbanAtlas" / "urban_atlas_class_areas_2018.csv"
CACHE_CSV = (Path(OUT_ROOT) / "07_figures" / "source_data"
             / "ed06_regional_reference.csv")
REGION, YEAR = "Europe", 2018
UA_SOURCE, SAT_SOURCE = "UrbanAtlas", "sat_median"

OUT_DIR = Path(OUT_ROOT) / "08_tables"
STEM = "methods_urban_atlas_scenarios"
MD_TITLE = ("# Urban Atlas 2018 definition checks: offset to the satellite median "
            "after changing which classes count as urban land")

# ── Urban Atlas classes ──────────────────────────────────────────────
CLASS_LABELS: Dict[int, str] = {
    11100: "continuous fabric (>80% sealed)",
    11210: "discont. dense (50-80%)",
    11220: "discont. medium (30-50%)",
    11230: "discont. low (10-30%)",
    11240: "discont. very low (<10%)",
    11300: "isolated structures",
    12100: "industrial/commercial/public",
    12210: "fast transit roads",
    12220: "other roads",
    12230: "railways",
    12300: "port areas",
    12400: "airports",
}
URBAN_CLASSES = tuple(CLASS_LABELS)
ROAD_CLASSES = (12210, 12220)
TRANSPORT_CLASSES = (12210, 12220, 12230, 12300, 12400)
FABRIC_CLASSES = (11210, 11220, 11230, 11240)          # discontinuous fabric
SEALING_WEIGHTS: Mapping[int, float] = {11100: 0.90, 11210: 0.65, 11220: 0.40,
                                        11230: 0.20, 11240: 0.05}

# (code, description, weights of the weighted classes, dropped classes)
SCENARIOS: Tuple[Tuple[str, str, Mapping[int, float], Tuple[int, ...]], ...] = (
    ("S0", "12 classes (Extended Data Fig. 6)", {}, ()),
    ("S1", "drop roads, rail, port, airport", {}, TRANSPORT_CLASSES),
    ("S2", "S1 + drop very-low-density fabric (<10%)", {}, TRANSPORT_CLASSES + (11240,)),
    ("S3", "fabric weighted by sealing midpoints, others 1.0", SEALING_WEIGHTS, ()),
    ("S4", "S3 + drop roads, rail, port, airport", SEALING_WEIGHTS, TRANSPORT_CLASSES),
)


# ── Loading ──────────────────────────────────────────────────────────
def load_shares(path: Path = SHARES_CSV) -> pd.DataFrame:
    """Class areas of the sample (city, cls, km2); stops on a missing or malformed file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Urban Atlas class areas not found: {path}. They ship with the derived "
            "data (data/inputs/14_UrbanAtlas/); with the raw Urban Atlas archive "
            "run 01_download/11_urban_atlas_class_areas.py.")
    df = pd.read_csv(path)
    missing = {"city", "cls", "km2"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if df.empty:
        raise ValueError(f"{path}: no rows")
    km2 = df["km2"].to_numpy(float)
    if not np.isfinite(km2).all() or (km2 < 0).any():
        raise ValueError(f"{path}: km2 must be finite and non-negative")
    return df.astype({"cls": int})


def europe_means(path: Path = CACHE_CSV) -> Tuple[float, float]:
    """(UA, satellite median) mean urban land fraction of Europe in 2018, in percent."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"ED 6 cache not found: {path}. It ships with the derived data "
            "(data/derived/07_figures/source_data/) and is written by "
            "07_figures/ed06_regional_reference.py.")
    cache = pd.read_csv(path)
    sel = cache[(cache["region"] == REGION) & (cache["year"] == YEAR)]
    values = []
    for source in (UA_SOURCE, SAT_SOURCE):
        rows = sel[sel["source"] == source]
        if len(rows) != 1:
            raise ValueError(f"{path}: expected one {REGION} {YEAR} {source} row, found {len(rows)}")
        values.append(float(rows["value_pct"].iat[0]))
    return values[0], values[1]


# ── Summary and scenarios ────────────────────────────────────────────
def class_area(df: pd.DataFrame) -> pd.Series:
    """Pooled area (km2) of the 12 urban classes, indexed by class code (0 if absent)."""
    pooled = df[df["cls"].isin(URBAN_CLASSES)].groupby("cls")["km2"].sum()
    area = pooled.reindex(list(URBAN_CLASSES), fill_value=0.0)
    if area.sum() <= 0:
        raise ValueError("no urban land area in the sample")
    return area


def summarize(df: pd.DataFrame) -> dict:
    """Sample size, areas and the class-group shares of the 12-class urban land area (%)."""
    area = class_area(df)
    urban = float(area.sum())
    fua = float(df["km2"].sum())
    share = 100.0 * area / urban

    by_city = df.pivot_table(index="city", columns="cls", values="km2", aggfunc="sum", fill_value=0.0)
    city_urban = by_city.reindex(columns=list(URBAN_CLASSES), fill_value=0.0).sum(axis=1)
    city_transport = by_city.reindex(columns=list(TRANSPORT_CLASSES), fill_value=0.0).sum(axis=1)
    city_share = (100.0 * city_transport / city_urban)[city_urban > 0]
    return {
        "n_cities": int(df["city"].nunique()),
        "fua_km2": fua,
        "urban_km2": urban,
        "urban_pct_of_fua": 100.0 * urban / fua,
        "class_share_pct": share,
        "transport_pct": float(share[list(TRANSPORT_CLASSES)].sum()),
        "road_pct": float(share[list(ROAD_CLASSES)].sum()),
        "fabric_pct": float(share[list(FABRIC_CLASSES)].sum()),
        "city_transport_median_pct": float(city_share.median()),
        "city_transport_q25_pct": float(city_share.quantile(0.25)),
        "city_transport_q75_pct": float(city_share.quantile(0.75)),
    }


def scenario_factor(area: pd.Series, weights: Mapping[int, float], dropped: Sequence[int]) -> float:
    """Urban land area kept by a scenario as a fraction of the 12-class urban land area."""
    w = pd.Series(1.0, index=area.index)
    for cls, weight in weights.items():
        w[cls] = weight
    w[list(dropped)] = 0.0
    return float((w * area).sum() / area.sum())


def scenario_table(df: pd.DataFrame, ua_pct: float, sat_pct: float) -> pd.DataFrame:
    """S0-S4: factor, rescaled UA mean, and the offset to the satellite median (pp)."""
    area = class_area(df)
    rows = []
    for code, text, weights, dropped in SCENARIOS:
        factor = scenario_factor(area, weights, dropped)
        scaled = ua_pct * factor
        rows.append({
            "scenario": code,
            "description": text,
            "factor": factor,
            "ua_pct": scaled,
            "satellite_median_pct": sat_pct,
            "offset_ua_minus_satellite_pp": scaled - sat_pct,
            "offset_satellite_minus_ua_pp": sat_pct - scaled,
            "satellite_vs_ua_pct": 100.0 * (sat_pct - scaled) / scaled,
        })
    return pd.DataFrame(rows)


# ── Output ───────────────────────────────────────────────────────────
def render_md(table: pd.DataFrame, ua_pct: float, sat_pct: float, summary: dict) -> str:
    headers = ["Scenario", "Urban Atlas classes counted as urban land", "Factor",
               "UA mean (%)", "Offset, UA − satellite (pp)", "Offset, satellite − UA (pp)"]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in table.itertuples(index=False):
        lines.append(f"| {r.scenario} | {r.description} | {r.factor:.2f} | {r.ua_pct:.2f} "
                     f"| {r.offset_ua_minus_satellite_pp:+.2f} | {r.offset_satellite_minus_ua_pp:+.2f} |")
    note = (f"Sample: {summary['n_cities']} Functional Urban Areas, {summary['fua_km2']:,.0f} km2; "
            f"the 12 urban classes cover {summary['urban_pct_of_fua']:.1f} % of that area. "
            f"Transport classes are {summary['transport_pct']:.1f} % of urban land "
            f"(roads {summary['road_pct']:.1f} %), discontinuous fabric {summary['fabric_pct']:.1f} %. "
            f"Europe 2018 means (ED 6): Urban Atlas {ua_pct:.2f} %, satellite median {sat_pct:.2f} %. "
            "Each scenario rescales the Urban Atlas mean by its factor, the kept share of the "
            "pooled urban land area.")
    return MD_TITLE + "\n\n" + "\n".join(lines) + "\n\n" + note + "\n"


def print_summary(summary: dict, ua_pct: float, sat_pct: float, table: pd.DataFrame) -> None:
    s = summary
    print(f"sample: {s['n_cities']} FUAs, FUA area {s['fua_km2']:,.0f} km2, "
          f"12-class urban land {s['urban_km2']:,.0f} km2 = {s['urban_pct_of_fua']:.1f} % of FUA")
    print("share of 12-class urban land area by class:")
    for cls, pct in s["class_share_pct"].items():
        print(f"  {cls} {CLASS_LABELS[cls]:<30s} {pct:5.1f} %")
    print(f"transport classes ({'+'.join(map(str, TRANSPORT_CLASSES))}): {s['transport_pct']:.1f} %")
    print(f"roads ({'+'.join(map(str, ROAD_CLASSES))}): {s['road_pct']:.2f} %")
    print(f"discontinuous fabric ({FABRIC_CLASSES[0]}-{FABRIC_CLASSES[-1]}): {s['fabric_pct']:.1f} %")
    print(f"transport share per city: median {s['city_transport_median_pct']:.1f} %, "
          f"IQR {s['city_transport_q25_pct']:.1f}-{s['city_transport_q75_pct']:.1f} %")
    print(f"\nEurope 2018 (ED 6): Urban Atlas {ua_pct:.2f} %, satellite median {sat_pct:.2f} %")
    print(f"{'':4s}{'scenario':<52s}{'factor':>7s}{'UA %':>8s}{'UA-sat pp':>11s}{'sat-UA pp':>11s}")
    for r in table.itertuples(index=False):
        print(f"{r.scenario:<4s}{r.description:<52s}{r.factor:7.2f}{r.ua_pct:8.2f}"
              f"{r.offset_ua_minus_satellite_pp:+11.2f}{r.offset_satellite_minus_ua_pp:+11.2f}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Urban Atlas definition-check scenarios S0-S4")
    parser.add_argument("--shares-csv", default=str(SHARES_CSV),
                        help="class areas from 11_urban_atlas_class_areas.py (default: deposited table)")
    parser.add_argument("--cache-csv", default=str(CACHE_CSV), help="ED 6 cache (default: deposited)")
    parser.add_argument("--out-dir", default=str(OUT_DIR), help=f"output folder (default {OUT_DIR})")
    args = parser.parse_args(argv)

    shares = load_shares(Path(args.shares_csv))
    ua_pct, sat_pct = europe_means(Path(args.cache_csv))
    summary = summarize(shares)
    table = scenario_table(shares, ua_pct, sat_pct)
    print_summary(summary, ua_pct, sat_pct, table)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, md_path = out_dir / f"{STEM}.csv", out_dir / f"{STEM}.md"
    table.to_csv(csv_path, index=False)
    md_path.write_text(render_md(table, ua_pct, sat_pct, summary), encoding="utf-8")
    print(f"\nWrote {csv_path}\nWrote {md_path}")


if __name__ == "__main__":
    main()
