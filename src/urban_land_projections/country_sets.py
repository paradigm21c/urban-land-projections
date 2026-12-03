"""
Country set definitions for figure generation and sensitivity analysis.

Defines 4 country sets, by option letter:

  A: Full coverage set (N=196; column in_full_coverage_set; sensitivity checks)
     Countries with (i) a valid WB_A3 code, (ii) an observed 2018-2020 satellite
     baseline above 0.01%, and (iii) a projected 2020 urban land fraction above zero
     at ADM0. This is the observation–projection coverage pool of Supplementary
     Methods S2 (196 countries).

  B: Main analysis set (N=177; column in_main_set)
     Option A intersected with WB_STATUS == "Member State". Excludes
     territories and special administrative regions (Hong Kong SAR, Puerto Rico,
     etc.) and World Bank non-member states (Vatican, DPRK, Monaco, Liechtenstein,
     Cuba). Loaded by
     load_paper_countries().

  C: World Bank income classification set (N=191)
     Countries present in the WB income/urban classification CSV (216 total)
     intersected with the baseline and projection filter of option A.

  D: UN-member approximation (N=181)
     WB Member State + WB Non Member State minus Vatican (observer only),
     intersected with A. The closest proxy to the list of UN member states
     that this pipeline can compute from its own boundary data.

Usage
-----
    from urban_land_projections.country_sets import load_canonical_countries, filter_to_canonical

    # Default option "A" (full coverage set); the main analysis uses "B"
    # (main analysis set) via load_paper_countries()
    countries = load_canonical_countries()                # set of wb_a3 codes
    df = filter_to_canonical(df)                          # filter a DataFrame

    main_set = load_canonical_countries("B")              # main analysis set
    income   = load_canonical_countries("C")              # World Bank income classification set
    un_like  = load_canonical_countries("D")              # UN-member approximation

    # Read the tables of another output root
    countries = load_canonical_countries("A", out_dir=run_out)

All sets are computed lazily; pass `out_dir` to target a specific run.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from urban_land_projections.pipeline_config import DATA_ROOT, GROUPING_DIR, OUT_ROOT

# ── Source paths ─────────────────────────────────────────────────────
_WB_SHP = (DATA_ROOT / "03_Boundary_data" / "01_WorldBank" /
           "World Bank Official Boundaries - Admin 0" / "WB_GAD_ADM0.shp")
_WB_INCOME_CSV = GROUPING_DIR / "income_urbanization_groups_2024.csv"


# ── Primitive loaders ────────────────────────────────────────────────

def _read_projection_vs_observation(out_dir: Optional[Path] = None) -> pd.DataFrame:
    """Read the 05_country_comparison projection_vs_observation CSV from the given out_dir.

    Defaults to OUT_ROOT; pass out_dir to read another output root.
    """
    base = Path(out_dir) if out_dir else OUT_ROOT
    path = base / "05_country_comparison" / "adm0_projection_vs_observation.csv"
    return pd.read_csv(path)


def _read_wb_status() -> pd.DataFrame:
    """Read WB_A3 + WB_STATUS from the WB ADM0 shapefile.

    Uses pyogrio (fast layer reader) so we avoid loading geometries just
    to filter on status. Returns a plain DataFrame with wb_a3 + wb_status.

    Applies ISO_A3 fallback for rows where WB_A3 is null (known issue:
    Haiti and Iraq have WB_A3=None in the WB ADM0 shapefile).
    """
    try:
        import pyogrio
        df = pyogrio.read_dataframe(str(_WB_SHP), read_geometry=False)
    except ImportError:
        import geopandas as gpd
        df = gpd.read_file(str(_WB_SHP)).drop(columns="geometry", errors="ignore")
    # Fill null WB_A3 with ISO_A3 (same patch as 02_urban_land_by_country trajectory loading)
    if "ISO_A3" in df.columns:
        df["WB_A3"] = df["WB_A3"].fillna(df["ISO_A3"])
    keep = df[["WB_A3", "WB_STATUS"]].dropna(subset=["WB_A3"]).copy()
    keep.columns = ["wb_a3", "wb_status"]
    return keep


def _read_income_codes() -> set[str]:
    """Return set of CountryCode values from the WB income/urban CSV."""
    df = pd.read_csv(_WB_INCOME_CSV)
    return set(df["CountryCode"].dropna().astype(str).unique())


# ── Set builders ─────────────────────────────────────────────────────

def _set_A(out_dir: Optional[Path] = None) -> set[str]:
    """A: full coverage set — countries of the ADM0 comparison table with fcast_baseline > 0."""
    df = _read_projection_vs_observation(out_dir)
    sel = df[df["fcast_baseline"] > 0]["wb_a3"].dropna().unique()
    return set(sel)


def _set_B(out_dir: Optional[Path] = None) -> set[str]:
    """B: main analysis set — A ∩ WB Member States (sovereign, WB-participating)."""
    status = _read_wb_status()
    member = set(status[status["wb_status"] == "Member State"]["wb_a3"].unique())
    return _set_A(out_dir) & member


def _set_C(out_dir: Optional[Path] = None) -> set[str]:
    """C: World Bank income classification set — WB income/urban CSV codes ∩ the ADM0
    comparison table countries with fcast_baseline > 0.

    Applies ANCHOR_TO_WB remap before joining with income CSV codes,
    since the income CSV uses ISO-standard codes (AND, COD, ROU, TLS,
    PSE) while trajectory files use WB alternate codes (ADO, DRC, ROM,
    TMP, WBG).
    """
    from urban_land_projections.pipeline_config import ANCHOR_TO_WB
    income = _read_income_codes()
    anchor = _read_projection_vs_observation(out_dir)
    fcast_ok = set(anchor[anchor["fcast_baseline"] > 0]["wb_a3"]
                         .dropna().unique())
    fcast_remapped = {ANCHOR_TO_WB.get(c, c) for c in fcast_ok}
    matched = income & fcast_remapped
    inv_remap = {v: k for k, v in ANCHOR_TO_WB.items()}
    return {inv_remap.get(c, c) for c in matched}


def _set_D(out_dir: Optional[Path] = None) -> set[str]:
    """D: UN-member approximation ∩ A.

    WB "Member State" ∪ "Non Member State" minus Vatican City (which is
    an observer, not a UN member). Closest approximation to UN member
    states using only WB metadata columns.
    """
    status = _read_wb_status()
    mask = status["wb_status"].isin(["Member State", "Non Member State"])
    un_like = set(status[mask]["wb_a3"].unique()) - {"VAT"}
    return _set_A(out_dir) & un_like


_BUILDERS = {
    "A": _set_A,
    "B": _set_B,
    "C": _set_C,
    "D": _set_D,
}


# ── Public API ────────────────────────────────────────────────────────

def load_canonical_countries(
    option: str = "A",
    out_dir: Optional[Path] = None,
) -> set[str]:
    """Return the set of WB_A3 country codes for the requested country set.

    Parameters
    ----------
    option : {"A", "B", "C", "D"}, default "A"
        Which country set to return. See module docstring for
        definitions. The main analysis uses "B" (load_paper_countries()).
    out_dir : Path or str, optional
        Read the tables under this output root instead of OUT_ROOT.

    Returns
    -------
    set of str
        WB_A3 country codes that belong to the requested set.
    """
    opt = option.upper()
    if opt not in _BUILDERS:
        raise ValueError(
            f"Unknown option: {option!r}. Use one of {list(_BUILDERS)}.")
    return _BUILDERS[opt](out_dir)


def filter_to_canonical(
    df: pd.DataFrame,
    option: str = "A",
    out_dir: Optional[Path] = None,
    wb_a3_col: str = "wb_a3",
) -> pd.DataFrame:
    """Filter a DataFrame to only rows whose `wb_a3_col` is in the requested country set.

    Returns a copy so chained mutations don't modify the caller's frame.
    """
    canonical = load_canonical_countries(option, out_dir)
    return df[df[wb_a3_col].isin(canonical)].copy()


def paper_option() -> str:
    """Return the country-set option for the current paper scope.

    Reads PAPER_SCOPE (default "main"): "main" → "B" (main analysis set, N=177);
    any other scope ("ed", "si") → "A" (full coverage set, N=196).
    """
    scope = os.environ.get("PAPER_SCOPE", "main")
    return "B" if scope == "main" else "A"


def load_paper_countries(out_dir: Optional[Path] = None) -> set[str]:
    """Scope-aware wrapper: returns B (main analysis set, N=177) for main-text
    figures, A (full coverage set, N=196) for ED."""
    return load_canonical_countries(paper_option(), out_dir)


def filter_to_paper(
    df: pd.DataFrame,
    out_dir: Optional[Path] = None,
    wb_a3_col: str = "wb_a3",
) -> pd.DataFrame:
    """Scope-aware wrapper for filter_to_canonical."""
    return filter_to_canonical(df, paper_option(), out_dir, wb_a3_col)


def describe_options(out_dir: Optional[Path] = None) -> None:
    """Print N for all 4 options. Useful for diagnostics and sanity checks."""
    print("Country set options:")
    for opt in ["A", "B", "C", "D"]:
        try:
            s = load_canonical_countries(opt, out_dir)
            print(f"  {opt}: N = {len(s):3d}")
        except Exception as e:
            print(f"  {opt}: FAILED — {e}")


if __name__ == "__main__":
    describe_options()
