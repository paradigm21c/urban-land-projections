"""
Figure-output folders and file helpers for the figure scripts. Roots and stage
folders come from `pipeline_config`; this module re-exports the ones the figures read.
"""
import os
import glob
import pandas as pd

from urban_land_projections.pipeline_config import (DATA_ROOT, OUT_ROOT, BOUNDARY_DIR as _BOUNDARY_DIR,
                                          GROUPING_DIR as _GROUPING_DIR, FIGURES_DIR,
                                          COUNTRY_SERIES_DIR as _SERIES, COMPARISON_DIR as _CMP)

# ── Root directories ──────────────────────────────────────────────────
_DATA = str(DATA_ROOT)
_OUT  = str(OUT_ROOT)
_FIG  = str(FIGURES_DIR)
_FIG_MAIN = os.path.join(_FIG, "main")     # main figures (Fig 1-5)
_FIG_ED   = os.path.join(_FIG, "extended_data")   # Extended Data (ED 1-6)
_FIG_SI   = os.path.join(_FIG, "supplementary")   # Supplementary Information (SI 1-17)


def fig_dir(scope: str = "") -> str:
    """Return figure output directory for the given scope.

    scope="" or "main" → _FIG_MAIN;  scope="ed" → _FIG_ED;  scope="si" → _FIG_SI.
    Also respects PAPER_SCOPE env var as default when scope is empty.
    """
    if not scope:
        scope = os.environ.get("PAPER_SCOPE", "main")
    if scope == "ed":
        d = _FIG_ED
    elif scope == "si":
        d = _FIG_SI
    else:
        d = _FIG_MAIN
    os.makedirs(d, exist_ok=True)
    return d

# ── Stage output folders read by the figures ──────────────────────────
COUNTRY_SERIES_DIR = str(_SERIES)    # ADM0/1/2 urban land series
COMPARISON_DIR     = str(_CMP)       # adm{0,1,2}_projection_vs_observation.csv, group trajectories

# ── Raw data directories ──────────────────────────────────────────────
FUTURE_DIR       = os.path.join(_DATA, "02_Future")
BOUNDARY_DIR     = str(_BOUNDARY_DIR)  # re-exported from pipeline_config
GROUPING_DIR     = str(_GROUPING_DIR)  # re-exported from pipeline_config


# ── Helpers ───────────────────────────────────────────────────────────

def ensure_dir(d):
    """Create directory if it does not exist."""
    os.makedirs(d, exist_ok=True)


def try_load_csv(path):
    """
    Attempt to read a CSV into a DataFrame.

    Parameters
    ----------
    path : str
        File path (may contain globs).

    Returns
    -------
    df : DataFrame or None
    """
    if "*" in path or "?" in path:
        matches = sorted(glob.glob(path))
        if not matches:
            return None
        path = matches[0]
    if not os.path.isfile(path):
        return None
    return pd.read_csv(path)
