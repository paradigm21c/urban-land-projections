#!/usr/bin/env python3
"""Preflight self-test for the urban-land-projections reproduction repo.

Run this before you try to reproduce figures or headline numbers. It checks the
Python version, the scientific stack, the installable ``urban_land_projections`` package, and
whether the deposited derived data is present. It then prints one READY or
NOT-READY verdict and exits 0 (ready) or 1 (not ready).

    PYTHONPATH=src python preflight.py          # inputs of run_all.sh (stages 06-09)
    PYTHONPATH=src python preflight.py --full   # inputs of run_all.sh --full (stages 02-09)
    # input root: PROJ_DATA_ROOT, else ./data/inputs; output root: PROJ_OUT_ROOT,
    # else ./data/derived (same defaults as the package)

You do not need any third-party imports to run this script. It only tries to
import the stack so it can report what is installed.
"""
from __future__ import annotations

import importlib
import os
import sys

MIN_PY = (3, 13)
# Core scientific stack that the figures and analysis import.
CORE_STACK = [
    "numpy", "pandas", "geopandas", "rasterio", "matplotlib",
    "scipy", "sklearn", "statsmodels", "cmcrameri",
]

problems: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> bool:
    mark = "OK " if ok else "MISSING"
    line = f"  [{mark}] {label}"
    print(f"{line}{('  — ' + detail) if detail else ''}")
    if not ok:
        problems.append(label if not detail else f"{label} ({detail})")
    return ok


print("urban-land-projections preflight")
print("=" * 52)

# (a) Python version ---------------------------------------------------------
print("Python")
pv = sys.version_info
check(f"Python >= {MIN_PY[0]}.{MIN_PY[1]}",
      (pv.major, pv.minor) >= MIN_PY,
      f"running {pv.major}.{pv.minor}.{pv.micro}")

# (b) core stack -------------------------------------------------------------
print("Scientific stack")
for mod in CORE_STACK:
    try:
        importlib.import_module(mod)
        check(f"import {mod}", True)
    except Exception as exc:  # noqa: BLE001 (report any import failure)
        check(f"import {mod}", False, type(exc).__name__)

# (c) urban_land_projections package -------------------------------------------------------
print("Package")
cfg = None
try:
    import urban_land_projections  # noqa: F401
    from urban_land_projections import pipeline_config as cfg
    check("import urban_land_projections", True, f"v{getattr(urban_land_projections, '__version__', '?')}")
except Exception as exc:  # noqa: BLE001
    check("import urban_land_projections", False,
          f"{type(exc).__name__}: set PYTHONPATH=src or `pip install -e .`")

# (d) derived-data presence --------------------------------------------------
print("Derived data")
if cfg is None:
    check("data checks", False, "skipped: urban_land_projections import failed")
else:
    data_root = cfg.DATA_ROOT
    print(f"  (DATA_ROOT = {data_root}; OUT_ROOT = {cfg.OUT_ROOT})")
    check("DATA_ROOT exists", data_root.is_dir(), str(data_root))
    check("OUT_ROOT exists", cfg.OUT_ROOT.is_dir(), str(cfg.OUT_ROOT))

    if "--full" in sys.argv[1:]:
        # Stage 02-04 inputs: the harmonized 1 km rasters (01_download/RUNBOOK.md).
        check("1 km template grid", os.path.exists(cfg.TEMPLATE_TIF), str(cfg.TEMPLATE_TIF))
        for sub in ("01_Current", "02_Future", "05_Grouping_data"):
            check(sub, (data_root / sub).is_dir(), str(data_root / sub))
    else:
        # Stage 05-09 inputs: the deposited outputs of stages 02-05.
        for label, p in [
            ("05_country_comparison/adm0_projection_vs_observation.csv", cfg.COMPARISON_DIR / "adm0_projection_vs_observation.csv"),
            ("03_country_series ADM0 urban land series",
             cfg.COUNTRY_SERIES_DIR / "ADM0" / "urban_land_observed.csv"),
            ("02_groupings/country_groups.csv", cfg.GROUPING_DIR / "country_groups.csv"),
        ]:
            check(label, p.is_file(), str(p))

    # Auxiliary lookups. These use aux_path the same way the figure scripts do.
    aux_checks = [
        ("12_Auxdata (UN WPP population)",
         cfg.aux_path("12_Auxdata", "09_Population", "UN_WPP",
                      "wpp2024_pop_2020_2050.csv")),
        ("03_Boundary_data (World Bank ADM0)",
         cfg.aux_path("03_Boundary_data", "01_WorldBank")),
    ]
    for label, p in aux_checks:
        check(label, os.path.exists(p), str(p))

# (e) verdict ----------------------------------------------------------------
print("=" * 52)
if problems:
    print("NOT READY: " + "; ".join(problems))
    print("  Fix the items above, then re-run preflight.")
    sys.exit(1)

print("READY.")
print("  next: bash run_all.sh   (or one stage, e.g. bash run_all.sh --from 07 --to 07)")
sys.exit(0)
