"""
Supplementary Fig. 7 — Income-by-urbanization trajectory grid under SSP3
(companion to Fig. 1, which uses SSP2).

A 4x4 grid drawn by Fig 1's render_grid(), so the layout, bias bins and key
match Fig 1.
Outputs: si07_trajectories_SSP3.{png,pdf}
"""
import matplotlib
matplotlib.use("Agg")

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

from urban_land_projections.figstyle._style import apply_nature_style
from urban_land_projections.paths import fig_dir
from urban_land_projections import pipeline_config as cfg

# |bias| bins, colours, key and layout are Fig 1's (_bin_index is re-exported
# for the tests).
from fig01_group_trajectories import _bin_index, render_grid  # noqa: F401

OUT = str(cfg.OUT_ROOT)
CONV_DIR = os.path.join(OUT, "05_country_comparison")

SSP_LIST = ["SSP3"]  # SI 7: SSP3 (regional rivalry) only


def _render_one_ssp(ssp: str):
    """Render a single SSP page (same layout as Fig 1)."""
    traj_csv = os.path.join(CONV_DIR, f"group_trajectories_{ssp.lower()}.csv")
    diag_csv = os.path.join(CONV_DIR, f"group_summary_{ssp.lower()}.csv")

    if not os.path.isfile(traj_csv) or not os.path.isfile(diag_csv):
        print(f"  Skipping {ssp}: CSVs not found")
        return

    df_traj = pd.read_csv(traj_csv)
    df_diag = pd.read_csv(diag_csv)

    bias_map, n_map = {}, {}
    for _, row in df_diag.iterrows():
        ig, ug = row["income_group"], row["urban_group"]
        n_map[(ig, ug)] = int(row["n_countries"])
        obs, fct = row["obs_2020_pct"], row["forecast_2020_pct"]
        if pd.notna(obs) and pd.notna(fct) and obs > 0:
            bias_map[(ig, ug)] = (fct - obs) / obs * 100.0

    render_grid(df_traj, bias_map, n_map, fig_dir("si"),
                f"si07_trajectories_{ssp}", fct_name=ssp)


def main():
    os.environ.setdefault("PAPER_SCOPE", "ed")
    apply_nature_style()
    print("=" * 70)
    print("Supplementary Fig 7 --- Trajectory grid (SSP3)")
    print("=" * 70, flush=True)

    for ssp in SSP_LIST:
        print(f"\n--- {ssp} ---")
        _render_one_ssp(ssp)

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
