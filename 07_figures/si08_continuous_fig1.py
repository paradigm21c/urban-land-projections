"""
Supplementary Fig. 8 — Fig. 1 with continuous projection families only.

Thin wrapper around `fig01_group_trajectories.main()` that runs the
exact same plotting code with the continuous-only data variant. Reads:
    group_trajectories_continuous.csv
    group_summary_continuous.csv
(written by `02_group_trajectories.py` in its continuous-only pass — drops
CHEN/LI/HOU/ZHANG binary 0/1 projection families; HUANG has no 2020 value,
so the lines use GAO and HE).

Output base: `si08_continuous_fig1` (set by
fig01_group_trajectories.main(variant="continuous")).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fig01_group_trajectories import main as _fig1_main


def main():
    # Redirect underlying main-figure save_fig to 07_figures/supplementary/
    import os as _os_si
    _os_si.environ["PAPER_SCOPE"] = "si"
    # Country set: the main analysis set (N=177), as in the main figure.
    _fig1_main(variant="continuous")


if __name__ == "__main__":
    main()
