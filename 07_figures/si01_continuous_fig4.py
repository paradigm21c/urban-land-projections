"""
Supplementary Fig. 1 — Fig. 4 with continuous projection families only.

Thin wrapper around `fig04_capture_class_population.main()` that runs the exact same
plotting code with the continuous-only ADM0 projection-vs-observation table. Reads:
    adm0_projection_vs_observation_continuous.csv
(written by `01_projection_vs_observation.py` in its continuous-only pass —
drops CHEN/LI/HOU/ZHANG binary projection families; HUANG has no 2020 value,
so the 2020 baseline and its 2050 extrapolation use GAO and HE).

Output base: `si01_continuous_fig4` (set by
fig04_capture_class_population.main(variant="continuous")).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fig04_capture_class_population import main as _fig4_main


def main():
    # Redirect underlying main-figure save_fig to 07_figures/supplementary/
    import os as _os_si
    _os_si.environ["PAPER_SCOPE"] = "si"
    # Country set: the main analysis set (N=177), as in the main figure.
    _fig4_main(variant="continuous")


if __name__ == "__main__":
    main()
