"""
Supplementary Fig. 11 — Fig. 3 with continuous projection families only.

Thin wrapper around `fig03_bias_by_income_climate.main()` that runs the exact same
plotting code with the continuous-only ADM0 projection-vs-observation table. Reads:
    adm0_projection_vs_observation_continuous.csv
(written by `01_projection_vs_observation.py` in its continuous-only pass — drops
CHEN/LI/HOU/ZHANG binary projection families; SSP-median over the continuous
families GAO, HE and HUANG, one RCP per SSP; HUANG has no 2020 value, so the
baseline and growth-rate panels use GAO and HE).

Output base: `si11_continuous_fig3` (set by
fig03_bias_by_income_climate.main(variant="continuous")).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fig03_bias_by_income_climate import main as _fig06_main


def main():
    # Redirect underlying main-figure save_fig to 07_figures/supplementary/
    import os as _os_si
    _os_si.environ["PAPER_SCOPE"] = "si"
    # Country set: the main analysis set (N=177), as in the main figure.
    _fig06_main(variant="continuous")


if __name__ == "__main__":
    main()
