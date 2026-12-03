"""
Supplementary Fig. 12 — Fig. 5 with continuous projection families only.

Thin wrapper around `fig05_africa_ssp_range.main()` that runs
the same plotting code with the binary projection families
(CHEN, LI, HOU, ZHANG) dropped from the SSP range construction;
GAO/HE/HUANG (continuous-valued projections) are kept.

It redraws the Fig. 5 panels for the African countries of the main
analysis set: the SSP-upper-bound ratio R_c (observation-based 2050 urban
land / SSP upper bound) and the above/within/below SSP-range class, so the
Africa pattern can be compared with and without the binary 0/1 families.

Output: si12_continuous_fig5.{png,pdf} (set by
fig05_africa_ssp_range.main(continuous_only=True)).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fig05_africa_ssp_range import main as _fig_africa_main


def main():
    # Redirect underlying main-figure save_fig to 07_figures/supplementary/
    import os as _os_si
    _os_si.environ["PAPER_SCOPE"] = "si"
    _fig_africa_main(continuous_only=True)


if __name__ == "__main__":
    main()
