"""
Supplementary Fig. 9 — Fig. 2 with continuous projection families only.

Thin wrapper around `fig02_ssp_range_position.main()` that runs the exact same
plotting code with the binary projection families (CHEN, LI, HOU, ZHANG)
removed before the per-country SSP range is computed. Reads the
same trajectory CSVs as the main figure but applies a family filter
in `fig02_ssp_range_position.main(continuous_only=True)`.

Robustness companion to Fig. 2: repeats the SSP-range position of every
country with only the continuous projection families (GAO/HE/HUANG), to
show whether the step-function character of binary 0/1 projections drives
the result.

Output base: `si09_continuous_fig2` (set by
fig02_ssp_range_position.main(continuous_only=True)).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fig02_ssp_range_position import main as _fig2_main


def main():
    # Redirect underlying main-figure save_fig to 07_figures/supplementary/
    import os as _os_si
    _os_si.environ["PAPER_SCOPE"] = "si"
    _fig2_main(continuous_only=True)


if __name__ == "__main__":
    main()
