"""
Supplementary Fig. 4 — Fig. 1 trajectory grid with the 2021-vintage grouping.

Thin wrapper around `fig01_group_trajectories.main()` that runs
the exact same plotting code with a 2021-vintage income × urban-population
classification instead of the default 2024 vintage.

Purpose: observations stop at 2021 while the main grouping is the 2024
vintage; this figure shows that the drift pattern of Fig. 1 does not depend
on the grouping vintage (projected medians stay below observed medians in
all populated groups).

Data lineage:
    02_groupings/01_income_urbanization_groups.py --year 2021
        -> income_urbanization_groups_2021.csv
    02_groupings/02_climate_zones.py --vintage 2021
        -> country_groups_2021.csv
    05_country_comparison/02_group_trajectories.py --grouping-vintage 2021
        -> group_trajectories_grouping2021.csv
        -> group_summary_grouping2021.csv

Output base: `si04_grouping_vintage_2021` (set by
fig01_group_trajectories.main(variant="grouping_2021")).

Note: climate zone assignments are vintage-independent (based on
Koppen-Geiger 1991-2020 raster + country boundaries), so only the
income_group / urban_group columns differ between 2024 and 2021.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fig01_group_trajectories import main as _fig1_main


def main():
    # Redirect underlying main-figure save_fig to 07_figures/supplementary/
    import os as _os_si
    _os_si.environ["PAPER_SCOPE"] = "si"
    _fig1_main(variant="grouping_2021")


if __name__ == "__main__":
    main()
