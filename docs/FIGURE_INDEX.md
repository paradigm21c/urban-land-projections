# urban-land-projections — figure & table index

Maps every manuscript figure to the script in `07_figures/` that produces it
(the Supplementary Tables are mapped in [`ST_TABLES.md`](ST_TABLES.md)). Every script resolves its own input/output paths
from `urban_land_projections.pipeline_config` (override with `PROJ_DATA_ROOT` /
`PROJ_OUT_ROOT`). You can run any script directly, e.g.
`python 07_figures/fig01_group_trajectories.py`, or the whole stage with
`bash run_all.sh --from 07 --to 07`.

## Main figures

| # | Script | Output basename |
|---|---|---|
| Fig 1 | `fig01_group_trajectories.py` | `fig01_group_trajectories` |
| Fig 2 | `fig02_ssp_range_position.py` | `fig02_ssp_range_position` |
| Fig 3 | `fig03_bias_by_income_climate.py` | `fig03_bias_by_income_climate` |
| Fig 4 | `fig04_capture_class_population.py` | `fig04_capture_class_population` |
| Fig 5 | `fig05_africa_ssp_range.py` | `fig05_africa_ssp_range` |

## Extended Data figures

| ED # | Script |
|---|---|
| ED 1 | `ed01_ssp_disagreement.py` |
| ED 2 | `ed02_extrapolation_robustness.py` |
| ED 3 | `ed03_ntl_country_scatter.py` |
| ED 4 | `ed04_baseline_calibration.py` |
| ED 5 | `ed05_bias_drivers.py` |
| ED 6 | `ed06_regional_reference.py` |

## Supplementary figures

15 scripts emit 17 Supplementary figures, numbered in first-mention (citation)
order of the manuscript. The script filename prefix matches the SI display
number, and `si13_15_admin_level_sensitivity.py` emits SI 13–15.

| SI Fig # | Script |
|---|---|
| SI Fig 1 | `si01_continuous_fig4.py` |
| SI Fig 2 | `si02_africa_ssp_range_asymmetry.py` |
| SI Fig 3 | `si03_regional_reference_single_year.py` |
| SI Fig 4 | `si04_grouping_vintage_2021.py` |
| SI Fig 5 | `si05_baseline_threshold_sensitivity.py` |
| SI Fig 6 | `si06_bias_absolute_pp.py` |
| SI Fig 7 | `si07_ssp3_trajectories.py` |
| SI Fig 8 | `si08_continuous_fig1.py` |
| SI Fig 9 | `si09_continuous_fig2.py` |
| SI Fig 10 | `si10_sensitivity_country_set.py` |
| SI Fig 11 | `si11_continuous_fig3.py` |
| SI Fig 12 | `si12_continuous_fig5.py` |
| SI Figs 13–15 | `si13_15_admin_level_sensitivity.py` (panels a/b/c → SI 13/14/15) |
| SI Fig 16 | `si16_product_agreement.py` |
| SI Fig 17 | `si17_ssp_magnitude.py` |

## Supplementary tables

Supplementary Tables ST1–ST23 are part of the Supplementary Information
document, numbered in first-mention (citation) order of the manuscript. See
[`ST_TABLES.md`](ST_TABLES.md) for the table → script crosswalk. Most
producers live in [`../08_tables/`](../08_tables/) and write to `08_tables/`;
some tables come from figure scripts in `07_figures/` or from
`06_country_table/`, and ST10, ST11 and ST23 are static tables in
`data/static/`. The
numeric content of most tables comes from the ADM0-level table built by
`06_country_table/01_country_table.py` (`06_country_table/country_table.csv`), and
`06_country_table/05_main_text_numbers.py` reprints the headline quantities from that file.

## Helper modules

| Module | Purpose |
|---|---|
| `06_country_table/01_country_table.py` | Builds `06_country_table/country_table.csv`, the single source of truth for headline numbers and supplementary tables |
| `urban_land_projections.country_sets` | Country-set loaders (A = full coverage set 196, B = main analysis set 177, C = 191, D = 181) |
| `urban_land_projections.paths` | Output-directory resolvers |
| `urban_land_projections.figstyle._style` | Nature plot style: fonts, sizes, palette, `apply_nature_style()`, `save_fig()` |
