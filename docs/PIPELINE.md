# Pipeline reference

Stage folders, run order, and outputs of the full raster-to-figure pipeline.
You can reproduce the figures, tables and headline numbers from the deposited
derived data without the raw rasters (`bash run_all.sh`, stages 06–09). Stages
02–05 are needed only when you want to regenerate the country series from the
raw 1 km rasters (`bash run_all.sh --full`).

## Running

```bash
bash run_all.sh                     # stages 06-09 from the deposited data in data/inputs and data/derived
bash run_all.sh --full              # stages 02-09 from the harmonized 1 km rasters
bash run_all.sh --from 07 --to 07   # one stage or a range (here: figures only)
bash run_all.sh --list              # print the scripts that would run, then exit
```

`run_all.sh` runs the stage folders in number order and, inside each folder,
the scripts in name order. A script whose name starts with a two-digit number
is a step; in `07_figures/` every `ed*`, `fig*` and `si*` script is a step; any
other `.py` file is a helper module and is not run. Stage `01_download/` is
never run here: it needs provider accounts and about 300 GB of raw data, and its
scripts are run by hand (`01_download/RUNBOOK.md`).

Before the first step, `preflight.py` checks the environment and the inputs, and
`python -m urban_land_projections.check_outputs --plan` checks that the scripts on disk
are exactly the steps registered in `STEP_EXPECTED_OUTPUTS`
(`urban_land_projections.pipeline_config`), so a renamed or deleted step stops the run
instead of being skipped. After each step the runner checks that the step's
expected outputs exist. Stages 02–06 and 09 stop at the first failing step;
stages 07 and 08 run every step and stop at the end of the stage if any failed.

The runner exports `PYTHONPATH=src`, `PROJ_DATA_ROOT` (default `data/inputs`)
and `PROJ_OUT_ROOT` (default `data/derived`). Every script resolves its own input and output paths
from `urban_land_projections.pipeline_config`, so any step can also be run on its own,
e.g. `python 08_tables/05_st05_ratios_by_group.py` from the repository root with the same
environment variables.

A new step needs two entries: the script, with a number prefix, in its stage
folder, and its expected outputs in `STEP_EXPECTED_OUTPUTS`.

## Stages

| Stage | Steps | Writes (under `$PROJ_OUT_ROOT`) |
|---|---|---|
| `02_groupings/` | `01_income_urbanization_groups` (2024 and 2021 vintages), `02_climate_zones` (both vintages) | `02_groupings/income_urbanization_groups_{2024,2021}.csv`, `country_groups.csv`, `country_groups_2021.csv`, `climate_zone_1km.tif` |
| `03_country_series/` | `01_country_raster`, `02_urban_land_by_country`, `03_population_2020` | `03_country_series/country_id_1km.tif` (+ meta), the ADM0/1/2 urban land series `ADM*/urban_land_{observed,projected,projected_all_rcp}.csv`, `adm0_pop_2020.csv` |
| `04_independent_evidence/` | `01_night_lights_annual`, `02_night_lights_monthly`, `03_building_volume` | `04_independent_evidence/night_lights_*.csv`, `building_volume_by_country.csv` |
| `05_country_comparison/` | `01_projection_vs_observation`, `02_group_trajectories` (2024 and 2021 groupings) | `05_country_comparison/adm{0,1,2}_projection_vs_observation.csv`, `group_summary*.csv`, `group_trajectories*.csv` |
| `06_country_table/` | `01_country_table`, `02_fig05_source_data`, `03_growth_window_sensitivity`, `04_severe_population_range`, `05_main_text_numbers` | `06_country_table/country_table.csv` (+ dictionary), `fig05_africa_ssp_range.csv`, `table_st15_growth_window_sensitivity.csv`, `severe_urban_population_range.csv` (written by `04_severe_population_range` and again by `05_main_text_numbers`, which also prints and checks the headline numbers) |
| `07_figures/` | `fig01`–`fig05`, `ed01`–`ed06`, `si01`–`si17` | `07_figures/main/`, `extended_data/`, `supplementary/`, `source_data/` |
| `08_tables/` | `01_st01_…` to `16_methods_…` | `08_tables/table_st*.csv` / `.md`, `methods_*.csv` / `.md` |
| `09_supplementary_data/` | `01_build_workbooks` (`workbook_tables.py` is its helper) | `09_supplementary_data/table_st*.xlsx` (the 23 Supplementary Data workbooks) |

Stages 02–04 read the harmonized 1 km rasters and the auxiliary tables under
`$PROJ_DATA_ROOT` (`01_Current/`, `02_Future/`, `03_Boundary_data/`,
`05_Grouping_data/`, `12_Auxdata/`, …; see `01_download/DATA_SOURCES.md`);
stage 05 reads no raster, only the stage 02 and 03 tables and the World Bank
boundary attributes of the country sets.
The deposited bundle ships the outputs of stages 02–05 that later stages read,
so the default run starts at stage 06.

Scripts with variants run all of them when called with no arguments:
`01_income_urbanization_groups` builds the 2024 and the 2021 grouping (SI 4),
`02_climate_zones` the 2024 and the 2021 three-way grouping, and
`02_group_trajectories` the group trajectories under both groupings. They run one
after the other inside the script, because both vintages of
`02_climate_zones` rewrite the same Köppen–Geiger raster. `--year`, `--vintage`
and `--grouping-vintage` run a single variant.

Some scripts resolve an input themselves, so only the folder order protects it:
`03_population_2020` reads the income grouping,
`03_building_volume` reads the `02_urban_land_by_country` ADM0 cache,
`02_group_trajectories` reads the country set in
`05_country_comparison/adm0_projection_vs_observation.csv`, `09_st13_threshold_sweep` reads
`adm0_projection_vs_observation.csv`, `04_st04_demand_allocation` reads the ST3 roster,
`12_st01_full_spread` the ST20 flips, `13_st22_effective_n_wilson` the ST6
spatial rows, and `01_build_workbooks` the outputs of every table step and of
`ed02`–`ed05`.

## Stage 01 — download (`01_download/`)

Author-run ingest and harmonization of raw third-party products to the common
1 km grid (EPSG:4326, 1/120°). Requires provider credentials; not run by
`run_all.sh`. Scripts: `01_gee_export_10m`–`03_gee_export_100m_300m` (GEE tiling
notebooks for the satellite products), then `04_merge_satellite_tiles`–`18_wsf3d_to_1km`
(the tile merge, the template grid and cell areas (`05_template_grid`), the
projection stack packing, per-source 1 km conversions for Huang, NLCD, Urban
Atlas, CLCD, VIIRS and WSF3D, the Urban Atlas class areas, UN WPP extraction and
the World Bank boundary-name repair; `wsf3d_gdal.py` is a helper).
Provenance, versions, licenses, and DOIs are in
[`../01_download/DATA_SOURCES.md`](../01_download/DATA_SOURCES.md);
the acquisition route is in [`../01_download/RUNBOOK.md`](../01_download/RUNBOOK.md).
`fetch_data.sh` pulls the derived data from Zenodo and verifies its checksums
(`bash fetch_data.sh --verify data` re-checks an unpacked tree; it checks the
deposited state, so run it before `run_all.sh`, which rewrites `data/derived/`
in place).

## Stages 02–05 — country series

The grouping, trajectory and comparison steps build the country/region time
series and the income/urban/climate groupings. The `04_independent_evidence/`
steps derive the independent VIIRS night-time-light evidence and the WSF3D built
form per country. The country-level calibration of ED 4 is fitted in
`07_figures/ed04_baseline_calibration.py`. The Urban Atlas definition check of
the Supplementary Methods comes from `01_download/11_urban_atlas_class_areas.py`
(raw Urban Atlas 2018 archive → class areas of the 39-FUA sample,
`14_UrbanAtlas/`; author-run, deposited) and
`08_tables/16_methods_urban_atlas_scenarios.py`.

`02_urban_land_by_country` writes the projected trajectories twice.
`urban_land_projected.csv` keeps one RCP per SSP for CHEN, HE and HOU (SSP1-2.6, SSP2-4.5,
SSP3-7.0, SSP4-3.4, SSP5-8.5; `urban_land_projections.pipeline_config.SCENARIO_RCP`) and feeds
every main-analysis step. `urban_land_projected_all_rcp.csv` keeps all 44 family–RCP
products for the aggregation-rule sensitivity only
(`08_tables/14_methods_ssp_aggregation.py`).
`01_projection_vs_observation` fits the projected slope per product (Theil–Sen, 2020–2050, at least 3
points), then takes the median across products within each SSP and then across
SSPs.

## Stages 06–09 — country table, figures, tables, workbooks

`06_country_table/01_country_table.py` writes
`<out_root>/06_country_table/country_table.csv`, which the headline,
the figures and every Supplementary Table read. The next steps of the stage
derive files from it: the Fig 5 source data (`02_fig05_source_data`), the growth-window
sensitivity (`03_growth_window_sensitivity`, ST15) and the severe-population range
(`04_severe_population_range`, ST7).

All figure scripts self-resolve input/output paths from `urban_land_projections.pipeline_config`.
The script prefixes `fig01`–`fig05`, `ed01`–`ed06`, and `si01`–`si17` are the
manuscript numbers (`si13_15_admin_level_sensitivity.py` renders SI 13–15); the
full figure/table → script map is in
[`FIGURE_INDEX.md`](FIGURE_INDEX.md), and the
Supplementary Table → producer map in [`ST_TABLES.md`](ST_TABLES.md). The table
producers run in `08_tables/`, and the Supplementary Data workbook builder
(`09_supplementary_data/01_build_workbooks.py`) runs last.

`06_country_table/05_main_text_numbers.py` prints the headline numbers from the country table
that `01_country_table.py` writes (`<out_root>/06_country_table/country_table.csv`, the path at
which the deposited bundle also ships it; `--master PATH`, the path to the country table, or `COUNTRY_TABLE` point elsewhere). Its
default run also reruns `04_severe_population_range` on that table, which rewrites
`severe_urban_population_range.csv` (`--update-docs` writes that file only to a scratch
folder). It exits non-zero when the counts differ from
`urban_land_projections.pipeline_config.HEADLINE_GATE`. `--update-docs` rewrites the marked headline blocks of the
documents listed in `DOC_BLOCKS`; none are listed at present.

## Country universe

The analysis uses the **main analysis set** (N = 177, World Bank member states with an
observed 2018–2020 baseline above 0.01% and a positive projected 2020 urban land fraction;
column `in_main_set`, option `"B"`). The
**full coverage set** (N = 196; column `in_full_coverage_set`, option `"A"`) is used for the
country-set sensitivity (SI 5, SI 10, ST13). Options `"C"` (N = 191) and `"D"` (N = 181)
are alternative sets for SI 10. Loaders are in `urban_land_projections.country_sets`.

## Grouping dimensions

| # | Dimension | Source | Categories |
|---|---|---|---|
| G1 | Income | World Bank GNI (OGHIST) | Low, LowerMiddle, UpperMiddle, High |
| G2 | Urbanization stage | World Bank urban population share | <40%, 40–60%, 60–80%, >80% |
| G3 | Climate | Beck et al. 2023 Köppen–Geiger (1 km) | 5 main zones: A Tropical, B Arid, C Temperate, D Cold, E Polar |

Cross-tab built by `02_climate_zones.py` → `country_groups.csv`
(2024 grouping) and `country_groups_2021.csv` (2021 grouping, SI 4); one
run of `02_groupings/` builds both.

## Independent evidence (night-time lights)

Stage 04 derives VIIRS night-time-light trends per country as an independent
check on the observed growth (ED 3, ST12); it is not treated mechanistically.
The WSF3D building volume of `03_building_volume` feeds the ED 5 built-form
control (ST19).

| Variable | Source | Path | Span |
|---|---|---|---|
| NTL (annual) | VIIRS VNP46A4 | `data/inputs/04_NTL/VNP46A4/AllAngle_Snow_Free/` | 2014–2024 |
| NTL (monthly) | VIIRS VNP46A3 | `data/inputs/04_NTL/VNP46A3/AllAngle_Snow_Free_1km_monthly/` | 2017–2024 |

`01_night_lights_annual` writes the annual country trajectories, the Theil–Sen slopes
and the Mann–Kendall trend test (`04_independent_evidence/night_lights_annual_{trajectory,slope,mann_kendall}.csv`);
`02_night_lights_monthly` writes the monthly trajectories and slopes. Both read the
country raster of `03_country_series` and add the two countries without a World Bank
code in the boundary file (Haiti, Iraq) from their ISO code.
