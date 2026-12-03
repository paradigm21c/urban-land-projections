# Supplementary Tables (ST1–ST23) — Crosswalk

Maps each final Supplementary Table to the script that produces its underlying
data, the files it writes, and the Supplementary Data workbook built from them.
**Numbering follows the manuscript (first-mention citation order).** Paths are relative to the repository
root (scripts) or to `$PROJ_OUT_ROOT` (outputs; default `data/derived/`). Table
outputs land in `08_tables/` (`SIT/` below), source data in
`07_figures/source_data/` (`SD/` below).

Files written by the country-table stage are under `06_country_table/` (`CT/`
below).

| ST | Topic | Producing script | Output read by the table | Supplementary Data workbook |
|----|-------|------------------|--------------------------|-----------------------------|
| ST1 | Bootstrap uncertainty of the 2050 SSP-range classification | `08_tables/01_st01_classification_bootstrap.py` (+ full-spread panel `12_st01_full_spread.py`) | `SIT/table_st01_band_summary.csv`, `SIT/table_st01_country_probabilities.csv` (+ `SIT/table_st01_full_spread.csv`) | `table_st01_classification_bootstrap.xlsx` |
| ST2 | Out-of-sample back-test of the linear trajectory extrapolation | `08_tables/02_st02_backtest.py` | `SIT/table_st02_backtest_strata.csv`, `SIT/table_st02_backtest_country.csv`, `SIT/table_st02_flip_test.csv` | `table_st02_backtest.xlsx` |
| ST3 | Countries remaining above the SSP range after all calibration tests | `08_tables/03_st03_calibration_survivors.py` (re-fits the three calibration schemes on the country table) | `SIT/table_st03_calibration_survivors.csv` | `table_st03_calibration_survivors.xlsx` |
| ST4 | Demand-side components of the 2050 projection-observation gap | `08_tables/04_st04_demand_allocation.py` | `SIT/table_st04_family_budget.csv` (the table values: per family, the median across SSPs) + `SIT/table_st04_family_global_budget.csv`, `SIT/table_st04_country_attribution.csv`, `SIT/table_st04_counterfactual_counts.csv` (+ `SIT/table_st04_notes.md`) | `table_st04_demand_allocation.xlsx` |
| ST5 | Observed-to-projected urban land ratios by region, income and climate group | `08_tables/05_st05_ratios_by_group.py` | `SIT/table_st05_ratios_by_group.csv` (+ `SIT/table_st05_ratios_by_region.csv`, `table_st05_ratios_by_income.csv`, `table_st05_ratios_by_climate.csv`) | `table_st05_ratios_by_group.xlsx` |
| ST6 | Regression diagnostics for the country-level driver decomposition | `07_figures/ed05_bias_drivers.py` (models, Shapley, VIF, block and F tests) + `08_tables/06_st06_driver_diagnostics.py` (residual Moran's I, n_eff, region-clustered and spatial-filter refits) | `SD/ed05_driver_decomposition.csv`, `SD/ed05_model_tests.csv`, `SIT/table_st06_driver_diagnostics.csv` | `table_st06_driver_diagnostics.xlsx` |
| ST7 | Countries with severe under-capture in 2050 | `08_tables/07_st07_09_17_21_country_tables.py` (`build_st7_severe_undercapture`); population columns from `06_country_table/04_severe_population_range.py` | `SIT/table_st07_severe_undercapture_2050.csv` (all columns) and `SIT/table_st07_severe_undercapture_2050_display.csv` (the table rows) + `CT/severe_urban_population_range.csv` | `table_st07_severe_undercapture_2050.xlsx` |
| ST8 | Relationship between severe under-capture and SSP-range status in 2050 | `08_tables/08_st08_severity_vs_ssp_range.py` | `SIT/table_st08_severity_vs_ssp_range.csv` (+ `.md`), `SIT/table_st08_severity_vs_ssp_range_countries.csv` | `table_st08_severity_vs_ssp_range.xlsx` |
| ST9 | Dispersion of African country positions relative to the SSP range | `08_tables/07_st07_09_17_21_country_tables.py` (`build_st9_africa_dispersion`) | `SIT/table_st09_africa_dispersion_summary.csv`, `SIT/table_st09_africa_dispersion_positions.csv`, `SIT/table_st09_africa_dispersion_display.csv` (the table rows) | `table_st09_africa_dispersion.xlsx` |
| ST10 | Satellite urban land products and regional reference datasets | static inventory: `data/static/st10_satellite_products.csv` | — (hand-curated, synced to the Supplementary Information table) | `table_st10_satellite_products.xlsx` |
| ST11 | SSP-based urban land projection datasets | static inventory: `data/static/st11_projection_datasets.csv` | — (hand-curated, synced to the Supplementary Information table) | `table_st11_projection_datasets.xlsx` |
| ST12 | Relative urban land and night-time-light growth across SSP-range groups | `07_figures/ed03_ntl_country_scatter.py` | `SD/ed03_night_lights_by_country.csv`, `SD/ed03_night_lights_summary.csv`, `SD/ed03_night_lights_li2026_comparison.csv` | `table_st12_night_lights_growth.xlsx` |
| ST13 | Sensitivity of baseline-mismatch counts to threshold choice | `08_tables/09_st13_threshold_sweep.py` (figure companion `07_figures/si05_baseline_threshold_sensitivity.py`) | `SIT/table_st13_threshold_sweep.csv` | `table_st13_threshold_sweep.xlsx` |
| ST14 | Robustness of country-level results to baseline and growth-rate choices | `07_figures/ed02_extrapolation_robustness.py` | `SD/ed02_extrapolation_robustness.csv` (+ `SD/ed02_matched_composition.csv`) | `table_st14_extrapolation_robustness.xlsx` |
| ST15 | Sensitivity of projected-to-observed growth-rate ratios to observed and projected growth windows | `06_country_table/03_growth_window_sensitivity.py` (the table rows summarise the per-country file) | `CT/table_st15_growth_window_sensitivity.csv` | `table_st15_growth_window_sensitivity.xlsx` |
| ST16 | Wilson confidence intervals for headline country-level proportions | `08_tables/10_st16_wilson_intervals.py` (reads only the country table; five proportions) | `SIT/table_st16_wilson_intervals.csv` | `table_st16_wilson_intervals.xlsx` |
| ST17 | Transitions in projection-capture classes from 2020 to 2050 | `08_tables/07_st07_09_17_21_country_tables.py` (`build_st17_capture_transitions`; the urban population by class sums the Fig 4 population frame of `07_figures/fig04_capture_class_population.py`) | `SIT/table_st17_capture_class_transitions.csv`, `SIT/table_st17_urban_population_by_class.csv` | `table_st17_capture_class_transitions.xlsx` |
| ST18 | Effects of baseline calibration on 2050 SSP-range classifications | `07_figures/ed04_baseline_calibration.py` | `SD/ed04_baseline_calibration_by_country.csv`, `SD/ed04_calibration_params.csv` (alpha, beta and the leave-one-continent-out rows) | `table_st18_baseline_calibration.xlsx` |
| ST19 | Tropical projection under-capture persists after accounting for national built-up volume density | `07_figures/ed05_bias_drivers.py` | `SD/ed05_builtform_control.csv` | `table_st19_builtform_control.xlsx` |
| ST20 | Leave-training-product-out robustness of the 2050 SSP-range classification | `08_tables/11_st20_leave_product_out.py` | `SIT/table_st20_leave_product_out_counts.csv`, `SIT/table_st20_leave_product_out_flips.csv` | `table_st20_leave_product_out.xlsx` |
| ST21 | Magnitude of 2050 SSP-range exceedance by income group, urbanization stage and climate zone | `08_tables/07_st07_09_17_21_country_tables.py` (`build_st21_exceedance_by_group`); figure companion `07_figures/si17_ssp_magnitude.py` | `SIT/table_st21_exceedance_by_group.csv` | `table_st21_exceedance_by_group.xlsx` |
| ST22 | Headline Wilson intervals after effective-sample-size adjustment | `08_tables/13_st22_effective_n_wilson.py` (reads `SIT/table_st06_driver_diagnostics.csv`) | `SIT/table_st22_effective_n_wilson.csv` | `table_st22_effective_n_wilson.xlsx` |
| ST23 | Analysis-specific ensemble and endpoint definitions | static table: `data/static/st23_ensemble_definitions.csv` | — (extracted from the manuscript table, like ST10/ST11) | `table_st23_ensemble_definitions.xlsx` |

## Notes

- **Outputs.** Each table's values come from the output file its producer
  writes under `$PROJ_OUT_ROOT`; the deposited bundle ships those files.
- **Supplementary Data workbooks.** `09_supplementary_data/01_build_workbooks.py`
  builds one workbook per table from the outputs above (README sheet,
  `★ Primary table`, panel sheets) into `09_supplementary_data/<file name in
  the last column>`. It reads only those files and the three static tables, and stops
  when an input is missing, older than `country_table.csv`, or disagrees with
  `HEADLINE_GATE`. It runs last (stage `09_supplementary_data` of `run_all.sh`): after the
  table producers and after `ed02`–`ed05`, whose source-data files it reads. The producers write CSV and Markdown only;
  every workbook comes from the builder. The table titles and captions it uses
  are in `data/static/st_captions.md`.
- **Run order.** The producers in `08_tables/` run after the country table and the
  files derived from it (stage `06_country_table`) and after the figures (stage
  `07_figures`): `bash run_all.sh --from 08 --to 08`. Inside the stage the number
  prefix is the run order: `04_st04_demand_allocation` compares its country set
  with the ST3 roster (`03_st03_calibration_survivors`) when that file exists,
  `12_st01_full_spread` reads the ST20 flips
  (`11_st20_leave_product_out`), and `13_st22_effective_n_wilson` reads the ST6
  spatial rows (`06_st06_driver_diagnostics`).
- **SSP aggregation rule.** The main analysis keeps one RCP per SSP
  for CHEN, HE and HOU (SSP1-2.6, SSP2-4.5, SSP3-7.0, SSP4-3.4, SSP5-8.5;
  `urban_land_projections.pipeline_config.SCENARIO_RCP`), so each SSP's 2050 value is a median
  over one realization per family. `02_urban_land_by_country` writes these to
  `urban_land_projected.csv` and all 44 family–RCP products to `urban_land_projected_all_rcp.csv`,
  which only the aggregation-rule sensitivity (next note) reads. The
  projected slope in `01_projection_vs_observation` is fitted per product (Theil–Sen 2020–2050), then
  the median is taken within each SSP and then across SSPs.
- **SSP aggregation-rule sensitivity: source data for Supplementary Note 1 (not a
  Supplementary Table).** `08_tables/14_methods_ssp_aggregation.py`
  (reads
  `03_country_series/ADM0/urban_land_projected_all_rcp.csv`)
  writes `SIT/methods_ssp_aggregation.csv` and `.md`, the source of the
  numbers Supplementary Note 1 states. It has no Supplementary Data workbook.
- **Producers.** Every table has an in-repository producer: 20 computed tables
  (the `08_tables/` producers, the figure scripts `ed02`, `ed03`, `ed04`, `ed05` and
  `06_country_table/03_growth_window_sensitivity`) and 3 static tables (the ST10 and ST11 inventories
  and the ST23 definitions). `ed03` runs without the
  third-party Li et al. (2026) table: it then keeps the deposited comparison
  table `SD/ed03_night_lights_li2026_comparison.csv`.
- ST23 is first cited in Supplementary Methods S3, after ST1–ST22. The
  robustness tables ST1, ST2, ST4, ST20 and ST22 are listed again in the next
  section.

## Robustness tables (ST1, ST2, ST4, ST20, ST22) and the Africa Moran re-check

| ST | Analysis | Script | Output (under `$PROJ_OUT_ROOT/08_tables/`) |
|----|----------|--------|----------------|
| ST1 | Two-level bootstrap of the 2050 SSP-range classification (B = 1,000; leave-one-product-out) | `08_tables/01_st01_classification_bootstrap.py` | `table_st01_band_summary.csv`, `table_st01_country_probabilities.csv` |
| ST1 panel | Fully symmetric full-spread variant (lowest observed product trajectory vs highest projection member) | `08_tables/12_st01_full_spread.py` | `table_st01_full_spread.csv` |
| ST2 | Out-of-sample back-test of the linear trajectory extrapolation | `08_tables/02_st02_backtest.py` | `table_st02_backtest_strata.csv`, `table_st02_backtest_country.csv`, `table_st02_flip_test.csv` |
| ST4 | Demand-side components of the 2050 projection-observation gap | `08_tables/04_st04_demand_allocation.py` | `table_st04_family_budget.csv` (the ST4 values), `table_st04_family_global_budget.csv`, `table_st04_country_attribution.csv`, `table_st04_counterfactual_counts.csv`, `table_st04_notes.md` |
| ST20 | Leave-training-product-out robustness | `08_tables/11_st20_leave_product_out.py` | `table_st20_leave_product_out_counts.csv`, `table_st20_leave_product_out_flips.csv` |
| ST22 | Headline Wilson intervals at the spatially adjusted effective sample size | `08_tables/13_st22_effective_n_wilson.py` | `table_st22_effective_n_wilson.csv` |
| — | Africa driver-residual Moran's I re-check (queen contiguity; Supplementary Methods S6, Supplementary Note 2) | `08_tables/15_methods_africa_moran.py` | `methods_africa_moran.csv` |

Inputs are the country table (`06_country_table/country_table.csv`) and the
country-level trajectory long tables
(`03_country_series/ADM0/urban_land_{observed,projected}.csv`).
The scripts that recompute the classification (ST1, ST4, ST20) stop unless they
reproduce `urban_land_projections.pipeline_config.HEADLINE_GATE`, the ST22 script checks
the country table's counts against it, and the Africa Moran re-check takes the number
of African countries from it, so a mis-pointed data root fails loudly rather than
silently producing different numbers.
