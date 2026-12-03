# urban-land-projections Domain Glossary

> Domain terms used in the code and documentation.

- **SSP scenarios**: Shared Socioeconomic Pathways (SSP1-5) — IPCC future socioeconomic trajectories affecting urbanization projections
- **ESRI Land Cover**: Esri's 10m annual land use/land cover maps
- **He et al. 2023**: Global urban expansion projection dataset
- **ADM levels**: Administrative boundary levels (ADM0=country, ADM1=state, ADM2=district)
- **GEE**: Google Earth Engine for initial data acquisition and tiling
- **u_norm (baseline ratio)**: projected 2020 urban land fraction (median of the SSP projections) divided by the observed baseline (median across satellite products of each product's 2018–2020 mean), per country; 1 = the projections start at the observed level. A baseline mismatch is |u_norm − 1| above a tolerance, 2 % by default (column `fail_2pct`; `fail_5pct` … `fail_50pct` hold wider tolerances). Supplementary Fig. 5 varies the tolerance from 0.5 % to 100 %, and Supplementary Table 13 counts mismatches at 2–50 %.
- **GR (growth-rate ratio)**: projected growth rate / observed growth rate (`slope_fut / slope_obs`; Theil–Sen slopes of the urban land fraction, observed 2010–2020, projected 2020–2050) — ~1 = aligned
- **6-product canonical subset**: `[C3S, GHSL, GISA, GISD30, GLCFCS, WSF_1985_2015]` — used for observed-fraction aggregations across most main figures
- **Country sets** (`urban_land_projections.country_sets`): main analysis set, N = 177 (column `in_main_set`; `load_canonical_countries("B")`): World Bank member states with an observed 2018–2020 baseline above 0.01% and a positive projected 2020 urban land fraction. Full coverage set, N = 196 (column `in_full_coverage_set`; option `"A"`): every country with that baseline and projection, without the membership filter. Two alternative sets for Supplementary Fig. 10: World Bank income classification, N = 191 (option `"C"`), and UN-member approximation, N = 181 (option `"D"`). Supplementary Fig. 10 letters the first two the other way round (A = main analysis set, B = full coverage set).
