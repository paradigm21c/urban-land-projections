# Raw data sources (linked, not redeposited)

Provenance for the third-party raw inputs used by the full pipeline. These 1 km
rasters and tables (~300 GB total) are **not** redeposited; get them from the
original providers below. They are only needed to regenerate intermediates from
scratch. The derived data on Zenodo already contains all figure inputs.

The acquisition/harmonization scripts in `01_download/` need
provider accounts/credentials (see `01_download/README.md`). **Target paths below**
are given for the default input root `./data/inputs` (`PROJ_DATA_ROOT`); the
scripts read the raw downloads from `PROJ_RAW_DATA_ROOT` (`01_download/RUNBOOK.md`,
§0).

## Satellite urban/built-up products (11)

| Dataset | Version | License | Source URL / DOI | Target path |
|---|---|---|---|---|
| C3S Land Cover | C3S LC v2.0.7cds (1992–2015) and v2.1.1 (2016–2022) | Copernicus / CDS | doi:10.24381/cds.006f2c9a | `data/inputs/01_Current/C3S_1km_1992_2023.tif` (the export requests 1992–2023; its 2023 band is empty because the CDS record ends in 2022, and the pipeline reads 2000–2022) |
| GHSL (built-up surface) | GHS-BUILT-S R2023A | EC JRC (CC-BY-4.0) | doi:10.2905/9F06F36F-4B11-47EC-ABB0-4F8B7B1D72EA (data; GHSL data package 2023 report doi:10.2760/098587) | `data/inputs/01_Current/GHSL_1km_1975_2030.tif` |
| GISA | GISA-new (30 m, 1972–2021) | as published (CC-BY-4.0) | doi:10.5281/zenodo.14848113 (data; Ren et al. 2025, doi:10.1016/j.isprsjprs.2024.12.023) | `data/inputs/01_Current/GISA_1km_1972_2021.tif` |
| GISD30 | GISD30 v1 | as published | data doi:10.5281/zenodo.5220816; paper doi:10.5194/essd-14-1831-2022 | `data/inputs/01_Current/GISD30_1km_1985_2020.tif` |
| GLC_FCS30D | GLC_FCS30D (30 m, 1985–2022) | as published | doi:10.5281/zenodo.8239305 (Zhang et al. 2024, ESSD, doi:10.5194/essd-16-1353-2024) | `data/inputs/01_Current/GLCFCS_1km_1985_2022.tif` |
| ESRI Land Cover | Impact Observatory/Esri 10 m Annual LULC (9-class), 2017–2024 | CC-BY-4.0 | https://registry.opendata.aws/io-lulc (no dataset DOI); Karra et al. 2021, doi:10.1109/IGARSS47720.2021.9553499 | `data/inputs/01_Current/ESRI_1km_2017_2024.tif` |
| FROM-GLC10 | FROM-GLC10 (2017, 10 m Sentinel-2) | Gong et al. 2019 (Tsinghua) | no dataset DOI; Gong et al. 2019, doi:10.1016/j.scib.2019.03.002; read as Earth Engine asset `projects/sat-io/open-datasets/FROM-GLC10` | `data/inputs/01_Current/GLC10_1km_2017_2017.tif` |
| Copernicus Global Land Cover | CGLS-LC100 Collection 3 (V3.0.1), epochs 2015–2019 | CC-BY-4.0 | 2015 doi:10.5281/zenodo.3939038; 2016 doi:10.5281/zenodo.3518026; 2017 doi:10.5281/zenodo.3518036; 2018 doi:10.5281/zenodo.3518038; 2019 doi:10.5281/zenodo.3939050 | `data/inputs/01_Current/LC100_1km_2015_2019.tif` |
| ESA WorldCover | WorldCover v200 (2021) | CC-BY-4.0 | doi:10.5281/zenodo.7254221 | `data/inputs/01_Current/WorldCover_1km_2021_2021.tif` |
| WSF (World Settlement Footprint) | WSF Evolution 1985–2015 | DLR (CC-BY-4.0) | https://geoservice.dlr.de/web/datasets/wsf_evo (Marconcini et al. 2021, GI_Forum, doi:10.1553/giscience2021_01_s33) | `data/inputs/01_Current/WSF_1km_1985_2015.tif` |

> WSF 2015–2019 is the DLR WSF 2015 and WSF 2019 10 m settlement masks
> (WSF 2015: Sentinel-1 and Landsat-8, Marconcini et al. 2020, Sci. Data,
> doi:10.1038/s41597-020-00580-5, data doi:10.6084/m9.figshare.10048412;
> WSF 2019: Sentinel-1 and Sentinel-2, doi:10.15489/twg5xsnquw84),
> a 10 m product distinct from the 30 m WSF Evolution above. It is listed for
> inventory only (Supplementary Table 10); `01_download` has no WSF 2015–2019
> export. NLCD (US-only, validation reference for ED 6 / SI 3) is listed under
> auxiliary inputs.
>
> ESRI is listed for inventory only (Supplementary Table 10): its estimates are
> about twice the long-record ensemble median, no figure, table or headline number
> uses it, and Supplementary Figs 3 and 16 leave it out. The ESRI rows of the
> derived archive (`03_country_series/ADM0/`) come from a 1 km layer that also
> loses built fraction along the edges of the 10 m grid zones. `01_download`
> has no ESRI export.
>
> FROM-GLC10: the impervious class (80) of the FROM-GLC10 10 m map, averaged onto
> the 1 km grid in Earth Engine (`01_gee_export_10m`, FROM-GLC10 cell) and merged by `04_merge_satellite_tiles`.

## SSP-based urban land projection families (7)

| Dataset | Version | License | Source URL / DOI | Target path |
|---|---|---|---|---|
| CHEN | Zenodo record of 2021-03-05, `Global 7-land-types LULC projection dataset under SSPs-RCPs.zip` | CC-BY-4.0 | paper doi:10.1038/s41597-022-01208-6; data doi:10.5281/zenodo.4584775 | `data/inputs/02_Future/CHEN/` |
| GAO | Harvard Dataverse v1.0 (2021-11-04), the seven `GEOTIFF_UrbanFraction_1km_*_v1.zip`; converted from the fraction of land area to a whole-cell fraction with Gao's `land_area_km2` layer (`06_projection_stacks`) | CC0 1.0 (Dataverse) | paper doi:10.1038/s41597-021-01052-0; data doi:10.7910/DVN/0EGDOK (also distributed by NASA SEDAC, doi:10.7927/1z4r-ez63, the record the paper names) | `data/inputs/02_Future/GAO/` |
| HE | figshare v4 (2023-05-14) | CC-BY-4.0 | paper doi:10.5194/essd-15-3623-2023; data doi:10.6084/m9.figshare.20391117.v4 | `data/inputs/02_Future/HE/` |
| HOU | figshare v1 (2022-06-17), eight `RCP*-SSP*.zip` | CC-BY-4.0 | paper doi:10.1029/2021EF002628; data doi:10.6084/m9.figshare.20088368 | `data/inputs/02_Future/HOU/` |
| HUANG | figshare v1 (2019-11-19), `urban-ssp{1..5}.tif` | CC-BY-4.0 | paper doi:10.1088/1748-9326/ab4b71; data doi:10.6084/m9.figshare.7897010 | `data/inputs/02_Future/HUANG/` |
| LI | figshare v1 (2020-11-17) | CC-BY-4.0 | paper doi:10.1038/s43247-021-00273-w; data doi:10.6084/m9.figshare.9696218 | `data/inputs/02_Future/LI/` |
| ZHANG | figshare v1 (2023-09-26) | CC-BY-4.0 | paper doi:10.1038/s41597-023-02637-7; data doi:10.6084/m9.figshare.23542860 | `data/inputs/02_Future/ZHANG/` |

> Data DOIs: every file of our downloads matches its record by name and size,
> and one file per family also matches by checksum (md5 for HE, HUANG, LI and
> ZHANG; for CHEN, GAO and HOU, whose records give checksums only for zip
> archives, the CRC32 stored in the remote zip). GAO's files match the Harvard
> Dataverse copy; the NASA SEDAC record named in the paper lists its files only
> after an Earthdata login and is not compared.

## Auxiliary inputs

| Dataset | Version | License | Source URL / DOI | Target path |
|---|---|---|---|---|
| UN World Population Prospects | WPP 2024 Revision | UN (CC-BY-3.0 IGO) | https://population.un.org/wpp | `data/inputs/12_Auxdata/09_Population/UN_WPP/wpp2024_pop_2020_2050.csv` (included in the derived archive) |
| UN World Urbanization Prospects | WUP 2025 Revision (F15, national definitions) | UN (CC-BY-3.0 IGO) | https://population.un.org/wup | `data/static/wup2025_urban_pct_2050.csv` (shipped with the repo) |
| GHS-POP population grid | GHS-POP R2023A (30 arcsec, EPSG:4326) | EC JRC (CC-BY-4.0) | doi:10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE | `data/inputs/10_GHS_POP/` |
| VIIRS Black Marble (NTL, annual) | VNP46A4 v002 | NASA (open) | doi:10.5067/VIIRS/VNP46A4.002 | `data/inputs/04_NTL/VNP46A4/AllAngle_Snow_Free/` (1 km via `14_viirs_annual_to_1km.py`; read by `01_night_lights_annual`, ED 3 / ST12) |
| VIIRS Black Marble (NTL, monthly) | VNP46A3 v002 | NASA (open) | doi:10.5067/VIIRS/VNP46A3.002 | `data/inputs/04_NTL/VNP46A3/AllAngle_Snow_Free_1km_monthly/` (1 km via `15_viirs_monthly_to_1km.py`; read by `02_night_lights_monthly`) |
| Country night-time light change (comparison only) | Li et al. 2026, *Nature* 652, 379–386, Supplementary Table 3 (cumulative 2014–2022 radiance change by country) | publisher's terms (not redistributed) | doi:10.1038/s41586-026-10260-w (Supplementary Information) | `data/inputs/12_Auxdata/01_NTL/Li_2026/Zhu_SItable3.xlsx` (optional; ED 3 / ST12 comparison; the deposited `ed03_night_lights_li2026_comparison.csv` is used without it) |
| World Settlement Footprint 3D (built-up fraction, height, volume) | WSF3D V02, 2.8″ (about 90 m), released 2023-02-15 (DLR EOC Geoservice) | CC-BY-4.0 | Esch et al. 2022, Remote Sens. Environ. 270, 112877, doi:10.1016/j.rse.2021.112877; https://geoservice.dlr.de/web/datasets/wsf_3d | `data/inputs/09_WSF_building/` (1 km via `18_wsf3d_to_1km.py`; country table `04_independent_evidence/building_volume_by_country.csv`, ED 5 / ST19) |
| World Bank admin boundaries | WB official boundaries | World Bank terms | https://datacatalog.worldbank.org/search/dataset/0038272/World-Bank-Official-Boundaries | `data/inputs/03_Boundary_data/01_WorldBank/` (ADM0 names repaired by `17_wb_boundaries`, see Notes) |
| World Bank income / urbanization | WB income groups + urban % | World Bank terms | https://datacatalog.worldbank.org (income history `OGHIST.xlsx`: https://datacatalogfiles.worldbank.org/ddh-published/0037712/DR0090754/OGHIST.xlsx; the copy used is saved as `World_bank_OGHIST_2025_10_07.xlsx`) | `data/inputs/05_Grouping_data/01_WorldBank/` |
| Köppen-Geiger climate | Beck et al. 2023 maps, release of January 2026 (figshare v2), 1 km, 1991–2020 | CC-BY-4.0 | paper doi:10.1038/s41597-023-02549-6; data doi:10.6084/m9.figshare.21789074.v2 (`koppen_geiger_tif.zip`) | `data/inputs/11_KG_Climate/KG_1991_2020__1km.tif` = `1991_2020/koppen_geiger_0p00833333.tif` from the zip, renamed (native 1/120° grid; `02_climate_zones` reads it onto the template grid, nearest neighbour) |
| NLCD (US validation reference) | Annual NLCD Collection 1 (`*_CU_C1V1`), 1999–2024 | USGS (public domain) | doi:10.5066/P94UXNTS (data release ver. 1.1, June 2025); https://www.mrlc.gov | `data/inputs/01_Current/NLCD_1km_1999_2024.tif` |
| CLCD (China validation reference) | CLCD v1.0.5 (30 m annual, 1985–2025; files `CLCD_v01_<year>_albert.tif`) | Yang & Huang (CC-BY-4.0) | doi:10.5281/zenodo.18180184 | `data/inputs/15_CLCD/` (1 km via `12_clcd_to_1km`) |
| Copernicus Urban Atlas (Europe validation reference) | Urban Atlas 2012, 2018, 2021 (yearly Europe-wide archives `UA_{2012,2018,2021}_3035_eu.zip`, nested per-city land-use packages) | Copernicus (open) | 2012 doi:10.2909/debc1869-a4a2-4611-ae95-daeefce23490; 2018 doi:10.2909/9911fe21-57f6-46fb-ae26-d76e7bb6378f; 2021 doi:10.2909/05ae1ee1-e550-4e66-b74d-4926322d981a; https://land.copernicus.eu/en/products/urban-atlas (bulk download into `12_Auxdata/11_UrbanAtlas/Results/`, the `UA_BASE` folder of `10_urban_atlas_to_1km`) | `data/inputs/14_UrbanAtlas/UA_1km_{year}.tif` (1 km via `10_urban_atlas_to_1km`; ED 6 / SI 3) |
| Natural Earth (map basemap) | 110 m cultural vectors | Public domain | https://www.naturalearthdata.com | fetched at render time by `cartopy` (Figs. 2 and 5 map panels) |

> Köppen-Geiger: our `KG_1991_2020__1km.tif` has the size and CRC32 of
> `1991_2020/koppen_geiger_0p00833333.tif` in `koppen_geiger_tif.zip` of the
> January 2026 release (figshare 21789074 v2, which corrects a small
> calculation error). The file of the March 2024 release
> (v1) differs. Only the 1991–2020 map is read (climate grouping, `02_climate_zones`).

## Notes

- **World Bank ADM0 names**: the Admin 0 package (WB_GAD_ADM0, release of
  2025-06-16) stores seven names encoded twice in UTF-8 ("CÃ´te d'Ivoire" for
  Côte d'Ivoire; also São Tomé and Príncipe, Türkiye, Curaçao, Saint-Barthélemy
  and two Peñón territories). `17_wb_boundaries.py` copies the shapefile
  into the processed tree and repairs those values in the .dbf byte for byte; the
  other fields and the geometry are unchanged, and `02_urban_land_by_country` stops on
  double-encoded names.
- **Records cited**: GISA is the
  GISA-new time series (Earth Engine asset `projects/sat-io/open-datasets/GISA_1972_2021`),
  cited by its Zenodo record (doi:10.5281/zenodo.14848113); GISA 2.0 (doi:10.5281/zenodo.6476661)
  ends in 2019 and GISA-10m (doi:10.5281/zenodo.5791855) is a 10 m map of 2016, so neither is
  the file read. The asset's 1972 and 1978 layers come from GISA 1.0
  (doi:10.1007/s11430-020-9797-9); the analyses use 2000 onward. GLC_FCS30D is the 1985–2022
  series (asset `projects/sat-io/open-datasets/GLC-FCS30D`: the `five-years-map`
  collection for 1985, 1990 and 1995, `annual` from 2000), not the GLC_FCS30 map of
  2020 (doi:10.5194/essd-13-2753-2021). WSF Evolution has no dataset
  DOI; DLR gives Marconcini et al. 2021 (GI_Forum) as its reference, and the WSF 2015
  paper and figshare record belong to the 10 m WSF 2015 mask. FROM-GLC10 is Gong et al. 2019 (Science
  Bulletin, doi:10.1016/j.scib.2019.03.002); HE is He et al. 2023 (ESSD,
  doi:10.5194/essd-15-3623-2023). The two World Bank rows point to the WB Data
  Catalog (a JavaScript search portal; open it in a browser).
- **Dataset DOIs:** every input that has a dataset DOI is cited by
  it, matched to the asset the pipeline read (CGLS-LC100: one record per epoch; CLCD: v1.0.5,
  whose files equal ours by md5; the earlier record 10.5281/zenodo.4417810 is the 1990–2019
  v1.0.0). FROM-GLC10, the Impact Observatory/Esri land cover, WSF Evolution, WSF3D, the UN
  WPP 2024 / WUP 2025 tables, the World Bank data and Natural Earth have no dataset DOI, so
  their landing pages are given.
- All raster targets sit under `01_Current/` (satellite), `02_Future/<FAMILY>/`
  (projections), or numbered auxiliary subdirs, relative to `PROJ_DATA_ROOT`.
- **Harmonization-script coverage**: CHEN, GAO, HE, HOU, LI, ZHANG — raw DOI
  downloads stacked onto the 1/120° template by `06_projection_stacks.py`
  (GAO converted to a whole-cell fraction with Gao's `land_area_km2` layer);
  HUANG — `07_huang_stack.py`. The
  derived Zenodo archive holds ADM trajectories for all seven families.
- Satellite rasters are stored as integer 0–10000 (divide by 10000 for urban land
  fraction); projection families use heterogeneous encodings handled by
  `urban_land_projections.pipeline_utils.decode_future`.
