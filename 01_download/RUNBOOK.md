# RUNBOOK — acquiring & harmonizing the raw inputs (external reproducer)

This is the run order for rebuilding the 1 km (1/120° ≈ 0.008333°, EPSG:4326)
intermediates from the original providers. **Most likely you do not need this.**
The derived archive on Zenodo already contains every figure input. Use the
shortcut in §3, then `bash run_all.sh`. Follow §0–§2 only if
you really have to regenerate the rasters from scratch.

All commands are run from the repository root unless noted. See `README.md` for
the prerequisites summary and `DATA_SOURCES.md` for every source DOI/URL,
version, and license.

---

## 0. Accounts & tokens to get first

The raw inputs come from several providers. Each script reads its credential
from an environment variable (never a committed literal).

| # | Provider | Needed by | How |
|---|----------|-----------|-----|
| 1 | Google Earth Engine + a cloud project (+ Drive API) | `01_gee_export_10m`–`03_gee_export_100m_300m` notebooks | Enable EE and set `ee.Initialize(project="ee-YOUR-PROJECT")` to **your** project id (`01_gee_export_10m` also runs `ee.Authenticate()`; the other two authenticate through `geemap.ee_initialize()` when Initialize fails) |
| 2 | NASA Earthdata token | `13_viirs_download` (VIIRS Black Marble NTL) | Register at urs.earthdata.nasa.gov, make a token, `export EARTHDATA_TOKEN=<tok>` |
| 3 | Copernicus CLMS | EU Urban Atlas (validation only): bulk archives for `10_urban_atlas_to_1km` and `11_urban_atlas_class_areas` | Register at land.copernicus.eu |
| 4 | (none) | `08_nlcd_download` NLCD, `16_un_wpp_population` UN WPP, WB boundaries, Köppen-Geiger | Direct public download |

Also decide where the data live on your machine. Every script resolves its
paths from two roots:

- `PROJ_DATA_ROOT` (`DATA_ROOT` in `urban_land_projections.pipeline_config`, default
  `data/inputs/`): the harmonized 1 km rasters and input tables that the
  harmonization steps write and stages 02–09 read.
- `PROJ_RAW_DATA_ROOT` (the raw-data root, default: the parent of
  `PROJ_DATA_ROOT`, i.e. `data/` in this repository): the tree that the
  downloads and Earth Engine exports go into and that the harmonization steps
  read.

```bash
export PROJ_DATA_ROOT=/your/processed/root      # harmonized 1 km outputs
export PROJ_RAW_DATA_ROOT=/your/raw/root        # raw downloads and GEE exports
```

Folders under the raw-data root (command-line options override them where the
script has one; `NLCD_DIR` overrides the NLCD folder of `08_nlcd_download` and
`09_nlcd_to_1km`):

| Folder | Filled by | Read by |
|---|---|---|
| `06_GEE_export/UrbanFrac_Fixed/` | the Drive folders of §1 | `04_merge_satellite_tiles` (writes `06_Data4Analysis/`) |
| `02_Projection/<Author_Year>/` | projection downloads (projection note in §2) | `06_projection_stacks` (`--root`), `07_huang_stack` |
| `12_Auxdata/08_NLCD/` | `08_nlcd_download` | `09_nlcd_to_1km` |
| `12_Auxdata/11_UrbanAtlas/Results/` | Urban Atlas archives (Urban Atlas note in §2) | `10_urban_atlas_to_1km`, `11_urban_atlas_class_areas` (which looks under `PROJ_DATA_ROOT` and its parent instead; `--ua-dir` overrides) |
| `12_Auxdata/12_CLCD/extracted/` | CLCD download | `12_clcd_to_1km` |
| `12_NTL/VNP46A4/`, `12_NTL/VNP46A3/` | `13_viirs_download` | `14_viirs_annual_to_1km`, `15_viirs_monthly_to_1km` (`--h5-root`) |
| `12_Auxdata/04_WSF_building/` | WSF3D download | `18_wsf3d_to_1km` (`--wsf-root`) |
| `12_Auxdata/09_Population/UN_WPP/` (under `PROJ_DATA_ROOT`) | UN WPP 2024 download (`WPP2024_TotalPopulationBySex.csv.gz`) | `16_un_wpp_population` |

---

## 1. Earth Engine export → Drive → local

Run the notebooks in Colab or Jupyter (`01_gee_export_10m` calls `ee.Authenticate()`; the other two authenticate through `geemap.ee_initialize()`).
They tile the global layers and `Export.image.toDrive(...)` to your Google Drive.
The export cells start tasks only when `RUN_EXPORTS = True`, which you set in the
first cell of each notebook (the default `False` runs everything else without
launching exports).
**Download the resulting Drive folders into `$PROJ_RAW_DATA_ROOT/06_GEE_export/UrbanFrac_Fixed/`** before §2.

| Notebook | Exports (native res) |
|----------|----------------------|
| `01_gee_export_10m.ipynb` | ESA WorldCover 2021, FROM-GLC10 2017 (10 m). WSF 2015/2019 and ESRI are inventory only and have no export here (`DATA_SOURCES.md`) |
| `02_gee_export_30m.ipynb` | GISA, GISD30, GLC-FCS30D, WSF Evolution (30 m) |
| `03_gee_export_100m_300m.ipynb` | CGLS-LC100 (100 m), GHSL GHS-BUILT-S R2023A (100 m), C3S (300 m) |

FROM-GLC10 (2017): the impervious class (80) of the FROM-GLC10 10 m map,
averaged onto the fixed 1/120° grid in Earth Engine (`01_gee_export_10m`, FROM-GLC10 cell)
and merged by `04_merge_satellite_tiles` into `GLC10_1km_2017_2017.tif`.

The paper's projection inputs are *not* built here: see `06_projection_stacks` / `07_huang_stack` in §2
and the projection note below.

---

## 2. Harmonize to the 1 km template (`04_merge_satellite_tiles`–`18_wsf3d_to_1km`)

Run in number order; `05_template_grid` writes the template grid that the later steps read. Each one reads the raw/exported inputs and writes 1/120°
EPSG:4326 GeoTIFFs (satellite as int 0–10000 = fraction × 10000) or auxiliary
CSVs. Most need only `python 01_download/NN_*.py`; the SLURM-oriented ones accept
`--year`/`--all-years` (see each file's header).

| Step | What it does |
|------|--------------|
| `04_merge_satellite_tiles.py` | Merge per-tile GEE exports → per-product mosaics. A folder with a duplicate download (`name (1).tif`), two tiles with the same extent, or tiles whose band count, data type or band descriptions differ is reported as `FAILED (not merged)`; the other folders continue, and the script then exits with status 1 and names the failed folders; remove such files from the downloaded folder and rerun. It writes the mosaics (`<PRODUCT>_1km_<first>_<last>.tif`) to `$PROJ_RAW_DATA_ROOT/06_Data4Analysis/`; move the satellite ones to `$PROJ_DATA_ROOT/01_Current/`, where `05_template_grid` and every later step read them (`09_nlcd_to_1km` writes NLCD there directly) |
| `05_template_grid.py` | Run right after moving the `04_merge_satellite_tiles` mosaics. Checks that `01_Current/WorldCover_1km_2021_2021.tif` is the project grid (EPSG:4326, 1/120° cells, 43201 × 19201 from 180° W, 80° N; a mosaic missing an edge tile stops it), copies it byte for byte to `Ref_WorldCover_1km_2021_2021.tif`, the template grid of every later step (`pipeline_config.TEMPLATE_TIF`), and writes `00_Grid/PixelArea_km2_WorldCover_1km_4326.tif`, the cell area in km² on a sphere (the cell areas that weight the `02_urban_land_by_country` trajectories), which `01_night_lights_annual` and `02_night_lights_monthly` read. Each output is renamed into place only when complete; existing outputs are kept when they match and stop the run when they do not; `--force` rewrites both |
| `06_projection_stacks.py` | Projection families CHEN, GAO, HE, HOU, LI, ZHANG: raw DOI downloads → 1 km SSP stacks (`02_Future/`); nearest for binary/categorical encodings, bilinear/identity for fractions. Reads only the folders in `SOURCE_FOLDERS` (one per family) and stops on two files for one family, SSP, RCP and year. GAO is converted from Gao's fraction of land area to a whole-cell fraction with Gao's `land_area_km2` layer (stack tagged `FRACTION_OF`); `02_urban_land_by_country` refuses a GAO stack without that tag |
| `07_huang_stack.py` | Stack HUANG raw `urban-ssp{1..5}.tif` → 1 km template |
| `08_nlcd_download.sh` | Download Annual NLCD 1999–2024 from MRLC (`NLCD_DIR`) |
| `09_nlcd_to_1km.py` | NLCD 30 m Albers → 1 km urban land fraction (US validation) |
| `10_urban_atlas_to_1km.py` | Urban Atlas yearly archives → 1 km urban land fraction `14_UrbanAtlas/UA_1km_{2012,2018,2021}.tif` (validation, ED 6 / SI 3); see the Urban Atlas note below |
| `11_urban_atlas_class_areas.py` | Urban Atlas 2018 archive → area of every land-use class in a systematic sample of 39 FUAs, `14_UrbanAtlas/urban_atlas_class_areas_2018.csv` (deposited; read by `08_tables/16_methods_urban_atlas_scenarios.py` for the Supplementary Methods definition checks) |
| `12_clcd_to_1km.py` | China CLCD 30 m → 1 km (validation) |
| `13_viirs_download.py` | Download the VIIRS Black Marble H5 tiles one year per call, e.g. `python 01_download/13_viirs_download.py -s https://ladsweb.modaps.eosdis.nasa.gov/archive/allData/5200/VNP46A4/2014 -d ${PROJ_RAW_DATA_ROOT:?}/12_NTL/VNP46A4/2014` (the token comes from `$EARTHDATA_TOKEN`). `-d` receives the contents of `-s`, so this gives the `<year>/<doy>/*.h5` layout the two converters below read. A rerun keeps finished files and downloads again any file whose size differs from the listing. The deposited tables use VNP46A4 2014–2024 (`01_night_lights_annual`) and VNP46A3 January 2017 – December 2024 (`02_night_lights_monthly`; same call with `VNP46A3/<year>`) |
| `14_viirs_annual_to_1km.py` | VNP46A4 H5 tiles (`$PROJ_RAW_DATA_ROOT/12_NTL/VNP46A4/<year>/001/`, `--h5-root`) → one 1 km raster per year on the template grid, `04_NTL/VNP46A4/AllAngle_Snow_Free/VNP46A4_<year>_D001__AllAngle_Composite_Snow_Free__toTemplate_average.tif` (`pipeline_config.NTL_ANNUAL_DIR`, read by `01_night_lights_annual`). Each cell is the mean of its valid subpixels; the HDF fill value −999.9 is left out. Existing rasters are kept unless `--force`; a tile that cannot be read stops the run with a non-zero exit, and that year is not written. Options `--out-dir`, `--tile-dir`, `--template`, `--years`, `--workers`, `--force` |
| `15_viirs_monthly_to_1km.py` | The same for the VNP46A3 monthly tiles (`$PROJ_RAW_DATA_ROOT/12_NTL/VNP46A3/<year>/<doy>/`) → `04_NTL/VNP46A3/AllAngle_Snow_Free_1km_monthly/VNP46A3_<YYYYMMDD>__AllAngle_Composite_Snow_Free__toTemplate_average.tif`, named by the month's start date (`pipeline_config.NTL_MONTHLY_DIR`, read by `02_night_lights_monthly`); `--periods` picks months by their DOY folder; the same keep / `--force` / stop-on-failure rules |
| `16_un_wpp_population.py` | UN WPP 2024 CSV → per-country 2020/2050 population |
| `17_wb_boundaries.py` | World Bank ADM0 boundaries: copies `WB_GAD_ADM0.*` into `03_Boundary_data/01_WorldBank/World Bank Official Boundaries - Admin 0/` and repairs the seven double-encoded names of the published .dbf (`--src`, `--dst`; `--check <dbf>` reports any left). `02_urban_land_by_country` stops when its cache holds double-encoded names. `17_wb_boundaries` handles Admin 0 only: put the ADM1 and ADM2 shapefiles (`WB_GAD_ADM1.*`, `WB_GAD_ADM2.*`) into `03_Boundary_data/01_WorldBank/World Bank Official Boundaries - Admin 1/` and `- Admin 2/`, where `02_urban_land_by_country` reads them for the ADM1 and ADM2 series |
| `18_wsf3d_to_1km.py` | WSF3D V02 (2.8″, about 90 m) → 1 km built-up fraction (0–1), height (m) and volume density (m³ per m²) on the template grid. Reads `WSF3D_V02_{BuildingFraction,BuildingHeight,BuildingVolume}.tif` under `$PROJ_RAW_DATA_ROOT/12_Auxdata/04_WSF_building/` (`--wsf-root`) and writes to `$PROJ_DATA_ROOT/09_WSF_building/` (`--out-dir`; GDAL helpers in `wsf3d_gdal.py`). The country table that ED 5 / ST19 read, `04_independent_evidence/building_volume_by_country.csv`, is then built by `04_independent_evidence/03_building_volume.py` from these rasters and the `02_urban_land_by_country` ADM0 cache |

> **Projection inputs:** download the seven families from their DOIs
> (`DATA_SOURCES.md`) into `02_Projection/<Author_Year>/` (`Chen_2022`,
> `Gao_2021`, `He_2023`, `Hou_2022`, `Huang_2019`, `Li_2021`, `Zhang_2023`), then
> run `06_projection_stacks` (six families, `--use_ref --ref Ref_WorldCover_1km_2021_2021.tif`)
> and `07_huang_stack` (HUANG). The derived archive (§3) holds the ADM trajectories of all
> seven families, built from these stacks. NLCD / Urban Atlas /
> CLCD (`08_nlcd_download`–`12_clcd_to_1km`) are ground-truth **validation** references
> (ED 6 / SI 3), not core projection inputs.
>
> **Night-time light:** the 1 km rasters behind the deposited ED 3 / ST12
> tables were built with the two converters above (`14_viirs_annual_to_1km`,
> `15_viirs_monthly_to_1km`), which leave the fill value −999.9 out of each
> cell mean, from VNP46A4 and VNP46A3 tiles downloaded from LAADS on 10–11
> October 2026. The H5 tiles take about 46 GB per VNP46A4 year and 25–30 GB
> per VNP46A3 month; with little disk space, download one `<year>/<doy>`
> folder at a time (`13_viirs_download -s …/VNP46A3/2017/032 -d
> …/12_NTL/VNP46A3/2017/032`), convert it (`--years 2017 --periods 032`) and
> delete its H5 before the next. Existing rasters are kept; pass `--force` to
> rebuild them.
>
> **Urban Atlas:** download the yearly Europe-wide archives
> `UA_2012_3035_eu.zip`, `UA_2018_3035_eu.zip` and `UA_2021_3035_eu.zip` from the
> Copernicus Land Monitoring Service (bulk download; each holds the per-city
> land-use packages) into `$PROJ_RAW_DATA_ROOT/12_Auxdata/11_UrbanAtlas/Results/`
> (`UA_BASE` of `10_urban_atlas_to_1km`), and run `python 01_download/10_urban_atlas_to_1km.py
> --year <year>`. A city package that is corrupt in an archive can be replaced:
> put the re-downloaded city zips (same file names) in a folder and pass
> `--override-dir <folder>`. A city package that the archive lacks is added the same way
> with `--add-dir <folder>` (CLMS file names, unmodified); a name already in the
> archive or of another year is refused.
>
> **One RCP per SSP:** from the stacks, `02_urban_land_by_country` writes
> `urban_land_projected.csv` with one RCP per SSP for CHEN, HE and HOU (SSP1-2.6,
> SSP2-4.5, SSP3-7.0, SSP4-3.4, SSP5-8.5; `pipeline_config.SCENARIO_RCP`), which
> every main-analysis step reads, and `urban_land_projected_all_rcp.csv` with all 44
> family–RCP products, read only by the aggregation-rule sensitivity (source
> data for Supplementary Note 1, not a Supplementary Table;
> `08_tables/14_methods_ssp_aggregation.py`). The derived archive ships both
> tables.

---

## 3. Shortcut — skip §0–§2 entirely

```bash
ZENODO_RECORD=<id> bash fetch_data.sh   # ≈60 MB download (≈115 MB unpacked); reproduces all figures
```

This pulls the derived archive from Zenodo, unpacks it into `data/inputs/` and
`data/derived/` and verifies it against its `SHA256SUMS.txt` (it stops on a mismatch;
`bash fetch_data.sh --verify data` re-checks an unpacked tree before `run_all.sh`
rewrites `data/derived/`).
It needs the **Zenodo record id** (the number in `https://zenodo.org/records/<id>`),
which exists only after the archive is deposited at publication. Until the
`ZENODO_RECORD=YYYYYYY` default in `fetch_data.sh` is filled in, pass the id at
call time; without it the script stops with an error message.

Then run `bash run_all.sh` (it reads `./data/inputs` and `./data/derived`).
