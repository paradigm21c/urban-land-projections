# 01_download — raw-data acquisition (author-run)

These scripts get the raw third-party rasters/tables and harmonize them to the
project's common 1 km (1/120° ≈ 0.008333°, EPSG:4326) grid.

> **If you only want to reproduce the results, you do not need any of this.** The
> derived-data archive on Zenodo already contains every figure input. Run
> `ZENODO_RECORD=<id> bash fetch_data.sh` (see "Shortcut" below), then `bash run_all.sh`. This
> directory is only for rebuilding the 1 km intermediates from the original
> providers.

For a step-by-step walkthrough aimed at an external reproducer, see
**`RUNBOOK.md`** in this folder.

## 0. Before you start — accounts & tokens you need

Getting the raw inputs needs free accounts with several data providers. Get
these first. The scripts read every credential from an environment variable and
do not store any in the repo.

1. **Google Earth Engine** (notebooks `01_gee_export_10m`–`03_gee_export_100m_300m`): a Google account with
   Earth Engine enabled and your own cloud project. `01_gee_export_10m` calls
   `ee.Authenticate()` (interactive, opens a browser) and then
   `ee.Initialize(project="ee-YOUR-PROJECT")`; `02_gee_export_30m` and
   `03_gee_export_100m_300m` call `ee.Initialize(project="ee-YOUR-PROJECT")` and,
   if that fails, `geemap.ee_initialize()` (which authenticates). Replace `ee-YOUR-PROJECT` with
   your own project id. Exports go to your Google Drive, so enable the Drive API
   on that project too. `geemap` is not in `env/`; install it (`pip install geemap`) if your
   notebook environment lacks it.
2. **NASA Earthdata** (`13_viirs_download`, VIIRS Black Marble NTL): register at
   <https://urs.earthdata.nasa.gov/>, generate a token at
   <https://urs.earthdata.nasa.gov/profile>, then
   `export EARTHDATA_TOKEN=<your token>`.
3. **Copernicus Land Monitoring Service / CDSE** (EU Urban Atlas, used for
   validation only): register at <https://land.copernicus.eu/>. The ED 6 / SI 3
   route is a bulk download of the yearly Europe-wide archives (see
   `RUNBOOK.md`).
4. **No account needed** for MRLC/NLCD (`08_nlcd_download`), UN WPP (`16_un_wpp_population`), World Bank
   boundaries, or Köppen-Geiger. These are direct public downloads, but you still
   have to fetch some of them by hand (see `RUNBOOK.md`).

Credentials are read via `os.environ` only — never commit a token, and rotate
any token immediately if it is ever exposed (see the header of
`13_viirs_download.py`).

## Paths

The scripts resolve their paths from two environment variables:
`PROJ_DATA_ROOT` (harmonized 1 km outputs, default `data/inputs/`) and
`PROJ_RAW_DATA_ROOT` (raw downloads and Earth Engine exports, default: the
parent of `PROJ_DATA_ROOT`). `RUNBOOK.md` §0 lists the folders each script
reads under them.

## Steps

1. **GEE export** (`01_gee_export_10m`–`03_gee_export_100m_300m.ipynb`): tile and export the raw
   satellite products from Google Earth Engine to Drive (10 m: WorldCover,
   FROM-GLC10; 30 m: GISA, GISD30, GLC-FCS30D, WSF Evolution; 100 m: CGLS-LC100,
   GHSL; 300 m: C3S; `RUNBOOK.md` §1), then copy the Drive folder to local. Cell outputs are
   stripped; set your own project as in step 0.1 above. The export cells run
   only after you set `RUN_EXPORTS = True` in the first cell.
2. **Harmonize to 1 km** (`04_merge_satellite_tiles`–`18_wsf3d_to_1km.py`; `wsf3d_gdal.py` is a helper of `18`): merge tiles,
   decode/rescale, and regrid every product to the common 1/120° grid, and
   extract the auxiliary tables (UN WPP via `16_un_wpp_population.py`).
   `04_merge_satellite_tiles` writes its mosaics to `$PROJ_RAW_DATA_ROOT/06_Data4Analysis/`; move
   the satellite ones to `$PROJ_DATA_ROOT/01_Current/`, then run
   `05_template_grid.py`, which writes the template grid
   (`Ref_WorldCover_1km_2021_2021.tif`) and the cell-area raster that the later
   steps read. The ED 3 night-time-light inputs are 1 km VNP46A4 annual and
   VNP46A3 monthly rasters, read by `01_night_lights_annual` / `02_night_lights_monthly`;
   `14_viirs_annual_to_1km.py` and `15_viirs_monthly_to_1km.py` build them
   from the H5 tiles that `13_viirs_download` downloads.

## Shortcut

```bash
ZENODO_RECORD=<id> bash fetch_data.sh   # ≈60 MB download (≈115 MB unpacked), reproduces all figures + headline numbers
```

`fetch_data.sh` downloads the derived archive from Zenodo. The script needs the
**Zenodo record id**, which does not exist until the archive is deposited at
publication. Pass it at call time (as above) or edit the `ZENODO_RECORD`
default; while that default is the `YYYYYYY` placeholder, a call without the id
stops with an error message. The id is the number in the published Zenodo URL
`https://zenodo.org/records/<id>`.

See `DATA_SOURCES.md` for the provenance, versions, licenses, and DOIs of each
raw source.
