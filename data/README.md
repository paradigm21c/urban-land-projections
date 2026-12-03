# Data

Code reads from this directory. In git it holds only this file and `static/`;
fill `inputs/` and `derived/` from Zenodo.

```
ZENODO_RECORD=<id> bash fetch_data.sh   # ≈60 MB download (≈115 MB unpacked), reproduces all figures
```

Until the Zenodo deposit at publication, the same archive is shared on Google Drive
(https://drive.google.com/file/d/1ZaDS3nY9LAUufUjfNXbUMVDFiCnntu-J/view?usp=sharing); the root README gives the download command.

The raw 1 km rasters are not deposited; `01_download/DATA_SOURCES.md` lists their sources.

| Dir | Content | Source |
|---|---|---|
| `inputs/` | input tables the analysis reads (`PROJ_DATA_ROOT`); for a full run also the harmonized 1 km rasters (`00_Grid/`, `01_Current/`, `02_Future/`, ...) | Zenodo (DOI added at publication); rasters: third-party DOIs, see `01_download/DATA_SOURCES.md` |
| `derived/` | outputs of stages 02–09, one folder per stage (`PROJ_OUT_ROOT`), except the rendered figures: `07_figures/` ships only `source_data/`, and `run_all.sh` renders the figures | Zenodo (DOI added at publication) |
| `static/` | small hand-curated inputs: ST10/ST11/ST23 inventories, table captions, WUP 2025 urban shares | tracked in git |

## Post-unpack layout

```
data/inputs/03_Boundary_data/   World Bank ADM0 boundaries (names repaired by 01_download/17_wb_boundaries)
data/inputs/05_Grouping_data/   World Bank income and urban population tables
data/inputs/12_Auxdata/         UN WPP population
data/inputs/14_UrbanAtlas/      Urban Atlas class areas (01_download/11_urban_atlas_class_areas)
data/derived/02_groupings/ … 09_supplementary_data/   one folder per stage (06_country_table/country_table.csv)
data/SHA256SUMS.txt             checksums of every deposited file (bash fetch_data.sh --verify data)
data/BUNDLE_MANIFEST.tsv        every deposited file, its sha256 and the step that writes it
data/BUNDLE_VERSION
```

Point the pipeline elsewhere with `PROJ_DATA_ROOT` (inputs, default `./data/inputs`)
and `PROJ_OUT_ROOT` (outputs, default `./data/derived`).

The numbered folder names under `inputs/` mirror the data tree that the
`01_download/` scripts write: their numbers are folder ids of that tree, not a
run order. Folders named by a data publisher (for example `World Bank Official
Boundaries - Admin 0/`) keep the name they were downloaded with.

`bash fetch_data.sh --verify data` checks the deposited state against
`SHA256SUMS.txt`. Run it before `run_all.sh`, which rewrites `derived/` in
place; after a run the check reports mismatches.

## ESRI rows (inventory only)

`03_country_series/ADM0/urban_land_observed.csv` keeps the ESRI 10 m rows
because the pipeline extracts every satellite product. ESRI is listed for
inventory only: its estimates are about twice the ensemble median
(Supplementary Table 10), no figure, table or headline number uses it, and its
1 km layer also loses built fraction along the edges of the 10 m grid zones
(`01_download/DATA_SOURCES.md`). The per-product copies of the series
(`observed_by_product/`, `projected_by_product/`, written by
`03_country_series/02_urban_land_by_country.py`) are not deposited: they repeat the
rows of the combined files and only stage 03 reads them.

`urban_land_observed.csv` also holds NLCD, the US-only reference (zero outside
the USA except border cells in Canada and Mexico), while WSF 2015–2019 has no
country series (it is dropped at extraction).
