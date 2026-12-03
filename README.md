# urban-land-projections

Code for the paper "Global projections underestimate urban expansion in lower-income countries"
(manuscript submitted).

The code compares satellite-observed urban land with SSP-based urban land projections for each
country, on a 1 km global grid, and produces the figures, tables and Supplementary Data of the paper.

## Requirements

Python 3.13 and conda:

```bash
conda env create -f env/environment.yml
conda activate urban-land-projections
pip install -e .
```

## System requirements

- Tested on Linux (x86-64) with the conda-forge environment pinned in `env/environment.lock.yml`
  (Python 3.13.18, GDAL 3.13.3, rasterio 1.5.2, NumPy 2.5.4, pandas 3.1.1). Other systems are not tested.
- The results in the paper were produced on Linux with Python 3.13.5, GDAL 3.11.5, rasterio 1.4.4,
  NumPy 2.2.6 and pandas 2.3.1.
- The default run needs no special hardware. The full run needs the raw 1 km rasters (about 300 GB) and
  memory that grows with `PIPELINE_WORKERS` (see `run_all.sh`).
- A complete default run ends with `=== Done: 48 step(s) passed, stages 06-09 ===`. A failing step stops
  the run; `06_country_table/05_main_text_numbers.py` fails if the headline country counts differ from
  `HEADLINE_GATE` in `src/urban_land_projections/pipeline_config.py`.

## Data

The derived data (about 60 MB) will be deposited on Zenodo at publication. Until then, the archive
`urban_land_projections_derived_v7.tar.gz` is shared on Google Drive
(https://drive.google.com/file/d/1ZaDS3nY9LAUufUjfNXbUMVDFiCnntu-J/view?usp=sharing); the Zenodo record replaces this link at
publication. Download, check and unpack it into `data/`:

```bash
curl -L -o urban_land_projections_derived_v7.tar.gz \
  "https://drive.usercontent.google.com/download?id=1ZaDS3nY9LAUufUjfNXbUMVDFiCnntu-J&export=download&confirm=t"
sha256sum urban_land_projections_derived_v7.tar.gz
# 41d336a2a372e12b10802c163795f6c21fb0d11b3a8d50e923bf87e2ba4ba0dc
tar -xzf urban_land_projections_derived_v7.tar.gz -C data
bash fetch_data.sh --verify data
```

The raw 1 km satellite and projection rasters are not redistributed. Their sources are listed in
`01_download/DATA_SOURCES.md`.

## Usage

```bash
bash run_all.sh          # stages 06-09 from the derived data
bash run_all.sh --full   # stages 02-09 from the raw 1 km rasters (see 01_download/RUNBOOK.md)
python -m pytest -q      # tests
```

Outputs are written to `data/derived/`.

## Structure

| Folder | Content |
|---|---|
| `01_download/` | Download and harmonization of the raw data (run by hand) |
| `02_groupings/` | Country income, urbanization-stage and climate groups |
| `03_country_series/` | Observed and projected urban land series per country |
| `04_independent_evidence/` | Night-time lights and built form per country |
| `05_country_comparison/` | Projection–observation comparison per country |
| `06_country_table/` | Country table and summary numbers |
| `07_figures/` | Main, Extended Data and Supplementary figures |
| `08_tables/` | Supplementary Tables |
| `09_supplementary_data/` | Supplementary Data workbooks |
| `src/urban_land_projections/` | Shared configuration and utilities |

More detail: `docs/PIPELINE.md`, `docs/FIGURE_INDEX.md`, `docs/ST_TABLES.md`.

## License

Code: MIT (`LICENSE`). Data: CC-BY-4.0 (`LICENSE-DATA`).
