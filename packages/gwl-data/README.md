# gwl-data

The data layer of the groundwater-level projects. It downloads the raw
sources, harmonises them into the shared GEMS layout (one `dynamic/<ts_id>.csv`
per well plus one static-feature CSV per source) and joins them with ERA5 /
ECMWF weather. The forecasting core, the `civica` distribution project and
the civica dashboard all read from this package.

## Where the data lives

`gwl_data.paths` is the only place that knows. The devcontainer bind-mounts the
shared NFS stores at `<project>/dataset` and `<project>/logs`. The project root
is found by walking up from the working directory to the first folder holding
`dataset/`, so code runs from any subfolder. Set `GEMS_DATA_ROOT` or
`GEMS_LOGS_ROOT` to point elsewhere.

| constant | location |
|---|---|
| `DK_ROOT` | `dataset/denmark_data` (gems-dk, `DK_` ids) |
| `GER_ROOT` | `dataset/GEMS-GER_data` (GEMS-GER, `MW_` ids) |
| `HUS_ROOT` | `dataset/groundwater/husum` (`HUS_` ids) |
| `ODENSE_ROOT` | `dataset/groundwater/odense` |
| `ERA5_DIR`, `ERA5_MONTHLY_DIR`, `ERA5_ZARR` | ERA5 over Denmark: yearly CDS files, monthly ARCO top-ups, both merged into Zarr |
| `ECMWF_FORECAST_DIR` | ECMWF seasonal ensembles |

`gwl_data.schema` holds the static-feature columns shared by every source
(`COLS_REAL`, `COLS_CAT`, `INCORRECT_COLS`).

## Modules

Every script runs as `python -m gwl_data.<module>`.

**Sources and static features**

- **`denmark_static_features`**: builds the DK static feature table. It
  downloads well locations and GWL through the WatsonC API client
  (`WatsonCAPI`), then adds DEM terrain features computed with SAGA GIS (slope,
  aspect, curvature, TRI, flow accumulation, ...), CORINE land cover,
  groundwater recharge, HYSOG soil and MOHP stream-distance features.
- **`station_filter`**: keeps groundwater boreholes on the DVR90 datum and drops
  streams, lakes and wetlands from the WatsonC location table.
- **`mohp_dk`**: Macro-scale Overland Height Profile features
  (`compute_mohp`), the distance to the nearest stream and watershed divide for
  each Strahler order.
- **`husum_harmonize`**: builds the Husum transfer target. It merges GWL (with
  the logger extension) and pumping records into the DK/GER schema and writes
  `static/husum_static.csv` and `dynamic/HUS_*.csv`. `husum_qc` holds the
  evidence for its cleaning decisions.
- **`odense_download`**: hourly GWL for the five Odense sensors plus hourly DMI
  rain.

**Weather**

- **`era5_download`**: ERA5 daily statistics for the DK bounding box from the
  Copernicus CDS, one request per (variable, statistic, year). Config:
  `gwl_data/configs/era5.yaml`.
- **`era5_arco`**: the same ERA5, one month at a time, from the public
  ARCO-ERA5 Zarr on Google Cloud. Use it to top up recent weeks.
- **`era5_zarr`**: one appendable Zarr store merging both directories
  (`build`, `sync`), plus `open_era5` for readers.
- **`extract_era5_to_stations`**: samples the ERA5 grids at each DK well, derives
  relative humidity and writes `dynamic/DK_*.csv`.
- **`forecast_download`**: ECMWF seasonal-forecast ensembles from CDS, the real
  forecast weather used at evaluation time. Config:
  `gwl_data/configs/forecast_download.yaml`.

**QC**

- **`detect_outliers`**: flags GWL outliers per well with five methods combined
  by a voting threshold, and writes cleaned copies.
