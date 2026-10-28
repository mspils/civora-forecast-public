# gems-dk workspace

Groundwater-level (GWL) projects that share one data store. They live in a single uv
workspace, with one package per project so that each can move to its own repository
later.

| package | what it is |
|---|---|
| [packages/gwl-data](packages/gwl-data/README.md) | data layer: downloads, harmonisation, QC, ERA5/ECMWF weather, and `gwl_data.paths` (where `dataset/` and `logs/` are) |
| [packages/gwl-forecast](packages/gwl-forecast/README.md) | GWL forecasting and transfer evaluation (TFT etc. on forecastlib), pastas baselines |
| [packages/gwl-dist](packages/gwl-dist/README.md) | long-run GWL distributions from short records (import name `civica`) |
| [apps/civica-dashboard](apps/civica-dashboard/README.md) | weekly forecasts, alerts and a dashboard for selected wells (import name `civica_forecasting`) |
| [studies/poster](studies/poster/PLAN.md) | the finished Husum forecasting poster (archive: scripts, configs, results) |

Each package keeps its notebooks in its own `notebooks/` folder. A notebook's first
cell switches to the project root, so the relative paths in it work. Notebooks that
no longer run are in [archive/](archive/README.md).

Dependencies point downwards only: the dashboard and the poster use
`gwl-forecast`, which uses `gwl-data`; `civica` uses `gwl-data` only.

## Setup

```bash
uv sync --all-extras
```

The devcontainer does this on creation and bind-mounts the shared stores at
`dataset/` and `logs/`. Run commands from the repository root: the configs use
paths relative to it.
