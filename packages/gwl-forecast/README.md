# gwl-forecast — groundwater level forecasting & transfer

Deep-learning forecasting of groundwater levels (GWL), built to test **transfer /
generalization**: train on wells from one region (or many regions jointly) and
evaluate on wells the model never saw — either **held-out wells** from the same
source (stand-ins for newly-instrumented sensors) or an **entirely different
source** (e.g. train on Germany, zero-shot evaluate on Husum, Denmark).

Model training/eval is built on top of a private, shared library,
[`forecastlib`](https://cau-git.rz.uni-kiel.de/inf/public/ag-tomforde/mspils/Time-Series-Library)
(`CustomDataModule`, `CustomLightningModule`, model zoo, metrics). This package supplies the
domain-specific data pipeline, dataset classes, and evaluation tooling on top of it.

## Data sources

| Source | ts_id prefix | Root | Static file | Notes |
|---|---|---|---|---|
| **gems-dk** (Denmark) | `DK_` | `dataset/denmark_data` | `static/static_features_dk.csv` | ERA5-driven weather, daily |
| **GEMS-GER** (Germany) | `MW_` | `dataset/GEMS-GER_data` | `static/static_features_MW_1toMW_3207.csv` | HYRAS/DWD/ERA5-driven weather, ~3200 wells, longest records (paper-grade) |
| **Husum** | `HUS_` | `dataset/groundwater/husum` | `static/husum_static.csv` | Small (~4 wells) local target site harmonized into the DK/ERA5 schema, used purely as a **transfer evaluation target** |

Each well's dynamic series lives in its own CSV (`dynamic/<prefix><id>.csv`, columns
`date`, `GWL`, weather variables). Static, per-well features (terrain, land cover,
hydrogeology) live in one CSV per source, joined by ts_id.

DK and GER use different raw column names for the same physical quantities (e.g. DK's
`total_precipitation_sum` vs GER's `HYRAS_pr`); `gwl_forecast.data` renames both into a shared
canonical vocabulary (`pr`, `tas`, `tasmax`, `evap_act`, `sm`, `sf`, ...) and harmonizes
units/sign (GER mm → ERA5-style meters, etc.) so a single model architecture and
`dynamic_cols` list works across sources, and joint/transfer training is possible.

## Pipeline overview

```
gwl_data (package)       → raw sources → per-source dynamic/static CSVs
gwl_forecast.data        → Dataset_GEMS family (per-well scaling, windowing, source registry)
gwl_forecast.module      → LightningModule_GEMS (Lightning wrapper, fine-tuning, per-member prediction)
gwl_forecast.callbacks   → GemsGerCallback (per-location metrics, real-forecast comparison)
gwl_forecast.evaluation  → rebuild a run's datasets, predict, score per well and per lead step
gwl-train                → training entrypoint (yaml-driven, iterates config combinations)
gwl-hyper                → Optuna hyperparameter search entrypoint
gwl-transfer-eval        → zero-/few-shot evaluation of a trained checkpoint on held-out / new wells
```

The `gwl-*` commands are console scripts installed with the package; each is
also `python -m gwl_forecast.cli.<name>` (`train`, `hyper`, `transfer_eval`,
`eval_trial`, `train_gemsger`).

### Data layer: `packages/gwl-data`

Builds the per-source dynamic/static CSVs consumed by `gwl_forecast.data`, and
owns where the data lives (`gwl_data.paths`). See
[../gwl-data/README.md](../gwl-data/README.md).

### `gwl_forecast.data` — `Dataset_GEMS` family

The core data-loading/windowing layer, built as a `torch.utils.data.Dataset`.

- **`Dataset_GEMS`** — single- or multi-source dataset. Loads static features (per
  source), fits categorical `LabelEncoder`s and a `StandardScaler` on the **union** of
  all sources (so encoded values / static scaling agree across DK/GER/Husum in joint
  training), then per well: reads the dynamic CSV, applies renames/unit harmonization,
  optional resampling (daily → weekly), splits chronologically into train/val/test
  (ratio- or date-based), and fits a **per-well `StandardScaler`** on the dynamic
  columns (so each well's own level/variance don't leak into others). Produces sliding
  windows `(seq_x, seq_y, seq_x_mark, seq_y_mark)` of `(seq_len, label_len, pred_len)`.
- **Held-out wells** (`args.holdout_wells`) simulate newly-instrumented sensors: their
  full series lands in the test split only (no train/val windows), though their
  scaler is still fit during the train pass — optionally on just the first
  `holdout_history_days` rows, for an honest "sensor installed N days ago" simulation.
- **Forecast covariates**: two flavours, controlled by `forecast_in_mark`.
  - *shift mode* (default): `evaporation_pred`/`precipitation_pred` = the measured
    value `ext_forecast_length` steps ahead (perfect-foresight baseline), appended to
    `seq_x`.
  - `forecast_in_mark: true`: the same columns are unshifted and folded onto
    `seq_x_mark`/`seq_y_mark` as known-future covariates instead — closer to how a
    real forecast would be consumed, and required for the real-forecast dataset below.
- **`Dataset_GEMS_Forecast`** — real-ECMWF-forecast variant. Each sample is keyed by
  `(s_begin, forecast_reference_time, ensemble_member)`; at `__getitem__` time the
  perfect-foresight weather is overwritten with the actual ECMWF ensemble forecast
  issued at that reference time, converted from cumulative to daily increments and
  matched to the well's nearest forecast grid cell. `perfect_view()` gives a
  member-collapsed companion set with injection skipped, so real-forecast skill and
  the shift-mode skill ceiling can be compared on **exactly the same** windows —
  isolating "cost of imperfect weather forecasts" from "choice of forecast origins".
- **`Dataset_GEMS_Combined`** — joins two or more sources (e.g. DK + GER) with
  encoders/scaler fit on the union, for joint training or transfer setups.
- **`DATASET_MODES`** registry — yaml's `dataset_mode:` string (`dk`, `ger`, `hus`,
  `combined`, `ger_hus`, `combined_hus`, and each source's `*_forecast` counterpart)
  maps to a pre-configured dataset dispatcher class (fixed per-source schema: file
  patterns, column names, coordinate CRS). `*_forecast` modes use shift-mode for
  *train* (so the full historical range still contributes to scaler fitting; ECMWF
  coverage starts only in 2013) and real ECMWF forecasts for val/test.
- **`sample_holdout`** / **`random_holdout_wells`** — deterministic (seed-based)
  sampling of a fraction of wells per source to hold out, shared across every yaml
  combination so different runs (e.g. a `seq_len` sweep) hold out the *same* wells.

### `gwl_forecast.module`

- **`LightningModule_GEMS`** — subclasses `forecastlib`'s `CustomLightningModule`.
  Because `Dataset_GEMS` already per-well-scales the dynamic data, the base class's
  scaler-based inverse-transform in `predict_step` would be a misleading no-op; this
  override skips it and returns raw per-well-z-scored predictions, which callers
  un-scale explicitly via `dataset.dynamic_scalers[ts_id]`.
- **`predict_per_member`** — runs a trained model over a `Dataset_GEMS_Forecast` and
  returns long-format `(ts_id, forecast_origin, member, forecast_step) → (pred, true)`
  predictions in real GWL units.
- **`freeze_backbone`** / **`finetune_on_well`** — few-shot fine-tuning building
  blocks: freeze everything except the decoder output head and adapt on a single new
  well's available windows with a low learning rate. Not yet wired into a CLI (needs
  `seq_len + pred_len` days of on-site data to form even one window).

### `gwl_forecast.callbacks` — `GemsGerCallback`

Runs after training finishes (`on_fit_end`): reloads the best checkpoint, predicts on
train/val/test, un-scales per well, and logs both pooled and **per-well** metrics
(mae/rmse/nse/wape by default), plus well-mean/median summaries and a holdout-vs-seen
split. If the run has a real-forecast counterpart (`dk` → `dk_forecast`, etc., or an
explicit `real_forecast_factory`), it additionally scores that set
(`realfc_test_*`), its perfect-foresight twin (`perfectfc_test_*`, same windows,
shift-mode weather — isolates ECMWF forecast error from choice of forecast origins),
and ensemble-envelope coverage (share of observations inside the ECMWF min/max
range). Everything is dumped to `metrics.parquet` under the run's log dir.

### Entrypoints

- **`gwl-train`** — main training script. Takes a `--yaml` with a `defaults`
  block and a `combinations` block (Cartesian product of swept params, e.g. `seq_len`
  × `dataset_mode`); for each combination builds the dataset via `DATASET_MODES`,
  samples the shared holdout wells, and fits a `LightningModule_GEMS` with
  `ModelCheckpoint` + `EarlyStopping` + `GemsGerCallback`.
- **`gwl-hyper`** — Optuna-based hyperparameter search (TPE, multivariate+group
  sampler, median pruning) over the same yaml/dataset machinery; can jointly search
  over multiple model architectures with per-model namespaced search spaces, pooling
  shared hyperparameters (lr, dropout) across architectures.
- **`gwl-transfer-eval`** — post-hoc evaluation of a trained checkpoint (this is the
  main "does it generalize" tool; the reusable parts live in `gwl_forecast.evaluation`):
  - restores the model + its exact training config (`LightningModule_GEMS.from_disk`)
    and rebuilds the matching real-forecast dataset so per-well scalers agree with
    training;
  - **zero-shot on held-out wells**: scores the model on wells it never trained on
    (from `args.holdout_wells`), producing per-step skill curves
    (`skill_by_step` — skill vs. forecast lead time) and per-well aggregate metrics;
  - **zero-shot GER → Husum** (`--husum`): evaluates a Germany-trained model directly
    on the harmonized Husum wells (all held out), after compatibility checks that the
    model's feature vocabulary and static categories are actually representable in
    the Husum data;
  - few-shot fine-tuning is available as a library building block
    (`gwl_forecast.module.finetune_on_well`) but intentionally not yet wired into this
    CLI (see `few_shot_notes()` for the open questions).

### Other modules

- **`gwl-eval-trial`** — re-runs `GemsGerCallback.evaluate` post-hoc on a saved run.
- **`gwl-train-gemsger`** — the older GEMS-GER trainer on forecastlib's own data
  module and callback.
- **`gwl_forecast.plotting`** — plotting helpers for forecast/observation series.
- **`gwl_forecast.baselines`** — [Pastas](https://pastas.dev/)-based physical
  baselines fit per well (`pastas_husum`, `pastas_ger`, `pastas_odense`), for
  comparison against the DL forecasts; run as `python -m gwl_forecast.baselines.pastas_husum`.

## Configuration

Runs are driven by YAML files in `configs/` (in this package) with a `defaults:` block (shared config)
and an optional `combinations:` block (swept parameters, expanded as a Cartesian
product; each entry becomes one training run). Key knobs relevant to the
generalization goal:

- `dataset_mode` — selects the source (`dk`/`ger`/`hus`/`combined`/`ger_hus`/
  `combined_hus`) and, via its `*_forecast` counterpart, whether real ECMWF forecasts
  are used at eval time.
- `holdout_fraction` / `holdout_seed` — fraction of wells held out as "new" wells,
  fixed across a sweep for fair comparison.
- `holdout_history_days` — caps a held-out well's usable history to simulate a
  recently-installed sensor.
- `forecast_in_mark` — whether forecast covariates are shift-mode (in `seq_x`) or
  known-future covariates (in the marks).
- `dynamic_cols` / `dynamic_cols_dk` / `dynamic_cols_ger` / `dynamic_cols_hus` —
  explicit per-source feature lists (needed to exclude source-only columns like GER's
  `GWL_flag`, and to keep feature widths aligned across sources for joint/transfer
  runs).
- `exclude_static_cols` — static-feature ablations.

Example runs:

```bash
gwl-train --yaml packages/gwl-forecast/configs/gemsdk_tft_dk_transfer.yaml
gwl-hyper --yaml packages/gwl-forecast/configs/gemsdk_hyper_dk.yaml --trials 20
gwl-transfer-eval --run-dir logs/gemsdk_tft/dk_transfer/dynamic/version_0
gwl-transfer-eval --run-dir logs/gemsdk_tft/ger_transfer/dynamic/version_0 --husum
```

Paths inside the configs (`dataset/...`, `logs/...`) are relative to the
project root, so run from there.
