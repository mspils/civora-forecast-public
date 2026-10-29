# civica-dashboard (`civica_forecasting`) — GWL forecasts for specific wells

Weekly groundwater-level forecasts for a handful of chosen wells, typically
recently installed sensors such as the five Odense civica wells
(`DK_35163 DK_35196 DK_35229 DK_35230 DK_35262`, running since 2025-11).

Not to be confused with `civica` (package `gwl-dist`), which estimates long-run
level distributions and does not forecast. Code is in `src/civica_forecasting/`;
run everything from the project root, since the configs use paths relative to it.

| file | role |
|---|---|
| `dashboard.py` | the Dash app; reads the store, asks the service for refreshes through it |
| `alerts.py` | distance-to-surface classes; the alert check and mail |
| `health.py` | what is stale: refresh steps, alert check, forecast age (banner; exit code for a healthcheck) |
| `longrun.py` | imports the gwl-dist long-run estimates into the store |
| `catalog.py` | every well that can be added, with its DGU number, site and record span |
| `service.py` | the refresh loop: GWL, ERA5, model input, rain, ENS, forecasts → store |
| `store.py` | the SQLite store everything is kept in |
| `update.py` | one-off manual update of files for some wells (what the service automates) |
| `gapfill.py` | weather for the days ERA5 lacks (DMI grid + IFS rain) |
| `ens.py` | forecasts driven by the ECMWF 15-day ensemble |
| `load.py` | `load_forecaster()`: a trained run plus a dataset over only those wells, in seconds |
| `data.py` | the few-well dataset classes (`LocalDataset`, `LocalForecastDataset`) |
| `configs/service.yaml` | wells, models, refresh interval, store path |
| `configs/gemsdk_tft_combined_w12p8.yaml` | the model: DK+GER, 12 weeks in, 8 out |

## Operation

On a server: Docker, step by step, in [deploy/README.md](deploy/README.md).

From the project root, each in its own terminal:

```bash
uv run civica-service          # refresh loop: data, weather, forecasts, alerts
uv run civica-dashboard        # the page -> http://localhost:8050
```

**GWL data.** WatsonC is asked once per refresh (on start, every
`refresh_hours`, on "refresh now"), per active well, for the days from 30 days
before the last stored one -- a new well gets its whole record, ~0.5 s. Only
groundwater-level series are accepted (`station_filter`: borehole location
type, 'Vandstand', DVR90; streams, lakes etc. are refused when added and
skipped by the refresh). The store holds one value per **UTC day** (the ERA5
day): the mean of the API's hourly bins (`agg=hour`) falling in that day.
Today's value is a partial-day mean until the next refresh overwrites it; the
forecasts only use completed weeks. `service --refetch-gwl --once`
re-downloads every stored record (after a change to the aggregation).

Why hourly and not the API's daily aggregate: `agg=day` bins by the Danish
calendar day and stamps every day at local midnight, so a logger's day mean
and a single reading taken AT local midnight (22:00/23:00 UTC of the day
before) look identical. Before this was fixed the whole archive
(`dynamic_groundwater/` and the DK training data built from it) was labelled
by the UTC date of that stamp: right for the once-a-day midnight readings,
one day early for logger days (checked on DK_26493, whose record switches on
2025-07-04: with the old labels the logger-period level changes correlate
most with the rain of the day AFTER, r = 0.21; with UTC-day means with the
rain of the same day, r = 0.22). Inside weekly means this barely matters, so
the training data was left as it is.

Two processes, both reading and writing only the store:

* **the service** (`civica-service`) runs the refresh loop: a refresh on
  start, then every `refresh_hours` (config), plus the alert checks. It is
  what fetches the data and runs the models, whether or not anyone has the
  page open.
* **the dashboard** (`civica-dashboard`) re-reads the store every minute, so
  new measurements, weather and forecasts appear without restarting
  anything. Wells are added from its "Add wells" tab (see below); that and
  "refresh now" put a request into the store (`refresh_request`), which the
  service picks up within 20 s (after the refresh running, if any).

`civica-dashboard --with-service` runs both in one process, for quick local
use. `civica-health` (`python -m civica_forecasting.health`) exits 1 when the
service has fallen behind -- see **Staleness** below.

Each refresh (`service.py`), every step logged in the store and failing on its
own: WatsonC's location list (weekly) → new GWL from WatsonC (incremental,
last 30 days re-fetched for revisions) → ERA5 top-up from ARCO into the store
→ the model input per well (stored GWL + stored ERA5 + gap fill), kept **in
memory** and handed to the forecast loader as frames -- no files in between
(`write_model_input_files: true` also writes them to `dynamic_forecast/` for
inspection) → rain per cell (ERA5 + estimate) → the newest ENS run: rain per
cell and a forecast per configured model and well → the candidate wells'
record spans (weekly). Forecasts are kept per member for every run, so past
forecasts can later be checked against what happened. A refresh with nothing
new takes ~15 s.

**Everything the service reads is in the store or in the model**, so it runs
without the repository's data:

* **ERA5** per grid cell (table `era5`: the 15 daily variables the model input
  uses), for every cell with a candidate well (113). `python -m
  civica_forecasting.seed` fills it once from this repository's ERA5 files
  (~40 s, ~150 MB); each refresh then fetches the recent ARCO months into
  `cache/` (``era5_arco``) and rewrites the last 100 days of every cell
  (ERA5T → final). Forecasts from the stored ERA5 match those from the Zarr
  copy to 1e-6 m (checked on all 4000 values of a run).
* **WatsonC's location list** (table `location`: types, coordinates, terrain
  levels), fetched from its API (`catalog.fetch_locations`) and renewed weekly.
* **The model** as one bundle file (`bundle.py`): checkpoint, settings, the
  static tables of the sources it trained on and the scalers of its 427
  trained wells. These are what forecasting otherwise reads from the training
  data; forecasts from the bundle are identical to those from the run folder.
  A model in the config (`models: - model:`) is a bundle or a run folder.
* Downloads that can be repeated -- ERA5 month files, DMI / IFS / ENS
  extracts for the gap fill and the ENS rain -- go to `cache/` under
  `GEMS_DATA_ROOT`.

`python -m civica_forecasting.package <folder>` puts the three files a server
needs into one folder (store snapshot, seeded; model bundle; config) -- see
[deploy/README.md](deploy/README.md).

The store is `dataset/denmark_data/civica_forecasting.sqlite` locally (tables
`wells`, `gwl`, `gwl_hourly`, `rain`, `rain_forecast`, `forecast`, `log`,
`alert_state`, `alert_log`, `longrun`, `refresh_request`, `well_span`,
`location`, `era5`, `meta`; see `store.py`).
Models listed in the config that do not exist yet are skipped with a log
entry -- point it at the `forecast_precip` run and the forecasts appear once
training has finished.

---

## Workflow (manual, and what the service does underneath)

### 0. Once: a model short enough for the wells

The poster models need a 31-week encoder. A sensor installed in November has
that only in June, and the Danish ERA5 is behind that again (step 1). The
w12p8 config needs 12 weeks:

```bash
gwl-train --yaml apps/civica-dashboard/configs/gemsdk_tft_combined_w12p8.yaml --gpu 0
```

Six arms, all pinball + per_var, under
`logs/civica_forecasting/combined_w12p8/<arm>/combined/lightning_logs/version_0`:
`forecast` (precipitation + evaporation as known-future inputs),
`forecast_precip` (precipitation only, `forecast_vars: [precip]`),
`noforecast`, and a `_diff` variant of each. The `noforecast` arms are the
floor the forecast arms have to beat. Compare arms on `realfc_test_*` (real
ECMWF forecasts), not `test_*`.

`forecast_precip` exists for ECMWF's open-data ensemble (Google bucket
`ecmwf-open-data`): 51 members, 15 days, four runs a day, but no
evaporation, so it can only drive a precipitation-only model.

### 1. Each time: update the wells' data

```bash
python -m civica_forecasting.update 35163 35196 35229 35230 35262 --dry-run   # what would be fetched
python -m civica_forecasting.update 35163 35196 35229 35230 35262             # GWL + ERA5
python -m civica_forecasting.update 35163 35196 35229 35230 35262 --forecast  # + ECMWF seasonal
python -m civica_forecasting.update 35163 ... --skip-download                 # re-join only
```

1. **GWL**: the whole daily record from WatsonC, no credentials needed →
   `dynamic_forecast_gwl/`.
2. **ERA5**, default `--era5-source arco`: monthly files from ARCO-ERA5 on
   Google Cloud (`gwl_data/era5_arco.py`) for every day after
   the yearly CDS files in `era5_dk/` end → `era5_dk_monthly/`. ~3 min per
   month, no queue, no credentials; needs the `alternative-sources` extra
   (`uv sync --extra alternative-sources`). It is the same ERA5: the daily
   statistics reproduce the CDS files to float32 rounding (verified on
   August 2026, all 17 files). ARCO runs ~6 days behind real time with
   preliminary ERA5T; months holding ERA5T days are re-fetched once final.
   `--era5-source cds` refreshes the yearly CDS files instead
   (`era5_download.py`; `cds_url` / `cds_key` in `.env`; each of the 17 files
   queues separately, 15–30 min each).
3. **ECMWF** (`--forecast`): this year's SEAS5 issuances via
   `forecast_download.py`, one file per month
   (`forecast_YYYY_MM_<var>.netcdf`), so a new release costs one small
   request. Needed only for ensemble forecasts (step 2). CDS only.
4. **Gap fill** (`gapfill.py`, on by default): ERA5 lags ~6 days, so the
   weather is filled from the end of ERA5 to the **last completed Monday**,
   and the record is cut there, so the forecast starts from the last full
   week instead of one behind. Rules per column, measured on the weekly
   values the model sees (error in weekly std, 6 of 7 days filled):
   precipitation = mean of IFS HRES 00z rain (Google bucket) and the DMI
   10 km grid mapped per month (0.38); temperatures, humidity, potential
   evaporation, soil temperature = DMI mapped per month (0.04–0.17); runoff
   and soil moisture = last known value (0.05–0.38); actual evaporation and
   snow = climatology. What was filled, and how, goes to
   `dynamic_forecast/_gapfill.json`. `--gap-fill 0` switches it off; more
   than 10 missing days are refused (update ERA5 first). DMI and IFS
   downloads are cached in `dataset/denmark_data/gapfill/`.
5. **Join**: ERA5 at the nearest grid point, gaps ≤ 21 days interpolated,
   then cut to the last gap-free stretch → `dynamic_forecast/DK_<id>.csv`.
   The dataset skips any well with a NaN; the report says how many recent
   GWL days were not used.

**Why not raw DMI observations?** Against ERA5 at the Odense cell, the DMI
station (06126) and 10 km grid differ systematically -- ERA5 is 20–50 %
wetter in May–July, its potential evaporation 28 % above Makkink -- which is
why the gap fill maps DMI per month rather than splicing it in. Rain keeps a
random residual after mapping (gauges vs model rain); IFS rain has a similar
one, and averaging the two is what brings it from 0.45 to 0.38.

`dynamic/`, which the runs trained on, is never written. Changing it would
change the per-well scalers of every trained well.

Only Danish WatsonC wells. A well also needs a row in
`static/static_features_dk.csv`; `update` stops and says so if it has none
(built by `gwl_data/denmark_static_features.py`).

### 2. Forecast

```python
from civica_forecasting import load_forecaster

run = "logs/civica_forecasting/combined_w12p8/forecast/combined/lightning_logs/version_0"
wells = ["DK_35163", "DK_35196", "DK_35229", "DK_35230", "DK_35262"]

fc = load_forecaster(run, wells, data_path="dynamic_forecast", data_end="2100")
df = fc.predict()      # every origin: (ts_id, forecast_origin, member, forecast_step) -> pred, true, target_date
now = fc.latest(df)    # each well's forecast from its most recent origin
```

`data_end="2100"` lifts the training cutoff (2026-04-30) so the newest rows
are read. `pred` / `true` are metres; `true` is NaN beyond the record. For
a pinball model, `fc.predict(model_quantiles=True)` adds `model_q10/50/90`
in ensemble mode.

**Two modes, and they answer different questions:**

| | `ensemble=False` (default) | `ensemble=True` |
|---|---|---|
| origins | every week | ECMWF issuances only (1st of the month) |
| future weather | measured weather for hindcasts; **seasonal climatology of the well** past the record's end | the 51 SEAS5 members |
| latest origin | the last row with ERA5 | the last issuance, snapped to the Monday on or before it |
| use for | hindcast checks, a quick outlook | the operational forecast with its weather spread |

Ensemble mode needs the current issuance on disk (`update --forecast`), and at
least 12 weeks of history before it. Reduce members with
`transfer_eval.ensemble_to_series(df.drop(columns="target_date"))` → median
and 10/90 % band per origin and step.

### 3. Operational: the 15-day ensemble (ENS)

For a `forecast_precip*` model (trained with `forecast_vars: [precip]`),
`ens.py` drives the forecast with ECMWF's open-data ensemble: 50 members,
15 days, the newest 00z run, from the public Google bucket.

```bash
python -m civica_forecasting.ens \
    --run-dir logs/civica_forecasting/combined_w12p8/forecast_precip/combined/lightning_logs/version_0 \
    --wells DK_35163 DK_35196 DK_35230 DK_35262 --out forecasts/ens_latest.csv
```

Per well and member, the weekly rain for the horizon (from the last
completed Monday M) is built from: the days between M and the run date
(already past, one estimate for all members: IFS HRES + DMI, as in the gap
fill), the member's 15 days, and after that SEAS5 member by member if an
issuance on disk covers the days (`update --forecast`), else climatology.
The output has the per-member `pred` (m), the weekly rain fed in
(`precip_week_mm`), `ens_days` (days of that week from ENS), `beyond`
(SEAS5 or climatology) and, for pinball models, the model's own quantiles;
`*_summary.csv` holds the ensemble median and 10/90 % per well and week.
ENS downloads (~0.6 GB per run, ~1 min) are cached per run and ERA5 cell.

Two things to know:

* **Weeks 3–8 affect weeks 1–2.** The TFT decoder attention is not causal: on
  the smoke model, +3 std of rain in weeks 3–8 moved the week-1/2 output by
  0.18 std. So the fill beyond day 15 matters, and SEAS5 (what the models
  are evaluated with) is preferable to climatology. Re-check on the trained
  model; if it stays large, a `pred_len: 2` model avoids it entirely.
* **The day alignment is verified:** tp at step 24 of the run on day R is
  ERA5's day R (r = 0.85 over 959 days, against 0.24 / 0.15 for day R∓1).

### 4. Dashboard contents

**Layout.** The map of the monitored wells fills the window, coloured by
status. A panel on the left floats over it: four summary tiles (wells per
class, the well closest to the surface, the newest measurement, the forecast
run), the well list (status now and in 2 weeks, latest value; ordered by
urgency) and, folded, the refresh log. Clicking a marker or a list row opens
that well's details in a panel from the right -- two status cards, the plot,
the distribution graph -- and ✕ closes it again. "Add wells" in the top bar
switches to the candidate map. Below ~1100 px wide the panels stack under the
map instead.

Per well the plot shows the level with the usual range for the time of year
and the latest model forecast (weather ensemble 10–90 %, and wider including
the model's own quantiles), and rain at its ERA5 cell -- observed (ERA5),
estimated (IFS + DMI) up to yesterday, and the latest ENS forecast (median,
10–90 %). Clicking a band's legend entry hides the whole band.

The plot shows the **last month** (default), the last year or the whole
record. The month view draws the API's **hourly bins** where the well has
them (loggers: 12–24 a day; stored in `gwl_hourly` from the refresh's
re-fetch window onwards -- `service --refetch-gwl --once` fills the whole
record), the longer views the daily means. Values can be shown as the
**level** (m DVR90) or the **depth below ground** (WatsonC's surveyed
`terrainlevel` minus the level, drawn with 0 at the top so rising water still
goes up); percentiles and classes are the same either way.

**Status**, two indicators, both shown per well; the map and the table's
"now" / "in 2 weeks" colour by the one chosen ("status by"):

* **distance to surface** (default): the latest daily mean as depth below
  ground, classed ok / watch < 2.0 m / warning < 1.5 m / alarm < 1.0 m -- the
  classes of the alert mails (below), thresholds from the config. The plot
  draws the thresholds that lie near the data shown.
* **compared with the usual**: the last-7-day mean level as a percentile of
  the well's own record -- overall (needs ≥ 1 year) and for the time of
  year, i.e. among the values within ±15 days of today's date in earlier
  years (needs ≥ 3 such years). Classes: very low < 10 % ≤ low < 25 % ≤
  normal ≤ 75 % < high ≤ 90 % < very high, from the time-of-year percentile
  where it exists; grey when the record is too short (the Odense sensors,
  for now).

"In 2 weeks" classifies the forecast median of week 2 the same way, at its
target date.

**Expected long run (gwl-dist).** For the wells `packages/gwl-dist` has
estimated (`python -m civica report` → `logs/civica_dist/odense_estimates.parquet`
and `odense_curves.parquet`; paths in the config under `longrun`), the
dashboard shows the current level's percentile in the estimated long-run
distribution and its median and 5–95 % (status card "compared with the
usual"), how often the water is expected closer to the surface than each
alert threshold (card "distance to surface"), and the distribution itself
against the observed one (distribution graph, below). For "compared
with the usual" the long-run percentile is used when the well has no
time-of-year percentile yet, ahead of the record's own overall percentile:
a record under a few years misses the interannual variation, so its own
spread is too narrow and its median too high (gwl-dist README).

The estimates are imported into the store (table `longrun`, `longrun.py`):
each refresh imports the two files when gwl-dist has written new ones,
`python -m civica_forecasting.longrun` does it at once (`--list` shows what is
stored). Every import is kept, keyed by when gwl-dist wrote the file, so a new
`report` does not overwrite the estimate earlier months were judged against;
the dashboard shows the newest per well, with the model and the record it was
made from. Nothing here imports gwl-dist itself.

**Expected against observed distribution** (the graph below the plot, every
well). Left: one box per month end (the last 12) for the well's record up to
then -- box 25–75 %, whiskers 5–95 %, line the median -- and, where gwl-dist
has an estimate, an "expected" box beside them, with the month the
estimate's record ended in marked. Right: both as the share of the time
the water stands higher than a level (in depth: the share of the time it is
closer to the surface), with the alert thresholds. The observed side uses
the record up to the last completed month, so it changes once a month; it is
computed from the stored daily means on every render, nothing extra is stored.

**Staleness.** The page looks the same with week-old data, so a red banner
lists what is not current (`health.py`, from the store's `log` table): each
refresh step without a success for `stale_after_hours` (default 2 ×
`refresh_hours`; all of them at once collapse to one "refresh" line -- the
loop is not running), the alert check after 2 × `check_hours`, and the newest
forecast when its ENS run is over 2 days old (the steps succeed when the ECMWF
bucket lags). Per well, "as of" is marked ⚠ (table, map, status) when it has
sent nothing for `alerts.stale_days`, and the status says when its forecast is
behind the other wells'. `python -m civica_forecasting.health` prints the same
and exits 1 when anything is stale (for a container healthcheck).

**Alerts** (`alerts.py`, config section `alerts`). Every `check_hours` (2)
a thread next to the refresh loop fetches only the new GWL and classes every
monitored well by its distance to surface; one mail per check lists what
changed and the state of all wells. Mailed: a well reaching a higher class;
back to a lower one / "all clear" (only once `hysteresis_m`, 5 cm, past the
threshold, so a level sitting on a threshold does not mail every check); a
reminder while at watch or above, `repeat_hours` (24) after the last mail;
"no data" once a well has sent nothing for `stale_days` (3). The state per
well is kept in the store (`alert_state`), every event in `alert_log`; if
sending fails the state is not advanced and the next check tries again.
Thresholds per well: `alerts.per_well: {DK_35163: [1.5, 1.0, 0.5]}`.

Mail needs an SMTP server: `alerts.mail` (`smtp_host`, `smtp_port` -- 465
SSL, else STARTTLS --, `user`, `from`, `to`); the password comes from the
environment variable named in `password_env` (`GWL_SMTP_PASSWORD`), never
from the file. Without `smtp_host` events are only logged (the dashboard's
info line says so). `python -m civica_forecasting.alerts --test-mail` checks
the settings; `--once [--no-fetch]` runs one check. Tested against a local
SMTP server: escalation, hysteresis, down / all clear, reminder, retry after
a failed send, dry run.

**Well numbers.** Wells are keyed by their WatsonC series id (`DK_<ts_id>`);
next to it the dashboard shows the GEUS/Jupiter identity, the **DGU borehole
number** and screen ("DGU 145.2424 (screen 3)"), plus the site name where
WatsonC's location name says more than the number. From
`watsonc_locations.csv`: `boreholeno`, and the screen parsed from `prefix`
('1', 'indtag1', 'Indtag 1', 'filter 1', 'F1'; logger ids like 'logger 374'
are not screens). 912 of the 1360 candidates carry a DGU number; 36 more
have it only in their name ('69.1771') and are marked "(from name)"; the
rest are WatsonC-only sites without one.

**Add wells** (second tab; `catalog.py`). Every well the service accepts --
the groundwater series (same `station_filter` as training: location type
'DGU boring'/'Grundvand', 'Vandstand', DVR90) that have static features,
1360 -- on a map: monitored (dark blue), in the DK training data (green, 474),
others with a bulk-download record (grey), and those without one (light grey,
345; may have little or no data). Hover or click for the DGU number, site,
description, terrain level and archive span; search by DK id (`35163`) or
DGU number (`145.2424`, with a screen `145.2424/3`). "add to monitoring"
registers the well and starts a refresh. Streams and lakes are not
candidates at all; names like "Skanderupbæk N14" or "Omme Å A1" are
piezometers next to them (both 'Grundvand'/'Vandstand'; the Skanderupbæk ones
sit 0.5–1.3 m below their own, differing, terrain levels).

### How the wells are scaled

The model works on per-well standardised values, so each well needs a scaler:

* **wells the run trained on** get exactly the training scaler: fit on their
  70 % train slice, from the run's own `dynamic/` files and cutoff;
* **every other well** (the Odense sensors, the run's holdout wells, wells
  too short for training) is treated as a newly installed sensor, with a
  scaler fit on its whole available record. For a young sensor this still moves
  as the record grows, so forecasts for the same date can shift a little
  between updates.

Static features use the scaler saved in the checkpoint. Categorical classes
the run never saw raise an error, because they cannot be encoded consistently.

---

## Checks behind this

* Few-well datasets reproduce the full rebuild byte for byte: same windows,
  samples and scalers, for trained and holdout wells (`dk_local`, 5 wells).
* Loading takes ~2 s for the dense mode and ~5 s for ensemble mode (only the
  needed grid cells and lead days are read), against minutes for a
  `CustomDataModule` rebuild over ~3,600 wells.
* The ERA5 join reproduces `dynamic_all/` exactly (0.0 difference) where
  both exist.
