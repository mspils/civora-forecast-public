# `thresholds/` — groundwater threshold-exceedance climatology (civica)

**The question.** A well has a few months of data. How often does its water table
rise above a given level over the long run?

**The reframe that makes it tractable.** This is a *frequency*, not a trajectory.
Nothing here forecasts. Direct 215-day forecasting fails structurally — past ~2
weeks a weather forecast carries almost no deterministic skill, so an MSE-trained
model returns conditional climatology and is then scored as if it were a
prediction. Estimating the distribution directly sidesteps that entirely.

Configs live in `configs/civica/`, outputs in `logs/civica/`.

---

## Pipeline

Run in this order. Each step reads the previous step's artefact.

| # | module | produces |
|---|---|---|
| 1 | `build_pool` | `dataset/denmark_data/civica/gwl_observed.parquet` + `_provenance.json` |
| 2 | `inventory` | `logs/civica/inventory.parquet` — per-well stats, flags, donor selection |
| 3 | `fit_distributions` | `well_distributions.parquet`, `well_statistics.parquet` |
| 4 | `benchmark` | `benchmark_<mode>.parquet` — the scoreboard |
| 5 | `validate` | `validation_curves.parquet` — predicted vs actual, per well |
| 6 | `predict_wells` | `odense_estimates.parquet`, `odense_curves.parquet` |
| 7 | `intervals` | `odense_intervals.parquet` |
| 8 | `plots` | `logs/civica/figures/*.png` |

Supporting modules, not run directly: `climate` (ERA5 recharge anomaly),
`statics` (feature prep and the data-audit guards), `ml` (learned distributional
model), `sweep` (regressor comparison for M1).

```bash
python -m thresholds.build_pool                      # DK, daily
python -m thresholds.build_pool --sources ger --out dataset/denmark_data/civica/gwl_ger.parquet
python -m thresholds.build_pool --sources dk --resample W --out .../gwl_dk_weekly.parquet
python -m thresholds.inventory                       # add --max-depth 5 for depth work
python -m thresholds.fit_distributions
python -m thresholds.benchmark --mode matched        # --mode random for robustness
python -m thresholds.validate --wells 28399
python -m thresholds.predict_wells
python -m thresholds.intervals
python -m thresholds.plots
```

---

## What the benchmark does

Truncate a long-record donor well to a short stub, hand an estimator **only** the
stub, and score its predicted long-run statistics against that well's own full
record. Two modes:

* `matched` — Nov-5 start, 7 months: the Odense targets' exact footprint.
* `random` — uniform install dates × 3/7/12/24 months: general behaviour.

Thresholds are deliberately **not** the well's own long-run quantiles (that would
make the true exceedance rate `1-q` by construction and measure nothing). Instead:
depth below terrain, and `rate_over_stubmax` — "how often does it exceed the
highest level I have already seen", which is the practitioner's question.

**Scoring is grouped by `loc_id`.** Wells sharing a `loc_id` are different filters
in one borehole. Case-level statistics would treat near-duplicates as independent
and report roughly 8× too much precision.

---

## Results, in order of how much they matter

**1. Interannual variance is the whole game.** A well's variance splits ~0.20
seasonal / **0.52 interannual** / 0.28 residual. A stub confined to one year
observes *none* of the interannual part, so it recovers only ~51% of the annual
standard deviation — and since predictions are `mu + sd * z_q`, a halved `sd`
compresses the upper tail. Inflating `sd` by the unobservable share cut tail bias
by 65–74%, far more than anything else tried.

**2. Which year you observed beats which season.** A single Nov–Jun window
over-states the median (+0.13 m) but *under*-states q90 (−0.31 m): one season's
p90 is not an 11-year p90. The bias flips sign across the distribution, so no
single scaling factor fixes both ends. The ERA5 climate anomaly of the window
corrects for this, but only as a second-order term (R² 0.054 on the location
error).

**3. Fitted models keep losing to structured ones.** With ~91 independent groups,
`regional_static_climate` beats every learned variant on MAE, and `ml_skewnorm`
is *worse than doing nothing* on the two hardest wells. Capacity is not the
bottleneck.

**4. Adding 3207 German wells as regional context changes nothing (<1%).** DK and
GER pooled shapes agree to within 0.08 sd at q98 and their variance budgets to
within 0.03 — the regional context was already converged at 109 DK donors. GER's
value, if any, is as *training cases*, not as context.

**5. The intervals are wide.** Aurikelvej 13's "within 1 m of terrain" is 0.164
with a 10–90% interval of **[0.000, 0.327]**. Seven months from a 10th-percentile
dry winter cannot distinguish "never" from "a third of the year". Point estimates
without intervals overstate what is known.

---

## Data decisions worth knowing

**Gaps are never filled.** Statistics are computed on observed days only. In the
donor pool the median max-gap is 244 days and ~2/3 of missing days sit in gaps
>21 days — far too much to invent, and donor-filling would be circular since
donor-based extension is itself a candidate method. It is defensible because
missingness is close to non-informative: observed-day rate by month spans only
0.786–0.827, and the level percentile before a >21 d gap averages 0.559.

**Only groundwater.** ~40% of the raw DK pool were surface-water gauges (streams,
lakes, wetlands) — see `preprocessing_scripts/station_filter.py`. The longest
"DK groundwater records" in earlier analyses were stream gauges.

**Depth below terrain is only physical for shallow wells.** The pool runs from
24 m *above* terrain to 78 m below. A well screened 42 m down reports confined
aquifer pressure; its distance to the surface is not a flooding indicator, and
including it makes depth metrics trivially correct. Use `--max-depth` for depth
work (costs 91 → 53 groups at 5 m).

**Several static columns fail an audit** and are hard-blocked in
`statics.BROKEN`: `DTM20_SL` (>75% of wells report a 90° slope), the three
curvature columns (±10⁸), `DTM20_FA`, `HYRAUM_MHD` (one distinct value). `CLC_*`,
`HYSOG_SG` and `GWN1000_GR` are nominal codes and are one-hot encoded;
`DTM20_AS` is circular and enters as sin/cos.

**Feature discipline.** `statics.LEAKY` blocks anything whose *expectation* drifts
with record length (observed max/min/range, `span_years`). Window descriptors
(duration, start month, climate anomaly) are deliberately **included** — they say
which sampling regime a stub is in, not how much data it has.

---

## Known shortcuts

* Fitted models are never persisted — `QuantileCurveModel` and the M1 `RidgeCV`
  are refitted in memory on every run.
* `lon`/`lat` are available but excluded: grouping by `loc_id` does not block
  spatial leakage, so coordinates need spatial-block CV first.
* GER wells enter the regional context with the same physical gates as DK donors
  but are not in the `inventory`, so their flags are recomputed inline.
