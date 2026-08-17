# `civica/` — long-run distributions from short records

**The question.** Five groundwater sensors in Odense were installed
2025-11-05..20 and have run to 2026-06-09 — about seven months. What is the
long-run distribution of water level at each, and how often does the table sit
within 0.25 / 0.5 / 1.0 m of the terrain?

**Why seven months is not the answer.** A window inside a single year observes
the seasonal and residual parts of a well's variance but **none** of the
interannual part, which is the largest of the three. Measured on the Danish
pool: the true spread is about **1.9×** the stub's, and the stub's median sits
about **0.4 stub-IQR** above the truth. So a short record over-states the median
and *under*-states the upper tail — the bias flips sign across the distribution,
and no single scaling correction fixes both ends.

**The approach.** Take wells whose own record is long enough to *be* an answer,
truncate each to a window with the same footprint, hand a model only that window
plus site metadata, and score its predicted long-run distribution against what
the well actually did. Two routes, both trained and compared on identical folds:

* **sklearn, indirect** — fit distribution parameters per well as labels, regress
  them from features.
* **torch + Lightning, direct** — a network emits distribution parameters,
  trained by NLL against the well's observed values; plus a quantile head trained
  by pinball loss. **CRPS is tracked for every head, always.**

Not to be confused with `thresholds/`, an earlier attempt at the same question
whose data decisions are carried over here and whose artefacts in `logs/civica/`
are left untouched. This package is also unrelated to the repo-root `README.md`,
which belongs to the time-series *forecasting* project.

---

## Commands

```bash
python -m civica data                                   # pools, inventory, statics
python -m civica cases  --variant dkger_weekly --mode mixed
python -m civica fit    --variant dkger_weekly --models baselines
python -m civica fit    --variant dkger_weekly --models sk:all,nn:all
python -m civica fit    --variant dkger_weekly --models nn:johnsonsu --final
python -m civica report --variant dkger_weekly --model nn:johnsonsu
```

`fit --final` is the odd one out and worth explaining. Cross-validation produces
one model per fold, each missing a different fifth of the data, so none of them
is the model whose numbers get published. The production model is trained on
every eligible well *except* those within 15 km of the targets — a training set
matching no fold — so it is fitted separately, persisted to
`logs/civica_dist/final/`, and loaded by `report`. Without it `report` would
retrain on every invocation, which is what it used to do.

Four commands. `data` is everything derivable from the raw files, so it is built
once and cached. `cases` is everything variant-specific — folds are a
deterministic function of the case table, so giving them a separate command would
only create an ordering to get wrong. `fit` runs all three routes through one
registry, because **a baseline is just a model that ignores its training data**,
and forcing them down the identical predict-and-score path is what makes the
skill scores trustworthy rather than assembled by hand. `report` produces the
scoreboard, the target predictions and the figures.

| where | what |
|---|---|
| `civica/` | all code, including `config.py` and `paths.py` |
| `configs/civica/distribution.yaml` | the config |
| `dataset/denmark_data/civica/` | prepared data (parquet) |
| `logs/civica_dist/` | **generated output only** — checkpoints, scoreboard, figures |

`paths.py` asserts at import that nothing resolves into `logs/civica/`.

---

## What the model predicts, and in what space

`y = (GWL − median_stub) / IQR_stub`.

Absolute level is a property of a borehole's datum and is not predictable from
site descriptors; a model asked for metres would spend its capacity memorising
which well it was looking at. Anchoring and scaling by the stub removes that and
leaves the model with the question that is actually answerable: *how much wider,
and how much shifted, is the long run than the window I was shown?*

Converting back is exact. `CRPS_m = IQR_stub · CRPS_y`,
`NLL_m = NLL_y + log(IQR_stub)` — the Jacobian term is constant in the
parameters, so it contributes zero gradient and is reporting-only.

**The headline metric is CRPS in metres, not NLL.** `log(IQR_stub)` spans about
6.5 nats across this pool, hundreds of times any plausible difference between two
models, so NLL in metres is meaningful only in a paired comparison on a fixed
case set. Model selection, early stopping and checkpointing all watch
`val/crps_m`.

---

## Results, in order of how much they matter

All numbers below are block-level CRPS in metres on the `dkger_weekly__matched`
case set — 130 Danish boreholes over 17 spatial blocks, 2735 German wells over
383 — with the Danish and German sides scored separately.

**1. Scale is nearly the whole achievable gain.** `oracle_scale` — the pooled
shape rescaled by each well's *true* spread — scores 0.223 m against
`pooled_shape`'s 0.313 m on held-out Danish wells, a 29% gain. Knowing the entire
distribution (`oracle_johnsonsu`, 0.217 m) buys 2% more. Germany agrees almost
exactly: +30.4% for scale, +32.9% for the full distribution, on a pool sharing no
wells and only part of a climate.

**2. The torch route wins; the head barely matters for CRPS but clearly matters
for NLL.**

| model | DK CRPS | GER CRPS | DK NLL | DK cover90 |
|---|---|---|---|---|
| `nn:johnsonsu` | **0.2962** | **0.3117** | **2.37** | 0.885 |
| `nn:quantile` | 0.2965 | 0.3136 | — | 0.856 |
| `nn:gaussian` | 0.3024 | 0.3135 | 2.71 | 0.877 |
| `moments_inflated` | 0.3088 | 0.3569 | — | 0.870 |
| `pooled_shape` | 0.3128 | 0.3683 | — | 0.907 |
| `sk:hgb` | 0.3146 | 0.3449 | 2.68 | 0.721 |
| `stub_empirical` | 0.3320 | 0.3725 | — | **0.487** |

The three neural heads land within 0.006 m of each other on CRPS — inside any
block-bootstrap interval at 17 blocks, so the family is not resolvable there. On
**NLL** the four-parameter family is clearly ahead (2.37 against the Gaussian's
2.71), which is misspecification showing up where CRPS cannot see it.

**3. The sklearn route explains the problem rather than solving it.** Its
inner-CV skill per label is unambiguous:

| label | meaning | out-of-sample skill |
|---|---|---|
| `log_ratio` | scale inflation | **0.28** |
| `shift` | level correction | 0.06 |
| `p0`–`p3` | family shape | **0.00** |

Only the scale is learnable. Regressing all six anyway gave one useful prediction
and five noisy ones and scored *worse than doing nothing*; shrinking each label
toward its unconditional mean by its measured skill recovered most of that. It
still only draws level with `pooled_shape` on Denmark (0.3146 vs 0.3128) while
gaining +6.3% on Germany, where there is enough data for the regression to bite.
This is the mechanism behind the earlier effort's finding that fitted models kept
losing to structured ones.

**4. Calibration is where the baselines fail worst.** `stub_empirical`'s nominal
90% interval contains **49% of the record in Denmark and 46% in Germany**. That
is not slight optimism; it is the failure that decides a threshold question. The
trained heads land at 0.86–0.89.

**5. Germany helps Denmark, but only by about 2%.** Paired on 469 identical
Danish cases across 17 blocks:

| model | DK-only | DK+GER | difference | 90% CI |
|---|---|---|---|---|
| `nn:johnsonsu` | 0.3118 | 0.2994 | **−0.0073 m** | [−0.0148, −0.0002] |
| `pooled_shape` | 0.3243 | 0.3278 | +0.0033 | [−0.0007, +0.0066] |
| `stub_empirical` | 0.3475 | 0.3475 | 0.0000 | — |

A 2.4% gain whose interval only just excludes zero. `stub_empirical` moving by
*exactly* zero is the control: it ignores its training data, so it cannot change,
and that it does not is evidence the pairing is right.

So the real argument for Germany is not that it transfers well — it transfers
weakly — but that it is where the model can be *measured*: 383 blocks against
Denmark's 17, and the largest skill anywhere (+16.3% over do-nothing on held-out
German wells). Note also that `pooled_shape` degrades slightly once fitted on a
German-dominated pool, so a naive skill-vs-pooled comparison flatters the pooled
model for the wrong reason.

**6. The Odense sensors were installed into a dry season.** Their window sits at
the **10th percentile** of Nov–Jun recharge since 2005 (z = −0.98). Every
estimate should be read with that in front of it.

---

## Data decisions worth knowing

**Gaps are never filled.** Every statistic is over observed values only. German
series carry ~1.2% hydrologist-reviewed fills, kept and flagged as
`measured=False` so the share is auditable.

**Only groundwater.** About 40% of the raw Danish pool are surface-water gauges;
`preprocessing_scripts/station_filter.py` removes them (1360 of 2035 kept).

**Depth gate.** Median depth to water ≤ 10 m, applied to both sources. Depth
below terrain is only physical for shallow, plausibly unconfined wells, and the
Odense targets sit at 1.45–3.02 m.

**Static features enter at their actual values.** Metres of elevation, mm/a of
recharge — physical quantities, used as such.

Every numeric feature is still *measured* for country separability (the rank AUC
of DK against GER on that feature alone) and the result is written to
`statics_schema.json`: `Elevation` 0.89 and `GWN1000_GR` 0.78 identify the country
almost perfectly, the terrain and stream-distance columns sit at 0.51–0.67. But
that is reported, not acted on.

An earlier version rank-transformed the separable columns within country. The
measurement did not support it. Regressed against the scale-inflation label and
aggregated to blocks so cases are not pseudo-replicated:

| | blocks | slope per 100 m | 90% CI |
|---|---|---|---|
| GER | 383 | −0.047 | [−0.064, −0.029] |
| DK | 17 | −0.118 | **[−0.75, +0.62]** |

Elevation is a real effect in Germany and simply unmeasurable in Denmark — 17
blocks cannot resolve it, in either direction. Ranking would have discarded a
physical quantity to guard against a risk this data cannot demonstrate, and it
distorts the cross-country mapping besides: DK spans 1–72 m against GER's
1–921 m, so ranking treats a 43 m Danish well like a ~499 m German one.
`statics.country_auc_max: 0.75` reinstates it for anyone who wants the other
choice.

**Genuinely absent features stay blocked.** `Depth`, `ScrLength`, `AquiferMed`
exist only in the German table; a model leaning on them could not run on a Danish
well at all.

**Broken columns are blocked, with the measurement that condemned them.**
`DTM20_SL` (85% of DK wells report a 90° slope), the curvature columns (±1e8),
`DTM20_MRI` (DK max 1085 vs GER max 7.2), and the five columns that are constant
in DK but vary in GER — those are country dummies, not features.

**Leaky features raise.** Anything whose expectation drifts with record length,
plus the stub's own max/min/range and `med_stub_m` in metres.

**One deliberate departure from `thresholds/ml.py`:** `log_iqr_stub_m` — the
stub's amplitude in metres — is included. That module banned absolute mean *and*
scale. The ban is right for the mean (a borehole datum) and wrong for the scale
(an amplitude, comparable across wells): its correlation with the thing being
predicted is −0.53, and scale is the dominant correction.

---

## Cross-validation

Two separate problems, deliberately solved separately.

**Near-duplicates are deduplicated, not discarded.** Several `ts_id` share a
`loc_id` — different filters in one borehole, measuring the same water a few
metres apart. `quality.dedupe_loc_id` keeps the longest, best-observed series per
borehole (155 → 130 eligible Danish wells) and flags the rest rather than
deleting them. Dropping their *neighbours* from training to compensate would have
been the wrong fix for this.

**Spatial structure is handled by blocks, with a small buffer.** Blocks are 25 km
on an equal-area grid, assigned to folds greedily by size — one Odense block
holds 42% of the eligible Danish wells, so round-robin produced a fold with two
thirds of the cases. The buffer then handles only what blocks cannot: two wells a
kilometre apart that happen to straddle a block line. It is deliberately small,
because it is blunt and costs real data:

| buffer | training wells kept | mean min train–val distance |
|---|---|---|
| 0 km | 100% | 2.3 km — straddlers survive |
| **5 km (default)** | **93%** | **19.0 km** |
| 10 km | 80% | 37.3 km |
| 15 km | 67% | 43.0 km |

5 km buys nearly all the separation for a fraction of the cost. Both knobs are in
the config; `buffer_km: 0` turns the buffer off entirely.

Verified per fold: zero block overlap, minimum train–validation distance ≥ buffer.

For the target predictions, every well within 15 km of Odense is dropped from
training. That is the honest price of not training on the neighbours of the wells
being predicted, and the gap to the unrestricted model is reported rather than
hidden.

**`DK_28399` is a free holdout**: 2.74 years, below the 5-year training gate, so
never a training well. Truncated to the Odense footprint and scored on the rest,
it gives median error **−0.008 m** and 90% coverage of **0.889**.

---

## Testing

```bash
python -m pytest tests/civica/ -q      # 70 tests
```

`dist.py` and `scoring.py` are tested first and hardest, because everything
depends on them and a silent error there would not crash anything — it would
quietly poison every number. Where scipy has the same family it is used as the
oracle rather than trusting the implementation against itself. The tests also
pin: the CRPS grid estimator against the closed form (+0.003% at K=199), the
Jacobian and its zero gradient, the exactness of `affine_map`, `gradcheck` on
every head, that the quantile head's crossing rate is exactly zero, and that an
untrained head reproduces the pooled-shape baseline. `test_models.py` adds the
save/restore round-trip that the persisted production model depends on, and
checks the manifest detects a changed case table.

---

## Known limits

1. **17 Danish spatial blocks** bounds everything. Every headline number carries
   a block-level bootstrap interval, and differences that do not survive it are
   not claimed.
2. **Roughly 40% of the Danish pool sits within 25 km of Odense**, with nothing
   between 25 and 50 km, so the Odense-excluded model genuinely extrapolates.
3. **Only `log_ratio` is predictable.** The model is, in effect, a learned scale
   correction with a well-calibrated shape attached. That is worth saying plainly
   rather than presenting it as more.
5. **The DK+GER learned models are not yet run to completion** — the baselines
   are, and they carry the cross-country result in point 1. Running
   `python -m civica fit --variant dkger_weekly --models nn:johnsonsu` finishes it;
   it takes roughly half an hour on 17k cases.
4. **The window mode matters and is a knob.** `matched` reproduces the deployment
   footprint and its bias; `mixed` decorrelates the climate anomaly from calendar
   year (within-year spread 0.24 → 0.82) at the cost of diluting that bias. Both
   are built and compared.
