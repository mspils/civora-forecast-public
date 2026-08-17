# `civica/` — code map and control flow

Companion to `README.md`. That file says *what the package concludes*; this one
says *how it is put together and what runs when*.

---

## 1. The shape of the thing

Four CLI subcommands, one library beneath them. Each command consumes the
previous command's artefact and nothing else, so any stage can be re-run alone.
(`fit` has two modes — cross-validate, or `--final` for the production model.)

```mermaid
flowchart LR
    RAW[("raw CSVs<br/>DK + GER")] --> DATA["<b>civica data</b>"]
    DATA --> A1[("gwl_*.parquet<br/>wells.parquet<br/>statics_shared.parquet")]
    A1 --> CASES["<b>civica cases</b>"]
    CASES --> A2[("cases_TAG.parquet<br/>folds_TAG.parquet<br/>well_labels_TAG.parquet")]
    A2 --> FIT["<b>civica fit</b><br/>cross-validate"]
    A2 --> FINAL["<b>civica fit --final</b><br/>production model"]
    FIT --> A3[("predictions_TAG.parquet")]
    FINAL --> A5[("final/TAG__model/<br/>module.pt + manifest.json")]
    A3 --> REPORT["<b>civica report</b>"]
    A5 --> REPORT
    REPORT --> A4[("scoreboard.parquet<br/>odense_*.parquet<br/>figures/*.png")]
```

`fit` and `fit --final` produce different things from the same cases.
Cross-validation gives one model per fold, each missing a different fifth of the
data — good for scoring, but none of them is *the* model. `--final` trains on
every eligible well minus the target neighbourhood, a set matching no fold, and
persists it; `report` loads that rather than retraining.

`TAG` is `<variant>__<window mode>`, e.g. `dkger_weekly__matched`. The mode is
part of the filename because a matched-footprint case set and a mixed one are
different training problems and must not overwrite each other.

**Two output roots, and the separation is enforced.** Prepared data goes to
`dataset/denmark_data/civica/`; run output to `logs/civica_dist/`. `paths.py`
raises at import if any output path resolves inside `logs/civica/`, which belongs
to the older `thresholds/` package.

---

## 2. What each file does

### Infrastructure

| file | role |
|---|---|
| `paths.py` | Every artefact path, in one place. Owns the `TAG` convention (`tag()` / `pool_variant()`) and the assertion that nothing writes into `thresholds/`'s output. |
| `config.py` | Frozen nested dataclasses + YAML loader. A typo in the YAML is a `TypeError` at load time, not a silently-defaulted hyperparameter. `Config.hash()` fingerprints a run. |
| `__main__.py` | The four subcommands. Thin — each one loads config, calls into the library, prints a table. |

### Stage 1 — `civica data`

| file | role |
|---|---|
| `pool.py` | Raw CSVs → three long-format parquets (`dk_daily`, `dk_weekly`, `ger_weekly`). Applies the mandatory groundwater station filter to DK; resamples DK to GER's Monday anchor for the weekly pools. **No interpolation, no gap filling, no outlier removal** — only same-day duplicate averaging. |
| `wells.py` | One row per well: record statistics, quality flags, spatial keys, and the two eligibility decisions (`eligible_train`, `eligible_target`). Also marks `is_loc_representative` — one time series per borehole. |
| `spatial.py` | EPSG:3035 projection, block keys, greedy size-balanced block→fold assignment, and the spatial buffer. No civica-specific logic; pure geometry. |
| `statics.py` | Harmonises the two static tables into one feature matrix. Holds the `BROKEN` / `LEAKY` / `GER_ONLY` guard dicts (requesting one **raises**). Features enter at their actual values; DK-vs-GER separability is measured and reported as a diagnostic, not acted on. |
| `climate.py` | Window recharge anomaly. Two backends: ERA5 grid for DK, each well's own bundled HYRAS/DWD columns for GER. Not called by `data` — invoked from `cases`, since anomalies are per-window. |

### Stage 2 — `civica cases`

| file | role |
|---|---|
| `features.py` | `stub_features()` — the ~20 descriptors computable from a stub alone. Holds the `BANNED` set and `assemble()`, which joins stub features to site statics and raises on any banned name. |
| `cases.py` | The case builder. Generates stub windows, slices them, computes truth summaries, attaches climate + features, assigns folds, and fits the per-well distribution labels. |

### The distribution core (used by everything downstream)

| file | role |
|---|---|
| `dist.py` | **The keystone.** One definition per family (`gaussian`, `johnsonsu`, `shash`, `mdn`), written against ops both numpy and torch provide and dispatched on argument type — so "Johnson SU" means one thing in both the sklearn and torch routes. Also `affine_map` (exact parameter transport) and `fit_by_crps` (family fitting). |
| `scoring.py` | Proper scoring rules and the y↔metres conversion. One CRPS estimator (pinball-integral on a 199-point grid) used by *every* model, so a Gaussian and a mixture are never compared through two different implementations. |

### Stage 3 — `civica fit`

| file | role |
|---|---|
| `batching.py` | `RaggedPool` (contiguous values + per-well offsets) and `build_batch()`. Resolves case rows into padded, masked target arrays without duplicating the pool. |
| `models/base.py` | The `Batch` dataclass, the `Model` ABC (`fit`, `predict_quantiles`, `logpdf`, `params`, `save`, `restore`), and `score()` — the single scoring path every model goes through. |
| `models/baselines.py` | Seven non-fitted or trivially-fitted references, including two oracles that bound what is achievable. |
| `models/sk_indirect.py` | The sklearn route: features → label vector → family parameters → quantile curve, with inner-CV shrinkage per label. |
| `models/nn/` | The torch route (see §5). |
| `models/registry.py` | Name→model, the cross-validation loop, prediction persistence (with the case-table fingerprint guard), and scoreboard aggregation. |

### Stage 4 — `civica report`

| file | role |
|---|---|
| `evaluate.py` | Scoreboard assembly, paired block bootstrap, calibration and tail-bias tables. |
| `predict.py` | The deliverable. Loads (or fits once and persists) the production model with the Odense neighbourhood held out, predicts the six targets, converts to depth below terrain and exceedance curves. |
| `plots.py` | Six figures. Fixed categorical palette, never cycled, so a well keeps its colour across figures. |

---

## 3. Control flow: preprocessing

```mermaid
flowchart TD
    subgraph data["civica data"]
        P1["pool.write() x3"] --> P2["wells.write()"]
        P2 --> P3["statics.write()"]
    end
    P1 -.->|"station_filter.allowed_ts_ids()"| SF["preprocessing_scripts/<br/>station_filter.py"]
    P2 -.->|"to_laea, block_key,<br/>haversine_km"| SP["spatial.py"]
    P3 -.->|"country_auc()<br/>reported, not acted on"| AUC{{"statics_schema.json"}}
```

**`pool.write(name)`** — glob CSVs → `read_dk` / `read_ger` per file → optional
`resample_weekly` → concat → sort by `(well, date)` → parquet + provenance JSON.
`well` (`"DK_35230"` / `"MW_1"`) is the key throughout, never `site_id`: DK and
GER numbering collide.

**`wells.write(cfg)`** — for each of the three pools, `_record_stats` per well
(span, coverage, `observed_years`, per-month year counts, moments, quantiles) →
join DK location metadata / GER static metadata → project to EPSG:3035 → block
keys and distance-to-Odense → `_flag_and_gate` → `_mark_representatives`.

`observed_years = n_obs × cadence_days / 365.25` is deliberately cadence-invariant
so `dk_daily` and `dk_weekly` gate on the same physical quantity.

**`statics.write(cfg)`** — concat the shared columns of both tables, apply each
feature's transform, and encode: aspect → sin/cos, HYSOG → one-hot over the union
vocabulary, CLC → level-1 one-hot + a change flag. Features enter at their
**actual values** — metres of elevation, mm/a of recharge.

`country_auc()` is still computed for every numeric feature and written to
`statics_schema.json`, but as a *diagnostic*, not a decision: it says
`Elevation` (0.89) and `GWN1000_GR` (0.78) identify the country almost perfectly,
which is worth knowing. `statics.country_auc_max` below 1.0 turns the
within-country rank transform back on; it defaults to 1.0 (off) because the
argument for it did not survive measurement — elevation is a real effect in
Germany (−0.047 per 100 m, 90% CI [−0.064, −0.029] over 383 blocks) and
unmeasurable in Denmark (CI spans [−0.75, +0.62] over 17 blocks).

---

## 4. Control flow: case construction

```mermaid
flowchart TD
    W["wells.for_variant()"] --> EL{"eligible_train<br/>+ is_loc_representative?"}
    EL -->|yes| GEN["generate_windows()<br/>matched / random / mixed"]
    GEN --> ROWS["_case_rows()"]
    ROWS --> CHK{"n_stub >= min<br/>IQR >= min<br/>n_target >= 100?"}
    CHK -->|yes| CASE["case row:<br/>anchor + target index<br/>+ truth quantiles"]
    CASE --> CL["_attach_climate()"]
    CL --> FE["_attach_features()"]
    FE --> FO["_assign_folds()"]
    FO --> LB["_well_labels()"]
    LB --> OUT[("cases / folds / well_labels")]
```

Three things worth knowing about this stage:

**The target is stored as an index, not as values.** A case records
`(target_lo, target_hi)` — the half-open row range its stub occupies inside that
well's slice of the pool. Excluding the stub is then
`concat(block[:lo], block[hi:])`, an index operation. Materialising the values
would mean tens of millions of duplicated observations, since a German well
contributes six windows over the same 1669-point record.

**Labels are fitted once per well, not once per case.** `_well_labels()` fits the
family to the well's *own* record in its own robust space. `case_labels()` then
derives the per-case label by an exact affine map — available because every family
here is location-scale in its first two parameters. Refitting per case would
inject stub noise into the label the regressor is asked to reproduce.

**Folds are a function of the case table**, computed here rather than in a
separate command, so the ordering cannot be got wrong.

---

## 5. Control flow: training

```mermaid
flowchart TD
    CLI["civica fit --models ..."] --> EXP["registry.expand()"]
    EXP --> CV["registry.cross_validate()"]
    CV --> BB["batching.build_batch()"]
    BB --> LOOP{"for fold in folds"}
    LOOP --> SPL["batching.split()<br/>train / val / buffered_out"]
    SPL --> BLD["registry.build(name, cfg)"]
    BLD --> FIT["model.fit(train, cfg)"]
    FIT --> SC["base.score(model, val, cfg)"]
    SC --> LOOP
    LOOP -->|done| WR["registry.write_predictions()<br/>(fingerprint guard)"]
```

Every model — `stub_empirical`, `sk:hgb`, `nn:johnsonsu` — enters at
`registry.build()` and is scored by `base.score()`. **A baseline is a model that
ignores its training data**, and forcing them all down one predict-and-score path
is what makes the skill scores a real comparison rather than numbers computed
separately and subtracted.

`base.score()` chunks over cases (128 at a time) because the pinball intermediate
is `(cases × targets × q_levels)` — a whole fold at once would be tens of GB.

### Inside the torch route

```mermaid
flowchart TD
    TD["TorchDistribution.fit()"] --> SBW["_split_by_well()<br/>inner train/val, whole wells"]
    SBW --> LM["CivicaLitModule"]
    LM --> TR["Trunk: MLP, output weights zeroed"]
    LM --> HD["Head.init_bias_(pooled_y)"]
    HD --> POOL["untrained model == pooled-shape baseline"]
    LM --> LT["lightning.Trainer"]
    LT --> TS["training_step: head.loss()<br/>M=256 targets resampled per epoch"]
    LT --> VS["validation_step: full target sample<br/>monitor val/crps_m"]
    VS --> CKPT["EarlyStopping + ModelCheckpoint<br/>on val/crps_m"]
```

Four design points, each load-bearing:

1. **The inner validation split is carved out of the training fold by whole
   wells**, never from the outer fold. Otherwise checkpoint selection would be
   tuned on the data the model is about to be scored on.
2. **`init_bias_` makes the untrained model *be* the pooled-shape baseline** (the
   trunk's output weights are zeroed, so it emits exactly its bias). Training can
   only improve on the strongest unconditional estimator, and a training curve
   becomes readable.
3. **Training draws M=256 target values per case, resampled each epoch;
   validation uses the full sample.** The draw equalises per-well weight — a
   German well has ~1650 weekly values against a short Danish well's ~260 — and
   resampling is an unbiased estimator plus augmentation. Validation must not be
   noisy, because early stopping reads it.
4. **Selection is on `val/crps_m`, not the training loss.** NLL is the objective
   but `log(IQR_stub)` spans ~6.5 nats across the pool, so NLL in metres is only
   meaningful in a paired comparison.

---

## 6. Control flow: evaluation and delivery

```mermaid
flowchart TD
    RP["civica report"] --> SB["evaluate.scoreboard()"]
    SB --> SUM["registry.summarise()<br/>aggregate at BLOCK level"]
    SUM --> SK["registry.add_skill()"]
    RP --> CT["evaluate.comparison_table()<br/>paired block bootstrap"]
    RP --> TB["evaluate.tail_bias()"]
    RP --> PR["predict.predict()"]
    PR --> LOAD["production_model()<br/>load if fresh, else fit once"]
    LOAD --> MAN{"manifest matches<br/>config + cases + holdout?"}
    MAN -->|yes| USE["restore from disk"]
    MAN -->|no| REFIT["refit and save"]
    PR --> TC["build_target_cases()<br/>_footprint() truncation"]
    TC --> INV["quantiles -> metres -> depth<br/>-> exceedance curve"]
    RP --> PL["plots.all_figures()"]
```

**Aggregation is at block level.** Cases from one well are near-duplicates and
wells in one 25 km block are not independent; a case-level mean would report
several times more precision than the data supports. The case-level number is
kept alongside only so the difference is visible.

**Comparisons are paired and bootstrapped over blocks.** `block_bootstrap()`
intersects two models on `case_id`, averages the paired difference within each
block, then resamples blocks. A claim that does not survive that interval is not
made.

**The production model is loaded, not refitted.** `production_model()` checks a
manifest carrying the config hash, the case fingerprint and the holdout radius. A
mismatch on any of them reports *which* field differs and refits, rather than
silently predicting for wells the model never saw — the same failure mode the
predictions fingerprint guard exists to prevent, in the one place where the
output is the actual deliverable.

**`_footprint()` truncation matters.** A target well whose record is longer than
the deployment footprint is truncated before prediction. Without it, `DK_28399`'s
full 2.74 years put `frac_year` five times outside anything in training and the
model extrapolated to a q98 water level 12.6 m *above* terrain.

---

## 7. Key data structures

**`Batch`** (`models/base.py`) — one fold's cases with targets resolved.
`y` is `(n, L)` padded, `mask` marks real entries, so a 260-point Danish record
and a 1650-point German one score in the same call. Carries `stub_q_curve` (for
the do-nothing baselines) and `labels` (for the sklearn route). `subset()`
propagates all of it.

**`RaggedPool`** (`batching.py`) — one contiguous `float64` array plus
`{well: (offset, length)}`. `stub()` and `target()` are slices.

**`Head`** (`models/nn/heads.py`) — four methods: `forward` (raw → constrained
params, where the soft clamps live), `icdf` (**the one required method**), `nll`,
`init_bias_`. Everything else — CRPS, reported quantiles, coverage, crossing
rate, metre conversion — is computed from `icdf` alone.

---

## 8. Extension points

| to add… | do this | nothing else changes |
|---|---|---|
| a torch head | subclass `Head`, implement 4 methods, `@register("name")` | CRPS/quantiles/coverage come free from `icdf` |
| a distribution family | add `logpdf`/`icdf` to `dist.py` + a `FAMILIES` entry | both routes and `fit_by_crps` pick it up |
| a baseline | subclass `Model`, add to `BASELINES` | scored by the same path as the networks |
| an sklearn regressor | add to `REGRESSORS` in `sk_indirect.py` | `sk:all` expands to it |
| a stub feature | add to `stub_features()` | assembled and standardised automatically |
| a pool variant | add to `VARIANT_POOLS` in `paths.py` | — |
| persistence for a new model type | override `save`/`restore` on the `Model` | the default pickles the object |

---

## 9. Invariants the code enforces

These are checks rather than conventions — each one raises or drops rather than
warning.

1. **No output under `logs/civica/`** — `paths._assert_disjoint()` at import.
2. **Broken/leaky/GER-only features raise** — `statics.check_allowed()`,
   `features.check_not_banned()`.
3. **Predictions from a different case table are dropped, not merged** —
   `registry.write_predictions()` compares a `case_fingerprint`. Case ids are
   renumbered from zero on every rebuild, so without this two builds silently
   combine into one incomparable scoreboard. *(A missing fingerprint means
   "unknown", which is kept with a warning — treating it as "mismatched" once
   deleted ten models' results.)* The same check guards the saved production
   model via its `manifest.json`.
4. **The quantile head cannot produce crossing quantiles** — cumulative-softplus
   parameterisation, asserted at exactly 0 in the tests.
5. **Padding never reaches a metric** — every reduction in `scoring.py` takes an
   optional mask, tested against poisoned padding.

---

## 10. Tests

```bash
python -m pytest tests/civica/ -q      # 70 tests
```

`tests/civica/test_dist.py` (35) is the load-bearing set: densities integrate to
1, `icdf` inverts `cdf`, numpy and torch agree to 1e-9, the grid CRPS matches the
closed form to +0.003%, the Jacobian contributes zero gradient, `affine_map`
round-trips, and every family is cross-validated **against scipy** where scipy has
it — rather than against itself.

`tests/civica/test_models.py` (8) pins the save/restore round-trip the persisted
production model depends on, and that the manifest detects a changed case table.

`tests/civica/test_heads.py` (27) pins the head contracts: an untrained head
reproduces the pooled shape, quantile crossings are exactly zero, extreme raw
outputs stay finite, masked losses ignore padding, and `gradcheck` passes in
float64.
