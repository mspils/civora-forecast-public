"""Typed config, loaded from ``configs/distribution.yaml`` in this package.

Frozen dataclasses rather than a dict so a typo in the YAML is a ``TypeError``
at load time and not a silently-defaulted hyperparameter three hours into a
sweep. Every field has a default, so the YAML only carries deviations.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml

from civica import paths


@dataclass(frozen=True)
class Quality:
    """Gates that decide which wells may be *training* wells.

    A training well's own record has to be long and complete enough that its
    empirical distribution is a usable stand-in for its climatology.
    """

    min_span_years: float = 5.0
    #: Loose floor against near-empty records, not a bias test. Several 12 y DK
    #: records are under 50% observed.
    min_coverage: float = 0.50
    #: The real seasonal gate: every calendar month must appear in this many
    #: distinct years. A well that never observes late summer cannot supply an
    #: all-season climatology no matter how long it ran.
    min_month_years: int = 3
    #: Floor on how much data is actually present, in years-equivalent
    #: (``n_obs * cadence_days / 365.25``). Expressed this way rather than as a
    #: raw observation count so the dk_daily and dk_weekly variants gate
    #: identically -- a count of 200 is four years of weekly data but seven
    #: months of daily, which would make the two "controls" incomparable.
    min_observed_years: float = 3.0
    #: Guards against flatlined loggers.
    min_range_m: float = 0.05
    #: Median depth to water below terrain. Depth-below-terrain thresholds are
    #: only physical for shallow, plausibly unconfined wells, and the Odense
    #: targets sit at 1.45-3.02 m. Applied to both sources.
    max_depth_water_m: float | None = 10.0
    #: GER-only borehole depth (not depth to water; corr is only 0.38 and it is
    #: 29% NaN). Off by default -- see the plan's assumption note.
    ger_max_borehole_depth_m: float | None = None
    #: Keep one time series per borehole. Several ``ts_id`` can share a
    #: ``loc_id`` -- different filters in the same borehole, measuring the same
    #: water at slightly different depths. They are near-duplicates, and the
    #: right fix is to use one of them, not to drop their neighbours from
    #: training. Costs 25 of 155 eligible Danish wells; GER has no equivalent
    #: grouping, so every GER well is its own representative.
    dedupe_loc_id: bool = True
    #: Gaps longer than this are "well offline"; reported, not filled.
    structural_gap_days: int = 21


@dataclass(frozen=True)
class Window:
    """How a long record is truncated into the stub the model actually sees."""

    #: ``matched`` reproduces the Odense footprint: 2025-11-05..20 install,
    #: running to 2026-06-09, i.e. ~7 months over one recharge season with no
    #: late-summer minimum. That footprint biases the median up and the upper
    #: tail down, so it is not interchangeable with a random window.
    mode: str = "matched"
    matched_start_month: int = 11
    matched_start_day: int = 5
    matched_stub_months: int = 7
    #: ``random`` mode: uniform install dates x these durations.
    stub_months: tuple[int, ...] = (3, 7, 12, 24)
    n_origins: int = 20
    #: Cap per well. GER at 3207 wells would otherwise swamp DK's ~1.5 k cases;
    #: this is about compute, since per-well weighting already handles the
    #: statistics.
    windows_per_well: int = 6
    min_stub_obs: int = 30
    #: Cases whose stub is flatter than this are dropped: y = (x - m)/IQR blows
    #: up and the NLL tail goes with it.
    min_iqr_stub_m: float = 0.02
    #: Exclude the stub window from the target sample. Shifts the estimand by
    #: -0.028 stub-IQR (negligible), but makes the objective out-of-sample the
    #: way deployment is.
    exclude_stub: bool = True
    seed: int = 42


@dataclass(frozen=True)
class Splits:
    """Buffered spatial-block CV.

    ``loc_id`` grouping does not block spatial leakage, and the DK pool is a
    dense municipal cluster on Funen plus a sparse remainder -- only ~21 blocks
    at 25 km, with roughly half of the pool within 25 km of Odense.
    """

    n_folds: int = 5
    block_km: float = 25.0
    #: Drop training wells within this distance of any validation well. This is
    #: a blunt instrument and it is deliberately small: the near-duplicates it
    #: used to be protecting against are handled properly by
    #: ``quality.dedupe_loc_id``, and what is left for the buffer to do is the
    #: arbitrary-grid-boundary case -- two wells a kilometre apart that happen to
    #: straddle a block line.
    #:
    #: Measured on the Danish pool, mean minimum train-validation distance
    #: against the share of training wells discarded:
    #:
    #:    0 km -> 2.3 km apart, 0% dropped      (straddlers survive)
    #:    5 km -> 19.0 km,      7% dropped      (the knee)
    #:   10 km -> 37.3 km,     20% dropped
    #:   15 km -> 43.0 km,     33% dropped
    #:
    #: 5 km buys almost all the separation for a fraction of the cost. Set 0 to
    #: turn the buffer off entirely and rely on block grouping alone.
    buffer_km: float = 5.0
    seed: int = 0
    #: Odense target centroid, for the production model's holdout.
    odense_lon: float = 10.4133
    odense_lat: float = 55.4128
    holdout_radius_km: float = 15.0


@dataclass(frozen=True)
class Scoring:
    """Everything about how a distribution is turned into numbers."""

    #: Midpoint pinball grid for CRPS. Measured discretisation bias against the
    #: closed-form Gaussian: +0.011% at K=99, +0.003% at K=199, +0.001% at K=499.
    crps_grid_k: int = 199
    #: Quantile levels the quantile head is trained on and every head is
    #: persisted at.
    knot_quantiles: tuple[float, ...] = (
        0.005, 0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50,
        0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.975, 0.99, 0.995,
    )
    #: Levels quoted in the scoreboard and the report.
    report_quantiles: tuple[float, ...] = (0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.98)
    #: Depth-below-terrain thresholds for the exceedance curves, in metres.
    depths_m: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0)
    #: Central-interval coverages to check calibration at.
    coverage_levels: tuple[float, ...] = (0.8, 0.9)


@dataclass(frozen=True)
class Statics:
    """Cross-country harmonisation of the site descriptors."""

    #: Features are used at their **actual values**. Site descriptors are
    #: physical quantities -- metres of elevation, mm/a of recharge -- and a
    #: model should see them as such.
    #:
    #: A numeric feature whose DK-vs-GER rank AUC exceeds this threshold is
    #: replaced by its within-country percentile rank instead. That is off by
    #: default (1.0 = never), because the argument for it did not survive
    #: measurement: regressed against the scale-inflation label and aggregated to
    #: blocks, elevation is a real effect in Germany (-0.047 per 100 m, 90% CI
    #: [-0.064, -0.029], 383 blocks) and simply unmeasurable in Denmark (90% CI
    #: [-0.75, +0.62] over 17 blocks). Ranking would have discarded a physical
    #: quantity to guard against a risk this data cannot demonstrate.
    #:
    #: The AUC is still measured and reported for every feature, as a diagnostic.
    #: Set 0.75 to reinstate the rank transform for the separable columns.
    country_auc_max: float = 1.0
    #: Add the ~20 descriptors Germany records and Denmark does not -- borehole
    #: depth, screen length and position, aquifer medium, permeability class,
    #: percolation rate, the extra MOHP terms.
    #:
    #: Only meaningful for a Germany-only run. They are blocked by default
    #: because a model leaning on them could not be applied to a Danish well at
    #: all, and median-imputing them for Denmark would create a country
    #: indicator the model can exploit in training and never has at deployment.
    #: Turned on, they answer a question worth asking directly: what is the
    #: borehole metadata Denmark does not collect actually worth?
    include_ger_only: bool = False


@dataclass(frozen=True)
class Trunk:
    hidden: tuple[int, ...] = (128, 128)
    dropout: float = 0.1


@dataclass(frozen=True)
class Optim:
    lr: float = 3e-3
    weight_decay: float = 1e-2
    batch_size: int = 128
    max_epochs: int = 300
    warmup_epochs: int = 5
    patience: int = 25
    grad_clip: float = 5.0
    #: Target values drawn per case per training epoch. Sits just below the 5th
    #: percentile of n_target (289 for DK weekly), so sampling is genuinely
    #: without replacement, and it equalises per-well weight automatically --
    #: a GER well has ~1650 weekly values against a 5 y DK well's ~429.
    m_target: int = 256
    num_workers: int = 4
    seed: int = 0


@dataclass(frozen=True)
class Model:
    #: Family the sklearn route regresses the parameters of. Must appear in
    #: ``label_families``.
    family: str = "johnsonsu"
    #: Families fitted once per well at case-build time, for the sklearn route.
    #: The torch route needs none of this -- it trains on the target values
    #: directly -- so this list exists solely to give ``sk:*`` something to
    #: regress toward.
    #:
    #: One by default because that is all the configured route consumes, and
    #: each family costs real time on a big pool (per 2865 wells: gaussian
    #: ~2.2 min, shash ~4.9, johnsonsu ~6.5). List several to sweep the sklearn
    #: route across families without rebuilding the windows, climate and folds,
    #: none of which depend on the family.
    label_families: tuple[str, ...] = ("johnsonsu",)
    #: MDN components.
    n_components: int = 3
    trunk: Trunk = field(default_factory=Trunk)
    optim: Optim = field(default_factory=Optim)


@dataclass(frozen=True)
class Config:
    quality: Quality = field(default_factory=Quality)
    window: Window = field(default_factory=Window)
    splits: Splits = field(default_factory=Splits)
    statics: Statics = field(default_factory=Statics)
    scoring: Scoring = field(default_factory=Scoring)
    model: Model = field(default_factory=Model)
    variant: str = "dkger_weekly"

    def hash(self) -> str:
        """Short stable digest, recorded next to every artefact."""
        blob = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


def _build(cls, data: Any):
    """Recursively instantiate nested dataclasses from plain dicts.

    ``from __future__ import annotations`` makes ``Field.type`` a string, so the
    hints have to be resolved against this module's globals before the nested
    dataclasses can be recognised.
    """
    if not is_dataclass(cls) or data is None:
        return data
    hints = get_type_hints(cls)
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise TypeError(f"{cls.__name__}: unknown config key(s) {sorted(unknown)}")
    kwargs = {}
    for name, value in data.items():
        ftype = hints[name]
        if is_dataclass(ftype):
            kwargs[name] = _build(ftype, value)
        elif isinstance(value, list):
            kwargs[name] = tuple(value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def load(path: Path | str | None = None, **overrides) -> Config:
    """Load the YAML, then apply flat CLI overrides like ``variant="dk_daily"``.

    Overrides use dotted paths for nested fields: ``load(p, **{"window.mode": "random"})``.
    """
    path = Path(path) if path is not None else paths.CONFIG_DEFAULT
    raw = yaml.safe_load(path.read_text()) if path.exists() else {}
    cfg = _build(Config, raw or {})

    for key, value in overrides.items():
        if value is None:
            continue
        cfg = _override(cfg, key.split("."), value)
    return cfg


def _override(obj, keys: list[str], value):
    """Return a copy of the frozen dataclass tree with one leaf replaced."""
    import dataclasses

    head, rest = keys[0], keys[1:]
    if not any(f.name == head for f in fields(obj)):
        raise KeyError(f"{type(obj).__name__} has no field {head!r}")
    inner = getattr(obj, head)
    new = _override(inner, rest, value) if rest else value
    return dataclasses.replace(obj, **{head: new})
