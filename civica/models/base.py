"""What every model in this package is, and the contract they all satisfy.

A baseline, a ridge regression and a neural network differ only in how they turn
features into a quantile curve. Everything after that -- CRPS, NLL, coverage,
conversion to metres, the skill scores -- is identical, so it is written once
here and none of it is a model's business.

The consequence worth naming: **a baseline is a model that ignores its training
data.** Forcing "do nothing" and "a mixture density network" down the same
predict-and-score path is what makes ``skill_vs_pooled`` a real comparison
rather than two numbers computed separately and subtracted.

Every model returns a quantile curve on a fixed knot grid, plus optionally a
log-density. Models without a density (the quantile head, the empirical
baselines) report NLL as NaN -- by construction and visibly, not by omission.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from civica import scoring


@dataclass
class Batch:
    """One fold's worth of cases, with the target values resolved.

    ``y`` is padded to the longest target in the batch and ``mask`` marks the
    real entries, so a well with 300 observations and one with 1600 can be
    scored in the same call without the padding contaminating any metric.
    """

    case_id: np.ndarray
    x: np.ndarray                     # (n, n_features)
    y: np.ndarray                     # (n, L) padded
    mask: np.ndarray                  # (n, L) bool
    med_stub: np.ndarray
    iqr_stub: np.ndarray
    terrain: np.ndarray
    source: np.ndarray
    well: np.ndarray
    weight: np.ndarray
    columns: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.case_id)

    #: The stub's own standardised quantile curve, attached by
    #: :func:`civica.batching.build_batch`. Only the "do nothing" baselines read it.
    stub_q_levels: np.ndarray | None = None
    stub_q_curve: np.ndarray | None = None
    #: Per-case regression targets for the sklearn route, derived exactly from
    #: the per-well family fit. None when no labels were built.
    labels: np.ndarray | None = None
    label_names: tuple[str, ...] = ()

    def subset(self, idx) -> Batch:
        out = Batch(self.case_id[idx], self.x[idx], self.y[idx], self.mask[idx],
                    self.med_stub[idx], self.iqr_stub[idx], self.terrain[idx],
                    self.source[idx], self.well[idx], self.weight[idx], self.columns)
        out.stub_q_levels = self.stub_q_levels
        out.label_names = self.label_names
        if self.stub_q_curve is not None:
            out.stub_q_curve = self.stub_q_curve[idx]
        if self.labels is not None:
            out.labels = self.labels[idx]
        return out


class Model(abc.ABC):
    """Features in, quantile curve out.

    ``name`` is what appears in the scoreboard. ``has_density`` decides whether
    NLL is reported or recorded as NaN.
    """

    name: str = "model"
    has_density: bool = False

    @abc.abstractmethod
    def fit(self, train: Batch, cfg) -> Model:
        """Baselines ignore ``train`` beyond whatever pooled statistic they need."""

    @abc.abstractmethod
    def predict_quantiles(self, batch: Batch, q: np.ndarray) -> np.ndarray:
        """``(n, len(q))``, non-decreasing along q, in stub-anchored y units."""

    def logpdf(self, batch: Batch) -> np.ndarray | None:
        """``(n, L)`` log density at each target value, or None if there is none."""
        return None

    def params(self, batch: Batch) -> np.ndarray | None:
        """Raw distribution parameters, for the artefact. None if not parametric."""
        return None

    def save(self, path) -> None:
        """Persist a fitted model. Default: pickle the whole object."""
        import joblib

        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path / "model.joblib")

    def restore(self, path, cfg):
        """Rebuild from :meth:`save`. Returns the loaded model, not self."""
        import joblib

        return joblib.load(path / "model.joblib")


def score(model: Model, batch: Batch, cfg, *, chunk: int = 128) -> pd.DataFrame:
    """Every reported metric for one model on one batch of cases.

    The single scoring path. CRPS comes from the pinball-integral estimator, for
    every model alike, so a Gaussian and a mixture are never compared through two
    different CRPS implementations.

    Chunked over cases because the pinball intermediate is
    ``(cases, targets, q_levels)``: a whole fold at once would be ~3400 x 1669 x
    199, tens of gigabytes. 128 cases keeps the working set in the tens of MB and
    changes no result -- the metrics are per-case and independent.
    """
    if len(batch) > chunk:
        return pd.concat(
            [score(model, batch.subset(np.arange(i, min(i + chunk, len(batch)))), cfg,
                   chunk=chunk) for i in range(0, len(batch), chunk)],
            ignore_index=True)

    knots = np.asarray(cfg.scoring.knot_quantiles)
    grid = scoring.q_grid(cfg.scoring.crps_grid_k)

    q_knots = model.predict_quantiles(batch, knots)
    q_fine = model.predict_quantiles(batch, grid)

    crps_y = scoring.crps_from_quantiles(batch.y, q_fine, grid, mask=batch.mask)
    pb = scoring.pinball(batch.y, model.predict_quantiles(batch, np.array([0.1, 0.5, 0.9])),
                         np.array([0.1, 0.5, 0.9]), mask=batch.mask)

    lp = model.logpdf(batch)
    nll_y = scoring.nll(lp, mask=batch.mask) if lp is not None else np.full(len(batch), np.nan)

    out = pd.DataFrame({
        "case_id": batch.case_id,
        "well": batch.well,
        "source": batch.source,
        "model": model.name,
        "crps_y": crps_y,
        "crps_m": scoring.crps_to_metres(crps_y, batch.iqr_stub),
        "nll_y": nll_y,
        "nll_m": scoring.nll_to_metres(nll_y, batch.iqr_stub),
        "pinball_q10": pb[:, 0], "pinball_q50": pb[:, 1], "pinball_q90": pb[:, 2],
        "crossing_rate": (np.diff(q_fine, axis=1) < 0).mean(axis=1),
    })

    # Calibration: does an 80% interval actually contain 80% of the record?
    for level in cfg.scoring.coverage_levels:
        lo = model.predict_quantiles(batch, np.array([(1 - level) / 2]))[:, 0]
        hi = model.predict_quantiles(batch, np.array([1 - (1 - level) / 2]))[:, 0]
        out[f"cover{int(level * 100)}"] = scoring.coverage(batch.y, lo, hi, mask=batch.mask)

    # Absolute error at the reported levels, in metres -- the decision-relevant
    # view, and the one where a compressed upper tail shows up plainly.
    truth = scoring.empirical_quantiles(batch.y, cfg.scoring.report_quantiles, batch.mask)
    pred = model.predict_quantiles(batch, np.asarray(cfg.scoring.report_quantiles))
    for i, q in enumerate(cfg.scoring.report_quantiles):
        out[f"err_q{int(round(q * 100)):02d}_m"] = (pred[:, i] - truth[:, i]) * batch.iqr_stub

    for i, q in enumerate(knots):
        out[f"knot_q{int(round(q * 1000)):03d}"] = q_knots[:, i]
    return out
