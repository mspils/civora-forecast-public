"""The bars every learned model has to clear.

These are not filler. The earlier effort's headline finding was that fitted
models kept losing to structured ones, so the honest test is to publish the
comparison rather than to assume it goes the right way. Two of these are
deliberately trivial, and if a neural network cannot beat them decisively then
that is the result.

``stub_empirical``
    Do nothing: report the stub's own empirical distribution as if seven months
    were the climatology. This is what a practitioner has without a model.

``stub_gaussian``
    A Gaussian on the stub's own moments. Exists so NLL has a naive reference at
    all -- an empirical distribution has no density, so ``stub_empirical`` cannot
    provide one.

``pooled_shape``
    One constant standardised quantile curve, the pooled median across training
    cases, applied to every well regardless of anything about it. The strongest
    *unconditional* estimator, and therefore the real bar: any conditional model
    that fails to beat it is not using its features.

``pooled_shape_seasonal``
    The same, looked up by start-month and duration bucket. A table, not a fit.
    Separates "knowing the window shape helps" from "knowing the site helps".

``moments_inflated``
    The incumbent from the earlier effort: correct the stub's scale by the share
    of variance a single-year window cannot observe, then apply the pooled shape.
    The thing to beat.

Plus two oracles that bound what is achievable and split the remaining error:

``oracle_scale``
    The true IQR with the pooled shape. Isolates how much of the error is scale.

``oracle_family``
    The family fitted directly to the well's own target sample. The floor for
    that family: the gap down to it is estimation error, the gap below it is
    misspecification.

Every one is fold-safe -- anything pooled is computed from the training batch
only, never from all cases.
"""

from __future__ import annotations

import numpy as np

from civica import dist, scoring
from civica.models.base import Batch, Model

#: The knot grid the pooled shapes are stored on. Fine enough that
#: interpolation error is far below the differences being measured.
POOL_Q = np.concatenate([[0.001, 0.0025], np.linspace(0.005, 0.995, 199), [0.9975, 0.999]])


def _masked_quantiles(y, mask, q) -> np.ndarray:
    """Pooled quantiles over every valid target value in a batch."""
    vals = y[mask.astype(bool)]
    return np.quantile(vals, q)


class StubEmpirical(Model):
    """The stub's own distribution, in stub-anchored units.

    In y-space the stub is by construction median 0, IQR 1 -- so this model's
    prediction is the *stub's own standardised shape*, which is exactly the
    "assume seven months is the climatology" answer.
    """

    name = "stub_empirical"

    def __init__(self):
        self.shape_ = None

    def fit(self, train: Batch, cfg) -> StubEmpirical:
        # Nothing is learned. The prediction comes from each case's own stub,
        # which is carried in the batch as the standardised stub shape.
        return self

    def predict_quantiles(self, batch: Batch, q) -> np.ndarray:
        return np.stack([np.interp(q, batch.stub_q_levels, row)
                         for row in batch.stub_q_curve])


class StubGaussian(Model):
    """N(0, sd_stub) in y units -- a density where the empirical one has none."""

    name = "stub_gaussian"
    has_density = True

    def fit(self, train: Batch, cfg):
        return self

    def _params(self, batch: Batch):
        # The stub's own sd in y units, recovered from its standardised shape.
        sd = (batch.stub_q_curve[:, batch.stub_q_levels.searchsorted(0.8413)]
              - batch.stub_q_curve[:, batch.stub_q_levels.searchsorted(0.1587)]) / 2
        return np.zeros(len(batch)), np.log(np.clip(sd, 1e-3, None))

    def predict_quantiles(self, batch: Batch, q) -> np.ndarray:
        return dist.gaussian_icdf(*self._params(batch), np.asarray(q))

    def logpdf(self, batch: Batch):
        return dist.gaussian_logpdf(*self._params(batch), batch.y)

    def params(self, batch: Batch):
        return np.column_stack(self._params(batch))


class PooledShape(Model):
    """One constant standardised curve for every case. The real bar."""

    name = "pooled_shape"

    def __init__(self):
        self.curve_ = None

    def fit(self, train: Batch, cfg) -> PooledShape:
        self.curve_ = _masked_quantiles(train.y, train.mask, POOL_Q)
        return self

    def predict_quantiles(self, batch: Batch, q) -> np.ndarray:
        return np.tile(np.interp(q, POOL_Q, self.curve_), (len(batch), 1))


class PooledShapeSeasonal(PooledShape):
    """Pooled curve looked up by (start month, duration bucket).

    A table rather than a fit, so it separates "the window shape carries
    information" from "the site carries information" without a model in between.
    """

    name = "pooled_shape_seasonal"

    def __init__(self):
        super().__init__()
        self.table_: dict = {}

    @staticmethod
    def _key(batch: Batch) -> np.ndarray:
        i_m = batch.columns.index("f_mid_month_sin")
        i_c = batch.columns.index("f_mid_month_cos")
        month = np.round(np.arctan2(batch.x[:, i_m], batch.x[:, i_c])
                         / (2 * np.pi) * 12).astype(int) % 12
        dur = batch.x[:, batch.columns.index("f_frac_year")]
        return np.stack([month // 3, np.digitize(dur, [0.4, 0.8, 1.5])], 1)

    def fit(self, train: Batch, cfg) -> PooledShapeSeasonal:
        super().fit(train, cfg)
        keys = self._key(train)
        for k in np.unique(keys, axis=0):
            m = (keys == k).all(1)
            # Too few cases and the table is noise, so it falls back to pooled.
            if m.sum() >= 30:
                self.table_[tuple(k)] = _masked_quantiles(train.y[m], train.mask[m], POOL_Q)
        return self

    def predict_quantiles(self, batch: Batch, q) -> np.ndarray:
        keys = self._key(batch)
        return np.stack([np.interp(q, POOL_Q, self.table_.get(tuple(k), self.curve_))
                         for k in keys])


class MomentsInflated(PooledShape):
    """The incumbent: inflate the stub's scale, then apply the pooled shape.

    A stub confined to a single year observes the seasonal and residual parts of
    a well's variance but **none** of the interannual part, which is the largest
    of the three. It therefore recovers only about half the true standard
    deviation, and since a predicted quantile is location plus scale times a
    standardised shape, a halved scale compresses the upper tail -- which is the
    end that matters. Dividing by the observable share is the single correction
    that helped most in the earlier effort.

    The inflation factor is *learned from the training fold* here rather than
    assumed, so it stays fold-safe and adapts to cadence and window length.
    """

    name = "moments_inflated"

    def fit(self, train: Batch, cfg) -> MomentsInflated:
        super().fit(train, cfg)
        # In y units the stub always has IQR 1, so the median true IQR across
        # training cases IS the inflation factor -- no separate estimate needed.
        iqr = np.array([np.subtract(*np.percentile(row[m.astype(bool)], [75, 25]))
                        for row, m in zip(train.y, train.mask)])
        self.inflate_ = float(np.median(iqr[np.isfinite(iqr)]))
        shift = np.array([np.median(row[m.astype(bool)])
                          for row, m in zip(train.y, train.mask)])
        self.shift_ = float(np.median(shift[np.isfinite(shift)]))
        # Re-centre the pooled shape so scale and location corrections compose
        # instead of double-counting.
        c = self.curve_
        med = np.interp(0.5, POOL_Q, c)
        iqr_c = np.interp(0.75, POOL_Q, c) - np.interp(0.25, POOL_Q, c)
        self.unit_curve_ = (c - med) / max(iqr_c, 1e-6)
        return self

    def predict_quantiles(self, batch: Batch, q) -> np.ndarray:
        curve = self.shift_ + self.inflate_ * np.interp(q, POOL_Q, self.unit_curve_)
        return np.tile(curve, (len(batch), 1))


class OracleScale(PooledShape):
    """Pooled shape rescaled by each well's TRUE spread. Not a real model.

    Isolates how much of the remaining error is scale: the gap between
    ``pooled_shape`` and this is what a perfect scale predictor would buy.
    """

    name = "oracle_scale"

    def predict_quantiles(self, batch: Batch, q) -> np.ndarray:
        c = self.curve_
        med = np.interp(0.5, POOL_Q, c)
        iqr_c = np.interp(0.75, POOL_Q, c) - np.interp(0.25, POOL_Q, c)
        unit = (c - med) / max(iqr_c, 1e-6)
        out = np.empty((len(batch), len(q)))
        for i, (row, m) in enumerate(zip(batch.y, batch.mask)):
            v = row[m.astype(bool)]
            t_med = np.median(v)
            t_iqr = np.subtract(*np.percentile(v, [75, 25]))
            out[i] = t_med + t_iqr * np.interp(q, POOL_Q, unit)
        return out


class OracleFamily(Model):
    """The family fitted directly to each well's own target sample.

    The CRPS floor for that family. The gap from a model down to this is
    estimation error; whatever remains below it is family misspecification. Both
    numbers are needed to say *why* a model is not better.
    """

    name = "oracle_family"
    has_density = True

    def __init__(self, family: str = "johnsonsu"):
        self.family = family
        self.name = f"oracle_{family}"
        self.p_: dict = {}

    def fit(self, train: Batch, cfg):
        self.family = cfg.model.family
        self.name = f"oracle_{self.family}"
        return self

    def _fit_batch(self, batch: Batch) -> np.ndarray:
        out = []
        for cid, row, m in zip(batch.case_id, batch.y, batch.mask):
            if cid not in self.p_:
                p, _, _ = dist.fit_by_crps(self.family, row[m.astype(bool)])
                self.p_[cid] = p
            out.append(self.p_[cid])
        return np.asarray(out)

    def predict_quantiles(self, batch: Batch, q) -> np.ndarray:
        p = self._fit_batch(batch)
        return dist.icdf(self.family, tuple(p[:, i] for i in range(p.shape[1])), np.asarray(q))

    def logpdf(self, batch: Batch):
        p = self._fit_batch(batch)
        return dist.logpdf(self.family, tuple(p[:, i] for i in range(p.shape[1])), batch.y)


BASELINES = {
    "stub_empirical": StubEmpirical,
    "stub_gaussian": StubGaussian,
    "pooled_shape": PooledShape,
    "pooled_shape_seasonal": PooledShapeSeasonal,
    "moments_inflated": MomentsInflated,
    "oracle_scale": OracleScale,
    "oracle_family": OracleFamily,
}
