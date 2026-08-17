"""The indirect route: fit distribution parameters as labels, then regress them.

Two stages, and the split between them is the point.

**Stage one, once per well.** The family is fitted to the well's *own* record, in
that well's robust-standardised space (median 0, IQR 1). Once per well and not
once per case: the shape of a well's climatology is a property of the well, so
refitting it for every stub window would inject stub noise into the label the
regressor is asked to reproduce.

**Stage two, per case.** The per-well fit is mapped into the stub-anchored space
by an exact affine transform -- available because every family here is
location-scale in its first two parameters -- and the regressor learns to predict
the pieces of that map from features.

What is regressed is deliberately *not* the raw family parameters:

    ``shift``      how far the stub's median sits from the truth, in stub-IQRs
    ``log_ratio``  the scale inflation, in logs
    ``p0, p1``     the well's own location and log-scale, in its robust space
    ``shape*``     the well's skew and tail weight, stub-independent

The first two are the two error modes the truncation problem is actually made
of, so their individual R-squared says *which* correction the features can
support. Regressing raw parameters instead is badly conditioned -- the earlier
effort recorded skewnorm shapes spanning +-1e8 -- and tells you nothing when it
goes wrong.

The regressors are deliberately modest. With ~17 independent Danish spatial
blocks, capacity is not the constraint; a low-capacity model with an internally
cross-validated penalty is the honest starting point.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import (HistGradientBoostingRegressor, RandomForestRegressor)
from sklearn.linear_model import RidgeCV

from civica import dist
from civica.models.base import Batch, Model

REGRESSORS = {
    "ridge": lambda: RidgeCV(alphas=np.logspace(-3, 4, 30)),
    "hgb": lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06,
                                                 l2_regularization=1.0, random_state=0),
    "rf": lambda: RandomForestRegressor(n_estimators=400, min_samples_leaf=5,
                                        n_jobs=-1, random_state=0),
}

try:                                                        # optional
    from xgboost import XGBRegressor
    REGRESSORS["xgb"] = lambda: XGBRegressor(n_estimators=500, max_depth=4,
                                             subsample=0.8, learning_rate=0.05,
                                             reg_lambda=1.0, n_jobs=-1, verbosity=0)
except ImportError:                                         # pragma: no cover
    pass


class SklearnIndirect(Model):
    """Features -> label vector -> family parameters -> quantile curve."""

    has_density = True

    def __init__(self, regressor: str = "ridge", family: str = "johnsonsu"):
        if regressor not in REGRESSORS:
            raise KeyError(f"unknown regressor {regressor!r}; have {sorted(REGRESSORS)}")
        self.regressor = regressor
        self.family = family
        self.name = f"sk:{regressor}"
        self.models_: list = []
        self.mu_ = self.sd_ = None
        self.fallback_: np.ndarray | None = None

    def fit(self, train: Batch, cfg) -> SklearnIndirect:
        self.family = cfg.model.family
        if train.labels is None:
            raise RuntimeError("sklearn route needs per-case labels; rebuild cases")

        ok = np.isfinite(train.labels).all(axis=1)
        x, y, wells = train.x[ok], train.labels[ok], train.well[ok]
        # Standardise once here rather than in a Pipeline, so the same statistics
        # are reused at predict time without refitting anything.
        self.mu_, self.sd_ = x.mean(0), x.std(0)
        self.sd_[self.sd_ == 0] = 1.0
        xs = (x - self.mu_) / self.sd_

        self.centre_ = y.mean(axis=0)
        self.shrink_ = self._inner_cv_skill(xs, y, wells)

        self.models_ = []
        for j in range(y.shape[1]):
            m = REGRESSORS[self.regressor]()
            m.fit(xs, y[:, j])
            self.models_.append(m)
        self.fallback_ = np.median(y, axis=0)
        return self

    @staticmethod
    def _inner_cv_skill(xs, y, wells, n_splits: int = 4) -> np.ndarray:
        """Out-of-sample R-squared per label, grouped by well.

        Measured on the training fold only, so it stays honest, and grouped by
        well so a well's several windows cannot be split across the inner split.
        """
        from sklearn.model_selection import GroupKFold

        n_groups = len(np.unique(wells))
        if n_groups < n_splits + 1:
            return np.ones(y.shape[1])
        pred = np.zeros_like(y)
        for tr, te in GroupKFold(n_splits=n_splits).split(xs, groups=wells):
            for j in range(y.shape[1]):
                m = REGRESSORS.get("ridge")()
                m.fit(xs[tr], y[tr, j])
                pred[te, j] = m.predict(xs[te])
        ss_res = ((y - pred) ** 2).sum(axis=0)
        ss_tot = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            r2 = 1.0 - ss_res / ss_tot
        return np.clip(np.nan_to_num(r2, nan=0.0), 0.0, 1.0)

    def predict_labels(self, batch: Batch) -> np.ndarray:
        """Predictions shrunk toward the training mean by each label's own skill.

        Not a nicety -- it is what makes this route work at all. Measured on the
        Danish matched cases, ``log_ratio`` (the scale inflation, the dominant
        correction) has an out-of-sample R-squared of about +0.41, while
        ``shift`` and the family's own shape parameters come out **negative**:
        the site descriptors carry information about how far a short window
        understates the spread, and essentially none about where the level sits
        or what shape the tail has.

        Regressing all six anyway means one useful prediction and five noisy
        ones, and the noise wins -- which is exactly how a fitted model ends up
        losing to a structured one. Shrinking each label by its inner-CV skill
        makes an unpredictable label collapse to its unconditional mean, so this
        route can only add signal where signal exists.
        """
        xs = (batch.x - self.mu_) / self.sd_
        xs = np.nan_to_num(xs, nan=0.0, posinf=0.0, neginf=0.0)
        raw = np.column_stack([m.predict(xs) for m in self.models_])
        return self.centre_ + self.shrink_ * (raw - self.centre_)

    def _params(self, batch: Batch) -> tuple:
        """Predicted labels -> stub-space family parameters.

        ``y = a * x_well + b`` with ``a = exp(log_ratio)`` and ``b = shift``, so
        the well-space parameters map across exactly. Clipping ``log_ratio``
        keeps a wild regression from producing a scale of 1e9 -- the range seen
        in the data is roughly 0.5x to 50x.
        """
        lab = self.predict_labels(batch)
        names = list(batch.label_names)
        shift = lab[:, names.index("shift")]
        log_ratio = np.clip(lab[:, names.index("log_ratio")], np.log(0.05), np.log(60))

        n = dist.FAMILIES[self.family]["n_params"]
        well = tuple(lab[:, names.index(f"p{i}")] for i in range(n))
        return dist.affine_map(self.family, well, np.exp(log_ratio), shift)

    def predict_quantiles(self, batch: Batch, q) -> np.ndarray:
        curve = dist.icdf(self.family, self._params(batch), np.asarray(q))
        # A regressed parameter vector can leave the region where a family is
        # well behaved; enforce finiteness and monotonicity rather than letting
        # a single bad case poison a fold's mean.
        curve = np.nan_to_num(curve, nan=0.0, posinf=1e3, neginf=-1e3)
        return np.maximum.accumulate(np.clip(curve, -1e3, 1e3), axis=1)

    def logpdf(self, batch: Batch) -> np.ndarray:
        lp = dist.logpdf(self.family, self._params(batch), batch.y)
        return np.nan_to_num(lp, nan=-50.0, posinf=-50.0, neginf=-50.0)

    def params(self, batch: Batch) -> np.ndarray:
        return np.column_stack(self._params(batch))


def label_report(model: SklearnIndirect, val: Batch) -> dict:
    """Per-target out-of-sample R-squared.

    Reported separately per label because they answer different questions: if
    ``log_ratio`` is predictable and ``shift`` is not, the features carry scale
    information but not level information -- and scale is the correction that
    matters most here.
    """
    if val.labels is None:
        return {}
    pred = model.predict_labels(val)
    out = {}
    for j, name in enumerate(val.label_names):
        truth = val.labels[:, j]
        ok = np.isfinite(truth) & np.isfinite(pred[:, j])
        if ok.sum() < 5:
            continue
        ss_res = np.sum((truth[ok] - pred[ok, j]) ** 2)
        ss_tot = np.sum((truth[ok] - truth[ok].mean()) ** 2)
        out[f"r2_{name}"] = float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan
    return out
