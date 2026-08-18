"""Learned distributional estimator: statistics + metadata -> full distribution.

The hand-built estimators compose three separately-derived corrections
(seasonal location, interannual scale, regional shape). This module replaces
that composition with a single learned map, trained on the truncation
benchmark's own cases: several thousand ``(stub) -> (that well's true long-run
distribution)`` pairs where the answer is known.

**What it predicts.** The standardised long-run quantile curve,

    z_q = (Q_q_true - mu_stub) / sd_stub

for each configured q, where ``mu_stub`` / ``sd_stub`` are the stub's
seasonally-corrected moments. Predicting normalised quantiles rather than
absolute ones is not cosmetic: absolute level is a property of the borehole's
datum and is not predictable from site descriptors, so a model asked for
absolute metres would spend all its capacity memorising well identity. The
total distribution is recovered as ``mu_stub + sd_stub * z_q``.

**Output families.** Four heads are selectable via ``FAMILIES``, so the choice
is an experiment rather than an assumption:

  ``quantile``   nonparametric -- regress the standardised quantile curve
                 directly, monotonicity restored by an isotonic pass. No family
                 misspecification is possible, at the cost of not returning
                 "parameters" in the usual sense.
  ``gaussian``   2 params (loc, scale). Expected to misfit: donor skewness
                 averages +0.20 with a spread of 0.65 and a range -2.5..+1.6,
                 so a symmetric family must trade the upper tail against the
                 lower one -- and the upper tail is the whole question here.
  ``skewnorm``   3 params, the smallest family that can represent that skew.
  ``johnsonsu``  4 params (loc, scale, skew, tail weight); the most flexible,
                 and the most able to overfit 91 groups.

For the parametric heads the target is fitted ONCE PER WELL against that well's
true standardised long-run distribution, then the model regresses features onto
those parameters -- which is literally "statistics + metadata in, distribution
parameters out". Per-well fitting (not per-case) matters: the target is a
property of the well, so refitting it per stub would inject stub noise into the
label.

**Feature discipline.** Two different things get confused under "features that
depend on how much data you have":

  * *Expectation shifts with n* -- observed max/min/range, empirical extreme
    quantiles, an empirically-estimated interannual share. The sample maximum
    grows with record length, so a model trained on 7-month stubs and applied
    to 3-year stubs is systematically wrong. These are banned (see
    ``statics.LEAKY``).
  * *Unbiased but noisier at small n* -- mean, median, sd, IQR. Only their
    variance depends on n. These are safe.

Window descriptors (duration, start month, months covered, climate anomaly) are
deliberately INCLUDED. They do not contaminate the target; they tell the model
which sampling regime it is in, so it can learn how large a correction that
regime needs. Withholding them forces one average correction across regimes,
which is exactly the failure mode the seasonal-only estimator showed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from thresholds.fit_distributions import FAMILIES as DIST_FAMILIES


# Scale-free descriptors of the stub itself. Absolute mean/sd are used for
# normalisation, not as inputs -- feeding them in would let the model key on
# well identity.
def stub_features(stub, mu, sd, z_anom, cycle, terrainlevel=None):
    """Window and shape descriptors for one stub. All n-expectation-stable."""
    idx = stub.index
    dur = (idx.max() - idx.min()).days + 1
    month = idx.min().month
    z = (stub - mu) / sd if sd > 0 else stub * 0.0
    # Interquartile-to-sd ratio and a robust skew: shape descriptors whose
    # expectation does not drift with sample size (unlike max/min/range).
    iqr = float(z.quantile(0.75) - z.quantile(0.25))
    med = float(z.median())
    p10, p90 = float(z.quantile(0.10)), float(z.quantile(0.90))
    robust_skew = ((p90 - med) - (med - p10)) / (p90 - p10) if p90 > p10 else 0.0
    return {
        "duration_days": float(dur),
        "n_obs": float(len(stub)),
        "obs_density": float(len(stub)) / max(dur, 1),
        "n_months": float(idx.month.nunique()),
        "n_years": float(idx.year.nunique()),
        "frac_year": float(min(dur / 365.25, 3.0)),
        "start_month_sin": float(np.sin(2 * np.pi * month / 12)),
        "start_month_cos": float(np.cos(2 * np.pi * month / 12)),
        "cycle_var_seen": float(np.var(cycle.reindex(idx.month).to_numpy())),
        "cycle_mean_seen": float(np.mean(cycle.reindex(idx.month).to_numpy())),
        "z_anom": float(z_anom) if np.isfinite(z_anom) else 0.0,
        "z_anom_missing": 0.0 if np.isfinite(z_anom) else 1.0,
        "iqr_z": iqr,
        "robust_skew": robust_skew,
        # Depth to water from the STUB, not the full record, so the feature is
        # built the same way at train and predict time. Depth is the strongest
        # control on the interannual share, which drives the scale correction.
        "log_depth_stub": (float(np.log1p(max(float(terrainlevel) - float(stub.median()), 0.0)))
                           if terrainlevel is not None and np.isfinite(terrainlevel) else 0.0),
        "depth_missing": 0.0 if (terrainlevel is not None and np.isfinite(terrainlevel)) else 1.0,
    }


# ---------------------------------------------------------------------------
# Output families
#
# The registry lives in fit_distributions so there is exactly one definition of
# what "skewnorm" means; this module only consumes fitted parameters. Stage 1
# writes them once per well, so nothing here refits a distribution -- family
# choice becomes a lookup and a hyperparameter rather than a code change.
# ---------------------------------------------------------------------------
# Standardised GWL lives within a few sd of zero; anything beyond this is a
# parameter blow-up, not a distribution. Johnson SU makes this concrete: its
# tail-weight parameter enters the ppf through a sinh, so a small regression
# error produced q98 values of order 1e7 -- numerically finite, so a NaN check
# alone let them through into the scoreboard.
Z_CLAMP = 12.0


def family_curve(params, qs, family):
    """Standardised quantile curve implied by predicted parameters.

    Clamped and made monotone: a regressed parameter vector can leave the
    region where a family is well behaved, and the heavier-tailed ones then
    diverge rather than merely being wrong.
    """
    if family == "quantile":
        out = np.asarray(params, dtype=float)
    else:
        dist = DIST_FAMILIES[family]
        with np.errstate(all="ignore"):
            out = np.asarray(dist.ppf(np.asarray(qs), *np.asarray(params, dtype=float)),
                             dtype=float)
    out = np.nan_to_num(out, nan=0.0, posinf=Z_CLAMP, neginf=-Z_CLAMP)
    return np.maximum.accumulate(np.clip(out, -Z_CLAMP, Z_CLAMP))


def load_family_params(path, family, quantiles=None):
    """``{ts_id: params}`` from stage 1's ``well_distributions.parquet``.

    Returns only wells whose fit succeeded, so a family that diverges for some
    wells silently contributes fewer training rows instead of poisoning them.
    """
    df = pd.read_parquet(path)
    df = df[(df.family == family) & df.ok]
    pcols = [c for c in df.columns if c.startswith("p") and c[1:].isdigit()]
    pcols = sorted(pcols, key=lambda c: int(c[1:]))
    out = {}
    for _, r in df.iterrows():
        vals = [r[c] for c in pcols if pd.notna(r[c])]
        out[int(r.ts_id)] = np.asarray(vals, dtype=float)
    return out


def isotonic_rows(Z):
    """Force each predicted quantile curve to be non-decreasing across q."""
    return np.maximum.accumulate(np.asarray(Z, dtype=float), axis=1)


class QuantileCurveModel:
    """Ridge on standardised features, one output per quantile level.

    Ridge rather than a boosted ensemble on purpose: the benchmark has ~91
    independent loc_id groups, and every fitted variant so far has gained on
    the median while losing on the tail. A low-capacity linear model with an
    internally cross-validated penalty is the honest starting point; swap in
    a stronger learner only if it beats this under the same grouping.
    """

    def __init__(self, alphas=None, family="quantile", quantiles=None):
        self.alphas = alphas if alphas is not None else np.logspace(-2, 4, 25)
        self.family = family
        self.quantiles = quantiles
        self.models_, self.cols_, self.mu_, self.sd_ = None, None, None, None

    def fit(self, X: pd.DataFrame, Y: np.ndarray):
        self.cols_ = list(X.columns)
        self.mu_, self.sd_ = X.mean(), X.std().replace(0, 1.0)
        Xs = ((X - self.mu_) / self.sd_).to_numpy()
        self.models_ = []
        for j in range(Y.shape[1]):
            m = RidgeCV(alphas=self.alphas)
            m.fit(Xs, Y[:, j])
            self.models_.append(m)
        return self

    def predict_params(self, X: pd.DataFrame):
        """Raw regressed outputs: distribution parameters for a parametric
        family, quantile knots for the nonparametric head."""
        Xs = ((X[self.cols_] - self.mu_) / self.sd_).to_numpy()
        return np.column_stack([m.predict(Xs) for m in self.models_])

    def predict(self, X: pd.DataFrame):
        """Standardised quantile curves, one row per input case.

        For ``quantile`` the regressed outputs ARE the curve. For a parametric
        family they are its parameters, and the curve comes from that family's
        ppf -- so the model genuinely returns distribution parameters and the
        curve is derived, rather than the other way round.
        """
        Xs = ((X[self.cols_] - self.mu_) / self.sd_).to_numpy()
        P = np.column_stack([m.predict(Xs) for m in self.models_])
        if self.family == "quantile":
            return isotonic_rows(P)
        return np.vstack([family_curve(row, self.quantiles, self.family) for row in P])
