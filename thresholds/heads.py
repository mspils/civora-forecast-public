"""Prediction heads: what a model predicts, and how that becomes a distribution.

The distribution family is a **hyperparameter**, not a design decision. Every
head answers the same two questions, so any head can be paired with any
regressor and the grid is scored on real results rather than on an argument
about which family ought to win:

    target(z, qs)     -> the label vector for one well, from its standardised record
    to_curve(vec, qs) -> the standardised quantile curve that vector implies

Three kinds of head:

* **parametric** (``norm``, ``skewnorm``, ``gumbel_l``, ...) -- label is the
  fitted scipy parameters, curve is the family's ppf. Cheap and interpretable,
  but the label can be badly conditioned: ``skewnorm``'s shape parameter spans
  -3.9e8..9.3e8 across these wells, because its MLE diverges when a record is
  close to half-normal. A regressor fitted on that is dominated by a handful of
  degenerate wells.
* **lmoments** -- label is ``(l2, t3, t4)``: bounded (t3 in -0.83..0.97 here,
  sd 0.20), robust at small n, and comparable across wells. The curve is
  reconstructed by warping a reference shape to match them, so no family is
  assumed on the way back out. ``l1`` is excluded from the *label* -- the record
  is standardised, so it is zero for every well and would be a pure-noise output
  -- but it is still pinned as a *constraint* during reconstruction, because l2
  is a scale and t3/t4 are ratios, so none of the three fixes location.
* **quantile** -- label is the empirical quantiles themselves; the curve is the
  label. No misspecification is possible, at the cost of saying nothing between
  or beyond the knots.

Adding a head is one registry entry and changes nothing else.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

from thresholds.fit_distributions import FAMILIES as SCIPY_FAMILIES
from thresholds.fit_distributions import l_moments

# Standardised GWL lives within a few sd of zero. Beyond this a predicted
# parameter vector has left the region where its family is well behaved and the
# ppf diverges rather than merely being wrong -- finite, so a NaN check alone
# would let it through into a score.
Z_CLAMP = 12.0


def _sanitise(curve):
    curve = np.nan_to_num(np.asarray(curve, dtype=float),
                          nan=0.0, posinf=Z_CLAMP, neginf=-Z_CLAMP)
    return np.maximum.accumulate(np.clip(curve, -Z_CLAMP, Z_CLAMP))


@dataclass
class Head:
    name: str
    target: Callable          # (z, qs) -> label vector
    to_curve: Callable        # (vec, qs) -> standardised quantile curve
    n_out: int | None = None
    note: str = ""


# --------------------------------------------------------------- parametric --
def _parametric(name):
    dist = SCIPY_FAMILIES[name]

    def target(z, qs):
        return np.asarray(dist.fit(z), dtype=float)

    def to_curve(vec, qs):
        with np.errstate(all="ignore"):
            return _sanitise(dist.ppf(np.asarray(qs), *np.asarray(vec, dtype=float)))

    return Head(name=name, target=target, to_curve=to_curve)


# ---------------------------------------------------------------- lmoments --
# Reconstruction warps a fixed reference shape rather than inverting to a
# family. The warp is sinh-arcsinh: monotone for b > 0, with one parameter for
# skew and one for tail weight, which is exactly the freedom (t3, t4) describe.
_REF_P = np.linspace(0.001, 0.999, 400)
_REF_Z = stats.norm.ppf(_REF_P)


def _warp(params, p):
    loc, scale, skew, tail = params
    z = stats.norm.ppf(np.clip(p, 1e-6, 1 - 1e-6))
    return loc + scale * np.sinh((np.arcsinh(z) + skew) * max(tail, 1e-3))


def _lmoments_of_curve(params):
    vals = np.sort(_warp(params, _REF_P))
    return l_moments(vals)


def _fit_warp(l2, t3, t4):
    """Solve the warp for the requested L-moments; ``None`` if it will not.

    ``l1`` is pinned to 0 even though it is not a prediction target. It is
    degenerate as an *output* (the record is standardised, so every well's l1 is
    zero) but it is still a live *constraint* on the reconstruction: l2 is a
    scale and t3/t4 are ratios, so none of the three fixes location. Without the
    l1 residual the solver has a free direction and happily returns a curve
    matching all requested L-moments while centred at -4.9.
    """
    def residual(theta):
        loc, log_scale, skew, log_tail = theta
        got = _lmoments_of_curve((loc, np.exp(log_scale), skew, np.exp(log_tail)))
        if not np.isfinite(got["l2"]) or got["l2"] <= 0:
            return [1e3, 1e3, 1e3, 1e3]
        return [got["l1"] - 0.0, got["l2"] - l2, got["t3"] - t3, got["t4"] - t4]

    try:
        sol = optimize.least_squares(
            residual, x0=[0.0, np.log(max(l2, 1e-3)), 0.0, 0.0],
            bounds=([-5, -5, -3, -3], [5, 3, 3, 3]), max_nfev=200)
    except Exception:                                    # noqa: BLE001
        return None
    if not sol.success or np.max(np.abs(sol.fun)) > 0.05:
        return None
    loc, log_scale, skew, log_tail = sol.x
    return (loc, float(np.exp(log_scale)), skew, float(np.exp(log_tail)))


def _lmoments_head(pooled_shape=None):
    """``pooled_shape`` is the fallback when the warp cannot hit the target."""

    def target(z, qs):
        lm = l_moments(np.asarray(z, dtype=float))
        # l1 is excluded: the record is standardised, so it is 0 by construction
        # and would contribute a pure-noise output dimension.
        return np.array([lm["l2"], lm["t3"], lm["t4"]], dtype=float)

    def to_curve(vec, qs):
        l2, t3, t4 = (float(v) for v in vec[:3])
        # Keep the request inside the region L-moment ratios can occupy;
        # a regressor is free to predict outside it.
        l2 = float(np.clip(l2, 0.05, 2.0))
        t3 = float(np.clip(t3, -0.95, 0.95))
        t4 = float(np.clip(t4, -0.25, 0.95))
        theta = _fit_warp(l2, t3, t4)
        if theta is None:
            # Nonparametric fallback: the pooled empirical shape, rescaled to
            # the predicted L-scale. Loses the predicted skew, but a shape that
            # exists beats one the warp could not reach.
            base = (np.quantile(pooled_shape, qs) if pooled_shape is not None
                    else stats.norm.ppf(np.asarray(qs)))
            base_l2 = l_moments(np.sort(np.asarray(pooled_shape)))["l2"] if pooled_shape is not None else 0.5642
            return _sanitise(base * (l2 / max(base_l2, 1e-6)))
        return _sanitise(_warp(theta, np.asarray(qs)))

    return Head(name="lmoments", target=target, to_curve=to_curve, n_out=3,
                note="l2/t3/t4; sinh-arcsinh warp with a pooled-shape fallback")


# --------------------------------------------------------------- quantile ---
def _quantile_head():
    def target(z, qs):
        return np.quantile(np.asarray(z, dtype=float), np.asarray(qs))

    def to_curve(vec, qs):
        return _sanitise(vec)

    return Head(name="quantile", target=target, to_curve=to_curve,
                note="empirical quantiles; no family, no extrapolation")


# Families whose scipy fit diverges on standardised data (bounded-below
# supports fitted to a zero-centred, half-negative sample) are excluded by
# default -- they produced q98 values of 1e15 in stage 1. Pass them explicitly
# if you want to see that for yourself.
DIVERGENT = {"genextreme", "lognorm", "weibull_min"}

PARAMETRIC = [f for f in SCIPY_FAMILIES if f not in DIVERGENT]


def build_heads(names=None, pooled_shape=None):
    """``{name: Head}`` for the requested heads."""
    names = list(names or (PARAMETRIC + ["lmoments", "quantile"]))
    out = {}
    for n in names:
        if n == "lmoments":
            out[n] = _lmoments_head(pooled_shape)
        elif n == "quantile":
            out[n] = _quantile_head()
        elif n in SCIPY_FAMILIES:
            out[n] = _parametric(n)
        else:
            raise ValueError(f"unknown head {n!r}; have {sorted(SCIPY_FAMILIES)} "
                             "+ ['lmoments', 'quantile']")
    return out
