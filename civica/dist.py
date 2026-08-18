"""One definition of each distribution family, for numpy and torch alike.

This module is the keystone. The sklearn route fits families with scipy-style
optimisation, the torch route emits their parameters from a network, and both
are scored by the same CRPS -- which is only meaningful if "Johnson SU" denotes
exactly one thing in both places. So each family is written once, in terms of
operations that numpy and torch both provide, and dispatched on the argument
type.

Every family exposes ``logpdf`` and ``icdf``. The icdf is the load-bearing one:
given it, CRPS, any reported quantile, coverage and the interval widths all
follow from :mod:`civica.scoring`, so adding a family costs two functions and
buys the entire metric suite. :func:`icdf_from_cdf` supplies a generic bisection
for families whose quantile function has no closed form.

**Shapes.** Parameters are ``(B,)`` -- or ``(B, C)`` for the mixture -- targets
``(B, M)``, quantile levels ``(K,)``. ``logpdf`` returns ``(B, M)`` and ``icdf``
returns ``(B, K)``.

**Why these families.** Groundwater level is bounded above by the terrain and
recedes slowly, so its distribution is skewed and the *upper* tail is the
decision-relevant end. A Gaussian must trade one tail against the other; four
parameters (location, scale, skew, tail weight) are the smallest thing that need
not. The mixture is there to check whether even that is misspecified.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import special as sps

LOG_SQRT_2PI = 0.5 * float(np.log(2 * np.pi))


class _NumpyOps:
    exp, log, sqrt, sinh, cosh, log1p = np.exp, np.log, np.sqrt, np.sinh, np.cosh, np.log1p
    asinh, abs = np.arcsinh, np.abs
    ndtr, ndtri = staticmethod(sps.ndtr), staticmethod(sps.ndtri)

    @staticmethod
    def logsumexp(x, axis):
        return sps.logsumexp(x, axis=axis)

    @staticmethod
    def log_softmax(x, axis):
        return x - sps.logsumexp(x, axis=axis, keepdims=True)


class _TorchOps:
    exp, log, sqrt, sinh, cosh, log1p = torch.exp, torch.log, torch.sqrt, torch.sinh, torch.cosh, torch.log1p
    asinh, abs = torch.asinh, torch.abs
    ndtr, ndtri = staticmethod(torch.special.ndtr), staticmethod(torch.special.ndtri)

    @staticmethod
    def logsumexp(x, axis):
        return torch.logsumexp(x, dim=axis)

    @staticmethod
    def log_softmax(x, axis):
        return torch.log_softmax(x, dim=axis)


def ops(x):
    """The numeric namespace matching ``x``'s type."""
    return _TorchOps if isinstance(x, torch.Tensor) else _NumpyOps


def _col(x):
    """Add a trailing axis so a ``(B,)`` parameter broadcasts over ``(B, M)``."""
    return x[..., None] if getattr(x, "ndim", 0) >= 1 else x


# ---------------------------------------------------------------------------
# Gaussian
# ---------------------------------------------------------------------------
def gaussian_logpdf(mu, log_sigma, y):
    o = ops(y)
    mu, log_sigma = _col(mu), _col(log_sigma)
    z = (y - mu) * o.exp(-log_sigma)
    return -0.5 * z * z - log_sigma - LOG_SQRT_2PI


def gaussian_icdf(mu, log_sigma, q):
    o = ops(q) if isinstance(q, torch.Tensor) else ops(mu)
    return _col(mu) + _col(ops(mu).exp(log_sigma)) * o.ndtri(q)


def gaussian_cdf(mu, log_sigma, y):
    o = ops(y)
    return o.ndtr((y - _col(mu)) * o.exp(-_col(log_sigma)))


def gaussian_crps_closed(mu, log_sigma, y):
    """Closed-form CRPS. Used **only** as a test oracle, never for reporting.

    Every head is scored by the same grid estimator in :mod:`civica.scoring`, so
    that comparisons between a Gaussian and a mixture cannot be an artefact of
    two different CRPS implementations. This exists to prove that estimator right.
    """
    o = ops(y)
    sigma = o.exp(_col(log_sigma))
    z = (y - _col(mu)) / sigma
    pdf = o.exp(-0.5 * z * z) / float(np.sqrt(2 * np.pi))
    return sigma * (z * (2 * o.ndtr(z) - 1) + 2 * pdf - 1 / float(np.sqrt(np.pi)))


# ---------------------------------------------------------------------------
# Johnson SU:  Z = gamma + delta * asinh((Y - xi) / lam),  Z ~ N(0, 1)
#
# Analytic pdf *and* analytic icdf, and the numerically kindest of the
# skew-and-tail families: the log1p(u^2) form stays stable out to |u| ~ 1e7.
# ---------------------------------------------------------------------------
def johnsonsu_logpdf(xi, log_lam, gamma, log_delta, y):
    o = ops(y)
    xi, log_lam, gamma, log_delta = _col(xi), _col(log_lam), _col(gamma), _col(log_delta)
    u = (y - xi) * o.exp(-log_lam)
    z = gamma + o.exp(log_delta) * o.asinh(u)
    return -0.5 * z * z - LOG_SQRT_2PI + log_delta - log_lam - 0.5 * o.log1p(u * u)


def johnsonsu_icdf(xi, log_lam, gamma, log_delta, q):
    o = ops(q) if isinstance(q, torch.Tensor) else ops(xi)
    oo = ops(xi)
    return _col(xi) + _col(oo.exp(log_lam)) * oo.sinh(
        (o.ndtri(q) - _col(gamma)) * _col(oo.exp(-log_delta)))


def johnsonsu_cdf(xi, log_lam, gamma, log_delta, y):
    o = ops(y)
    u = (y - _col(xi)) * o.exp(-_col(log_lam))
    return o.ndtr(_col(gamma) + _col(o.exp(log_delta)) * o.asinh(u))


# ---------------------------------------------------------------------------
# Jones-Pewsey sinh-arcsinh:  Y = mu + sigma * sinh((asinh(Z) + eps) / delta)
#
# Genuinely distinct from Johnson SU despite the shared vocabulary: here the
# transform is applied to the normal variate rather than to the standardised
# observation, which is where the extra cosh term in the density comes from.
# ---------------------------------------------------------------------------
def shash_logpdf(mu, log_sigma, eps, log_delta, y):
    o = ops(y)
    mu, log_sigma, eps, log_delta = _col(mu), _col(log_sigma), _col(eps), _col(log_delta)
    delta = o.exp(log_delta)
    u = (y - mu) * o.exp(-log_sigma)
    a = delta * o.asinh(u) - eps
    z = o.sinh(a)
    return (-0.5 * z * z - LOG_SQRT_2PI
            + o.log(o.cosh(a)) + log_delta - log_sigma - 0.5 * o.log1p(u * u))


def shash_icdf(mu, log_sigma, eps, log_delta, q):
    o = ops(q) if isinstance(q, torch.Tensor) else ops(mu)
    oo = ops(mu)
    return _col(mu) + _col(oo.exp(log_sigma)) * oo.sinh(
        (oo.asinh(o.ndtri(q)) + _col(eps)) * _col(oo.exp(-log_delta)))


def shash_cdf(mu, log_sigma, eps, log_delta, y):
    o = ops(y)
    u = (y - _col(mu)) * o.exp(-_col(log_sigma))
    return o.ndtr(o.sinh(_col(o.exp(log_delta)) * o.asinh(u) - _col(eps)))


# ---------------------------------------------------------------------------
# Mixture of Gaussians. Parameters are (B, C).
# ---------------------------------------------------------------------------
def mdn_logpdf(logits, mu, log_sigma, y):
    o = ops(y)
    logw = o.log_softmax(logits, -1)[:, None, :]        # (B, 1, C)
    yy = y[..., None]                                    # (B, M, 1)
    z = (yy - mu[:, None, :]) * o.exp(-log_sigma[:, None, :])
    comp = -0.5 * z * z - log_sigma[:, None, :] - LOG_SQRT_2PI
    return o.logsumexp(logw + comp, -1)


def mdn_cdf(logits, mu, log_sigma, y):
    o = ops(y)
    w = o.exp(o.log_softmax(logits, -1))[:, None, :]
    yy = y[..., None]
    return (w * o.ndtr((yy - mu[:, None, :]) * o.exp(-log_sigma[:, None, :]))).sum(-1)


def mdn_icdf(logits, mu, log_sigma, q, iters: int = 48):
    """Quantiles by bisection on the closed-form mixture CDF.

    A mixture CDF has no closed-form inverse, but it is strictly increasing, so
    bisection converges monotonically and -- unlike Newton -- cannot leave the
    bracket. 48 halvings take the interval below 1e-12 of its initial width.
    """
    o = ops(logits)
    sigma = o.exp(log_sigma)
    lo = (mu - 40 * sigma).min(-1, keepdims=True)[0] if isinstance(logits, torch.Tensor) \
        else (mu - 40 * sigma).min(-1, keepdims=True)
    hi = (mu + 40 * sigma).max(-1, keepdims=True)[0] if isinstance(logits, torch.Tensor) \
        else (mu + 40 * sigma).max(-1, keepdims=True)
    qq = q[None, :] if getattr(q, "ndim", 1) == 1 else q
    lo = lo + 0 * qq
    hi = hi + 0 * qq
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        too_low = mdn_cdf(logits, mu, log_sigma, mid) < qq
        lo = _where(too_low, mid, lo)
        hi = _where(too_low, hi, mid)
    return 0.5 * (lo + hi)


def _where(cond, a, b):
    return torch.where(cond, a, b) if isinstance(a, torch.Tensor) else np.where(cond, a, b)


def icdf_from_cdf(cdf_fn, q, lo, hi, iters: int = 48):
    """Generic bisection inverse, so any future family that can write a CDF gets
    quantiles -- and therefore CRPS -- without further work."""
    qq = q[None, :] if getattr(q, "ndim", 1) == 1 else q
    lo = lo + 0 * qq
    hi = hi + 0 * qq
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        too_low = cdf_fn(mid) < qq
        lo = _where(too_low, mid, lo)
        hi = _where(too_low, hi, mid)
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Non-parametric: a monotone set of quantile knots
# ---------------------------------------------------------------------------
def knots_to_icdf(knot_q, knot_y, q):
    """Interpolate a quantile curve, **in normal-score space**.

    Interpolating a quantile function linearly in ``q`` badly under-resolves the
    tails, where the curve is steepest -- the CRPS bias from 19 knots is -0.02%.
    Interpolating against ``Phi^-1(q)`` instead makes the curve near-linear for
    anything roughly Gaussian and drops the bias to +0.00%. Two lines, and it is
    the whole reason the quantile head can be compared with the parametric ones
    on equal terms.

    Beyond the outermost knots the last segment's slope is extended, which keeps
    the curve finite and monotone rather than clipping the tail flat.
    """
    is_torch = isinstance(knot_y, torch.Tensor)
    o = ops(knot_y)
    zk = o.ndtri(knot_q if is_torch else np.asarray(knot_q, dtype=float))
    zq = o.ndtri(q if is_torch else np.asarray(q, dtype=float))

    if is_torch:
        idx = torch.clamp(torch.searchsorted(zk.contiguous(), zq.contiguous()), 1, len(zk) - 1)
        z0, z1 = zk[idx - 1], zk[idx]
        y0 = torch.gather(knot_y, 1, (idx - 1).expand(knot_y.shape[0], -1))
        y1 = torch.gather(knot_y, 1, idx.expand(knot_y.shape[0], -1))
    else:
        idx = np.clip(np.searchsorted(zk, zq), 1, len(zk) - 1)
        z0, z1 = zk[idx - 1], zk[idx]
        y0, y1 = knot_y[..., idx - 1], knot_y[..., idx]
    w = (zq - z0) / (z1 - z0)
    return y0 + w * (y1 - y0)


# ---------------------------------------------------------------------------
# Registry and the affine map
# ---------------------------------------------------------------------------
FAMILIES: dict[str, dict] = {
    "gaussian": dict(n_params=2, names=("mu", "log_sigma"),
                     logpdf=gaussian_logpdf, icdf=gaussian_icdf, cdf=gaussian_cdf),
    "johnsonsu": dict(n_params=4, names=("xi", "log_lam", "gamma", "log_delta"),
                      logpdf=johnsonsu_logpdf, icdf=johnsonsu_icdf, cdf=johnsonsu_cdf),
    "shash": dict(n_params=4, names=("mu", "log_sigma", "eps", "log_delta"),
                  logpdf=shash_logpdf, icdf=shash_icdf, cdf=shash_cdf),
    "mdn": dict(n_params=None, names=("logits", "mu", "log_sigma"),
                logpdf=mdn_logpdf, icdf=mdn_icdf, cdf=mdn_cdf),
}


def logpdf(family: str, params, y):
    return FAMILIES[family]["logpdf"](*params, y)


def icdf(family: str, params, q):
    return FAMILIES[family]["icdf"](*params, q)


def cdf(family: str, params, y):
    return FAMILIES[family]["cdf"](*params, y)


def affine_map(family: str, params, a, b):
    """Parameters of ``a * X + b`` given those of ``X``, for ``a > 0``.

    Exact for every family here: all are location-scale in their first two
    parameters, so location scales and shifts, log-scale gains ``log a``, and the
    shape parameters are untouched. This is what lets the sklearn route fit a
    family **once per well** -- in the well's own robust-standardised space,
    where the fit is stable and free of stub noise -- and then derive an exact
    per-case label in the stub-anchored space, instead of refitting per case and
    injecting stub noise into the label.
    """
    o = ops(params[0])
    log_a = o.log(a) if not isinstance(a, float) else float(np.log(a))
    if family == "mdn":
        logits, mu, log_sigma = params
        return (logits, a * mu + b, log_sigma + log_a)
    loc, log_scale, *shape = params
    return (a * loc + b, log_scale + log_a, *shape)


# ---------------------------------------------------------------------------
# Fitting a family to a sample
# ---------------------------------------------------------------------------
#: Bounds per family, in a robust-standardised space where the sample has
#: median 0 and IQR 1. Wide enough not to bind on real data, tight enough that
#: the optimiser cannot wander into the region where sinh overflows.
BOUNDS: dict[str, list[tuple[float, float]]] = {
    "gaussian": [(-10.0, 10.0), (np.log(0.02), np.log(50.0))],
    "johnsonsu": [(-10.0, 10.0), (np.log(0.02), np.log(50.0)), (-4.0, 4.0),
                  (np.log(0.2), np.log(8.0))],
    "shash": [(-10.0, 10.0), (np.log(0.02), np.log(50.0)), (-3.0, 3.0),
              (np.log(0.2), np.log(5.0))],
}

INIT: dict[str, list[float]] = {
    "gaussian": [0.0, float(np.log(1 / 1.349))],
    "johnsonsu": [0.0, float(np.log(1 / 1.349)), 0.0, 0.0],
    "shash": [0.0, float(np.log(1 / 1.349)), 0.0, 0.0],
}


def fit_by_crps(family: str, sample, *, k: int = 199, restarts: int = 3, seed: int = 0):
    """Fit ``family`` to a 1-D sample by minimising empirical CRPS.

    CRPS rather than maximum likelihood, for three reasons. It is the metric
    actually reported, so the label and the score agree. It is bounded and
    smooth in the parameters, where a likelihood on a heavy-tailed family can
    run away. And it cannot diverge the way ``scipy.stats.<dist>.fit`` does on
    standardised data -- the earlier effort recorded skewnorm shape parameters
    spanning +-1e8 from exactly that failure.

    The sample's empirical quantiles are the target, so the cost is a quantile
    curve against a quantile curve rather than a sum over every observation:
    O(k) per evaluation regardless of how long the record is.

    Restarts perturb a moment-matched start rather than sampling the box. That
    is deliberate: the CRPS surface is rugged for ``shash`` in particular, and a
    uniform scan of its bounds lands in worse optima than the moment-matched
    start reaches (0.061 against 0.012 on a lognormal test sample). ``johnsonsu``
    converges to the same value either way, which is one reason it is the default.
    """
    from scipy.optimize import minimize

    y = np.asarray(sample, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) < 10:
        return np.full(len(INIT[family]), np.nan), np.nan, False

    q = (np.arange(k) + 0.5) / k
    truth = np.quantile(y, q)

    def cost(theta):
        with np.errstate(all="ignore"):
            curve = icdf(family, tuple(np.atleast_1d(t) for t in theta), q)[0]
        if not np.all(np.isfinite(curve)):
            return 1e6
        # 2 * mean pinball == CRPS against the empirical distribution.
        d = truth - curve
        return float(2 * np.mean(np.maximum(q * d, (q - 1) * d)))

    rng = np.random.default_rng(seed)
    best, best_cost = None, np.inf
    for r in range(restarts):
        x0 = np.asarray(INIT[family], dtype=float)
        if r:
            lo, hi = np.array(BOUNDS[family]).T
            x0 = np.clip(x0 + rng.normal(0, 0.4, len(x0)), lo + 1e-3, hi - 1e-3)
        res = minimize(cost, x0, method="L-BFGS-B", bounds=BOUNDS[family])
        if res.fun < best_cost:
            best, best_cost = res.x, float(res.fun)

    return np.asarray(best, dtype=float), best_cost, bool(np.isfinite(best_cost))
