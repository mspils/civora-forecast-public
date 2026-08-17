"""Proper scoring rules, and the conversion back into metres.

**One CRPS for every model.** CRPS has a closed form for a Gaussian and none for
a sinh-arcsinh, a Johnson SU or a mixture, and none at all for a bare set of
quantile knots. Scoring different heads with different estimators would make any
comparison between them partly an artefact of the estimator. So everything goes
through the pinball-integral identity

    CRPS(F, y) = 2 * integral_0^1 pinball_q(F^-1(q), y) dq

evaluated on a midpoint grid, which needs nothing from a model but its quantile
function. Measured discretisation bias against the closed-form Gaussian:
+0.011% at K=99, **+0.003% at K=199**, +0.001% at K=499 -- four orders of
magnitude below the sampling noise across ~17 Danish spatial blocks, so K=199 is
free accuracy.

**Metres.** The model works in ``y = (GWL - median_stub) / IQR_stub`` because
absolute level is a property of a borehole's datum and is not predictable from
site descriptors -- a model asked for metres would spend its capacity memorising
which well it was looking at. Converting back is exact:

    CRPS_metres    = IQR_stub * CRPS_y
    pinball_metres = IQR_stub * pinball_y
    NLL_metres     = NLL_y + log(IQR_stub)

The NLL term is the Jacobian of the transform. It is constant in the model
parameters, so it contributes exactly zero gradient and is reporting-only.

**Do not headline NLL in metres.** ``log(IQR_stub)`` spans about 6.5 nats across
this pool -- hundreds of times any plausible difference between two models. It
is the right unit for a *paired* comparison on a fixed set of cases and a
meaningless one across different case sets. The headline is CRPS in metres plus
a skill score against the pooled-shape baseline, which is scale-free.
"""

from __future__ import annotations

import numpy as np
import torch

from civica import dist


def q_grid(k: int = 199, *, torch_out: bool = False, device=None, dtype=None):
    """Midpoint quantile levels ``(k - 0.5)/k``.

    Midpoints rather than endpoints because the pinball integrand is unbounded
    at q=0 and q=1, so a rule that evaluates the endpoints diverges.
    """
    g = (np.arange(k) + 0.5) / k
    if torch_out:
        return torch.as_tensor(g, dtype=dtype or torch.float32, device=device)
    return g


#: Quantile levels evaluated at once. The ``(B, M, K)`` intermediate is the
#: binding constraint everywhere pinball is used, and it is never kept -- it
#: collapses to ``(B, K)`` immediately. At B=128 and a German record's M=1639,
#: the full K=199 costs 0.33 GB per temporary and roughly 1 GB per call once
#: numpy's working copies are counted; 32 levels bring that to ~0.05 GB with
#: bit-identical results, because each quantile level is independent of the rest.
Q_CHUNK = 32


def _pinball_block(y, q_pred, q_levels, mask):
    """Pinball for one slice of quantile levels. Builds the (B, M, K) tensor."""
    o = torch if isinstance(y, torch.Tensor) else np
    diff = y[:, :, None] - q_pred[:, None, :]                  # (B, M, K)
    ql = q_levels[None, None, :]
    loss = o.maximum(ql * diff, (ql - 1.0) * diff)
    if mask is None:
        return loss.mean(axis=1) if o is np else loss.mean(dim=1)
    m = mask[:, :, None]
    m = m.to(loss.dtype) if o is torch else m.astype(loss.dtype)
    denom = m.sum(1) if o is torch else m.sum(axis=1)
    return (loss * m).sum(1) / denom.clip(min=1) if o is torch else \
        (loss * m).sum(axis=1) / np.clip(denom, 1, None)


def _pinball_sorted(y, q_pred, q_levels, mask):
    """Exact pinball in O(M log M + K log M) per case, via prefix sums.

    The outer-product form materialises ``(B, M, K)`` and is bandwidth-bound:
    scoring one German validation fold means 42 M elements per 128 cases and
    about 1.5 s a chunk. But the loss decomposes, for ``d = y - Q``::

        max(a*d, (a-1)*d) = a*(y-Q)+   +   (1-a)*(Q-y)+

    and both halves are partial sums of the *sorted* sample. Sort once, take a
    cumulative sum, and each quantile level costs one binary search plus
    arithmetic — no ``M x K`` array ever exists.

    This is exact, not an approximation: it is the same quantity, rearranged.
    """
    B = y.shape[0]
    K = q_pred.shape[-1]
    out = np.zeros((B, K), dtype=float)
    for i in range(B):
        v = y[i][mask[i].astype(bool)] if mask is not None else y[i]
        n = len(v)
        if n == 0:
            continue
        vs = np.sort(v)
        cs = np.concatenate([[0.0], np.cumsum(vs)])
        Q = np.asarray(q_pred[i], dtype=float)
        j = np.searchsorted(vs, Q, side="left")
        below = j * Q - cs[j]                          # sum over y < Q of (Q - y)
        above = (cs[n] - cs[j]) - (n - j) * Q          # sum over y >= Q of (y - Q)
        out[i] = (q_levels * above + (1.0 - q_levels) * below) / n
    return out


def pinball(y, q_pred, q_levels, mask=None, q_chunk: int = Q_CHUNK, exact: bool = True):
    """Pinball loss per quantile level.

    ``y`` is ``(B, M)``, ``q_pred`` is ``(B, K)``, ``q_levels`` is ``(K,)``.
    Returns ``(B, K)``, averaged over the M target values.

    Two implementations of the same quantity. numpy takes the prefix-sum route
    (:func:`_pinball_sorted`), which is ~1000x faster on the shapes this package
    actually scores. torch keeps the outer-product form, chunked over the
    quantile axis: it runs on GPU where the wide intermediate is cheap, and it
    stays differentiable in ``q_pred`` without relying on gather-through-sort.

    ``exact=False`` forces the outer form on numpy too — used by the tests to
    check the two agree.
    """
    if not isinstance(y, torch.Tensor) and exact:
        return _pinball_sorted(y, q_pred, np.asarray(q_levels, dtype=float), mask)

    K = q_pred.shape[-1]
    if K <= q_chunk:
        return _pinball_block(y, q_pred, q_levels, mask)
    parts = [_pinball_block(y, q_pred[:, i:i + q_chunk], q_levels[i:i + q_chunk], mask)
             for i in range(0, K, q_chunk)]
    return (torch.cat(parts, dim=1) if isinstance(y, torch.Tensor)
            else np.concatenate(parts, axis=1))


def crps_from_quantiles(y, q_pred, q_levels, mask=None, q_chunk: int = Q_CHUNK):
    """``2 * mean_k pinball_k`` -- the estimator every model is scored by."""
    pb = pinball(y, q_pred, q_levels, mask, q_chunk=q_chunk)
    return 2.0 * (pb.mean(dim=1) if isinstance(pb, torch.Tensor) else pb.mean(axis=1))


def crps_from_icdf(icdf_fn, y, *, k: int = 199, mask=None, q_chunk: int = 32):
    """CRPS for anything with a quantile function.

    ``icdf_fn(q) -> (B, len(q))``. The q axis is chunked because the intermediate
    ``(B, M, K)`` tensor is the binding memory constraint: at B=128, M=256,
    K=199 it is 26 M elements, and chunking to 32 levels keeps the working set
    around 4 MB.
    """
    is_torch = isinstance(y, torch.Tensor)
    grid = q_grid(k, torch_out=is_torch,
                  device=y.device if is_torch else None,
                  dtype=y.dtype if is_torch else None)
    total = None
    for lo in range(0, k, q_chunk):
        sl = grid[lo:lo + q_chunk]
        pb = pinball(y, icdf_fn(sl), sl, mask)
        s = pb.sum(dim=1) if is_torch else pb.sum(axis=1)
        total = s if total is None else total + s
    return 2.0 * total / k


def nll(logpdf_values, mask=None):
    """Mean negative log density over the target sample. ``(B, M) -> (B,)``."""
    o = torch if isinstance(logpdf_values, torch.Tensor) else np
    if mask is None:
        return -(logpdf_values.mean(dim=1) if o is torch else logpdf_values.mean(axis=1))
    m = mask.to(logpdf_values.dtype) if o is torch else mask.astype(logpdf_values.dtype)
    denom = m.sum(1) if o is torch else m.sum(axis=1)
    num = (logpdf_values * m).sum(1) if o is torch else (logpdf_values * m).sum(axis=1)
    return -num / (denom.clip(min=1) if o is torch else np.clip(denom, 1, None))


def coverage(y, lo, hi, mask=None):
    """Share of target values inside ``[lo, hi]``. ``lo``/``hi`` are ``(B,)``."""
    o = torch if isinstance(y, torch.Tensor) else np
    inside = ((y >= lo[:, None]) & (y <= hi[:, None]))
    inside = inside.to(y.dtype) if o is torch else inside.astype(float)
    if mask is None:
        return inside.mean(dim=1) if o is torch else inside.mean(axis=1)
    m = mask.to(inside.dtype) if o is torch else mask.astype(float)
    denom = m.sum(1) if o is torch else m.sum(axis=1)
    num = (inside * m).sum(1) if o is torch else (inside * m).sum(axis=1)
    return num / (denom.clip(min=1) if o is torch else np.clip(denom, 1, None))


def pit(y, cdf_fn, mask=None):
    """Probability integral transform values, for a calibration histogram.

    A perfectly calibrated model gives a uniform PIT. Its shape names the
    failure: a hump in the middle means over-wide predictions, a U means
    over-confident ones, and a tilt means a location bias.
    """
    u = cdf_fn(y)
    if mask is None:
        return u
    return u[mask] if isinstance(u, torch.Tensor) else u[mask.astype(bool)]


def crossing_rate(q_pred) -> float:
    """Share of adjacent quantile pairs that decrease. Must be 0."""
    o = torch if isinstance(q_pred, torch.Tensor) else np
    d = q_pred[:, 1:] - q_pred[:, :-1]
    bad = (d < 0)
    return float(bad.to(torch.float32).mean() if o is torch else bad.mean())


# ---------------------------------------------------------------------------
# y-space <-> metres
# ---------------------------------------------------------------------------
def crps_to_metres(crps_y, iqr_stub):
    """CRPS is linear in the target's units, so this is an exact rescaling."""
    return crps_y * iqr_stub


def nll_to_metres(nll_y, iqr_stub):
    """Add the Jacobian of ``y = (x - m)/s``. Zero gradient; reporting only."""
    o = torch if isinstance(nll_y, torch.Tensor) else np
    return nll_y + o.log(iqr_stub)


def quantiles_to_metres(q_y, med_stub, iqr_stub):
    """Standardised quantile curve -> metres in the well's own datum."""
    return med_stub[:, None] + iqr_stub[:, None] * q_y


def quantiles_to_depth(q_gwl_m, terrain_m):
    """Metres above datum -> depth below terrain. The decision-relevant view.

    Note the sense flips: the *highest* water level is the *smallest* depth, so a
    quantile curve increasing in q becomes a depth curve decreasing in q.
    """
    return terrain_m[:, None] - q_gwl_m


def exceedance_from_quantiles(q_levels, q_curve_depth, depths):
    """P(depth to water <= d) for each threshold in ``depths``.

    Read off the predicted quantile curve rather than counting samples, so it is
    available for any head and stays smooth in ``d`` -- which matters because the
    reported curve is a fine grid over 0-3 m.
    """
    out = np.empty((q_curve_depth.shape[0], len(depths)))
    for i, row in enumerate(q_curve_depth):
        # row is decreasing in q; flip so np.interp sees increasing x.
        out[i] = np.interp(depths, row[::-1], 1.0 - np.asarray(q_levels)[::-1],
                           left=0.0, right=1.0)
    return out


def empirical_quantiles(y, q_levels, mask=None) -> np.ndarray:
    """Per-row empirical quantiles, honouring a ragged mask."""
    y = np.asarray(y)
    if mask is None:
        return np.quantile(y, q_levels, axis=1).T
    out = np.empty((y.shape[0], len(q_levels)))
    for i in range(y.shape[0]):
        v = y[i][mask[i].astype(bool)]
        out[i] = np.quantile(v, q_levels) if len(v) else np.nan
    return out
