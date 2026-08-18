"""Output heads: the only thing that differs between the torch models.

Every head implements four methods, and everything else in the package -- CRPS,
any reported quantile, coverage, crossing rate, the conversion to metres, the
Odense curves -- is computed from ``icdf`` alone. Adding a head is a subclass and
a registry entry; nothing else changes.

**The clamps are load-bearing, not hygiene.** In stub-anchored units the scale a
head must express runs from roughly half the stub's spread to fifty times it,
because a window inside a single year sees none of the interannual variance.
A head that cannot reach 50x cannot represent the answer; one that is
unbounded produces ``inf`` the first time a bad case appears. So every
constrained parameter is squashed into an explicit interval wide enough for the
data and narrow enough to stay finite.

**``init_bias_`` is not a nicety either.** Each head initialises its output bias
so that the untrained model *is* the fold-local pooled-shape baseline. Training
can then only improve on the strongest unconditional estimator, and "did it
learn anything, or just find the mean?" stops being a question anyone has to ask
about a training curve.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from civica import dist

#: Scale bounds in stub-IQR units. The upper end has to cover a ~50x inflation.
LOG_SIGMA_RANGE = (float(np.log(0.05)), float(np.log(50.0)))
#: Tail-weight bounds. Below ~0.2 the sinh families produce tails so heavy that
#: their own quantiles overflow float32.
LOG_DELTA_RANGE = (float(np.log(0.2)), float(np.log(8.0)))
SKEW_RANGE = (-4.0, 4.0)

HEADS: dict[str, type[Head]] = {}


def register(name: str):
    def deco(cls):
        HEADS[name] = cls
        cls.spec = HeadSpec(name=name, n_params=cls.N_PARAMS,
                            has_density=cls.HAS_DENSITY, param_names=cls.PARAM_NAMES)
        return cls
    return deco


@dataclass(frozen=True)
class HeadSpec:
    name: str
    n_params: int
    has_density: bool
    param_names: tuple[str, ...]


def squash(raw: Tensor, lo: float, hi: float) -> Tensor:
    """Soft clamp into ``[lo, hi]``. Smooth, so it never kills a gradient dead."""
    return lo + (hi - lo) * torch.sigmoid(raw)


def unsquash(value: float, lo: float, hi: float) -> float:
    """Inverse of :func:`squash`, for setting an output bias to a known value."""
    p = float(np.clip((value - lo) / (hi - lo), 1e-4, 1 - 1e-4))
    return float(np.log(p / (1 - p)))


def fit_pooled(family: str, pooled_y: np.ndarray) -> tuple[float, ...]:
    """Parameters of ``family`` fitted to the pooled training targets.

    Used to initialise a head's output bias exactly, rather than by a
    hand-derived special case. The earlier hand-derivation for Johnson SU was
    simply wrong -- delta = 1 does *not* reduce it to a Gaussian (that is the
    delta -> infinity limit), so the untrained model started 1.85 stub-IQR away
    from the pooled shape at q05 instead of on top of it.

    The fit runs in the pooled sample's own robust space, where the bounds in
    :data:`civica.dist.BOUNDS` are calibrated, and is mapped back by the exact
    affine transform.
    """
    med = float(np.median(pooled_y))
    iqr = float(np.subtract(*np.percentile(pooled_y, [75, 25]))) or 1.0
    p_std, _, _ = dist.fit_by_crps(family, (pooled_y - med) / iqr)
    return tuple(float(v) for v in dist.affine_map(family, tuple(p_std), iqr, med))


def set_bias(linear: nn.Linear, values, ranges) -> None:
    """Write parameter values into an output bias, inverting each soft clamp."""
    with torch.no_grad():
        for i, (v, rng) in enumerate(zip(values, ranges)):
            linear.bias[i] = v if rng is None else unsquash(v, *rng)


class Head(nn.Module, abc.ABC):
    spec: ClassVar[HeadSpec]

    #: Appended to the scoreboard name when a head has a shape-defining
    #: hyperparameter. Empty for heads whose configuration is fixed.
    name_suffix: str = ""
    N_PARAMS: ClassVar[int] = 0
    HAS_DENSITY: ClassVar[bool] = True
    PARAM_NAMES: ClassVar[tuple[str, ...]] = ()

    @abc.abstractmethod
    def forward(self, raw: Tensor) -> tuple[Tensor, ...]:
        """``(B, n_params)`` -> constrained parameters. The clamps live here."""

    @abc.abstractmethod
    def icdf(self, p: tuple[Tensor, ...], q: Tensor) -> Tensor:
        """``(B, K)``, non-decreasing in q. The one method everything needs."""

    def nll(self, p: tuple[Tensor, ...], y: Tensor) -> Tensor:
        raise NotImplementedError(f"{self.spec.name} has no density")

    def loss(self, p, y: Tensor, mask: Tensor | None = None,
             w: Tensor | None = None) -> Tensor:
        """Masked, well-weighted mean negative log density."""
        per = self.nll(p, y)
        return _reduce(per, mask, w)

    @abc.abstractmethod
    def init_bias_(self, linear: nn.Linear, pooled_y: np.ndarray) -> None:
        """Set the output bias so an untrained net reproduces the pooled shape."""


def _reduce(per_value: Tensor, mask: Tensor | None, w: Tensor | None) -> Tensor:
    """Mean over targets, then a weighted mean over cases."""
    if mask is None:
        per_case = per_value.mean(dim=1)
    else:
        m = mask.to(per_value.dtype)
        per_case = (per_value * m).sum(1) / m.sum(1).clamp(min=1)
    if w is None:
        return per_case.mean()
    return (per_case * w).sum() / w.sum().clamp(min=1e-8)


@register("gaussian")
class GaussianHead(Head):
    N_PARAMS, PARAM_NAMES = 2, ("mu", "log_sigma")

    def forward(self, raw):
        return raw[:, 0], squash(raw[:, 1], *LOG_SIGMA_RANGE)

    def icdf(self, p, q):
        return dist.gaussian_icdf(*p, q)

    def nll(self, p, y):
        return -dist.gaussian_logpdf(*p, y)

    RANGES = (None, LOG_SIGMA_RANGE)

    def init_bias_(self, linear, pooled_y):
        set_bias(linear, fit_pooled("gaussian", pooled_y), self.RANGES)


@register("johnsonsu")
class JohnsonSUHead(Head):
    """Four parameters, analytic pdf *and* analytic icdf.

    The default: groundwater level is bounded above by the terrain and recedes
    slowly, so its distribution is skewed and the upper tail is the
    decision-relevant end. A symmetric family has to trade one tail against the
    other; this is the smallest family that does not.
    """

    N_PARAMS, PARAM_NAMES = 4, ("xi", "log_lam", "gamma", "log_delta")

    def forward(self, raw):
        return (raw[:, 0],
                squash(raw[:, 1], *LOG_SIGMA_RANGE),
                squash(raw[:, 2], *SKEW_RANGE),
                squash(raw[:, 3], *LOG_DELTA_RANGE))

    def icdf(self, p, q):
        return dist.johnsonsu_icdf(*p, q)

    def nll(self, p, y):
        return -dist.johnsonsu_logpdf(*p, y)

    RANGES = (None, LOG_SIGMA_RANGE, SKEW_RANGE, LOG_DELTA_RANGE)

    def init_bias_(self, linear, pooled_y):
        set_bias(linear, fit_pooled("johnsonsu", pooled_y), self.RANGES)


@register("shash")
class ShashHead(Head):
    """Jones-Pewsey sinh-arcsinh. Same rung as Johnson SU, different geometry."""

    N_PARAMS, PARAM_NAMES = 4, ("mu", "log_sigma", "eps", "log_delta")

    def forward(self, raw):
        return (raw[:, 0],
                squash(raw[:, 1], *LOG_SIGMA_RANGE),
                squash(raw[:, 2], -3.0, 3.0),
                squash(raw[:, 3], *LOG_DELTA_RANGE))

    def icdf(self, p, q):
        return dist.shash_icdf(*p, q)

    def nll(self, p, y):
        return -dist.shash_logpdf(*p, y)

    RANGES = (None, LOG_SIGMA_RANGE, (-3.0, 3.0), LOG_DELTA_RANGE)

    def init_bias_(self, linear, pooled_y):
        set_bias(linear, fit_pooled("shash", pooled_y), self.RANGES)


@register("mdn")
class MixtureHead(Head):
    """Mixture of Gaussians: no family assumption, and the easiest to overfit.

    The entropy bonus is not decoration. Left alone, a mixture trained by
    likelihood collapses a component onto a single point, drives its variance to
    zero and takes the log-likelihood to infinity; that failure is essentially
    guaranteed at these tail weights. A floor on the component scale plus a small
    push toward balanced weights prevents it.
    """

    HAS_DENSITY = True
    PARAM_NAMES = ("logits", "mu", "log_sigma")
    N_PARAMS = 9                       # 3 components x 3, overwritten per instance

    def __init__(self, n_components: int = 3, entropy_bonus: float = 1e-3):
        super().__init__()
        self.c = n_components
        self.entropy_bonus = entropy_bonus
        self.N_PARAMS = 3 * n_components

    @property
    def name_suffix(self) -> str:
        """Component count, so ``nn:mdn3`` and ``nn:mdn5`` are different models.

        Predictions are replaced by model name, and the superseded-rows archive
        only triggers on a case-table mismatch -- so without this, re-running the
        mixture with a different component count silently overwrites the previous
        result with no warning and no way back.
        """
        return str(self.c)

    def forward(self, raw):
        c = self.c
        return (raw[:, :c],
                raw[:, c:2 * c],
                squash(raw[:, 2 * c:3 * c], *LOG_SIGMA_RANGE))

    def icdf(self, p, q):
        return dist.mdn_icdf(*p, q)

    def nll(self, p, y):
        return -dist.mdn_logpdf(*p, y)

    def loss(self, p, y, mask=None, w=None):
        base = super().loss(p, y, mask, w)
        logw = torch.log_softmax(p[0], dim=-1)
        entropy = -(logw.exp() * logw).sum(-1).mean()
        return base - self.entropy_bonus * entropy

    def init_bias_(self, linear, pooled_y):
        c = self.c
        # Components spread over the pooled quantiles, equal weights, each wide
        # enough to overlap its neighbours -- so the mixture starts as a smooth
        # approximation of the pooled shape rather than a comb.
        # Fit an actual mixture to the pooled sample rather than guessing
        # component placement: a quantile-spacing heuristic left the untrained
        # model 0.52 stub-IQR from the pooled shape in the tails, which breaks
        # the "training can only improve on the baseline" guarantee that makes
        # a training curve readable.
        from sklearn.mixture import GaussianMixture

        sub = pooled_y if len(pooled_y) <= 20_000 else \
            np.random.default_rng(0).choice(pooled_y, 20_000, replace=False)
        gm = GaussianMixture(n_components=c, covariance_type="diag",
                             random_state=0, reg_covar=1e-4).fit(sub.reshape(-1, 1))
        order = np.argsort(gm.means_.ravel())
        means = gm.means_.ravel()[order]
        sigmas = np.sqrt(gm.covariances_.ravel()[order])
        logits = np.log(np.clip(gm.weights_[order], 1e-6, None))
        with torch.no_grad():
            linear.bias[:c] = torch.as_tensor(logits - logits.mean(),
                                              dtype=linear.bias.dtype)
            linear.bias[c:2 * c] = torch.as_tensor(means, dtype=linear.bias.dtype)
            for j, s in enumerate(sigmas):
                linear.bias[2 * c + j] = unsquash(
                    float(np.log(max(s, 1e-3))), *LOG_SIGMA_RANGE)


@register("quantile")
class QuantileHead(Head):
    """Regress the quantile curve directly under pinball loss.

    No density, therefore no NLL -- reported as NaN, by construction rather than
    by omission. In exchange there is no family to misspecify, and the
    cumulative-softplus parameterisation makes the crossing rate exactly zero
    rather than approximately zero.

    Between the trained knots the curve is interpolated in normal-score space,
    which is what keeps this head comparable to the parametric ones: interpolated
    linearly in q it under-resolves the tails and its CRPS is biased by -0.02%,
    against +0.00% in z-space.
    """

    HAS_DENSITY = False
    PARAM_NAMES = ("knots",)
    N_PARAMS = 19

    def __init__(self, levels=None):
        super().__init__()
        lv = np.asarray(levels if levels is not None else
                        [0.005, 0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50,
                         0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.975, 0.99, 0.995])
        self.register_buffer("levels", torch.as_tensor(lv, dtype=torch.float32))
        self.N_PARAMS = len(lv)

    def forward(self, raw):
        # q0 + cumulative positive increments: monotone by construction.
        knots = raw[:, :1] + torch.cumsum(F.softplus(raw[:, 1:]), dim=1)
        return (torch.cat([raw[:, :1], knots], dim=1),)

    def icdf(self, p, q):
        return dist.knots_to_icdf(self.levels.to(p[0].dtype), p[0], q)

    def loss(self, p, y, mask=None, w=None):
        knots = p[0]
        diff = y[:, :, None] - knots[:, None, :]
        lv = self.levels.to(y.dtype)[None, None, :]
        per = torch.maximum(lv * diff, (lv - 1.0) * diff)     # (B, M, K)
        if mask is None:
            per_case = per.mean(dim=(1, 2))
        else:
            m = mask.to(per.dtype)[:, :, None]
            per_case = (per * m).sum((1, 2)) / (m.sum((1, 2)) * per.shape[2]).clamp(min=1)
        if w is None:
            return per_case.mean()
        return (per_case * w).sum() / w.sum().clamp(min=1e-8)

    def init_bias_(self, linear, pooled_y):
        target = np.quantile(pooled_y, self.levels.cpu().numpy())
        gaps = np.maximum(np.diff(target), 1e-4)
        with torch.no_grad():
            linear.bias[0] = float(target[0])
            # inverse softplus, so the initial increments reproduce the gaps
            linear.bias[1:] = torch.as_tensor(np.log(np.expm1(gaps)),
                                              dtype=linear.bias.dtype)


def build(name: str, cfg) -> Head:
    if name not in HEADS:
        raise KeyError(f"unknown head {name!r}; have {sorted(HEADS)}")
    if name == "mdn":
        return HEADS[name](n_components=cfg.model.n_components)
    if name == "quantile":
        return HEADS[name](levels=cfg.scoring.knot_quantiles)
    return HEADS[name]()
