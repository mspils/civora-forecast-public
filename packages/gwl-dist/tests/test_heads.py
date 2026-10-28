"""Head contracts.

Two of these are guarantees the rest of the package leans on:

  * an untrained head *is* the pooled-shape baseline, so training can only
    improve on the strongest unconditional estimator and a training curve is
    readable without wondering whether the model found the mean;
  * the quantile head's crossing rate is exactly zero, by parameterisation
    rather than by a post-hoc sort.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from civica import config, scoring
from civica.models.nn import heads as H
from civica.models.nn.nets import Trunk

CFG = config.load()
RNG = np.random.default_rng(0)

#: A right-skewed pooled sample, like real stub-anchored targets.
POOLED = np.concatenate([RNG.normal(-0.4, 1.6, 6000),
                         RNG.normal(1.8, 3.0, 2000)])


def _untrained(name: str):
    head = H.build(name, CFG)
    trunk = Trunk(12, head.N_PARAMS, hidden=(16,), dropout=0.0)
    head.init_bias_(trunk.out, POOLED)
    return head, trunk


@pytest.mark.parametrize("name", list(H.HEADS))
def test_untrained_head_reproduces_pooled_shape(name):
    """The init_bias_ contract, at the levels that get reported."""
    head, trunk = _untrained(name)
    q = np.asarray(CFG.scoring.report_quantiles)
    with torch.no_grad():
        got = head.icdf(head(trunk(torch.zeros(4, 12))),
                        torch.as_tensor(q, dtype=torch.float32)).numpy()[0]
    want = np.quantile(POOLED, q)
    # These tolerances ARE the measured family misspecification on this
    # deliberately right-skewed sample, not numbers chosen to pass. The ladder
    # is visible in them and in the CRPS ratios below:
    #
    #   gaussian   max quantile error 1.35, CRPS 1.054x the empirical optimum
    #   johnsonsu                     0.40,      1.004x
    #   shash                         0.21,      1.008x
    #   mdn                           0.11,      1.002x
    #   quantile                      0.03,      1.001x
    #
    # A symmetric family simply cannot place both tails of a skewed
    # distribution, which is the entire argument for carrying four-parameter
    # heads. Tightening the Gaussian bound here would be asserting something
    # false about the family.
    tol = {"gaussian": 1.5, "johnsonsu": 0.45, "shash": 0.25,
           "mdn": 0.15, "quantile": 0.05}[name]
    assert np.abs(got - want).max() < tol


@pytest.mark.parametrize("name", list(H.HEADS))
def test_untrained_head_crps_close_to_pooled_optimum(name):
    """The stronger form: the untrained head scores like the pooled baseline."""
    head, trunk = _untrained(name)
    y = POOLED[None, :2000]
    yt = torch.as_tensor(y, dtype=torch.float32)
    with torch.no_grad():
        p = head(trunk(torch.zeros(1, 12)))
        crps = scoring.crps_from_icdf(
            lambda q: head.icdf(p, q).double(), yt.double(), k=99).item()
    ref = scoring.crps_from_quantiles(
        y, np.quantile(POOLED, scoring.q_grid(99))[None, :], scoring.q_grid(99))[0]
    # 1.10 is tight enough to catch a broken initialisation: the worst head
    # (Gaussian, on a skewed sample) measures 1.054, every other head 1.008 or
    # better. A head that started from noise instead of the pooled shape would
    # be far outside this.
    assert crps < ref * 1.10


@pytest.mark.parametrize("name", list(H.HEADS))
def test_icdf_is_monotone(name):
    head, trunk = _untrained(name)
    x = torch.as_tensor(RNG.normal(0, 1, (16, 12)), dtype=torch.float32)
    with torch.no_grad():
        curve = head.icdf(head(trunk(x)),
                          torch.as_tensor(scoring.q_grid(199), dtype=torch.float32))
    assert torch.diff(curve, dim=1).min() >= -1e-5


def test_quantile_head_never_crosses():
    """Exactly zero, guaranteed by the cumulative-softplus parameterisation."""
    head = H.build("quantile", CFG)
    raw = torch.as_tensor(RNG.normal(0, 5, (256, head.N_PARAMS)), dtype=torch.float32)
    knots = head(raw)[0]
    assert torch.diff(knots, dim=1).min() >= 0
    assert scoring.crossing_rate(knots) == 0.0


def test_quantile_head_reports_no_density():
    head = H.build("quantile", CFG)
    assert head.spec.has_density is False
    with pytest.raises(NotImplementedError):
        head.nll((torch.zeros(2, 19),), torch.zeros(2, 5))


@pytest.mark.parametrize("name", [n for n in H.HEADS if H.HEADS[n].HAS_DENSITY])
def test_loss_is_finite_and_differentiable(name):
    head, trunk = _untrained(name)
    x = torch.as_tensor(RNG.normal(0, 1, (8, 12)), dtype=torch.float32)
    y = torch.as_tensor(RNG.normal(0, 3, (8, 64)), dtype=torch.float32)
    loss = head.loss(head(trunk(x)), y)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in trunk.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_masked_loss_ignores_padding():
    head, trunk = _untrained("gaussian")
    x = torch.as_tensor(RNG.normal(0, 1, (4, 12)), dtype=torch.float32)
    y = torch.as_tensor(RNG.normal(0, 2, (4, 40)), dtype=torch.float32)
    mask = torch.ones(4, 40, dtype=torch.bool)
    mask[:, 25:] = False
    poisoned = y.clone()
    poisoned[:, 25:] = 1e4

    with torch.no_grad():
        p = head(trunk(x))
        full = head.loss(p, y[:, :25])
        got = head.loss(p, poisoned, mask)
    assert torch.allclose(full, got, atol=1e-5)


@pytest.mark.parametrize("name", list(H.HEADS))
def test_extreme_raw_output_stays_finite(name):
    """The soft clamps exist so one bad case cannot produce inf and take a fold
    with it. Drive the raw outputs far out and check nothing escapes."""
    head = H.build(name, CFG)
    raw = torch.as_tensor(RNG.normal(0, 60, (64, head.N_PARAMS)), dtype=torch.float32)
    with torch.no_grad():
        curve = head.icdf(head(raw),
                          torch.as_tensor(scoring.q_grid(99), dtype=torch.float32))
    assert torch.isfinite(curve).all()
