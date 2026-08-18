"""The load-bearing tests.

Everything in this package -- both model routes, every baseline, every reported
number -- depends on ``civica.dist`` and ``civica.scoring`` being right. A silent
error here would not crash anything; it would quietly poison the whole study.
So these run before anything trains.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from civica import dist, scoring

RNG = np.random.default_rng(0)

# Parameter draws inside the soft clamps the heads actually enforce.
PARAMS = {
    "gaussian": lambda n: (RNG.normal(0, 2, n), RNG.uniform(-1.5, 1.5, n)),
    "johnsonsu": lambda n: (RNG.normal(0, 2, n), RNG.uniform(-1, 1, n),
                            RNG.uniform(-2, 2, n), RNG.uniform(-0.5, 1.2, n)),
    "shash": lambda n: (RNG.normal(0, 2, n), RNG.uniform(-1, 1, n),
                        RNG.uniform(-1.5, 1.5, n), RNG.uniform(-0.5, 0.7, n)),
}
FAMILIES = list(PARAMS)


@pytest.mark.parametrize("family", FAMILIES)
def test_density_integrates_to_one(family):
    """Quadrature over each density must give 1. Catches a dropped Jacobian.

    The range comes from each parameter set's own extreme quantiles rather than
    a fixed window: Johnson SU at delta ~ 0.7 has tails far outside +-400, and a
    fixed window would report a missing-mass artefact as a density bug.
    """
    params = PARAMS[family](20)
    for i in range(20):
        p = tuple(np.atleast_1d(v[i]) for v in params)
        lo, hi = dist.icdf(family, p, np.array([1e-10, 1 - 1e-10]))[0]
        grid = np.linspace(lo, hi, 2_000_001)
        pdf = np.exp(dist.logpdf(family, p, grid[None, :]))[0]
        assert np.trapezoid(pdf, grid) == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("family", FAMILIES)
def test_icdf_inverts_cdf(family):
    params = PARAMS[family](50)
    q = np.linspace(0.001, 0.999, 97)
    x = dist.icdf(family, params, q)
    back = dist.cdf(family, params, x)
    assert np.abs(back - q[None, :]).max() < 1e-6


@pytest.mark.parametrize("family", FAMILIES)
def test_icdf_is_monotone(family):
    """A quantile curve that decreases is not a distribution."""
    params = PARAMS[family](1000)
    x = dist.icdf(family, params, scoring.q_grid(199))
    assert np.diff(x, axis=1).min() >= 0


@pytest.mark.parametrize("family", FAMILIES)
def test_numpy_and_torch_agree(family):
    """One definition per family means the two backends cannot drift apart."""
    params = PARAMS[family](30)
    y = RNG.normal(0, 3, (30, 40))
    q = scoring.q_grid(99)
    tp = tuple(torch.as_tensor(v, dtype=torch.float64) for v in params)
    ty, tq = torch.as_tensor(y), torch.as_tensor(q)

    assert np.abs(dist.logpdf(family, params, y)
                  - dist.logpdf(family, tp, ty).numpy()).max() < 1e-9
    assert np.abs(dist.icdf(family, params, q)
                  - dist.icdf(family, tp, tq).numpy()).max() < 1e-8


def test_mdn_icdf_inverts_cdf():
    n, c = 40, 3
    p = (RNG.normal(0, 1, (n, c)), RNG.normal(0, 2, (n, c)), RNG.uniform(-1, 0.5, (n, c)))
    q = scoring.q_grid(99)
    x = dist.mdn_icdf(*p, q)
    assert np.abs(dist.mdn_cdf(*p, x) - q[None, :]).max() < 1e-6
    assert np.diff(x, axis=1).min() >= 0


def test_mdn_reduces_to_gaussian_with_one_component():
    """A one-component mixture is a Gaussian; if it is not, the weights are wrong."""
    n = 25
    mu, ls = RNG.normal(0, 2, n), RNG.uniform(-1, 1, n)
    y = RNG.normal(0, 3, (n, 30))
    mixture = dist.mdn_logpdf(np.zeros((n, 1)), mu[:, None], ls[:, None], y)
    assert np.abs(mixture - dist.gaussian_logpdf(mu, ls, y)).max() < 1e-10


# ---------------------------------------------------------------------------
# CRPS
# ---------------------------------------------------------------------------
def test_grid_crps_matches_closed_form_gaussian():
    """The grid estimator is the only CRPS used for reporting, so it has to be
    right; the closed form exists solely to prove it."""
    n = 200
    mu, ls = RNG.normal(0, 2, n), RNG.uniform(-1, 1, n)
    y = RNG.normal(0, 3, (n, 64))
    exact = dist.gaussian_crps_closed(mu, ls, y).mean(axis=1)
    got = scoring.crps_from_icdf(lambda q: dist.gaussian_icdf(mu, ls, q), y, k=199)
    assert np.abs(got / exact - 1).max() < 5e-4


@pytest.mark.parametrize("k,tol", [(99, 3e-3), (199, 1e-3), (499, 5e-4)])
def test_crps_grid_bias_shrinks_with_k(k, tol):
    n = 60
    mu, ls = RNG.normal(0, 1, n), RNG.uniform(-0.5, 0.5, n)
    y = RNG.normal(0, 2, (n, 48))
    exact = dist.gaussian_crps_closed(mu, ls, y).mean(axis=1)
    got = scoring.crps_from_icdf(lambda q: dist.gaussian_icdf(mu, ls, q), y, k=k)
    assert np.abs(got / exact - 1).mean() < tol


def test_knot_interpolation_beats_linear_in_q():
    """Normal-score interpolation is why the quantile head is comparable to the
    parametric ones. Assert it is *better*, so a regression to linear-in-q is
    caught rather than merely being slightly worse.
    """
    n, knots = 40, np.asarray(scoring.q_grid(19))
    mu, ls = RNG.normal(0, 1, n), RNG.uniform(-0.5, 0.5, n)
    y = RNG.normal(0, 2, (n, 64))
    ky = dist.gaussian_icdf(mu, ls, knots)
    exact = dist.gaussian_crps_closed(mu, ls, y).mean(axis=1)

    z_space = scoring.crps_from_icdf(lambda q: dist.knots_to_icdf(knots, ky, q), y)
    q_space = scoring.crps_from_icdf(
        lambda q: np.stack([np.interp(q, knots, row) for row in ky]), y)

    err_z = np.abs(z_space / exact - 1).mean()
    err_q = np.abs(q_space / exact - 1).mean()
    assert err_z < 1e-3
    assert err_z < err_q


def test_pinball_at_median_is_half_mae():
    y = RNG.normal(0, 1, (10, 200))
    med = np.median(y, axis=1)[:, None]
    pb = scoring.pinball(y, med, np.array([0.5]))[:, 0]
    assert pb == pytest.approx(0.5 * np.abs(y - med).mean(axis=1))


def test_masked_reductions_ignore_padding():
    """Ragged evaluation batches are padded; the metrics must not see the padding."""
    y = RNG.normal(0, 1, (4, 50))
    mask = np.ones((4, 50), dtype=bool)
    mask[:, 30:] = False
    padded = y.copy()
    padded[:, 30:] = 1e6                                  # poison the pad

    q = np.array([0.1, 0.5, 0.9])
    full = scoring.pinball(y[:, :30], np.zeros((4, 3)), q)
    got = scoring.pinball(padded, np.zeros((4, 3)), q, mask=mask)
    assert np.abs(full - got).max() < 1e-12


# ---------------------------------------------------------------------------
# The y <-> metres transform
# ---------------------------------------------------------------------------
def test_jacobian_and_zero_gradient():
    """NLL in metres differs from NLL in y by exactly log(IQR), and that term
    must not move a single gradient."""
    n = 32
    iqr = np.exp(RNG.uniform(-2, 1, n))
    med = RNG.normal(0, 5, n)
    x = RNG.normal(0, 1, (n, 40)) * iqr[:, None] + med[:, None]
    y = (x - med[:, None]) / iqr[:, None]

    mu_y, ls_y = np.zeros(n), np.zeros(n)
    nll_y = scoring.nll(dist.gaussian_logpdf(mu_y, ls_y, y))
    # The same Gaussian expressed directly in metres.
    nll_m_direct = scoring.nll(dist.gaussian_logpdf(med, np.log(iqr), x))
    assert np.abs(scoring.nll_to_metres(nll_y, iqr) - nll_m_direct).max() < 1e-10

    crps_y = scoring.crps_from_icdf(lambda q: dist.gaussian_icdf(mu_y, ls_y, q), y)
    crps_m = scoring.crps_from_icdf(lambda q: dist.gaussian_icdf(med, np.log(iqr), q), x)
    assert np.abs(scoring.crps_to_metres(crps_y, iqr) - crps_m).max() < 1e-8

    t_iqr = torch.as_tensor(iqr)
    p = torch.zeros(n, dtype=torch.float64, requires_grad=True)
    loss = scoring.nll_to_metres(
        scoring.nll(dist.gaussian_logpdf(p, torch.zeros(n, dtype=torch.float64),
                                         torch.as_tensor(y))), t_iqr).sum()
    loss.backward()
    g_with = p.grad.clone()

    p2 = torch.zeros(n, dtype=torch.float64, requires_grad=True)
    scoring.nll(dist.gaussian_logpdf(p2, torch.zeros(n, dtype=torch.float64),
                                     torch.as_tensor(y))).sum().backward()
    assert torch.allclose(g_with, p2.grad, atol=1e-12)


@pytest.mark.parametrize("family", FAMILIES)
def test_affine_map_round_trip(family):
    params = PARAMS[family](20)
    a, b = 2.5, -1.25
    fwd = dist.affine_map(family, params, a, b)
    back = dist.affine_map(family, fwd, 1 / a, -b / a)
    for p0, p1 in zip(params, back):
        assert np.abs(p0 - p1).max() < 1e-9


@pytest.mark.parametrize("family", FAMILIES)
def test_affine_map_transforms_quantiles(family):
    """The map has to be exact, not approximate -- the sklearn route's per-well
    labels are converted to per-case labels through it."""
    params = PARAMS[family](20)
    a, b = 3.0, 0.75
    q = scoring.q_grid(51)
    assert np.abs(dist.icdf(family, dist.affine_map(family, params, a, b), q)
                  - (a * dist.icdf(family, params, q) + b)).max() < 1e-8


def test_gradcheck_logpdf():
    """float64 gradcheck on every family the torch route trains through."""
    y = torch.as_tensor(RNG.normal(0, 1.5, (3, 7)))
    for family in FAMILIES:
        p = tuple(torch.tensor(v, dtype=torch.float64, requires_grad=True)
                  for v in PARAMS[family](3))
        assert torch.autograd.gradcheck(
            lambda *args: dist.logpdf(family, args, y), p, eps=1e-6, atol=1e-6)


def test_exceedance_curve_is_monotone_in_depth():
    q = np.asarray(scoring.q_grid(99))
    gwl = dist.gaussian_icdf(np.zeros(5), np.zeros(5), q)
    depth = scoring.quantiles_to_depth(gwl, np.full(5, 3.0))
    grid = np.linspace(0, 6, 61)
    p = scoring.exceedance_from_quantiles(q, depth, grid)
    assert np.all(np.diff(p, axis=1) >= -1e-12)
    assert p.min() >= 0 and p.max() <= 1


# ---------------------------------------------------------------------------
# Cross-validation against scipy
#
# The families are hand-written because the torch route needs differentiable
# versions and one definition has to serve both routes -- otherwise a
# discrepancy between them would show up in the scoreboard as a route-vs-route
# difference, which is the comparison the study exists to make. But where scipy
# has the same family it is the authority, so it is used as the oracle here
# rather than trusting the implementation against itself.
# ---------------------------------------------------------------------------
def test_gaussian_matches_scipy():
    from scipy import stats

    mu, ls = RNG.normal(0, 2, 30), RNG.uniform(-1, 1, 30)
    y = RNG.normal(0, 3, (30, 20))
    q = np.linspace(0.001, 0.999, 51)
    ref = stats.norm(loc=mu[:, None], scale=np.exp(ls)[:, None])
    assert np.abs(dist.gaussian_logpdf(mu, ls, y) - ref.logpdf(y)).max() < 1e-10
    assert np.abs(dist.gaussian_icdf(mu, ls, q) - ref.ppf(q[None, :])).max() < 1e-9
    assert np.abs(dist.gaussian_cdf(mu, ls, y) - ref.cdf(y)).max() < 1e-12


def test_johnsonsu_matches_scipy():
    """scipy's (a, b, loc, scale) is exactly our (gamma, delta, xi, lam)."""
    from scipy import stats

    xi, ll, gamma, ld = PARAMS["johnsonsu"](30)
    y = RNG.normal(0, 3, (30, 20))
    q = np.linspace(0.001, 0.999, 51)
    ref = stats.johnsonsu(a=gamma[:, None], b=np.exp(ld)[:, None],
                          loc=xi[:, None], scale=np.exp(ll)[:, None])
    assert np.abs(dist.johnsonsu_logpdf(xi, ll, gamma, ld, y) - ref.logpdf(y)).max() < 1e-9
    assert np.abs(dist.johnsonsu_icdf(xi, ll, gamma, ld, q) - ref.ppf(q[None, :])).max() < 1e-7
    assert np.abs(dist.johnsonsu_cdf(xi, ll, gamma, ld, y) - ref.cdf(y)).max() < 1e-11


def test_gaussian_crps_closed_matches_scipy_definition():
    """CRPS from its definition, integral (F(t) - 1{t>=y})^2 dt, by quadrature."""
    from scipy import stats

    mu, ls = np.array([0.5]), np.array([0.2])
    y = np.array([[1.3]])
    norm = stats.norm(loc=mu[0], scale=np.exp(ls[0]))
    # Integrate either side of the indicator's jump rather than across it: a
    # trapezoid cell straddling the discontinuity carries O(h) error, which at
    # h = 4e-5 is ~1e-5 -- big enough to look like a formula bug and not be one.
    lo = np.linspace(-40, y[0, 0], 1_000_001)
    hi = np.linspace(y[0, 0], 40, 1_000_001)
    ref = (np.trapezoid(norm.cdf(lo) ** 2, lo)
           + np.trapezoid((norm.cdf(hi) - 1) ** 2, hi))
    assert dist.gaussian_crps_closed(mu, ls, y)[0, 0] == pytest.approx(ref, rel=1e-8)


def test_shash_matches_its_generating_transform():
    """No scipy equivalent exists, so validate against the definition itself:
    Y = mu + sigma * sinh((asinh(Z) + eps)/delta) with Z standard normal."""
    mu, ls, eps, ld = (np.array([0.7]), np.array([-0.3]),
                       np.array([0.6]), np.array([0.25]))
    z = RNG.normal(0, 1, 4_000_000)
    y = mu[0] + np.exp(ls[0]) * np.sinh((np.arcsinh(z) + eps[0]) / np.exp(ld[0]))
    for level in (0.05, 0.25, 0.5, 0.75, 0.95):
        got = dist.shash_icdf(mu, ls, eps, ld, np.array([level]))[0, 0]
        assert got == pytest.approx(float(np.quantile(y, level)), abs=5e-3)


def test_mdn_matches_explicit_scipy_mixture():
    from scipy import stats

    n, c = 12, 3
    logits, mu, ls = (RNG.normal(0, 1, (n, c)), RNG.normal(0, 2, (n, c)),
                      RNG.uniform(-1, 0.5, (n, c)))
    y = RNG.normal(0, 3, (n, 15))
    w = np.exp(logits - np.log(np.exp(logits).sum(1, keepdims=True)))
    ref = np.zeros_like(y)
    for j in range(c):
        ref += w[:, j:j + 1] * stats.norm(loc=mu[:, j:j + 1],
                                          scale=np.exp(ls[:, j:j + 1])).pdf(y)
    assert np.abs(np.exp(dist.mdn_logpdf(logits, mu, ls, y)) - ref).max() < 1e-12


def test_pinball_prefix_sums_match_outer_product():
    """The fast path is a rearrangement, not an approximation.

    ``max(a*d, (a-1)*d) = a*(y-Q)+ + (1-a)*(Q-y)+``, and both halves are partial
    sums of the sorted sample — so a sort plus a cumulative sum replaces the
    ``(B, M, K)`` outer product exactly. 200x faster on the shapes this package
    scores; the two must agree to floating point or the speedup is a lie.
    """
    for b, m, k, masked in [(16, 500, 199, False), (16, 500, 199, True),
                            (8, 37, 19, True), (4, 3, 5, False), (2, 1, 3, False)]:
        y = RNG.normal(0, 2, (b, m))
        q = np.sort(RNG.normal(0, 1, (b, k)), axis=1)
        levels = (np.arange(k) + 0.5) / k
        mask = None
        if masked:
            mask = np.ones((b, m), dtype=bool)
            mask[:, m // 2:] = False
            y = y.copy()
            y[~mask] = 1e6                      # poison the pad
        outer = scoring.pinball(y, q, levels, mask, exact=False)
        fast = scoring.pinball(y, q, levels, mask, exact=True)
        assert np.abs(outer - fast).max() < 1e-12


def test_pinball_handles_a_fully_masked_row():
    """A case with no valid targets must give zeros, not NaN or an IndexError."""
    y = RNG.normal(0, 1, (3, 20))
    mask = np.ones((3, 20), dtype=bool)
    mask[1] = False
    q = np.sort(RNG.normal(0, 1, (3, 7)), axis=1)
    out = scoring.pinball(y, q, (np.arange(7) + 0.5) / 7, mask)
    assert np.isfinite(out).all()
    assert np.allclose(out[1], 0.0)
