"""Exact bounded Newton QP and L1 stopping of the vendored spacexr IRWLS (batch 20).

spacexr solveWLS solves ``min 0.5 d'Hd - dvec'd, d >= -w`` with
``quadprog::solve.QP`` and solveIRWLS.weights stops on
``norm(as.matrix(new - old))`` (type "O" = L1). These tests check the active-set
solver against an exhaustive KKT enumeration (independent of the solver's path)
and the stopping rule; the R comparison lives in
``tests/spatial/test_spatial_rctd_exact_r_oracle.py``.
"""
from itertools import product
from unittest.mock import patch

import numpy as np
import pytest

from sctidy._vendor import rctd
from sctidy._vendor.rctd import QP_KKT_TOL, bounded_qp, fit


def enumerate_qp(hess, grad, lower):
    """Unique KKT point by trying every active set (small n only)."""
    n = len(grad)
    hits = []
    for mask in product([False, True], repeat=n):
        act = np.array(mask)
        d = np.where(act, lower, 0.)
        free = ~act
        if free.any():
            d[free] = np.linalg.solve(hess[np.ix_(free, free)],
                                      -(grad[free] + hess[np.ix_(free, act)] @ lower[act]))
        lam = hess @ d + grad
        if (d >= lower - 1e-12).all() and (lam[act] >= -1e-12).all():
            hits.append(d)
    assert hits
    for d in hits[1:]:                                    # degenerate active sets give the same point
        np.testing.assert_allclose(d, hits[0], rtol=0, atol=1e-10)
    return hits[0]


def spd(rng, n, cond=1e3):
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return (q * np.geomspace(1, 1 / cond, n)) @ q.T + 1e-7 * np.eye(n)


def kkt_residual(hess, grad, lower, d):
    lam = hess @ d + grad
    at = np.isclose(d, lower, rtol=0, atol=1e-14)
    return max(np.abs(lam[~at]).max(initial=0.), -lam[at].min(initial=0.), (lower - d).max(initial=0.))


def test_interior_solution_equals_newton_step():
    rng = np.random.default_rng(1)
    for n in (1, 2, 5, 12):
        hess = spd(rng, n)
        target = rng.uniform(.1, 1, n)
        grad = -hess @ target
        d = bounded_qp(hess, grad, -np.full(n, 5.))
        np.testing.assert_allclose(d, target, rtol=1e-10, atol=1e-12)


def test_active_bounds_match_exhaustive_kkt():
    rng = np.random.default_rng(2)
    for trial in range(300):
        n = int(rng.integers(1, 7))
        hess = spd(rng, n, cond=10 ** rng.uniform(0, 6))
        hess /= np.linalg.norm(hess, 2)
        grad = rng.normal(size=n)
        w = rng.uniform(0, 1, n)
        w[rng.random(n) < .3] = 0                          # zero weights: bound d >= 0 active at start
        d = bounded_qp(hess, grad, -w)
        expected = enumerate_qp(hess, grad, -w)
        np.testing.assert_allclose(d, expected, rtol=0, atol=1e-10 * max(1, np.abs(expected).max()), err_msg=str(trial))
        assert kkt_residual(hess, grad, -w, d) <= QP_KKT_TOL * max(1, np.abs(grad).max(), np.abs(w).max())
        assert (d >= -w).all()
        assert np.array_equal(d[np.isclose(d, -w, rtol=0, atol=0)], -w[np.isclose(d, -w, rtol=0, atol=0)])


def test_degenerate_ties():
    # Identical columns (rank one before the ridge), as for identical cell-type profiles.
    base = np.array([[1., 1, 0], [1, 1, 0], [0, 0, 2]]) + 1e-7 * np.eye(3)
    for grad in (np.array([-1., -1, 1]), np.array([1., 1, -1]), np.array([-1., -1, -1])):
        lower = -np.array([.2, .2, .4])
        np.testing.assert_allclose(bounded_qp(base, grad, lower), enumerate_qp(base, grad, lower), atol=1e-9)
    # Unconstrained minimiser exactly on the bound: zero multiplier, both classifications agree.
    hess = np.diag([1., 2.])
    np.testing.assert_allclose(bounded_qp(hess, np.array([.5, -1.]), np.array([-.5, -1.])), [-.5, .5], rtol=0, atol=1e-15)
    # Two bounds block at the same step length (ratio tie): the smaller index enters first.
    np.testing.assert_allclose(bounded_qp(np.eye(2), np.array([2., 2.]), np.array([-1., -1.])), [-1., -1.])
    # All bounds zero (all weights zero) and a gradient pushing inward.
    np.testing.assert_array_equal(bounded_qp(np.eye(3), np.ones(3), np.zeros(3)), np.zeros(3))


def test_errors_are_explicit():
    with pytest.raises(ValueError):
        bounded_qp(np.eye(2), np.ones(2), np.array([.1, -1.]))   # positive lower bound
    with pytest.raises(ValueError):
        bounded_qp(np.eye(2), np.array([np.nan, 1.]), -np.ones(2))
    with pytest.raises(RuntimeError, match='positive definite'):
        bounded_qp(np.array([[1., 2], [2, 1]]), np.array([-1., -1]), -np.ones(2))


def test_fit_stops_on_l1_change():
    rng = np.random.default_rng(5)
    s = rng.uniform(1, 30, (25, 4))
    y = rng.poisson(s @ np.array([.4, .3, .2, .1])).astype(float)
    steps = []
    real = rctd.bounded_qp

    def spy(hess, grad, lower):
        d = real(hess, grad, lower)
        steps.append(-lower.copy())
        return d

    with patch('sctidy._vendor.rctd.bounded_qp', spy):
        w, ok, iterations = fit(s, y, 700., sigma=40, tolerance=.001)
    weights = steps[1:] + [w]
    changes = [np.abs(b - a).sum() for a, b in zip(steps, weights)]
    assert ok and iterations == len(changes)
    assert changes[-1] <= .001 and all(c > .001 for c in changes[:-1])
    # The L2 norm would have stopped earlier on this input (the batch-20 root cause).
    assert any(np.linalg.norm(b - a) <= .001 for a, b in zip(steps[:-1], weights[:-1]))
