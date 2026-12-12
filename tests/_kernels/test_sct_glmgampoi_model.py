"""Synthetic fixed-offset checks; not SCT integration."""
import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.stats import nbinom, poisson

from sctidy._kernels.sct_glmgampoi_model import _fit_fixed_alpha_intercept


@pytest.mark.parametrize('alpha', [0., 1e-8, .2, 3., 100.])
def test_mean_independent_scalar_oracle(alpha):
    y = np.array([0, 1, 0, 8, 2, 15, 0, 3, 20, 1, 5, 2])
    off = np.log(np.array([10, 20, 12, 30, 18, 40, 11, 22, 50, 16, 25, 14]))
    # Direct scalar score and likelihood, independent from stable expit score.
    def score(b):
        m = np.exp(b+off)
        return np.sum((y-m)/(1+alpha*m))
    ref = brentq(score, -20, 10, xtol=1e-13)
    fit = _fit_fixed_alpha_intercept(y, off, alpha)
    assert fit['converged']
    assert abs(fit['intercept']-ref) < 2e-10
    ll = lambda b: np.sum(poisson.logpmf(y, np.exp(b+off))) if alpha == 0 else np.sum(nbinom.logpmf(y, 1/alpha, 1/(1+alpha*np.exp(b+off))))
    assert ll(fit['intercept']) >= max(ll(ref-1e-4), ll(ref+1e-4))
    np.testing.assert_allclose(fit['mu'], np.exp(ref+off), rtol=2e-10)


def test_fixed_alpha_intercept_unrepresentable_means():
    # Kept from the deleted Decimal fixed-depth model tests (2026-11-29): the
    # production scalar mean kernel must report, not clip, unrepresentable means.
    m = _fit_fixed_alpha_intercept([1, 0], [-1000., 1000.], 0.)
    assert m['status'] == 'numerical_range_failure'
    assert _fit_fixed_alpha_intercept([1e308, 1e308], [0., 0.], .1)['status'] == 'numerical_range_failure'
