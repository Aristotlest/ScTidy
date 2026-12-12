# SPDX-License-Identifier: GPL-3.0-or-later
"""Clean-room binomial IRLS solver (sctidy._r.glmnet_irls): contract checks without R.

The black-box comparison with R glmnet 5.2 is in
tests/_r/test_glmnet_irls_r_oracle.py; specification and provenance are in
docs/cleanroom/glmnet/.
"""
import numpy as np

from sctidy._r.glmnet_irls import binomial_deviance, binomial_null_deviance, irls_wls_binomial

PMIN, EXMX = 1e-9, 250.0


def test_inputs_not_modified_and_types():
    rng = np.random.default_rng(5)
    Z = rng.standard_normal((40, 3)); y = (rng.random(40) < 0.5).astype(float)
    w = np.full(40, 1 / 40); vp = np.ones(3); cl = np.full(3, -np.inf); cu = np.full(3, np.inf)
    binit = np.array([0.1, -0.1, 0.0])
    copies = [a.copy() for a in (Z, y, w, vp, cl, cu, binit)]
    out = irls_wls_binomial(Z, y, w, 0.5, 0.01, vp, cl, cu, True, 1e-10, 25, 1000, EXMX, PMIN,
                            binit, 0.2)
    for a, c in zip((Z, y, w, vp, cl, cu, binit), copies):
        np.testing.assert_array_equal(a, c)
    beta, b0, dev, npass, conv = out
    assert beta is not binit and beta.dtype == np.float64 and beta.shape == (3,)
    assert isinstance(b0, float) and isinstance(dev, float) and isinstance(conv, bool)
    assert isinstance(npass, (int, np.integer))
    # intercept held fixed when intr=False
    out2 = irls_wls_binomial(Z, y, w, 0.5, 0.01, vp, cl, cu, False, 1e-10, 25, 1000, EXMX, PMIN,
                             binit, 0.2)
    assert out2[1] == 0.2
    # non-convergence: max_cd exhausted -> converged False, finite output, n_pass == max_cd
    out3 = irls_wls_binomial(Z, y, w, 0.5, 0.0, vp, cl, cu, True, 1e-30, 25, 3, EXMX, PMIN,
                             np.zeros(3), 0.0)
    assert out3[4] is False and out3[3] == 3 and np.all(np.isfinite(out3[0]))


def test_deviance_functions():
    y = np.array([0.0, 1.0, 1.0, 0.0]); w = np.array([0.1, 0.2, 0.3, 0.4])
    q0 = 0.5
    ref = -2 * np.sum(w * (y * np.log(q0) + (1 - y) * np.log(1 - q0)))
    assert abs(binomial_null_deviance(y, w, False, PMIN) - ref) < 1e-15
    q0 = 0.5
    ref = -2 * np.sum(w * (y * np.log(q0) + (1 - y) * np.log(1 - q0)))
    assert abs(binomial_null_deviance(y, w, True, PMIN) - ref) < 1e-15
    prob = np.array([0.0, 1.0, 0.7, 0.2])
    pc = np.clip(prob, PMIN, 1 - PMIN)
    ref = -2 * np.sum(w * np.where(y > 0.5, np.log(pc), np.log(1 - pc)))
    assert abs(binomial_deviance(y, w, prob, PMIN) - ref) < 1e-13


def test_caller_uses_half_nulldev_tolerance():
    # D7: fit_glmnet_binomial passes 0.5 * thresh * nulldev (absolute) to the solver.
    from sctidy._r import glmnet_binomial as gb
    assert gb._NULLDEV_TOL_FACTOR == 0.5
