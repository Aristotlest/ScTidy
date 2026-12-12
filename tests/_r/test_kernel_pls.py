# SPDX-License-Identifier: GPL-3.0-or-later
"""Clean-room kernel PLS (sctidy._r.kernel_pls): shapes, edge cases and input errors.

No R needed.  The black-box comparison with R pls 2.9.0 is in
tests/_r/test_kernel_pls_r_oracle.py; specification and provenance are in
docs/cleanroom/kernelpls/.
"""
import numpy as np
import pytest

from sctidy._r.kernel_pls import kernel_pls, pls_r2_rmsep


def _gen(rng, n, p, q):
    X = rng.standard_normal((n, p)) * np.exp(rng.standard_normal(p))
    B = rng.standard_normal((min(2, p), q))
    Y = X[:, :min(2, p)] @ B + rng.standard_normal((n, q))
    return X, Y


def test_shapes_and_1d_y():
    rng = np.random.default_rng(1)
    X, Y = _gen(rng, 20, 6, 1)
    a = kernel_pls(X, Y[:, 0], 3)
    b = kernel_pls(X, Y, 3)
    exp = {"scores": (20, 3), "loadings": (6, 3), "loading_weights": (6, 3),
           "projection": (6, 3), "y_loadings": (1, 3), "y_scores": (20, 3),
           "x_means": (6,), "y_means": (1,), "fitted": (20, 1, 3), "residuals": (20, 1, 3),
           "x_var": (3,)}
    for k, s in exp.items():
        assert a[k].shape == s and a[k].dtype == np.float64 and a[k].flags.c_contiguous, k
        np.testing.assert_array_equal(a[k], b[k])
    assert isinstance(a["x_total_var"], float)
    r2, rm = pls_r2_rmsep(Y[:, 0], a["fitted"])
    assert r2.shape == (1, 4) and rm.shape == (1, 4)


def test_constant_response_ieee():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((10, 4))
    Y = np.column_stack([rng.standard_normal(10), np.full(10, 3.0)])
    fit = kernel_pls(X, Y, 2)
    r2, rm = pls_r2_rmsep(Y, fit["fitted"])
    assert np.all(~np.isfinite(r2[1]))
    assert np.all(np.isfinite(rm))


@pytest.mark.parametrize("kw", [
    dict(n=10, p=5, ncomp=0), dict(n=10, p=5, ncomp=6), dict(n=6, p=20, ncomp=6),
    dict(n=10, p=5, ncomp=2.0), dict(n=1, p=3, ncomp=1),
])
def test_value_errors_ncomp(kw):
    rng = np.random.default_rng(3)
    X = rng.standard_normal((kw["n"], kw["p"]))
    y = rng.standard_normal(kw["n"])
    with pytest.raises(ValueError):
        kernel_pls(X, y, kw["ncomp"])


def test_value_errors_input():
    rng = np.random.default_rng(4)
    X = rng.standard_normal((10, 3))
    y = rng.standard_normal(10)
    with pytest.raises(ValueError):
        kernel_pls(X, y[:9], 2)
    Xn = X.copy(); Xn[0, 0] = np.nan
    with pytest.raises(ValueError):
        kernel_pls(Xn, y, 2)
    yi = y.copy(); yi[1] = np.inf
    with pytest.raises(ValueError):
        kernel_pls(X, yi, 2)
    with pytest.raises(ValueError):
        kernel_pls(X[:, 0], y, 1)


def test_degenerate_raises():
    X = np.zeros((6, 3)); X[:, 0] = np.arange(6.0)
    y = np.arange(6.0)
    with pytest.raises(FloatingPointError):
        kernel_pls(X, y, 2)


def test_q1_sign_rule_never_flips_and_multi_rule_holds():
    # Sign rule: the largest |S'w| element is positive (S the deflated X'Y).  For q = 1
    # S'w = |S| > 0, so no flip; scores then correlate positively with the response.
    rng = np.random.default_rng(5)
    X, Y = _gen(rng, 30, 7, 1)
    fit = kernel_pls(X, Y, 3)
    yc = Y[:, 0] - Y[:, 0].mean()
    assert yc @ fit['scores'][:, 0] > 0
    X, Y = _gen(rng, 30, 7, 3)
    fit = kernel_pls(X, Y, 1)
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    g = (Xc.T @ Yc).T @ fit['loading_weights'][:, 0]
    assert g[np.argmax(np.abs(g))] > 0
