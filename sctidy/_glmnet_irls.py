# SPDX-License-Identifier: GPL-3.0-or-later
"""Weighted binomial elastic-net inner solver (IRLS + cyclic coordinate descent).

Independent clean-room implementation written from a method specification
derived from

    Friedman, J., Hastie, T. & Tibshirani, R. (2010) Regularization paths for
    generalized linear models via coordinate descent.  Journal of Statistical
    Software 33(1):1-22.  doi:10.18637/jss.v033.i01

and from the published documentation of the R package glmnet (help pages
``?glmnet`` / ``?glmnet.control`` / ``?glmnet.fit`` and the vignettes "An
Introduction to glmnet" (Appendix 0, convergence criteria) and "The family
argument for glmnet").  No glmnet source code (R, Fortran or C++) was
consulted.

The problem solved, on the standardized predictor scale with weights summing
to one, is

    min  -sum_i w_i [y_i eta_i - log(1 + exp(eta_i))]
         + lam * sum_j vp_j [(1 - alpha)/2 b_j^2 + alpha |b_j|]
    s.t. cl_lower_j <= b_j <= cl_upper_j,   eta_i = b0 + x_i' b,

by a proximal-Newton (IRLS) outer loop with unit Newton steps and a cyclic
coordinate-descent inner loop with active-set cycling.

Numerical guards (documented design choices): the linear predictor is clipped
to [-exmx, exmx] and fitted probabilities to [pmin, 1 - pmin] (the paper's
epsilon rule is replaced by glmnet.control's ``pmin``); only (quasi-)separable
data are affected.  A coordinate whose quadratic denominator is zero is set to
zero.

Convergence: an inner sweep converges when max_j xv_j * delta_j^2 (including
the intercept, with sum_i v_i) is below ``thresh``; the IRLS loop converges
when the same measure between the coefficients before and after an inner loop
is below ``thresh``.  ``thresh`` is ABSOLUTE: callers pass the glmnet-relative
threshold already multiplied by the null deviance
(``thresh_rel * binomial_null_deviance(...)``).

This file is part of ScTidy and is distributed under the GNU General Public
License, version 3 or (at your option) any later version.
"""

from __future__ import annotations

import numba
import numpy as np

__all__ = ["binomial_null_deviance", "binomial_deviance", "irls_wls_binomial"]


@numba.njit(cache=False)
def binomial_null_deviance(y, w, intercept, pmin):
    """Deviance of the null model (intercept-only, or p = 0.5 without intercept)."""
    n = y.shape[0]
    if intercept:
        sw = 0.0
        swy = 0.0
        for i in range(n):
            sw += w[i]
            swy += w[i] * y[i]
        q0 = swy / sw
    else:
        q0 = 0.5
    if q0 < pmin:
        q0 = pmin
    elif q0 > 1.0 - pmin:
        q0 = 1.0 - pmin
    lq = np.log(q0)
    l1q = np.log(1.0 - q0)
    s = 0.0
    for i in range(n):
        s += w[i] * (y[i] * lq + (1.0 - y[i]) * l1q)
    return -2.0 * s


@numba.njit(cache=False)
def binomial_deviance(y, w, prob, pmin):
    """Binomial deviance for binary y with probabilities clipped to [pmin, 1-pmin]."""
    n = y.shape[0]
    hi = 1.0 - pmin
    s = 0.0
    for i in range(n):
        pc = prob[i]
        if pc < pmin:
            pc = pmin
        elif pc > hi:
            pc = hi
        if y[i] > 0.5:
            s += w[i] * np.log(pc)
        else:
            s += w[i] * np.log(1.0 - pc)
    return -2.0 * s


@numba.njit(cache=False)
def _linear_predictor(x, beta, b0, exmx, eta):
    n, p = x.shape
    for i in range(n):
        e = b0
        for j in range(p):
            e += x[i, j] * beta[j]
        if e > exmx:
            e = exmx
        elif e < -exmx:
            e = -exmx
        eta[i] = e


@numba.njit(cache=False)
def irls_wls_binomial(x, y, w, alpha, lam, penalty, cl_lower, cl_upper, intr,
                      thresh, max_irls, max_cd, exmx, pmin,
                      beta_init, intercept_init):
    """Solve one penalized weighted logistic problem at a fixed lambda.

    Parameters
    ----------
    x : (n, p) float64, standardized predictors.
    y : (n,) float64, binary response in {0.0, 1.0}.
    w : (n,) float64, observation weights, non-negative, summing to 1.
    alpha, lam : float, elastic-net mixing and penalty level (glmnet scale).
    penalty : (p,) float64, penalty factors (already rescaled by the caller).
    cl_lower, cl_upper : (p,) float64, box limits on the standardized scale.
    intr : bool, fit an (unpenalized) intercept; otherwise it is held at
        ``intercept_init``.
    thresh : float, ABSOLUTE convergence threshold (relative threshold times
        null deviance, computed by the caller).
    max_irls : int, maximum IRLS (outer) iterations.
    max_cd : int, maximum coordinate-descent passes in this call (cumulative).
    exmx : float, bound on |linear predictor|.
    pmin : float, probability floor.
    beta_init : (p,) float64, warm start; intercept_init : float.

    Returns
    -------
    beta : (p,) float64 new array
    intercept : float
    dev : float, binomial deviance at the returned solution
    n_pass : int64, coordinate-descent passes performed
    converged : bool
    """
    n, p = x.shape
    beta = beta_init.copy()
    b0 = intercept_init
    tol = thresh
    n_pass = np.int64(0)
    converged = False
    hi = 1.0 - pmin

    eta = np.empty(n)
    v = np.empty(n)
    r = np.empty(n)
    xv = np.empty(p)
    beta_old = np.empty(p)
    active = np.empty(p, dtype=np.int64)

    for _it in range(max_irls):
        # quadratic approximation at the current iterate
        _linear_predictor(x, beta, b0, exmx, eta)
        sv = 0.0
        for i in range(n):
            pr = 1.0 / (1.0 + np.exp(-eta[i]))
            if pr < pmin:
                pr = pmin
            elif pr > hi:
                pr = hi
            v[i] = w[i] * pr * (1.0 - pr)
            r[i] = w[i] * (y[i] - pr)
            sv += v[i]
        for j in range(p):
            s = 0.0
            for i in range(n):
                s += v[i] * x[i, j] * x[i, j]
            xv[j] = s
        for j in range(p):
            beta_old[j] = beta[j]
        b0_old = b0

        # inner penalized weighted least squares by cyclic coordinate descent
        inner_failed = False
        full = True
        while True:
            if n_pass >= max_cd:
                inner_failed = True
                break
            n_pass += 1
            if full:
                n_act = p
                for j in range(p):
                    active[j] = j
            else:
                n_act = 0
                for j in range(p):
                    if beta[j] != 0.0:
                        active[n_act] = j
                        n_act += 1
            dlx = 0.0
            for k in range(n_act):
                j = active[k]
                bj = beta[j]
                u = 0.0
                for i in range(n):
                    u += x[i, j] * r[i]
                u += xv[j] * bj
                den = xv[j] + lam * (1.0 - alpha) * penalty[j]
                if den > 0.0:
                    gam = lam * alpha * penalty[j]
                    au = abs(u) - gam
                    if au > 0.0:
                        bn = au / den if u > 0.0 else -au / den
                    else:
                        bn = 0.0
                else:
                    bn = 0.0
                if bn < cl_lower[j]:
                    bn = cl_lower[j]
                if bn > cl_upper[j]:
                    bn = cl_upper[j]
                d = bn - bj
                if d != 0.0:
                    for i in range(n):
                        r[i] -= d * v[i] * x[i, j]
                    beta[j] = bn
                    c = xv[j] * d * d
                    if c > dlx:
                        dlx = c
            if intr:
                sr = 0.0
                for i in range(n):
                    sr += r[i]
                d0 = sr / sv
                if d0 != 0.0:
                    b0 += d0
                    for i in range(n):
                        r[i] -= d0 * v[i]
                    c = sv * d0 * d0
                    if c > dlx:
                        dlx = c
            if dlx < tol:
                if full:
                    break
                full = True
            else:
                full = False
        if inner_failed:
            break

        ch = 0.0
        for j in range(p):
            d = beta[j] - beta_old[j]
            c = xv[j] * d * d
            if c > ch:
                ch = c
        if intr:
            d = b0 - b0_old
            c = sv * d * d
            if c > ch:
                ch = c
        if ch < tol:
            converged = True
            break

    _linear_predictor(x, beta, b0, exmx, eta)
    prob = np.empty(n)
    for i in range(n):
        prob[i] = 1.0 / (1.0 + np.exp(-eta[i]))
    dev = binomial_deviance(y, w, prob, pmin)
    return beta, b0, dev, n_pass, converged
