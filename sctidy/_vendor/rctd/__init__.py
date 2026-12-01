"""Minimal spacexr-derived CPU likelihood/IRWLS kernels (GPL-3.0).

Source revision and resource derivation: licenses/rctd/NOTICE.md.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import cho_factor, cho_solve

# Relative KKT tolerance of the bounded Newton QP (see bounded_qp).
QP_KKT_TOL = 1e-9


@lru_cache(maxsize=1)
def tables():
    with np.load(Path(__file__).with_name('likelihood.npz'), allow_pickle=False) as z:
        return z['sigma'], z['x'], z['q']


@lru_cache(maxsize=4)
def spline(sigma):
    sigmas, x, q = tables()
    return CubicSpline(x, q[np.flatnonzero(sigmas == sigma)[0]], axis=1,
                       bc_type='natural')


def likelihood(y, lam, sigma):
    """Natural-spline log probabilities and two analytic derivatives.

    Counts above MAX_COUNT (1000) are truncated to MAX_COUNT, as spacexr 2.2.1
    calc_Q_all does on every call (``Y[Y > K_val] <- K_val`` with
    K_val = nrow(Q_mat) - 3 = 1000); counts <= MAX_COUNT are unchanged.
    """
    from .extension import MAX_COUNT, extended_spline
    y, lam = np.broadcast_arrays(np.asarray(y), np.asarray(lam))
    if (y.dtype.kind not in 'iuf' or not np.isfinite(y).all()
            or (y < 0).any() or (y != np.floor(y)).any()):
        raise ValueError('likelihood counts must be finite nonnegative integers')
    if lam.dtype.kind not in 'iuf' or not np.isfinite(lam).all() or (lam < 0).any():
        raise ValueError('likelihood lambda must be finite and nonnegative')
    if isinstance(sigma, (bool, np.bool_)) or not np.isscalar(sigma) or sigma not in tables()[0]:
        raise ValueError('sigma must be an official integer grid entry (sigma/100)')
    # spacexr calc_Q_all: Y[Y > K_val] <- K_val.
    y = np.minimum(y, MAX_COUNT)
    high = y > 100
    if high.any():
        result = [np.empty(y.shape) for _ in range(3)]
        if (~high).any():
            low = likelihood(y[~high], lam[~high], sigma)
            for dst, src in zip(result, low):
                dst[~high] = src
        x = tables()[1]
        for count in np.unique(y[high]):
            mask = y == count
            cs = extended_spline(int(count), int(sigma))
            v = np.clip(lam[mask], 1e-4, x[-1] - 1e-4)
            for order, dst in enumerate(result):
                dst[mask] = cs(v, order)
        return tuple(result)
    x = tables()[1]
    lam = np.clip(lam, 1e-4, x[-1] - 1e-4)
    y = y.astype(int)
    cs = spline(int(sigma))
    # Evaluate only the row for each observed count, not all 103 rows.
    j = np.clip(np.searchsorted(x, lam, side='right') - 1, 0, len(x)-2)
    d = lam - x[j]
    c = cs.c[:, j, y]
    value = ((c[0]*d + c[1])*d + c[2])*d + c[3]
    first = (3*c[0]*d + 2*c[1])*d + c[2]
    second = 6*c[0]*d + 2*c[1]
    return value, first, second


def bounded_qp(hess, grad, lower):
    """Exact minimiser of ``0.5 d'Hd + g'd`` subject to ``d >= lower`` (H SPD).

    Primal active-set method for simple bounds (Nocedal & Wright, Alg. 16.3).
    Bounds are nonpositive (``lower = -w``, ``w >= 0``), so it starts at the
    feasible ``d = 0`` with working set ``{i: lower_i == 0}``. Each iteration solves
    the equality-constrained subproblem exactly on the free set (Cholesky of
    ``H_FF``), takes the full step if it stays feasible, otherwise steps to the
    first blocking bound (ties: smallest index) and adds it to the working set.
    At a subproblem minimiser the bound multipliers ``(Hd + g)_W`` are checked;
    the most negative one below ``-QP_KKT_TOL * scale`` leaves the working set
    (ties: smallest index), else the point is optimal. The returned ``d`` is
    the exact free-set solve with active bounds set exactly to ``lower``; KKT
    conditions (stationarity on the free set, primal feasibility, dual
    feasibility) are verified with relative tolerance ``QP_KKT_TOL`` (scale =
    ``max(1, |g|_inf, |H|_inf * max(1, |lower|_inf))``) and any failure raises.
    The minimiser of a strictly convex QP is unique, so this matches spacexr's
    ``quadprog::solve.QP`` (Goldfarb-Idnani dual method) up to rounding.
    """
    hess = np.asarray(hess, dtype=float)
    grad = np.asarray(grad, dtype=float)
    lower = np.asarray(lower, dtype=float)
    n = len(grad)
    if (hess.shape != (n, n) or lower.shape != (n,) or not np.isfinite(hess).all()
            or not np.isfinite(grad).all() or not np.isfinite(lower).all() or (lower > 0).any()):
        raise ValueError('bounded_qp requires finite square H, matching g and nonpositive finite bounds')
    scale = max(1., np.abs(grad).max(initial=0.),
                np.abs(hess).sum(axis=1).max(initial=0.) * max(1., np.abs(lower).max(initial=0.)))
    tol = QP_KKT_TOL * scale

    def solve_free(active):
        d = np.where(active, lower, 0.)
        free = ~active
        if free.any():
            rhs = -(grad[free] + hess[np.ix_(free, active)] @ lower[active])
            try:
                factor = cho_factor(hess[np.ix_(free, free)], lower=True, check_finite=False)
            except np.linalg.LinAlgError as error:
                raise RuntimeError('RCTD Newton QP: Hessian block is not positive definite') from error
            d[free] = cho_solve(factor, rhs, check_finite=False)
        return d

    active = lower == 0
    d = np.zeros(n)
    for _ in range(50 * n + 100):
        target = solve_free(active)
        step = target - d
        blocking = ~active & (target < lower)
        if blocking.any():
            idx = np.flatnonzero(blocking)
            # step < 0 for every blocking index (d >= lower > target).
            ratios = (lower[idx] - d[idx]) / step[idx]
            j = idx[np.argmin(ratios)]
            alpha = min(1., max(0., ratios.min()))
            d = d + alpha * step
            d[active] = lower[active]
            d[j] = lower[j]
            active[j] = True
            continue
        d = target
        multipliers = hess @ d + grad
        leaving = active & (multipliers < -tol)
        if not leaving.any():
            break
        idx = np.flatnonzero(leaving)
        active[idx[np.argmin(multipliers[idx])]] = False
    else:
        raise RuntimeError('RCTD Newton QP: active-set iteration limit reached')
    multipliers = hess @ d + grad
    free = ~active
    if (not np.isfinite(d).all() or (d < lower - tol).any()
            or (np.abs(multipliers[free]) > tol).any() or (multipliers[active] < -tol).any()):
        raise RuntimeError('RCTD Newton QP: KKT verification failed')
    return d


def fit(s, y, numi, *, sigma=100, bulk=False, iterations=50, tolerance=.001):
    """spacexr damped Newton IRWLS, unconstrained total, nonnegative weights.

    Each Newton QP ``min 0.5 d'Hd + g'd, d >= -w`` is solved exactly by
    ``bounded_qp`` (active set with KKT verification), the same minimiser as
    spacexr's ``quadprog::solve.QP``; not ordinary least squares/NNLS. The
    Hessian PSD projection, spectral scaling, ridge and 0.3 damping follow
    spacexr IRWLS.R. Iterations stop as solveIRWLS.weights does, on the L1
    change ``norm(as.matrix(new - old))`` (R's default type "O") <= tolerance.
    Failure is explicit, never silently accepted.
    Non-bulk counts above MAX_COUNT are truncated as in spacexr
    solveIRWLS.weights; bulk counts are never truncated.
    """
    s, y = np.asarray(s, dtype=float), np.asarray(y, dtype=float)
    if (s.ndim != 2 or not all(s.shape) or y.shape != (s.shape[0],)
            or not np.isfinite(s).all() or (s < 0).any()
            or not np.isfinite(y).all() or (y < 0).any()
            or not np.isfinite(numi) or numi <= 0):
        raise ValueError('RCTD fit requires finite nonnegative matching profiles/counts and positive numi')
    if bulk and (y <= 0).any():
        raise ValueError('bulk counts must be strictly positive')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 1:
        raise ValueError('iterations must be a positive integer')
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('tolerance must be finite and positive')
    if not bulk:
        from .extension import MAX_COUNT
        # spacexr solveIRWLS.weights: if (!bulk_mode) B[B > K_val] <- K_val.
        y = np.minimum(y, MAX_COUNT)
    w = np.full(s.shape[1], 1/s.shape[1])
    for iteration in range(iterations):
        pred = np.maximum(np.abs(s @ w), max(1e-4, numi*1e-7))
        if bulk:
            residual = np.log(pred) - np.log(y)
            first = -2*residual/pred
            second = -2*(1-residual)/pred**2
        else:
            _, first, second = likelihood(y, pred, sigma)
        grad = -first @ s
        hess = -(s.T * second) @ s
        if not np.isfinite(grad).all() or not np.isfinite(hess).all():
            raise RuntimeError('RCTD Newton derivatives overflowed or became nonfinite')
        values, vectors = np.linalg.eigh(hess)
        hess = (vectors * np.maximum(values, .001)) @ vectors.T
        scale = np.linalg.norm(hess, 2)
        hess = hess/scale + 1e-7*np.eye(len(w))
        grad = grad/scale
        step = bounded_qp(hess, grad, -w)
        new = np.maximum(w + .3*step, 0)
        # spacexr: change <- norm(as.matrix(new_solution - solution)), type "O" = L1.
        change = np.abs(new-w).sum()
        w = new
        if change <= tolerance:
            return w, True, iteration+1
    return w, False, iterations
