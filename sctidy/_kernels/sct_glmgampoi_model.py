"""Public numeric-design fit plus the shared fixed-alpha intercept kernel.

``fit_glmgampoi`` is the explicit public export, implemented in the separate
_design kernel; its docstring and docs/SPATIAL_SCT.md define that contract.
``_fit_fixed_alpha_intercept`` is the scalar NB mean stage used by the SCT
glmGamPoi_offset / v2 pipeline (``sctidy._kernels.sct_glmgampoi_pipeline``).

Counts are genes x cells. Offsets are explicit natural log exposures, not
estimated slopes/covariates. Internally the offset is centered by its arithmetic
mean; the reported intercept is on the ORIGINAL offset scale:
log(mu) = intercept + offset. Our scalar mean root is the exact NB score.
Alpha is variance excess (var=mu+alpha*mu**2); theta=1/alpha, Poisson alpha=0.

The former private fixed-depth experiment (``_fit_depth_offset_model`` with the
Decimal exact-objective dispersion solver) was deleted on 2026-11-29. The SCT
pipeline's fixed-Mu dispersion is the exact glmGamPoi 1.26.0
``overdispersion_mle`` port (R 4.6.2 ``nlminb``/PORT) in
``sctidy._kernels.glmgampoi_overdisp``.
"""
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logsumexp

__all__ = ['fit_glmgampoi']


def fit_glmgampoi(counts, design, *, offset=0., size_factors=False,
                  overdispersion=True, overdispersion_shrinkage=True,
                  do_cox_reid_adjustment=True, gene_ids=None, cell_ids=None,
                  mean_max_iter=200, dispersion_max_iter=200):
    """Native glmGamPoi numeric-design fit (validated against 1.26.0); one named dict.

    Counts are genes x cells; design is cells x coefficients, including any
    desired intercept/free log-depth column. No formula expansion or implicit
    depth correction. Offset and log(explicit size_factors) add to X beta.
    Defaults deliberately disable implicit size-factor estimation. DataFrame
    counts preserve axes, and indexed design must match cell order exactly.
    Sparse input is never mutated or globally densified; returned means are
    dense. Alpha is raw NB dispersion, alpha_for_mean is its optional trend;
    QL posterior is separate in shrinkage and is NEVER NB alpha/theta.
    Check usable and per-gene diagnostics; failures retain NaN final parameters.
    All-zero genes have zero means/alpha but unidentified (NaN) coefficients.
    No R, IO, subsampling, ridge, hidden fallback or upstream status parity.
    """
    from sctidy._kernels.sct_glmgampoi_design import _fit_glmgampoi
    return _fit_glmgampoi(
        counts, design, offset=offset, size_factors=size_factors,
        overdispersion=overdispersion, overdispersion_shrinkage=overdispersion_shrinkage,
        do_cox_reid_adjustment=do_cox_reid_adjustment, gene_ids=gene_ids,
        cell_ids=cell_ids, mean_max_iter=mean_max_iter,
        dispersion_max_iter=dispersion_max_iter)


def _budget(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def _vector(y, offset):
    y, offset = np.asarray(y), np.asarray(offset)
    if (y.ndim != 1 or y.size == 0 or offset.shape != y.shape
            or y.dtype.kind not in 'iuf' or offset.dtype.kind not in 'iuf'
            or not np.isfinite(y).all() or not np.isfinite(offset).all()
            or np.any(y < 0) or np.any(y != np.floor(y))):
        raise ValueError('Require finite nonnegative integer counts and matched finite log offsets')
    return y, offset.astype(float, copy=True)


def _fit_fixed_alpha_intercept(y, offset, alpha, *, max_iter=100):
    """Solve sum((y-mu)/(1+alpha*mu))=0, no CR term in mean stage.

    max_iter bounds Brent iterations; bracketing is analytic, not iterative.
    All-zero counts have boundary beta=-inf and mu=0, not interior convergence.
    Unrepresentable positive means fail explicitly, never floor or clip them.
    """
    y, off = _vector(y, offset)
    max_iter = _budget(max_iter, 'max_iter')
    if isinstance(alpha, (bool, np.bool_)) or not np.isscalar(alpha) or not np.isfinite(alpha) or alpha < 0:
        raise ValueError('alpha must be a finite nonnegative scalar')
    base = dict(intercept=math.nan, mu=np.full(y.size, np.nan), alpha=float(alpha),
                status='not_attempted', converged=False, boundary=None,
                iterations=0, function_calls=0, max_iter=max_iter, score=math.nan)
    if not np.any(y):
        return dict(base, intercept=-math.inf, mu=np.zeros(y.size), score=0.,
                    status='all_zero_boundary', boundary='intercept_minus_infinity')
    # fsum and centering reduce order dependence; never mutate caller arrays.
    center = math.fsum(float(v)/len(off) for v in off)
    with np.errstate(over='ignore', invalid='ignore'):
        o = off-center
    if not np.isfinite(o).all():
        return dict(base, status='numerical_range_failure')
    try:
        total = math.fsum(float(v) for v in y)
    except OverflowError:
        return dict(base, status='numerical_range_failure')
    if not math.isfinite(total):
        return dict(base, status='numerical_range_failure')
    calls = 0
    def score(beta):
        nonlocal calls
        calls += 1
        eta = beta+o
        if alpha == 0:
            return total-math.fsum(float(v) for v in np.exp(eta))
        # Equivalent NB score; stable even for exploratory large eta.
        q = expit(-math.log(alpha)-eta)
        return math.fsum(float(v) for v in (y*q-expit(math.log(alpha)+eta)/alpha))
    # Poisson has an analytic solution. For NB, the lower bound ensures
    # max(mu)<=total/(n+alpha*total), hence score>=0 even with zero cells.
    # At the upper bound every mu>=total, hence every score summand<=0.
    poisson_beta = math.log(total)-float(logsumexp(o))
    logden = float(np.logaddexp(math.log(len(y)), math.log(alpha)+math.log(total))) if alpha else math.log(len(y))
    lo = math.log(total)-logden-float(np.max(o))
    hi = math.log(total)-float(np.min(o))
    iterations = 0
    try:
        if alpha == 0:
            beta = poisson_beta
        else:
            sl, sh = score(lo), score(hi)
            if sl == 0:
                beta = lo
            elif sh == 0:
                beta = hi
            else:
                beta, result = brentq(score, lo, hi, xtol=1e-12, rtol=1e-14,
                                       maxiter=max_iter, full_output=True, disp=False)
                iterations = result.iterations
                if not result.converged:
                    return dict(base, status='iteration_limit', iterations=iterations, function_calls=calls)
        with np.errstate(over='ignore', under='ignore'):
            mu = np.exp(beta+o)
        intercept = beta-center
        if not np.isfinite(mu).all() or np.any(mu <= 0) or not math.isfinite(intercept):
            return dict(base, status='numerical_range_failure', iterations=iterations, function_calls=calls)
        s = score(beta)
        ok = abs(s) <= 1e-9*max(1., total)
        return dict(base, intercept=intercept, mu=mu, score=s, iterations=iterations,
                    function_calls=calls, converged=ok,
                    status='converged' if ok else 'score_not_converged')
    except (ValueError, OverflowError, FloatingPointError):
        return dict(base, status='numerical_range_failure', iterations=iterations, function_calls=calls)
