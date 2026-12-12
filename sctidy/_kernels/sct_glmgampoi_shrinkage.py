"""Private bounded glmGamPoi shrinkage (1.18.0 source, validated against 1.26.0);
NOT SCT regularization.

Independently implemented mathematical specification: local rank-weighted
median raw NB alpha trend; QL variance ratio; constant scaled-F likelihood
prior; QL posterior. No dependency source is copied. No runtime R, IO, mutation,
public integration, theta shrinkage or SCT v2 claim. Natural cubic QL trends
use the pinned likelihood, not generic smoothing. No stochastic subsampling.
Ties use exchangeable rank-mass neighborhoods, not upstream input-order ties.

Arrays are gene-position aligned; pandas Series must have identical unique
indices. Missing observations retain their positions and explicit masks.
Only scalar residual df is supported (the fixed-offset intercept use case).
The likelihood prior is NOT limma squeezeVar/moment matching/winsorization.
"""
import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln, digamma, expit


def _vectors(*items):
    indexed = [v for v in items if isinstance(v, pd.Series)]
    if indexed:
        if len(indexed) != len(items):
            raise ValueError('Do not mix indexed Series and positional vectors')
        if not indexed[0].index.is_unique or any(not v.index.equals(indexed[0].index) for v in indexed):
            raise ValueError('Gene indices must be identical and unique; no implicit alignment')
    arrays = [np.asarray(v) for v in items]
    if any(v.ndim != 1 or v.dtype.kind not in 'iuf' for v in arrays):
        raise ValueError('Require one-dimensional numeric vectors')
    if any(v.size != arrays[0].size for v in arrays):
        raise ValueError('Vector lengths must match')
    arrays = [v.astype(float, copy=True) for v in arrays]
    if any(np.isinf(v).any() for v in arrays):
        raise ValueError('Infinite inputs are not missing evidence; use NaN with diagnostics')
    return arrays


def _df_scalar(df):
    if (isinstance(df, (bool, np.bool_)) or not np.isscalar(df)
            or not np.isfinite(df) or df <= 0):
        raise ValueError('df must be a positive finite scalar')
    return float(df)


def _posterior_ql(s2, df, scale, df0):
    """Exact posterior; df0=0 and infinity are explicit limiting operations."""
    s2, scale = _vectors(s2, scale)
    df = _df_scalar(df)
    if (np.any(s2[np.isfinite(s2)] <= 0) or np.any(scale[np.isfinite(scale)] <= 0)
            or not np.isscalar(df0) or np.isnan(df0) or df0 < 0):
        raise ValueError('Positive variances and nonnegative prior df required')
    valid = np.isfinite(s2) & np.isfinite(scale)
    out = np.full(s2.size, np.nan)
    weight = 1. if np.isinf(df0) else df0 / (df0 + df)
    # Scale terms separately to avoid overflow in df0*scale.
    out[valid] = weight * scale[valid] + (1 - weight) * s2[valid]
    return out


def _loc_median_fit(x, y, *, fraction=0.1, npoints=None, weighted=True,
                    ignore_zeros=False):
    """Deterministic sample_fraction=1 rank-neighborhood median.

    Unique support matches the pinned rank kernel. Within each tied block,
    distribute rank mass equally over its observations, then average kernel
    mass across all possible focal ranks in that block. Take ONE median of
    this exchangeable empirical measure (not an average of medians). This is
    a deterministic scientific-equivalent tie policy, not exact upstream
    input-order-dependent behavior. No abundance or response is perturbed.
    """
    x, y = _vectors(x, y)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Local median requires complete finite vectors')
    if not np.isfinite(fraction) or fraction <= 0 or fraction > 1:
        raise ValueError('fraction must be in (0, 1]')
    n = x.size
    if n == 0:
        return np.empty(0)
    if npoints is None:
        npoints = max(1, int(np.rint(n * fraction)))
    if (isinstance(npoints, (bool, np.bool_)) or not isinstance(npoints, (int, np.integer))
            or not 1 <= npoints <= n):
        raise ValueError('npoints must be an integer between one and len(x)')
    half = npoints // 2
    order = np.lexsort((y, x))
    xs, ys = x[order], y[order]
    groups, starts, counts = np.unique(xs, return_index=True, return_counts=True)
    if half and len(groups) == 1:
        raise ValueError('degenerate_abundance_support')

    def median(values, weights, interpolate=False):
        if ignore_zeros:
            keep = values != 0
            values, weights = values[keep], weights[keep]
        if not values.size:
            return np.nan
        if not weighted:
            return float(np.median(values))
        ix = np.argsort(values, kind='stable')
        v, w = values[ix], weights[ix]
        total = math.fsum(w)
        cw = np.cumsum(w)
        k = min(int(np.searchsorted(cw, total / 2)), len(v) - 1)
        if interpolate:
            # matrixStats default weighted median interpolates between
            # centers of adjacent ordered probability masses.
            centers = (cw - w / 2) / total
            return float(np.interp(.5, centers, v))
        # The default noninterpolating tie rule is a weighted average of
        # adjacent values at an exact half mass, not an arbitrary side.
        if cw[k] == total / 2 and k + 1 < len(v):
            return float((v[k] + v[k + 1]) / 2)
        return float(v[k])

    if n - half - 1 < half:
        w = np.exp(-.5 * np.linspace(-3, 3, n)**2)
        for start, count in zip(starts, counts):
            w[start:start+count] = math.fsum(w[start:start+count]) / count
        return np.full(n, median(ys, w, interpolate=True))
    kernel = np.exp(-.5 * np.linspace(-3, 3, 2 * half + 1)**2)
    out = np.empty(n)
    if half and len(groups) != n:
        for start, count in zip(starts, counts):
            mass = np.zeros(n)
            for focal in range(start, start+count):
                center = min(max(focal, half), n-half-1)
                mass[center-half:center+half+1] += kernel / count
            for other, size in zip(starts, counts):
                mass[other:other+size] = math.fsum(mass[other:other+size]) / size
            keep = mass > 0
            out[start:start+count] = median(ys[keep], mass[keep])
        result = np.empty(n)
        result[order] = out
        return result
    for i in range(half, n - half):
        out[i] = median(ys[i-half:i+half+1], kernel)
    out[:half] = out[half]
    out[n-half:] = out[n-half-1]
    result = np.empty(n)
    result[order] = out
    return result


def _prior_objective(par, log_s2, df):
    """Negative scaled-F log likelihood and exact log-parameter gradient."""
    a = df / 2
    log_scale, log_df0 = par
    if not np.isfinite(par).all() or abs(log_df0) > 18 or abs(log_scale) > 700:
        return np.inf, np.zeros(2)
    b = math.exp(log_df0) / 2
    z = math.log(a) - math.log(b) + log_s2 - log_scale
    log1pz = np.logaddexp(0, z)
    q = expit(z)
    log_density = (a * (math.log(a) - math.log(b)) + (a-1) * log_s2
                   - a * log_scale - betaln(a, b) - (a+b) * log1pz)
    d_scale = -a + (a+b) * q
    d_df0 = -a - b * (digamma(b) - digamma(a+b)) - b * log1pz + (a+b) * q
    return (-math.fsum(log_density),
            -np.array([math.fsum(d_scale), math.fsum(d_df0)]))


def _fit_constant_prior(s2, df):
    """Constant scaled-F MLE only; unresolved df boundaries remain NA.

    Numerical search has a declared log(df0) range (-18,18). Reaching that
    range is NOT a finite prior estimate or certified infinite-df optimum.
    The profile is flat along df0 -> Inf (its second derivative vanishes at
    the limit), so the optimizer's stopping point on that ridge is decided by
    last-bit rounding; the one-sided score test, not the stop position,
    chooses between the exact chi-square limit and an unresolved boundary.
    No finite pseudo-prior or silent fallback is returned.
    """
    s2, = _vectors(s2)
    df = _df_scalar(df)
    if np.any(s2[np.isfinite(s2)] <= 0):
        raise ValueError('Finite s2 must be positive')
    valid = np.isfinite(s2)
    out = dict(variance0=np.full(s2.size, np.nan), df0=np.nan,
               var_post=np.full(s2.size, np.nan), used=valid.copy(),
               status='all_missing', trend_status='constant_only', converged=False,
               objective=np.nan, gradient=np.full(2, np.nan), iterations=0,
               log_df0_search_range=(-18., 18.))
    if not valid.any():
        return out
    if np.all(s2[valid] == 1):
        out.update(variance0=np.where(valid, 1., np.nan), df0=np.inf,
                   var_post=s2.copy(), status='poisson_boundary', converged=True)
        return out
    if valid.sum() < 2:
        return dict(out, status='insufficient_genes')
    logs = np.sort(np.log(s2[valid]))
    if np.ptp(logs) == 0:
        scale = float(s2[valid][0])
        out['variance0'][valid] = scale
        return dict(out, df0=np.inf, var_post=np.where(valid, scale, np.nan),
                    status='prior_df_infinite_boundary', converged=True)
    # Canonical reductions and analytic gradients avoid finite-difference
    # cancellation and gene-permutation dependent optimizer trajectories.
    fits = [minimize(_prior_objective, [float(np.mean(logs)), d0], args=(logs, df),
                     jac=True, method='BFGS', options={'maxiter': 1000, 'gtol': 1e-8})
            for d0 in (0., 2., -2.)]
    fit = min(fits, key=lambda r: r.fun)
    value, gradient = _prior_objective(fit.x, logs, df)
    out.update(objective=float(value), gradient=gradient, iterations=int(fit.nit))
    # The scaled-F family has a well-defined chi-square limit at df0=Inf.
    # Its likelihood is flat in log(df0) there, so a stop just below or above
    # the search cut-off carries no information; the one-sided score decides.
    # As b = df0/2 -> Inf, a finite-df alternative improves on the limit iff
    # a*sum((s2/scale)^2) > n*(a+1), with a = df/2 and the scale fixed at the
    # scaled chi-square MLE (the ARITHMETIC mean of s2, not a log-scale mean:
    # the log mean is the MLE of an unrelated log-normal, and its score is
    # always positive even when the limit is exactly correct).
    a = df / 2.
    scale_inf = float(np.mean(s2[valid]))
    boundary_score = np.nan
    if np.isfinite(scale_inf) and scale_inf > 0:
        ratio = np.exp(logs - math.log(scale_inf))
        boundary_score = a * math.fsum(ratio**2) - len(logs) * (a + 1)
    interior = (abs(fit.x[1]) <= 17.5 and np.isfinite(value)
                and np.max(np.abs(gradient)) <= 1e-6 * len(logs))
    if (not interior and fit.x[1] > 0 and np.isfinite(boundary_score)
            and boundary_score <= 0):
        out['variance0'][valid] = scale_inf
        out.update(df0=np.inf, var_post=np.where(valid, scale_inf, np.nan),
                   boundary_score=float(boundary_score),
                   status='prior_df_infinite_boundary', converged=True)
        return out
    if abs(fit.x[1]) > 17.5:
        return dict(out, status='prior_df_boundary_unresolved',
                    boundary_score=float(boundary_score))
    if not interior:
        return dict(out, status='prior_fit_failure',
                    boundary_score=float(boundary_score))
    scale, d0 = np.exp(fit.x)
    out['variance0'][valid] = scale
    out.update(df0=float(d0), status='converged', converged=True)
    out['var_post'] = _posterior_ql(s2, df, out['variance0'], float(d0))
    return out


def _natural_design(log_covariate):
    """Four-dimensional natural cubic space, including intercept.

    Knots are one/three and two/three of the log range, boundaries the range
    endpoints, exactly as ns(..., df=4, knots=..., intercept=TRUE). The
    truncated-power coordinates differ from R's QR B-spline coordinates;
    their column spaces and fitted likelihoods are identical. Scaling the
    coordinate to [0,1] is an invertible change of basis, not data jitter.
    """
    x = np.asarray(log_covariate, dtype=float)
    lo, hi = float(np.min(x)), float(np.max(x))
    if not hi > lo:
        raise ValueError('degenerate_abundance_support')
    t = (x-lo)/(hi-lo)
    def d(k):
        return (np.maximum(t-k, 0)**3 - np.maximum(t-1, 0)**3)/(1-k)
    design = np.column_stack((np.ones(len(x)), t, d(1/3)-d(0), d(2/3)-d(0)))
    return design, dict(boundary=np.array([lo, hi]),
                        knots=lo+np.array([1/3, 2/3])*(hi-lo))


def _spline_objective(par, logs, design, df):
    eta = design @ par[:4]
    if not np.isfinite(par).all() or abs(par[4]) > 18 or np.max(np.abs(eta)) > 700:
        return np.inf, np.zeros(5)
    a, b = df/2, math.exp(par[4])/2
    z = math.log(a/b)+logs-eta
    lz, q = np.logaddexp(0, z), expit(z)
    density = a*math.log(a/b)+(a-1)*logs-a*eta-betaln(a,b)-(a+b)*lz
    g = -a+(a+b)*q
    h = -a-b*(digamma(b)-digamma(a+b))-b*lz+(a+b)*q
    return -math.fsum(density), -np.r_[design.T @ g, math.fsum(h)]


def _fit_variance_prior(s2, df, covariate=None, abundance_trend=None):
    """Pinned intercept MLE followed, when explicitly true, by spline MLE.

    Scalar df stays the residual df: no subtraction of four spline columns.
    Nonpositive/tiny covariates retain the INITIAL constant scale but use the
    FINAL shared df0, as upstream. Missing positive covariates are unsupported
    rather than silently recycled. Degenerate designs do not fall back.
    """
    if abundance_trend is not None and not isinstance(abundance_trend, (bool, np.bool_)):
        raise ValueError('abundance_trend must be boolean or None')
    if covariate is None:
        s2, = _vectors(s2)
        if abundance_trend:
            raise ValueError('abundance_trend requires covariate')
        cov = None
    else:
        s2, cov = _vectors(s2, covariate)
        if np.any(cov[np.isfinite(cov)] < 0):
            raise ValueError('covariate must be nonnegative')
    df = _df_scalar(df)
    out = _fit_constant_prior(s2, df)
    if not abundance_trend or out['status'] in ('all_missing', 'poisson_boundary'):
        return out
    valid = np.isfinite(s2)
    positive = valid & np.isfinite(cov) & (cov > 1e-8)
    out['spline_used'] = positive.copy()
    if valid.sum() < 10 or positive.sum() < 10:
        return dict(out, trend_status='insufficient_support')
    def fail(status):
        return dict(out, variance0=np.full(len(s2), np.nan),
                    var_post=np.full(len(s2), np.nan), df0=np.nan,
                    converged=False, status=status, trend_status=status)
    if np.any(valid & ~np.isfinite(cov)):
        return fail('missing_covariate')
    # Canonical row ordering makes optimization invariant to gene permutation.
    inds = np.flatnonzero(positive)
    inds = inds[np.lexsort((s2[inds], cov[inds]))]
    design, meta = _natural_design(np.log(cov[inds])) if np.ptp(cov[inds]) else (None, None)
    if design is None or np.linalg.matrix_rank(design) != 4:
        return fail('degenerate_spline_support')
    logs = np.log(s2[inds])
    initial = np.linalg.lstsq(design, logs, rcond=None)[0]
    fit = minimize(_spline_objective, np.r_[initial, 0.], args=(logs, design, df),
                   jac=True, method='BFGS', options={'maxiter':5000, 'gtol':1e-8})
    value, gradient = _spline_objective(fit.x, logs, design, df)
    out.update(spline=meta, objective=float(value), gradient=gradient,
               iterations=int(fit.nit), trend_status='natural_cubic_mle')
    interior_ok = (abs(fit.x[4]) <= 12 and np.isfinite(value)
                   and np.max(np.abs(gradient)) <= 1e-6*len(logs))
    if not interior_ok and (abs(fit.x[4]) > 12 or fit.x[4] > 0):
        # BFGS drifts along the flat df0 -> inf direction and its stopping
        # point is sensitive to last-bit rounding (CPU/SIMD), so a stop just
        # below the cut-off must not decide the outcome; the score test does.
        if fit.x[4] > 0:
            # Scaled chi-square limit: fit log scale with the SAME spline
            # space, not moments or a constant-trend fallback.
            def limit(beta):
                eta = design @ beta
                r = np.exp(np.clip(logs-eta, -700, 700))
                return df/2*math.fsum(eta+r), df/2*(design.T @ (1-r))
            lim = minimize(limit, initial, jac=True, method='BFGS',
                           options={'gtol':1e-8, 'maxiter':5000})
            _, grad = limit(lim.x)
            ratio = np.exp(logs-design @ lim.x)
            score = df/2*math.fsum(ratio**2)-len(logs)*(df/2+1)
            if np.max(np.abs(grad)) <= 1e-6*len(logs) and score <= 0:
                scale = out['variance0'].copy()
                scale[inds] = np.exp(design @ lim.x)
                if np.isfinite(scale[valid]).all():
                    return dict(out, variance0=scale, df0=np.inf,
                                var_post=_posterior_ql(s2, df, scale, np.inf),
                                converged=True, status='prior_df_infinite_boundary')
        if abs(fit.x[4]) > 12:
            return fail('spline_prior_df_boundary_unresolved')
    if not np.isfinite(value) or np.max(np.abs(gradient)) > 1e-6*len(logs):
        return fail('spline_prior_fit_failure')
    scale = out['variance0'].copy()
    scale[inds] = np.exp(design @ fit.x[:4])
    # The initial constant MLE is required only for the excluded tiny means.
    if not np.isfinite(scale[valid]).all():
        return fail('constant_scale_unresolved')
    d0 = float(np.exp(fit.x[4]))
    out.update(variance0=scale, df0=d0, var_post=_posterior_ql(s2, df, scale, d0),
               converged=True, status='converged')
    return out


def _overdispersion_shrinkage(disp_est, gene_means, df, *, disp_trend=True,
                              ql_disp_trend=None):
    """Private scalar-df shrinkage; explicitly request the secondary QL trend.

    None/False QL trend selects the upstream standalone constant prior.
    To consume the accepted raw model explicitly supply alpha, rowMeans(mu)
    and df=n_cells-1; preserve its failure/unidentifiable diagnostics separately.
    This is standalone postfit shrinkage, NOT the integrated glm_gp refit loop.
    """
    alpha, means = _vectors(disp_est, gene_means)
    df = _df_scalar(df)
    if np.any(alpha[np.isfinite(alpha)] < 0) or np.any(means[np.isfinite(means)] < 0):
        raise ValueError('Raw alpha and gene means must be nonnegative')
    valid = np.isfinite(alpha) & np.isfinite(means)
    trend = np.full(alpha.size, np.nan)
    gene_status = np.where(valid, 'usable', 'missing_raw_or_mean').astype(object)
    if disp_trend is False:
        if np.isfinite(alpha).any():
            # Pinned mean(disp_est, na.rm=TRUE), including genes lacking mean.
            trend[valid] = math.fsum(alpha[np.isfinite(alpha)] / np.isfinite(alpha).sum())
        trend_status = 'global_mean'
    elif disp_trend is True or disp_trend is None:
        trend_status = 'local_median'
        if valid.any():
            tied = len(np.unique(means[valid])) < valid.sum()
            if np.unique(means[valid]).size == 1 and max(1, round(valid.sum()*.1))//2:
                gene_status[valid] = 'degenerate_abundance_support'
                trend_status = 'degenerate_abundance_support'
            else:
                trend[valid] = _loc_median_fit(means[valid], alpha[valid])
                if tied:
                    trend_status = 'exchangeable_tied_rank_mass'
    else:
        supplied = np.asarray(disp_trend)
        if supplied.ndim == 0:
            if supplied.dtype.kind not in 'iuf' or not np.isfinite(supplied) or supplied < 0:
                raise ValueError('Supplied alpha trend must be finite nonnegative')
            trend[valid] = float(supplied)
        else:
            # Validate index before converting Series to positional arrays.
            _, supplied = _vectors(disp_est, disp_trend)
            if np.any(supplied[np.isfinite(supplied)] < 0):
                raise ValueError('Supplied alpha trend must be nonnegative')
            trend[valid] = supplied[valid]
        trend_status = 'supplied'
    ql = np.full(alpha.size, np.nan)
    good = valid & np.isfinite(trend)
    # log1p(mean*alpha) without overflowing a representable final ratio.
    with np.errstate(divide='ignore', over='ignore', under='ignore', invalid='ignore'):
        lm = np.log(means[good])
        log_ratio = (np.logaddexp(0, lm + np.log(alpha[good]))
                     - np.logaddexp(0, lm + np.log(trend[good])))
        ql[good] = np.exp(log_ratio)
    failed_range = good & (~np.isfinite(ql) | (ql <= 0))
    ql[failed_range] = np.nan
    gene_status[failed_range] = 'ql_numerical_range_failure'
    gene_status[valid & ~np.isfinite(trend) & (gene_status == 'usable')] = 'missing_trend'
    prior = _fit_variance_prior(ql, df, covariate=means, abundance_trend=ql_disp_trend)
    return dict(dispersion_trend=trend, ql_disp_estimate=ql,
                ql_disp_trend=prior['variance0'], ql_disp_shrunken=prior['var_post'],
                ql_df0=prior['df0'], status=prior['status'], trend_status=trend_status,
                gene_status=gene_status, prior=prior,
                index=disp_est.index.copy() if isinstance(disp_est, pd.Series) else None)
