"""
Glmnet-compatible binomial elastic net solver (gap 9).
Replaces scipy / sklearn with direct IRLS-WLS coordinate descent.

Implements:
- Weighted standardization (mean, SD)
- Geometric lambda path with fix.lam
- Lambda path driver with warm starts and glmnet's early stopping
- CV and lambda selection

The null/training deviance and the per-lambda IRLS + coordinate-descent solver
are the clean-room ``sctidy._glmnet_irls`` (Friedman, Hastie & Tibshirani 2010
and the glmnet help pages; glmnet used only as a black-box oracle; see
docs/cleanroom/glmnet/).  No strong-rule screening is applied: every
coordinate is cycled (with active-set cycling inside the solver).
"""

import warnings

import numpy as np
import numba as nb

from sctidy._glmnet_irls import binomial_null_deviance, irls_wls_binomial

# Absolute IRLS/CD tolerance = _NULLDEV_TOL_FACTOR * thresh * null deviance
# (normalized weights).  0.5 reproduces glmnet 4.1.10's coordinate-descent pass
# counts in black-box comparisons (clean-room decision D7, docs/cleanroom/glmnet/);
# the glmnet 5.2 (R 4.6.2) oracle fixtures, npasses included, are identical.
_NULLDEV_TOL_FACTOR = 0.5


class GlmnetConvergenceWarning(RuntimeWarning):
    """IRLS did not converge within mxit for at least one lambda."""


# ==============================================================================
# Constants and parameter class
# ==============================================================================

@nb.experimental.jitclass([
    ('fdev', nb.f8),
    ('eps', nb.f8),
    ('big', nb.f8),
    ('mnlam', nb.i4),
    ('devmax', nb.f8),
    ('pmin', nb.f8),
    ('itrace', nb.i4),
    ('mxit', nb.i4),
    ('prec', nb.f8),
    ('mxitnr', nb.i4),
    ('epsnr', nb.f8),
    ('exmx', nb.f8),
])
class GlmnetControl:
    """Matches glmnet::glmnet.control()."""
    def __init__(self):
        self.fdev = 1e-5       # fractional deviance increase stopping rule
        self.eps = 1e-6        # λ path convergence
        self.big = 9.9e35
        self.mnlam = 5         # minimum number of λ values
        self.devmax = 0.999    # max fraction of deviance
        self.pmin = 1e-9       # min/max probability
        self.itrace = 0        # tracing
        self.mxit = 100        # max IRLS iterations
        self.prec = 1e-10
        self.mxitnr = 25       # max NR iterations (unused here)
        self.epsnr = 1e-6      # NR tolerance (unused)
        self.exmx = 250        # max exp argument


# ==============================================================================
# Standardization
# ==============================================================================

@nb.njit
def standardize_binomial(x, w, isd, intr):
    """
    Standardize x by weighted mean and SD.

    x: (n, p) dense array (modified in place)
    w: (n,) weights (already normalized to sum 1)
    isd: bool, standardize SD?
    intr: bool, include intercept?

    Returns: (xm, xs) means and SDs
    """
    n, p = x.shape
    xm = np.zeros(p)
    xs = np.ones(p)

    # Weighted mean
    if intr:
        for j in range(p):
            xm[j] = 0.0
            for i in range(n):
                xm[j] += w[i] * x[i, j]
            for i in range(n):
                x[i, j] -= xm[j]

    # Weighted SD
    if isd:
        for j in range(p):
            vc = 0.0
            for i in range(n):
                vc += w[i] * x[i, j] ** 2
            xs[j] = np.sqrt(vc)
            if xs[j] > 0:
                for i in range(n):
                    x[i, j] /= xs[j]

    return xm, xs


# ==============================================================================
# Lambda path
# ==============================================================================

@nb.njit
def compute_lambda_path(alpha, grad_abs_max, nlam, flmin, lambda_user=None):
    """
    Compute λ path (geometric).

    Returns λ in decreasing order.
    """
    lam = np.zeros(nlam)

    if lambda_user is not None and len(lambda_user) == nlam:
        # User-supplied λ
        lam[:] = lambda_user
        return np.sort(lam)[::-1]

    # Compute λmax
    lam_max = grad_abs_max / max(alpha, 1e-3)

    if flmin >= 1.0:
        # No scaling, all λ = λmax
        lam[:] = lam_max
    else:
        # Geometric path from λmax to λmax·ratio^(nlam-1)
        ratio = max(flmin ** (1.0 / (nlam - 1)), np.finfo(np.float64).eps)
        for k in range(nlam):
            lam[k] = lam_max * (ratio ** k)

    return lam


# ==============================================================================
# Main solver
# ==============================================================================

def fit_glmnet_binomial(
        x, y, w=None, alpha=1.0, nlam=100, lambda_user=None,
        flmin=None, thresh=1e-10, intr=True, isd=True,
        max_passes=100000, cl_lower=None, cl_upper=None, penalty_factor=None):
    """
    Fit binomial elastic net for a grid of λ.

    Parameters
    ----------
    x : (n, p) array
    y : (n,) binary response
    w : (n,) case weights (default: uniform)
    alpha : float, elastic net parameter (1=lasso, 0=ridge)
    nlam : int, number of λ values
    lambda_user : (nlam,) array or None, user-supplied λ
    flmin : float or None, λmin/λmax ratio; None follows glmnet
        (0.01 when n < p, otherwise 1e-4)
    thresh : float, glmnet-style relative convergence threshold.  The solver
        stops when max(xv_j·Δβ_j², Σv·Δa0²) falls below
        0.5 * thresh * (null deviance on the normalized weight scale), for the
        inner coordinate-descent passes and the outer IRLS loop.  The factor
        0.5 reproduces glmnet 4.1.10's pass counts on black-box fixtures
        (docs/cleanroom/glmnet/; unchanged in glmnet 5.2).  The default 1e-10 is tighter than glmnet's
        1e-7, so solutions lie closer to the penalized optimum than glmnet's.
    intr : bool, include intercept
    isd : bool, standardize SD
    max_passes : int, max CD iterations
    cl_lower, cl_upper : penalty bounds
    penalty_factor : (p,) penalty scaling

    Returns
    -------
    beta : (p, nlam) coefficients
    intercept : (nlam,) intercepts
    lambda : (nlam,) λ values
    dev_ratio : (nlam,) deviance ratios
    dev : (nlam,) deviances
    nulldev : float, null deviance
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, p = x.shape

    if flmin is None:
        flmin = 0.01 if n < p else 1e-4

    if w is None:
        w = np.ones(n)
    else:
        w = np.asarray(w, dtype=np.float64)
    # R reports deviance on the raw weight scale; solve on the normalized scale.
    w_sum = float(w.sum())
    w = w / w_sum

    if penalty_factor is None:
        penalty_factor = np.ones(p)
    else:
        penalty_factor = np.asarray(penalty_factor, dtype=np.float64)

    if cl_lower is None:
        cl_lower = -np.inf * np.ones(p)
    else:
        cl_lower = np.asarray(cl_lower, dtype=np.float64)

    if cl_upper is None:
        cl_upper = np.inf * np.ones(p)
    else:
        cl_upper = np.asarray(cl_upper, dtype=np.float64)

    # Standardize
    x_std = x.copy()
    xm, xs = standardize_binomial(x_std, w, isd, intr)

    # Null deviance
    nulldev = binomial_null_deviance(y, w, intr, 1e-9)

    # Lambda path
    q_null = float(np.dot(w, y)) if intr else 0.5
    grad_abs_max = 0.0
    for j in range(p):
        if penalty_factor[j] <= 0:
            continue
        gj = 0.0
        for i in range(n):
            gj += w[i] * (y[i] - q_null) * x_std[i, j]
        grad_abs_max = max(grad_abs_max, abs(gj) / penalty_factor[j])

    lam_path = compute_lambda_path(alpha, grad_abs_max, nlam, flmin, lambda_user)

    # Fit along path
    beta_all = np.zeros((p, nlam))
    intercept_all = np.zeros(nlam)
    dev_all = np.zeros(nlam)
    dev_ratio_all = np.zeros(nlam)

    ctrl = GlmnetControl()
    thresh_scaled = _NULLDEV_TOL_FACTOR * thresh * nulldev if nulldev > 0 else thresh
    max_cd = max(1, max_passes // nlam)

    # Warm start along the path from the intercept-only model.
    beta_warm = np.zeros(p)
    if intr:
        ybar = min(max(ctrl.pmin, q_null), 1.0 - ctrl.pmin)
        int_warm = float(np.log(ybar / (1.0 - ybar)))
    else:
        int_warm = 0.0
    converged_all = np.zeros(nlam, dtype=bool)
    n_pass_all = np.zeros(nlam, dtype=np.int64)

    n_fit = nlam
    for k in range(nlam):
        lam_k = lam_path[k]
        # glmnet fits the first data-derived lambda with lambda=big, giving the
        # exact null model (only unpenalized terms enter) instead of a
        # rounding-level coefficient at lambda_max.
        lam_fit = ctrl.big if (lambda_user is None and k == 0 and flmin < 1.0) else lam_k
        beta_k, int_k, dev_k, n_pass_k, conv_k = irls_wls_binomial(
            x_std, y, w, alpha, lam_fit, penalty_factor,
            cl_lower, cl_upper, intr, thresh_scaled,
            ctrl.mxit, max_cd, ctrl.exmx, ctrl.pmin,
            beta_warm, int_warm
        )
        beta_warm = beta_k.copy()
        int_warm = int_k
        converged_all[k] = conv_k
        n_pass_all[k] = n_pass_k

        beta_all[:, k] = beta_k
        intercept_all[k] = int_k
        dev_all[k] = dev_k
        if nulldev > 0:
            dev_ratio_all[k] = (nulldev - dev_k) / nulldev

        # Unscale coefficients
        for j in range(p):
            if xs[j] > 0:
                beta_all[j, k] /= xs[j]

        if intr:
            intercept_all[k] -= np.dot(xm, beta_all[:, k])

        # glmnet early stopping (only for a data-derived lambda path):
        # stop once at least mnlam lambdas are fit and the deviance-ratio
        # gain falls below fdev, or the ratio exceeds devmax.
        if lambda_user is None and (k + 1) >= ctrl.mnlam and k > 0:
            if (dev_ratio_all[k] > ctrl.devmax
                    or dev_ratio_all[k] - dev_ratio_all[k - 1] < ctrl.fdev):
                n_fit = k + 1
                break

    if not converged_all[:n_fit].all():
        bad = np.where(~converged_all[:n_fit])[0]
        warnings.warn(
            f'glmnet binomial IRLS did not converge within mxit={ctrl.mxit} '
            f'for {len(bad)} lambda value(s) (first index {int(bad[0])}); '
            'results at those lambdas are not converged', GlmnetConvergenceWarning,
            stacklevel=2)

    return {
        'beta': beta_all[:, :n_fit],
        'intercept': intercept_all[:n_fit],
        'lambda': lam_path[:n_fit],
        'dev_ratio': dev_ratio_all[:n_fit],
        'dev': dev_all[:n_fit] * w_sum,
        'nulldev': nulldev * w_sum,
        'xmean': xm,
        'xstd': xs,
        'converged': converged_all[:n_fit],
        'npasses': n_pass_all[:n_fit],
    }


def cv_glmnet_binomial(x, y, w=None, foldid=None, nfolds=10, seed=1,
                       prob_min=1e-5, **kwargs):
    '''cv.glmnet(family='binomial', type.measure='deviance') on a fixed lambda path.

    foldid: 1-based fold labels; if None, random folds from numpy (seed), which
    cannot reproduce R's RNG stream. kwargs go to fit_glmnet_binomial.
    cvraw holds the weighted per-fold deviance (folds in sorted label order x lambda).
    '''
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = x.shape[0]
    w = np.ones(n) if w is None else np.asarray(w, dtype=np.float64)
    if foldid is None:
        foldid = np.random.default_rng(seed).permutation(np.arange(n) % nfolds) + 1
    foldid = np.asarray(foldid, dtype=int)
    folds = np.unique(foldid)

    full = fit_glmnet_binomial(x, y, w=w, **kwargs)
    lam = full['lambda']
    nl = len(lam)
    fold_kwargs = {k: v for k, v in kwargs.items()
                   if k not in ('nlam', 'flmin', 'lambda_user')}

    raw = np.full((len(folds), nl), np.nan)
    fold_w = np.zeros(len(folds))
    for a, f in enumerate(folds):
        te = foldid == f
        tr = ~te
        fit = fit_glmnet_binomial(x[tr], y[tr], w=w[tr], nlam=nl,
                                  lambda_user=lam, **fold_kwargs)
        eta = fit['intercept'][None, :] + x[te] @ fit['beta']
        prob = np.clip(1.0 / (1.0 + np.exp(-eta)), prob_min, 1.0 - prob_min)
        yt = y[te][:, None]
        dev = -2.0 * (yt * np.log(prob) + (1.0 - yt) * np.log(1.0 - prob))
        fold_w[a] = w[te].sum()
        raw[a] = (w[te][:, None] * dev).sum(0) / fold_w[a]

    cvm = (fold_w[:, None] * raw).sum(0) / fold_w.sum()
    cvsd = np.sqrt((fold_w[:, None] * (raw - cvm) ** 2).sum(0)
                   / fold_w.sum() / (len(folds) - 1))

    lam_min = lam[cvm <= np.nanmin(cvm)].max()
    i_min = int(np.where(lam == lam_min)[0][0])
    lam_1se = lam[cvm <= cvm[i_min] + cvsd[i_min]].max()
    i_1se = int(np.where(lam == lam_1se)[0][0])

    def coef_at(i):
        return np.concatenate([[full['intercept'][i]], full['beta'][:, i]])

    return {
        'lambda': lam,
        'cvm': cvm,
        'cvsd': cvsd,
        'cvraw': raw,
        'nzero': (full['beta'] != 0).sum(0),
        'lambda_min': float(lam_min),
        'lambda_1se': float(lam_1se),
        'coef_lambda_min': coef_at(i_min),
        'coef_lambda_1se': coef_at(i_1se),
        'glmnet_fit': full,
    }
