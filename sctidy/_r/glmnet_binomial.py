"""Binomial elastic-net path driver and cross-validation (clean-room, stage 2).

Purpose
-------
``fit_glmnet_binomial`` fits a weighted logistic elastic-net regularisation
path and ``cv_glmnet_binomial`` cross-validates it with the binomial deviance.
They reproduce the documented and black-box behaviour of
``glmnet(family = "binomial")`` and
``cv.glmnet(family = "binomial", type.measure = "deviance")`` of the R package
glmnet 5.2. The per-lambda problem is solved by the existing clean-room solver
``sctidy._r.glmnet_irls`` (``irls_wls_binomial`` and ``binomial_null_deviance``),
which is called, not reimplemented.

Sources
-------
This module was written only from

* the maintainer's interface description (``DRIVER_INTERFACE.md``);
* the stage-1 driver specification ``DRIVER_SPEC.md`` (rules R0-R13) and its
  provenance record (``DRIVER_PROVENANCE_STAGE1.md``), together with the R black-box probe outputs that
  accompany it;
* the solver's clean-room documents, published in scTidy under
  ``docs/cleanroom/glmnet/`` (``SPEC.md``, ``DECISIONS.md``, ``PROVENANCE.md``);
* the maintainer decisions on the specification's open questions:

  - D7: the absolute solver tolerance is
    ``_NULLDEV_TOL_FACTOR * thresh * nulldev_normalized`` with factor 0.5;
  - D8 (replaces D5): ``max_passes`` is a path total. The k-th solver call
    receives ``max(1, max_passes - passes_used_so_far)`` passes, where the
    passes already used are summed over the earlier calls on the same path;
  - Q2: with ``intr=False`` a one-lambda difference in path length at the
    default threshold is a known difference from R;
  - Q7: negative weights and ``nlam < 1`` raise ``ValueError``.

The R package glmnet 5.2 was used only as a black box (exported functions,
returned objects, warnings and error messages). No glmnet source code was
consulted. Implementation choices beyond the specification are listed in the
stage-2 record ``DRIVER_PROVENANCE_STAGE2.md``. All of these documents are in
``docs/cleanroom/glmnet/``.
"""

from __future__ import annotations

import math
import numbers
import warnings

import numpy as np

from sctidy._r.glmnet_irls import binomial_null_deviance, irls_wls_binomial

__all__ = [
    "GlmnetConvergenceWarning",
    "fit_glmnet_binomial",
    "cv_glmnet_binomial",
]

# ---------------------------------------------------------------------------
# Fixed constants (factory defaults of glmnet 5.2, SPEC R0). They are private
# and are read at call time, so tests may monkeypatch them to replay probes
# that changed glmnet's control settings.
# ---------------------------------------------------------------------------
_FDEV = 1e-5          # minimum change in deviance ratio for the path to continue
_DEVMAX = 0.999       # maximum deviance ratio before the path stops
_EPS = 1e-6           # floor on the lambda ratio
_BIG = 9.9e35         # finite substitute for infinite limits and first lambda
_MNLAM = 5            # minimum number of lambdas before early stopping
_PMIN = 1e-9          # probability floor used by the solver
_EXMX = 250.0         # bound on the linear predictor
_MAX_IRLS = 25        # maximum IRLS iterations per lambda
_ALPHA_FLOOR = 1e-3   # alpha floor used only for lambda_max

# D7: the solver tolerance is this factor times thresh times the null deviance
# computed with weights normalised to sum to one.
_NULLDEV_TOL_FACTOR = 0.5

_MSG_PF = "All penalty factors are <= 0"
_MSG_GROUPED = ("Option grouped=FALSE enforced in cv.glmnet, "
                "since < 3 observations per fold")
_MSG_NFOLDS = "nfolds must be bigger than 3; nfolds=10 recommended"


class GlmnetConvergenceWarning(RuntimeWarning):
    """The solver did not converge at some lambda; the path was truncated."""


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------
def _as_matrix(x):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("x should be a matrix with 2 or more columns")
    try:
        x = np.array(x, dtype=np.float64, order="C", copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("x must be numeric") from exc
    if not np.all(np.isfinite(x)):
        raise ValueError("x has missing values; non-finite entries are not allowed")
    return x


def _as_response(y, n):
    y = np.asarray(y)
    if y.ndim != 1 or y.shape[0] != n:
        raise ValueError("y must be a 1-D array with one entry per row of x")
    try:
        y = np.array(y, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("y must be numeric 0/1") from exc
    if not np.all(np.isfinite(y)):
        raise ValueError("y has non-finite values")
    if not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("y must contain only 0 and 1 (more than two classes "
                         "are not supported)")
    n1 = int(np.count_nonzero(y == 1.0))
    if n1 <= 1 or n - n1 <= 1:
        raise ValueError("one binomial class has 1 or 0 observations; not allowed")
    return y


def _as_weights(w, n):
    if w is None:
        return np.ones(n, dtype=np.float64)
    w = np.asarray(w)
    if w.ndim != 1 or w.shape[0] != n:
        raise ValueError("w must be a 1-D array with one entry per row of x")
    w = np.array(w, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(w)):
        raise ValueError("w has non-finite values")
    if np.any(w < 0.0):
        raise ValueError("w has negative values; weights must be non-negative")
    if not w.sum() > 0.0:
        raise ValueError("the weights sum to zero")
    return w


def _as_vector(v, p, default, name):
    if v is None:
        return np.full(p, default, dtype=np.float64)
    a = np.asarray(v, dtype=np.float64)
    if a.ndim == 0:
        return np.full(p, float(a), dtype=np.float64)
    if a.ndim != 1 or a.shape[0] != p:
        raise ValueError(f"{name} must be a scalar or have one entry per column of x")
    a = a.copy()
    if np.any(np.isnan(a)):
        raise ValueError(f"{name} has NaN values")
    return a


def _validate_alpha(alpha):
    alpha = float(alpha)
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")
    if alpha > 1.0:
        warnings.warn("alpha >1; set to 1", UserWarning, stacklevel=3)
        alpha = 1.0
    elif alpha < 0.0:
        warnings.warn("alpha<0; set to 0", UserWarning, stacklevel=3)
        alpha = 0.0
    return alpha


def _is_integer(v):
    return isinstance(v, numbers.Integral) and not isinstance(v, bool)


# ---------------------------------------------------------------------------
# Path fit
# ---------------------------------------------------------------------------
def fit_glmnet_binomial(x, y, w=None, alpha=1.0, nlam=100, lambda_user=None,
                        flmin=None, thresh=1e-10, intr=True, isd=True,
                        max_passes=100000, cl_lower=None, cl_upper=None,
                        penalty_factor=None):
    """Fit a weighted binomial elastic-net path.

    Equivalent to ``glmnet(x, y, family = "binomial", weights = w,
    alpha = alpha, nlambda = nlam, lambda = lambda_user,
    lambda.min.ratio = flmin, intercept = intr, standardize = isd,
    lower.limits = cl_lower, upper.limits = cl_upper,
    penalty.factor = penalty_factor)``, with ``control = list(thresh =
    thresh, maxit = max_passes)``.

    Parameters
    ----------
    x : (n, p) array of finite floats, p >= 2. Not modified.
    y : (n,) array of 0/1 values.
    w : (n,) non-negative case weights, or None for unit weights.
    alpha : elastic-net mixing parameter; values outside [0, 1] are clamped
        with a ``UserWarning``.
    nlam : number of lambda values of a data-derived path (>= 1).
    lambda_user : user lambda sequence (scalar or 1-D, non-negative), or None.
    flmin : ratio of the smallest to the largest data-derived lambda; None
        means 0.01 if n < p and 1e-4 otherwise.
    thresh : convergence threshold relative to the null deviance.
    intr : fit an intercept.
    isd : standardise the columns of x before fitting.
    max_passes : total budget of coordinate-descent passes over the path.
    cl_lower, cl_upper : None, a scalar or a (p,) array of limits on the
        original scale (lower <= 0 <= upper; infinities allowed).
    penalty_factor : None, a scalar or a (p,) array; +inf excludes a column.

    Returns
    -------
    dict with ``beta`` (p, nfit), ``intercept``, ``lambda``, ``dev_ratio``,
    ``dev``, ``converged``, ``npasses`` (each (nfit,)), ``nulldev`` (float),
    ``xmean`` and ``xstd`` ((p,)).

    Warns
    -----
    GlmnetConvergenceWarning
        If the solver did not converge at some lambda. The path is then
        truncated before that lambda.
    """
    # ---- R1: validation and conversion -----------------------------------
    x = _as_matrix(x)
    n, p = x.shape
    y = _as_response(y, n)
    w = _as_weights(w, n)
    alpha = _validate_alpha(alpha)

    thresh = float(thresh)
    # thresh = 0 is allowed: the solver then runs until the pass budget is
    # spent and reports non-convergence (integration decision, 2026-12-05).
    if not (math.isfinite(thresh) and thresh >= 0.0):
        raise ValueError("thresh must be a non-negative finite number")
    if not _is_integer(max_passes) or max_passes < 1:
        raise ValueError("max_passes must be a positive integer")
    max_passes = int(max_passes)

    user_path = lambda_user is not None
    if user_path:
        lam_user = np.asarray(lambda_user, dtype=np.float64).ravel()
        if lam_user.size == 0:
            raise ValueError("lambda_user is empty")
        if not np.all(np.isfinite(lam_user)):
            raise ValueError("lambdas should be finite")
        if np.any(lam_user < 0.0):
            raise ValueError("lambdas should be non-negative")
        # R8.5: sorted decreasing, duplicates kept
        lam_user = np.sort(lam_user)[::-1].copy()
        n_lambda = lam_user.shape[0]
    else:
        if not _is_integer(nlam) or nlam < 1:
            raise ValueError("nlam must be an integer >= 1")
        n_lambda = int(nlam)
        if flmin is None:
            flmin = 0.01 if n < p else 1e-4
        flmin = float(flmin)
        if math.isnan(flmin):
            raise ValueError("lambda.min.ratio must not be NaN")
        if flmin >= 1.0:
            raise ValueError("lambda.min.ratio should be less than 1")
        flmin = max(flmin, _EPS)

    # R4.1 / R1.8 / R3.4: penalty factors
    pf = _as_vector(penalty_factor, p, 1.0, "penalty_factor")
    if np.any(pf < 0.0):
        warnings.warn("values for penalty.factor must be between 0 and Inf; "
                      "negative values set to zero", UserWarning, stacklevel=2)
        pf[pf < 0.0] = 0.0
    excluded = np.isposinf(pf)
    pf[excluded] = 1.0

    # R5.1 / R1.10 / R1.11: limits
    lo = _as_vector(cl_lower, p, -np.inf, "cl_lower")
    hi = _as_vector(cl_upper, p, np.inf, "cl_upper")
    if np.any(lo > 0.0):
        raise ValueError("Lower limits should be non-positive")
    if np.any(hi < 0.0):
        raise ValueError("Upper limits should be non-negative")
    zero_limit = bool(np.any(lo == 0.0) or np.any(hi == 0.0))   # R5.2

    # ---- R2: weights; zero-weight rows are dropped (R2.2) -----------------
    w_sum = float(w.sum())
    keep = w > 0.0
    wn = w[keep] / w_sum
    xk = x[keep]
    yk = np.ascontiguousarray(y[keep])

    # ---- R3: moments, constant columns, centring and scaling --------------
    m = wn @ xk
    s = np.sqrt(wn @ ((xk - m) ** 2))
    constant = np.all(xk == xk[0], axis=0)
    inactive = constant | excluded
    if np.all(inactive):
        raise ValueError("All used predictors have zero variance")
    xm = m.copy() if intr else np.zeros(p)
    xs = s.copy() if isd else np.ones(p)
    xs[inactive] = 1.0
    z = np.ascontiguousarray((xk - xm) / xs)

    # ---- R4.2: rescaled penalty factors ------------------------------------
    pf_sum = float(pf.sum())
    if not pf_sum > 0.0:
        raise ValueError(_MSG_PF)
    vp = pf * p / pf_sum
    if not np.any(vp > 0.0):
        raise ValueError(_MSG_PF)
    eligible = (vp > 0.0) & ~inactive
    if not user_path and not np.any(eligible):
        # R1.16 (data-derived path only; see PROVENANCE)
        raise ValueError(_MSG_PF)

    # ---- R5.3: limits on the standardised scale ----------------------------
    lo_s = np.maximum(lo, -_BIG) * xs
    hi_s = np.minimum(hi, _BIG) * xs
    lo_s[inactive] = 0.0
    hi_s[inactive] = 0.0
    lo_s = np.ascontiguousarray(lo_s)
    hi_s = np.ascontiguousarray(hi_s)
    vp = np.ascontiguousarray(vp)

    # ---- R6: null deviance and solver tolerance ----------------------------
    nd = float(binomial_null_deviance(yk, wn, bool(intr), _PMIN))
    tol = _NULLDEV_TOL_FACTOR * thresh * nd

    # ---- R7.3 / R7.4: starting point ----------------------------------------
    if intr:
        ybar = float(wn @ yk)
        q = min(max(ybar, _PMIN), 1.0 - _PMIN)
        b0_prev = math.log(q / (1.0 - q))
    else:
        b0_prev = 0.0
    beta_prev = np.zeros(p)

    betas, b0s, devs, npass_list, lams = [], [], [], [], []
    passes_used = 0
    dr_prev = 0.0
    failed_at = None
    lambda_max = None
    alf = None
    cur = None

    for k in range(n_lambda):            # k is 0-based; the k+1-th lambda
        if user_path:
            lam_k = float(lam_user[k])
        elif k == 0:
            lam_k = float(_BIG)
        else:
            cur = cur * alf               # R8.2: cumulative product
            lam_k = cur

        max_cd = max(1, max_passes - passes_used)          # D8
        beta, b0, dev, npass, conv = irls_wls_binomial(
            z, yk, wn, alpha, lam_k, vp, lo_s, hi_s, bool(intr),
            tol, int(_MAX_IRLS), int(max_cd), float(_EXMX), float(_PMIN),
            beta_prev, float(b0_prev))
        passes_used += int(npass)

        if not conv:                      # R9.1
            failed_at = (k + 1, lam_k)
            break

        betas.append(beta)
        b0s.append(float(b0))
        devs.append(float(dev))
        npass_list.append(int(npass))
        lams.append(lam_k)
        beta_prev = beta
        b0_prev = float(b0)

        if not user_path and k == 0 and n_lambda > 1:
            lambda_max = _lambda_max(z, yk, wn, beta, float(b0), alpha, vp,
                                     eligible)
            alf = flmin ** (1.0 / (n_lambda - 1))
            cur = lambda_max

        # R8.3: early stopping (data-derived path only)
        if not user_path:
            dr_k = 1.0 - devs[-1] / nd
            k1 = k + 1
            if k1 >= _MNLAM and ((not zero_limit and dr_k - dr_prev < _FDEV)
                                 or dr_k > _DEVMAX):
                break
            dr_prev = dr_k

    if failed_at is not None:
        m_idx, lam_fail = failed_at
        warnings.warn(
            f"glmnet path did not converge at lambda index {m_idx} "
            f"(lambda = {lam_fail:.6g}); solutions for larger lambdas returned",
            GlmnetConvergenceWarning, stacklevel=2)

    # ---- R11: back-transformation -------------------------------------------
    nfit = len(lams)
    lam_arr = np.array(lams, dtype=np.float64)
    if not user_path and nfit >= 3:                       # R8.4
        lam_arr[0] = math.exp(2.0 * math.log(lam_arr[1]) - math.log(lam_arr[2]))
    if nfit:
        beta_std = np.column_stack(betas)
    else:
        beta_std = np.zeros((p, 0))
    beta_orig = beta_std / xs[:, None]
    beta_orig[inactive, :] = 0.0
    if intr:
        intercept = np.array(b0s, dtype=np.float64) - xm @ beta_orig
    else:
        intercept = np.zeros(nfit)
    dev_std = np.array(devs, dtype=np.float64)

    return {
        "beta": beta_orig,
        "intercept": np.asarray(intercept, dtype=np.float64).reshape(nfit),
        "lambda": lam_arr,
        "dev_ratio": 1.0 - dev_std / nd,
        "dev": dev_std * w_sum,
        "nulldev": float(nd * w_sum),
        "xmean": xm,
        "xstd": xs,
        "converged": np.ones(nfit, dtype=bool),
        "npasses": np.array(npass_list, dtype=np.int64),
    }


def _lambda_max(z, y, wn, beta, b0, alpha, vp, eligible):
    """R10: largest lambda of the data-derived sequence."""
    eta = np.clip(b0 + z @ beta, -_EXMX, _EXMX)
    mu = 1.0 / (1.0 + np.exp(-eta))
    g = z.T @ (wn * (y - mu))
    a = max(alpha, _ALPHA_FLOOR)
    lmax = float(np.max(np.abs(g[eligible]) / (a * vp[eligible])))
    if not (math.isfinite(lmax) and lmax > 0.0):
        raise ValueError("the largest lambda of the data-derived sequence is "
                         "zero or not finite; supply lambda_user")
    return lmax


# ---------------------------------------------------------------------------
# Coefficients at arbitrary lambda (R12) and cross-validation (R13)
# ---------------------------------------------------------------------------
def _coef_at(fit, s):
    """Coefficients ``[intercept, beta]`` at lambda values ``s``.

    Linear interpolation in lambda between neighbouring path values, clamped
    to the first and last fitted lambda (R12). Returns a (p + 1, len(s))
    array.
    """
    lam = np.asarray(fit["lambda"], dtype=np.float64)
    if lam.size == 0:
        raise ValueError("the fit contains no lambda values")
    a = np.vstack([np.asarray(fit["intercept"], dtype=np.float64)[None, :],
                   np.asarray(fit["beta"], dtype=np.float64)])
    s = np.atleast_1d(np.asarray(s, dtype=np.float64))
    out = np.empty((a.shape[0], s.shape[0]))
    m = lam.shape[0]
    for i, si in enumerate(s):
        if si >= lam[0]:
            out[:, i] = a[:, 0]
        elif si <= lam[m - 1]:
            out[:, i] = a[:, m - 1]
        else:
            cnt = int(np.count_nonzero(lam > si))   # lam[cnt-1] > si >= lam[cnt]
            hi_k, lo_k = cnt - 1, cnt
            den = lam[hi_k] - lam[lo_k]
            if den == 0.0:
                out[:, i] = a[:, lo_k]
            else:
                f = (si - lam[lo_k]) / den
                out[:, i] = f * a[:, hi_k] + (1.0 - f) * a[:, lo_k]
    return out


def _binomial_deviance_matrix(y, prob, prob_min):
    """Per-observation deviance with probabilities clipped (R13.5)."""
    pc = np.clip(prob, prob_min, 1.0 - prob_min)
    yy = y[:, None]
    return -2.0 * (yy * np.log(pc) + (1.0 - yy) * np.log(1.0 - pc))


def _validate_foldid(foldid, n):
    f = np.asarray(foldid)
    if f.ndim != 1 or f.shape[0] != n:
        raise ValueError("foldid must have one entry per row of x")
    try:
        ff = f.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("foldid must contain integer fold labels") from exc
    if not np.all(np.isfinite(ff)) or not np.all(ff == np.round(ff)):
        raise ValueError("foldid must contain integer fold labels")
    fi = ff.astype(np.int64)
    k = int(fi.max())
    labels = np.unique(fi)
    if k < 3:
        raise ValueError(_MSG_NFOLDS)
    if labels.shape[0] != k or labels[0] != 1:
        raise ValueError("foldid labels must be exactly 1, 2, ..., K")
    return fi, k


def _cv_aggregate(y, w, foldid, nfolds, prob, prob_min, grouped):
    """Per-fold raw deviance, cvm and cvsd from out-of-fold probabilities.

    ``prob`` is the (n, nlam) matrix of out-of-fold predicted probabilities,
    ``foldid`` holds labels 1..nfolds. Implements R13.5 and R13.7-R13.9.
    """
    d = _binomial_deviance_matrix(y, prob, prob_min)
    nl = d.shape[1]
    cvraw = np.empty((nfolds, nl))
    wk = np.empty(nfolds)
    for k in range(nfolds):
        te = foldid == (k + 1)
        wk[k] = w[te].sum()
        if not wk[k] > 0.0:
            raise ValueError(f"fold {k + 1} has zero total weight")
        cvraw[k] = (w[te] @ d[te]) / wk[k]
    if grouped:
        sw = wk.sum()
        cvm = (wk @ cvraw) / sw
        cvsd = np.sqrt((wk @ (cvraw - cvm) ** 2) / sw / (nfolds - 1))
    else:
        sw = w.sum()
        n = y.shape[0]
        cvm = (w @ d) / sw
        cvsd = np.sqrt((w @ (d - cvm) ** 2) / sw / (n - 1))
    return cvraw, cvm, cvsd


def _cv_select(cvm, cvsd):
    """0-based indices of lambda.min and lambda.1se (R13.10, R13.11).

    Ties go to the first index, i.e. the largest lambda.
    """
    imin = int(np.flatnonzero(cvm <= cvm.min())[0])
    i1se = int(np.flatnonzero(cvm <= cvm[imin] + cvsd[imin])[0])
    return imin, i1se


def cv_glmnet_binomial(x, y, w=None, foldid=None, nfolds=10, seed=1,
                       prob_min=1e-5, **kwargs):
    """Cross-validate a binomial elastic-net path with the deviance.

    Equivalent to ``cv.glmnet(x, y, family = "binomial",
    type.measure = "deviance", weights = w, foldid = foldid, ...)``.

    Parameters
    ----------
    x, y, w : as for :func:`fit_glmnet_binomial`.
    foldid : (n,) 1-based fold labels 1..K (K >= 3), or None to draw balanced
        random folds from ``numpy.random.default_rng(seed)``; these cannot
        reproduce R's random stream.
    nfolds : number of folds when ``foldid`` is None (3 <= nfolds <= n).
    seed : seed of the NumPy generator used when ``foldid`` is None.
    prob_min : out-of-fold probabilities are clipped to
        ``[prob_min, 1 - prob_min]`` before the deviance is computed
        (1e-5 reproduces cv.glmnet; see SPEC R13.5).
    **kwargs : passed to :func:`fit_glmnet_binomial` for the full-data fit and
        for every fold fit.

    Returns
    -------
    dict with ``lambda``, ``cvm``, ``cvsd``, ``cvraw`` (K, nlam), ``nzero``,
    ``lambda_min``, ``lambda_1se``, ``coef_lambda_min``, ``coef_lambda_1se``
    (intercept first) and ``glmnet_fit`` (the full-data fit).
    """
    x = _as_matrix(x)
    n = x.shape[0]
    y = _as_response(y, n)
    w = _as_weights(w, n)
    prob_min = float(prob_min)
    if not (0.0 <= prob_min < 0.5):
        raise ValueError("prob_min must be in [0, 0.5)")

    # R13.1: folds
    if foldid is not None:
        fid, k_folds = _validate_foldid(foldid, n)
    else:
        if not _is_integer(nfolds):
            raise ValueError("nfolds must be an integer")
        k_folds = int(nfolds)
        if k_folds < 3:
            raise ValueError(_MSG_NFOLDS)
        if k_folds > n:
            raise ValueError("nfolds must not exceed the number of rows")
        rng = np.random.default_rng(seed)
        fid = rng.permutation(np.resize(np.arange(1, k_folds + 1), n)).astype(np.int64)

    # R13.7: every fold must carry positive weight (checked before fitting)
    for k in range(1, k_folds + 1):
        if not w[fid == k].sum() > 0.0:
            raise ValueError(f"fold {k} has zero total weight")

    # R13.6: grouped or not
    grouped = (n / k_folds) >= 3
    if not grouped:
        warnings.warn(_MSG_GROUPED, UserWarning, stacklevel=2)

    # R13.2: full-data fit and master lambda
    full = fit_glmnet_binomial(x, y, w, **kwargs)
    master = full["lambda"]
    if master.size == 0:
        raise ValueError("the full-data fit returned no lambda values")

    # R13.3 / R13.4: fold fits and out-of-fold probabilities
    prob = np.empty((n, master.shape[0]))
    for k in range(1, k_folds + 1):
        tr = fid != k
        te = ~tr
        fk = fit_glmnet_binomial(x[tr], y[tr], w[tr], **kwargs)
        if fk["lambda"].size == 0:
            raise ValueError(f"the fit without fold {k} returned no lambda values")
        c = _coef_at(fk, master)
        eta = c[0][None, :] + x[te] @ c[1:]
        with np.errstate(over="ignore"):
            prob[te] = 1.0 / (1.0 + np.exp(-eta))

    cvraw, cvm, cvsd = _cv_aggregate(y, w, fid, k_folds, prob, prob_min, grouped)
    imin, i1se = _cv_select(cvm, cvsd)

    beta = full["beta"]
    icpt = full["intercept"]
    return {
        "lambda": master.copy(),
        "cvm": cvm,
        "cvsd": cvsd,
        "cvraw": cvraw,
        "nzero": np.count_nonzero(beta, axis=0).astype(np.int64),
        "lambda_min": float(master[imin]),
        "lambda_1se": float(master[i1se]),
        "coef_lambda_min": np.concatenate([[icpt[imin]], beta[:, imin]]),
        "coef_lambda_1se": np.concatenate([[icpt[i1se]], beta[:, i1se]]),
        "glmnet_fit": full,
    }
