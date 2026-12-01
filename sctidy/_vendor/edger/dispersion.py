"""Dispersion estimation of edgeR 5.0.0: estimateDisp (DGEList/design path).

Ports of ``R/estimateDisp.R`` (estimateDisp.DGEList, estimateDisp.default with
a design, WLEB), ``R/adjustedProfileLik.R`` (with ``start=``), ``R/residDF.R``
(.comboGroups, .residDF), ``R/maximizeInterpolant.R``, ``R/locfitByCol.R``,
``R/movingAverageByCol.R``, limma 4.0.0 ``chooseLowessSpan`` and the C
routines ``fit_apl`` (R_exports.c: fit_glm_mat with starting coefficients +
compute_adj_profile_ll), ``max_interpolant``/``find_max`` (interpolator.c),
``spline`` (spline.f, Forsythe-Malcolm-Moler cubic spline) and the degree-0
path of ``locfit_by_col_mat`` (locfit_lite.c, with R's ``rsort_with_index``).

Supported: ``trend_method`` 'locfit' (default), 'movingave' and 'none';
observation weights fixed at 1; offsets from library sizes and normalisation
factors. Not ported: the classic (design-free) mode, 'loess' and
'locfit.mixed' trends (degree > 0 local fits), ``legacy.span``.
"""
import math

import numpy as np
from numba import njit

from ..limma.squeeze_var import squeeze_var
from . import _kernels as K
from .glm import GLM_MAXIT, GLM_TOL, ave_log_cpm, check_design, expand, fit_glm_mat, log_lib_size

TREND_METHODS = ('locfit', 'movingave', 'none')


# ---------------------------------------------------------------------------
# R helpers
def choose_lowess_span(n, small_n=50, min_span=0.3, power=1 / 3):
    """limma chooseLowessSpan: pmin(min.span + (1 - min.span) * (small.n / n)^power, 1)."""
    return min(min_span + (1 - min_span) * math.pow(small_n / n, power), 1.0)


def _r_seq(start, stop, length_out):
    """seq(from, to, length.out=) of R (seq.default)."""
    if length_out == 1:
        return np.array([float(start)])
    if length_out == 2:
        return np.array([float(start), float(stop)])
    n1 = length_out - 1
    if start == stop:
        return np.full(length_out, float(start))
    by = (stop - start) / n1
    return np.concatenate(([float(start)], start + np.arange(1, n1, dtype=np.float64) * by,
                           [float(stop)]))


def _pow2(values):
    """0.1 * 2^values with C pow per element (R ``^``)."""
    return np.array([0.1 * math.pow(2.0, float(v)) for v in np.ravel(values)])


def _col_sums(x):
    """R colSums: sequential long double accumulation per column."""
    if x.shape[0] == 0:
        return np.zeros(x.shape[1])
    return np.cumsum(x, axis=0, dtype=np.longdouble)[-1].astype(np.float64)


def _col_means(x):
    """R colMeans: long double sum divided by the number of rows."""
    total = np.cumsum(x, axis=0, dtype=np.longdouble)[-1]
    return (total / np.longdouble(x.shape[0])).astype(np.float64)


def combo_groups(truths):
    """.comboGroups: rows of ``truths`` (genes, libraries) grouped by identical
    TRUE/FALSE pattern. Returns a list of 0-based row index arrays."""
    truths = np.asarray(truths, dtype=bool)
    if truths.shape[0] == 0:
        return []
    _, inverse = np.unique(truths, axis=0, return_inverse=True)
    inverse = np.ravel(inverse)
    return [np.flatnonzero(inverse == g) for g in range(inverse.max() + 1)]


def _qr_rank(x):
    """qr(x)$rank (LINPACK dqrdc2, tol 1e-7)."""
    if x.shape[0] == 0:
        return 0
    k, _, _ = K.dqrdc2(np.array(x, dtype=np.float64, order='C', copy=True), 1e-7)
    return int(k)


def resid_df(zero, design):
    """.residDF: residual df after removing libraries with zero fitted values
    and zero counts (``zero``, genes x libraries)."""
    zero = np.asarray(zero, dtype=bool)
    design = np.asarray(design, dtype=np.float64)
    nlib = zero.shape[1]
    ncoef = design.shape[1]
    nzero = zero.sum(axis=1)
    df = np.full(zero.shape[0], float(nlib - ncoef))
    df[nzero == nlib] = 0.0
    somezero = (nzero > 0) & (nzero < nlib)
    if np.any(somezero):
        rows = np.flatnonzero(somezero)
        zero2 = zero[rows]
        df2 = (nlib - nzero[rows]).astype(np.float64)
        for group in combo_groups(zero2):
            zeroi = zero2[group[0]]
            df2[group] = df2[group] - _qr_rank(design[~zeroi])
        df[rows] = np.maximum(df2, 0.0)
    return df


# ---------------------------------------------------------------------------
# interpolator.c / spline.f
@njit(cache=False)
def _fmm_spline(n, x, y, b, c, d):
    """spline.f (Forsythe, Malcolm and Moler), 0-based."""
    nm1 = n - 1
    if n < 2:
        return
    if n < 3:
        b[0] = (y[1] - y[0]) / (x[1] - x[0])
        c[0] = 0.0
        d[0] = 0.0
        b[1] = b[0]
        c[1] = 0.0
        d[1] = 0.0
        return
    d[0] = x[1] - x[0]
    c[1] = (y[1] - y[0]) / d[0]
    for i in range(1, nm1):
        d[i] = x[i + 1] - x[i]
        b[i] = 2.0 * (d[i - 1] + d[i])
        c[i + 1] = (y[i + 1] - y[i]) / d[i]
        c[i] = c[i + 1] - c[i]
    b[0] = -d[0]
    b[n - 1] = -d[n - 2]
    c[0] = 0.0
    c[n - 1] = 0.0
    if n != 3:
        c[0] = c[2] / (x[3] - x[1]) - c[1] / (x[2] - x[0])
        c[n - 1] = c[n - 2] / (x[n - 1] - x[n - 3]) - c[n - 3] / (x[n - 2] - x[n - 4])
        c[0] = c[0] * d[0] * d[0] / (x[3] - x[0])
        c[n - 1] = -(c[n - 1] * d[n - 2] * d[n - 2] / (x[n - 1] - x[n - 4]))
    for i in range(1, n):
        t = d[i - 1] / b[i - 1]
        b[i] = b[i] - t * d[i - 1]
        c[i] = c[i] - t * c[i - 1]
    c[n - 1] = c[n - 1] / b[n - 1]
    for ib in range(1, n):
        i = n - 1 - ib
        c[i] = (c[i] - d[i] * c[i + 1]) / b[i]
    b[n - 1] = (y[n - 1] - y[nm1 - 1]) / d[nm1 - 1] + d[nm1 - 1] * (c[nm1 - 1] + 2.0 * c[n - 1])
    for i in range(nm1):
        b[i] = (y[i + 1] - y[i]) / d[i] - d[i] * (c[i + 1] + 2.0 * c[i])
        d[i] = (c[i + 1] - c[i]) / d[i]
        c[i] = 3.0 * c[i]
    c[n - 1] = 3.0 * c[n - 1]
    d[n - 1] = d[n - 2]


@njit(cache=False)
def _find_max(npts, x, y, b, c, d):
    """find_max (interpolator.c)."""
    maxed = -1.0
    maxed_at = -1
    for i in range(npts):
        if maxed_at < 0 or y[i] > maxed:
            maxed = y[i]
            maxed_at = i
    x_max = x[maxed_at]
    _fmm_spline(npts, x, y, b, c, d)
    if maxed_at > 0:
        ld = d[maxed_at - 1]
        lc = c[maxed_at - 1]
        lb = b[maxed_at - 1]
        delta = lc * lc - 3 * ld * lb
        if not delta < 0:
            numerator = -lc - math.sqrt(delta)
            chosen_sol = numerator / (3 * ld) if ld != 0 else -1.0
            if chosen_sol > 0 and chosen_sol < x[maxed_at] - x[maxed_at - 1]:
                temp = ((ld * chosen_sol + lc) * chosen_sol + lb) * chosen_sol + y[maxed_at - 1]
                if temp > maxed:
                    maxed = temp
                    x_max = chosen_sol + x[maxed_at - 1]
    if maxed_at < npts - 1:
        rd = d[maxed_at]
        rc = c[maxed_at]
        rb = b[maxed_at]
        delta = rc * rc - 3 * rd * rb
        if not delta < 0:
            numerator = -rc - math.sqrt(delta)
            chosen_sol = numerator / (3 * rd) if rd != 0 else -1.0
            if chosen_sol > 0 and chosen_sol < x[maxed_at + 1] - x[maxed_at]:
                temp = ((rd * chosen_sol + rc) * chosen_sol + rb) * chosen_sol + y[maxed_at]
                if temp > maxed:
                    maxed = temp
                    x_max = chosen_sol + x[maxed_at]
    return x_max


@njit(cache=False)
def _max_interpolant(spts, ll):
    ntag, npts = ll.shape
    out = np.empty(ntag)
    lptr = np.empty(npts)
    b = np.zeros(npts)
    c = np.zeros(npts)
    d = np.zeros(npts)
    for tag in range(ntag):
        for i in range(npts):
            lptr[i] = ll[tag, i]
        out[tag] = _find_max(npts, spts, lptr, b, c, d)
    return out


def maximize_interpolant(x, y):
    """maximizeInterpolant: abscissa of the maximum of the FMM cubic spline
    through each row of ``y`` (rows, len(x))."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    y = np.ascontiguousarray(np.atleast_2d(y), dtype=np.float64)
    if x.shape[0] != y.shape[1]:
        raise ValueError('number of columns must equal number of spline points')
    if np.any(np.diff(x) <= 0):
        raise ValueError('spline points must be unique and sorted')
    return _max_interpolant(x, y)


# ---------------------------------------------------------------------------
# locfit_lite.c (degree 0)
@njit(cache=False)
def _rsort_with_index(x, indx):
    """R rsort_with_index (shell sort, increments h = 3h + 1)."""
    n = x.shape[0]
    h = 1
    while h <= n // 9:
        h = 3 * h + 1
    while h > 0:
        for i in range(h, n):
            v = x[i]
            iv = indx[i]
            j = i
            while j >= h and x[j - h] > v:
                x[j] = x[j - h]
                indx[j] = indx[j - h]
                j -= h
            x[j] = v
            indx[j] = iv
        h //= 3


@njit(cache=False)
def _tricube(d, h):
    if h == 0:
        return 1.0 if d == 0 else 0.0
    u = d / h
    if u >= 1:
        return 0.0
    u = 1 - u * u * u
    return u * u * u


@njit(cache=False)
def _bandwidth(xs, n, k, t):
    """bandwidth (locfit_lite.c). Returns (h, lo, len)."""
    h = 0.0
    if k >= n:
        h = max(t - xs[0], xs[n - 1] - t) * (k / n)
        lft = 0
        rgt = n - 1
    else:
        a = 0
        b = n
        while a < b:
            j = (a + b) // 2
            if xs[j] < t:
                a = j + 1
            else:
                b = j
        lft = a - 1
        rgt = a
        j = 0
        while j < k:
            if lft >= 0 and (rgt >= n or t - xs[lft] <= xs[rgt] - t):
                h = t - xs[lft]
                lft -= 1
            else:
                h = xs[rgt] - t
                rgt += 1
            j += 1
        lft += 1
        rgt -= 1
        while lft > 0 and _tricube(t - xs[lft - 1], h) > 0:
            lft -= 1
        while rgt < n - 1 and _tricube(xs[rgt + 1] - t, h) > 0:
            rgt += 1
    while lft <= rgt and _tricube(abs(xs[lft] - t), h) == 0:
        lft += 1
    while rgt >= lft and _tricube(abs(xs[rgt] - t), h) == 0:
        rgt -= 1
    return h, lft, rgt - lft + 1


@njit(cache=False)
def _local_kernel0(xs, ws, lo, m, t, h, ker, koff):
    """local_kernel with deg = 0 (p = 1): dsyev of a 1 x 1 matrix returns the
    matrix itself with eigenvector 1. Returns 1, or 0 for an empty window."""
    s0 = 0.0
    z = 0.0
    wv = np.empty(m)
    for i in range(m):
        wv[i] = _tricube(abs(xs[lo + i] - t), h) * ws[lo + i]
        s0 += wv[i]
        z += wv[i] * 1.0 * 1.0
    if s0 == 0:
        return 0
    dd = 1 / math.sqrt(z) if z > 0 else 0.0
    ev = dd * z * dd
    tol = 1e-8 * ev
    total = 0.0
    if ev > tol:
        total += 1.0 * 1.0 / ev
    mm = dd * dd * total
    c = 1.0
    c -= mm * z
    c /= s0
    for i in range(m):
        ker[koff + i] = wv[i] * (c + mm * 1.0)
    return 1


@njit(cache=False)
def _smooth_setup0(x, w, alpha):
    """smooth_setup with deg = 0. Returns (status, ord, xs, vx, pa, pb, lo,
    len, koff, ker, leaf, nv, nleaf, nfill); status 0 OK, 1 too many
    vertices, 2 empty end window."""
    n = x.shape[0]
    a0 = 1.0 if alpha > 1 else 1 / alpha
    nvm = int((5 * a0 / 0.8 + 1) * 2)
    k = math.floor(n * alpha + 1e-12)
    order = np.arange(n)
    xs = x.copy()
    _rsort_with_index(xs, order)
    ws = np.empty(n)
    for i in range(n):
        ws[i] = w[order[i]]
    vx = np.zeros(nvm)
    vh = np.zeros(nvm)
    pa = np.full(nvm, -1)
    pb = np.full(nvm, -1)
    lo = np.zeros(nvm, dtype=np.int64)
    ln = np.zeros(nvm, dtype=np.int64)
    koff = np.zeros(nvm, dtype=np.int64)
    leaf = np.zeros(2 * nvm, dtype=np.int64)
    stack = np.zeros(2 * nvm, dtype=np.int64)
    pseudo = np.zeros(nvm, dtype=np.bool_)
    status = 0
    for v in range(2):
        vx[v] = xs[0] if v == 0 else xs[n - 1]
        hv, lv, lenv = _bandwidth(xs, n, k, vx[v])
        vh[v] = hv
        lo[v] = lv
        ln[v] = lenv
    nv = 2
    nleaf = 0
    a = 0
    b = 1
    top = 0
    while True:
        le = vx[b] - vx[a]
        hmin = min(vh[a], vh[b])
        if hmin <= 0:
            hmin = max(vh[a], vh[b])
        score = le / hmin if hmin > 0 else 2 * le / (vx[1] - vx[0])
        if score > 0.8:
            if nv == nvm:
                status = 1
                break
            v = nv
            nv += 1
            vx[v] = (vx[a] + vx[b]) / 2
            pa[v] = a
            pb[v] = b
            pseudo[v] = le < 0.8 * min(vh[a], vh[b])
            if pseudo[v]:
                vh[v] = (vh[a] + vh[b]) / 2
                ln[v] = 0
            else:
                hv, lv, lenv = _bandwidth(xs, n, k, vx[v])
                vh[v] = hv
                lo[v] = lv
                ln[v] = lenv
            stack[top] = v
            top += 1
            stack[top] = b
            top += 1
            b = v
            continue
        leaf[2 * nleaf] = a
        leaf[2 * nleaf + 1] = b
        nleaf += 1
        if top == 0:
            break
        top -= 1
        b = stack[top]
        top -= 1
        a = stack[top]
    nfill = 0
    nker = 0
    for v in range(nv):
        koff[v] = nker
        nker += ln[v]
    ker = np.zeros(max(nker, 1))
    if status == 0:
        for v in range(nv):
            if pseudo[v]:
                continue
            fit = 0
            if ln[v] > 0:
                fit = _local_kernel0(xs, ws, lo[v], ln[v], vx[v], vh[v], ker, koff[v])
            if fit == 0 and v < 2:
                status = 2
                break
            elif fit == 0:
                ln[v] = 0
                nfill += 1
    return status, order, xs, vx, pa, pb, lo, ln, koff, ker, leaf, nv, nleaf, nfill


@njit(cache=False)
def _smooth_columns0(y, order, xs, vx, pa, pb, lo, ln, koff, ker, leaf, nv, nleaf):
    """smooth_column (deg = 0) for every column of ``y`` (n, ncol)."""
    n, ncol = y.shape
    out = np.empty((n, ncol))
    ys = np.empty(n)
    f = np.empty(nv)
    for col in range(ncol):
        for i in range(n):
            ys[i] = y[order[i], col]
        for v in range(nv):
            m = ln[v]
            if m > 0:
                total = 0.0
                for i in range(m):
                    total += ker[koff[v] + i] * ys[lo[v] + i]
                f[v] = total
            else:
                f[v] = (f[pa[v]] + f[pb[v]]) / 2
        j = 0
        for i in range(n):
            while j < nleaf - 1 and xs[i] >= vx[leaf[2 * j + 1]]:
                j += 1
            a = leaf[2 * j]
            b = leaf[2 * j + 1]
            d = vx[b] - vx[a]
            if d == 0:
                total = f[a]
            else:
                u = (xs[i] - vx[a]) / d
                total = (1 - u) * f[a] + u * f[b]
            out[order[i], col] = total
    return out


def locfit_by_col(y, x, *, span=0.5, degree=0):
    """locfitByCol with weights 1: each column of ``y`` smoothed against ``x``
    with locfit_lite (tricube kernel, k = floor(n * span) nearest neighbours,
    adaptive vertex tree). Only ``degree=0`` is ported."""
    y = np.ascontiguousarray(y, dtype=np.float64)
    ntags = y.shape[0]
    if degree != 0:
        raise NotImplementedError('only degree=0 of locfitByCol is ported')
    if span * ntags < 2 or ntags <= 1 or y.shape[1] == 0:
        return y
    x = np.ascontiguousarray(x, dtype=np.float64)
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(x))):
        raise ValueError('x, y and weights must be finite')
    setup = _smooth_setup0(x, np.ones(ntags), float(span))
    status, nfill = setup[0], setup[-1]
    if status == 1:
        raise RuntimeError('locfitByCol: too many vertices in the adaptive tree')
    if status == 2:
        raise RuntimeError('locfitByCol: a local window has no positive weights')
    if nfill > 0:
        import warnings
        warnings.warn(f'locfitByCol: {nfill} local fits had no points with positive weight and '
                      'were interpolated')
    return _smooth_columns0(y, *setup[1:-1])


def moving_average_by_col(x, width=5, full_length=True):
    """movingAverageByCol: moving average of each column (R cumsum in long double)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    width = int(width)
    if width <= 1:
        return x
    n, m = x.shape
    if width > n:
        import warnings
        width = n
        warnings.warn('reducing moving average width to nrow(x)')
    if full_length:
        half1 = math.ceil(width / 2)
        half2 = width // 2
        x = np.vstack([np.zeros((half1, m)), x, np.zeros((half2, m))])
    else:
        if width == n:
            return _col_means(x)[None, :]
        x = np.vstack([np.zeros((1, m)), x])
    n2 = x.shape[0]
    cs = np.cumsum(x, axis=0, dtype=np.longdouble).astype(np.float64)
    x = cs[width:n2] - cs[:n2 - width]
    n3 = x.shape[0]
    w = np.full(n3, float(width))
    if full_length:
        if half1 > 1:
            w[:half1 - 1] = width - np.arange(half1 - 1, 0, -1)
        w[n3 - half2:] = width - np.arange(1, half2 + 1)
    return x / w[:, None]


# ---------------------------------------------------------------------------
def adjusted_profile_lik(dispersion, y, design, offset, weights=1.0, *, adjust=True, start=None):
    """adjustedProfileLik(get.coef=TRUE): fit_glm_mat (maxit 250, tol 1e-6,
    optional starting coefficients) then compute_adj_profile_ll. Returns
    (apl, coefficients)."""
    y = np.ascontiguousarray(y, dtype=np.float64)
    design = check_design(design, y.shape[1])
    disp = expand(dispersion, y.shape, byrow_vector=False)
    off = expand(offset, y.shape, byrow_vector=True)
    w = expand(weights, y.shape, byrow_vector=True)
    fit = fit_glm_mat(y, off, disp, w, design, GLM_MAXIT, GLM_TOL, coef_start=start)
    apl = K.adj_profile_ll_rows(y, fit['fitted_values'], disp, w, design, bool(adjust))
    return apl, fit['coefficients']


def _trend(loglik, covariate, trend_method, span):
    """WLEB shared log-likelihood m0 (trend part)."""
    ntags = loglik.shape[0]
    if trend_method == 'locfit':
        return locfit_by_col(loglik, covariate, span=span, degree=0)
    if trend_method == 'movingave':
        o = np.argsort(covariate, kind='stable')
        oo = np.argsort(o, kind='stable')
        return moving_average_by_col(loglik[o], width=math.floor(span * ntags))[oo]
    return np.broadcast_to(_col_means(loglik)[None, :], loglik.shape).copy()


def estimate_disp(counts, design, *, lib_size=None, norm_factors=None, prior_df=None,
                  trend_method='locfit', tagwise=True, span=None, min_row_sum=5, grid_length=21,
                  grid_range=(-10, 10), robust=False, winsor_tail_p=(0.05, 0.1)):
    """estimateDisp.DGEList with a design matrix (edgeR 5.0.0).

    ``counts`` is (genes, libraries); offsets are log(lib_size * norm_factors)
    (getOffset). Returns a dict with common_dispersion, trended_dispersion
    (None for trend 'none'), tagwise_dispersion (if ``tagwise``), span,
    prior_df, prior_n, trend_method and ave_log_cpm (aveLogCPM.DGEList at the
    common dispersion, as stored by estimateDisp.DGEList).
    """
    y = np.ascontiguousarray(counts, dtype=np.float64)
    if y.ndim != 2 or not np.all(np.isfinite(y)) or np.any(y < 0):
        raise ValueError('counts must be a finite nonnegative matrix')
    ntags, nlibs = y.shape
    if ntags == 0:
        raise ValueError('counts has no rows')
    if trend_method not in TREND_METHODS:
        raise ValueError(f'trend_method must be one of {TREND_METHODS} '
                         "('loess' and 'locfit.mixed' are not ported)")
    design = check_design(design, nlibs)
    if design.shape[1] >= nlibs:
        raise ValueError('No residual df: the design has as many coefficients as libraries')
    if lib_size is None:
        lib_size = y.sum(axis=0)
    lib_size = np.asarray(lib_size, dtype=np.float64)
    if norm_factors is not None:
        lib_size = lib_size * np.asarray(norm_factors, dtype=np.float64)
    offset = expand(log_lib_size(lib_size), y.shape, byrow_vector=True)
    weights = np.ones(y.shape)

    sel = _row_sums(y) >= min_row_sum
    sely = np.ascontiguousarray(y[sel])
    seloffset = np.ascontiguousarray(offset[sel])
    selweights = np.ascontiguousarray(weights[sel])
    nsel = sely.shape[0]
    if nsel == 0:
        # R stops with an uninformative error inside .comboGroups here
        raise ValueError(f'no gene has a total count >= min_row_sum ({min_row_sum})')

    spline_pts = _r_seq(grid_range[0], grid_range[1], grid_length)
    spline_disp = _pow2(spline_pts)
    l0 = np.zeros((nsel, grid_length))

    glmfit = fit_glm_mat(sely, seloffset, np.full(sely.shape, 0.05), selweights, design,
                         GLM_MAXIT, GLM_TOL)
    zerofit = (sely < 1e-4) & (glmfit['fitted_values'] < 1e-4)
    for subg in combo_groups(zerofit):
        cur_nzero = ~zerofit[subg[0]]
        if not np.any(cur_nzero):
            continue
        if np.all(cur_nzero):
            redesign = design
        else:
            redesign = design[cur_nzero]
            qr = np.array(redesign, dtype=np.float64, order='C', copy=True)
            rank, _, pivot = K.dqrdc2(qr, 1e-7)
            redesign = np.ascontiguousarray(redesign[:, pivot[:rank]])
            if redesign.shape[0] == redesign.shape[1]:
                continue
        cury = np.ascontiguousarray(sely[np.ix_(subg, cur_nzero)])
        curo = np.ascontiguousarray(seloffset[np.ix_(subg, cur_nzero)])
        curw = np.ascontiguousarray(selweights[np.ix_(subg, cur_nzero)])
        last_beta = None
        for i in range(grid_length):
            apl, last_beta = adjusted_profile_lik(spline_disp[i], cury, redesign, curo, curw,
                                                  start=last_beta)
            l0[subg, i] = apl

    overall = maximize_interpolant(spline_pts, _col_sums(l0)[None, :])[0]
    common = 0.1 * math.pow(2.0, overall)

    if span is None:
        span = choose_lowess_span(nsel)
    if trend_method != 'none':
        avelogcpm = ave_log_cpm(y, lib_size, prior_count=2.0, dispersion=common)
        covariate = avelogcpm[sel]
        m0 = _trend(l0, covariate, trend_method, span)
        disp_trend = _pow2(maximize_interpolant(spline_pts, m0))
        trended = np.full(ntags, disp_trend[int(np.argmin(covariate))])
        trended[sel] = disp_trend
    else:
        avelogcpm = None
        covariate = None
        m0 = _trend(l0, None, 'none', span)
        disp_trend = common
        trended = None

    # estimateDisp.default returns span = NULL for trend.method 'none'
    out = {'common_dispersion': common, 'trended_dispersion': trended,
           'span': span if trend_method != 'none' else None, 'trend_method': trend_method}
    if tagwise:
        if prior_df is None:
            fit = fit_glm_mat(sely, seloffset, expand(disp_trend, sely.shape, byrow_vector=False),
                              selweights, design, GLM_MAXIT, GLM_TOL)
            zerofit = (sely < 1e-4) & (fit['fitted_values'] < 1e-4)
            df_residual = resid_df(zerofit, design)
            with np.errstate(divide='ignore', invalid='ignore'):
                s2 = fit['deviance'] / df_residual
            s2[df_residual == 0] = 0.0
            s2 = np.where(np.isnan(s2), s2, np.maximum(s2, 0.0))
            if s2.size < 3:
                prior_df = 0.0
            else:
                prior_df = squeeze_var(s2, df_residual, covariate=covariate, robust=robust,
                                       winsor_tail_p=winsor_tail_p)['df_prior']
        ncoefs = design.shape[1]
        prior_df_sel = np.asarray(prior_df, dtype=np.float64)
        prior_n = prior_df_sel / (nlibs - ncoefs)
        tagwise_disp = trended.copy() if trend_method != 'none' else np.full(ntags, common)
        too_large = np.atleast_1d(prior_n > 1e6)
        if not np.all(too_large):
            temp_n = np.minimum(prior_n, 1e6) if np.any(too_large) else prior_n
            temp_n = np.asarray(temp_n, dtype=np.float64)
            if temp_n.ndim == 0:
                l0a = l0 + float(temp_n) * m0
            else:
                l0a = l0 + temp_n[:, None] * m0
            individual = _pow2(maximize_interpolant(spline_pts, l0a))
            if not robust:
                tagwise_disp[sel] = individual
            else:
                idx = np.flatnonzero(sel)
                keep = ~np.broadcast_to(too_large, (nsel,))
                tagwise_disp[idx[keep]] = individual[keep]
        if robust:
            full_df = np.full(ntags, np.inf)
            full_n = np.full(ntags, np.inf)
            full_df[sel] = prior_df_sel
            full_n[sel] = prior_n
            prior_df_out, prior_n_out = full_df, full_n
        else:
            prior_df_out = prior_df_sel if prior_df_sel.ndim else float(prior_df_sel)
            prior_n_out = prior_n if np.ndim(prior_n) else float(prior_n)
        out.update(tagwise_dispersion=tagwise_disp, prior_df=prior_df_out, prior_n=prior_n_out)
    # estimateDisp.DGEList: y$AveLogCPM <- aveLogCPM(y) at the common dispersion
    out['ave_log_cpm'] = avelogcpm if avelogcpm is not None else \
        ave_log_cpm(y, lib_size, prior_count=2.0, dispersion=common)
    return out


def _row_sums(y):
    """R rowSums: long double accumulation per row."""
    return np.cumsum(y, axis=1, dtype=np.longdouble)[:, -1].astype(np.float64) if y.shape[1] \
        else np.zeros(y.shape[0])
