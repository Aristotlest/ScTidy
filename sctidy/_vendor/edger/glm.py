"""Negative binomial GLM fitting of edgeR 5.0.0 (glmFit.default, mglmOneGroup, aveLogCPM).

Ports of ``R/glmfit.R`` (glmFit.default), ``R/aveLogCPM.R`` and the C routines
``fit_glm_mat`` (glm.c), ``pred_fc_mat`` (pred_fc.c), ``compute_offsets``
(add_prior_count.c) and ``average_log_cpm`` (compute_cpm.c). Inputs are dense:
``y`` (genes, libraries), ``design`` (libraries, coefficients); offsets,
dispersions and weights are expanded to (genes, libraries) as edgeR's
compressed matrices would be.
"""
import math

import numpy as np
from numba import njit
from scipy.linalg import lapack

from . import _kernels as K

GLM_MAXIT = 250
GLM_TOL = 1e-6


def expand(value, shape, *, byrow_vector):
    """makeCompressedMatrix semantics, materialised: a scalar fills the matrix;
    a vector is a column per gene (``byrow_vector=False``, dispersions) or a
    row per library (``byrow_vector=True``, offsets/weights)."""
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(shape, float(arr))
    if arr.ndim == 1:
        if byrow_vector:
            if arr.shape[0] != shape[1]:
                raise ValueError('vector length must equal the number of libraries')
            return np.ascontiguousarray(np.broadcast_to(arr[None, :], shape))
        if arr.shape[0] != shape[0]:
            raise ValueError('vector length must equal the number of genes')
        return np.ascontiguousarray(np.broadcast_to(arr[:, None], shape))
    if arr.shape != shape:
        raise ValueError('matrix dimensions must equal those of the counts')
    return np.ascontiguousarray(arr)


def groups_from_design(design):
    """get_groups_from_design (glm.c): libraries with identical design rows (|diff| <= 1e-12)."""
    nlib = design.shape[0]
    group = np.full(nlib, -1, dtype=np.int64)
    ngroups = 0
    for i in range(nlib):
        if group[i] != -1:
            continue
        g = ngroups
        ngroups += 1
        group[i] = g
        for j in range(i + 1, nlib):
            if group[j] == -1 and np.all(np.abs(design[i] - design[j]) <= 1e-12):
                group[j] = g
    return group, ngroups


def _leven_start_null(y, offset, disp, w, design):
    """get_leven_start with use_null=1: LAPACK dgeqrf/dormqr/dtrtrs solve of the
    design on the per-gene constant log(sum_exprs/sum_weight)."""
    nlib, ncoef = design.shape
    const = K.leven_null_constants(y, offset, disp, w)
    qr, tau, _, info = lapack.dgeqrf(np.asfortranarray(design))
    if info:
        raise RuntimeError('QR decomposition failed')
    effects = np.asfortranarray(np.broadcast_to(const[None, :], (nlib, y.shape[0])))
    lwork = max(1, nlib * max(1, y.shape[0]))
    cq, _, info = lapack.dormqr('L', 'T', qr, tau, effects, lwork)
    if info:
        raise RuntimeError('Q**T multiplication failed')
    sol, info = lapack.dtrtrs(qr[:ncoef, :ncoef], np.asfortranarray(cq[:ncoef]), lower=0, trans=0,
                              unitdiag=0)
    if info:
        raise RuntimeError('failed to solve the triangular system')
    return np.ascontiguousarray(sol.T)


def fit_glm_mat(y, offset, disp, w, design, maxit=GLM_MAXIT, tol=GLM_TOL, coef_start=None):
    """fit_glm_mat (glm.c): one-way layout when the design has as many distinct
    rows as coefficients, otherwise Levenberg-damped Fisher scoring from the
    null-model least-squares start. Returns a dict with coefficients,
    fitted_values, deviance, iter, failed and method (0 one-way, 1 Levenberg).

    ``coef_start`` (genes, coefficients), as ``glmFit(start=)``: the one-way
    fit starts each group from ``coef_start %*% t(designunique)``, the
    Levenberg fit from ``coef_start`` instead of the null-model start."""
    y = np.ascontiguousarray(y, dtype=np.float64)
    design = np.ascontiguousarray(design, dtype=np.float64)
    ntag, nlib = y.shape
    ncoef = design.shape[1]
    group, ngroups = groups_from_design(design)
    if ngroups == ncoef and coef_start is not None:
        first = np.array([np.flatnonzero(group == g)[0] for g in range(ngroups)])
        designunique = np.ascontiguousarray(design[first])  # (group, coefficient)
        start = K.group_start(np.ascontiguousarray(coef_start, dtype=np.float64), designunique)
        beta, mu, dev, failed = K.fit_one_way_rows_start(y, offset, disp, w, group, ngroups, maxit,
                                                         tol, start)
        coef = np.linalg.solve(designunique, beta.T).T if ntag else np.empty((0, ncoef))
        return {'coefficients': np.ascontiguousarray(coef), 'fitted_values': mu, 'deviance': dev,
                'iter': np.zeros(ntag, dtype=np.int64), 'failed': failed, 'method': 0}
    if ngroups == ncoef:
        beta, mu, dev, failed = K.fit_one_way_rows(y, offset, disp, w, group, ngroups, maxit, tol)
        first = np.array([np.flatnonzero(group == g)[0] for g in range(ngroups)])
        designunique = design[first]                       # (group, coefficient)
        coef = np.linalg.solve(designunique, beta.T).T if ntag else np.empty((0, ncoef))
        return {'coefficients': np.ascontiguousarray(coef), 'fitted_values': mu, 'deviance': dev,
                'iter': np.zeros(ntag, dtype=np.int64), 'failed': failed, 'method': 0}
    if ncoef == 0:
        mu = np.exp(offset)
        dev = K.nb_deviance_rows(y, mu, disp, w)
        return {'coefficients': np.empty((ntag, 0)), 'fitted_values': mu, 'deviance': dev,
                'iter': np.ones(ntag, dtype=np.int64), 'failed': np.zeros(ntag, dtype=np.int64),
                'method': 1}
    if coef_start is not None:
        beta = np.array(coef_start, dtype=np.float64, order='C', copy=True)
    else:
        beta = _leven_start_null(y, offset, disp, w, design) if ntag else np.empty((0, ncoef))
    mu, dev, iters, failed = K.fit_leven_rows(y, offset, disp, w, design, beta, maxit, tol)
    return {'coefficients': beta, 'fitted_values': mu, 'deviance': dev, 'iter': iters,
            'failed': failed, 'method': 1}


@njit(cache=False)
def _add_prior_count(y, offset, prior_count):
    """add_prior_count_mat/compute_offsets (log in, log out): prior counts
    scaled by library size relative to the mean, offsets augmented by twice
    the prior."""
    ntag, nlib = y.shape
    yy = np.empty((ntag, nlib))
    off = np.empty((ntag, nlib))
    lib = np.empty(nlib)
    for tag in range(ntag):
        for i in range(nlib):
            lib[i] = math.exp(offset[tag, i])
        ave = 0.0
        for i in range(nlib):
            ave += lib[i]
        ave = ave / nlib
        for i in range(nlib):
            prior = prior_count[tag, i] * lib[i] / ave
            yy[tag, i] = y[tag, i] + prior
            off[tag, i] = math.log(lib[i] + 2 * prior)
    return yy, off


@njit(cache=False)
def _ave_log_cpm_rows(yy, off, disp, w, maxit, tol):
    out = np.empty(yy.shape[0])
    lnmillion = math.log(1e6)
    lntwo = math.log(2)
    for tag in range(yy.shape[0]):
        beta, _ = K.glm_one_group_vec(yy[tag], off[tag], disp[tag], w[tag], maxit, tol)
        out[tag] = (beta + lnmillion) / lntwo
    return out


@njit(cache=False)
def _log_vec(x):
    out = np.empty(x.shape[0])
    for i in range(x.shape[0]):
        out[i] = math.log(x[i])
    return out


def log_lib_size(lib_size):
    """.compressOffsets(lib.size=): offsets log(lib.size) (C log)."""
    return _log_vec(np.ascontiguousarray(lib_size, dtype=np.float64))


def ave_log_cpm(y, lib_size, *, prior_count=2.0, dispersion=0.05, weights=1.0):
    """aveLogCPM.default with lib.size: average log2-CPM from a one-group NB fit
    (mglmOneGroup maxit=50, tol=1e-10) after adding library-scaled prior counts."""
    y = np.ascontiguousarray(y, dtype=np.float64)
    shape = y.shape
    if shape[0] == 0:
        return np.empty(0)
    lib_size = np.asarray(lib_size, dtype=np.float64)
    if not np.any(y) and lib_size.max() == 0:
        return np.full(shape[0], (-math.log(shape[0]) + math.log(1e6)) / math.log(2))
    disp = np.asarray(dispersion, dtype=np.float64)
    if np.all(np.isnan(disp)):
        disp = np.asarray(0.05)
    offset = expand(log_lib_size(lib_size), shape, byrow_vector=True)
    prior = expand(prior_count, shape, byrow_vector=False)
    yy, off = _add_prior_count(y, offset, prior)
    return _ave_log_cpm_rows(yy, off, expand(disp, shape, byrow_vector=False),
                             expand(weights, shape, byrow_vector=True), 50, 1e-10)


def check_design(design, nlib):
    design = np.asarray(design, dtype=np.float64)
    if design.ndim != 2 or design.shape[0] != nlib:
        raise ValueError('nrow(design) disagrees with ncol(y)')
    if not np.all(np.isfinite(design)):
        raise ValueError('design must be finite')
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError('Design matrix not of full rank')
    return np.ascontiguousarray(design)


def glm_fit(y, design, dispersion, offset, *, weights=1.0, prior_count=0.125, start=None):
    """glmFit.default: NB GLM per gene (maxit 250, tol 1e-6); with prior_count > 0
    the coefficients are the predFC-shrunk ones and the unshrunk coefficients,
    fitted values and deviance come from the unshrunk fit. ``start``
    (genes, coefficients) starts the unshrunk fit (predFC has no start)."""
    y = np.ascontiguousarray(y, dtype=np.float64)
    shape = y.shape
    design = check_design(design, shape[1])
    disp = expand(dispersion, shape, byrow_vector=False)
    if np.any(np.isnan(disp)):
        raise ValueError('NA dispersions not allowed')
    off = expand(offset, shape, byrow_vector=True)
    w = expand(weights, shape, byrow_vector=True)
    if start is None:
        fit = fit_glm_mat(y, off, disp, w, design)
    else:
        fit = fit_glm_mat(y, off, disp, w, design, coef_start=start)
    if prior_count > 0:
        fit['unshrunk_coefficients'] = fit['coefficients']
        yy, adjoff = _add_prior_count(y, off, expand(prior_count, shape, byrow_vector=False))
        fit['coefficients'] = fit_glm_mat(yy, adjoff, disp, w, design)['coefficients']
    fit.update(counts=y, df_residual=np.full(shape[0], float(shape[1] - design.shape[1])),
               design=design, offset=off, weights=w, dispersion=dispersion,
               prior_count=prior_count)
    return fit


def _qr_qy(qr, qraux, k, y):
    """LINPACK dqrsl job 10000 (Q y) for each column of ``y`` (R qr.qy)."""
    n = qr.shape[0]
    out = np.array(y, dtype=np.float64, copy=True)
    ju = min(k, n - 1)
    for col in range(out.shape[1]):
        v = out[:, col]
        for j in range(ju - 1, -1, -1):
            if qraux[j] == 0.0:
                continue
            h = qr[j:, j].copy()
            h[0] = qraux[j]
            dot = 0.0
            for i in range(h.size):
                dot += h[i] * v[j + i]
            t = -dot / h[0]
            v[j:] = v[j:] + t * h
    return out


def glm_lrt(fit, *, coef=None, contrast=None):
    """glmLRT (R/glmfit.R) for a glmFit result: likelihood ratio test of ``coef``
    (0-based, default the last column) or of ``contrast`` (coefficients x
    contrasts), which reparametrises the design by ``qr.Q(qr(contrast),
    complete=TRUE, Dvec)`` as in R. The null model is refitted with
    prior.count 0 at the fit's dispersion. Returns a dict with LR, PValue and
    df_test."""
    design = np.asarray(fit['design'], dtype=np.float64)
    nlibs, nbeta = design.shape
    if nbeta < 2:
        raise ValueError('Need at least two columns for design, usually the first is the intercept column')
    if contrast is None:
        if coef is None:
            coef = [nbeta - 1]
        coef = list(dict.fromkeys(np.atleast_1d(coef).astype(int).tolist()))
    else:
        cmat = np.asarray(contrast, dtype=np.float64)
        if cmat.ndim == 1:
            cmat = cmat[:, None]
        if cmat.shape[0] != nbeta:
            raise ValueError('contrast vector of wrong length, should be equal to number of '
                             'coefficients in the linear model.')
        qr = np.array(cmat, dtype=np.float64, order='C', copy=True)
        k, qraux, _ = K.dqrdc2(qr, 1e-7)
        if k == 0:
            raise ValueError('contrasts are all zero')
        coef = list(range(k))
        # Dvec <- rep_len(1, nlibs); Dvec[coef] <- diag(qr)[coef]; diag(Dvec, n) keeps Dvec[1:n]
        dvec = np.ones(nlibs)
        dvec[:k] = np.diag(qr)[:k]
        q = _qr_qy(qr, qraux, k, np.diag(dvec[:nbeta]))
        design = design @ q
    tested = np.zeros(nbeta, dtype=bool)
    tested[coef] = True
    design0 = np.ascontiguousarray(design[:, ~tested])
    y = fit['counts']
    disp = expand(fit['dispersion'], y.shape, byrow_vector=False)
    null = fit_glm_mat(y, fit['offset'], disp, fit['weights'], design0, GLM_MAXIT, GLM_TOL)
    lr = null['deviance'] - fit['deviance']
    df_test = len(coef)
    from scipy import stats
    return {'LR': lr, 'PValue': stats.chi2.sf(lr, df_test), 'df_test': df_test}
