"""Quasi-likelihood F-tests of edgeR 5.0.0: glmQLFit (legacy=FALSE and
legacy=TRUE) and glmQLFTest.

Ports of ``R/glmQLFTest.R`` (glmQLFit.DGEList/default with legacy=FALSE or
legacy=TRUE, glmQLFTest including the Poisson bound of legacy fits,
.isBelowPoissonBound), limma 4.0.0 ``contrastAsCoef`` and the C routines
``check_poisson_bound`` (R_exports.c),
``coxreid_disp_top_opt`` (coxreid.c), ``compute_adj_profile_ll``
(compute_apl.c), ``update_prior``/``compute_prior``/``compute_adjust_vec``
(ql_glm.c) and ``glm_ftest_mat`` (ftest.c, including the TREAT/upshot branch).
The variance squeezing reuses the vendored limma ``squeeze_var``.
"""
import math

import numpy as np
import pandas as pd
from scipy import special, stats

from ..limma.squeeze_var import squeeze_var
from ..limma.utils import _r_clowess
from . import _kernels as K
from .glm import GLM_MAXIT, GLM_TOL, ave_log_cpm, check_design, expand, fit_glm_mat, glm_fit, \
    glm_lrt, log_lib_size

# ftest.c: 8-node Gauss quadrature for the upshot TREAT p-value
_GQ_NODES = np.array([0.1784842, 0.3512318, 0.5126905, 0.6576712, 0.7815140, 0.8802392,
                      0.9506755, 0.9905755])
_GQ_WEIGHTS = np.array([0.1765627, 0.1680041, 0.1540458, 0.1351364, 0.1118839, 0.0850362,
                        0.0554595, 0.0241483])
_GQ_CENTRE = 0.08972310


def coxreid_disp_top(y, offset, w, design, avelogcpm, lower=0.0, upper=math.sqrt(2), tol=1e-5):
    """coxreid_disp_top_opt: common Cox-Reid dispersion from the most abundant genes.

    Brent minimisation over par in [lower, upper] of minus the summed adjusted
    profile log-likelihood at dispersion par^4."""
    ngenes, nlib = y.shape
    ncoef = design.shape[1]
    df_residual = nlib - ncoef
    top_prop = min(0.02 + 0.98 * math.pow(20.0 / (float(ngenes) * math.sqrt(float(df_residual))),
                                          1.0 / 3.0), 1.0)
    ntop = int(math.ceil(top_prop * float(ngenes)))
    ntop = min(max(ntop, 1), ngenes)
    # qsort by AveLogCPM descending, ties by row index
    order = np.lexsort((np.arange(ngenes), -np.asarray(avelogcpm, dtype=np.float64)))[:ntop]
    ysub = np.ascontiguousarray(y[order])
    osub = np.ascontiguousarray(offset[order])
    wsub = np.ascontiguousarray(w[order])

    def neg_sum_apl(par):
        disp = np.full(ysub.shape, par * par * par * par)
        fit = fit_glm_mat(ysub, osub, disp, wsub, design, GLM_MAXIT, GLM_TOL)
        apl = K.adj_profile_ll_rows(ysub, fit['fitted_values'], disp, wsub, design, True)
        s = 0.0
        for value in apl:
            s += value
        return -s

    par = K.brent_fmin(lower, upper, neg_sum_apl, tol)
    return par * par * par * par


def _compute_prior(avelogcpm, s2, df):
    """compute_prior (ql_glm.c): 90% quantile of a lowess trend (f=0.5, iter=3,
    delta=1% of range) of s2^(1/4) on AveLogCPM, floored at 1, raised to the 4th power."""
    keep = df > 1e-8
    xx = np.asarray(avelogcpm, dtype=np.float64)[keep]
    yy = np.sqrt(np.sqrt(s2[keep]))
    k = xx.size
    if k > 1:
        order = np.argsort(xx, kind='stable')
        xs = xx[order]
        ys = yy[order]
        delta = 0.01 * (xs[k - 1] - xs[0])
        ans = np.sort(_r_clowess(xs, ys, 0.5, 3, delta))
        m = (k - 1) * 0.9
        lo = int(m)
        h = m - lo
        p = (1 - h) * ans[lo] + h * ans[lo + 1]
    else:
        p = yy[0]
    if p < 1.0:
        p = 1.0
    return p * p * p * p


def compute_ave_qd(y, mu, design, disp, avelogcpm, w):
    """update_prior (ql_glm.c): average QL dispersion after two prior updates."""
    prior = 1.0
    for _ in range(2):
        df, _, s2 = K.adjust_vec_rows(y, mu, design, disp, prior, w)
        prior = _compute_prior(avelogcpm, s2, df)
    return prior


def glm_ql_fit(counts, design, *, lib_size=None, norm_factors=None, dispersion=None,
               ave_log_cpm_values=None, abundance_trend=True, robust=False,
               winsor_tail_p=(0.05, 0.1)):
    """glmQLFit.DGEList -> glmQLFit.default with legacy=FALSE (edgeR 5.0.0).

    ``counts`` is (genes, libraries). Offsets are log(lib_size * norm_factors)
    (getOffset) and AveLogCPM is aveLogCPM.DGEList (prior.count 2, dispersion
    0.05) unless supplied. Returns a dict with the DGEGLM components under
    snake_case names (coefficients, unshrunk_coefficients, fitted_values,
    deviance, dispersion, average_ql_dispersion, df_residual_adj,
    deviance_adj, df_residual, df_prior, s2_prior, s2_post, ave_log_cpm, ...)."""
    y = np.ascontiguousarray(counts, dtype=np.float64)
    if y.ndim != 2 or not np.all(np.isfinite(y)) or np.any(y < 0):
        raise ValueError('counts must be a finite nonnegative matrix')
    ntag, nlib = y.shape
    design = check_design(design, nlib)
    if lib_size is None:
        lib_size = y.sum(axis=0)
    lib_size = np.asarray(lib_size, dtype=np.float64)
    if norm_factors is not None:
        lib_size = lib_size * np.asarray(norm_factors, dtype=np.float64)
    if ave_log_cpm_values is None:
        ave_log_cpm_values = ave_log_cpm(y, lib_size, prior_count=2.0, dispersion=0.05)
    avelogcpm2 = np.asarray(ave_log_cpm_values, dtype=np.float64)
    covariate = avelogcpm2 if abundance_trend else None
    w = np.ones(y.shape)
    offset = expand(log_lib_size(lib_size), y.shape, byrow_vector=True)
    if dispersion is None:
        dispersion = coxreid_disp_top(y, offset, w, design, avelogcpm2)
    disp_mat = expand(dispersion, y.shape, byrow_vector=False)
    fit0 = glm_fit(y, design, disp_mat, offset, weights=w, prior_count=0)
    ave_qd = compute_ave_qd(y, fit0['fitted_values'], design, disp_mat, avelogcpm2, w)
    fit = glm_fit(y, design, disp_mat / ave_qd, offset, weights=w, prior_count=0.125)
    fit['dispersion'] = dispersion
    df_adj, dev_adj, s2 = K.adjust_vec_rows(y, fit['fitted_values'], design, disp_mat, ave_qd, w)
    fit['df_residual_adj'] = df_adj
    fit['deviance_adj'] = dev_adj
    fit['average_ql_dispersion'] = ave_qd
    if ntag < 3:
        # limma squeezeVar: fewer than three values are returned unchanged
        squeezed = {'var_post': s2, 'var_prior': s2, 'df_prior': 0.0}
    else:
        squeezed = squeeze_var(s2, df_adj, covariate=covariate, robust=robust,
                               winsor_tail_p=winsor_tail_p, legacy=False)
    fit['ave_log_cpm'] = avelogcpm2
    fit['df_prior'] = squeezed['df_prior']
    fit['s2_post'] = np.asarray(squeezed['var_post'], dtype=np.float64)
    fit['s2_prior'] = squeezed['var_prior']
    fit['s2'] = s2
    fit['lib_size'] = lib_size
    return fit


def glm_ql_fit_legacy(counts, design, *, dispersion, lib_size=None, norm_factors=None,
                      ave_log_cpm_values=None, abundance_trend=True, robust=False,
                      winsor_tail_p=(0.05, 0.1)):
    """glmQLFit.DGEList -> glmQLFit.default with legacy=TRUE (edgeR 5.0.0,
    R/glmQLFTest.R lines 105-115 and 163-171).

    glmFit at the supplied NB ``dispersion`` (usually the trended dispersion
    of estimateDisp; prior.count 0.125), residual df adjusted for zero fitted
    values (.residDF), s2 = deviance / df (0 where df is 0) and
    squeezeVar(legacy=TRUE) with AveLogCPM as covariate. ``ave_log_cpm_values``
    defaults to aveLogCPM at the common dispersion 0.05 when the DGEList has
    none; pass the value stored by estimate_disp to match
    estimateDisp -> glmQLFit. Returns the glm_fit dict plus df_residual_zeros,
    df_prior, s2_prior, s2_post, s2, ave_log_cpm and lib_size (no
    average_ql_dispersion)."""
    from .dispersion import resid_df
    y = np.ascontiguousarray(counts, dtype=np.float64)
    if y.ndim != 2 or not np.all(np.isfinite(y)) or np.any(y < 0):
        raise ValueError('counts must be a finite nonnegative matrix')
    if dispersion is None:
        raise ValueError('No dispersion values provided.')
    ntag, nlib = y.shape
    design = check_design(design, nlib)
    if lib_size is None:
        lib_size = y.sum(axis=0)
    lib_size = np.asarray(lib_size, dtype=np.float64)
    if norm_factors is not None:
        lib_size = lib_size * np.asarray(norm_factors, dtype=np.float64)
    if ave_log_cpm_values is None:
        ave_log_cpm_values = ave_log_cpm(y, lib_size, prior_count=2.0, dispersion=0.05)
    avelogcpm2 = np.asarray(ave_log_cpm_values, dtype=np.float64)
    covariate = avelogcpm2 if abundance_trend else None
    offset = expand(log_lib_size(lib_size), y.shape, byrow_vector=True)
    fit = glm_fit(y, design, dispersion, offset, weights=np.ones(y.shape), prior_count=0.125)
    zerofit = (fit['fitted_values'] < 1e-4) & (fit['counts'] < 1e-4)
    df_residual = resid_df(zerofit, design)
    fit['df_residual_zeros'] = df_residual
    with np.errstate(divide='ignore', invalid='ignore'):
        s2 = fit['deviance'] / df_residual
    s2[df_residual == 0] = 0.0
    if ntag < 3:
        # limma squeezeVar: fewer than three values are returned unchanged
        squeezed = {'var_post': s2, 'var_prior': s2, 'df_prior': 0.0}
    else:
        squeezed = squeeze_var(s2, df_residual, covariate=covariate, robust=robust,
                               winsor_tail_p=winsor_tail_p, legacy=True)
    fit['ave_log_cpm'] = avelogcpm2
    fit['df_prior'] = squeezed['df_prior']
    fit['s2_post'] = np.asarray(squeezed['var_post'], dtype=np.float64)
    fit['s2_prior'] = squeezed['var_prior']
    fit['s2'] = s2
    fit['lib_size'] = lib_size
    return fit


def is_below_poisson_bound(fit):
    """.isBelowPoissonBound: genes whose QL variance s2.post * (1 + disp * mu)
    falls below the Poisson variance in any library."""
    mu = np.ascontiguousarray(fit['fitted_values'], dtype=np.float64)
    disp = np.ascontiguousarray(expand(fit['dispersion'], mu.shape, byrow_vector=False))
    s2 = np.ascontiguousarray(expand(fit['s2_post'], mu.shape, byrow_vector=False))
    return np.asarray(K.check_poi_bound(mu, disp, s2), dtype=bool)


def _qty(qr, qraux, k, y):
    """LINPACK dqrsl job 1000 (Q'y) for each column of ``y``."""
    n = qr.shape[0]
    out = np.array(y, dtype=np.float64, copy=True)
    ju = min(k, n - 1)
    for col in range(out.shape[1]):
        v = out[:, col]
        for j in range(ju):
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


def contrast_as_coef(design, contrast):
    """limma 4.0.0 contrastAsCoef(first=TRUE): reparametrise the design so that
    the contrasts become its leading coefficients. Returns (design, coef)."""
    design = np.asarray(design, dtype=np.float64)
    contrast = np.asarray(contrast, dtype=np.float64)
    if contrast.ndim == 1:
        contrast = contrast[:, None]
    if design.shape[1] != contrast.shape[0]:
        raise ValueError("Length of contrast doesn't match ncol(design)")
    qr = np.array(contrast, dtype=np.float64, order='C', copy=True)
    k, qraux, _ = K.dqrdc2(qr, 1e-7)
    if k == 0:
        raise ValueError('contrast is all zero')
    design_t = _qty(qr, qraux, k, design.T)
    # backsolve(QRc$qr, designT, k): upper-triangular solve on the leading k rows
    r = np.triu(qr[:k, :k])
    lead = design_t[:k].copy()
    for i in range(k - 1, -1, -1):
        t = lead[i].copy()
        for j in range(i + 1, k):
            t = t - r[i, j] * lead[j]
        lead[i] = t / r[i, i]
    design_t[:k] = lead
    return np.ascontiguousarray(design_t.T), np.arange(k)


def _qf_upper(p, df1, df2):
    """R qf(p, df1, df2, lower.tail=FALSE) via its beta-quantile identity
    (1/qbeta(p, df2/2, df1/2) - 1) * df2/df1. scipy's f.isf loses ~1e-5
    relative accuracy for p near 1e-13; this form matches R to ~1e-12."""
    with np.errstate(divide='ignore'):
        x = special.betaincinv(np.asarray(df2, dtype=np.float64) / 2.0, df1 / 2.0, p)
        return (1.0 / x - 1.0) * (np.asarray(df2, dtype=np.float64) / df1)


def _glm_ftest(fit, design, coef, dispersion, s2_post, df_total, lfc, logfct, upshot):
    """glm_ftest_mat / ftest_engine (ftest.c)."""
    y = fit['counts']
    offset = fit['offset']
    w = fit['weights']
    ntag, nlib = y.shape
    ncoef = len(coef)
    tested = np.zeros(design.shape[1], dtype=bool)
    tested[coef] = True
    design1 = design[:, coef]
    design0 = np.ascontiguousarray(design[:, ~tested])
    disp = expand(dispersion, y.shape, byrow_vector=False)
    null = fit_glm_mat(y, offset, disp, w, design0, GLM_MAXIT, GLM_TOL)
    deviance = fit['deviance']
    lr0 = np.maximum(null['deviance'] - deviance, 0.0)
    f0 = lr0 / ncoef / s2_post
    pfbase = stats.f.sf(f0, ncoef, df_total)
    fout = f0.copy()
    pout = pfbase.copy()
    if np.any(lfc > 0):
        nnode = 8 if upshot else 1
        if upshot:
            pout = _GQ_CENTRE * pfbase
        ln2 = math.log(2)
        for i in range(nnode):
            s = _GQ_NODES[i] if upshot else 1.0
            nodep = np.ones(ntag)
            hit = np.any(np.abs(logfct) * ln2 > lfc[None, :] * s * ln2, axis=1)
            sel = np.flatnonzero(hit)
            if sel.size:
                mindev = np.full(sel.size, np.finfo(float).max)
                thr = np.minimum(lfc[None, :] * s * ln2, np.abs(logfct[sel]) * ln2)
                for b in range(1 << ncoef):
                    sign = np.array([2.0 * ((b >> c) & 1) - 1.0 for c in range(ncoef)])
                    coefval = thr * sign[None, :]
                    shift = np.zeros((sel.size, nlib))
                    for c in range(ncoef):
                        shift = shift + design1[None, :, c] * coefval[:, c:c + 1]
                    off_sub = offset[sel] + shift
                    sub = fit_glm_mat(np.ascontiguousarray(y[sel]), np.ascontiguousarray(off_sub),
                                      np.ascontiguousarray(disp[sel]), np.ascontiguousarray(w[sel]),
                                      design0, GLM_MAXIT, GLM_TOL)
                    mindev = np.minimum(mindev, sub['deviance'])
                lr = np.maximum(mindev - deviance[sel], 0.0)
                nodep[sel] = stats.f.sf(lr / ncoef / s2_post[sel], ncoef, df_total[sel])
            if upshot:
                pout = pout + _GQ_WEIGHTS[i] * nodep
            else:
                pout = (pfbase + nodep) / 2.0
        fout = _qf_upper(pout, ncoef, df_total)
    return fout, pout


def glm_ql_ftest(fit, *, coef=None, contrast=None, fc=1.0, lfc=None, poisson_bound=True,
                 upshot=True):
    """glmQLFTest for a glm_ql_fit (legacy=FALSE) or glm_ql_fit_legacy fit.

    ``coef`` is 0-based (default: last design column). For legacy fits the
    NB dispersion is used unscaled, the residual df are df_residual_zeros and
    ``poisson_bound`` caps significance at the Poisson likelihood ratio test
    as in R; for legacy=FALSE fits ``poisson_bound`` is inactive (as in R).
    Returns a dict with ``table`` (logFC, logCPM, F, PValue), ``df_test``,
    ``df_total`` and ``comparison``."""
    design = fit['design']
    nbeta = design.shape[1]
    if nbeta < 2:
        raise ValueError('Need at least two columns for design, usually the first is the intercept column')
    if contrast is None:
        if coef is None:
            coef = [nbeta - 1]
        coef = list(dict.fromkeys(np.atleast_1d(coef).astype(int).tolist()))
        log_fc = fit['coefficients'][:, coef] / math.log(2)
        unshrunk = fit['unshrunk_coefficients'][:, coef] / math.log(2)
        test_design = design
        comparison = coef
    else:
        cmat = np.asarray(contrast, dtype=np.float64)
        if cmat.ndim == 1:
            cmat = cmat[:, None]
        test_design, coef = contrast_as_coef(design, cmat)
        coef = coef.tolist()
        log_fc = (fit['coefficients'] @ cmat) / math.log(2)
        unshrunk = (fit['unshrunk_coefficients'] @ cmat) / math.log(2)
        comparison = cmat
    ncoef = len(coef)
    legacy = 'df_residual_zeros' in fit
    if legacy:
        dispersion = np.asarray(fit['dispersion'], dtype=np.float64)
        df_residual = fit['df_residual_zeros']
    else:
        dispersion = np.asarray(fit['dispersion'], dtype=np.float64) / fit['average_ql_dispersion']
        df_residual = fit['df_residual_adj']
        poisson_bound = False
    if lfc is None:
        lfc = math.log2(fc)
    lfc = np.atleast_1d(np.asarray(lfc, dtype=np.float64))
    if lfc.size == 1:
        lfc = np.full(ncoef, lfc[0])
    if np.any(lfc < 0):
        raise ValueError('lfc should be non-negative')
    if lfc.size != ncoef:
        raise ValueError('fc or lfc vector of wrong length')
    df_total = np.minimum(np.asarray(fit['df_prior'], dtype=np.float64) + df_residual,
                          float(np.sum(fit['df_residual'])))
    df_total = np.broadcast_to(df_total, (fit['counts'].shape[0],)).astype(np.float64)
    f_stat, p_value = _glm_ftest(fit, test_design, coef, dispersion, fit['s2_post'], df_total, lfc,
                                 unshrunk, upshot)
    if poisson_bound:
        below = is_below_poisson_bound(fit)
        if np.any(below):
            idx = np.flatnonzero(below)
            pois_fit = glm_fit(fit['counts'][idx], design, 0.0, fit['offset'][idx],
                               weights=fit['weights'][idx],
                               start=np.ascontiguousarray(fit['unshrunk_coefficients'][idx]))
            pois_res = glm_lrt(pois_fit, coef=coef if contrast is None else None,
                               contrast=None if contrast is None else cmat)
            p_value = np.array(p_value, dtype=np.float64, copy=True)
            p_value[idx] = np.maximum(p_value[idx], pois_res['PValue'])
    table = pd.DataFrame({'logFC': log_fc[:, 0] if ncoef == 1 else list(log_fc),
                          'logCPM': fit['ave_log_cpm'], 'F': f_stat, 'PValue': p_value})
    return {'table': table, 'df_test': ncoef, 'df_total': df_total, 'comparison': comparison}
