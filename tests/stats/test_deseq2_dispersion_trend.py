"""DESeq2 1.54.0 dispersion trend and prior used by the pseudobulk DESeq2 route (native port).

R oracles (DESeq2 1.54.0, r46 Rscript --vanilla, shared harness ``_oracle``):

(rng)   sctidy._kernels.deseq2_dispersion R nmath variates after set.seed(2): norm_rand
        (Inversion), exp_rand, rgamma (a < 1, a = 1, a > 1) and the
        rchisq/rnorm pattern of estimateDispersionsPriorVar -- bitwise, both
        backends.
(a)     a dataset where PyDESeq2 0.5.4 (the former backend; checked only when it
        is installed) falls back to the mean trend while DESeq2 stays
        parametric: coefficients and dispFit of the native port's trend
        (``sctidy._vendor.deseq2._core._fit_trend_r``), varLogDispEsts and
        dispPriorVar (``sctidy._kernels.deseq2_dispersion``) equal R on DESeq2's own
        gene-wise estimates (rtol 1e-10; observed bitwise, but the last bits
        are CPU-dependent).
(b)     datasets where DESeq2's parametric fit fails and DESeq2 substitutes
        fitType = "local" (locfit 1.5-9.12, ported in
        ``sctidy._vendor.deseq2._locfit``): the failure is detected
        identically, the route records the local trend and warns; dispFit,
        dispMAP, final dispersions and the Wald statistics vs R (rtol 1e-10,
        observed bitwise), also through a Cook refit (the local trend
        re-evaluated at the refit baseMean).  The locfit fit itself is checked
        in ``tests/stats/test_deseq2_locfit.py``.
(c)     residual df 2 and 3 (KL simulation prior) and df 6 (MAD prior): prior
        variance and final dispersions vs R.
(d)     a Cook-refit case (7 + 7 samples, replaced outliers).
(route) run_pseudobulk_de / run_pseudobulk_design_de through the native port
        (``sctidy._vendor.deseq2``): gene-wise, fitted and final dispersions,
        baseMean, LFC, stat, pvalue and padj vs DESeq(betaPrior = FALSE) +
        results() with poscounts size factors, Cook filtering/refit and
        independent filtering (rtol 1e-10, NaN pattern equal; observed
        bitwise).  Until batch 19 the route used PyDESeq2 0.5.4 and these were
        only recorded.

Synthetic data only; R runs in a temporary directory.
"""
from tests import _deseq2_r
from tests import _oracle
from tests import _paths
import importlib.util
import math
import os
import warnings
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy._kernels import deseq2_dispersion as D
from sctidy._vendor import deseq2
from sctidy._vendor.deseq2 import _core

RSCRIPT = _paths.RSCRIPT
HAS_R = os.path.exists(RSCRIPT)
HAS_PYDESEQ2 = importlib.util.find_spec('pydeseq2') is not None
needs_r = pytest.mark.skipif(not HAS_R, reason=f'R reference Rscript missing: {RSCRIPT}')
PKG = {'DESeq2': '1.54.0'}

R_DESEQ = r'''
suppressPackageStartupMessages(library(DESeq2))
cnt <- sctidy_in("counts"); cd <- sctidy_in("coldata")
storage.mode(cnt) <- "integer"
dds <- DESeqDataSetFromMatrix(cnt, cd, as.formula(sctidy_in("design")))
dds <- estimateSizeFactors(dds, type = "poscounts")
# Trend and prior inputs before any Cook refit (refitWithoutOutliers overwrites mcols).
d0 <- suppressMessages(estimateDispersions(dds, quiet = TRUE))
f0 <- dispersionFunction(d0); m0 <- mcols(d0); nz <- !m0$allZero
use <- m0$dispGeneEst[nz] > 100 * 1e-8
trial <- try(DESeq2:::parametricDispersionFit(m0$baseMean[nz][use], m0$dispGeneEst[nz][use]), silent = TRUE)
cf <- attr(f0, "coefficients")
sctidy_out("trend", list(fitType = attr(f0, "fitType"), coefs = if (is.null(cf)) NULL else unname(cf),
  parametric_error = if (inherits(trial, "try-error")) conditionMessage(attr(trial, "condition")) else NULL,
  varLogDispEsts = attr(f0, "varLogDispEsts"), dispPriorVar = attr(f0, "dispPriorVar"),
  m = nrow(model.matrix(design(d0), colData(d0))), p = ncol(model.matrix(design(d0), colData(d0))),
  baseMean = m0$baseMean[nz], dispGeneEst = m0$dispGeneEst[nz], dispFit = m0$dispFit[nz],
  dispersion = m0$dispersion[nz]))
dds <- DESeq(dds, betaPrior = FALSE, quiet = TRUE)
mc <- mcols(dds)
res <- results(dds, name = sctidy_in("coef"), alpha = 0.05)
sctidy_out("fit", list(fitType = attr(dispersionFunction(dds), "fitType"),
  replace = if (is.null(mc$replace)) NULL else as.logical(mc$replace)))
sctidy_out("genes", data.frame(baseMean = mc$baseMean, dispGeneEst = mc$dispGeneEst,
  dispFit = mc$dispFit, dispMAP = mc$dispMAP, dispersion = mc$dispersion,
  log2FoldChange = res$log2FoldChange, stat = res$stat, pvalue = res$pvalue, padj = res$padj))
'''


def _nb(rng, mu, disp):
    size = 1.0 / disp
    return rng.negative_binomial(size, size / (size + mu)).astype(np.int64)


def _adata(x, n_ctrl, batch=None):
    n = x.shape[0]
    obs = pd.DataFrame({'sample_id': [f's{i}' for i in range(n)], 'group': 'T',
                        'condition': ['control'] * n_ctrl + ['treated'] * (n - n_ctrl),
                        'donor': [f'd{i}' for i in range(n)]}, index=[f's{i}' for i in range(n)])
    if batch is not None:
        obs['batch'] = batch
    return ad.AnnData(X=x, obs=obs, var=pd.DataFrame(index=[f'g{i}' for i in range(x.shape[1])]))


def _ds_pyfallback():
    # Half of the genes are Poisson with means 0.05-0.6: their gene-wise estimates sit at
    # minDisp. DESeq2 drops them from the fit (useForFit); PyDESeq2 0.5.4 keeps them and its
    # first Gamma fit hits extraPois = 0, so it switches to the mean trend.
    rng = np.random.default_rng(1801)
    n, g = 10, 600
    mean = np.exp(rng.uniform(-1.0, 6.0, g))
    mu = mean[None, :] * rng.uniform(0.6, 1.5, n)[:, None]
    disp = 0.3 + 1.0 / mean
    k = g // 2
    mu[:, :k] = rng.uniform(0.05, 0.6, k)[None, :]
    disp[:k] = 1e-4
    mu[5:, k:k + 40] *= 3
    return _nb(rng, mu, np.broadcast_to(disp, mu.shape)), 5


def _ds_local():
    # Dispersion increases with the mean: the fitted extraPois coefficient is negative.
    rng = np.random.default_rng(1802)
    n, g = 8, 400
    mean = np.exp(rng.uniform(1.0, 8.0, g))
    mu = mean[None, :] * rng.uniform(0.7, 1.4, n)[:, None]
    disp = 0.002 * mean ** 0.6
    mu[4:, :30] *= 3
    return _nb(rng, mu, np.broadcast_to(disp, mu.shape)), 4


def _ds_local_cook():
    # The _ds_local trend with 7 + 7 samples and injected outliers: Cook replacement and refit.
    rng = np.random.default_rng(1805)
    n, g = 14, 400
    mean = np.exp(rng.uniform(1.0, 8.0, g))
    mu = mean[None, :] * rng.uniform(0.7, 1.4, n)[:, None]
    disp = 0.002 * mean ** 0.6
    mu[7:, :30] *= 3
    x = _nb(rng, mu, np.broadcast_to(disp, mu.shape))
    rows = rng.integers(0, n, 25)
    cols = rng.choice(np.arange(40, g), 25, replace=False)
    x[rows, cols] = x[rows, cols] * 40 + 200
    return x, 7


def _ds_df(n_ctrl, n_trt, seed):
    rng = np.random.default_rng(seed)
    g = 500
    mean = np.exp(rng.uniform(0.5, 8.0, g))
    mu = mean[None, :] * rng.uniform(0.7, 1.4, n_ctrl + n_trt)[:, None]
    disp = (0.05 + 1.0 / mean) * np.exp(rng.normal(0, 0.8, g))
    mu[n_ctrl:, :40] *= 3
    return _nb(rng, mu, np.broadcast_to(disp, mu.shape)), n_ctrl


def _ds_cook():
    rng = np.random.default_rng(1804)
    n, g = 14, 400
    mean = np.exp(rng.uniform(1.0, 7.0, g))
    mu = mean[None, :] * rng.uniform(0.7, 1.4, n)[:, None]
    disp = 0.05 + 1.0 / mean
    mu[7:, :30] *= 3
    x = _nb(rng, mu, np.broadcast_to(disp, mu.shape))
    rows = rng.integers(0, n, 25)
    cols = rng.choice(np.arange(40, g), 25, replace=False)
    x[rows, cols] = x[rows, cols] * 40 + 200
    # Gene 399: one sample carries all counts -> all zero after outlier replacement.
    x[:, 399] = 0
    x[3, 399] = 500
    return x, 7


def _capture_native():
    import sctidy._vendor.deseq2 as deseq2_pkg
    from sctidy._vendor.deseq2 import _core
    seen = []

    def spy(*args, **kwargs):
        out = _core.deseq2_wald(*args, **kwargs)
        seen.append(out)
        return out
    return seen, patch.object(deseq2_pkg, 'deseq2_wald', spy)


def _route(pb):
    from sctidy.stats.differential_expression import run_pseudobulk_de
    seen, spy = _capture_native()
    with spy, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        res = run_pseudobulk_de(pb, source='X', group='T', condition='condition', biological_unit='donor',
                                reference='control', contrast='treated', min_count=1, min_samples=1)
    return res, seen[0], caught


def _design_route(pb, with_batch):
    from sctidy.stats.pseudobulk_design import build_pseudobulk_design, run_pseudobulk_design_de
    refs = {'condition': 'control', 'batch': 'b1'} if with_batch else {'condition': 'control'}
    built = build_pseudobulk_design(pb.obs, condition='condition', biological_unit='donor',
                                    design_mode='independent', categorical_references=refs)
    design, cmap = built['design_matrix'], built['column_mapping']
    contrast = {c: float(t == 'condition') for c, t in zip(cmap['column'], cmap['term'])}
    seen, spy = _capture_native()
    with spy, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        res = run_pseudobulk_design_de(pb, source='X', group='T', condition='condition',
                                       biological_unit='donor', design_mode='independent', design=design,
                                       contrast=contrast, min_count=1, min_samples=1)
    return res, seen[0], caught


def _r(tmp_path, x, n_ctrl, batch=None):
    keep = (x >= 1).sum(axis=0) >= 1
    cd = pd.DataFrame({'condition': pd.Categorical(['control'] * n_ctrl + ['treated'] * (x.shape[0] - n_ctrl),
                                                   categories=['control', 'treated'])})
    design = '~ condition'
    if batch is not None:
        cd['batch'] = pd.Categorical(batch)
        design = '~ batch + condition'
    out = _oracle.run_r(R_DESEQ, inputs={'counts': np.ascontiguousarray(x[:, keep].T), 'coldata': cd,
                                         'design': design, 'coef': 'condition_treated_vs_control'},
                        packages=PKG, workdir=tmp_path).outputs
    return out['trend'], out['fit'], out['genes'], keep


def _cmp_trend(label, trend):
    """The native port's trend and the prior on DESeq2's own inputs equal DESeq2 (rtol 1e-10)."""
    bm = _oracle.to_float(trend['baseMean'])
    dg = _oracle.to_float(trend['dispGeneEst'])
    got = _core._fit_trend_r(_core.kernels(), bm, dg)
    assert got['type'] == 'parametric' and _oracle.unbox(trend['fitType']) == 'parametric'
    _oracle.compare(f'{label} trend coefficients', list(got['coefficients']),
                    _oracle.to_float(trend['coefs']), rtol=1e-10)
    fit = got['coefficients'][0] + got['coefficients'][1] / bm
    _oracle.compare(f'{label} dispFit', fit, _oracle.to_float(trend['dispFit']), rtol=1e-10)
    vl = D.var_log_disp_ests(dg, fit)
    _oracle.compare(f'{label} varLogDispEsts', vl, _oracle.to_float(trend['varLogDispEsts']), rtol=1e-10)
    m, p = int(_oracle.unbox(trend['m'])), int(_oracle.unbox(trend['p']))
    prior, rule = D.prior_variance(dg, fit, vl, m, p)
    _oracle.compare(f'{label} dispPriorVar', prior, _oracle.to_float(trend['dispPriorVar']), rtol=1e-10)
    return got, prior, rule


def _cmp_native(label, fit, genes, disp_map=False):
    """The route's native DESeq2 fit vs R DESeq2 final mcols (rtol 1e-10, NaN pattern equal)."""
    G = fit['genes']
    assert fit['trend']['type'] in ('parametric', 'local')
    names = [('dispGeneEst', G['disp_gene_est']), ('dispFit', G['disp_fit']), ('dispersion', G['dispersion'])]
    if disp_map:
        names.append(('dispMAP', G['disp_map']))
    for name, got in names:
        want = genes[name].to_numpy(dtype=float)
        got = np.asarray(got, dtype=float)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want), err_msg=f'{label} {name} NaN pattern')
        _oracle.compare(f'{label} {name}', got, want, rtol=1e-10, atol=0)


# ---------------------------------------------------------------------------
# R nmath random variates
# ---------------------------------------------------------------------------
R_RNG = r'''
set.seed(2); a <- rnorm(30000)
set.seed(2); b <- rexp(30000)
g <- list(); for (k in c(0.5, 1, 1.5, 3.5)) { set.seed(2); g[[length(g) + 1]] <- rgamma(20000, k, scale = 2) }
set.seed(2); m <- c(); for (df in c(1, 2, 3)) for (s in c(0, 0.04, 2.5)) m <- c(m, rchisq(10000, df), rnorm(10000, 0, sqrt(s)))
sctidy_out("rng", list(norm = a, exp = b, gamma = g, mix = m))
'''


@needs_r
@pytest.mark.parametrize('backend', ['python', 'numba'])
def test_r_random_variates_bitwise(tmp_path, backend):
    if backend == 'numba':
        pytest.importorskip('numba')
    out = _oracle.run_r(R_RNG, workdir=tmp_path).outputs['rng']
    s = D._RStream(2, backend)
    np.testing.assert_array_equal(s.rnorm(30000), out['norm'])
    s = D._RStream(2, backend)
    np.testing.assert_array_equal(s.rexp(30000), out['exp'])
    for a, want in zip([0.5, 1, 1.5, 3.5], out['gamma']):
        s = D._RStream(2, backend)
        np.testing.assert_array_equal(s.rgamma(20000, a, 2.0), want)
    s = D._RStream(2, backend)
    got = []
    for df in (1, 2, 3):
        for v in (0, 0.04, 2.5):
            got.extend(s.chisq_norm(10000, df, math.sqrt(v)))
    np.testing.assert_array_equal(np.concatenate(got), out['mix'])


# ---------------------------------------------------------------------------
# (a) PyDESeq2 alone falls back to the mean trend
# ---------------------------------------------------------------------------
@needs_r
@pytest.mark.xfail(reason='scipy 1.18.0 L-BFGS-B segfault in pydeseq2.dispersion_trend_gamma_glm on this data; scipy 1.15.2 works. Upstream issue, not scTidy bug.')
def test_a_parametric_trend_where_pydeseq2_falls_back(tmp_path):
    x, n_ctrl = _ds_pyfallback()
    pb = _adata(x, n_ctrl)
    keep = (x >= 1).sum(axis=0) >= 1
    if HAS_PYDESEQ2:
        # Stock PyDESeq2 0.5.4 (same counts; the former backend) switches to its mean trend here.
        from pydeseq2.dds import DeseqDataSet
        base = DeseqDataSet(counts=pd.DataFrame(x[:, keep], index=pb.obs_names),
                            metadata=pb.obs[['condition']], design='~condition', quiet=True,
                            size_factors_fit_type='poscounts')
        with warnings.catch_warnings(record=True):
            warnings.simplefilter('always')
            base.fit_size_factors()
            base.fit_genewise_dispersions()
            base.fit_dispersion_trend()
        assert base.uns['disp_function_type'] == 'mean'
    res, nat, caught = _route(pb)
    trend, fit, genes, keep_r = _r(tmp_path, x, n_ctrl)
    np.testing.assert_array_equal(keep_r, keep)
    _cmp_trend('(a)', trend)
    _cmp_native('(a)', nat, genes)
    # The native port's own gene-wise estimates give the R trend (formerly PyDESeq2's: recorded only).
    _oracle.compare('(a) route trend coefficients', list(res.attrs['dispersion_trend']['coefficients'].values()),
                    _oracle.to_float(trend['coefs']), rtol=1e-10)
    assert res.attrs['dispersion_trend']['type'] == 'parametric'
    assert res.attrs['dispersion_prior']['rule'] == 'mad'
    assert res.attrs['dispersion_rule'] == deseq2.DISPERSION_RULE
    assert not [w for w in caught if 'dispersion trend' in str(w.message)]


# ---------------------------------------------------------------------------
# (b) DESeq2's parametric fit fails -> DESeq2 fitType = "local" (locfit), ported
# ---------------------------------------------------------------------------
def _check_local(label, res, nat, caught, trend, fit, genes, keep):
    assert _oracle.unbox(trend['fitType']) == 'local' == _oracle.unbox(fit['fitType'])
    r_err = _oracle.unbox(trend['parametric_error'])
    dg = _oracle.to_float(trend['dispGeneEst'])
    # parametric failure detected identically on DESeq2's own trend inputs
    bm = _oracle.to_float(trend['baseMean'])
    tr = _core._fit_trend_r(_core.kernels(), bm, dg)
    assert tr['type'] == 'local' and tr['parametric_error'] == r_err == 'parametric dispersion fit failed'
    info = res.attrs['dispersion_trend']
    assert info['type'] == 'local' and info['deseq2_type'] == 'local' and info['requested'] == 'parametric'
    assert info['parametric_error'] == r_err and len(info['locfit']['xev']) >= 2
    assert res.attrs['dispersion_rule'] == deseq2.DISPERSION_RULE
    assert [w for w in caught if 'a local regression fit (locfit, fitType="local") was automatically substituted'
            in str(w.message)]
    assert not [w for w in caught if 'not ported' in str(w.message)]
    # the local trend on DESeq2's own trend inputs (estimateDispersions before any refit)
    _oracle.compare(f'{label} local dispFit on R inputs', _core.local_trend(tr['locfit'], bm),
                    _oracle.to_float(trend['dispFit']), rtol=1e-10)
    _oracle.compare(f'{label} varLogDispEsts', res.attrs['dispersion_prior']['var_log_disp_ests'],
                    _oracle.to_float(trend['varLogDispEsts']), rtol=1e-10)
    _oracle.compare(f'{label} dispPriorVar', res.attrs['dispersion_prior']['variance'],
                    _oracle.to_float(trend['dispPriorVar']), rtol=1e-10)
    _cmp_native(label, nat, genes, disp_map=True)
    _route_stats(label, res, genes, keep)


@needs_r
def test_b_parametric_failure_local_trend_matches_r(tmp_path):
    x, n_ctrl = _ds_local()
    pb = _adata(x, n_ctrl)
    res, nat, caught = _route(pb)
    trend, fit, genes, keep = _r(tmp_path, x, n_ctrl)
    _check_local('(b)', res, nat, caught, trend, fit, genes, keep)
    assert not nat['refit_genes']


@needs_r
def test_b_local_trend_with_cook_refit_matches_r(tmp_path):
    x, n_ctrl = _ds_local_cook()
    pb = _adata(x, n_ctrl)
    res, nat, caught = _route(pb)
    trend, fit, genes, keep = _r(tmp_path, x, n_ctrl)
    want = _oracle.to_float(fit['replace'])
    assert np.nansum(want) >= 5
    ok = ~np.isnan(want)
    np.testing.assert_array_equal(np.asarray(nat['genes']['replace'], dtype=float)[ok], want[ok])
    assert len(nat['refit_genes']) >= 5
    _check_local('(b) Cook refit', res, nat, caught, trend, fit, genes, keep)


# ---------------------------------------------------------------------------
# (c) residual df 2 and 3 (KL simulation) and 6 (MAD)
# ---------------------------------------------------------------------------
@needs_r
@pytest.mark.parametrize('n_ctrl,n_trt,seed,rule', [(2, 2, 1831, 'simulation'), (3, 2, 1832, 'simulation'),
                                                     (4, 4, 1833, 'mad')])
def test_c_prior_variance_by_residual_df(tmp_path, n_ctrl, n_trt, seed, rule):
    x, _ = _ds_df(n_ctrl, n_trt, seed)
    pb = _adata(x, n_ctrl)
    res, nat, caught = _route(pb)
    trend, fit, genes, keep = _r(tmp_path, x, n_ctrl)
    label = f'(c) m-p={n_ctrl + n_trt - 2}'
    got, prior, got_rule = _cmp_trend(label, trend)
    assert got_rule == rule == res.attrs['dispersion_prior']['rule']
    _oracle.compare(f'{label} route prior variance', res.attrs['dispersion_prior']['variance'], prior, rtol=1e-10)
    # final (MAP) dispersions: formerly PyDESeq2 (recorded only), now vs R
    _cmp_native(label, nat, genes)
    _route_stats(label, res, genes, keep)
    assert not [w for w in caught if 'poorly estimated by the MAD' in str(w.message)]


def test_kl_prior_variance_branches():
    with pytest.raises(ValueError, match='greater than minDisp'):
        D.prior_variance(np.full(5, 1e-8), np.ones(5), 0.5, 6, 2)
    dg = np.exp(np.random.default_rng(3).normal(0, 1, 300))
    assert D.prior_variance(dg, np.ones(300), 0.9, 2, 2) == (0.9, 'no_residual_df')
    v, rule = D.prior_variance(dg, np.ones(300), 0.9, 10, 2)
    assert rule == 'mad' and v == max(0.9 - D._trigamma(4.0), 0.25)
    a = D.kl_prior_variance(np.log(dg), 2, backend='python')
    b = D.kl_prior_variance(np.log(dg), 2)
    assert a == b and 0.25 <= a <= 8


# ---------------------------------------------------------------------------
# (d) Cook refit
# ---------------------------------------------------------------------------
@needs_r
def test_d_cook_refit(tmp_path):
    x, n_ctrl = _ds_cook()
    pb = _adata(x, n_ctrl)
    res, nat, caught = _route(pb)
    trend, fit, genes, keep = _r(tmp_path, x, n_ctrl)
    want = _oracle.to_float(fit['replace'])
    assert np.nansum(want) >= 5
    ok = ~np.isnan(want)
    np.testing.assert_array_equal(np.asarray(nat['genes']['replace'], dtype=float)[ok], want[ok])
    _cmp_trend('(d)', trend)
    _cmp_native('(d)', nat, genes)
    assert len(nat['refit_genes']) >= 5
    _route_stats('(d)', res, genes, keep)


# ---------------------------------------------------------------------------
# Route statistics vs R DESeq2
# ---------------------------------------------------------------------------
def _route_stats(label, res, genes, keep):
    """Route columns vs R results() (rtol 1e-10, NaN pattern equal; formerly PyDESeq2, recorded only)."""
    out = res.loc[keep].reset_index(drop=True)
    # R results() keep DESeq2 names; map them to the scTidy columns.
    genes = genes.rename(columns={'baseMean': 'base_mean', 'log2FoldChange': 'log2_fold_change',
                                  'pvalue': 'p_value', 'padj': 'fdr'})
    for name in ('base_mean', 'log2_fold_change', 'stat', 'p_value', 'fdr'):
        a = out[name].to_numpy(dtype=float)
        b = genes[name].to_numpy(dtype=float)
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b), err_msg=f'{label} {name} NaN pattern')
        # base_mean kept at its pre-batch-19 tolerance (rtol 1e-12)
        _oracle.compare(f'{label} {name}', a, b, rtol=1e-12 if name == 'base_mean' else 1e-10, atol=0)


@needs_r
def test_route_run_pseudobulk_de_vs_r(tmp_path):
    x, n_ctrl = _ds_df(5, 5, 1841)
    pb = _adata(x, n_ctrl)
    res, nat, _ = _route(pb)
    trend, fit, genes, keep = _r(tmp_path, x, n_ctrl)
    _cmp_trend('route', trend)
    _cmp_native('route', nat, genes)
    _route_stats('route run_pseudobulk_de', res, genes, keep)


@needs_r
def test_route_run_pseudobulk_design_de_vs_r(tmp_path):
    x, n_ctrl = _ds_df(5, 5, 1842)
    batch = ['b1', 'b2', 'b1', 'b2', 'b1', 'b2', 'b1', 'b2', 'b1', 'b2']
    pb = _adata(x, n_ctrl, batch=batch)
    res, nat, _ = _design_route(pb, with_batch=True)
    trend, fit, genes, keep = _r(tmp_path, x, n_ctrl, batch=batch)
    _cmp_trend('design route', trend)
    _cmp_native('design route', nat, genes)
    # Statistics: R DESeq(full = <the route's design matrix>) -- the builder orders the columns intercept,
    # condition, batch while ~ batch + condition gives intercept, batch, condition, and the IRLS result
    # depends on the column order at the 1e-10 level.
    from sctidy.stats.pseudobulk_design import build_pseudobulk_design
    design = build_pseudobulk_design(pb.obs, condition='condition', biological_unit='donor',
                                     design_mode='independent',
                                     categorical_references={'condition': 'control', 'batch': 'b1'})['design_matrix']
    vector = np.array([float(c == 'c0_0') for c in design.columns])
    assert list(design.columns) == ['intercept', 'c0_0', 'c1_0']
    want, _ = _deseq2_r.deseq2_r(x[:, keep], vector, 0.05, tmp_path / 'full', x=design.to_numpy(dtype=float))
    _route_stats('route run_pseudobulk_design_de', res, want, keep)
    assert res.attrs['dispersion_trend']['type'] == 'parametric'
    assert res.attrs['dispersion_rule'] == deseq2.DISPERSION_RULE


def test_local_trend_backends_identical():
    pytest.importorskip('numba')
    from sctidy._vendor.deseq2 import _core
    x, n_ctrl = _ds_local_cook()
    keep = (x >= 1).sum(axis=0) >= 1
    X = np.column_stack([np.ones(x.shape[0]), np.r_[np.zeros(n_ctrl), np.ones(x.shape[0] - n_ctrl)]])
    out = {}
    for backend in ('numba', 'python'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out[backend] = _core.deseq2_wald(x[:, keep].astype(float), X, np.array([0.0, 1.0]), 0.05,
                                             cooks_two_group_heuristic=True, backend=backend)
    a, b = out['numba'], out['python']
    assert a['trend']['type'] == 'local' and a['trend'] == b['trend'] and a['refit_genes']
    for key in ('disp_fit', 'disp_map', 'dispersion'):
        np.testing.assert_array_equal(a['genes'][key], b['genes'][key])
    for key in ('baseMean', 'log2FoldChange', 'lfcSE', 'stat', 'pvalue', 'padj'):
        np.testing.assert_array_equal(a['results'][key], b['results'][key])
