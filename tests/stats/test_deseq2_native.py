"""Native DESeq2 1.54.0 Wald port (``sctidy._vendor.deseq2``) against R DESeq2 1.54.0.

R oracles (DESeq2 1.54.0, r46 Rscript --vanilla, shared harness ``_oracle``), synthetic data only:

(pipeline)  ``deseq2_wald`` vs ``DESeq(test = "Wald", fitType = "parametric", sfType = "poscounts",
            betaPrior = FALSE, minReplicatesForReplace = 7, useT = FALSE, minmu = 0.5)`` +
            ``results(contrast = <numeric>, alpha = 0.1, independentFiltering = TRUE)`` on ten
            scenarios: two groups (m = 4, 6, 14), cell means (p = 2, 3), paired (p = 5), additive
            (p = 3) and a design formula ``~ cond`` (two-group Cook heuristic), with all-zero genes,
            dispersions at minDisp and maxDisp, MAP dispersion outliers, Cook outliers with and
            without replacement (m >= 7), genes all zero after replacement, a zero contrast group and
            genes for which IRLS does not converge and R's L-BFGS-B (``fitNbinomGLMsOptim``) takes over
            (forced-optim scenarios ``optim_paired_m8`` and ``optim_two_m14``).  Every per-gene
            quantity, Cook's distances, the filter threshold and the results columns agree with
            rtol 1e-10 (observed bitwise on the oracle machine) and the padj < alpha genes are identical.
(kernels)   the C++ kernels ``fitDisp``, ``fitDispGrid`` and ``fitBeta`` vs ``DESeq2:::`` (rtol 1e-10).
(trend)     ``parametricDispersionFit`` on 40-4,000 genes (R's BLAS ``ddot`` beyond 32 elements).
(backends)  the numba and plain-Python kernels give identical results.
(import)    the port and the route run with PyDESeq2 import blocked.
"""
import os
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pytest

from tests import _oracle
from tests import _paths

from sctidy._vendor import deseq2
from sctidy._vendor.deseq2 import _core

HAS_R = os.path.exists(_paths.RSCRIPT)
needs_r = pytest.mark.skipif(not HAS_R, reason=f'R reference Rscript missing: {_paths.RSCRIPT}')
PKG = {'DESeq2': '1.54.0'}
RTOL = 1e-10


def _nb(rng, mu, alpha):
    return rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mu))


def _make(name, x, contrast, seed, n=500, formula='', de_col=None, special=()):
    rng = np.random.default_rng(seed)
    m, p = x.shape
    sf = np.exp(rng.normal(0, 0.25, m))
    b0 = rng.uniform(-1, 8, n)
    B = np.zeros((n, p))
    B[:, 0] = b0
    if p > 1:
        B[:, 1:] = rng.normal(0, 0.3, (n, p - 1))
    if not np.all(x[:, 0] == 1):            # cell-means style: every column is a level mean
        B[:, 1:] += b0[:, None]
    de = rng.random(n) < 0.2
    col = de_col if de_col is not None else p - 1
    B[de, col] += rng.choice([-1, 1], de.sum()) * rng.uniform(1, 3, de.sum())
    mu = sf[None, :] * np.exp(B @ x.T)
    alpha = (0.04 + 2 / np.maximum(mu.mean(1), 1e-3)) * np.exp(rng.normal(0, 0.6, n))
    rows = [_nb(rng, mu, alpha[:, None]).astype(np.int64)]
    grp = x[:, 1] if formula else x[:, -1]
    for kind in special:
        if kind == 'allzero':
            rows.append(np.zeros((1, m), np.int64))
        elif kind == 'maxdisp':
            r = np.zeros(m, np.int64); r[-1] = 5000; rows.append(r[None])
        elif kind == 'mindisp':
            rows.append(np.round(300 * sf)[None].astype(np.int64))
        elif kind == 'optim':
            # all zero in one group, large in the others: coefficients run past |30| in IRLS
            r = np.where(grp == grp[0], 0, rng.integers(300, 900, m)); rows.append(r[None].astype(np.int64))
            r = np.where(grp == grp[0], 0, rng.integers(2, 9, m)); rows.append(r[None].astype(np.int64))
        elif kind == 'outlier':
            for j in (0, m // 2, m - 1):
                r = _nb(rng, 200 * sf, 0.05); r[j] = r[j] * 40 + 500; rows.append(r[None].astype(np.int64))
        elif kind == 'zero_after_replace':
            r = np.zeros(m, np.int64); r[1] = 1500; rows.append(r[None])
            r = np.zeros(m, np.int64); r[m - 2] = 800; rows.append(r[None])
        elif kind == 'dispoutlier':
            rows.append(_nb(rng, 400 * sf, 4.0)[None].astype(np.int64))
            rows.append(_nb(rng, 50 * sf, 6.0)[None].astype(np.int64))
        elif kind == 'heuristic':
            # one large count with >= 3 larger counts elsewhere is kept by the two-group heuristic
            r = _nb(rng, 100 * sf, 0.02); r[0] = 2000; r[3:] = 3000; rows.append(r[None].astype(np.int64))
            r = _nb(rng, 100 * sf, 0.02); r[1] = 4000; rows.append(r[None].astype(np.int64))
        elif kind == 'spikes':
            # one large count per gene and very over-dispersed genes: IRLS does not converge -> L-BFGS-B
            for j in range(m):
                r = np.zeros(m, np.int64); r[j] = rng.integers(300, 5000); rows.append(r[None])
            for _ in range(2 * m):
                rows.append(_nb(rng, 150 * sf, 9.0)[None].astype(np.int64))
        elif kind == 'contrast_zero':
            r = np.where(np.isin(np.argmax(x, 1), [0, 1]), 0, rng.integers(20, 90, m))
            rows.append(r[None].astype(np.int64))
    counts = np.vstack(rows).T.copy()
    return dict(name=name, x=x.astype(float), counts=counts, contrast=np.asarray(contrast, float),
                formula=formula, alpha=0.1)


def _g(m, k):
    return np.repeat(np.arange(k), m // k)


def _scenarios():
    S = []
    x = np.column_stack([np.ones(6), _g(6, 2)])
    S.append(_make('two_m6', x, [0, 1], 1, special=('allzero', 'maxdisp', 'mindisp', 'optim', 'outlier', 'dispoutlier')))
    x = np.column_stack([np.ones(14), _g(14, 2)])
    S.append(_make('two_m14_replace', x, [0, 1], 2, special=('allzero', 'maxdisp', 'mindisp', 'optim', 'outlier',
                                                              'zero_after_replace', 'dispoutlier')))
    x = np.column_stack([np.ones(4), _g(4, 2)])
    S.append(_make('two_m4_mp2', x, [0, 1], 3, special=('allzero', 'optim', 'mindisp')))
    gg = np.repeat(np.arange(3), 2)
    x = np.column_stack([(gg == j) * 1.0 for j in range(3)])
    S.append(_make('cellmeans_m6_mp3', x, [1, -1, 0], 4, de_col=0, special=('allzero', 'optim', 'contrast_zero')))
    d = np.repeat(np.arange(4), 2); c = np.tile([0, 1], 4)
    x = np.column_stack([np.ones(8)] + [(d == j) * 1.0 for j in range(1, 4)] + [c])
    S.append(_make('paired_m8_mp3', x, [0, 0, 0, 0, 1], 5, special=('allzero', 'optim', 'outlier')))
    bt = np.array([0, 1] * 5); c = np.repeat([0, 1], 5)
    x = np.column_stack([np.ones(10), bt, c])
    S.append(_make('additive_m10', x, [0, 0, 1], 6, special=('allzero', 'optim', 'outlier', 'dispoutlier')))
    gg = np.repeat(np.arange(2), 8)
    x = np.column_stack([(gg == j) * 1.0 for j in range(2)])
    S.append(_make('design_cellmeans_m16', x, [-1, 1], 7, de_col=1, special=('allzero', 'optim', 'outlier',
                                                                          'zero_after_replace')))
    x = np.column_stack([np.ones(6), _g(6, 2)])
    S.append(_make('formula_two_m6', x, [0, 1], 8, formula='~cond', special=('allzero', 'optim', 'outlier',
                                                                             'heuristic')))
    d = np.repeat(np.arange(4), 2); c = np.tile([0, 1], 4)
    x = np.column_stack([np.ones(8)] + [(d == j) * 1.0 for j in range(1, 4)] + [c])
    S.append(_make('optim_paired_m8', x, [0, 0, 0, 0, 1], 9, n=200, special=('optim',) * 15 + ('spikes', 'allzero')))
    x = np.column_stack([np.ones(14), _g(14, 2)])
    S.append(_make('optim_two_m14', x, [0, 1], 10, n=150, special=('spikes', 'outlier', 'zero_after_replace',
                                                                    'allzero')))
    return S


R_PIPELINE = r'''
suppressPackageStartupMessages(library(DESeq2))
out <- list()
for (nm in sctidy_in("names")) {
  C <- t(sctidy_in(paste0(nm, "__counts"))); storage.mode(C) <- "integer"
  X <- sctidy_in(paste0(nm, "__x")); colnames(X) <- paste0("c", seq_len(ncol(X)))
  con <- sctidy_in(paste0(nm, "__contrast")); fo <- sctidy_in(paste0(nm, "__formula"))
  rownames(C) <- paste0("g", seq_len(nrow(C))); colnames(C) <- paste0("s", seq_len(ncol(C)))
  if (nzchar(fo)) {
    cd <- data.frame(cond = factor(X[, 2]), row.names = colnames(C))
    dds <- DESeqDataSetFromMatrix(C, cd, design = as.formula(fo))
    dds <- DESeq(dds, test = "Wald", fitType = "parametric", sfType = "poscounts", betaPrior = FALSE,
                 minReplicatesForReplace = 7, useT = FALSE, minmu = 0.5, quiet = TRUE)
  } else {
    cd <- data.frame(row.names = colnames(C), dummy = rep(1, ncol(C)))
    dds <- DESeqDataSetFromMatrix(C, cd, design = ~ 1)
    dds <- DESeq(dds, full = X, test = "Wald", fitType = "parametric", sfType = "poscounts", betaPrior = FALSE,
                 minReplicatesForReplace = 7, useT = FALSE, minmu = 0.5, quiet = TRUE)
  }
  res <- results(dds, contrast = con, alpha = 0.1, independentFiltering = TRUE, pAdjustMethod = "BH")
  mc <- mcols(dds)
  cn <- names(mc)[grep("log2 fold change", mcols(mc)$description)]
  g <- function(k) if (k %in% names(mc)) as.numeric(mc[[k]]) else rep(NA_real_, nrow(dds))
  out[[nm]] <- list(sf = unname(sizeFactors(dds)),
    baseMean = g("baseMean"), baseVar = g("baseVar"), dispGeneEst = g("dispGeneEst"), dispGeneIter = g("dispGeneIter"),
    dispFit = g("dispFit"), dispMAP = g("dispMAP"), dispersion = g("dispersion"), dispIter = g("dispIter"),
    dispOutlier = g("dispOutlier"), replace = g("replace"), maxCooks = g("maxCooks"), betaIter = g("betaIter"),
    beta = unname(as.matrix(mc[, cn, drop = FALSE])), se = unname(as.matrix(mc[, paste0("SE_", cn), drop = FALSE])),
    cooks = unname(assays(dds)[["cooks"]]),
    res = list(baseMean = res$baseMean, log2FoldChange = res$log2FoldChange, lfcSE = res$lfcSE, stat = res$stat,
               pvalue = res$pvalue, padj = res$padj),
    filterThreshold = unname(metadata(res)$filterThreshold),
    fitType = attr(dispersionFunction(dds), "fitType"))
}
sctidy_out("res", out)
'''


@pytest.fixture(scope='module')
def pipeline(tmp_path_factory):
    if not HAS_R:
        pytest.skip(f'R reference Rscript missing: {_paths.RSCRIPT}')
    S = _scenarios()
    inp = {s['name'] + '__' + k: s[k] for s in S for k in ('counts', 'x', 'contrast', 'formula')}
    inp['names'] = np.array([s['name'] for s in S], dtype=object)
    out = _oracle.run_r(R_PIPELINE, inputs=inp, packages=PKG, workdir=tmp_path_factory.mktemp('deseq2_native'))
    return S, out.outputs['res']


def _fit(s, backend=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return _core.deseq2_wald(s['counts'], s['x'], s['contrast'], s['alpha'],
                                 cooks_two_group_heuristic=bool(s['formula']), backend=backend)


NAMES = ['two_m6', 'two_m14_replace', 'two_m4_mp2', 'cellmeans_m6_mp3', 'paired_m8_mp3', 'additive_m10',
         'design_cellmeans_m16', 'formula_two_m6', 'optim_paired_m8', 'optim_two_m14']


@needs_r
@pytest.mark.parametrize('index', range(len(NAMES)), ids=NAMES)
def test_pipeline_vs_r(pipeline, index):
    S, res = pipeline
    s = S[index]
    assert s['name'] == NAMES[index]
    r = res[s['name']]
    o = _fit(s)
    G = o['genes']
    label = s['name']
    fields = {'sf': o['size_factors'], 'baseMean': o['results']['baseMean'], 'baseVar': G['base_var'],
              'dispGeneEst': G['disp_gene_est'], 'dispGeneIter': G['disp_gene_iter'], 'dispFit': G['disp_fit'],
              'dispMAP': G['disp_map'], 'dispersion': G['dispersion'], 'dispIter': G['disp_iter'],
              'dispOutlier': G['disp_outlier'], 'replace': G['replace'], 'maxCooks': G['max_cooks'],
              'betaIter': G['beta_iter'], 'beta': G['beta'], 'se': G['beta_se'], 'cooks': G['cooks']}
    for key, got in fields.items():
        want = _oracle.to_float(r[key])
        got = np.asarray(got, dtype=float)
        if key in ('dispOutlier', 'replace'):
            ok = ~np.isnan(want)
            np.testing.assert_array_equal(got[ok], want[ok], err_msg=f'{label} {key}')
            continue
        _oracle.compare(f'{label} {key}', got.reshape(want.shape), want, rtol=RTOL)
    for key in ('baseMean', 'log2FoldChange', 'lfcSE', 'stat', 'pvalue', 'padj'):
        _oracle.compare(f'{label} results {key}', o['results'][key], _oracle.to_float(r['res'][key]), rtol=RTOL)
    _oracle.compare(f'{label} filterThreshold', o['filter']['filterThreshold'],
                    _oracle.to_float(r['filterThreshold']).ravel()[0], rtol=RTOL)
    assert o['trend']['type'] == _oracle.unbox(r['fitType']) == 'parametric'
    sel = set(np.flatnonzero(np.nan_to_num(o['results']['padj'], nan=2.0) < s['alpha']))
    sel_r = set(np.flatnonzero(np.nan_to_num(_oracle.to_float(r['res']['padj']), nan=2.0) < s['alpha']))
    assert sel == sel_r
    if s['name'].startswith('optim_'):
        # forced optim: L-BFGS-B rows in the gene-wise or Wald fits
        assert sum(len(v) for v in o['optim'].values()) >= 10


@needs_r
def test_forced_optim_rows_and_refit(pipeline):
    S, _ = pipeline
    counts = {}
    for s in S:
        o = _fit(s)
        for key, rows in o['optim'].items():
            counts[key] = counts.get(key, 0) + len(rows)
        if s['name'] == 'two_m14_replace':
            assert o['refit_genes'] and o['genes']['replace'].any()
    assert counts['gene_est'] >= 5 and counts['wald'] >= 40


R_KERNELS = r'''
suppressPackageStartupMessages(library(DESeq2))
out <- list()
for (nm in sctidy_in("names")) {
  c <- list(); for (kk in c("x","Y","MU","la0","pm","NF","b0","alpha","lam","con")) c[[kk]] <- sctidy_in(paste0(nm, "__", kk))
  Y <- c$Y; x <- c$x; W <- matrix(1, nrow(Y), ncol(Y))
  f1 <- DESeq2:::fitDisp(Y, x, c$MU, c$la0, rep(0, nrow(Y)), 1, log(1e-8)-1, 1, 1e-6, 100L, FALSE, W, FALSE, 1e-2, TRUE)
  f2 <- DESeq2:::fitDisp(Y, x, c$MU, c$la0, c$pm, 0.6, log(1e-8)-1, 1, 1e-6, 100L, TRUE, W, FALSE, 1e-2, TRUE)
  grid <- seq(from=log(1e-8), to=log(max(10, ncol(Y))), length.out=20)
  g1 <- DESeq2:::fitDispGrid(Y, x, c$MU, grid, rep(0, nrow(Y)), 1, FALSE, W, FALSE, 1e-2, TRUE)
  g2 <- DESeq2:::fitDispGrid(Y, x, c$MU, grid, c$pm, 0.6, TRUE, W, FALSE, 1e-2, TRUE)
  b1 <- DESeq2:::fitBeta(Y, x, c$NF, c$alpha, c$con, c$b0, c$lam, W, FALSE, 1e-8, 100L, TRUE, 0.5)
  out[[nm]] <- list(d1=f1$log_alpha, d1it=f1$iter, d2=f2$log_alpha, g1=g1$log_alpha, g2=g2$log_alpha,
    b1=b1$beta_mat, v1=b1$beta_var_mat, h1=b1$hat_diagonals, n1=b1$contrast_num, s1=b1$contrast_denom,
    it1=b1$iter, dv1=b1$deviance)
}
sctidy_out("res", out)
'''


@needs_r
def test_kernels_vs_r(tmp_path):
    import math
    rng = np.random.default_rng(7)
    cases = []
    for m in (4, 6, 8, 12):
        g = np.array([0, 1] * (m // 2), float)
        designs = [('int_m%d' % m, np.ones((m, 1))), ('grp_m%d' % m, np.column_stack([np.ones(m), g]))]
        if m >= 6:
            d = np.repeat(np.arange(m // 2), 2)
            designs.append(('pair_m%d' % m, np.column_stack([np.ones(m)] + [(d == j) * 1.0 for j in range(1, m // 2)] + [g])))
        for name, x in designs:
            n, p = 40, x.shape[1]
            sf = np.exp(rng.normal(0, 0.3, m))
            beta = np.column_stack([rng.uniform(0, 7, n)] + [rng.normal(0, 1, n) for _ in range(p - 1)])
            alpha = np.exp(rng.uniform(-6, 1, n))
            mu = sf[None, :] * np.exp(beta @ x.T)
            Y = rng.negative_binomial(1 / alpha[:, None], 1 / (1 + alpha[:, None] * mu)).astype(float)
            Y[0] = 0; Y[0, 0] = 1
            con = np.zeros(p); con[-1] = 1.0
            cases.append(dict(name=name, x=x, Y=Y, MU=np.maximum(mu * np.exp(rng.normal(0, 0.05, mu.shape)), 0.5),
                              la0=np.log(np.maximum(alpha * np.exp(rng.normal(0, 0.5, n)), 1e-8)),
                              pm=np.log(alpha) + rng.normal(0, 0.3, n), NF=np.tile(sf, (n, 1)),
                              b0=beta + rng.normal(0, 0.1, beta.shape), alpha=alpha, lam=np.full(p, 1e-6), con=con))
    keys = ('x', 'Y', 'MU', 'la0', 'pm', 'NF', 'b0', 'alpha', 'lam', 'con')
    inp = {c['name'] + '__' + k: c[k] for c in cases for k in keys}
    inp['names'] = np.array([c['name'] for c in cases], dtype=object)
    res = _oracle.run_r(R_KERNELS, inputs=inp, packages=PKG, workdir=tmp_path).outputs['res']
    K = _core.kernels()
    for c in cases:
        r = res[c['name']]
        Y, x, MU = c['Y'], c['x'], c['MU']
        zero = np.zeros(Y.shape[0])
        got = {}
        la, it, _, _ = K['fit_disp'](Y, x, MU, c['la0'], zero, 1.0, math.log(1e-8) - 1, 1.0, 1e-6, 100, False, True)
        got.update(d1=la, d1it=it)
        got['d2'] = K['fit_disp'](Y, x, MU, c['la0'], c['pm'], 0.6, math.log(1e-8) - 1, 1.0, 1e-6, 100, True, True)[0]
        grid = np.linspace(math.log(1e-8), math.log(max(10, Y.shape[1])), 20)
        got['g1'] = K['fit_disp_grid'](Y, x, MU, grid, zero, 1.0, False, True)
        got['g2'] = K['fit_disp_grid'](Y, x, MU, grid, c['pm'], 0.6, True, True)
        b, v, its, h, cn, cd, dv = K['fit_beta'](Y, x, c['NF'], c['alpha'], c['con'], c['b0'], c['lam'], 1e-8, 100,
                                                 True, 0.5)
        got.update(b1=b, v1=v, h1=h, n1=cn, s1=cd, it1=its, dv1=dv)
        for key, value in got.items():
            want = _oracle.to_float(r[key])
            _oracle.compare(f"{c['name']} {key}", np.asarray(value, dtype=float).reshape(want.shape), want, rtol=RTOL)


R_TREND = r'''
suppressPackageStartupMessages(library(DESeq2))
out <- list()
for (nm in sctidy_in("names")) {
  f <- DESeq2:::parametricDispersionFit(sctidy_in(paste0(nm, "__m")), sctidy_in(paste0(nm, "__d")))
  out[[nm]] <- unname(attr(f, "coefficients"))
}
sctidy_out("res", out)
'''


@needs_r
def test_parametric_trend_vs_r(tmp_path):
    rng = np.random.default_rng(1901)
    sets = {}
    for n in (40, 333, 1500, 4000):
        means = np.exp(rng.uniform(-1, 9, n))
        disps = (0.05 + 1.5 / means) * np.exp(rng.normal(0, 0.7, n))
        sets[f'n{n}'] = (means, disps)
    inp = {k + '__m': v[0] for k, v in sets.items()}
    inp.update({k + '__d': v[1] for k, v in sets.items()})
    inp['names'] = np.array(list(sets), dtype=object)
    res = _oracle.run_r(R_TREND, inputs=inp, packages=PKG, workdir=tmp_path).outputs['res']
    K = _core.kernels()
    for name, (means, disps) in sets.items():
        got = _core._parametric_dispersion_fit(K, means, disps)
        _oracle.compare(f'parametricDispersionFit {name}', list(got), _oracle.to_float(res[name]), rtol=RTOL)


def test_numba_and_python_backends_identical():
    pytest.importorskip('numba')
    for s in [_scenarios()[i] for i in (4, 8)]:
        a, b = _fit(s, 'numba'), _fit(s, 'python')
        for key in ('baseMean', 'log2FoldChange', 'lfcSE', 'stat', 'pvalue', 'padj'):
            np.testing.assert_array_equal(a['results'][key], b['results'][key])
        np.testing.assert_array_equal(a['genes']['cooks'], b['genes']['cooks'])
        assert a['optim'] == b['optim']


def test_package_constants():
    assert deseq2.VERSION == deseq2.__version__ == '1.54.0'
    assert 'sctidy._vendor.deseq2' in deseq2.BACKEND
    root = Path(deseq2.__file__).resolve().parent
    for name in ('LICENSE', 'NOTICE', 'SOURCE_MANIFEST.json'):
        assert (root / name).is_file()


def test_runs_without_pydeseq2():
    code = '''
import builtins, sys
original = builtins.__import__
def blocked(name, *args, **kwargs):
    if name.split('.')[0] == 'pydeseq2':
        raise ImportError('deliberately absent')
    return original(name, *args, **kwargs)
builtins.__import__ = blocked
import numpy as np
from sctidy._vendor import deseq2
rng = np.random.default_rng(3)
y = rng.negative_binomial(5, 0.1, size=(6, 50)).astype(float)
x = np.column_stack([np.ones(6), [0, 0, 0, 1, 1, 1]])
out = deseq2.deseq2_wald(y, x, np.array([0., 1.]), 0.05)
assert np.isfinite(out['results']['pvalue']).all()
assert not [m for m in sys.modules if m.split('.')[0] == 'pydeseq2']
'''
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    subprocess.run([sys.executable, '-B', '-c', code], env=env, check=True, capture_output=True, text=True)
