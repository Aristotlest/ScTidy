"""edgeR 5.0.0 estimateDisp and glmQLFit(legacy=TRUE) port (sctidy._vendor.edger).

(a) R oracle for the helpers: maximizeInterpolant, locfitByCol (degree 0),
    movingAverageByCol and .residDF.
(b) R oracle for DGEList -> [filterByExpr] -> normLibSizes (TMM) ->
    estimateDisp(design, robust) -> glmQLFit(legacy=TRUE, robust) ->
    glmQLFTest (Poisson bound active), compared quantity by quantity.

Synthetic data only; R runs in a temporary directory with --vanilla.
"""
from tests import _oracle
from tests import _paths
import json
import os
import zlib

import numpy as np
import pandas as pd
import pytest

from sctidy._vendor import edger
from sctidy._vendor.edger import dispersion as D
from sctidy._vendor.expression_filter import filter_by_expr
from sctidy._vendor.limma.utils import p_adjust
from sctidy._vendor.tmm import tmm_normalization

RSCRIPT = _paths.RSCRIPT
HAS_R = os.path.exists(RSCRIPT)
needs_r = pytest.mark.skipif(not HAS_R, reason=f'R reference Rscript missing: {RSCRIPT}')

RTOL = 1e-6


def _rscript(tmp_path, body, inputs):
    # The harness drops R_LIBS (as this test did) and returns doubles bitwise.
    out = _oracle.run_r(
        'suppressPackageStartupMessages({library(edgeR); library(jsonlite)})\n'
        'stopifnot(packageVersion("edgeR") == "5.0.0")\n'
        'f <- function(v) as.vector(v)\n'
        + body, inputs=inputs, packages={'edgeR': '5.0.0'}, workdir=tmp_path).outputs['out']
    # keep -> bool; every other quantity (incl. integer/logical ones) -> float, as before.
    return {k: (np.asarray(v, dtype=bool) if k == 'keep' else _oracle.to_float(v))
            for k, v in out.items()}


def _as_read_csv(a):
    # read.csv typed all-integral columns as integer under the former CSV transport;
    # as.matrix() then gave an integer matrix exactly when every column was integral.
    a = np.asarray(a, dtype=float)
    return a.astype(np.int64) if np.all(a == np.round(a)) else a


def _rel(got, want):
    got = np.broadcast_to(np.asarray(got, dtype=float), np.shape(want))
    assert np.array_equal(np.isnan(got), np.isnan(want))
    inf = np.isinf(want)
    assert np.array_equal(np.isinf(got), inf) and np.array_equal(got[inf], want[inf])
    ok = np.isfinite(want)
    diff = np.abs(got[ok] - want[ok])
    big = np.abs(want[ok]) >= 1e-6
    rel = float(np.max(diff[big] / np.abs(want[ok][big]))) if big.any() else 0.0
    return rel, float(diff.max()) if diff.size else 0.0


# ---------------------------------------------------------------------------
# (a) helpers
# ---------------------------------------------------------------------------
@needs_r
def test_helpers_match_edger(tmp_path):
    rng = np.random.default_rng(7)
    grid = np.linspace(-10, 10, 21)
    ll = -((grid[None, :] - rng.uniform(-9, 9, (60, 1))) ** 2) * rng.uniform(0.05, 2, (60, 1))
    ll = ll + rng.normal(0, 0.05, ll.shape)
    x = np.round(rng.normal(5, 2, 60), 1)            # ties in the covariate
    zero = rng.random((40, 7)) < 0.3
    zero[:3] = True
    design = np.column_stack([np.ones(7), [0, 0, 0, 1, 1, 1, 1], [0, 1, 0, 1, 0, 1, 0]])
    inputs = {name: _as_read_csv(arr) for name, arr in [('ll', ll), ('x', x[:, None]),
                                                        ('zero', zero.astype(float)), ('design', design)]}
    want = _rscript(tmp_path, '''
rd <- function(n) sctidy_in(n)
ll <- rd("ll"); x <- as.vector(rd("x")); zero <- rd("zero") == 1; design <- rd("design")
grid <- seq(-10, 10, length.out = 21)
sctidy_out("out", list(
  maxint = f(maximizeInterpolant(grid, ll)),
  locfit03 = f(locfitByCol(ll, x, span = 0.3, degree = 0)),
  locfit07 = f(locfitByCol(ll, x, span = 0.7, degree = 0)),
  locfit_default = f(locfitByCol(ll, x, span = chooseLowessSpan(nrow(ll)), degree = 0)),
  movave = f(movingAverageByCol(ll, width = 7)),
  movave_even = f(movingAverageByCol(ll, width = 6)),
  span = f(limma::chooseLowessSpan(60)),
  resid_df = f(edgeR:::.residDF(zero, design))))
''', inputs)
    got = {
        'maxint': D.maximize_interpolant(grid, ll),
        'locfit03': D.locfit_by_col(ll, x, span=0.3).ravel(order='F'),
        'locfit07': D.locfit_by_col(ll, x, span=0.7).ravel(order='F'),
        'locfit_default': D.locfit_by_col(ll, x, span=D.choose_lowess_span(60)).ravel(order='F'),
        'movave': D.moving_average_by_col(ll, width=7).ravel(order='F'),
        'movave_even': D.moving_average_by_col(ll, width=6).ravel(order='F'),
        'span': [D.choose_lowess_span(60)],
        'resid_df': D.resid_df(zero, design),
    }
    report = {k: _rel(got[k], want[k]) for k in want}
    _record('helpers', report)
    for k in want:      # observed deviations only; the criterion below is this test's own
        _oracle.record(f'helpers:{k}', np.broadcast_to(np.asarray(got[k], dtype=float), np.shape(want[k])),
                       want[k], rtol=RTOL, atol=1e-12,
                       passed=not (report[k][0] > RTOL and report[k][1] > 1e-12))
    bad = {k: v for k, v in report.items() if v[0] > RTOL and v[1] > 1e-12}
    assert not bad, bad


# ---------------------------------------------------------------------------
# (b) estimateDisp -> glmQLFit(legacy=TRUE) -> glmQLFTest
# ---------------------------------------------------------------------------
def _counts(seed, mean, size, zero_rows=0, low_rows=0, one_sided_rows=0):
    rng = np.random.default_rng(seed)
    n_lib = mean.shape[1]
    if size is None:
        counts = rng.poisson(mean).astype(float)
    else:
        counts = rng.negative_binomial(size, size / (size + mean)).astype(float)
    row = 0
    counts[row:row + zero_rows] = 0.0
    row += zero_rows
    counts[row:row + low_rows] = rng.poisson(0.3, (low_rows, n_lib))
    row += low_rows
    counts[row:row + one_sided_rows, : n_lib // 2] = 0.0
    return counts


def _scenario(name):
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    if name.startswith('two_group') or name.startswith('poisson'):
        cond = np.array([0, 0, 0, 1, 1, 1])
        design = np.column_stack([np.ones(6), cond])
        n = 400
        test = {'coef': 2}
    elif name.startswith('three_group'):
        lv = np.array(['a'] * 3 + ['b'] * 3 + ['c'] * 4)
        cond = (lv == 'c').astype(int)
        design = np.column_stack([np.ones(10), lv == 'b', lv == 'c']).astype(float)
        n = 500
        test = {'contrast': [0.0, -1.0, 1.0]}
    elif name.startswith('paired'):
        subjects = np.repeat(np.arange(4), 2)
        cond = np.tile([0, 1], 4)
        design = np.column_stack([np.ones(8)] + [subjects == s for s in (1, 2, 3)]
                                 + [cond]).astype(float)
        n = 350
        test = {'coef': 5}
    elif name.startswith('batch'):
        cond = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        batch = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        design = np.column_stack([np.ones(8), batch, cond]).astype(float)
        n = 300
        test = {'coef': 3}
    else:
        raise KeyError(name)
    base = rng.gamma(0.6, 80.0, n)
    eff = np.ones((n, design.shape[0]))
    eff[20:60, cond == 1] = 3.0
    eff = eff * rng.uniform(0.7, 1.4, design.shape[0])[None, :]
    size = None if name.startswith('poisson') else 4.0
    counts = _counts(zlib.crc32(name.encode()) % 1000, base[:, None] * eff, size,
                     zero_rows=5, low_rows=15, one_sided_rows=3)
    return counts, design, test


SCENARIOS = {
    # name: (filter, robust)
    'two_group': (True, False),
    'two_group_robust': (True, True),
    'two_group_raw': (False, False),      # all-zero, low-count and one-sided rows kept
    'two_group_raw_robust': (False, True),
    'poisson_raw': (False, True),         # near-zero dispersion: Poisson bound active
    'three_group_contrast': (True, False),
    'three_group_contrast_raw_robust': (False, True),
    'paired': (True, False),
    'paired_raw_robust': (False, True),
    'batch_raw': (False, False),
}


def _run_r(tmp_path, counts, design, test, filt, robust):
    inputs = {'counts': _as_read_csv(counts), 'design': _as_read_csv(design)}
    if 'contrast' in test:
        call = f'glmQLFTest(fit, contrast=c({",".join(map(repr, test["contrast"]))}))'
    else:
        call = f'glmQLFTest(fit, coef={test["coef"]})'
    rb = str(robust).upper()
    return _rscript(tmp_path, f'''
counts <- sctidy_in("counts")
design <- sctidy_in("design")
y <- DGEList(counts)
keep <- rep(TRUE, nrow(y))
if ({str(filt).upper()}) keep <- filterByExpr(y, design)
y <- y[keep, , keep.lib.sizes = FALSE]
y <- normLibSizes(y)
y <- estimateDisp(y, design, robust = {rb})
fit <- glmQLFit(y, design, robust = {rb}, legacy = TRUE)
res <- {call}
sctidy_out("out", list(keep = keep, norm_factors = f(y$samples$norm.factors),
  common = f(y$common.dispersion), trended = f(y$trended.dispersion),
  tagwise = f(y$tagwise.dispersion), prior_df_disp = f(y$prior.df), prior_n = f(y$prior.n),
  span = f(y$span), ave_log_cpm = f(y$AveLogCPM), deviance = f(fit$deviance),
  df_residual_zeros = f(fit$df.residual.zeros), s2_post = f(fit$s2.post),
  s2_prior = f(fit$s2.prior), df_prior = f(fit$df.prior), logFC = f(res$table$logFC),
  logCPM = f(res$table$logCPM), F = f(res$table$F), PValue = f(res$table$PValue),
  FDR = f(p.adjust(res$table$PValue, "BH")), df_total = f(res$df.total),
  below_bound = f(edgeR:::.isBelowPoissonBound(fit))))
''', inputs)


def _run_py(counts, design, test, filt, robust):
    frame = pd.DataFrame(counts, columns=[f's{i}' for i in range(counts.shape[1])],
                         index=[f'g{i}' for i in range(counts.shape[0])])
    keep = (filter_by_expr(frame, design=design).to_numpy() if filt
            else np.ones(counts.shape[0], dtype=bool))
    kept = frame.loc[keep].to_numpy()
    nf = tmm_normalization(frame.loc[keep], reference_sample=None)['norm_factors'].to_numpy()
    lib = kept.sum(axis=0)
    disp = edger.estimate_disp(kept, design, lib_size=lib, norm_factors=nf, robust=robust)
    fit = edger.glm_ql_fit_legacy(kept, design, dispersion=disp['trended_dispersion'],
                                  lib_size=lib, norm_factors=nf,
                                  ave_log_cpm_values=disp['ave_log_cpm'], robust=robust)
    if 'contrast' in test:
        res = edger.glm_ql_ftest(fit, contrast=np.asarray(test['contrast']))
    else:
        res = edger.glm_ql_ftest(fit, coef=test['coef'] - 1)
    tab = res['table']
    return {'keep': keep, 'norm_factors': nf, 'common': [disp['common_dispersion']],
            'trended': disp['trended_dispersion'], 'tagwise': disp['tagwise_dispersion'],
            'prior_df_disp': np.atleast_1d(disp['prior_df']),
            'prior_n': np.atleast_1d(disp['prior_n']), 'span': [disp['span']],
            'ave_log_cpm': disp['ave_log_cpm'], 'deviance': fit['deviance'],
            'df_residual_zeros': fit['df_residual_zeros'], 's2_post': fit['s2_post'],
            's2_prior': np.atleast_1d(fit['s2_prior']), 'df_prior': np.atleast_1d(fit['df_prior']),
            'logFC': tab['logFC'].to_numpy(), 'logCPM': tab['logCPM'].to_numpy(),
            'F': tab['F'].to_numpy(), 'PValue': tab['PValue'].to_numpy(),
            'FDR': p_adjust(tab['PValue'].to_numpy(), 'BH'),
            'df_total': np.atleast_1d(res['df_total']),
            'below_bound': edger.ql.is_below_poisson_bound(fit).astype(float)}


QUANTITIES = ['norm_factors', 'common', 'trended', 'tagwise', 'prior_df_disp', 'prior_n', 'span',
              'ave_log_cpm', 'deviance', 'df_residual_zeros', 's2_post', 's2_prior', 'df_prior',
              'logFC', 'logCPM', 'F', 'PValue', 'FDR', 'df_total', 'below_bound']
# Absolute floor for numerically-zero elements (deviances and F statistics of
# order 1e-10 from cancellation); p-values and FDR are compared relatively only.
ATOL = {name: 1e-7 for name in QUANTITIES}
ATOL.update(PValue=0.0, FDR=0.0, below_bound=0.0)


def _compare(got, want):
    assert got['keep'].tolist() == want['keep'].tolist()
    report, bad = {}, {}
    for name in QUANTITIES:
        w = want[name]
        g = np.broadcast_to(np.asarray(got[name], dtype=float), w.shape)
        assert np.array_equal(np.isnan(g), np.isnan(w)), name
        report[name] = _rel(g, w)
        ok = np.isfinite(w)
        diff = np.abs(g[ok] - w[ok])
        if np.any(diff > RTOL * np.abs(w[ok]) + ATOL[name]):
            bad[name] = report[name]
    return report, bad


def _assert_quantities(got, want):
    # Same criterion as _compare (|got - want| <= ATOL + RTOL * |want|, NaN/Inf positions equal).
    for name in QUANTITIES:
        w = want[name]
        g = np.broadcast_to(np.asarray(got[name], dtype=float), w.shape)
        _oracle.compare(name, g, w, rtol=RTOL, atol=ATOL[name])


def _record(name, report):
    path = os.environ.get('SCTIDY_EDGER_ORACLE_REPORT')
    if path:
        with open(path, 'a') as handle:
            handle.write(json.dumps({'scenario': f'estimate_disp:{name}', **report}) + '\n')


@needs_r
@pytest.mark.parametrize('name', list(SCENARIOS))
def test_estimate_disp_legacy_ql_matches_edger(tmp_path, name):
    counts, design, test = _scenario(name)
    filt, robust = SCENARIOS[name]
    want = _run_r(tmp_path, counts, design, test, filt, robust)
    got = _run_py(counts, design, test, filt, robust)
    report, bad = _compare(got, want)
    _record(name, report)
    _assert_quantities(got, want)
    assert not bad, bad
    if name == 'poisson_raw':
        assert want['below_bound'].sum() > 0


def test_estimate_disp_validation():
    counts = np.ones((10, 3))
    with pytest.raises(ValueError, match='No residual df'):
        edger.estimate_disp(counts, np.eye(3))
    with pytest.raises(ValueError, match='trend_method'):
        edger.estimate_disp(counts, np.ones((3, 1)), trend_method='loess')
    with pytest.raises(NotImplementedError):
        D.locfit_by_col(np.ones((5, 2)), np.arange(5.0), span=0.9, degree=1)


def test_legacy_fit_and_legacy_false_fit_are_distinct_paths():
    counts, design, _ = _scenario('two_group')
    disp = edger.estimate_disp(counts, design)
    legacy = edger.glm_ql_fit_legacy(counts, design, dispersion=disp['trended_dispersion'],
                                     ave_log_cpm_values=disp['ave_log_cpm'])
    assert 'df_residual_zeros' in legacy and 'average_ql_dispersion' not in legacy
    new = edger.glm_ql_fit(counts, design)
    assert 'df_residual_zeros' not in new
    # legacy=FALSE ignores poisson_bound, as in R
    a = edger.glm_ql_ftest(new)['table']
    b = edger.glm_ql_ftest(new, poisson_bound=False)['table']
    pd.testing.assert_frame_equal(a, b, check_exact=True)
