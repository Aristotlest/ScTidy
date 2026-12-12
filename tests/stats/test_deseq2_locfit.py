"""locfit 1.5-9.12 port on the DESeq2 ``localDispersionFit`` path (``sctidy._vendor.deseq2._locfit``).

R oracle (r46 Rscript --vanilla, locfit 1.5-9.12, shared harness ``_oracle``): for each synthetic case
``fit <- locfit(y ~ x, data = d, weights = w)`` with all other arguments at their defaults (DESeq2's call),
then ``predict(fit, data.frame(x = xnew))``.  Compared bitwise (``exact=True``, no tolerance): the tree
vertices ``fit$eva$xev``, the stored vertex values and derivatives ``fit$eva$coef[, 1:2]``, the vertex
bandwidths ``fit$eva$coef[, 10]``, the pseudo-vertex flags and parents ``fit$cell$s/lo/hi``, the parametric
component (``fit$eva$pc``: ``xbar`` and the global quadratic) and the predictions on a grid that extends
30% beyond the data range on both sides plus data points and the range ends.  Cases: unsorted data (general
``nbhd``: ``kordstat`` bandwidth), sorted data (``nbhd1``), ties (unsorted and sorted), heavy ties at one
value (60 of 90), n = 1, 3, 4, 5, 7 (zero-bandwidth tree split rule, singular local designs), a wide and a narrow
(1e-6) range, clustered data (deep tree) and a DESeq2-like log dispersion/log mean set of 3000 genes; R's
error ``newsplit: out of vertex space`` is reproduced for n = 2 and for 80 of 90 points tied at the
minimum (zero bandwidth at a vertex).  Pseudo-vertices (``exvvalpv``) are ported but cannot occur for one
predictor (a split needs ``le > cut * hmin``, a pseudo-vertex ``le < cut * hmin``).  Both kernel backends (Python, numba)
give identical fits.  Synthetic data only.
"""
from tests import _oracle
from tests import _paths
import os
import warnings

import numpy as np
import pytest

from sctidy._vendor.deseq2 import _locfit as L

RSCRIPT = _paths.RSCRIPT
HAS_R = os.path.exists(RSCRIPT)
needs_r = pytest.mark.skipif(not HAS_R, reason=f'R reference Rscript missing: {RSCRIPT}')
PKG = {'locfit': '1.5.9.12'}       # as.character(packageVersion("locfit")) of locfit 1.5-9.12

R_LOCFIT = r'''
suppressPackageStartupMessages(library(locfit))
cs <- sctidy_in("cases")
res <- list()
for (nm in names(cs)) {
  cc <- cs[[nm]]
  d <- data.frame(y = as.numeric(cc$y), x = as.numeric(cc$x))
  w <- as.numeric(cc$w)
  warn <- character(0)
  r <- tryCatch({
    fit <- withCallingHandlers(locfit(y ~ x, data = d, weights = w),
      warning = function(wn) { warn <<- c(warn, conditionMessage(wn)); invokeRestart("muffleWarning") })
    list(xev = as.numeric(fit$eva$xev), coef = as.numeric(fit$eva$coef[, 1]),
         deriv = as.numeric(fit$eva$coef[, 2]), h = as.numeric(fit$eva$coef[, 10]),
         s = as.integer(fit$cell$s), lo = as.integer(fit$cell$lo), hi = as.integer(fit$cell$hi),
         pc = as.numeric(fit$eva$pc[1:4]), nv = as.integer(fit$nvc["nv"]),
         pred = as.numeric(predict(fit, data.frame(x = as.numeric(cc$xnew)))))
  }, error = function(e) list(error = conditionMessage(e)))
  r$warnings <- warn
  res[[nm]] <- r
}
sctidy_out("res", res)
'''


def _cases():
    r = np.random.default_rng(2301)
    out = {}
    n = 200
    x = r.uniform(0, 10, n)
    out['unsorted'] = (x, np.sin(x) + r.normal(0, .3, n), r.uniform(1, 100, n))
    xs = np.sort(r.uniform(0, 10, n))
    out['sorted'] = (xs, np.cos(xs) + r.normal(0, .3, n), r.uniform(1, 100, n))
    xt = np.round(r.uniform(0, 3, 120), 1)
    out['ties'] = (xt, xt ** 2 + r.normal(0, .5, 120), r.uniform(.5, 5, 120))
    xts = np.sort(np.round(r.uniform(0, 3, 120), 1))
    out['ties_sorted'] = (xts, xts + r.normal(0, .5, 120), r.uniform(.5, 5, 120))
    xh = np.concatenate([np.zeros(60), r.uniform(0, 5, 30)])
    r.shuffle(xh)
    out['tie_block'] = (xh, r.normal(0, 1, 90), r.uniform(1, 3, 90))
    xh = np.concatenate([np.zeros(80), r.uniform(0, 5, 10)])
    r.shuffle(xh)
    out['heavy_ties'] = (xh, r.normal(0, 1, 90), r.uniform(1, 3, 90))
    for m in (1, 2, 3, 4, 5, 7):
        out[f'n{m}'] = (r.uniform(0, 1, m), r.normal(0, 1, m), r.uniform(1, 2, m))
    xw = r.uniform(-50, 50, 150)
    out['wide'] = (xw, 0.01 * xw ** 2 + r.normal(0, 3, 150), r.uniform(1, 10, 150))
    out['narrow'] = (1 + r.uniform(0, 1e-6, 80), r.normal(0, 1, 80), r.uniform(1, 10, 80))
    xc = np.concatenate([r.uniform(0, 1, 200), r.uniform(9, 10, 5)])
    out['clustered'] = (xc, r.normal(0, 1, 205), r.uniform(1, 2, 205))
    mu = np.exp(r.normal(3, 2, 3000))
    disp = 0.002 * mu ** 0.6 * np.exp(r.normal(0, .5, 3000))
    out['deseq_like'] = (np.log(mu), np.log(disp), mu)
    full = {}
    for key, (x, y, w) in out.items():
        lo, hi = float(np.min(x)), float(np.max(x))
        span = hi - lo if hi > lo else 1.0
        xnew = np.concatenate([np.linspace(lo - 0.3 * span, hi + 0.3 * span, 61), x[:25], [lo, hi]])
        full[key] = {'x': np.asarray(x, float), 'y': np.asarray(y, float), 'w': np.asarray(w, float),
                     'xnew': xnew}
    return full


CASES = _cases()


@pytest.fixture(scope='module')
def r_fits(tmp_path_factory):
    return _oracle.run_r(R_LOCFIT, inputs={'cases': CASES}, packages=PKG,
                         workdir=tmp_path_factory.mktemp('locfit')).outputs['res']


def _vec(v):
    return np.atleast_1d(np.asarray(v))


@needs_r
@pytest.mark.parametrize('case', list(CASES))
def test_locfit_fit_and_predict_bitwise_vs_r(r_fits, case):
    c = CASES[case]
    want = r_fits[case]
    if 'error' in want:
        with pytest.raises(L.LocfitError, match='newsplit: out of vertex space'):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                L.locfit_fit(c['x'], c['y'], c['w'])
        assert _oracle.unbox(want['error']) == 'newsplit: out of vertex space'
        return
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fit = L.locfit_fit(c['x'], c['y'], c['w'])
    nv = int(_oracle.unbox(want['nv']))
    assert len(fit['xev']) == nv
    for label, got, key in [('xev', fit['xev'], 'xev'), ('vertex value', fit['coef'], 'coef'),
                            ('vertex derivative', fit['deriv'], 'deriv'), ('bandwidth', fit['h'], 'h')]:
        _oracle.compare(f'{case} {label}', np.asarray(got, float), _vec(want[key])[:nv], exact=True)
    np.testing.assert_array_equal(fit['pseudo_vertex'], _vec(want['s'])[:nv])
    np.testing.assert_array_equal(fit['lo'][2:], _vec(want['lo'])[2:nv])
    np.testing.assert_array_equal(fit['hi'][2:], _vec(want['hi'])[2:nv])
    _oracle.compare(f'{case} parametric component', [fit['xbar']] + list(fit['parametric_coef']),
                    _vec(want['pc']), exact=True)
    pred = L.locfit_predict(fit, c['xnew'])
    _oracle.compare(f'{case} predict', pred, _vec(want['pred']), exact=True)
    # locfit's own warnings on this path (R also warns from the unported variance summary 'ressumm')
    r_warn = [str(w) for w in _vec(want['warnings']) if not str(w).startswith('Estimated rdf')]
    assert [str(w.message) for w in caught] == r_warn


def test_backends_identical():
    numba = pytest.importorskip('numba')
    K = L.build(numba.njit(cache=False))
    for case, c in CASES.items():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if case in ('n2', 'heavy_ties'):
                for kernels in (None, K):
                    with pytest.raises(L.LocfitError, match='out of vertex space'):
                        L.locfit_fit(c['x'], c['y'], c['w'], kernels)
                continue
            a = L.locfit_fit(c['x'], c['y'], c['w'])
            b = L.locfit_fit(c['x'], c['y'], c['w'], K)
        assert a == b, case


def test_local_dispersion_fit_branches():
    assert L.local_dispersion_fit([1.0, 2.0], [1e-9, 5e-8], 1e-8) is None    # all < 10 * minDisp
    c = CASES['deseq_like']
    mu, disp = c['w'], np.exp(c['y'])
    disp[:5] = 5e-8                                                         # dropped (< 10 * minDisp)
    fit = L.local_dispersion_fit(mu, disp, 1e-8)
    keep = disp >= 1e-7
    assert fit == L.locfit_fit(np.log(mu[keep]), np.log(disp[keep]), mu[keep])
    with pytest.raises(L.LocfitError, match='fewer than one row'):
        L.locfit_fit(np.array([]), np.array([]), np.array([]))
