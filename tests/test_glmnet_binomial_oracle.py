'''Oracle tests for _glmnet_binomial against glmnet 5.2 fixtures (R 4.6.2; regenerated
2026-11-30, values identical to the earlier glmnet 4.1.10 / R 4.4.3 fixture).

Tolerances reflect glmnet's own convergence (its default thresh=1e-7); the
Python solver runs tighter (default thresh=1e-10 on its own scale). In the n<p
'wide' case the R solution sits ~1e-7 above the penalized optimum; the
near-separable folds amplify this into out-of-fold link differences at the end
of the path, so the last three wide cvm/cvsd values get a looser bound.
Fixtures come from benchmarks/glmnet_binomial/exporter.R.
'''
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sctidy._r import glmnet_binomial as gb

FIX = Path(__file__).resolve().parents[1] / 'tests' / 'fixtures' / 'glmnet_binomial' / 'fixture'
CASES = {'balanced': 0.5, 'lasso': 1.0, 'wide': 0.5}


def _load(name):
    d = pd.read_csv(FIX / f'{name}_data.tsv', sep='\t')
    x = d[[c for c in d.columns if c.startswith('R')]].to_numpy(float)
    return x, d['y'].to_numpy(float), d['w'].to_numpy(float), d['foldid'].to_numpy(int)


def _meta(name):
    return json.loads((FIX / f'{name}_meta.json').read_text())


@pytest.mark.parametrize('name', list(CASES))
def test_path_matches_glmnet(name):
    x, y, w, _ = _load(name)
    p = pd.read_csv(FIX / f'{name}_path.tsv', sep='\t')
    r = gb.fit_glmnet_binomial(x, y, w=w, alpha=CASES[name])
    assert len(r['lambda']) == len(p)
    assert np.allclose(r['lambda'], p['lambda'].to_numpy(), rtol=1e-12, atol=0)
    assert r['nulldev'] == pytest.approx(float(_meta(name)['nulldev']), rel=1e-10)
    ref = p[[c for c in p.columns if c.startswith('R')]].to_numpy(float)
    rel = np.abs(r['beta'].T - ref).max(1) / (np.abs(ref).max(1) + 1e-12)
    assert rel.max() < 5e-3
    assert np.abs(r['dev_ratio'] - p['dev_ratio'].to_numpy()).max() < 1e-4
    assert np.abs(r['intercept'] - p['a0'].to_numpy()).max() < 2e-2
    mismatch = int(((r['beta'] != 0).sum(0) != p['df'].to_numpy()).sum())
    assert mismatch <= (1 if name == 'wide' else 0)
    # glmnet fits the first data-derived lambda as the exact null model.
    assert not r['beta'][:, 0].any()
    assert r['converged'].all()


@pytest.mark.parametrize('name', list(CASES))
def test_cv_matches_cv_glmnet(name):
    x, y, w, fid = _load(name)
    cv = pd.read_csv(FIX / f'{name}_cv.tsv', sep='\t')
    co = pd.read_csv(FIX / f'{name}_coef.tsv', sep='\t')
    meta = _meta(name)
    r = gb.cv_glmnet_binomial(x, y, w=w, foldid=fid, alpha=CASES[name])
    assert len(r['lambda']) == len(cv)
    assert r['lambda_min'] == pytest.approx(float(meta['lambda_min']), rel=1e-12)
    assert r['lambda_1se'] == pytest.approx(float(meta['lambda_1se']), rel=1e-12)
    dm = np.abs(r['cvm'] - cv['cvm'].to_numpy())
    ds = np.abs(r['cvsd'] - cv['cvsd'].to_numpy())
    head = slice(0, len(cv) - 3) if name == 'wide' else slice(None)
    assert dm[head].max() < 2e-3
    assert ds[head].max() < 2e-3
    assert dm.max() < 0.05
    assert ds.max() < 0.02
    assert int((r['nzero'] != cv['nzero'].to_numpy()).sum()) <= (1 if name == 'wide' else 0)
    for key, col in (('coef_lambda_min', 'lambda_min'), ('coef_lambda_1se', 'lambda_1se')):
        ref = co[col].to_numpy(float)
        assert np.abs(r[key] - ref).max() < 1e-3 * max(1.0, np.abs(ref).max())


def test_lambda_max_uses_weighted_mean_for_unbalanced_response():
    rng = np.random.default_rng(3)
    x = rng.gamma(2, 0.05, size=(150, 5))
    y = (rng.random(150) < 0.15 + 8 * x[:, 0]).astype(float)
    assert abs(y.mean() - 0.5) > 0.1
    r = gb.fit_glmnet_binomial(x, y, alpha=0.7)
    assert not r['beta'][:, 0].any()
    assert r['beta'][:, 1].any()


def test_nonconvergence_is_reported_not_silent():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(40, 3))
    y = (rng.random(40) < 1 / (1 + np.exp(-x[:, 0]))).astype(float)
    with pytest.warns(RuntimeWarning, match='did not converge'):
        r = gb.fit_glmnet_binomial(x, y, alpha=0.5, nlam=3, thresh=0.0, max_passes=3)
    assert not r['converged'][1:].any()
