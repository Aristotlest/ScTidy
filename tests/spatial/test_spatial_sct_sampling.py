"""Real synthetic sampling and fitting; optional pinned R artifact comparisons."""
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy._kernels.sct_sampling import _select, _library_rng, _density_probabilities
from sctidy.spatial.sct import sctransform_v2, sctransform_glmgampoi
from tests import r_oracle_switch


def fixture():
    rng = np.random.default_rng(705)
    n, g = 32, 28
    z = np.linspace(-1, 1, n)
    mu = np.exp(np.linspace(.7, 3.5, g)[None, :] + z[:, None]*.5)
    y = rng.negative_binomial(2, 2/(2+mu))
    y = np.column_stack([y, np.ones(n), np.r_[3, np.zeros(n-1)], np.zeros(n)])
    return ad.AnnData(sparse.csr_matrix(y), obs=pd.DataFrame({'z': z}, index=[f'c{i}' for i in range(n)]),
                      var=pd.DataFrame(index=[f'g{i}' for i in range(g+3)]))


def run(a, method='v2', **kwargs):
    args = dict(source='X', library_column=None, covariates=[], random_seed=713, n_cells=23, n_genes=18)
    args.update(kwargs)
    if method == 'design':
        return sctransform_glmgampoi(a, predictors=['z'], **args)
    return sctransform_v2(a, **args)


def test_uniform_strategy_and_detection_order():
    a = fixture()
    rng = _library_rng(7, 'A')
    expected = rng.choice(a.n_obs, 23, replace=False)
    s = _select(a.X, 5, 23, 18, _library_rng(7, 'A'))
    np.testing.assert_array_equal(s['cells'], expected)
    assert not set(s['candidates']) & {28, 29, 30}
    assert np.all(s['sampled_detection'][s['genes']] >= 5)
    assert len(s['genes']) == 18
    assert not np.array_equal(s['genes'], _select(a.X, 5, 23, 18, _library_rng(8, 'A'))['genes'])
    again = _select(a.X, 5, 23, 18, _library_rng(7, 'A'))
    np.testing.assert_array_equal(s['genes'], again['genes'])


def test_probability_math_independent_direct_convolution():
    # Independent O(512^2) circular convolution, rather than the production FFT.
    x = np.r_[np.linspace(-1, 1, 22), [-.3, -.3, .2, .2]]
    bw = 1.06*min(np.std(x, ddof=1), (np.quantile(x, .75)-np.quantile(x, .25))/1.34)*len(x)**(-.2)
    lo, up = x.min()-7*bw, x.max()+7*bw
    t = (x-lo)/(up-lo)*511
    mass = np.zeros(1024)
    for pos in t:
        k = int(pos); mass[k] += (1-(pos-k))/len(x); mass[k+1] += (pos-k)/len(x)
    d = np.arange(1024)*(up-lo)/511
    d[513:] = -d[511:0:-1]
    kernel = np.exp(-.5*(d/bw)**2)/(np.sqrt(2*np.pi)*bw)
    conv = np.array([sum(mass[j]*kernel[(j-i)%1024] for j in np.flatnonzero(mass)) for i in range(512)])
    grid = np.linspace(x.min()-3*bw, x.max()+3*bw, 512)
    density = np.interp(grid, np.linspace(lo, up, 512), conv)
    w = 1/(np.interp(x, grid, density)+np.finfo(float).eps)
    np.testing.assert_allclose(_density_probabilities(x), w/w.sum(), rtol=2e-14, atol=1e-15)
    with pytest.raises(ValueError, match='not positive'):
        _density_probabilities(np.ones(9))


@pytest.mark.parametrize('budget', [None, 10000])
def test_all_and_above_available(budget):
    a = fixture(); s = _select(a.X, 5, budget, budget, _library_rng(3, 'A'))
    np.testing.assert_array_equal(s['cells'], np.arange(a.n_obs))
    np.testing.assert_array_equal(s['genes'], s['candidates'])


@pytest.mark.parametrize('name,value', [('n_cells', True), ('n_genes', False), ('n_cells', 0), ('n_genes', -2), ('n_cells', 3.5)])
def test_invalid_budget(name, value):
    with pytest.raises(ValueError, match=name):
        run(fixture(), **{name: value})


@pytest.mark.parametrize('seed', [True, False, -1, 2**32, 1.5, None])
def test_invalid_seed(seed):
    with pytest.raises(ValueError, match='seed'):
        run(fixture(), random_seed=seed)


def test_defaults_really_select_over_2000():
    # Selection only: no large fit and no resource-limit bypass.
    rng = np.random.default_rng(61)
    y = sparse.csr_matrix(rng.negative_binomial(.2, .2/(.2+np.linspace(.3, 4, 2051)), size=(2053, 2051)))
    s = _select(y, 5, 2000, 2000, _library_rng(71, 'pooled'))
    assert s['actual_cells'] == 2000 and s['actual_genes'] == 2000
    import inspect
    assert inspect.signature(sctransform_v2).parameters['n_cells'].default == 2000
    assert inspect.signature(sctransform_v2).parameters['n_genes'].default == 2000
    assert inspect.signature(sctransform_glmgampoi).parameters['n_cells'].default is None
    assert inspect.signature(sctransform_glmgampoi).parameters['n_genes'].default == 2000


@pytest.fixture(scope='module')
def fitted():
    a = fixture()
    return a, run(a), run(a, method='design')


def test_actual_fit_and_full_reference(fitted):
    a, offset, design = fitted
    for out, key, rank in [(offset, 'sct_v2', 1), (design, 'sct_glmgampoi', 3)]:
        m = out.uns[key]; d = m['diagnostics']['pooled']; s = d['sampling']
        assert s['actual_cells'] == 23 and s['actual_genes'] == 18 and s['active']
        assert out.layers['sct_residuals'].shape == a.shape
        assert np.isfinite(out.layers['sct_residuals'][:, :29]).all()
        assert np.isnan(out.layers['sct_residuals'][:, -2:]).all()
        assert np.isfinite(d['gene']['raw_parameters'][:, 0]).sum() == 18
        assert d['gene']['parameter_valid'].sum() == 29
        assert np.isnan(d['gene']['raw_parameters'][~np.isin(a.var_names, s['selected_gene_ids'])]).all()
        assert np.isfinite(out.layers['sct_residuals'][:, :29]).sum() == a.n_obs*29
        depth = np.asarray(a.X.sum(axis=1)).ravel()
        assert d['target_depth'] == pytest.approx(10**np.median(np.log10(depth)))
        if key == 'sct_glmgampoi':
            assert d['residual_df'] == 23-rank
            assert d['correction_reference'][-1] == pytest.approx(a.obs.z.median())
        np.testing.assert_array_equal(out.X.toarray(), a.X.toarray())
    np.testing.assert_array_equal(a.X.toarray(), fixture().X.toarray())


def test_reproducible_outputs_changed_seed_and_global_rng(fitted):
    a, expected, _ = fitted
    np.random.seed(394); state = np.random.get_state()
    same = run(a)
    after = np.random.get_state()
    assert state[0] == after[0] and state[2:] == after[2:]
    np.testing.assert_array_equal(state[1], after[1])
    np.testing.assert_array_equal(same.layers['sct_residuals'], expected.layers['sct_residuals'])
    changed = run(a, random_seed=714)
    assert not np.array_equal(changed.layers['sct_residuals'][:, :28], expected.layers['sct_residuals'][:, :28])
    assert not np.array_equal(changed.layers['sct_corrected'].toarray(), expected.layers['sct_corrected'].toarray())


def test_library_stream_and_axes():
    a = fixture(); s = _select(a.X, 5, 23, 18, _library_rng(713, 'A'))
    _select(a.X, 5, 23, 18, _library_rng(713, 'B'))
    t = _select(a.X, 5, 23, 18, _library_rng(713, 'A'))
    np.testing.assert_array_equal(s['cells'], t['cells'])
    np.testing.assert_array_equal(s['genes'], t['genes'])
    # Upstream random selection is positional; permutations need not retain IDs.
    rev = _select(a.X[::-1, ::-1], 5, 23, 18, _library_rng(713, 'A'))
    assert not np.array_equal(a.obs_names[s['cells']], a.obs_names[::-1][rev['cells']])


def test_actual_library_isolation_dense_axes_and_collision():
    a = fixture(); b = fixture(); b.obs_names = ['b'+v for v in b.obs_names]
    b.X = b.X*2
    both = ad.concat({'A': a, 'B': b}, label='library', index_unique=None)
    full = run(both, method='design', library_column='library')
    a.obs['library'] = 'A'
    single = run(a, method='design', library_column='library')
    np.testing.assert_allclose(full.layers['sct_residuals'][:a.n_obs], single.layers['sct_residuals'], equal_nan=True)
    np.testing.assert_array_equal(full.layers['sct_corrected'][:a.n_obs].toarray(), single.layers['sct_corrected'].toarray())
    dense = a.copy(); dense.X = dense.X.toarray()
    result = run(dense, method='design', library_column='library')
    np.testing.assert_array_equal(result.layers['sct_residuals'], single.layers['sct_residuals'])
    pd.testing.assert_index_equal(result.obs_names, a.obs_names)
    pd.testing.assert_index_equal(result.var_names, a.var_names)
    with pytest.raises(ValueError, match='already exists'):
        run(result, method='design', library_column='library')


def test_serialization(fitted, tmp_path):
    _, out, _ = fitted
    out.write_h5ad(tmp_path/'sampling.h5ad')
    restored = ad.read_h5ad(tmp_path/'sampling.h5ad')
    np.testing.assert_array_equal(restored.uns['sct_v2']['diagnostics']['pooled']['sampling']['selected_cell_ids'],
                                  out.uns['sct_v2']['diagnostics']['pooled']['sampling']['selected_cell_ids'])


def test_sampled_rank_before_fit(monkeypatch):
    from sctidy._kernels import sct_glmgampoi_pipeline as pipeline
    def forbidden(*args, **kwargs):
        raise AssertionError('fit must not start')
    monkeypatch.setattr(pipeline, '_fit_library_design', forbidden)
    a = fixture(); a.obs['rare'] = 0.
    cells = _select(a.X, 5, 23, 18, _library_rng(713, 'pooled'))['cells']
    outside = np.setdiff1d(np.arange(a.n_obs), cells)
    a.obs.iloc[outside[0], a.obs.columns.get_loc('rare')] = 1.
    with pytest.raises(ValueError, match='rank'):
        sctransform_glmgampoi(a, source='X', library_column=None, predictors=['rare'], covariates=[], random_seed=713, n_cells=23, n_genes=18)
    with pytest.raises(ValueError, match='sampled SCT'):
        run(a, n_cells=2)


def test_actual_r_probabilities_and_same_subset():
    root = r_oracle_switch.oracle_dir('SCT_SAMPLING_ORACLE')
    if root is None:
        pytest.skip('set SCT_SAMPLING_ORACLE to actual pinned R synthetic oracle '
                    '(or SCTIDY_RUN_R_ORACLES=1 for the pinned default)')
    p = Path(root); r = pd.read_csv(p/'r-probabilities.csv')
    np.testing.assert_allclose(_density_probabilities(r.x), r.probability, atol=1e-15, rtol=1e-13)
    a = ad.AnnData(sparse.csr_matrix(np.loadtxt(p/'counts.csv', delimiter=',').T), obs=pd.read_csv(p/'obs.csv', index_col=0))
    a.var_names = [f'g{i+1}' for i in range(a.n_vars)]
    for kind, prefix in [('v2', 'offset-default'), ('design', 'design-orthogonal-tight')]:
        out = run(a, method=kind, n_cells=29, n_genes=22)
        m = out.uns['sct_v2' if kind == 'v2' else 'sct_glmgampoi']; d = m['diagnostics']['pooled']
        ids = d['sampling']['selected_gene_ids']
        assert list(ids) == (p/'native-genes.txt').read_text().splitlines()
        assert list(d['sampling']['selected_cell_ids']) == (p/'native-cells.txt').read_text().splitlines()
        if os.environ.get('SCT_SAMPLING_SAVE_ARTIFACTS') == '1':
            out.write_h5ad(p/f'{kind}-native-synthetic.h5ad')
        raw = pd.read_csv(p/f'{prefix}-raw.csv', index_col=0)
        actual = d['gene']['raw_parameters'][a.var_names.get_indexer(raw.index)]
        if kind == 'v2':
            actual = np.column_stack([actual, np.full(len(actual), np.log(10))])
        assert np.array_equal(np.isfinite(actual), np.isfinite(raw))
        np.testing.assert_allclose(actual, raw, rtol=5e-4, atol=2e-5)
        reg = pd.read_csv(p/f'{prefix}-regularized.csv', index_col=0)
        idx = a.var_names.get_indexer(reg.index)
        np.testing.assert_allclose(m['models']['pooled'][idx, :-2], reg, rtol=5e-4, atol=2e-5)
        residual = pd.read_csv(p/f'{prefix}-residual.csv', index_col=0).T.to_numpy()
        residual = np.clip(residual, -np.sqrt(a.n_obs/30), np.sqrt(a.n_obs/30)); residual -= residual.mean(axis=0)
        np.testing.assert_allclose(out.layers['sct_residuals'][:, idx], residual, rtol=5e-4, atol=2e-5)
        np.testing.assert_array_equal(out.layers['sct_corrected'][:, idx].toarray(), pd.read_csv(p/f'{prefix}-corrected.csv', index_col=0).T)
