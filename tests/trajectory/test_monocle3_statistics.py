import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from anndata import AnnData
from sctidy.trajectory.monocle3_graph_test import (
    run_monocle3_graph_test,
    compute_monocle3_graph_weights,
    compute_monocle3_spatial_statistic,
)
from sctidy.trajectory.monocle3_models import (
    fit_monocle3_models,
    get_monocle3_coefficient_table,
    compare_monocle3_models,
    evaluate_monocle3_fits,
    predict_monocle3_models,
)
from sctidy.trajectory.monocle3_gene_modules import (
    aggregate_monocle3_gene_expression,
    find_monocle3_gene_modules,
)


def fixture(n=80, p=24):
    rng = np.random.default_rng(145)
    x = np.linspace(-1, 1, n)
    sf = np.exp(rng.normal(0, .2, n))
    counts = rng.poisson(sf[:, None]*np.exp(1+x[:, None]*np.linspace(-1, 1, p)))
    a = AnnData(sparse.csr_matrix(counts), obs=pd.DataFrame({'x': x, 'group': pd.Categorical(np.where(x > 0, 'b', 'a')),
        'monocle3_size_factor': sf}, index=[f'bc{i}' for i in range(n)]),
        var=pd.DataFrame({'symbol': [f's{i}' for i in range(p)]}, index=[f'g{i}' for i in range(p)]))
    a.layers['counts'] = a.X.copy()
    a.obsm['X_line'] = np.c_[x, x*x]
    a.uns['nested'] = {'labels': ['preserve']}
    return a


def test_graph_failures_bh_and_isolates():
    a = fixture()
    counts = a.layers['counts'].astype(float).tolil()
    counts[:, 0] = 0
    counts[0, 1] = np.nan
    a.layers['counts'] = counts.tocsr()
    w = compute_monocle3_graph_weights(a, reduction='line', k=5)
    np.testing.assert_allclose(np.asarray(w.sum(1)).ravel(), 1)
    out = run_monocle3_graph_test(a, source='layer:counts', reduction='line', k=5)
    assert out.loc['g0', 'reason'] == 'constant_expression'
    assert out.loc['g1', 'reason'] == 'nonfinite_expression'
    assert out.loc[['g0', 'g1'], 'fdr'].isna().all()
    assert out.index.equals(a.var_names) and 'symbol' in out
    from statsmodels.stats.multitest import multipletests
    valid = out.status == 'OK'
    np.testing.assert_allclose(out.loc[valid, 'fdr'], multipletests(out.loc[valid, 'p_value'], method='fdr_bh')[1])
    for method in ('Moran_I', 'Geary_C'):
        assert compute_monocle3_spatial_statistic(np.ones(8), sparse.eye(8, k=1), method=method)['status'] == 'FAIL'
        assert compute_monocle3_spatial_statistic(np.arange(3), sparse.csr_matrix((3, 3)), method=method)['status'] == 'FAIL'
    # Incoming links to a zero-outdegree row: effective n != total N != S0.
    w = sparse.csr_matrix(([2., 1., 1., 1., 1.], ([0, 1, 2, 3, 4], [1, 2, 3, 4, 5])), shape=(6, 6))
    y = np.array([1., 4., 2., 7., 3., 8.]); z = y-y.mean()
    result = compute_monocle3_spatial_statistic(y, w)
    np.testing.assert_allclose(result['estimate'], 5/6*(z@(w@z))/(z@z))
    assert result['n_effective'] == 5


def test_principal_graph_mask():
    a = fixture(12, 6)
    a.uns['monocle3_graph'] = dict(embedding=pd.DataFrame(a.obsm['X_line'], index=a.obs_names),
        closest_node=pd.Series(['A']*6+['B']*6, index=a.obs_names),
        edges=pd.DataFrame(columns=['source', 'target']))
    w = compute_monocle3_graph_weights(a, reduction='line', neighbor_graph='principal_graph', k=4)
    assert w[:6, 6:].nnz == 0 and w[6:, :6].nnz == 0
    assert np.allclose(np.asarray(w.sum(1)).ravel(), 1)


@pytest.mark.parametrize('family', ['poisson', 'quasipoisson', 'gaussian', 'binomial', 'negbinomial'])
def test_models(family):
    a = fixture()
    if family == 'binomial':
        a.layers['counts'] = sparse.csr_matrix((a.layers['counts'].toarray() > 3).astype(float))
    kw = dict(source='layer:counts', expression_family=family, nb_size=3 if family == 'negbinomial' else None)
    full = fit_monocle3_models(a, '~ x + C(group)', **kw)
    reduced = fit_monocle3_models(a, '~ 1', **kw)
    assert (full['table'].status == 'OK').sum() > 15
    coef = get_monocle3_coefficient_table(full)
    assert coef.fdr.notna().any()
    comp = compare_monocle3_models(full, reduced)
    assert (comp.status == 'OK').sum() > 15
    assert set(comp.loc[comp.status == 'OK', 'test']) == ({'F'} if family in ('gaussian', 'quasipoisson') else {'LRT'})
    pred = predict_monocle3_models(full)
    assert pred.index.equals(a.obs_names) and pred.columns.equals(a.var_names)
    new = a.obs.iloc[::4].copy()
    fresh = predict_monocle3_models(full, new, offset=full['offset'].loc[new.index])
    np.testing.assert_allclose(fresh, pred.loc[new.index], equal_nan=True)
    if family == 'quasipoisson':
        assert evaluate_monocle3_fits(full).log_likelihood.isna().all()
        assert evaluate_monocle3_fits(full).AIC.isna().all()
    assert a.uns['nested']['labels'] == ['preserve']


def test_model_boundaries():
    a = fixture()
    counts = a.layers['counts'].astype(float).tolil(); counts[:, 0] = 0
    counts[1, 1] = np.nan; a.layers['counts'] = counts.tocsr()
    fit = fit_monocle3_models(a, '~ x', source='layer:counts')
    assert fit['table'].loc[['g0', 'g1'], 'status'].eq('FAIL').all()
    assert predict_monocle3_models(fit)[['g0', 'g1']].isna().all().all()
    with pytest.raises(NotImplementedError):
        fit_monocle3_models(a, '~ x', source='layer:counts', expression_family='mixed-negbinomial')
    with pytest.raises(ValueError):
        fit_monocle3_models(a, '~ x', source='layer:counts', expression_family='negbinomial', nb_size=-1)
    with pytest.raises(ValueError):
        fit_monocle3_models(a, '~ x + offset(x)', source='layer:counts')
    with pytest.raises(ValueError):
        fit_monocle3_models(a, '~ x + x', source='layer:counts', offset=pd.Series([0]))
    b = fixture()
    xfit = fit_monocle3_models(b, '~ x', source='layer:counts')
    gfit = fit_monocle3_models(b, '~ C(group)', source='layer:counts')
    with pytest.raises(ValueError):
        compare_monocle3_models(xfit, gfit)
    new = b.obs.iloc[:2].copy(); new['group'] = 'unseen'
    cats = fit_monocle3_models(b, '~ C(group)', source='layer:counts')
    with pytest.raises(Exception):
        predict_monocle3_models(cats, new, offset=pd.Series(0., index=new.index))


def test_frozen_splines_offsets_and_local_separation():
    a = fixture()
    extra = pd.Series(np.linspace(-.1, .1, a.n_obs), index=a.obs_names)
    fit = fit_monocle3_models(a, '~ ns(x, df=3)', source='layer:counts', offset=extra)
    new = a.obs.iloc[1::7].copy()
    pred = predict_monocle3_models(fit, new, offset=fit['offset'].loc[new.index])
    np.testing.assert_allclose(pred, predict_monocle3_models(fit).loc[new.index], equal_nan=True)
    bad = new.copy(); bad['x'] = 100.
    with pytest.raises(Exception):
        predict_monocle3_models(fit, bad, offset=fit['offset'].loc[new.index])
    reduced = fit_monocle3_models(a, '~ 1', source='layer:counts')
    with pytest.raises(ValueError):
        compare_monocle3_models(fit, reduced)
    data = (a.layers['counts'].toarray() > 3).astype(float)
    data[:, 0] = (a.obs.x > 0).to_numpy()
    a.layers['binary'] = sparse.csr_matrix(data)
    binary = fit_monocle3_models(a, '~ x', source='layer:binary', expression_family='binomial')
    assert binary['table'].loc['g0', 'reason'] == 'complete_or_quasi_separation'
    assert binary['table'].status.eq('OK').sum() > 10
    coef = get_monocle3_coefficient_table(binary)
    assert coef.loc[coef.gene_id == 'g0', 'fdr'].isna().all()
    missing = fixture(); missing.obs.loc[missing.obs_names[0], 'x'] = np.nan
    with pytest.raises(Exception):
        fit_monocle3_models(missing, '~ x', source='layer:counts')


def test_aggregation_sparse_and_support():
    a = fixture()
    gg = pd.Series(np.repeat(['m1', 'm2'], 12), index=a.var_names)
    cg = pd.Series(np.repeat(['c1', 'c2'], 40), index=a.obs_names)
    out = aggregate_monocle3_gene_expression(a, gg, cg, source='layer:counts', pseudocount=.3, scale_agg_values=False)
    y = np.log10(a.layers['counts'].toarray()/a.obs.monocle3_size_factor.to_numpy()[:, None]+.3)
    expected = np.array([[y[:40, :12].sum(axis=1).mean(), y[40:, :12].sum(axis=1).mean()],
                         [y[:40, 12:].sum(axis=1).mean(), y[40:, 12:].sum(axis=1).mean()]])
    np.testing.assert_allclose(out['expression'], expected)
    assert out['gene_support'].tolist() == [12, 12] and out['cell_support'].tolist() == [40, 40]
    with pytest.raises(MemoryError):
        aggregate_monocle3_gene_expression(a, gg, cg, source='layer:counts', max_dense_bytes=1)
    bad = pd.concat([gg, gg.iloc[:1]])
    with pytest.raises(ValueError):
        aggregate_monocle3_gene_expression(a, bad, cg, source='layer:counts')


def test_aggregate_matches_r_aggregate_gene_expression():
    # Reference: monocle3 1.4.27 aggregate_gene_expression(cds, ..., scale_agg_values = FALSE)
    # (normalized_counts: log10(count / Size_Factor + 1)); same Poisson(1.5) 30 x 8 counts.
    import scipy.sparse as sp
    import anndata as ad
    x = np.random.default_rng(3).poisson(1.5, (30, 8)).astype(float)
    a = ad.AnnData(sp.csr_matrix(x))
    a.obs_names = [f'c{i}' for i in range(30)]
    a.var_names = [f'g{i}' for i in range(8)]
    a.layers['counts'] = a.X.copy()
    sf = x.sum(1)
    a.obs['monocle3_size_factor'] = sf/np.exp(np.mean(np.log(sf)))
    gg = pd.Series(['m1']*3 + ['m2']*3 + ['m3']*2, index=a.var_names)
    cg = pd.Series(np.repeat(['A', 'B', 'C'], 10), index=a.obs_names)
    out = aggregate_monocle3_gene_expression(a, gg, cg, source='layer:counts', scale_agg_values=False)
    r = [[1.041432152471, 1.146641202724, 0.779710640638],
         [1.037771617309, 0.928836230131, 1.128488372084],
         [0.640662199189, 0.594565447232, 0.644137769822]]
    np.testing.assert_allclose(out['expression'].loc[['m1', 'm2', 'm3'], ['A', 'B', 'C']], r, rtol=1e-10)


def test_linear_end_to_end():
    from sctidy.trajectory.monocle3_preprocessing import preprocess_monocle3_cds, reduce_monocle3_dimension
    from sctidy.trajectory.monocle3_clustering import cluster_monocle3_cells
    from sctidy.trajectory.monocle3_trajectory import (
        learn_monocle3_graph,
        order_monocle3_cells,
        plot_monocle3_graph,
    )
    a = fixture(70, 24)
    del a.obs['monocle3_size_factor']
    b = preprocess_monocle3_cds(a, source='layer:counts', n_dims=6, random_seed=17)
    b = reduce_monocle3_dimension(b, reduction='monocle3_pca', n_neighbors=8, random_seed=17)
    b = cluster_monocle3_cells(b, reduction='monocle3_umap', k=8, random_seed=17)
    b = learn_monocle3_graph(b, reduction='monocle3_umap', n_centers=5,
                             close_loop=False, prune_graph=False, random_seed=17)
    b = order_monocle3_cells(b, root_cells=[b.obs_names[0]])
    for method in ('Moran_I', 'Geary_C'):
        table = run_monocle3_graph_test(b, source='layer:counts', reduction='monocle3_umap',
                           neighbor_graph='principal_graph', k=8, method=method)
        assert table.status.eq('OK').any()
    one = find_monocle3_gene_modules(b, k=5, umap_n_neighbors=6, random_seed=91)
    two = find_monocle3_gene_modules(b, k=5, umap_n_neighbors=6, random_seed=91)
    pd.testing.assert_frame_equal(one, two)
    assert 'monocle3_gene_modules' not in b.uns
    out = aggregate_monocle3_gene_expression(b, one.set_index('id').module,
        b.obs.monocle3_clusters, source='layer:counts')
    assert isinstance(out['expression'], pd.DataFrame)
    models = fit_monocle3_models(b, '~ x', source='layer:counts')
    assert predict_monocle3_models(models).shape == b.shape
    plot = plot_monocle3_graph(b.uns['monocle3_graph'], b.uns['monocle3_ordering'])
    fig = plot.draw()
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)
    assert b.obs_names.equals(a.obs_names) and b.var_names.equals(a.var_names)
    assert a.uns['nested'] == b.uns['nested']
    assert 'monocle3_graph' not in a.uns
    np.testing.assert_array_equal(a.layers['counts'].toarray(), b.layers['counts'].toarray())


def _binary_separation_fixture():
    a = fixture()
    data = (a.layers['counts'].toarray() > 3).astype(float)
    data[:, 0] = (a.obs.x > 0).to_numpy()
    a.layers['binary'] = sparse.csr_matrix(data)
    return a


_FRESH_HIGHS_SCRIPT = """
import numpy as np
from scipy.optimize import linprog
first = linprog(np.zeros(2), A_ub=np.array([[1., 1.]]), b_ub=np.array([1.]),
                bounds=[(None, None)]*2, method='highs')
assert first.status == 0, first.message
from sctidy._kernels import sct_glmgampoi_design as _sct_glmgampoi_design
from sctidy.trajectory.monocle2_models import _separated
q = np.c_[np.ones(6), np.repeat([1., 0.], 3)]  # group with all-zero counts is separated
assert _sct_glmgampoi_design._separated(np.array([0., 0., 0., 2., 3., 4.]), q)
assert not _sct_glmgampoi_design._separated(np.array([0., 2., 0., 3., 0., 4.]), q)
x = np.linspace(-1, 1, 8); X = np.c_[np.ones(8), x]
assert _separated(X, (x > 0).astype(float), np.ones(8))
assert not _separated(X, np.array([0., 1., 0., 1., 1., 0., 1., 0.]), np.ones(8))
from tests.trajectory import test_monocle3_statistics as t
from sctidy.trajectory.monocle3_models import fit_monocle3_models
binary = fit_monocle3_models(t._binary_separation_fixture(), '~ x', source='layer:binary',
                             expression_family='binomial')
assert binary['table'].loc['g0', 'reason'] == 'complete_or_quasi_separation', binary['table'].loc['g0', 'reason']
assert binary['table'].status.eq('OK').sum() > 10
"""


def test_separation_detected_after_default_highs_call():
    # HiGHS threading state is process-global and fixed by the first LP call, so
    # use a fresh interpreter whose first LP runs with default options; a later
    # separation check must still certify separation instead of failing silently.
    import os, subprocess, sys
    from pathlib import Path
    here = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(here.parent), str(here), os.environ.get('PYTHONPATH', '')]))
    run = subprocess.run([sys.executable, '-B', '-c', _FRESH_HIGHS_SCRIPT], cwd=here.parent, env=env,
                         capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr[-2000:]


@pytest.mark.parametrize('status', [1, 3, 4])
def test_separation_solver_failure_is_explicit(monkeypatch, status):
    from scipy.optimize import OptimizeResult
    from sctidy.trajectory import monocle2_models
    from sctidy._kernels import sct_glmgampoi_design as _sct_glmgampoi_design
    fake = OptimizeResult(status=status, success=False, fun=None, message=f'forced status {status}')
    monkeypatch.setattr(monocle2_models, 'linprog', lambda *args, **kwargs: fake)
    monkeypatch.setattr(_sct_glmgampoi_design, 'linprog', lambda *args, **kwargs: fake)
    x = np.linspace(-1, 1, 8); X = np.c_[np.ones(8), x]; y = (x > 0).astype(float)
    with pytest.raises(RuntimeError, match=f'HiGHS status {status}'):
        monocle2_models._separated(X, y, np.ones(8))
    with pytest.raises(ArithmeticError, match=f'HiGHS status {status}'):
        _sct_glmgampoi_design._separated(np.array([0., 0., 0., 2., 3., 4.]), np.c_[np.ones(6), x[:6]])
    # Monocle2 keeps the failure gene-local and labelled, not "not separated".
    out = monocle2_models._fit(X, y, 'binomial', None, np.ones(8), None, 50, 1e-8)
    assert out['converged'] is False and out['reason'] == 'separation_check_failure'
    assert f'HiGHS status {status}' in out['solver_error']
    # Monocle3 reports the same visible per-gene failure reason.
    binary = fit_monocle3_models(_binary_separation_fixture(), '~ x', source='layer:binary',
                                 expression_family='binomial')
    reasons = binary['table'].reason
    assert binary['table'].status.eq('FAIL').all()
    assert reasons.str.startswith('separation_check_failure: HiGHS status').all()


def test_separation_solver_status_mapping(monkeypatch):
    from scipy.optimize import OptimizeResult
    from sctidy.trajectory import monocle2_models
    x = np.linspace(-1, 1, 8); X = np.c_[np.ones(8), x]; y = (x > 0).astype(float)
    for status, expected in ((0, True), (2, False)):
        fake = OptimizeResult(status=status, success=status == 0, message='forced')
        monkeypatch.setattr(monocle2_models, 'linprog', lambda *args, _r=fake, **kwargs: _r)
        assert monocle2_models._separated(X, y, np.ones(8)) is expected
