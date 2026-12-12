import anndata as ad
import warnings
import numpy as np
import pytest
from scipy import sparse

from sctidy.trajectory.velocity_analysis import run_velocity


def data():
    x = sparse.csr_matrix(np.arange(24).reshape(6, 4))
    a = ad.AnnData(X=x.copy())
    a.layers['counts'] = x.copy()
    a.layers['spliced'] = x.copy()
    a.layers['unspliced'] = x.copy()
    return a


def test_counts_validation_and_input_unchanged():
    import importlib.util
    a = model_fixture() if importlib.util.find_spec('scvelo') is not None else data()
    before = a.copy()
    if importlib.util.find_spec('scvelo') is None:
        with pytest.raises(RuntimeError, match='scvelo'):
            run_velocity(a, n_neighbors=3, n_pcs=2, n_top_genes=None)
    else:
        out = model_run(a, random_seed=7)
        assert out is not a and 'velocity' in out.layers
    assert (a.X != before.X).nnz == 0
    assert (a.layers['counts'] != before.layers['counts']).nnz == 0


def test_invalid_fractional_counts():
    a = data()
    # Historical fixture bug: assignment into int64 silently truncated 0.5 to 0.
    a.layers['unspliced'] = a.layers['unspliced'].astype(float)
    a.layers['unspliced'][0, 0] = 0.5
    assert a.layers['unspliced'][0, 0] == 0.5
    with pytest.raises(ValueError, match='integer counts'):
        run_velocity(a, n_neighbors=3, n_pcs=2, n_top_genes=None)


def model_fixture():
    import pandas as pd
    rng = np.random.default_rng(314159)
    s = rng.poisson(rng.uniform(1, 10, (1, 60)), (80, 60)).astype('float32')
    u = rng.poisson(rng.uniform(1, 5, (1, 60)), (80, 60)).astype('float32')
    a = ad.AnnData(sparse.csr_matrix(s + u), obs=pd.DataFrame(index=[f'c{i}' for i in range(80)]),
                   var=pd.DataFrame(index=[f'g{i}' for i in range(60)]))
    a.layers['counts'] = a.X.copy()
    a.layers['spliced'], a.layers['unspliced'] = sparse.csr_matrix(s), sparse.csr_matrix(u)
    return a


def model_run(a, **kwargs):
    return run_velocity(a, min_shared_counts=1, n_top_genes=40, n_pcs=10, n_neighbors=15, **kwargs)


def dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


@pytest.mark.parametrize('option,value', [('n_jobs', True), ('n_jobs', 0), ('random_seed', True),
    ('random_seed', 2**32), ('n_top_genes', float('nan')), ('n_pcs', float('inf')),
    ('overwrite', 1), ('inplace', 1), ('dynamical', 1), ('n_neighbors', True)])
def test_invalid_options(option, value):
    with pytest.raises((ValueError, TypeError)):
        run_velocity(model_fixture(), **{option: value})


@pytest.mark.parametrize('dtype', [bool, complex])
def test_original_count_dtype(dtype):
    a = model_fixture(); a.layers['spliced'] = a.layers['spliced'].astype(dtype)
    with pytest.raises(ValueError, match='original dtype'):
        model_run(a)


@pytest.mark.parametrize('values', [[-1, 2], [2**62, 2**62]])
def test_duplicate_count_guards(values):
    a = model_fixture()
    a.layers['spliced'] = sparse.csr_matrix((np.array(values, dtype=np.int64), np.array([0, 0]),
                                            np.r_[0, np.repeat(2, 80)]), shape=a.shape)
    with pytest.raises(ValueError):
        model_run(a)


@pytest.mark.parametrize('registry', [{'sources': {'layer:counts': {'kind': 'processed'}}},
    {'sources': {'layer:counts': {'kind': 'mystery'}}}, {'sources': []}, {'analyses': {'old': []}},
    {'schema_version': '2'}, {'sources': {'layer:counts': {'kind': []}}},
    {'sources': {'layer:counts': {'source': {}}}}, {'defaults': {'source': []}},
    {'reductions': {'pca': []}}])
def test_bad_registry(registry):
    a = model_fixture(); a.uns['sctidy'] = registry
    with pytest.raises(ValueError):
        model_run(a)


def test_copy_only_and_source_overlap():
    from sctidy.core.tidy_object import sctidy_object
    a = model_fixture()
    for data in (a, sctidy_object(a)):
        with pytest.raises(ValueError, match='inplace'):
            model_run(data, inplace=True)
    with pytest.raises(ValueError, match='overlaps'):
        model_run(a, counts_source='layer:spliced_counts')
    with pytest.raises(NotImplementedError):
        model_run(a, dynamical=True)


def test_real_model_explicit_oracle_and_isolation(tmp_path):
    scv = pytest.importorskip('scvelo')
    import scanpy as sc
    import random
    from copy import deepcopy
    from sctidy.core.tidy_object import sctidy_object
    from threadpoolctl import threadpool_limits
    a = model_fixture()
    a.uns['nested'] = {'items': [1]}
    a.obs['nested'] = [[1] for _ in range(a.n_obs)]
    raw = ad.AnnData(sparse.csr_matrix(np.ones((80, 65))), var=__import__('pandas').DataFrame(index=[f'r{i}' for i in range(65)]))
    raw.var['nested'] = [[1] for _ in range(65)]
    a.raw = raw
    before = a.copy()
    ns, ps, jobs = np.random.get_state(), random.getstate(), sc.settings.n_jobs
    out = model_run(a)
    assert random.getstate() == ps and sc.settings.n_jobs == jobs
    assert all(np.array_equal(x, y) for x, y in zip(ns, np.random.get_state()))
    # Independent same-version mature sequence includes the authorized HVG/log stages.
    b = ad.AnnData(a.layers['counts'].copy(), obs=__import__('pandas').DataFrame(index=a.obs_names),
                   var=__import__('pandas').DataFrame(index=a.var_names))
    b.layers['spliced'] = a.layers['spliced'].copy(); b.layers['unspliced'] = a.layers['unspliced'].copy()
    try:
        np.random.seed(42); random.seed(42); sc.settings.n_jobs = 1
        with threadpool_limits(limits=1):
            scv.pp.filter_and_normalize(b, min_shared_counts=1, layers_normalize=['spliced', 'unspliced'], use_initial_size=False)
            temp = ad.AnnData(b.X.copy())
            sc.pp.log1p(temp)
            sc.pp.highly_variable_genes(temp, flavor='seurat', n_top_genes=40)
            b = b[:, temp.var.highly_variable.to_numpy()].copy()
            sc.pp.log1p(b)
            sc.pp.pca(b, n_comps=10, random_state=42, mask_var=None)
            sc.pp.neighbors(b, n_neighbors=15, n_pcs=10, use_rep='X_pca', random_state=42)
            scv.pp.moments(b, n_pcs=10, n_neighbors=15)
            scv.tl.velocity(b, mode='stochastic')
            scv.tl.velocity_graph(b, n_jobs=1, show_progress_bar=False)
    finally:
        np.random.set_state(ns); random.setstate(ps); sc.settings.n_jobs = jobs
    assert out.shape == (80, 40)
    assert out.var_names.equals(b.var_names) and out.obs_names.equals(b.obs_names)
    for key in ('Ms', 'Mu', 'velocity'):
        np.testing.assert_allclose(dense(out.layers[key]), dense(b.layers[key]), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(dense(out.uns['velocity_graph']), dense(b.uns['velocity_graph']), atol=1e-7)
    for key in ('spliced', 'unspliced'):
        np.testing.assert_array_equal(dense(out.layers[key + '_counts']), dense(a[:, out.var_names].layers[key]))
    np.testing.assert_array_equal(dense(out.layers['counts']), dense(a[:, out.var_names].layers['counts']))
    np.testing.assert_array_equal(dense(a.X), dense(before.X))
    out.uns['nested']['items'].append(2); out.obs.iloc[0]['nested'].append(2); out.raw.var.iloc[0]['nested'].append(2)
    assert a.uns['nested']['items'] == [1] and a.obs.iloc[0]['nested'] == [1] and a.raw.var.iloc[0]['nested'] == [1]
    assert out.raw.n_vars == 65
    # Remove deliberately non-h5ad object-list cells; model audit itself must serialize.
    del out.obs['nested']; del out.raw.var['nested']
    out.write_h5ad(tmp_path / 'velocity.h5ad')
    reloaded = ad.read_h5ad(tmp_path / 'velocity.h5ad')
    assert reloaded.var_names.equals(out.var_names)
    polluted = model_fixture()
    polluted.obsm['X_pca'] = np.full((80, 10), 999.)
    polluted.layers['Ms'] = np.full(polluted.shape, 999.)
    polluted.uns['neighbors'] = {'bad': 1}; polluted.uns['log1p'] = {'base': 2}
    polluted.obs['initial_size_spliced'] = 999
    polluted.obsp['custom_graph'] = sparse.eye(80, format='csr')
    with pytest.raises(FileExistsError):
        model_run(polluted)
    rerun = model_run(polluted, overwrite=True)
    np.testing.assert_allclose(rerun.layers['velocity'], out.layers['velocity'])
    assert 'custom_graph' in rerun.obsp
    wrapped = model_run(sctidy_object(model_fixture()))
    assert isinstance(wrapped, sctidy_object)
    from sctidy.core.pipeline import exec_pipeline
    ns_pipe = {'a': model_fixture(), 'run_velocity': run_velocity}
    exec_pipeline('b = a >>> run_velocity(min_shared_counts=1, n_top_genes=40, n_pcs=10, n_neighbors=15)', ns_pipe)
    np.testing.assert_allclose(ns_pipe['b'].layers['Ms'], out.layers['Ms'])


def test_rng_restore_backend_error():
    pytest.importorskip('scvelo')
    import scanpy as sc
    import random
    ns, ps, jobs = np.random.get_state(), random.getstate(), sc.settings.n_jobs
    with pytest.raises(ValueError, match='n_top_genes'):
        run_velocity(model_fixture(), n_top_genes=100, n_pcs=10, n_neighbors=15)
    assert all(np.array_equal(x, y) for x, y in zip(ns, np.random.get_state()))
    assert random.getstate() == ps and sc.settings.n_jobs == jobs


def test_hand_graph_moments():
    scv = pytest.importorskip('scvelo')
    s = np.array([[2.25, 4.25], [6.25, 8.25], [10.25, 12.25]], dtype='float32')
    a = ad.AnnData(s.copy()); a.layers['spliced'] = sparse.csr_matrix(s); a.layers['unspliced'] = sparse.csr_matrix(s + 1)
    a.obsp['connectivities'] = sparse.csr_matrix([[0, .2, 0], [.2, 0, .7], [0, .7, 0]])
    a.obsp['distances'] = a.obsp['connectivities'].copy()
    a.uns['neighbors'] = {'connectivities_key': 'connectivities', 'distances_key': 'distances', 'params': {'n_neighbors': 2, 'method': 'umap'}}
    scv.pp.moments(a, n_neighbors=2)
    np.testing.assert_allclose(a.layers['Ms'], [[4.25, 6.25], [6.25, 8.25], [8.25, 10.25]])


def test_no_hvg_explicit_log_and_small_pca():
    pytest.importorskip('scvelo')
    a = model_fixture()
    out = run_velocity(a, min_shared_counts=1, n_top_genes=None, n_pcs=10, n_neighbors=15)
    assert out.n_vars == 60 and 'highly_variable' not in out.var
    assert out.uns['sctidy']['analyses']['velocity']['n_top_genes'] == 'none'
    assert 'log1p' in out.uns
    with pytest.raises(ValueError, match='n_pcs'):
        run_velocity(a, min_shared_counts=1, n_top_genes=40, n_pcs=40, n_neighbors=15)
    with pytest.raises(ValueError, match='fewer than two'):
        run_velocity(a, min_shared_counts=10**9, n_top_genes=None, n_pcs=10, n_neighbors=15)


def test_preparation_arguments_need_velocity_data():
    a = model_fixture()
    for options in ({'spliced_source': 'X'}, {'unspliced_source': 'X'}, {'barcode_map': {}},
                    {'cell_policy': 'intersection'}, {'gene_policy': 'intersection'}):
        with pytest.raises(ValueError, match='only with velocity_data'):
            model_run(a, **options)
    with pytest.raises(ValueError, match='requires spliced_source and unspliced_source'):
        model_run(a, velocity_data=a, spliced_source='layer:spliced')
    with pytest.raises(TypeError, match='add_metrics'):
        model_run(a, add_metrics=1)


def test_velocity_data_and_metrics_in_one_call():
    pytest.importorskip('scvelo')
    import pandas as pd
    from sctidy.trajectory.velocity_analysis import prepare_velocity_input
    a = model_fixture()
    target = ad.AnnData(a.layers['counts'].copy(), obs=pd.DataFrame(index=a.obs_names),
                        var=pd.DataFrame(index=a.var_names))
    donor = ad.AnnData(a.layers['spliced'].copy(), obs=pd.DataFrame(index=a.obs_names[::-1]).iloc[::-1],
                       var=pd.DataFrame(index=a.var_names))
    donor.layers['u'] = a.layers['unspliced'].copy()
    before = target.copy()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        one = model_run(target, velocity_data=donor, counts_source='X', spliced_source='X',
                        unspliced_source='layer:u')
        two = model_run(prepare_velocity_input(target, donor, source='X', spliced_source='X',
                                               unspliced_source='layer:u'), counts_source='X')
        bare = model_run(a, add_metrics=False)
    for key in ('Ms', 'Mu', 'velocity'):
        np.testing.assert_array_equal(dense(one.layers[key]), dense(two.layers[key]))
    metrics = ['velocity_length', 'velocity_confidence', 'velocity_confidence_transition',
               'velocity_pseudotime', 'root_cells', 'end_points']
    assert set(metrics) <= set(one.obs) and not set(metrics) & set(bare.obs)
    np.testing.assert_array_equal(one.obs['velocity_confidence'], two.obs['velocity_confidence'])
    # scVelo's terminal-state eigenvector solve (ARPACK) has a random start: ~1e-6 run to run.
    np.testing.assert_allclose(one.obs['velocity_pseudotime'], two.obs['velocity_pseudotime'], atol=1e-5)
    assert one.uns['sctidy']['analyses']['velocity']['metrics'] == ['velocity_confidence', 'velocity_pseudotime']
    assert bare.uns['sctidy']['analyses']['velocity']['metrics'] == []
    assert 'spliced' not in target.layers and (target.X != before.X).nnz == 0
    with pytest.raises(FileExistsError):
        model_run(one, counts_source='layer:spliced_counts')
