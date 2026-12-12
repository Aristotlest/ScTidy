"""scale_data(mask_var=...) writes a CSR over the selected features; consumers stay bitwise.

(a) the CSR stores nothing outside the mask and ``toarray()`` equals the former
    dense layer bit for bit (reference: ``mask_var=None`` on the masked subset,
    embedded into +0.0 for unselected features);
(b) ``run_pca`` on the CSR layer equals ``run_pca`` on its dense equivalent, and
    ``run_pca`` on ordinary dense/sparse sources equals the former full-copy
    implementation (scanpy with ``mask_var`` on a full temporary AnnData);
(c) ``run_pca`` over a masked 5000 x 3000 input allocates far less than one copy
    of the full source (tracemalloc).
"""
import tracemalloc

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.pp.dimensionality import _numeric, run_pca
from sctidy.pp.cell_cycle import add_module_score
from sctidy.stats.sample_density import run_pls
from sctidy.core._adata_utils import _selected_csr_columns, _selected_csr_dense
from sctidy.pp.scanpy_workflow import scale_data
from sctidy.core.single_cell import _csr_selected


def _bits(x):
    x = x.toarray() if sparse.issparse(x) else np.asarray(x)
    return np.ascontiguousarray(x).view(np.uint8)


def _same(x, y):
    x = x.toarray() if sparse.issparse(x) else np.asarray(x)
    y = y.toarray() if sparse.issparse(y) else np.asarray(y)
    return x.shape == y.shape and x.dtype == y.dtype and np.array_equal(_bits(x), _bits(y))


def _adata(n=240, p=150, n_hvg=50, seed=0):
    rng = np.random.default_rng(seed)
    mu = rng.gamma(0.6, 2.0, size=p)
    counts = rng.negative_binomial(2, 2 / (2 + mu), size=(n, p)).astype(np.float64)
    var = pd.DataFrame(index=[f'g{i}' for i in range(p)])
    hv = np.zeros(p, bool)
    hv[rng.choice(np.arange(2, p), n_hvg, replace=False)] = True
    alt = np.zeros(p, bool)
    alt[rng.choice(np.arange(2, p), 30, replace=False)] = True
    var['highly_variable'], var['alt'] = hv, alt
    obs = pd.DataFrame({'pct_mt': rng.uniform(0, 10, n),
                        'sample': pd.Categorical(rng.choice(['a', 'b', 'c'], n)),
                        'group': pd.Categorical(rng.choice(['x', 'y'], n))},
                       index=[f'c{i}' for i in range(n)])
    lib = counts.sum(1, keepdims=True)
    lib[lib == 0] = 1
    a = ad.AnnData(sparse.csr_matrix(counts), obs=obs, var=var)
    a.layers['lognorm'] = sparse.csr_matrix(np.log1p(counts / lib * 1e4))
    return a


SCALE_CASES = [dict(route='scanpy', max_value=None), dict(route='scanpy', max_value=2.5),
               dict(route='seurat', max_value=10.0), dict(route='seurat', max_value=10.0,
                                                           vars_to_regress=['pct_mt', 'sample']),
               dict(route='seurat', max_value=None, zero_center=False)]


@pytest.mark.parametrize('dense_source', [False, True])
@pytest.mark.parametrize('case', range(len(SCALE_CASES)))
def test_masked_scale_layer_is_csr_with_dense_bits(case, dense_source):
    a = _adata()
    if dense_source:
        a.layers['lognorm'] = a.layers['lognorm'].toarray()
    kw = dict(source='layer:lognorm', allow_dense=True, **SCALE_CASES[case])
    out = scale_data(a, mask_var='highly_variable', **kw)
    layer = out.layers['scaled']
    mask = a.var['highly_variable'].to_numpy()
    assert type(layer) is sparse.csr_matrix and layer.dtype == np.float64
    assert np.array_equal(np.unique(layer.indices), np.flatnonzero(mask))
    assert layer.nnz == a.n_obs * mask.sum()
    assert np.array_equal(layer.indptr, np.arange(a.n_obs + 1) * mask.sum())
    # Former dense layer: mask_var=None on the masked subset, +0.0 elsewhere.
    sub = scale_data(a[:, mask].copy(), mask_var=None, **kw).layers['scaled']
    assert isinstance(sub, np.ndarray)
    expected = np.zeros((a.n_obs, a.n_vars))
    expected[:, mask] = sub
    assert _same(layer, expected)
    config = out.uns['sctidy']['scanpy_workflow']['scale_data']
    assert config['layer_format'] == 'csr_selected'
    n, s = a.n_obs, int(mask.sum())
    assert config['dense_bytes'] == n * s * 8 + n * s * 12 + (n + 1) * 4
    assert _selected_csr_columns(layer).tolist() == np.flatnonzero(mask).tolist()
    assert 'scaled' not in a.layers


def test_unmasked_scale_layer_stays_dense():
    a = _adata()
    out = scale_data(a, source='layer:lognorm', allow_dense=True, route='seurat', max_value=10)
    layer = out.layers['scaled']
    assert isinstance(layer, np.ndarray) and layer.flags['C_CONTIGUOUS']
    config = out.uns['sctidy']['scanpy_workflow']['scale_data']
    assert config['layer_format'] == 'dense'
    assert config['dense_bytes'] == a.n_obs * a.n_vars * 16


def test_masked_budget_counts_only_selected_work_and_csr():
    a = _adata()
    n, s = a.n_obs, int(a.var['highly_variable'].sum())
    need = n * s * 8 + n * s * 12 + (n + 1) * 4
    kw = dict(source='layer:lognorm', mask_var='highly_variable', allow_dense=True)
    scale_data(a, max_dense_bytes=need, **kw)
    with pytest.raises(ValueError, match='selected features plus the csr_selected output layer.*max_dense_bytes'):
        scale_data(a, max_dense_bytes=need - 1, **kw)
    # The former full-width budget would have rejected this limit.
    assert need < n * (a.n_vars + s) * 8


def test_csr_selected_keeps_negative_zero_and_detector_rejects_other_sparse():
    block = np.array([[-0.0, 1.5], [0.0, -2.0]])
    layer = _csr_selected(block, np.array([1, 3]), 5)
    dense = np.zeros((2, 5))
    dense[:, [1, 3]] = block
    assert layer.nnz == 4 and np.signbit(layer.data[0])
    # scipy's toarray() adds into zeros (-0.0 -> +0.0); the scTidy helper copies the bits.
    assert np.array_equal(layer.toarray(), dense)
    cols = _selected_csr_columns(layer)
    assert cols.tolist() == [1, 3]
    assert _same(_selected_csr_dense(layer, cols, None), dense)
    assert _same(_selected_csr_dense(layer, cols, [3, 0, 1], order='F'), dense[:, [3, 0, 1]])
    assert _selected_csr_dense(layer, cols, [3, 0, 1], order='F').flags['F_CONTIGUOUS']
    ragged = sparse.csr_matrix(np.array([[1.0, 0, 2.0], [0, 3.0, 0]]))
    assert _selected_csr_columns(ragged) is None
    assert _selected_csr_columns(ragged.tocsc()) is None
    assert _selected_csr_columns(sparse.csr_matrix((3, 4))) is None
    assert _selected_csr_columns(layer.astype(np.float32)) is None
    assert _selected_csr_columns(dense) is None


@pytest.fixture(scope='module')
def scaled_pair():
    a = _adata()
    sparse_out = scale_data(a, source='layer:lognorm', mask_var='highly_variable', allow_dense=True,
                            route='seurat', vars_to_regress=['pct_mt'], max_value=10)
    dense_out = sparse_out.copy()
    dense_out.layers['scaled'] = sparse_out.layers['scaled'].toarray()
    return sparse_out, dense_out


PCA_CASES = [('highly_variable', 0, 10, 'pca'), ('highly_variable', 2**31, 6, 'other'),
             ('alt', 7, 8, 'pca'), (None, 3, 12, 'pca')]


@pytest.mark.parametrize('mask_var,seed,n_comps,key', PCA_CASES)
def test_run_pca_csr_layer_equals_dense_layer(scaled_pair, mask_var, seed, n_comps, key):
    sparse_in, dense_in = scaled_pair
    kw = dict(source='layer:scaled', mask_var=mask_var, n_comps=n_comps, random_seed=seed, key_added=key)
    got, ref = run_pca(sparse_in, **kw), run_pca(dense_in, **kw)
    varm = 'PCs' if key == 'pca' else key
    assert _same(got.obsm['X_' + key], ref.obsm['X_' + key])
    assert _same(got.varm[varm], ref.varm[varm])
    for name in ('variance', 'variance_ratio'):
        assert _same(got.uns[key][name], ref.uns[key][name])
    assert got.uns[key]['params'] == ref.uns[key]['params']
    if mask_var is not None:
        assert not got.varm[varm][~sparse_in.var[mask_var].to_numpy()].any()
    assert sparse.issparse(got.layers['scaled'])


def _former_run_pca(adata, source_layer, mask_var, n_comps, seed):
    """The pre-batch-14 implementation: full _numeric copy, scanpy subsets mask_var."""
    import scanpy as sc
    var = pd.DataFrame(index=adata.var_names)
    if mask_var is not None:
        var[mask_var] = adata.var[mask_var].to_numpy(dtype=bool)
    temp = ad.AnnData(_numeric(adata.layers[source_layer], 'PCA source'),
                      obs=pd.DataFrame(index=adata.obs_names), var=var)
    sc.pp.pca(temp, n_comps=n_comps, mask_var=mask_var, random_state=seed,
              zero_center=True, svd_solver='arpack')
    return (_numeric(temp.obsm['X_pca'], 'scores'), _numeric(temp.varm['PCs'], 'loadings'),
            temp.uns['pca'])


def _sources():
    a = _adata()
    ln = a.layers['lognorm']
    coo = ln.tocoo()
    dup = sparse.coo_matrix((np.r_[coo.data * 0.5, coo.data * 0.5],
                             (np.r_[coo.row, coo.row], np.r_[coo.col, coo.col])), shape=ln.shape).tocsr()
    dup.has_canonical_format = False
    counts = a.X.astype(np.int64)
    return a, {'dense_c': ln.toarray(), 'dense_f': np.asfortranarray(ln.toarray()),
               'dense_f32': ln.toarray().astype(np.float32), 'dense_int': counts.toarray(),
               'csr': ln.copy(), 'csr_duplicates': dup, 'csc': ln.tocsc(),
               'csr_f32': ln.astype(np.float32), 'csr_int': counts.astype(np.int32)}


@pytest.mark.parametrize('mask_var,seed', [('highly_variable', 0), ('alt', 11), (None, 5)])
def test_run_pca_matches_former_full_copy_on_dense_and_sparse_sources(mask_var, seed):
    a, sources = _sources()
    for name, matrix in sources.items():
        b = a.copy()
        b.layers['src'] = matrix
        got = run_pca(b, source='layer:src', route='scanpy', mask_var=mask_var, n_comps=6,
                      random_seed=seed)
        scores, loadings, native = _former_run_pca(b, 'src', mask_var, 6, seed)
        assert _same(got.obsm['X_pca'], scores), name
        assert _same(got.varm['PCs'], loadings), name
        for key in ('variance', 'variance_ratio'):
            assert _same(got.uns['pca'][key], native[key]), name
        assert {k: got.uns['pca']['params'][k] for k in native['params']} == native['params'], name
        assert _same(b.layers['src'], matrix), name


def test_negative_zero_from_dense_source_survives_csr_layer():
    a = _adata()
    x = a.layers['lognorm'].toarray()
    x[x == 0] = -0.0
    a.layers['lognorm'] = x
    kw = dict(source='layer:lognorm', allow_dense=True, route='seurat', zero_center=False)
    mask = a.var['highly_variable'].to_numpy()
    out = scale_data(a, mask_var='highly_variable', **kw)
    layer = out.layers['scaled']
    sub = scale_data(a[:, mask].copy(), mask_var=None, **kw).layers['scaled']
    expected = np.zeros((a.n_obs, a.n_vars))
    expected[:, mask] = sub
    assert np.signbit(sub).any()
    assert _same(_selected_csr_dense(layer, _selected_csr_columns(layer), None), expected)
    dense_in = out.copy()
    dense_in.layers['scaled'] = expected
    for mask_var in (None, 'highly_variable'):
        got = run_pca(out, source='layer:scaled', mask_var=mask_var, n_comps=5)
        ref = run_pca(dense_in, source='layer:scaled', mask_var=mask_var, n_comps=5)
        assert _same(got.obsm['X_pca'], ref.obsm['X_pca'])
        assert _same(got.varm['PCs'], ref.varm['PCs'])


def test_run_pca_source_errors_precede_mask_errors():
    a = _adata()
    x = a.layers['lognorm'].toarray()
    x[0, 0] = np.nan
    a.layers['bad'] = x
    with pytest.raises(ValueError, match='PCA source must be finite'):
        run_pca(a, source='layer:bad', mask_var='missing', n_comps=5)
    with pytest.raises(ValueError, match='mask_var must be None or an existing'):
        run_pca(a, source='layer:lognorm', mask_var='missing', n_comps=5)


def test_run_pca_names_missing_scale_data_cells_of_a_scaled_layer():
    # A Seurat scale.data lacking some cells is imported with NaN rows in this layout.
    a = _adata()
    block = np.random.default_rng(0).normal(size=(a.n_obs, 20))
    block[3] = np.nan
    a.layers['scaled'] = _csr_selected(block, np.arange(20), a.n_vars)
    with pytest.raises(ValueError, match=r"PCA source must be finite; NaN rows .*\['missing_cells'\]"):
        run_pca(a, source='layer:scaled', n_comps=5)


def test_run_pca_peak_allocation_avoids_full_copy():
    rng = np.random.default_rng(0)
    n, p, s = 5000, 3000, 500
    mask = np.zeros(p, bool)
    mask[rng.choice(p, s, replace=False)] = True
    block = rng.standard_normal((n, s))
    var = pd.DataFrame({'hv': mask}, index=[f'g{i}' for i in range(p)])
    a = ad.AnnData(obs=pd.DataFrame(index=[f'c{i}' for i in range(n)]), var=var)
    a.layers['scaled'] = _csr_selected(block, np.flatnonzero(mask), p)
    dense = a.copy()
    dense.layers['scaled'] = a.layers['scaled'].toarray()
    run_pca(dense[:60].copy(), source='layer:scaled', mask_var='hv', n_comps=5)   # warm imports
    full, selected = n * p * 8, n * s * 8
    for obj in (a, dense):
        tracemalloc.start()
        run_pca(obj, source='layer:scaled', mask_var='hv', n_comps=20, inplace=True)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        # Stated bound: < 2.5 selected blocks (about 2.1 are used: the selected
        # input plus sklearn's centred copy), i.e. < 48 MiB against 114 MiB for
        # one copy of all 3000 features (the former code peaked above one copy).
        assert peak < 2.5 * selected < full / 2, (peak, selected, full)


def test_other_scaled_layer_consumers_match_dense_layer(scaled_pair):
    sparse_in, dense_in = scaled_pair
    hv = list(sparse_in.var_names[sparse_in.var['highly_variable']])
    kw = dict(source='layer:scaled', features={'m1': hv[:10], 'm2': hv[10:20]}, n_bins=5, n_ctrl=5)
    got, ref = add_module_score(sparse_in, **kw), add_module_score(dense_in, **kw)
    for column in ('m1', 'm2'):
        assert _same(got.obs[column].to_numpy(), ref.obs[column].to_numpy())
    kw = dict(source='layer:scaled', response='pct_mt', features=hv, n_comps=4)
    got, ref = run_pls(sparse_in, **kw), run_pls(dense_in, **kw)
    for key in ('scores', 'projection', 'loadings', 'stdev'):
        assert _same(np.asarray(got[key]), np.asarray(ref[key])), key
    # Any other sparse layer (rows storing different columns) is still rejected.
    ragged = sparse_in.copy()
    values = dense_in.layers['scaled'].copy()
    values[0, sparse_in.var['highly_variable'].to_numpy()] = 0.0
    ragged.layers['scaled'] = sparse.csr_matrix(values)
    assert _selected_csr_columns(ragged.layers['scaled']) is None
    with pytest.raises(TypeError, match='RunPLS does not support sparse'):
        run_pls(ragged, **kw)
