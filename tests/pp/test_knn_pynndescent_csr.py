"""Scanpy kNN at n_obs >= 8192 (pynndescent csr_array vs scipy 1.15 getnnz).

For euclidean graphs scanpy 1.11.3 uses an exact sklearn transformer below 8192
cells and its own PyNNDescentTransformer from 8192 on; that transformer returns a
scipy ``csr_array`` which scanpy's ``D.getnnz(axis=1)`` rejects under scipy 1.15.
scTidy passes scanpy an equivalent transformer whose output is a ``csr_matrix``.
Above the threshold results must equal scanpy's own pynndescent path (same kwds,
output converted to csr_matrix, scanpy's own downstream); below it they must equal
plain ``sc.pp.neighbors`` bitwise.
"""
from types import MappingProxyType

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

sc = pytest.importorskip('scanpy')
pytest.importorskip('pynndescent')

from scanpy.neighbors import KwdsForTransformer, Neighbors  # noqa: E402
from scanpy.neighbors import _connectivity  # noqa: E402
from scanpy.neighbors._common import _get_indices_distances_from_sparse_matrix  # noqa: E402
from scanpy.tools._utils import _choose_representation  # noqa: E402

from sctidy.pp.dimensionality import (  # noqa: E402
    build_neighbors,
    run_scanpy_umap,
    _numeric,
    _scanpy_knn_transformer,
    _scanpy_neighbors,
)

THRESHOLD = 8192
N_NEIGHBORS, N_PCS, SEED = 30, 30, 1


def _embedding(n, dims=30, seed=0):
    rng = np.random.default_rng(seed)
    a = ad.AnnData(np.zeros((n, 5), np.float32))
    a.obsm['X_pca'] = rng.normal(size=(n, dims))
    return a


def _temp(a):
    temp = ad.AnnData(X=None, obs=pd.DataFrame(index=a.obs_names), var=pd.DataFrame(index=a.var_names))
    temp.obsm['X_pca'] = a.obsm['X_pca']
    return temp


def _bound(adata, **kwargs):
    import inspect
    args = inspect.signature(sc.pp.neighbors).bind(adata, **kwargs)
    args.apply_defaults()
    return args.arguments


class _jobs:
    """Pin scanpy settings.n_jobs like build_neighbors does."""

    def __init__(self, n):
        self.n = n

    def __enter__(self):
        self.old, sc.settings.n_jobs = sc.settings.n_jobs, self.n

    def __exit__(self, *exc):
        sc.settings.n_jobs = self.old


def _scanpy_transformer(adata, n_neighbors, seed, metric='euclidean', knn=True):
    """The transformer scanpy itself builds (Neighbors._handle_transformer)."""
    kwds = KwdsForTransformer(n_neighbors=n_neighbors, metric=metric,
                              metric_params=MappingProxyType({}), random_state=seed)
    _, transformer, shortcut = Neighbors(adata)._handle_transformer('umap', None, knn=knn, kwds=kwds)
    return transformer, shortcut


def _reference(adata, use_rep, n_pcs, n_neighbors, seed):
    """Scanpy's own pynndescent path, output converted to csr_matrix, scanpy downstream."""
    transformer, shortcut = _scanpy_transformer(adata, n_neighbors, seed)
    assert type(transformer).__name__ == 'PyNNDescentTransformer' and not shortcut
    X = _choose_representation(adata, use_rep=use_rep, n_pcs=n_pcs)
    raw = transformer.fit_transform(X)
    assert isinstance(raw, sparse.csr_array) and not isinstance(raw, sparse.csr_matrix)
    distances = sparse.csr_matrix(raw)
    indices, dists = _get_indices_distances_from_sparse_matrix(distances, n_neighbors)
    connectivities = _connectivity.umap(indices, dists, n_obs=adata.n_obs, n_neighbors=n_neighbors)
    return distances, connectivities


def _sorted(x):
    x = x.copy()
    x.sort_indices()
    return x


def _same(x, y):
    """Bitwise-identical csr matrices (type, dtype, structure and data bits)."""
    assert type(x) is type(y) is sparse.csr_matrix
    assert x.dtype == y.dtype and x.shape == y.shape
    for name in ('indptr', 'indices', 'data'):
        a, b = getattr(x, name), getattr(y, name)
        assert a.dtype == b.dtype and a.shape == b.shape
        assert a.tobytes() == b.tobytes(), name


def test_transformer_kwds_equal_scanpy_own():
    a = _temp(_embedding(THRESHOLD))
    with _jobs(1):
        ours = _scanpy_knn_transformer(sc, a, _bound(a, n_neighbors=N_NEIGHBORS, use_rep='X_pca',
                                                     method='umap', random_state=SEED))
        theirs, _ = _scanpy_transformer(a, N_NEIGHBORS, SEED)
    from pynndescent import PyNNDescentTransformer
    assert type(ours).__mro__[1] is PyNNDescentTransformer and type(theirs) is PyNNDescentTransformer
    assert ours.get_params() == theirs.get_params()


@pytest.mark.parametrize('n,kwargs,expected', [
    (THRESHOLD - 1, {}, False), (THRESHOLD, {}, True),
    (4095, {'metric': 'cosine'}, False), (4096, {'metric': 'cosine'}, True),
    (THRESHOLD, {'method': 'gauss'}, True), (THRESHOLD, {'method': 'rapids'}, False),
    (THRESHOLD, {'transformer': 'sklearn'}, False), (THRESHOLD, {'transformer': 'pynndescent'}, False),
])
def test_transformer_only_where_scanpy_uses_pynndescent(n, kwargs, expected):
    a = _temp(_embedding(n, dims=2))
    args = _bound(a, n_neighbors=15, use_rep='X_pca', **kwargs)
    ours = _scanpy_knn_transformer(sc, a, args)
    assert (ours is not None) is expected
    if args['transformer'] is None and args['method'] != 'rapids':
        theirs, shortcut = _scanpy_transformer(a, 15, 0, metric=args['metric'])
        assert shortcut is (not expected)
        if expected:
            assert ours.get_params() == theirs.get_params()


@pytest.fixture(scope='module')
def above():
    a = _embedding(THRESHOLD)
    temp = _temp(a)
    with _jobs(1):
        dist, conn = _reference(temp, 'X_pca', N_PCS, N_NEIGHBORS, SEED)
    return a, dist, conn


def test_scanpy_neighbors_above_threshold_equals_reference(above):
    a, dist, conn = above
    temp = _temp(a)
    with _jobs(1):
        _scanpy_neighbors(sc, temp, use_rep='X_pca', n_neighbors=N_NEIGHBORS, n_pcs=N_PCS,
                          method='umap', metric='euclidean', knn=True, random_state=SEED)
    _same(temp.obsp['distances'], dist)
    _same(temp.obsp['connectivities'], conn)
    params = temp.uns['neighbors']['params']
    assert params == {'n_neighbors': N_NEIGHBORS, 'method': 'umap', 'random_state': SEED,
                      'metric': 'euclidean', 'use_rep': 'X_pca', 'n_pcs': N_PCS}


def test_build_neighbors_and_umap_above_threshold(above):
    a, dist, conn = above
    out = build_neighbors(a, route='scanpy', reduction='pca', n_neighbors=N_NEIGHBORS, dims=N_PCS,
                          key_added='nn_umap', random_seed=SEED)
    _same(out.obsp['nn_umap_distances'], _numeric(dist, 'distances'))
    _same(out.obsp['nn_umap_connectivities'], _numeric(conn, 'connectivities'))
    assert out.uns['nn_umap']['params']['n_neighbors'] == N_NEIGHBORS
    emb = run_scanpy_umap(out, neighbors_key='nn_umap', random_seed=0).obsm['X_umap']
    assert emb.shape == (THRESHOLD, 2) and np.isfinite(emb).all()


def test_build_neighbors_and_umap_below_threshold_equal_plain_scanpy():
    a = _embedding(THRESHOLD - 1)
    plain = _temp(a)
    with _jobs(1):
        sc.pp.neighbors(plain, use_rep='X_pca', n_neighbors=N_NEIGHBORS, n_pcs=N_PCS, method='umap',
                        metric='euclidean', knn=True, random_state=SEED, key_added='nn_umap')
        helper = _temp(a)
        _scanpy_neighbors(sc, helper, use_rep='X_pca', n_neighbors=N_NEIGHBORS, n_pcs=N_PCS,
                          method='umap', metric='euclidean', knn=True, random_state=SEED,
                          key_added='nn_umap')
    for key in ('nn_umap_distances', 'nn_umap_connectivities'):
        _same(helper.obsp[key], plain.obsp[key])
    assert helper.uns['nn_umap']['params'] == plain.uns['nn_umap']['params']
    out = build_neighbors(a, route='scanpy', reduction='pca', n_neighbors=N_NEIGHBORS, dims=N_PCS,
                          key_added='nn_umap', random_seed=SEED)
    _same(out.obsp['nn_umap_distances'], _numeric(plain.obsp['nn_umap_distances'], 'distances'))
    _same(out.obsp['nn_umap_connectivities'], _numeric(plain.obsp['nn_umap_connectivities'], 'c'))
    emb = run_scanpy_umap(out, neighbors_key='nn_umap', random_seed=0).obsm['X_umap']
    assert emb.shape == (THRESHOLD - 1, 2) and np.isfinite(emb).all()


def _velocity_fixture(n):
    rng = np.random.default_rng(314159)
    s = rng.poisson(rng.uniform(1, 10, (1, 60)), (n, 60)).astype('float32')
    u = rng.poisson(rng.uniform(1, 5, (1, 60)), (n, 60)).astype('float32')
    a = ad.AnnData(sparse.csr_matrix(s + u), obs=pd.DataFrame(index=[f'c{i}' for i in range(n)]),
                   var=pd.DataFrame(index=[f'g{i}' for i in range(60)]))
    a.layers['counts'] = a.X.copy()
    a.layers['spliced'], a.layers['unspliced'] = sparse.csr_matrix(s), sparse.csr_matrix(u)
    return a


@pytest.mark.parametrize('n', [THRESHOLD - 1, THRESHOLD])
def test_run_velocity_neighbors_at_threshold(n):
    pytest.importorskip('scvelo')
    from sctidy.trajectory.velocity_analysis import run_velocity
    seed, n_pcs, k = 42, 10, 15
    out = run_velocity(_velocity_fixture(n), min_shared_counts=1, n_top_genes=40, n_pcs=n_pcs,
                       n_neighbors=k, random_seed=seed)
    assert 'velocity' in out.layers and out.uns['neighbors']['params']['n_neighbors'] == k
    ref = ad.AnnData(X=None, obs=pd.DataFrame(index=out.obs_names))
    ref.obsm['X_pca'] = out.obsm['X_pca']
    with _jobs(1):
        if n >= THRESHOLD:
            dist, conn = _reference(ref, 'X_pca', n_pcs, k, seed)
        else:
            sc.pp.neighbors(ref, n_neighbors=k, n_pcs=n_pcs, use_rep='X_pca', random_state=seed,
                            method='umap')
            dist, conn = ref.obsp['distances'], ref.obsp['connectivities']
    # run_velocity stores the graphs with sorted column indices (as before this
    # change); compare in that canonical form, values bitwise.
    assert out.obsp['distances'].has_sorted_indices
    _same(out.obsp['distances'], _sorted(dist))
    _same(out.obsp['connectivities'], _sorted(conn))
