"""Fixture-free contracts for sc_snn_clustering (Seurat FindNeighbors / FindClusters port)."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy import _seurat_louvain as core
from sctidy.sc_snn_clustering import (find_snn_clusters, build_snn_graph)


def _java_next_int_reference(seed, n, count):
    """Independent big-int transcription of the java.util.Random nextInt(int) specification."""
    state = (seed ^ 0x5DEECE66D) & ((1 << 48) - 1)
    out = []
    for _ in range(count):
        while True:
            state = (state * 0x5DEECE66D + 0xB) & ((1 << 48) - 1)
            bits = state >> 17
            if n & -n == n:
                out.append((n * bits) >> 31)
                break
            val = bits % n
            if bits - val + (n - 1) < 2**31:      # Java int overflow -> reject
                out.append(val)
                break
    return out


@pytest.mark.parametrize('seed,n', [(0, 10), (42, 16), (7, 1), (123, 2**31 - 1), (5, 1_500_000_001)])
def test_java_random_kernel_matches_spec(seed, n):
    # End-to-end identity with Seurat's C++ JavaRandom is covered by the oracle test.
    state = core.java_random_state(seed)
    assert [int(core._next_int(state, n)) for _ in range(200)] == _java_next_int_reference(seed, n, 200)


def test_compute_snn_formula():
    nn = np.array([[0, 1, 2], [1, 0, 2], [2, 0, 3], [3, 2, 1]])
    snn = core.compute_snn(nn, 0.0).toarray()
    # rows 0 and 1 share {0, 1, 2}: 3 / (6 - 3) = 1; rows 0 and 3 share {1, 2}: 2 / 4
    assert snn[0, 1] == 1.0 and snn[0, 3] == 0.5 and np.allclose(snn, snn.T)
    assert core.compute_snn(nn, 0.6).toarray()[0, 3] == 0


def _blobs(seed=0, n=60):
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0, 0], [12, 0, 0], [0, 12, 0]], dtype=float)
    x = np.vstack([c + rng.normal(size=(n, 3)) for c in centres])
    return ad.AnnData(np.zeros((x.shape[0], 1)), obsm={'X_pca': x},
                      obs=pd.DataFrame(index=[f'c{i}' for i in range(x.shape[0])]))


def test_blobs_recovered_and_non_mutating():
    a = _blobs()
    g = build_snn_graph(a, reduction='pca', k_param=15)
    assert 'snn' not in a.obsp and g.uns['sctidy']['snn_clustering']['build_snn_graph']['k_param'] == 15
    out = find_snn_clusters(g, resolutions=[0.3, 0.8])
    for col in ('seurat_louvain_res_0_3', 'seurat_louvain_res_0_8'):
        assert isinstance(out.obs[col].dtype, pd.CategoricalDtype)
    truth = np.repeat([0, 1, 2], 60)
    labels = out.obs['seurat_louvain_res_0_3'].astype(int).to_numpy()
    assert pd.crosstab(truth, labels).gt(0).sum(axis=1).eq(1).all()   # each blob in one cluster
    rec = out.uns['sctidy']['snn_clustering']['find_snn_clusters']
    assert rec['results']['seurat_louvain_res_0_3']['n_clusters'] == len(set(labels))
    assert list(out.obs['seurat_louvain_res_0_3'].cat.categories) == sorted(set(labels.astype(str)), key=int)


def test_seed_and_algorithms_deterministic():
    g = build_snn_graph(_blobs(1), reduction='pca')
    for algorithm, name in ((1, 'louvain'), (2, 'louvain_mlr'), (3, 'slm')):
        column = f'seurat_{name}_res_0_8'
        one = find_snn_clusters(g, algorithm=algorithm, random_seed=5).obs[column]
        two = find_snn_clusters(g, algorithm=algorithm, random_seed=5).obs[column]
        pd.testing.assert_series_equal(one, two)


def test_errors_and_inplace():
    a = _blobs()
    with pytest.raises(KeyError, match='unknown reduction'):
        build_snn_graph(a, reduction='missing')
    with pytest.raises(ValueError, match='n_dims'):
        build_snn_graph(a, reduction='pca', n_dims=9)
    assert build_snn_graph(a, reduction='pca', inplace=True) is a
    with pytest.raises(ValueError, match='overwrite'):
        build_snn_graph(a, reduction='pca')
    with pytest.raises(ValueError, match='4 \\(Leiden\\)'):
        find_snn_clusters(a, algorithm=5)        # algorithm 4 (Leiden) is valid since 2026-12-08
    with pytest.raises(ValueError, match='resolution <= 1'):
        find_snn_clusters(a, modularity_function=2, resolutions=1.5)
    with pytest.raises(ValueError, match='graph_key'):
        find_snn_clusters(a, graph_key='nope')
    find_snn_clusters(a, inplace=True)
    with pytest.raises(ValueError, match='overwrite'):
        find_snn_clusters(a)
    with pytest.warns(UserWarning, match='k_param'):
        build_snn_graph(_blobs(n=5), reduction='pca', k_param=20)


def test_singleton_label_mode():
    snn = sparse.csr_matrix(np.array([[1, .5, .5, 0], [.5, 1, .5, 0], [.5, .5, 1, .2], [0, 0, .2, 1]]))
    ids, n = core.group_singletons(np.array(['0', '0', '0', '1']), snn, group_singletons=False)
    assert n == 1 and list(ids) == ['0', '0', '0', 'singleton']
    ids, _ = core.group_singletons(np.array(['0', '0', '0', '1']), snn)
    assert list(ids) == ['0'] * 4
