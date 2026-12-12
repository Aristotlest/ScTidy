"""sc_snn_clustering vs Seurat 6.0.1 FindNeighbors/FindClusters (benchmarks/seurat_snn_louvain;
R 4.6.2, RANN 2.6.3).

The fixture holds exact neighbours (nn.method='rann') and the default Annoy
SNN graph; both graphs are compared bitwise (Annoy built like RcppAnnoy reproduces
Seurat's neighbours). Labels are compared for identity: labels for algorithms 1-3,
resolutions 0.3/0.8/1.5, seeds 0/7, plus the alternative modularity function.
Algorithm 4 (Leiden; leiden_exporter.R) is compared for the same resolutions and
seeds with both Seurat leiden_method values: 'leidenbase' (leidenbase 0.1.37) and
'igraph' (igraph 2.3.4 cluster_leiden on the weighted graph; R's random stream is
replayed, so labels are compared for identity).
"""
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy._kernels import seurat_louvain as core
from sctidy.pp.dimensionality import build_neighbors
from sctidy.clustering.graph_clusters import find_clusters
from sctidy.core._api_utils import format_resolution

FIX = Path(__file__).resolve().parents[1] / 'tests' / 'fixtures' / 'seurat_snn_louvain' / 'fixture'
DIMS = {'sep': 15, 'hard': 10}


def _snn(name, n):
    t = pd.read_csv(FIX / name, sep='\t', dtype={'x': str})
    return sparse.csr_matrix((t['x'].astype(float), (t['i'] - 1, t['j'] - 1)), shape=(n, n))


@pytest.fixture(scope='module', params=list(DIMS))
def dataset(request):
    if not (FIX / 'cases.tsv').exists():
        pytest.skip('Seurat SNN/Louvain fixture not generated (needs the reference R)')
    ds = request.param
    emb = np.fromfile(FIX / f'{ds}_embedding.f64', '<f8').reshape(DIMS[ds], -1).T
    n = emb.shape[0]
    nn = np.fromfile(FIX / f'{ds}_nn.i32', '<i4').reshape(20, n).T - 1
    return ds, emb, nn, _snn(f'{ds}_snn.tsv', n)


def test_exact_neighbours_and_snn_match_seurat(dataset):
    ds, emb, nn, snn_r = dataset
    a = ad.AnnData(np.zeros((emb.shape[0], 1)), obsm={'X_pca': emb})
    out = build_neighbors(a, route='seurat', reduction='pca', nn_method='rann')
    got = out.obsp['snn']
    assert abs(got - snn_r).max() == 0 and got.nnz == snn_r.nnz
    knn = out.obsp['snn_nn'].tolil().rows
    assert all(set(row) == set(ref) for row, ref in zip(knn, nn))
    assert 'snn' not in a.obsp
    assert out.uns['sctidy']['snn_clustering']['build_snn_graph']['nn_method'] == 'rann'


def test_default_annoy_snn_matches_seurat_default(dataset):
    # Seurat FindNeighbors() default nn.method = 'annoy' (n.trees 50, search.k -1).
    ds, emb, nn, snn_r = dataset
    annoy_r = _snn(f'{ds}_annoy_snn.tsv', emb.shape[0])
    a = ad.AnnData(np.zeros((emb.shape[0], 1)), obsm={'X_pca': emb})
    out = build_neighbors(a, route='seurat', reduction='pca')
    got = out.obsp['snn']
    assert abs(got - annoy_r).max() == 0 and got.nnz == annoy_r.nnz
    assert out.uns['sctidy']['snn_clustering']['build_snn_graph']['nn_method'] == 'annoy'
    with pytest.raises(ValueError, match="nn_method must be 'annoy' or 'rann'"):
        build_neighbors(a, route='seurat', reduction='pca', nn_method='exact')
    with pytest.raises(ValueError, match="route='seurat' only"):
        build_neighbors(a, route='scanpy', reduction='pca', nn_method='rann')


def test_clusters_match_seurat(dataset):
    ds, emb, nn, snn_r = dataset
    cases = pd.read_csv(FIX / 'cases.tsv', sep='\t')
    raw = pd.read_csv(FIX / f'{ds}_raw.tsv', sep='\t')
    final = pd.read_csv(FIX / f'{ds}_clusters.tsv', sep='\t', dtype=str)
    a = ad.AnnData(np.zeros((emb.shape[0], 1)), obsp={'g': snn_r})
    for _, c in cases.iterrows():
        labels, _ = core.run_modularity_clustering(
            snn_r, resolution=c.resolution, algorithm=int(c.algorithm),
            modularity_function=int(c.modularity), random_seed=int(c.seed))
        np.testing.assert_array_equal(labels, raw[c['name']].to_numpy(), err_msg=c['name'])
        name = {1: 'louvain', 2: 'louvain_mlr', 3: 'slm'}[int(c.algorithm)]
        out = find_clusters(a, route='seurat', graph_key='g', resolutions=c.resolution,
                            cluster_method=name, modularity_function=int(c.modularity),
                            random_seed=int(c.seed))
        col = f'seurat_{name}_res_{format_resolution(c.resolution)}'
        np.testing.assert_array_equal(out.obs[col].astype(str).to_numpy(),
                                      final[c['name']].to_numpy(), err_msg=c['name'])


def test_leiden_matches_seurat(dataset):
    pytest.importorskip('leidenalg')
    if not (FIX / 'leiden_cases.tsv').exists():
        pytest.skip('Seurat Leiden fixture not generated (needs the reference R)')
    ds, emb, nn, snn_r = dataset
    cases = pd.read_csv(FIX / 'leiden_cases.tsv', sep='\t')
    final = pd.read_csv(FIX / f'{ds}_leiden_clusters.tsv', sep='\t', dtype=str)
    a = ad.AnnData(np.zeros((emb.shape[0], 1)), obsp={'g': snn_r})
    for _, c in cases.iterrows():
        out = find_clusters(a, route='seurat', graph_key='g', resolutions=c.resolution, cluster_method='leiden',
                            leiden_method='leidenbase', random_seed=int(c.seed))
        col = f'seurat_leiden_res_{format_resolution(c.resolution)}'
        np.testing.assert_array_equal(out.obs[col].astype(str).to_numpy(),
                                      final[c['name']].to_numpy(), err_msg=f"{ds} {c['name']}")
    record = out.uns['sctidy']['cluster_columns'][col]
    assert (record['algorithm'], record['implementation']) == (
        'leiden', 'leidenalg_rbconfiguration_unweighted')


def test_leiden_igraph_matches_seurat(dataset):
    pytest.importorskip('igraph')
    if not (FIX / 'leiden_cases.tsv').exists():
        pytest.skip('Seurat Leiden fixture not generated (needs the reference R)')
    ds, emb, nn, snn_r = dataset
    cases = pd.read_csv(FIX / 'leiden_cases.tsv', sep='\t')
    final = pd.read_csv(FIX / f'{ds}_leiden_igraph_clusters.tsv', sep='\t', dtype=str)
    a = ad.AnnData(np.zeros((emb.shape[0], 1)), obsp={'g': snn_r})
    for _, c in cases.iterrows():
        out = find_clusters(a, route='seurat', graph_key='g', resolutions=c.resolution,
                            cluster_method='leiden', random_seed=int(c.seed))
        col = f'seurat_leiden_igraph_res_{format_resolution(c.resolution)}'
        np.testing.assert_array_equal(out.obs[col].astype(str).to_numpy(),
                                      final[c['name']].to_numpy(), err_msg=f"{ds} {c['name']}")
    record = out.uns['sctidy']['cluster_columns'][col]
    assert (record['algorithm'], record['implementation'], record['leiden_method']) == (
        'leiden_igraph', 'igraph_leiden_modularity_weighted', 'igraph')


def test_leiden_igraph_restores_the_igraph_generator():
    import random
    ig = pytest.importorskip('igraph')
    graph, weights = core.leiden_igraph_graph(sparse.csr_matrix(np.ones((6, 6))))
    core.run_leiden_igraph(graph, weights, resolution=0.8, random_seed=3)
    ig.set_random_number_generator(random)
    random.seed(5)
    expected = ig.Graph.Erdos_Renyi(30, 0.2).get_edgelist()
    random.seed(5)
    assert ig.Graph.Erdos_Renyi(30, 0.2).get_edgelist() == expected
    random.seed(5)
    core.run_leiden_igraph(graph, weights, resolution=0.8, random_seed=3)
    random.seed(5)
    assert ig.Graph.Erdos_Renyi(30, 0.2).get_edgelist() == expected


def test_leiden_ignores_snn_weights_as_seurat():
    """The hard graph separates weighted from unweighted Leiden, so the fixture discriminates."""
    leidenalg = pytest.importorskip('leidenalg')
    import igraph as ig
    if not (FIX / 'leiden_cases.tsv').exists():
        pytest.skip('Seurat Leiden fixture not generated (needs the reference R)')
    n = np.fromfile(FIX / 'hard_embedding.f64', '<f8').size // DIMS['hard']
    snn = _snn('hard_snn.tsv', n)
    final = pd.read_csv(FIX / 'hard_leiden_clusters.tsv', sep='\t', dtype=str)
    coo = sparse.csc_matrix(snn).tocoo()
    graph = ig.Graph(n=n, edges=list(zip(coo.row.tolist(), coo.col.tolist())), directed=True)
    weighted = leidenalg.find_partition(graph, leidenalg.RBConfigurationVertexPartition,
                                        weights=coo.data.tolist(), resolution_parameter=0.8,
                                        seed=1, n_iterations=10)
    labels = (np.asarray(weighted.membership) + 1).astype(str)
    assert not np.array_equal(labels, final['leiden_r0.8_s0'].to_numpy())


def test_leiden_argument_checks():
    pytest.importorskip('leidenalg')
    a = ad.AnnData(np.zeros((4, 1)), obsp={'g': sparse.csr_matrix(np.ones((4, 4)) - np.eye(4))})
    with pytest.raises(ValueError, match='modularity_function'):
        find_clusters(a, route='seurat', graph_key='g', cluster_method='leiden', modularity_function=2)
    with pytest.raises(ValueError, match='cluster_method'):
        find_clusters(a, route='seurat', graph_key='g', cluster_method='walktrap')
    with pytest.raises(ValueError, match="cluster_method='leiden' only"):
        find_clusters(a, route='seurat', graph_key='g', cluster_method='louvain', leiden_method='igraph')
    with pytest.raises(ValueError, match='leiden_method must be'):
        find_clusters(a, route='seurat', graph_key='g', cluster_method='leiden', leiden_method='walktrap')
    with pytest.raises(ValueError, match="route='seurat' only"):
        find_clusters(a, route='scanpy', cluster_method='leiden', leiden_method='igraph')


def test_group_singletons_matches_seurat():
    if not (FIX / 'singletons.tsv').exists():
        pytest.skip('Seurat SNN/Louvain fixture not generated (needs the reference R)')
    s = pd.read_csv(FIX / 'singletons.tsv', sep='\t', dtype=str)
    snn = _snn('singletons_snn.tsv', len(s))
    ids, n_single = core.group_singletons(s['ids_in'].to_numpy(), snn)
    assert n_single == 2
    np.testing.assert_array_equal(ids, s['ids_out'].to_numpy())
