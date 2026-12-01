"""sc_snn_clustering vs Seurat 6.0.1 FindNeighbors/FindClusters (benchmarks/seurat_snn_louvain;
R 4.6.2, RANN 2.6.3).

The fixture uses exact neighbours (nn.method='rann') so graph and labels are
compared for identity: SNN weights bitwise, labels for algorithms 1-3,
resolutions 0.3/0.8/1.5, seeds 0/7, plus the alternative modularity function.
"""
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy import _seurat_louvain as core
from sctidy.sc_snn_clustering import build_snn_graph, find_snn_clusters
from sctidy._api_utils import format_resolution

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
    out = build_snn_graph(a, reduction='pca')
    got = out.obsp['snn']
    assert abs(got - snn_r).max() == 0 and got.nnz == snn_r.nnz
    knn = out.obsp['snn_nn'].tolil().rows
    assert all(set(row) == set(ref) for row, ref in zip(knn, nn))
    assert 'snn' not in a.obsp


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
        out = find_snn_clusters(a, graph_key='g', resolutions=c.resolution, algorithm=int(c.algorithm),
                                modularity_function=int(c.modularity), random_seed=int(c.seed))
        name = {1: 'louvain', 2: 'louvain_mlr', 3: 'slm'}[int(c.algorithm)]
        col = f'seurat_{name}_res_{format_resolution(c.resolution)}'
        np.testing.assert_array_equal(out.obs[col].astype(str).to_numpy(),
                                      final[c['name']].to_numpy(), err_msg=c['name'])


def test_group_singletons_matches_seurat():
    if not (FIX / 'singletons.tsv').exists():
        pytest.skip('Seurat SNN/Louvain fixture not generated (needs the reference R)')
    s = pd.read_csv(FIX / 'singletons.tsv', sep='\t', dtype=str)
    snn = _snn('singletons_snn.tsv', len(s))
    ids, n_single = core.group_singletons(s['ids_in'].to_numpy(), snn)
    assert n_single == 2
    np.testing.assert_array_equal(ids, s['ids_out'].to_numpy())
