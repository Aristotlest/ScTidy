"""build_neighbors / find_clusters: one public entry per step, Scanpy and Seurat routes by route."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.pp import dimensionality as d
from sctidy.clustering import graph_clusters as gc
from sctidy.clustering import snn_clusters as sc
from sctidy.pp import snn_graph as s
from sctidy.core.history import get_history
from sctidy.core.tidy_object import sctidy_object


def _blobs(seed=3, n=40):
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0]], dtype=float)
    x = np.vstack([c + rng.normal(size=(n, 3)) for c in centres])
    return ad.AnnData(np.zeros((x.shape[0], 1)), obsm={'X_pca': x},
                      obs=pd.DataFrame(index=[f'c{i}' for i in range(x.shape[0])]))


@pytest.mark.parametrize('function', [d.build_neighbors, gc.find_clusters])
def test_method_is_validated(function):
    extra = {'reduction': 'pca'} if function is d.build_neighbors else {}
    for bad in ('Scanpy', 'umap', 1):
        with pytest.raises(ValueError, match="route must be 'scanpy' or 'seurat'"):
            function(_blobs(), route=bad, **extra)


def test_route_only_arguments_raise_on_the_other_route():
    a = _blobs()
    with pytest.raises(ValueError, match="prune_snn apply to route='seurat' only"):
        d.build_neighbors(a, route='scanpy', reduction='pca', prune_snn=0.1)
    with pytest.raises(ValueError, match="random_seed apply to route='scanpy' only"):
        d.build_neighbors(a, route='seurat', reduction='pca', random_seed=1)
    for name, value in (('modularity_function', 1), ('n_start', 5), ('n_iter', 5),
                        ('group_singletons', False)):
        with pytest.raises(ValueError, match=f"{name} apply to route='seurat' only"):
            gc.find_clusters(a, route='scanpy', **{name: value})


def test_route_defaults():
    a = _blobs()
    # Without route both steps take the Seurat route ('sctidy' workflow: weighted igraph Leiden).
    implicit = gc.find_clusters(d.build_neighbors(a, reduction='pca'))
    explicit = gc.find_clusters(d.build_neighbors(a, route='seurat', reduction='pca'), route='seurat',
                               cluster_method='leiden', leiden_method='igraph')
    assert (implicit.obsp['snn'] != explicit.obsp['snn']).nnz == 0
    pd.testing.assert_series_equal(implicit.obs['seurat_leiden_igraph_res_0_8'],
                                   explicit.obs['seurat_leiden_igraph_res_0_8'])
    scanpy_graph = d.build_neighbors(a, route='scanpy', reduction='pca')
    assert scanpy_graph.uns['neighbors']['params']['n_neighbors'] == 15
    assert {'distances', 'connectivities'} <= set(scanpy_graph.obsp)
    seurat_graph = d.build_neighbors(a, route='seurat', reduction='pca')
    record = seurat_graph.uns['sctidy']['snn_clustering']['build_snn_graph']
    assert record['k_param'] == 20 and record['prune_snn'] == pytest.approx(1 / 15)
    assert {'snn', 'snn_nn'} <= set(seurat_graph.obsp)
    scanpy_clusters = gc.find_clusters(scanpy_graph, route='scanpy')
    assert 'scanpy_leiden_res_1_0' in scanpy_clusters.obs
    seurat_clusters = gc.find_clusters(seurat_graph, route='seurat')
    assert 'seurat_leiden_igraph_res_0_8' in seurat_clusters.obs


def test_routes_equal_the_private_implementations():
    a = _blobs()
    public = d.build_neighbors(a, route='seurat', reduction='pca', dims=2, n_neighbors=12)
    private = s._build_snn_graph(a, reduction='pca', n_dims=2, k_param=12)
    assert (public.obsp['snn'] != private.obsp['snn']).nnz == 0
    public = gc.find_clusters(private, route='seurat', cluster_method='slm', resolutions=[0.4, 0.9],
                             random_seed=4, n_start=3)
    direct = sc._find_snn_clusters(private, resolutions=[0.4, 0.9], algorithm=3, random_seed=4,
                                  n_start=3)
    for column in ('seurat_slm_res_0_4', 'seurat_slm_res_0_9'):
        pd.testing.assert_series_equal(public.obs[column], direct.obs[column])
    graph = d._build_scanpy_neighbors(a, reduction='pca', n_neighbors=10)
    public = gc.find_clusters(graph, route='scanpy', resolutions=0.5, random_seed=2)
    direct = gc._cluster_leiden(graph, neighbors_key='neighbors', resolution=0.5, random_seed=2,
                               key_added='scanpy_leiden_res_0_5')
    pd.testing.assert_series_equal(public.obs['scanpy_leiden_res_0_5'],
                                   direct.obs['scanpy_leiden_res_0_5'])


def test_history_records_the_public_name_with_method():
    out = gc.find_clusters(d.build_neighbors(_blobs(), route='seurat', reduction='pca'),
                          route='seurat')
    steps = get_history(out)['function'].tolist()
    assert steps[-2:] == ['build_neighbors', 'find_clusters']
    # The route is in the effective call (defaults overlaid by explicit params).
    last = get_history(out).iloc[-1]
    assert {**last['defaults'], **last['params']}['route'] == 'seurat'
    scanpy = gc.find_clusters(d.build_neighbors(_blobs(), route='scanpy', reduction='pca'),
                             route='scanpy')
    last = get_history(scanpy).iloc[-1]
    assert {**last['defaults'], **last['params']}['route'] == 'scanpy'


def test_object_facade_sets_idents_to_the_last_column():
    obj = sctidy_object(_blobs())
    obj = obj.build_neighbors(route='seurat', reduction='pca')
    out = obj.find_clusters(route='seurat', resolutions=[0.3, 0.6])
    assert isinstance(out, sctidy_object) and out is not obj
    assert out.adata.uns['sctidy']['defaults']['idents'] == 'seurat_leiden_igraph_res_0_6'
    scanpy_obj = obj.build_neighbors(route='scanpy', reduction='pca', n_neighbors=10)
    assert scanpy_obj.find_clusters(route='scanpy', resolutions=[0.5], inplace=True) is scanpy_obj
    assert scanpy_obj.adata.uns['sctidy']['defaults']['idents'] == 'scanpy_leiden_res_0_5'
    assert get_history(scanpy_obj)['function'].iloc[-1] == 'sctidy_object.find_clusters'
    with pytest.raises(ValueError, match='route'):
        obj.find_clusters(route='monocle3')


@pytest.mark.parametrize('workflow, column', [('sctidy', 'seurat_leiden_igraph_res_0_6'),
                                              ('seurat_default', 'seurat_louvain_res_0_6'),
                                              ('scanpy_default', 'scanpy_leiden_res_0_6')])
def test_object_facade_follows_the_workflow_route(workflow, column):
    obj = sctidy_object(_blobs()).set_workflow(workflow)
    obj = obj.build_neighbors(reduction='pca', **({'n_neighbors': 10} if workflow == 'scanpy_default' else {}))
    out = obj.find_clusters(resolutions=[0.3, 0.6])
    assert column in out.adata.obs
    assert out.adata.uns['sctidy']['defaults']['idents'] == column
