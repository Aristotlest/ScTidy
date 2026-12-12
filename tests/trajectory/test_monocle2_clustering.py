import copy
import random
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sctidy.trajectory.monocle2_clustering import prepare_monocle2_knn_graph, cluster_monocle2_cells


def fixture():
    x = pd.DataFrame([[0,0],[0,0],[1,0],[4,0],[4,1],[5,1]], index=list('abcdef'))
    m = pd.DataFrame({'celltype': pd.Categorical(['A']*3+['B']*3, categories=['A','B','unused']),
                      'State': [7]*6}, index=x.index[::-1])
    return x,m


def test_fixed_source_edges():
    x,m = fixture()
    nn = np.array([[1,2],[0,2],[0,1],[4,5],[3,5],[3,4]])
    r = prepare_monocle2_knn_graph(x,m,k=2,weight=True,neighbors=nn)
    assert r['graph'].ecount() == 12
    assert r['graph'].is_multiple().count(True) == 6
    assert r['graph'].vcount() == 6
    np.testing.assert_array_equal(r['edges']['weight'], np.ones(12))
    assert r['edges']['from'].tolist() == list('aabbccddeeff')
    nn = np.array([[1],[0],[3],[2],[5],[4]])
    r = prepare_monocle2_knn_graph(x,m,k=1,weight=True,neighbors=nn)
    assert (r['edges']['weight'] == 1).all()  # u=0 source quirk


def test_ties_zero_distances_and_immutability():
    x,m = fixture()
    oldx, oldm = x.copy(deep=True), m.copy(deep=True)
    r = prepare_monocle2_knn_graph(x,m,k=2)
    assert r['neighbors'].loc['a'].tolist() == [1,2]
    assert r['neighbors'].loc['b'].tolist() == [0,2]
    assert_frame_equal(x,oldx)
    assert_frame_equal(m,oldm)
    assert_frame_equal(r['cells'],m.loc[x.index])
    with pytest.raises(MemoryError):
        prepare_monocle2_knn_graph(x,m,k=2,max_memory_bytes=1)


@pytest.mark.parametrize('method',['leiden','louvain'])
def test_partition_rng_and_metadata(method):
    x,m = fixture()
    old = m.copy(deep=True)
    py = random.getstate()
    nr = np.random.get_state()
    r = cluster_monocle2_cells({'embedding':x,'metadata':m},k=2,method=method,louvain_iter=3,random_seed=19)
    s = cluster_monocle2_cells(x,m,k=2,method=method,louvain_iter=3,random_seed=19)
    assert r['cells']['Cluster'].tolist() == s['cells']['Cluster'].tolist()
    assert r['diagnostics']['modularity'] == pytest.approx(.5)
    assert r['cells']['Cluster'].nunique() == 2
    assert_frame_equal(m,old)
    assert_frame_equal(r['cells'].drop(columns='Cluster'),m.loc[x.index])
    assert random.getstate() == py
    now = np.random.get_state()
    assert nr[0] == now[0] and np.array_equal(nr[1],now[1]) and nr[2:] == now[2:]
    if method == 'leiden':
        assert r['diagnostics']['objective'].startswith('CPMVertex')
        assert r['diagnostics']['quality'] == pytest.approx(22.8)
    with pytest.raises(ValueError,match='explicit_cluster'):
        cluster_monocle2_cells(x,r['cells'],k=2)
    t = cluster_monocle2_cells(x,r['cells'],k=2,explicit_cluster=True)
    assert t['cells']['celltype'].equals(r['cells']['celltype'])


@pytest.mark.parametrize('kw', [dict(k=True),dict(k=1.5),dict(k=5),dict(k=0),dict(random_seed=True),
    dict(random_seed=-1),dict(louvain_iter=0),dict(louvain_iter=1.5),dict(weight=1),
    dict(resolution=np.nan),dict(resolution=True),dict(resolution='0.1'),dict(explicit_cluster=1),
    dict(method='densityPeak')])
def test_bad_parameters(kw):
    x,m = fixture()
    with pytest.raises(ValueError):
        cluster_monocle2_cells(x,m,**kw)


@pytest.mark.parametrize('kind',['nan','complex','bool','object','duplicate','missing','wrongmeta'])
def test_bad_inputs(kind):
    x,m = fixture()
    if kind == 'nan': x.iloc[0,0] = np.nan
    if kind == 'complex': x = x.astype(complex)
    if kind == 'bool': x = x.astype(bool)
    if kind == 'object': x = x.astype(str)
    if kind == 'duplicate': x.index = list('aabcde')
    if kind == 'missing': x.index = ['a','b',None,'d','e','f']
    if kind == 'wrongmeta': m = m.iloc[:-1]
    with pytest.raises(ValueError):
        prepare_monocle2_knn_graph(x,m,k=2)


def test_duplicate_all_and_fixed_validation():
    x,m = fixture()
    x[:] = 0
    r = prepare_monocle2_knn_graph(x,m,k=2)
    assert r['neighbors'].loc['f'].tolist() == [0,1]
    for nn in [np.zeros((6,2)),np.zeros((6,2),int),np.full((6,2),7)]:
        with pytest.raises(ValueError):
            prepare_monocle2_knn_graph(x,m,k=2,neighbors=nn)


def test_reuse_principal_first_ties_not_state():
    x,m = fixture()
    fit = {'Z': x.to_numpy().T, 'Y': np.array([[0,0,5],[0,0,1]]),
           'cell_ids': list(x.index), 'parameters': {'gamma':10,'n_centers':3}}
    before = copy.deepcopy(fit)
    r = cluster_monocle2_cells(method='DDRTree',principal_result=fit,metadata=m)
    assert r['cells']['Cluster'].astype(int).tolist() == [1,1,1,3,3,3]
    assert (r['cells']['State'] == 7).all()
    assert r['parameters']['actual_ddrtree_parameters']['gamma'] == 10
    np.testing.assert_array_equal(before['Z'],fit['Z'])
    with pytest.raises(ValueError):
        cluster_monocle2_cells(method='DDRTree',principal_result=fit,metadata=m,n_clusters=2)


def test_reusable_graph_weighted_source_and_rng_custom():
    import igraph as ig
    x,m = fixture()
    nn = np.array([[1,2],[0,2],[3,4],[4,5],[5,3],[3,4]])
    graph = prepare_monocle2_knn_graph(x,m,k=2,weight=True,neighbors=nn)
    # u>0 gives 1/3, u=0 retains 1; normalization maximum remains 1.
    assert set(np.round(graph['edges']['weight'],8)) == {1.,round(1/3,8)}
    class Untouched:
        def random(self):
            raise AssertionError('caller igraph generator was consumed')
        def randint(self,a,b):
            raise AssertionError('caller igraph generator was consumed')
        def gauss(self,a,b):
            raise AssertionError('caller igraph generator was consumed')
    ig.set_random_number_generator(Untouched())
    try:
        r = cluster_monocle2_cells(graph_result=graph,method='leiden',random_seed=7)
        assert r['parameters']['k'] == 2 and r['parameters']['weight']
        assert_frame_equal(r['edges'],graph['edges'])
    finally:
        ig.set_random_number_generator(None)


def test_counts_actual_ddrtree():
    rng = np.random.default_rng(9)
    counts = pd.DataFrame(rng.poisson(5,(12,16)),index=[f'g{i}' for i in range(12)],columns=[f'c{i}' for i in range(16)])
    meta = pd.DataFrame({'celltype':['A']*16},index=counts.columns)
    before = counts.copy()
    r = cluster_monocle2_cells(method='DDRTree',counts=counts,metadata=meta,
        ordering_genes=counts.index.tolist(),n_clusters=3,
        ddrtree_options={'max_iter':3, 'lambda_value':2.})
    assert r['principal_result']['parameters']['gamma'] == 100
    assert r['principal_result']['parameters']['lambda_'] == 2.
    assert r['principal_result']['Y'].shape[1] == 3
    z,y = r['principal_result']['Z'],r['principal_result']['Y']
    nearest = np.argmin(((z.T[:,None,:]-y.T[None,:,:])**2).sum(axis=2),axis=1)+1
    np.testing.assert_array_equal(r['cells']['Cluster'].astype(int),nearest)
    assert_frame_equal(counts,before)
    assert r['preprocessing']['ordering_genes'] == counts.index.tolist()
    with pytest.raises(ValueError, match='lambda_value'):
        cluster_monocle2_cells(method='DDRTree', counts=counts, metadata=meta,
            ordering_genes=counts.index.tolist(), n_clusters=3,
            ddrtree_options={'lambda_':2.})
