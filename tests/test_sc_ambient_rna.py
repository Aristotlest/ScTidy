import copy
import numpy as np
import pandas as pd
import pytest
import anndata as ad
from scipy import sparse
from sctidy.qc.ambient_rna import (
    _alloc,
    estimate_ambient_profile as profile_fn,
    estimate_ambient_contamination as estimate,
    correct_ambient_counts as correct,
)


def fixture(dense=False):
    x = np.array([[8, 2, 0], [2, 8, 0], [1, 9, 0], [9, 1, 0],
                  [1, 19, 0], [9, 11, 0], [18, 2, 0], [2, 18, 0]])
    a = ad.AnnData(x if dense else sparse.csr_matrix(x),
        obs=pd.DataFrame({'capture': ['A']*2+['B']*2+['A']*2+['B']*2,
                          'cluster': ['k']*8, 'other': list(range(8))},
                         index=['e1','e2','e3','e4','c1','c2','c3','c4']),
        var=pd.DataFrame(index=['g1','g2','zero']))
    a.uns['nested'] = {'array': np.array([1, 2])}
    p = profile_fn(a, source='X', capture_column='capture', raw_unfiltered=True,
                   counts_source=True, called_cells=['c1','c2','c3','c4'])
    return a, a[4:].copy(), p


def run(c, p, rho=.2, **kw):
    return correct(c, profile=p, contamination=rho, source='X', capture_column='capture', counts_source=True, **kw)


def test_alloc_independent():
    got, rem = _alloc(6, [1, 10, 10], [.8, .1, .1])
    np.testing.assert_allclose(got, [1, 2.5, 2.5]); assert rem == 0
    got, rem = _alloc(5, [1, 100], [1, 0])
    np.testing.assert_equal(got, [1, 0]); assert rem == 4
    for target, lims, ws in [(0,[2],[1]), (4,[0],[1]), (3,[2],[0])]:
        got, rem = _alloc(target, lims, ws)
        assert np.isfinite(got).all() and got.sum()+rem == target


@pytest.mark.parametrize('dense', [False, True])
def test_profiles_separate_axes_nonmutation(dense):
    a, c, p = fixture(dense)
    before = c.copy(); raw_before = a.copy(); old = copy.deepcopy(p)
    np.testing.assert_allclose(p['profile'].to_numpy(), [[.5,.5],[.5,.5],[0,0]])
    # Distinct capture backgrounds, never summed across channels.
    aa = a.copy(); aa.X = sparse.csr_matrix(aa.X)
    aa.X[0, 0] = 18
    pp = profile_fn(aa, source='X', capture_column='capture', raw_unfiltered=True, counts_source=True, called_cells=list(c.obs_names))
    assert pp['profile'].loc['g1','A'] != pp['profile'].loc['g1','B']
    out = run(c, p)
    assert sparse.isspmatrix_csr(out['corrected_counts'])
    assert out['corrected_counts'].dtype == float
    assert out['corrected_counts'].shape == c.shape
    pd.testing.assert_frame_equal(out['obs'], c.obs)
    np.testing.assert_array_equal(sparse.csr_matrix(c.X).toarray(), sparse.csr_matrix(before.X).toarray())
    np.testing.assert_array_equal(sparse.csr_matrix(a.X).toarray(), sparse.csr_matrix(raw_before.X).toarray())
    pd.testing.assert_frame_equal(c.var, before.var)
    np.testing.assert_array_equal(c.uns['nested']['array'], before.uns['nested']['array'])
    pd.testing.assert_frame_equal(p['profile'], old['profile'])
    out['obs'].iloc[0,2] = 999
    assert c.obs.iloc[0,2] != 999
    assert out['corrected_counts'][:,2].nnz == 0
    cc = c[:, ['zero','g2','g1']].copy()
    reordered = run(cc, p)['corrected_counts'][:,[2,1,0]]
    np.testing.assert_allclose(reordered.toarray(), run(c,p)['corrected_counts'].toarray())


def test_nested_obs_metadata_detached():
    _, c, p = fixture()
    c.obs['nested_metadata'] = [[1], [2], [3], [4]]
    c.obs['nested_dict'] = [{'items': [i]} for i in range(4)]
    before_lists = copy.deepcopy(c.obs['nested_metadata'].tolist())
    before_dicts = copy.deepcopy(c.obs['nested_dict'].tolist())
    out = run(c, p)
    assert c.obs['nested_metadata'].tolist() == before_lists
    assert c.obs['nested_dict'].tolist() == before_dicts
    out['obs'].iloc[0]['nested_metadata'].append(99)
    out['obs'].iloc[0]['nested_dict']['items'].append(99)
    assert c.obs['nested_metadata'].tolist() == before_lists
    assert c.obs['nested_dict'].tolist() == before_dicts
    c.obs.iloc[1]['nested_metadata'].append(88)
    assert out['obs'].iloc[1]['nested_metadata'] == [2]


def test_nested_profile_estimate_mask_and_params_detached():
    _, c, p = fixture()
    for name in ['counters', 'raw_membership']:
        p[name]['nested_metadata'] = [{'items': [i]} for i in range(len(p[name]))]
    p['params']['nested_metadata'] = {'items': [1]}
    p['params']['nested_table'] = pd.DataFrame({'items': [[2]]})
    mask = pd.DataFrame({'neg': [True, False, False, True]}, index=c.obs_names)
    mask.attrs['nested_metadata'] = {'items': [3]}
    genes = {'neg': ['g1']}
    r = estimate(c, profile=p, negative_gene_sets=genes, cell_mask=mask,
                 source='X', capture_column='capture', counts_source=True)
    out = run(c, p, r)
    for returned in [r['profile'], out['profile']]:
        for name in ['counters', 'raw_membership']:
            assert p[name].iloc[0]['nested_metadata'] == {'items': [0]}
            returned[name].iloc[0]['nested_metadata']['items'].append(99)
            assert p[name].iloc[0]['nested_metadata'] == {'items': [0]}
        returned['params']['nested_metadata']['items'].append(99)
        returned['params']['nested_table'].iloc[0]['items'].append(99)
        assert p['params']['nested_metadata'] == {'items': [1]}
        assert p['params']['nested_table'].iloc[0]['items'] == [2]
    r['cell_mask'].iloc[0, 0] = False
    r['cell_mask'].attrs['nested_metadata']['items'].append(99)
    r['params']['negative_gene_sets']['neg'].append('g2')
    assert mask.iloc[0, 0]
    assert mask.attrs['nested_metadata'] == {'items': [3]}
    assert genes == {'neg': ['g1']}


def test_poisson_ratio():
    _, c, p = fixture()
    mask = pd.DataFrame({'neg': [True, False, False, True]}, index=c.obs_names)
    r = estimate(c, profile=p, negative_gene_sets={'neg':['g1']}, cell_mask=mask,
                 source='X', capture_column='capture', counts_source=True)
    np.testing.assert_allclose(r['estimates'].rho, [.1,.2])
    assert r['params']['ci'] is None
    out = run(c, p, r)
    np.testing.assert_allclose(out['diagnostics'].rho, [.1,.1,.2,.2])
    for bad in [mask.iloc[::-1], mask.astype(int), mask.assign(neg=False)]:
        with pytest.raises(ValueError):
            estimate(c, profile=p, negative_gene_sets={'neg':['g1']}, cell_mask=bad,
                     source='X', capture_column='capture', counts_source=True)
    with pytest.raises(ValueError, match='zero support'):
        estimate(c, profile=p, negative_gene_sets={'neg':['zero']}, cell_mask=mask,
                 source='X', capture_column='capture', counts_source=True)


def test_cluster_weighted_expansion():
    _, c, p = fixture()
    rho = pd.Series([.1,.4,.2,.3], index=c.obs_names)
    u = run(c,p,rho)
    k = run(c,p,rho,cluster_column='cluster')
    assert not np.allclose(k['corrected_counts'].toarray(), u['corrected_counts'].toarray())
    # A: aggregate target=10, per-gene removal=5, expected weights 2:8.
    np.testing.assert_allclose(k['corrected_counts'].toarray()[:2,:2], [[0,18],[5,7]])
    for out in [u,k]:
        x = out['corrected_counts'].toarray()
        assert (x>=0).all() and (x<=c.X.toarray()).all()
        np.testing.assert_allclose(out['capture_diagnostics'].actual_removed, [10,10])
        np.testing.assert_allclose(out['capture_diagnostics'].unallocated, 0, atol=1e-12)
    # Cluster cell removal need not equal individual target.
    assert not np.allclose(k['diagnostics'].target_removed, k['diagnostics'].actual_removed)


def test_fraction_rounding_rng_memory():
    _, c, p = fixture()
    np.random.seed(91); state = np.random.get_state()
    a = run(c,p,.123,round_to_int=True,random_seed=7)
    b = run(c,p,.123,round_to_int=True,random_seed=7)
    np.testing.assert_array_equal(a['corrected_counts'].toarray(),b['corrected_counts'].toarray())
    np.testing.assert_array_equal(state[1],np.random.get_state()[1])
    assert (a['corrected_counts'].data % 1 == 0).all()
    assert (run(c,p,.123)['corrected_counts'].data % 1 != 0).any()
    np.testing.assert_array_equal(run(c,p,0)['corrected_counts'].toarray(), c.X.toarray())
    with pytest.raises(MemoryError): run(c,p,max_dense_bytes=1)


@pytest.mark.parametrize('rho',[True, False, -.1, 1, 1.1, np.nan, np.inf, '0.1', [.1]*4])
def test_invalid_rho(rho):
    _, c, p = fixture()
    with pytest.raises(ValueError): run(c,p,rho)


@pytest.mark.parametrize('kw',[{'round_to_int':1},{'random_seed':True},{'random_seed':-1},{'max_dense_bytes':False},{'cluster_column':'absent'}])
def test_invalid_options(kw):
    _, c, p = fixture()
    with pytest.raises(ValueError): run(c,p,**kw)


def test_exact_matching_and_sources():
    a,c,p=fixture()
    for mode in ['counts','capture','barcode','genes']:
        b=c.copy()
        if mode=='counts': b.X.data[0] += 1
        if mode=='capture': b.obs.iloc[0,0]='B'
        if mode=='barcode': b.obs_names=['z','c2','c3','c4']
        if mode=='genes': b=b[:,:2].copy()
        with pytest.raises(ValueError): run(b,p)
    with pytest.raises(ValueError): run(c,p,pd.Series(.1,index=c.obs_names[::-1]))
    with pytest.raises(ValueError):
        correct(c,profile=p,contamination=.1,source='X',capture_column='capture')
    c.uns['sctidy']={'sources':{'X':{'kind':'counts'}}}
    correct(c,profile=p,contamination=.1,source='X',capture_column='capture')
    c.uns['sctidy']['sources']['X']['kind']='normalized'
    with pytest.raises(ValueError): run(c,p)
    a,c,p=fixture()
    c.layers['counts']=c.X.copy()
    correct(c,profile=p,contamination=.1,source='layer:counts',capture_column='capture',counts_source=True)
    c.raw=c.copy(); small=c[:,:2].copy()
    z=correct(small,profile=p,contamination=.1,source='raw',capture_column='capture',counts_source=True)
    assert z['corrected_counts'].shape==(4,3)


@pytest.mark.parametrize('mode',['float','bool','negative','nan','duplicate','badid','missingcap'])
def test_invalid_input(mode):
    a,c,p=fixture()
    if mode in ['float','negative','nan']:
        c.X=c.X.astype(float); c.X.data[0]={'float':.5,'negative':-1,'nan':np.nan}[mode]
    if mode=='bool': c.X=c.X.astype(bool)
    if mode=='duplicate': c.obs_names=['c1']*4
    if mode=='badid': c.var_names=['g1','', 'zero']
    if mode=='missingcap': c.obs.iloc[0,0]=None
    with pytest.raises((ValueError,TypeError)): run(c,p)


def test_zero_cells_and_expansion_exhaustion():
    a,c,p=fixture()
    # A gene exists only in a zero-weight cell: partial cluster removal is unreachable.
    a.X = sparse.csr_matrix(a.X)
    a.X[4,0]=0; a.X[4,1]=20
    a.X[5,0]=20; a.X[5,1]=0
    c=a[4:].copy()
    p=profile_fn(a,source='X',capture_column='capture',counts_source=True,
                 raw_unfiltered=True,called_cells=list(c.obs_names))
    rho=pd.Series([.2,0,.2,.2],index=c.obs_names)
    out=run(c,p,rho,cluster_column='cluster')
    assert out['capture_diagnostics'].loc['A','unallocated']==2
    assert out['diagnostics'].loc['c2','actual_removed']==0
    # Zero-total cells are valid original-count members.
    a.X[4,:]=0; c=a[4:].copy()
    p=profile_fn(a,source='X',capture_column='capture',counts_source=True,
                 raw_unfiltered=True,called_cells=list(c.obs_names))
    for k in [None,'cluster']:
        out=run(c,p,cluster_column=k)
        assert out['corrected_counts'][0].nnz==0
        assert np.isfinite(out['corrected_counts'].data).all()
    with pytest.raises(ValueError):
        estimate(c,profile=p,negative_gene_sets={'a':['g1'],'b':['g1']},
                 cell_mask=pd.DataFrame(True,index=c.obs_names,columns=['a','b']),
                 source='X',capture_column='capture',counts_source=True)


def test_cell_reorder_capture_failure_and_zero_mle():
    a,c,p=fixture()
    cc=c[::-1].copy()
    np.testing.assert_allclose(run(cc,p)['corrected_counts'].toarray()[::-1],
                               run(c,p)['corrected_counts'].toarray())
    bad=c.copy();bad.obs['capture']=['C']*4
    with pytest.raises(ValueError):run(bad,p)
    pbad=copy.deepcopy(p);pbad['profile'].columns=['A','A']
    with pytest.raises(ValueError):run(c,pbad)
    a.X[4,0]=0; c=a[4:].copy()
    p=profile_fn(a,source='X',capture_column='capture',counts_source=True,
                 raw_unfiltered=True,called_cells=list(c.obs_names))
    mask=pd.DataFrame({'n':[True,False,False,True]},index=c.obs_names)
    r=estimate(c,profile=p,negative_gene_sets={'n':['g1']},cell_mask=mask,
               source='X',capture_column='capture',counts_source=True)
    assert r['estimates'].loc['A','rho']==0
    mask['n']=[False,True,True,False]
    with pytest.raises(ValueError,match='rho'):
        estimate(c,profile=p,negative_gene_sets={'n':['g1']},cell_mask=mask,
                 source='X',capture_column='capture',counts_source=True)


def test_unattainable_and_strict_bounds():
    a,c,p=fixture()
    p['profile'].loc[:,:]=np.array([[0],[0],[1]])
    out=run(c,p,.2)
    np.testing.assert_allclose(out['corrected_counts'].toarray(),c.X.toarray())
    np.testing.assert_allclose(out['capture_diagnostics'].unallocated,[8,8])
    with pytest.warns(UserWarning) as w: run(c,p,.6)
    assert len(w)==1
    for params in [{'raw_unfiltered':False},{'soup_range':(True,100)}, {'soup_range':(100,100)}, {'soup_range':(20,21)}]:
        kw=dict(source='X',capture_column='capture',counts_source=True,raw_unfiltered=True);kw.update(params)
        with pytest.raises(ValueError): profile_fn(a,**kw)
    q=profile_fn(a,source='X',capture_column='capture',counts_source=True,raw_unfiltered=True,soup_range=(0,20))
    np.testing.assert_array_equal(q['counters'].n_droplets,[2,2])
