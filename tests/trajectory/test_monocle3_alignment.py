import copy
import random
import numpy as np
import pandas as pd
import pytest
import anndata as ad
from scipy import sparse
from sctidy.trajectory import monocle3_alignment as alignment
from sctidy.trajectory import _monocle3_mnn as core
from sctidy.core.tidy_object import sctidy_object


def fixture():
    rng = np.random.default_rng(23)
    x = rng.normal(size=(32, 4)); x[16:, 0] += 4
    a = ad.AnnData(sparse.csr_matrix(rng.poisson(3, (32, 9))),
        obs=pd.DataFrame({'batch': pd.Categorical(['a']*16+['b']*16),
            'u': rng.normal(size=32), 'u.dot': rng.normal(size=32),
            'u_dot': rng.normal(size=32), 'nested': [{'x': [1]} for _ in range(32)]},
            index=[f'bc-{i}' for i in range(32)]),
        var=pd.DataFrame({'nested': [{'x': [2]} for _ in range(9)]}, index=[f'g{i}' for i in range(9)]))
    a.layers['counts'] = a.X.copy(); a.raw = a.copy()
    a.obsm['X_pca'] = x; a.obsm['frame'] = pd.DataFrame({'v': np.arange(32)}, index=a.obs_names)
    a.obsp['keep'] = sparse.eye(32, format='csr'); a.varm['keep'] = np.ones((9, 2))
    a.uns['keep'] = {'nested': [1]}
    return a


def test_copy_metadata_rng_facade():
    a = fixture(); state = np.random.get_state(); py = random.getstate()
    out = sctidy_object(a).align_monocle3_cds(reduction='pca', alignment_group='batch', alignment_k=4).adata
    assert 'X_monocle3_aligned' not in a.obsm
    for key in ['X_pca','frame']:
        np.testing.assert_array_equal(out.obsm[key], a.obsm[key])
    for field in ['obs', 'var']:
        pd.testing.assert_frame_equal(getattr(out, field), getattr(a, field))
    assert out.obs_names.equals(a.obs_names)
    for aa, bb in [(out.X,a.X),(out.layers['counts'],a.layers['counts']), (out.raw.X,a.raw.X), (out.obsp['keep'],a.obsp['keep'])]:
        assert sparse.issparse(aa) and (aa != bb).nnz == 0
    np.testing.assert_array_equal(out.varm['keep'], a.varm['keep'])
    out.obs.iloc[0]['nested']['x'].append(8); out.var.iloc[0]['nested']['x'].append(8)
    out.raw.var.iloc[0]['nested']['x'].append(8); out.uns['keep']['nested'].append(8)
    assert a.obs.iloc[0]['nested']['x'] == [1]
    assert a.var.iloc[0]['nested']['x'] == [2] and a.raw.var.iloc[0]['nested']['x'] == [2]
    assert a.uns['keep']['nested'] == [1]
    now = np.random.get_state()
    assert state[0] == now[0] and state[2:] == now[2:]
    np.testing.assert_array_equal(state[1],now[1]); assert random.getstate() == py


def test_reproducible_inplace_and_atomic_failure():
    a = fixture(); b = alignment.align_monocle3_cds(a, reduction='pca', alignment_group='batch', alignment_k=3)
    np.random.seed(32)
    c = alignment.align_monocle3_cds(a, reduction='pca', alignment_group='batch', alignment_k=3)
    np.testing.assert_array_equal(b.obsm['X_monocle3_aligned'],c.obsm['X_monocle3_aligned'])
    with pytest.raises(ValueError, match='already exists'):
        alignment.align_monocle3_cds(b, reduction='pca', alignment_group='batch')
    a.obs.loc[a.obs_names[0],'batch'] = np.nan
    with pytest.raises(ValueError, match='missing'):
        alignment.align_monocle3_cds(a, reduction='pca', alignment_group='batch', inplace=True)
    assert 'X_monocle3_aligned' not in a.obsm
    a.obs['batch'] = 'single'
    assert alignment.align_monocle3_cds(a, reduction='pca', alignment_group='batch', inplace=True) is a
    np.testing.assert_array_equal(a.obsm['X_pca'], a.obsm['X_monocle3_aligned'])


def test_residual_intercept_and_names():
    a = fixture(); x=a.obsm['X_pca']
    formula='~ Q("u.dot") + u_dot + C(batch)'
    y = alignment.align_monocle3_cds(a, reduction='pca', residual_model_formula_str=formula)
    fit=y.uns['monocle3_alignment']['residual']; d=fit['design_matrix']; beta=fit['coefficients']
    np.testing.assert_allclose(y.obsm['X_monocle3_aligned'], x-d[:,1:]@beta[1:])
    y = alignment.align_monocle3_cds(a, reduction='pca', residual_model_formula_str='~ 1')
    np.testing.assert_array_equal(y.obsm['X_monocle3_aligned'],x)
    a.obs['alias'] = a.obs['u']
    for f in ['~ 0 + u', '~ u - 1', '~ u + alias', '~ Q("missing")', '~ __import__("os")', '~ u.dot']:
        with pytest.raises(ValueError):
            alignment.align_monocle3_cds(a, reduction='pca', residual_model_formula_str=f)
    a.obs.iloc[0,a.obs.columns.get_loc('u')]=np.nan
    with pytest.raises(ValueError):
        alignment.align_monocle3_cds(a, reduction='pca', residual_model_formula_str='~ u')
    alignment.align_monocle3_cds(a, reduction='pca', residual_model_formula_str='~ u_dot')


def test_residual_then_mnn():
    a=fixture()
    y=alignment.align_monocle3_cds(a, reduction='pca', alignment_group='batch', alignment_k=4,
        residual_model_formula_str='~ u')
    clean,_=alignment._residual_subtract(a.obsm['X_pca'],a.obs,'~ u')
    expected=core.reduced_mnn(clean,a.obs.batch,k=4)['corrected']
    np.testing.assert_array_equal(y.obsm['X_monocle3_aligned'],expected)


def test_boundary_k_labels_singleton_and_ties():
    x=np.array([[0.,0.],[0.,0.],[1.,0.],[1.,0.]])
    d,ix=core._knn(x,np.array([[0.5,0.]]),2)
    np.testing.assert_array_equal(ix,[[0,1]])
    # All tied duplicates are deterministic without a dense cell-square array.
    _,ix=core._knn(np.zeros((200,2)),np.zeros((20,2)),3)
    np.testing.assert_array_equal(ix,np.tile([0,1,2],(20,1)))
    for k in [1,20]:
        out=core.reduced_mnn(np.array([[0.,0.],[3.,1.],[4.,2.]]),['a','b','b'],k=k)
        assert np.isfinite(out['corrected']).all()
        assert np.isnan(out['merges'][0]['lost_variance'][0])
    for batch in [[None]*4,[np.nan]*4,[pd.NA]*4,[True]*4,[float('inf')]*4]:
        with pytest.raises(ValueError): core.reduced_mnn(x,batch)
    for k in [0,-1,1.5,True]:
        with pytest.raises((TypeError,ValueError)): core.reduced_mnn(x,['a']*4,k=k)
    with pytest.raises(ValueError): core.reduced_mnn(x,['a',1,'a',1])
    one=core.reduced_mnn(x,['a']*4)
    np.testing.assert_array_equal(one['corrected'],x); assert one['merges']==[]
    with pytest.raises(ValueError,match='direction'):
        core.reduced_mnn(np.zeros((4,2)),['a','a','b','b'])
    with pytest.raises(ValueError): core.reduced_mnn(np.empty((0,2)),[])
    with pytest.raises(TypeError): core.reduced_mnn(sparse.eye(4),['a']*4)


def test_no_mnn_rejects(monkeypatch):
    monkeypatch.setattr(core,'_find_mutual_nn',lambda *args: (np.array([],dtype=int),np.array([],dtype=int)))
    with pytest.raises(ValueError,match='no mutual'):
        core.reduced_mnn(np.arange(8).reshape(4,2),['a','a','b','b'])


def test_explicit_order_and_translation():
    a=fixture(); x=a.obsm['X_pca']; batch=a.obs.batch
    out=core.reduced_mnn(x,batch,k=3,batch_order=['b','a'])
    assert out['batch_order']==['b','a']
    with pytest.raises(ValueError): core.reduced_mnn(x,batch,batch_order=['a','a'])
    cat=batch.cat.reorder_categories(['b','a'])
    other=core.reduced_mnn(x,cat,k=3)
    np.testing.assert_array_equal(out['corrected'],other['corrected'])
    shifted=core.reduced_mnn(x+1e6,cat,k=3)
    np.testing.assert_allclose(out['corrected'],shifted['corrected']-1e6,atol=2e-8)


def test_view_and_missing_keys():
    a=fixture()
    with pytest.raises(KeyError): alignment.align_monocle3_cds(a,reduction='missing',alignment_group='batch')
    with pytest.raises(ValueError): alignment.align_monocle3_cds(a,reduction='pca',alignment_group='missing')
    with pytest.raises(ValueError): alignment.align_monocle3_cds(a,reduction='pca')
    with pytest.raises(ValueError): alignment.align_monocle3_cds(a[:10],reduction='pca',alignment_group='batch',inplace=True)
