"""Real synthetic physical-slot ownership regressions; no R backends."""
import pickle
import numpy as np
import anndata as ad
from scipy import sparse
import pytest
from sctidy.pp import dimensionality as d
from sctidy.clustering.scanpy_clustering import _run_clustering as run_clustering


def fixture(key, legacy=False, alias=False):
    a = ad.AnnData(np.ones((8, 3)))
    a.obsm['X_pca_harmony'] = np.random.default_rng(88).normal(size=(8, 3))
    dk, ck = ('distances', 'connectivities') if key == 'neighbors' else (key+'_distances', key+'_connectivities')
    old = sparse.csr_matrix(7*(np.ones((8, 8))-np.eye(8)))
    for k in (dk, ck, 'legacy_d', 'legacy_c'):
        a.obsp[k] = old.copy()
    a.uns[key] = dict(distances_key='legacy_d' if legacy else dk,
                      connectivities_key='legacy_c' if legacy else ck,
                      params=dict(method='umap', use_rep='X_pca_harmony'))
    if legacy or alias:
        a.uns['other_graph'] = dict(distances_key=dk, connectivities_key=ck,
                                    params=dict(method='umap'))
    return a, dk, ck


def call(a, key, workflow, inplace):
    if workflow:
        return run_clustering(a, neighbors_key=key, n_neighbors=3,
                              resolutions=(.2, .6), overwrite=True, inplace=inplace)
    return d.build_neighbors(a, route='scanpy', reduction='pca_harmony', key_added=key,
                             n_neighbors=3, overwrite=True, inplace=inplace)


@pytest.mark.parametrize('key', ['neighbors', 'custom'])
@pytest.mark.parametrize('workflow', [False, True])
@pytest.mark.parametrize('inplace', [False, True])
@pytest.mark.parametrize('legacy', [False, True])
def test_foreign_reference_blocks_overwrite(key, workflow, inplace, legacy):
    # Missing reference checks would silently replace another graph's matrices.
    a, _, _ = fixture(key, legacy=legacy, alias=True)
    before = pickle.dumps(a, protocol=5)
    with pytest.raises(ValueError):
        call(a, key, workflow, inplace)
    assert pickle.dumps(a, protocol=5) == before


@pytest.mark.parametrize('key', ['neighbors', 'custom'])
@pytest.mark.parametrize('workflow', [False, True])
@pytest.mark.parametrize('inplace', [False, True])
@pytest.mark.parametrize('legacy', [False, True])
def test_exclusive_owned_or_vacant_migration_allowed(key, workflow, inplace, legacy):
    a, dk, ck = fixture(key, legacy=legacy)
    if legacy:
        del a.uns['other_graph']
        del a.obsp[dk]; del a.obsp[ck]
    before = pickle.dumps(a, protocol=5)
    source = a.obsm['X_pca_harmony'].copy()
    old = a.obsp['legacy_d'].copy()
    b = call(a, key, workflow, inplace)
    assert (b is a) == inplace
    if not inplace:
        assert pickle.dumps(a, protocol=5) == before
    assert b.uns[key]['distances_key'] == dk
    assert b.uns[key]['connectivities_key'] == ck
    assert sparse.issparse(b.obsp[dk]) and b.obsp[dk].shape == (8, 8)
    assert (b.obsp['legacy_d'] != old).nnz == 0
    np.testing.assert_array_equal(b.obsm['X_pca_harmony'], source)
    if workflow:
        assert b.obsm['X_umap'].shape == (8, 2)
        assert str(b.obs['scanpy_leiden_res_0_2'].dtype) == 'category'

@pytest.mark.parametrize('workflow', [False, True])
@pytest.mark.parametrize('slot', ['distances', 'connectivities'])
def test_each_slot_cross_role_alias_is_protected(workflow, slot):
    a, _, _ = fixture('neighbors')
    a.uns['alias'] = {'distances_key': slot}
    before = pickle.dumps(a, protocol=5)
    with pytest.raises(ValueError):
        call(a, 'neighbors', workflow, True)
    assert pickle.dumps(a, protocol=5) == before
