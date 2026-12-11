"""run_scanpy_label_transfer: scanpy.tl.ingest on the scanpy route of label transfer.

The oracle (tests/fixtures/scanpy_ingest/make_fixture.py) is unpatched scanpy 1.11.3 ingest on
pynndescent 0.5.13; the wrapper runs on the installed pynndescent with the search-tree fix. The
exact contract is equality with a direct sc.tl.ingest call in the same environment.
"""
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

pytest.importorskip('scanpy')
pynndescent = pytest.importorskip('pynndescent')
import scanpy as sc  # noqa: E402

from sctidy import dimensionality as d  # noqa: E402
from sctidy.history import get_history, methods_text  # noqa: E402
from sctidy.sc_ingest_transfer import (_pynndescent_search_trees,  # noqa: E402
                                       run_scanpy_label_transfer)
from sctidy.sc_tidy_object import sctidy_object  # noqa: E402

ORACLE = np.load(Path(__file__).parent / 'fixtures' / 'scanpy_ingest' / 'oracle.npz')


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='n_jobs value', category=UserWarning)
        yield


def _scanpy_reference():
    x, labels = ORACLE['reference_x'], ORACLE['reference_labels']
    ref = ad.AnnData(x.copy(), obs=pd.DataFrame({'t': pd.Categorical(labels)},
                                                index=[f'r{i}' for i in range(len(x))]),
                     var=pd.DataFrame(index=[f'g{i}' for i in range(x.shape[1])]))
    sc.pp.pca(ref, n_comps=15, random_state=0)
    sc.pp.neighbors(ref, n_neighbors=15, n_pcs=15, random_state=0)
    sc.tl.umap(ref, random_state=0)
    return ref


def _query(ref):
    xq = ORACLE['query_x']
    q = ad.AnnData(xq.copy(), obs=pd.DataFrame(index=[f'q{i}' for i in range(len(xq))]),
                   var=pd.DataFrame(index=ref.var_names))
    q.layers['lognorm'] = q.X.copy()
    return q


@pytest.fixture(scope='module')
def scanpy_reference():
    return _scanpy_reference()


@pytest.fixture(scope='module')
def sctidy_reference():
    """Reference built with the scTidy scanpy-route calls."""
    a = _scanpy_reference()
    keep = ad.AnnData(a.X.copy(), obs=a.obs[['t']].copy(), var=pd.DataFrame(index=a.var_names))
    keep.layers['lognorm'] = keep.X.copy()
    keep = d.run_pca(keep, source='layer:lognorm', n_comps=12)
    keep = d.build_neighbors(keep, route='scanpy', reduction='pca', n_neighbors=10)
    return d.run_scanpy_umap(keep, neighbors_key='neighbors')


def _search(ref, query, k):
    """Query neighbours of ingest's approximate search on the installed pynndescent."""
    from scanpy.tools._ingest import Ingest
    with _pynndescent_search_trees():
        search = Ingest(ref)
        search.fit(query)
        search.neighbors(k=k)
    return search._indices


@pytest.mark.parametrize('k, tag', [(None, 'default'), (5, 'k5')])
def test_matches_unpatched_ingest_on_pynndescent_05(scanpy_reference, k, tag):
    ref = scanpy_reference
    # The oracle is bit-exact output of the fixture machine. With the same package versions the
    # reference layout can still differ elsewhere (GitHub CI: all 480 positions; plausibly other
    # OpenBLAS/CPU code paths amplified by UMAP), and then the cross-version comparison below
    # cannot apply. The same-environment contract is test_equals_direct_ingest_on_an_sctidy_reference.
    if not np.array_equal(ref.obsm['X_umap'], ORACLE['reference_umap']):
        diff = np.abs(ref.obsm['X_umap'] - ORACLE['reference_umap']).max()
        pytest.skip(f'reference UMAP differs from the fixture machine here (max |diff| {diff:.3g})')
    query = _query(ref)
    out = run_scanpy_label_transfer(ref, 't', query, query_source='X', n_neighbors=k)
    # The projection does not involve the neighbour search.
    np.testing.assert_array_equal(out.obsm['X_pca_ingest'], ORACLE[f'pca_{tag}'])
    # pynndescent's search is approximate and differs between 0.5 and 0.7 for a few cells; cells
    # with the same neighbours must get the same label and UMAP position.
    same = {}
    for key, kk in ((tag, k), ('default', None)):
        mine = np.sort(_search(ref, query, kk), axis=1)
        same[key] = (mine == np.sort(ORACLE[f'neighbors_{key}'], axis=1)).all(axis=1)
    assert same[tag].mean() >= 0.95, same[tag].mean()
    labels = np.asarray(out.obs['Transfer_predicted_id'], dtype=str)
    np.testing.assert_array_equal(labels[same[tag]], ORACLE[f'labels_{tag}'][same[tag]])
    # The UMAP transform searches with the reference graph's n_neighbors whatever k is.
    np.testing.assert_array_equal(out.obsm['X_umap_ingest'][same['default']],
                                  ORACLE[f'umap_{tag}'][same['default']])


def test_equals_direct_ingest_on_an_sctidy_reference(sctidy_reference):
    ref = sctidy_reference
    q = _query(ref)
    out = run_scanpy_label_transfer(ref, 't', q, query_source='layer:lognorm', random_seed=3)
    # Direct call: the graph handed over with n_pcs (the PCA dims it used), the query as X.
    direct_ref = ref.copy()
    params = direct_ref.uns['neighbors']['params']
    params.pop('use_rep')
    params['n_pcs'] = ref.obsm['X_pca'].shape[1]
    with _pynndescent_search_trees():
        direct = sc.tl.ingest(ad.AnnData(q.layers['lognorm'].copy(), obs=pd.DataFrame(index=q.obs_names),
                                         var=pd.DataFrame(index=q.var_names)),
                              direct_ref, obs='t', inplace=False, random_state=3)
    pd.testing.assert_series_equal(out.obs['Transfer_predicted_id'], direct.obs['t'],
                                   check_names=False)
    np.testing.assert_array_equal(out.obsm['X_pca_ingest'], direct.obsm['X_pca'])
    np.testing.assert_array_equal(out.obsm['X_umap_ingest'], direct.obsm['X_umap'])
    assert isinstance(out.obs['Transfer_predicted_id'].dtype, pd.CategoricalDtype)


def test_inputs_unchanged_outputs_owned_and_recorded(sctidy_reference):
    ref = sctidy_reference
    q = _query(ref)
    q.obsm['X_pca'] = np.zeros((q.n_obs, 3))
    ref_before, q_before = ref.copy(), q.copy()
    out = run_scanpy_label_transfer(ref, 't', q, query_source='layer:lognorm', embedding_method='pca',
                                    metadata_prefix='ing_')
    assert out is not q and list(q.obs) == [] and set(q.obsm) == {'X_pca'}
    np.testing.assert_array_equal(q.obsm['X_pca'], q_before.obsm['X_pca'])
    np.testing.assert_array_equal(ref.obsm['X_pca'], ref_before.obsm['X_pca'])
    assert ref.uns['neighbors']['params'] == ref_before.uns['neighbors']['params']
    assert set(out.obsm) == {'X_pca', 'X_pca_ingest'} and 'ing_predicted_id' in out.obs
    np.testing.assert_array_equal(out.obsm['X_pca'], q_before.obsm['X_pca'])
    assert get_history(out)['function'].iloc[-1] == 'run_scanpy_label_transfer'
    assert 'Scanpy ingest' in methods_text(out)
    # The pynndescent class is restored after the call.
    assert pynndescent.NNDescent.__module__.startswith('pynndescent')


def test_object_inplace_and_overwrite(sctidy_reference):
    ref = sctidy_reference
    obj = sctidy_object(_query(ref))
    out = run_scanpy_label_transfer(ref, 't', obj, query_source='layer:lognorm', embedding_method='pca')
    assert isinstance(out, sctidy_object) and out is not obj and 'Transfer_predicted_id' not in obj.adata.obs
    with pytest.raises(ValueError, match='use overwrite=True'):
        run_scanpy_label_transfer(ref, 't', out, query_source='layer:lognorm', embedding_method='pca',
                                  overwrite=False)
    q = _query(ref)
    # As for every scTidy call, the AnnData is returned wrapped; inplace writes into it.
    assert run_scanpy_label_transfer(ref, 't', q, query_source='layer:lognorm', embedding_method='pca',
                                     inplace=True).adata is q
    assert 'Transfer_predicted_id' in q.obs and 'X_pca_ingest' in q.obsm
    q.uns.setdefault('sctidy', {}).setdefault('defaults', {})['idents'] = 'Transfer_predicted_id'
    with pytest.raises(ValueError, match='active identities'):
        run_scanpy_label_transfer(ref, 't', q, query_source='layer:lognorm', embedding_method='pca')


def test_patch_is_undone_on_error():
    original = pynndescent.NNDescent
    with pytest.raises(RuntimeError):
        with _pynndescent_search_trees():
            assert pynndescent.NNDescent is not original
            raise RuntimeError
    assert pynndescent.NNDescent is original


def test_validation(sctidy_reference):
    ref = sctidy_reference
    q = _query(ref)
    call = dict(query_source='layer:lognorm', embedding_method='pca')
    for bad in ('tsne', ('pca', 'pca'), (), ['umap', 'x']):
        with pytest.raises(ValueError, match='embedding_method'):
            run_scanpy_label_transfer(ref, 't', q, query_source='layer:lognorm', embedding_method=bad)
    for bad in (0, -1, 2.0, True):
        with pytest.raises(ValueError, match='n_neighbors'):
            run_scanpy_label_transfer(ref, 't', q, n_neighbors=bad, **call)
    for name, value in (('overwrite', 1), ('inplace', 'no')):
        with pytest.raises(TypeError, match=name):
            run_scanpy_label_transfer(ref, 't', q, **{name: value}, **call)
    with pytest.raises(TypeError, match='random_seed'):
        run_scanpy_label_transfer(ref, 't', q, random_seed=1.5, **call)
    with pytest.raises(ValueError, match='metadata_prefix'):
        run_scanpy_label_transfer(ref, 't', q, metadata_prefix=' ', **call)
    with pytest.raises(ValueError, match='reference_label_column'):
        run_scanpy_label_transfer(ref, 'missing', q, **call)
    with pytest.raises(ValueError, match='same order'):
        run_scanpy_label_transfer(ref, 't', q[:, ::-1].copy(), **call)
    with pytest.raises(ValueError, match="source must be"):
        run_scanpy_label_transfer(ref, 't', q, query_source='layer:none', embedding_method='pca')
    with pytest.raises(ValueError, match='no neighbors graph'):
        run_scanpy_label_transfer(ref, 't', q, neighbors_key='other', **call)
    other = ref.copy()
    other.uns['neighbors']['params']['use_rep'] = 'X_umap'
    with pytest.raises(ValueError, match="reduction='pca'"):
        run_scanpy_label_transfer(other, 't', q, **call)
    other = ref.copy()
    del other.varm['PCs']
    with pytest.raises(ValueError, match=r"varm\['PCs'\]"):
        run_scanpy_label_transfer(other, 't', q, **call)
    other = ref.copy()
    del other.obsm['X_umap']
    with pytest.raises(ValueError, match='reference UMAP'):
        run_scanpy_label_transfer(other, 't', q, query_source='layer:lognorm', embedding_method='umap')
