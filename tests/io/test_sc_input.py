"""Synthetic-only input checks; no downstream analysis."""
from copy import deepcopy
import pickle
import warnings
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.io.object_io import create_sc_object
from sctidy.core.tidy_object import sctidy_object
from sctidy.io.input_checks import check_sc_input


CONTEXT = dict(sample_column='sample', library_column='library', gene_symbol_column='symbol',
               species='human', cell_calling='filtered')


def fixture():
    obj = create_sc_object(np.array([[0., 0.], [2., 1.]]),
                           obs_ids=['c1', 'c2'], feature_ids=['g1', 'g2'])
    a = obj.adata
    a.obs['sample'] = pd.Categorical(['s1', 's2'], categories=['s1', 's2', 'unused'])
    a.obs['library'] = [1, 1]  # multiple samples per capture is allowed
    a.obs['nullable'] = pd.array([pd.NA, 0], dtype='Int64')
    a.var['symbol'] = ['same', 'same']
    a.layers['spliced'] = sparse.csr_matrix(a.X)
    a.layers['unspliced'] = sparse.csr_matrix(a.X)
    a.obsm['spatial'] = np.array([[0., 1.], [2., 3.]])
    a.obsp['graph'] = sparse.eye(2, format='csr')
    a.uns['nested'] = {'a': [1, {'missing': pd.NA, 'array': np.array([0, 2])}]}
    a.raw = a.copy()
    return obj


def checks(a, **kwargs):
    return set(check_sc_input(a, **kwargs)['check'])


def test_alias_method_empty_schema_and_complete_immutability(capsys):
    obj = fixture()
    before = (obj.adata.obs.copy(deep=True), obj.adata.var.copy(deep=True),
              obj.adata.X.copy(), deepcopy(obj.adata.uns))
    with warnings.catch_warnings(record=True) as caught:
        native = check_sc_input(obj.adata, **CONTEXT)
        pd.testing.assert_frame_equal(native, check_sc_input(obj, **CONTEXT))
        pd.testing.assert_frame_equal(native, obj.check_sc_input(**CONTEXT))
    assert not caught and capsys.readouterr().out == ''
    assert native.empty and type(native) is pd.DataFrame
    assert list(native) == ['severity', 'check', 'message', 'n_affected']
    assert str(native.n_affected.dtype) == 'Int64'
    assert all(native[c].dtype == object for c in ['severity', 'check', 'message'])
    pd.testing.assert_frame_equal(obj.adata.obs, before[0])
    pd.testing.assert_frame_equal(obj.adata.var, before[1])
    np.testing.assert_array_equal(obj.adata.X, before[2])
    assert pickle.dumps(obj.adata.uns) == pickle.dumps(before[3])


def test_sources_default_explicit_conflict_and_no_guess():
    a = fixture().adata
    a.uns['sctidy']['sources']['X']['kind'] = 'log_normalized'
    assert 'source.kind' not in checks(a)
    assert 'source.kind' in checks(a, source='X')
    del a.uns['sctidy']
    assert 'source.missing' in checks(a)
    assert 'source.provenance' in checks(a, source='layer:counts')
    assert 'source.matrix' in checks(a, source='layer:absent')
    assert 'source.matrix' in checks(a, source='raw') if a.raw is None else True
    a.raw = None
    assert 'source.matrix' in checks(a, source='raw')
    a.X = None
    assert 'source.matrix' in checks(a, source='X')


@pytest.mark.parametrize('root', [None, [], {'sources': []}, {'defaults': []},
    {'defaults': {'source': []}}, {'sources': {'X': []}},
    {'sources': {'X': {'kind': []}}}, {'sources': {1: {}}}])
def test_malformed_registry_reports_not_raises(root):
    a = fixture().adata
    a.uns['sctidy'] = root
    r = check_sc_input(a)
    assert 'error' in set(r.severity)
    assert 'species.unknown' in set(r.check)
    assert r.loc[r.check.str.startswith('registry'), 'n_affected'].isna().all()


def test_raw_own_axis_and_obs():
    a = fixture().adata
    raw = ad.AnnData(np.array([[1, 2, 0], [0, 1, 2]]), obs=a.obs.copy(),
                     var=pd.DataFrame({'symbol': ['A', 'A', None]}, index=['r1','r2','r3']))
    a.raw = raw
    a.uns['sctidy']['sources']['raw'] = {'kind': 'counts'}
    a.var['symbol'] = ['OK', 'OK']
    r = check_sc_input(a, source='raw', **CONTEXT)
    assert set(r.check) == {'symbol.values'}
    assert r.n_affected.iloc[0] == 1
    a.raw.var['symbol'] = ['A', 'A', 'B']
    assert check_sc_input(a, source='raw', **CONTEXT).empty


@pytest.mark.parametrize('matrix,expected', [
    (np.array([[True, False], [False, True]]), 'counts.dtype'),
    (np.ones((2,2), dtype=complex), 'counts.dtype'),
    (np.full((2,2), '1'), 'counts.dtype'),
    (np.array([[np.nan, np.inf], [-1, .5]]), 'counts.finite'),
    (np.ones((3,2)), 'source.shape'),
    (None, 'source.matrix'),
])
def test_bad_matrix(matrix, expected):
    a = fixture().adata
    a._X = matrix  # corrupt input bypasses AnnData setter for shape/type cases
    r = check_sc_input(a, source='X', **CONTEXT)
    assert expected in set(r.check)
    if expected == 'counts.finite':
        assert r.set_index('check').loc['counts.finite', 'n_affected'] == 2
        assert 'not affected cells' in r.message.iloc[0]


@pytest.mark.parametrize('fmt', ['csr', 'csc', 'coo', 'lil', 'dok', 'dia', 'bsr'])
@pytest.mark.parametrize('array', [False, True])
def test_sparse_formats_never_dense_or_mutate(fmt, array):
    factory = getattr(sparse, fmt + ('_array' if array else '_matrix'))
    matrix = factory(np.array([[0, 0], [2, 1]]))
    a = fixture().adata
    a._X = matrix
    before = pickle.dumps(matrix)
    with patch.object(type(matrix), 'toarray', side_effect=AssertionError('dense')):
        assert check_sc_input(a, source='X', **CONTEXT).empty
    assert pickle.dumps(matrix) == before


@pytest.mark.parametrize('values', [[-1., 2.], [.5, .5], [np.inf, 0.]])
def test_sparse_fragments_cannot_cancel(values):
    a = fixture().adata
    a._X = sparse.coo_matrix((values, ([0,0], [0,0])), shape=(2,2))
    assert any(x.startswith('counts.') for x in checks(a, source='X'))


def test_sparse_coalesced_overflow_rechecked():
    a = fixture().adata
    a._X = sparse.coo_matrix((np.array([120,120], dtype='int8'), ([0,0],[0,0])), shape=(2,2))
    assert 'counts.nonnegative' in checks(a, source='X')


def test_axis_metadata_errors_continue_without_source():
    a = fixture().adata
    del a.uns['sctidy']
    a.obs.index = pd.Index(['', ''])
    a.var.index = pd.Index([None, 3])
    a.obs.columns = [' ', 'sample', 'sample']
    a.var.columns = [None]
    c = checks(a, sample_column='sample', library_column='absent', gene_symbol_column='absent')
    assert {'obs.ids', 'obs.unique', 'feature.ids', 'obs.columns', 'obs.columns_unique',
            'var.columns', 'sample.ambiguous', 'library.missing', 'symbol.missing', 'source.missing'} <= c


@pytest.mark.parametrize('shape', [(0,2),(2,0)])
def test_empty_axis(shape):
    a = ad.AnnData(np.zeros(shape))
    assert ('obs.empty' if not shape[0] else 'feature.empty') in checks(a, source='X')


@pytest.mark.parametrize('value', [None, pd.NA, ' ', ['s'], {'id': 1}])
def test_sample_library_invalid_values(value):
    a = fixture().adata
    for col in ['sample', 'library']:
        a.obs[col] = pd.Series([value, 1], index=a.obs_names, dtype=object)
    c = checks(a, **CONTEXT)
    assert {'sample.values', 'library.values'} <= c


@pytest.mark.parametrize('value', [None, pd.NA, ' ', 1, ['gene']])
def test_symbol_invalid_not_duplicates(value):
    a = fixture().adata
    a.var['symbol'] = pd.Series(['ok', value], index=a.var_names, dtype=object)
    assert 'symbol.values' in checks(a, **CONTEXT)


def test_backed_no_matrix_read(tmp_path):
    p = tmp_path / 'synthetic.h5ad'
    a = ad.AnnData(np.zeros((2,2)))
    a.write_h5ad(p)
    b = ad.read_h5ad(p, backed='r')
    try:
        with patch.object(ad.AnnData, 'X', new_callable=lambda: property(lambda self: (_ for _ in ()).throw(AssertionError('read')))):
            assert 'source.backed' in checks(b, source='X')
    finally:
        b.file.close()


def test_lazy_and_nonstandard_never_coerced():
    class Lazy:
        def __array__(self, *args, **kwargs):
            raise AssertionError('compute')
        def compute(self):
            raise AssertionError('compute')
    a = fixture().adata
    a._X = Lazy()
    assert 'source.unsupported' in checks(a, source='X')


def test_lazy_compute_protocol_never_computed():
    # Type rejection must precede either lazy protocol; no optional Dask install.
    class LazyArray:
        def compute(self):
            raise AssertionError('compute')
        def __array__(self, *args, **kwargs):
            raise AssertionError('coercion')
    a = fixture().adata
    a._X = LazyArray()
    assert 'source.unsupported' in checks(a, source='X')


def test_views_readonly():
    a = fixture().adata
    v = a[:, :]
    before = (a.obs.copy(deep=True), a.var.copy(deep=True), a.X.copy(), deepcopy(a.uns))
    with warnings.catch_warnings(record=True) as caught:
        assert check_sc_input(v, **CONTEXT).empty
    assert v.is_view and not caught
    pd.testing.assert_frame_equal(a.obs, before[0])
    pd.testing.assert_frame_equal(a.var, before[1])
    np.testing.assert_array_equal(a.X, before[2])
    assert pickle.dumps(a.uns) == pickle.dumps(before[3])


@pytest.mark.parametrize('kwargs,exc', [({'source': 1}, TypeError), ({'source': ''}, ValueError),
    ({'source':'counts'}, ValueError), ({'source':'layer:'}, ValueError),
    ({'sample_column': []}, TypeError), ({'library_column':' '}, ValueError),
    ({'gene_symbol_column': 1}, TypeError), ({'species':1}, TypeError),
    ({'species':'rat'}, ValueError), ({'cell_calling':None}, TypeError),
    ({'cell_calling':'auto'}, ValueError), ({'cell_calling':''}, ValueError)])
def test_bad_parameters(kwargs, exc):
    with pytest.raises(exc):
        check_sc_input(fixture(), **kwargs)


def test_wrong_input():
    with pytest.raises(TypeError):
        check_sc_input(np.zeros((2,2)))


def test_cell_calling_and_context_not_persisted():
    a = fixture().adata
    before = deepcopy(a.uns)
    for calling, expected in [('unknown','cell_calling.unknown'), ('raw_droplets','cell_calling.raw_droplets'), ('filtered',None)]:
        r = check_sc_input(a, cell_calling=calling)
        cc = r[r.check.str.startswith('cell_calling.')]
        assert (cc.empty if expected is None else cc.check.tolist() == [expected])
        if calling == 'raw_droplets':
            assert cc.severity.tolist() == ['warning']
    assert pickle.dumps(a.uns) == pickle.dumps(before)
    r = check_sc_input(a)
    assert {'sample.undeclared','library.undeclared','species.unknown','symbol.undeclared'} <= set(r.check)
    assert r.n_affected.isna().all()
