"""Synthetic in-memory contracts; R source is a read-only semantic reference."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.core.gene_annotation_db import convert_gene_ids_to_symbol as rename
from sctidy.core.tidy_object import sctidy_object
from tests.stats.test_bulk_gene_symbol_rename import database, offline


def run(a, database, **kwargs):
    species, _, path = database
    return rename(a, species=species, db_path=path, **kwargs)


def make(database, kind='dense'):
    _, p, _ = database
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    if kind != 'dense':
        x = getattr(sparse, kind + '_matrix')(x)
    a = ad.AnnData(x, obs=pd.DataFrame({'batch': pd.Categorical(['x', 'y'])}, index=['c1', 'c2']),
                   var=pd.DataFrame({'symbol': ['old', 'labels', 'stay'], 'n': [3, 4, 5]},
                                    index=pd.Index([p+'3.2', 'B', 'unknown'], name='feature')))
    a.layers['counts'] = x.copy()
    a.obsm['X_pca'] = np.arange(4).reshape(2, 2)
    a.obsp['graph'] = sparse.eye(2, format='csr')
    a.varm['loadings'] = pd.DataFrame(np.arange(6).reshape(3, 2), index=a.var_names, columns=['PC1', 'PC2'])
    # AnnData 0.12 coerces varp DataFrames to arrays at assignment.
    a.varp['df'] = pd.DataFrame(np.eye(3), index=a.var_names, columns=a.var_names)
    a.uns['safe'] = {'params': [1, 2], 'array': np.arange(3)}
    raw = ad.AnnData(sparse.csc_matrix(np.arange(10).reshape(2, 5)), obs=a.obs.copy(),
                     var=pd.DataFrame({'raw_meta': range(5)}, index=['r1', 'r2', 'r3', 'r4', 'r5']))
    raw.varm['raw_loadings'] = pd.DataFrame(np.arange(10).reshape(5, 2), index=raw.var_names, columns=['PC1', 'PC2'])
    a.raw = raw
    return a


def matrix_equal(x, y):
    assert type(x) is type(y)
    if sparse.issparse(x):
        np.testing.assert_array_equal(x.data, y.data)
        np.testing.assert_array_equal(x.indices, y.indices)
        np.testing.assert_array_equal(x.indptr, y.indptr)
    else:
        np.testing.assert_array_equal(x, y)


def preserved(a, b, renamed=False):
    matrix_equal(a.X, b.X)
    assert list(a.layers) == list(b.layers)
    for k in a.layers:
        matrix_equal(a.layers[k], b.layers[k])
    pd.testing.assert_frame_equal(a.obs, b.obs)
    pd.testing.assert_frame_equal(a.var.drop(columns='original_id', errors='ignore').reset_index(drop=True),
                                  b.var.drop(columns='original_id', errors='ignore').reset_index(drop=True))
    for k in a.obsm:
        matrix_equal(a.obsm[k], b.obsm[k])
    for k in a.obsp:
        matrix_equal(a.obsp[k], b.obsp[k])
    for k in a.varm:
        np.testing.assert_array_equal(a.varm[k], b.varm[k])
    for k in a.varp:
        matrix_equal(a.varp[k], b.varp[k])
    matrix_equal(a.raw.X, b.raw.X)
    pd.testing.assert_frame_equal(a.raw.var, b.raw.var)
    for k in a.raw.varm:
        pd.testing.assert_frame_equal(a.raw.varm[k], b.raw.varm[k])
    if not renamed:
        pd.testing.assert_index_equal(a.var_names, b.var_names)
        assert set(a.uns) == set(b.uns)


@pytest.mark.parametrize('kind', ['dense', 'csr', 'csc'])
@pytest.mark.parametrize('inplace', [False, True])
@pytest.mark.parametrize('facade', [False, True])
def test_preserve_and_actual_h5ad(database, kind, inplace, facade, tmp_path):
    a = make(database, kind)
    before = a.copy()
    data = sctidy_object(a) if facade else a
    out = run(data, database, inplace=inplace)
    # the result is a sctidy_object (boundary); inplace returns the input wrapper or wraps the input AnnData
    assert type(out) is sctidy_object
    assert (out is data) is (inplace and facade)
    out = out.adata
    assert (out is a) is inplace
    assert out.var_names.tolist() == ['A', 'B', 'unknown']
    assert out.var.original_id.tolist() == before.var_names.tolist()
    pd.testing.assert_index_equal(out.varm['loadings'].index, out.var_names)
    preserved(out, before, renamed=True)
    if not inplace:
        preserved(a, before)
    assert out.uns['safe']['params'] == [1, 2]
    np.testing.assert_array_equal(out.uns['safe']['array'], before.uns['safe']['array'])
    record = out.uns['gene_id_renaming']
    assert record['raw_policy'] == 'preserve'
    assert record['mapping']['symbol'].tolist() == ['A', 'B', '']
    path = tmp_path / 'roundtrip.h5ad'
    out.write_h5ad(path)
    restored = ad.read_h5ad(path)
    preserved(restored, out)
    assert restored.uns['gene_id_renaming']['provenance']['species'] == database[0]
    np.testing.assert_array_equal(restored.uns['gene_id_renaming']['mapping']['original_id'], before.var_names)


@pytest.mark.parametrize('location', ['dict_key', 'nested', 'list', 'tuple', 'array', 'bytes_array', 'structured', 'series_values',
                                      'series_index', 'frame_values', 'frame_index', 'frame_columns', 'known'])
def test_reference_paths_atomic_and_preserve(database, location):
    a = make(database)
    old = a.var_names[0]
    values = {
        'dict_key': {old: 1}, 'nested': {'nested': {'id': old}}, 'list': [old], 'tuple': (old,),
        'array': np.array([old]), 'bytes_array': np.array([old.encode()]), 'structured': np.array([(old,)], dtype=[('group', 'U50')]),
        'series_values': pd.Series([old]), 'series_index': pd.Series([1], index=[old]),
        'frame_values': pd.DataFrame({'gene': [old]}), 'frame_index': pd.DataFrame({'x': [1]}, index=[old]),
        'frame_columns': pd.DataFrame([[1]], columns=[old]), 'known': {'rank_genes_groups': {'params': {}}}}
    a.uns['results'] = values[location]
    before = a.copy()
    with pytest.raises(ValueError, match='uns.*results'):
        run(a, database, inplace=True)
    preserved(a, before)
    out = run(a, database, reference_policy='preserve', inplace=True)
    assert out.uns['results'] is a.uns['results']
    assert out.uns['gene_id_renaming']['references_use_old_ids']
    assert any('results' in p for p in out.uns['gene_id_renaming']['reference_paths'])
    # Existing content is never rewritten, even under explicit preserve.
    expected, actual = values[location], out.uns['results']
    assert actual is expected


@pytest.mark.parametrize('policy', ['error', 'preserve'])
@pytest.mark.parametrize('bad', ['cycle', 'custom', 'deep'])
def test_uninspectable_rejected(database, policy, bad):
    a = make(database)
    if bad == 'cycle':
        value = []; value.append(value)
    elif bad == 'custom':
        value = object()
    else:
        value = []
        for _ in range(1100):
            value = [value]
    a.uns['bad'] = value
    old = a.var_names.copy()
    with pytest.raises((ValueError, TypeError), match='uns'):
        run(a, database, reference_policy=policy, inplace=True)
    pd.testing.assert_index_equal(a.var_names, old)
    assert 'original_id' not in a.var and 'gene_id_renaming' not in a.uns
    assert a.uns['bad'] is value


@pytest.mark.parametrize('collision', ['column', 'record', 'suffix', 'ambiguous'])
def test_collision_atomic(database, collision):
    a = make(database)
    kwargs = {}
    if collision == 'column':
        a.var['original_id'] = 'existing'
    elif collision == 'record':
        a.uns['gene_id_renaming'] = {'existing': 1}
    elif collision == 'suffix':
        a.var_names = ['A', database[1]+'3', 'A_A']
    else:
        a.var_names = [database[1]+'4', 'B', 'unknown']
        kwargs['ambiguous'] = 'error'
    before = a.copy()
    with pytest.raises(ValueError):
        run(a, database, inplace=True, **kwargs)
    preserved(a, before)
    pd.testing.assert_frame_equal(a.var, before.var)


@pytest.mark.parametrize('inplace', [None, 0, 1, 'yes', np.bool_(True)])
def test_bool(database, inplace):
    with pytest.raises(TypeError, match='bool'):
        run(make(database), database, inplace=inplace)


def test_views_backed_invalid_and_noop(database, tmp_path):
    a = make(database)
    view = a[:, :2]
    with pytest.raises(ValueError, match='view'):
        run(view, database, inplace=True)
    out = run(view, database)
    assert not out.is_view and a.var_names[0] != 'A'
    path = tmp_path / 'backed.h5ad'
    a.write_h5ad(path)
    b = ad.read_h5ad(path, backed='r')
    try:
        for inplace in [False, True]:
            with pytest.raises(ValueError, match='backed'):
                run(b, database, inplace=inplace)
    finally:
        b.file.close()
    for invalid in [None, np.ones((2, 2)), object()]:
        with pytest.raises(TypeError):
            run(invalid, database)
    for kw in [{'reference_policy': []}, {'reference_policy': 'rewrite'}, {'species': 'other'},
               {'from_type': 'invalid'}, {'ambiguous': 'drop'}, {'db_path': tmp_path/'absent'}]:
        before = a.copy()
        args = dict(species=database[0], db_path=database[2], inplace=True)
        args.update(kw)
        with pytest.raises((ValueError, FileNotFoundError)):
            rename(a, **args)
        preserved(a, before)
    a.var_names = ['A', 'B', 'unknown']
    out = run(a, database)
    assert out.var_names.tolist() == a.var_names.tolist()
    assert out.uns['gene_id_renaming']['mapping']['status'].tolist() == ['symbol', 'symbol', 'unrecognized_kept']
    out.write_h5ad(tmp_path/'noop.h5ad')
    empty = ad.AnnData(np.empty((2, 0)))
    empty_out = run(empty, database)
    empty_out.write_h5ad(tmp_path/'empty.h5ad')
    assert ad.read_h5ad(tmp_path/'empty.h5ad').shape == (2, 0)


def test_multi_to_one_and_ambiguous(database):
    a = make(database)
    p = database[1]
    a.var_names = ['A', p+'3.2', p+'1']
    out = run(a, database)
    assert out.var_names.tolist() == ['A_A', 'A_'+p+'3.2', 'A_'+p+'1']
    a.var_names = [p+'4', '999', 'unknown']
    out = run(a, database)
    assert out.var_names.tolist() == a.var_names.tolist()
    assert out.uns['gene_id_renaming']['mapping']['status'].tolist() == ['ambiguous_kept', 'unmapped_kept', 'unrecognized_kept']


def test_preserved_structured_results_roundtrip(database, tmp_path):
    a = make(database)
    old = a.var_names[0]
    a.uns['rank_genes_groups'] = {'names': np.array([(old,)], dtype=[('group', 'U50')])}
    out = run(a, database, reference_policy='preserve')
    assert a.uns['rank_genes_groups']['names']['group'][0] == old
    out.write_h5ad(tmp_path/'preserved.h5ad')
    restored = ad.read_h5ad(tmp_path/'preserved.h5ad')
    assert restored.uns['rank_genes_groups']['names']['group'][0] == old
    assert restored.uns['gene_id_renaming']['references_use_old_ids']


def test_preparation_failure_does_not_commit(database, monkeypatch):
    a = make(database)
    before = a.copy()
    def fail(*args, **kwargs):
        raise RuntimeError('preparation failure')
    monkeypatch.setattr(ad.AnnData, '_prep_dim_index', fail)
    with pytest.raises(RuntimeError, match='preparation'):
        run(a, database, inplace=True)
    preserved(a, before)
