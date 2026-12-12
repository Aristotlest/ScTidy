"""Synthetic SQLite bulk renaming contracts, not an executed R oracle."""
import socket
import sqlite3

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.core.gene_annotation_db import build_gene_annotation_db, convert_gene_ids_to_symbol as rename
from tests.core.test_gene_annotation_db import source


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError('network forbidden')
    monkeypatch.setattr(socket, 'socket', fail)


CODES = {'human': 'hsa', 'mouse': 'mmu'}


@pytest.fixture(params=['human', 'mouse'])
def database(tmp_path, request):
    species = request.param
    src = source(tmp_path / 'source.sqlite', CODES[species])
    # A numeric and an ENSEMBL-shaped canonical SYMBOL must win in auto mode.
    prefix = 'ENSG' if species == 'human' else 'ENSMUSG'
    with sqlite3.connect(src) as con:
        con.executemany('INSERT INTO gene_info VALUES (?,?,?)',
                        [(6, 'numeric symbol', '101'), (7, 'ensembl symbol', prefix+'3.9')])
    dst = tmp_path / 'annotation.sqlite'
    build_gene_annotation_db(src, dst, species=species, source_version='bulk-fixture')
    return species, prefix, dst


def run(data, database, **kwargs):
    species, _, path = database
    return rename(data, species=species, db_path=path, **kwargs)


def test_mapping_status_lookup_and_symbols(database):
    species, p, _ = database
    ids = ['A', '101', p+'3.9', p+'3.2', p+'1.2', p+'4', '999', 'unknown', 'ENSDARG99.2']
    data = pd.DataFrame({'sample': np.arange(len(ids))}, index=pd.Index(ids, name='feature'))
    result = run(data, database)
    m = result['mapping']
    assert set(result) == {'bulk_data', 'mapping'}
    assert m.original_id.tolist() == ids
    assert m.lookup_id.tolist() == ['A', '101', p+'3.9', p+'3', p+'1', p+'4', '999', 'unknown', 'ENSDARG99']
    assert m.from_type.tolist() == ['SYMBOL', 'SYMBOL', 'SYMBOL', 'ENSEMBL', 'ENSEMBL', 'ENSEMBL', 'ENTREZID', None, 'ENSEMBL']
    assert m.status.tolist() == ['symbol', 'symbol', 'symbol', 'mapped', 'mapped', 'ambiguous_kept', 'unmapped_kept', 'unrecognized_kept', 'unmapped_kept']
    assert m.output_id.tolist() == ['A_A', '101', p+'3.9', 'A_'+p+'3.2', 'A_'+p+'1.2', p+'4', '999', 'unknown', 'ENSDARG99.2']
    assert m.duplicate_symbol.tolist() == [True, False, False, True, True, False, False, False, False]
    assert pd.isna(m.symbol.iloc[5])
    assert m.attrs['species'] == species and m.attrs['source_version'] == 'bulk-fixture'
    for key in ['annotation_source', 'source_metadata', 'source_stat', 'taxid', 'db_path']:
        assert key in m.attrs
    assert result['bulk_data'].index.name == 'feature'
    assert data.index.tolist() == ids


def test_explicit_modes_and_ambiguity(database):
    species, p, path = database
    data = pd.DataFrame(index=['101', p+'4'])
    with pytest.raises(ValueError, match=f"use species={species!r}"):
        rename(data, species=CODES[species], db_path=path)
    m = rename(data, species=species, db_path=path, from_type='ENTREZID')['mapping']
    assert m.output_id.tolist() == ['A', p+'4']
    assert m.status.tolist() == ['mapped', 'unmapped_kept']
    with pytest.raises(ValueError, match='Ambiguous'):
        run(data, database, ambiguous='error')
    assert run(data.iloc[:1], database, from_type='SYMBOL')['mapping'].status.tolist() == ['symbol']


@pytest.mark.parametrize('selector', ['gene', 1, np.int64(1)])
def test_column_values_dtypes_attrs_nonmutation(database, selector):
    _, p, _ = database
    data = pd.DataFrame({'signed': pd.array([-2, None, 0], dtype='Int64'),
                         'gene': pd.array([p+'3', 'B', 'unknown'], dtype='string'),
                         'category': pd.Categorical(['x', 'y', 'x']),
                         'text': ['metadata', '', None],
                         'float': [np.nan, np.inf, -3.]}, index=pd.Index(['r', 'r', None], name='rows'))
    data.attrs['nested'] = {'version': [1]}
    before = data.copy(deep=True)
    out = run(data, database, gene_column=selector)
    assert out['bulk_data'].gene.tolist() == ['A', 'B', 'unknown']
    pd.testing.assert_frame_equal(out['bulk_data'].drop(columns='gene'), data.drop(columns='gene'))
    assert out['bulk_data'].attrs == data.attrs
    pd.testing.assert_frame_equal(data, before)
    out['bulk_data'].attrs['nested']['version'].append(2)
    out['bulk_data'].iloc[0, 0] = 99
    pd.testing.assert_frame_equal(data, before)
    assert data.attrs['nested']['version'] == [1]


@pytest.mark.parametrize('ids', [['A', 'A'], ['A', None], ['A', pd.NA], ['A', np.nan], ['A', ''], ['A', ' '], ['A', 1]])
@pytest.mark.parametrize('column', [False, True])
def test_invalid_ids(database, ids, column):
    data = pd.DataFrame({'gene': ids}) if column else pd.DataFrame(index=ids)
    with pytest.raises(ValueError, match='IDs'):
        run(data, database, gene_column='gene' if column else None)


@pytest.mark.parametrize('selector', [True, -1, 99, .5, 'missing'])
def test_invalid_selector(database, selector):
    with pytest.raises(ValueError, match='gene_column'):
        run(pd.DataFrame({'gene': ['A']}), database, gene_column=selector)


def test_collisions_and_atomic_errors(database):
    _, p, _ = database
    for ids in [['A', p+'3', 'A_A'], ['101', '102', 'A']]:
        data = pd.DataFrame({'value': range(len(ids))}, index=ids)
        before = data.copy(deep=True)
        kwargs = {} if ids[0] == 'A' else {'from_type': 'ENTREZID'}
        # The second case resolves 101 to A while the unrecognized original A stays A.
        with pytest.raises(ValueError, match='collision'):
            run(data, database, **kwargs)
        pd.testing.assert_frame_equal(data, before)
    duplicate = pd.DataFrame([['A', 1]], columns=['gene', 'gene'])
    with pytest.raises(ValueError, match='column names'):
        run(duplicate, database)
    for data in [np.array([[1]]), ['A']]:
        with pytest.raises(TypeError, match='DataFrame, AnnData or sctidy_object'):
            run(data, database)
    with pytest.raises(ValueError, match='gene_column applies only to DataFrame'):
        run(ad.AnnData(np.ones((1, 1))), database, gene_column='gene')
    for kw in [{'ambiguous': 'drop'}, {'from_type': 'alias'}, {'ambiguous': None}]:
        with pytest.raises(ValueError):
            run(pd.DataFrame(index=['A']), database, **kw)


@pytest.mark.parametrize('column', [False, True])
def test_empty(database, column):
    data = pd.DataFrame({'gene': pd.Series(dtype='string'), 'sample': pd.Series(dtype='float32')})
    data.index.name = 'empty'
    out = run(data, database, gene_column=0 if column else None)
    assert out['bulk_data'].shape == data.shape
    assert out['bulk_data']['sample'].dtype == data['sample'].dtype
    assert out['mapping'].shape == (0, 7)
    assert out['mapping'].duplicate_symbol.dtype == bool
    assert out['bulk_data'].index.name == 'empty'
    assert out['mapping'].attrs['source_version'] == 'bulk-fixture'


def test_pipeline_to_limma_gene_column(database):
    from sctidy.stats.bulk_limma import run_bulk_limma_expression
    from sctidy.core.pipeline import compile_pipeline
    rng = np.random.default_rng(613)
    data = pd.DataFrame(rng.normal(3, .4, (40, 6)), columns=[f's{i}' for i in range(6)])
    data.insert(0, 'gene', ['103', '102'] + [f'unknown{i}' for i in range(38)])
    metadata = pd.DataFrame({'sample_id': data.columns[1:], 'groups_': ['A']*3 + ['B']*3})
    before = data.copy(deep=True)
    species, _, path = database
    namespace = dict(data=data, rename=rename, species=species, path=path, metadata=metadata,
                     run_bulk_limma_expression=run_bulk_limma_expression)
    exec(compile_pipeline("renamed = data >>> rename(species=species, db_path=path, gene_column='gene')\nresult = renamed['bulk_data'] >>> run_bulk_limma_expression(metadata, ['B-A'], gene_column='gene', log_transform=False)"), namespace)
    assert namespace['result']['df']['B-A'].gene_id.tolist() == ['A', 'B'] + [f'unknown{i}' for i in range(38)]
    pd.testing.assert_frame_equal(data, before)
