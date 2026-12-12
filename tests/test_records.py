"""tidy_records: step records of every sample as one table (synthetic records)."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest

import sctidy as st
from sctidy.core.records import tidy_records
from sctidy.core.tidy_dict import sctidy_dict
from sctidy.core.tidy_object import sctidy_object


def sample(name, rho=0.01, estimated=True, n=3):
    a = ad.AnnData(np.ones((n, 2), dtype=np.float32))
    a.obs_names = [f'c{i}-1' for i in range(n)]
    a.obs['sample_id'] = name
    ambient = {'method': 'soupx', 'estimated': estimated, 'rho': rho, 'soup_range': [0, 100],
               'qc_recomputed': ['nCount_RNA']}
    if estimated:
        ambient.update(rho_low=rho / 2, rho_high=rho * 2, n_markers=np.int64(4), low_support=np.bool_(False))
    cells = pd.DataFrame({'score': np.linspace(0, 1, n)}, index=a.obs_names.copy())
    a.uns['sctidy'] = {
        'import': {'format': '10x-mtx', 'matrix': 'filtered', 'min_cells': 3},
        'scdblfinder': {'removal': {'input_cells': n + 1, 'retained_cells': n},
                        'libraries': {'0': {'label': name, 'doublets': 1, 'knn_k': np.array([3, 10])}},
                        'cells': cells},
        'qc_filter': {'thresholds': pd.DataFrame({'metric': ['nCount_RNA', 'pct_mt'],
                                                  'raw_upper': [1e4, 5.0]})},
        'ambient_rna': ambient,
        'schema_version': '1.0',
    }
    return sctidy_object(a)


@pytest.fixture
def samples():
    return sctidy_dict(B=sample('B', 0.02), A=sample('A', 0.01, estimated=False))


def test_fields_one_row_per_sample_in_input_order(samples):
    before = {k: v.adata.uns['sctidy']['ambient_rna'].copy() for k, v in samples.items()}
    out = samples.tidy_records('ambient_rna')
    assert list(out.columns) == ['sample_id', 'method', 'estimated', 'rho', 'rho_low', 'rho_high',
                                 'n_markers', 'low_support']          # lists left out
    assert list(out['sample_id']) == ['B', 'A'] and isinstance(out.index, pd.RangeIndex)
    assert out.loc[0, 'rho_low'] == 0.01 and pd.isna(out.loc[1, 'rho_low'])   # A gave rho by hand
    assert type(out.loc[0, 'n_markers']) is not np.ndarray
    for k, v in samples.items():
        assert v.adata.uns['sctidy']['ambient_rna'] == before[k]       # not modified
    picked = tidy_records(samples, 'ambient_rna', keys=['rho', 'low_support', 'soup_range'])
    assert list(picked.columns) == ['sample_id', 'rho', 'low_support', 'soup_range']
    assert picked.loc[0, 'soup_range'] == [0, 100]                     # named list kept whole
    assert st.tidy_records is tidy_records


def test_tables_entries_and_values(samples):
    thr = samples.tidy_records('qc_filter.thresholds')
    assert list(thr.columns) == ['sample_id', 'metric', 'raw_upper'] and len(thr) == 4
    assert list(thr['sample_id']) == ['B', 'B', 'A', 'A']
    cells = samples.tidy_records('scdblfinder.cells')                  # barcodes kept as a column
    assert list(cells.columns) == ['sample_id', 'index', 'score'] and len(cells) == 6
    libs = samples.tidy_records('scdblfinder.libraries')
    assert list(libs.columns) == ['sample_id', 'key', 'label', 'doublets']
    assert list(libs['label']) == ['B', 'A']
    one = samples.tidy_records('import.matrix')
    assert list(one.columns) == ['sample_id', 'matrix'] and list(one['matrix']) == ['filtered', 'filtered']
    removal = samples.tidy_records('scdblfinder.removal', keys=['retained_cells'])
    assert removal.to_dict('list') == {'sample_id': ['B', 'A'], 'retained_cells': [3, 3]}


def test_single_and_merged_objects(samples):
    single = samples['B'].tidy_records('ambient_rna', keys=['rho'])
    assert single.to_dict('list') == {'sample_id': ['B'], 'rho': [0.02]}
    assert tidy_records(samples['B'].adata, 'ambient_rna', keys=['rho']).equals(single)
    from sctidy.workflows.samples_workflow import _merge_samples
    merged = sctidy_object(_merge_samples({k: v.adata for k, v in samples.items()}, 'sample_id'))
    merged.adata.uns['sctidy']['cluster_columns'] = {'res_0_5': {'resolution': 0.5},
                                                     'res_1_0': {'resolution': 1.0}}
    rho = merged.tidy_records('ambient_rna', keys=['rho'])
    assert rho.to_dict('list') == {'sample_id': ['B', 'A'], 'rho': [0.02, 0.01]}
    own = merged.tidy_records('cluster_columns')                       # the merged object's record
    assert own.to_dict('list') == {'key': ['res_0_5', 'res_1_0'], 'resolution': [0.5, 1.0]}
    listing = merged.tidy_records()
    assert list(listing.columns) == ['path', 'kind', 'level', 'n_samples']
    row = listing.set_index(['level', 'path'])
    assert row.loc[('sample', 'ambient_rna'), 'kind'] == 'fields'
    assert row.loc[('sample', 'qc_filter.thresholds'), 'kind'] == 'table'
    assert row.loc[('sample', 'scdblfinder.libraries'), 'n_samples'] == 2
    assert row.loc[('object', 'cluster_columns'), 'kind'] == 'entries'
    assert ('object', 'cluster_columns.res_0_5') not in row.index      # entries not expanded
    assert listing['path'].iloc[-1] == 'schema_version'                # bookkeeping last


def test_h5ad_round_trip_reads_alike(samples, tmp_path):
    samples.write_h5ad(tmp_path / 'h5')
    back = st.read_h5ad_dict(tmp_path / 'h5')
    cols = ['rho', 'rho_low', 'n_markers', 'low_support']
    left = samples.tidy_records('ambient_rna', keys=cols)
    right = back.tidy_records('ambient_rna', keys=cols)
    pd.testing.assert_frame_equal(left, right, check_dtype=False)
    assert list(back.tidy_records('qc_filter.thresholds')['metric']) == ['nCount_RNA', 'pct_mt'] * 2


def test_errors_name_the_problem(samples):
    gone = sctidy_dict(samples)
    a = gone['A'].adata.copy()
    del a.uns['sctidy']['ambient_rna']
    gone['A'] = sctidy_object(a)
    with pytest.raises(KeyError, match=r"samples \['A'\]"):
        gone.tidy_records('ambient_rna')
    with pytest.raises(KeyError, match=r"in any sample; available: \['ambient_rna'"):
        samples.tidy_records('ambient')                                # typo: lists the records
    with pytest.raises(KeyError, match='no field'):
        samples.tidy_records('ambient_rna', keys=['rho', 'nope'])
    with pytest.raises(ValueError, match='list or array'):
        samples.tidy_records('ambient_rna.soup_range')
    with pytest.raises(ValueError, match='is a dict'):
        samples.tidy_records('scdblfinder', keys=['removal'])
    with pytest.raises(ValueError, match='one value'):
        samples.tidy_records('import.matrix', keys=['matrix'])
    with pytest.raises(ValueError, match='dotted record name'):
        samples.tidy_records('ambient_rna.')
    with pytest.raises(ValueError, match='keys needs a path'):
        samples.tidy_records(keys=['rho'])
    with pytest.raises(ValueError, match='repeats'):
        samples.tidy_records('ambient_rna', keys=['rho', 'rho'])
    with pytest.raises(TypeError, match='sctidy_object or AnnData'):
        tidy_records({'x': pd.DataFrame()}, 'import')
    with pytest.raises(ValueError, match='empty dict'):
        tidy_records({}, 'import')


def test_not_recorded_in_history(samples):
    from sctidy.core.history import session_history
    n = len(session_history())
    samples.tidy_records('ambient_rna')
    assert len(session_history()) == n
