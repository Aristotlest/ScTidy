"""summarize_cell_retention reads scDblFinder audits and per-sample records of a merged object."""
import warnings

import anndata as ad
import numpy as np
import pandas as pd

from sctidy.qc.flags import summarize_cell_retention
from sctidy.core.tidy_object import sctidy_object


def chained(name, n=6):
    """One sample as remove_doublets_scdblfinder -> run_qc_report leaves it (synthetic records)."""
    barcodes = [f'c{i}-1' for i in range(n)]
    classes = pd.Categorical(['doublet'] + ['singlet'] * (n - 1), categories=['singlet', 'doublet'])
    dbl = pd.DataFrame({'library': name, 'score': np.linspace(0.9, 0.1, n), 'class': classes,
                        'reason': 'assessed'}, index=pd.Index(barcodes, name='cell_id'))
    after_dbl = barcodes[1:]
    keep = np.array([False] + [True] * (len(after_dbl) - 1))
    qc = pd.DataFrame({'batch': name, 'keep': keep}, index=pd.Index(after_dbl, name='cell_id'))
    kept = list(qc.index[keep])
    a = ad.AnnData(np.ones((len(kept), 2), dtype=np.float32), obs=pd.DataFrame(index=kept))
    a.obs['sample_id'] = name
    a.obs['scDblFinder_class'] = pd.Categorical(['singlet'] * len(kept), categories=['singlet', 'doublet'])
    a.uns['sctidy'] = {
        'scdblfinder': {'config': {'library_column': 'sample_id'}, 'cells': dbl, 'removal': {'unassessed': 'keep', 'method': 'scdblfinder',
                                                  'input_cells': n, 'retained_cells': n - 1}},
        'qc_filter': {'config': {'batch_column': 'sample_id'}, 'cells': qc},
        'schema_version': '1.0',
    }
    return a


def test_scdblfinder_audit_counts_doublets_and_qc_order():
    report = summarize_cell_retention(chained('A'), sample_column='sample_id')
    cells = report['cells']
    assert len(cells) == 6 and report['reconciles'] and report['chain_verified']
    assert cells.loc['c0-1', 'removed_by'] == 'doublet' and cells.loc['c0-1', 'sample_id'] == 'A'
    assert cells.loc['c1-1', 'removed_by'] == 'qc' and cells.loc['c1-1', 'sample_id'] == 'A'
    assert set(cells.loc[cells['current'], 'qc_status']) == {'pass'}          # recorded keep=True
    assert set(cells.loc[cells['current'], 'doublet_status']) == {'singlet'}
    stages = report['stages'].set_index('stage')['n_cells']
    assert (stages['removed_doublet'], stages['removed_qc'], stages['retained']) == (1, 1, 4)
    assert 'scDblFinder' in report['stages'].set_index('stage').at['removed_doublet', 'source']


def test_merged_object_reads_each_sample_record():
    from sctidy.workflows.samples_workflow import _merge_samples
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        merged = sctidy_object(_merge_samples({'A': chained('A'), 'B': chained('B', 8)}, 'sample_id'))
    report = merged.summarize_cell_retention()
    cells = report['cells']
    assert len(cells) == 14 and report['reconciles'] and report['chain_verified']
    assert report['conflicts'].empty
    assert cells.loc['B_c0-1', 'removed_by'] == 'doublet'
    assert list(cells.loc[cells['current']].index) == list(merged.adata.obs_names)
    by_sample = report['summary'].groupby('sample_id')['n_cells'].sum().to_dict()
    assert by_sample == {'A': 6, 'B': 8}
    kept = report['summary'][report['summary']['removed_by'].isna()]
    assert set(kept['qc_status']) == {'pass'} and set(kept['doublet_status']) == {'singlet'}
    # a single-sample merge keeps barcodes unchanged and is a plain object again
    single = _merge_samples({'A': chained('A')}, 'sample_id')
    assert summarize_cell_retention(single, sample_column='sample_id')['chain_verified']


def test_merged_without_sample_record_is_reported_not_guessed():
    from sctidy.workflows.samples_workflow import _merge_samples
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        merged = _merge_samples({'A': chained('A'), 'B': chained('B')}, 'sample_id')
    del merged.uns['sctidy']['samples']['B']
    report = summarize_cell_retention(merged)
    assert not report['chain_verified']
    assert 'sample_without_record' in set(report['conflicts']['issue'])
    b = report['cells'][report['cells']['sample_id'] == 'B']
    assert set(b['qc_status']) == {'unknown'} and set(b['doublet_status']) == {'not_scored'}
    assert report['reconciles']
