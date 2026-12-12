"""run_qc_report on a {sample_id: object} mapping (sctidy_dict): per-sample QC, pooled report.

The mapping result must equal run_qc_report on the merged object with batch_column, without
concatenating the expression matrices (synthetic data only).
"""
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sctidy.qc.filtering import run_qc_report
from sctidy.core.tidy_dict import sctidy_dict
from sctidy.core.tidy_object import sctidy_object


def _sample(name, n, shift, seed):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({'sample_id': name, 'nCount_RNA': rng.lognormal(8 + shift, .5, n).round(),
                        'nFeature_RNA': rng.lognormal(7 + shift, .4, n).round(),
                        'pct_mt': rng.gamma(2., 2. + shift, n)},
                       index=[f'BC{i:04}' for i in range(n)])          # same barcodes in each sample
    obs.iloc[:3, 1] *= 20                                              # a few outliers
    x = sp.random(n, 30, density=.2, format='csr', random_state=seed, dtype=np.float32)
    return sctidy_object(ad.AnnData(x, obs=obs), validate=False)


def _samples():
    return sctidy_dict(S2=_sample('S2', 150, 0., 1), S1=_sample('S1', 120, .8, 2))


def _quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fn(*args, **kw)


def test_mapping_equals_merged_object_with_batch_column():
    samples = _samples()
    got = _quiet(run_qc_report, samples)
    merged = ad.concat({k: v.adata for k, v in samples.items()}, index_unique='_', uns_merge='first')
    want = _quiet(run_qc_report, merged, batch_column='sample_id')
    assert type(got) is sctidy_dict and type(got['obj_filtered']) is sctidy_dict
    assert list(got['obj_filtered']) == ['S2', 'S1']
    assert all(isinstance(v, sctidy_object) for v in got['obj_filtered'].values())
    kept = sorted(f'{c}_{k}' for k, v in got['obj_filtered'].items() for c in v.obs_names)
    assert kept == sorted(want['obj_filtered'].obs_names)
    cols = ['metric', 'batch', 'method', 'scale', 'lower', 'upper']
    order = ['metric', 'batch']
    pd.testing.assert_frame_equal(got['thresholds'][cols].sort_values(order).reset_index(drop=True),
                                  want['thresholds'][cols].sort_values(order).reset_index(drop=True))
    pd.testing.assert_frame_equal(got['metric_summary_table'], want['metric_summary_table'])
    by_sample = want['batch_summary_table'].astype({'sample_id': str}).sort_values('sample_id')
    pd.testing.assert_frame_equal(
        got['batch_summary_table'].astype({'sample_id': str}).sort_values('sample_id').reset_index(drop=True),
        by_sample.reset_index(drop=True))
    assert got['summary_table']['sample_id'].tolist() == ['S2', 'S1']
    assert got['summary_table']['kept_cells'].tolist() == [v.n_obs for v in got['obj_filtered'].values()]
    assert {k: len(v) for k, v in got['outlier_cells'].items()} == \
        {k: int(n) for k, n in zip(by_sample['sample_id'], by_sample['outlier_cells'])}
    assert list(got['plots']['before']) == list(want['plots']['before']) == ['all', 'S1', 'S2']
    assert len(got['qc_table']) == merged.n_obs


def test_inputs_untouched_and_plots_draw():
    samples = _samples()
    before = {k: v.adata.obs.copy() for k, v in samples.items()}
    got = _quiet(run_qc_report, samples)
    for k, v in samples.items():
        pd.testing.assert_frame_equal(v.adata.obs, before[k])
        assert 'qc_filter' not in v.adata.uns.get('sctidy', {})
        assert 'qc_filter' in got['obj_filtered'][k].adata.uns['sctidy']    # per-sample record
    for state in ('before', 'after'):
        for figure in got['plots'][state].values():
            _quiet(figure.draw)
    for name in ('scatter', 'violin', 'density'):
        _quiet(got['plots'][name].draw)


def test_plain_dict_of_anndata_and_method_chain_to_integration_input():
    samples = {k: v.adata for k, v in _samples().items()}
    got = _quiet(run_qc_report, samples)
    assert type(got['obj_filtered']) is sctidy_dict
    picked = got['obj_filtered'].pick_sub_dict('S1')
    assert list(picked) == ['S1']


@pytest.mark.parametrize('change, match', [
    (lambda d: {}, 'at least one sample'),
    (lambda d: {**d, 'S3': d['S1']}, "occurs in samples"),
    (lambda d: {'S1': d['S1'][:0]}, 'no cells'),
    (lambda d: {'all': d['S1']}, 'named'),
])
def test_invalid_mappings(change, match):
    samples = {k: v.adata for k, v in _samples().items()}
    if match == 'named':
        a = samples['S1'].copy()
        a.obs['sample_id'] = 'all'
        data = {'all': a}
        match = "named 'all'"
    else:
        data = change(samples)
    with pytest.raises(ValueError, match=match):
        _quiet(run_qc_report, data)


def test_mapping_needs_batch_column():
    with pytest.raises(ValueError, match='batch_column is required'):
        _quiet(run_qc_report, _samples(), batch_column=None)
    with pytest.raises(ValueError, match="'donor' not found"):
        _quiet(run_qc_report, _samples(), batch_column='donor')


def test_sample_emptied_by_qc_is_named():
    samples = _samples()
    with pytest.raises(ValueError, match='S1'):
        _quiet(run_qc_report, samples, fixed_thresholds={'nCount_RNA': (1e12, None)})
