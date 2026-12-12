"""Synthetic regression and frozen edgeR filtering masks."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sctidy._vendor.expression_filter import filter_by_expr
from sctidy._vendor.tmm import filter_by_cpm
from sctidy.stats.bulk_limma import run_bulk_limma


def test_frozen_edger_masks():
    fixture = json.loads((Path(__file__).parents[1]/'data/filter_by_expr_edger.json').read_text())
    assert fixture['edgeR'] == '5.0.0'
    assert len(fixture['cases']) == 36
    for case in fixture['cases']:
        counts = pd.DataFrame(case['counts'], index=case['genes'], columns=case['samples'])
        got = filter_by_expr(counts, group=case['group'], **case['parameters'])
        np.testing.assert_array_equal(got, case['expected'], err_msg=case['id'])
        assert got.name == 'passed_filter'
        pd.testing.assert_index_equal(got.index, counts.index)


def data():
    rng = np.random.default_rng(41)
    a = rng.poisson(30, (180, 6))
    a[:30] = rng.poisson(.2, (30, 6))
    a[30:40, :2] = 40
    a[30:40, 2:] = 0
    counts = pd.DataFrame(a, index=[f'g{i}' for i in range(180)], columns=list('abcdef'))
    meta = pd.DataFrame({'condition': ['A']*2+['B']*4,
                         'donor': [f'p{i}' for i in range(6)]}, index=counts.columns)
    return counts, meta


def test_group_alignment_and_no_mutation():
    counts, meta = data()
    before = counts.copy(deep=True)
    group = meta.condition
    expected = filter_by_expr(counts, group=group)
    pd.testing.assert_series_equal(expected, filter_by_expr(counts, group=group.iloc[::-1]))
    pd.testing.assert_frame_equal(counts, before)
    assert expected.iloc[30:40].all()  # expression in smaller group is sufficient


def test_unused_group_category_does_not_lower_support():
    counts, meta = data()
    meta['condition'] = pd.Categorical(meta.condition, categories=['A', 'B', 'unused'])
    out = run_bulk_limma(counts, meta, ['B - A'], condition='condition', biological_unit='donor',
                        tmm_reference_sample=None,
                        filter_method='filter_by_expr')
    assert out['filter']['required_samples'] == 2


@pytest.mark.parametrize('kwargs', [dict(min_count=-1), dict(min_count=True),
    dict(min_total_count=np.nan), dict(large_n=0), dict(min_prop=1.1),
    dict(min_count='10'), dict(min_count=complex(1, 0)), dict(max_n_samples=0),
    dict(max_n_samples=-1), dict(max_n_samples=np.nan), dict(max_n_samples=True),
    dict(max_n_samples='40')])
def test_invalid_parameters(kwargs):
    counts, meta = data()
    with pytest.raises(ValueError):
        filter_by_expr(counts, group=meta.condition, **kwargs)


def test_max_n_samples_caps_required_support():
    # edgeR 5.0 MinSampleSize <- min(MinSampleSize, max.n.samples): 2 x 60
    # samples need 45 supporting samples uncapped but 40 with the default cap.
    a = np.zeros((3, 120), dtype=int)
    a[0, :42] = 50
    a[1, :38] = 50
    a[2] = 50
    counts = pd.DataFrame(a, index=['g42', 'g38', 'all'], columns=[f's{i}' for i in range(120)])
    group = ['A']*60 + ['B']*60
    assert filter_by_expr(counts, group=group).tolist() == [True, False, True]
    assert filter_by_expr(counts, group=group, max_n_samples=np.inf).tolist() == [False, False, True]
    assert filter_by_expr(counts, group=group, max_n_samples=38).tolist() == [True, True, True]


@pytest.mark.parametrize('group', [None, ['A'], ['A']*5+[None], [['A']*6]])
def test_invalid_groups(group):
    counts, _ = data()
    with pytest.raises(ValueError):
        filter_by_expr(counts, group=group)


def test_all_filtered_mask_and_bulk_rejection():
    counts, meta = data()
    assert not filter_by_expr(counts, group=meta.condition, min_count=1e10).any()
    with pytest.raises(ValueError, match='retained genes'):
        run_bulk_limma(counts, meta, ['B - A'], condition='condition', biological_unit='donor',
                       tmm_reference_sample=None,
                       filter_method='filter_by_expr', min_count=1e10)


def test_total_count_boundary_and_missing_sample_ids():
    counts = pd.DataFrame({'a': [10, 0, 90], 'b': [0, 15, 85]},
                          index=['below_total', 'at_total', 'background'])
    mask = filter_by_expr(counts, group=['A', 'B'], min_count=10)
    np.testing.assert_array_equal(mask, [False, True, True])
    with pytest.raises(ValueError, match='sample IDs'):
        filter_by_expr(counts, group=pd.Series(['A', 'B'], index=['a', 'x']))
    np.testing.assert_array_equal(
        filter_by_expr(counts, group=['A', 'B'], min_count=0, min_total_count=0),
        [True, True, True])


@pytest.mark.parametrize('method', ['cpm', 'filter_by_expr'])
def test_bulk_filter_choice(method):
    counts, meta = data()
    kwargs = dict(min_cpm=1, min_samples=2) if method == 'cpm' else {}
    expected = (filter_by_cpm(counts, **kwargs) if method == 'cpm'
                else filter_by_expr(counts, group=meta.condition))
    out = run_bulk_limma(counts, meta.iloc[::-1], ['B - A'], condition='condition', biological_unit='donor',
                        tmm_reference_sample=None,
                        filter_method=method, **kwargs)
    result = out['df']['B - A']
    np.testing.assert_array_equal(result.passed_filter, expected)
    assert result.loc[~expected.to_numpy(), 'p_value'].isna().all()
    assert out['filter']['method'] == method
    np.testing.assert_allclose(out['libraries'].library_size, counts.loc[expected].sum())
    if method == 'filter_by_expr':
        assert out['filter']['required_samples'] == 2
        assert out['filter']['max_n_samples'] == 40
        assert out['filter']['cpm_cutoff'] == pytest.approx(10/np.median(counts.sum())*1e6)
    assert out['normalization']['reference_sample'] in counts.columns


def test_bulk_rejects_ambiguous_filter_parameters():
    counts, meta = data()
    base = dict(condition='condition', biological_unit='donor', tmm_reference_sample=None)
    with pytest.raises(ValueError, match='only'):
        run_bulk_limma(counts, meta, ['B - A'], **base, filter_method='filter_by_expr', min_cpm=1)
    with pytest.raises(ValueError, match='filter_method'):
        run_bulk_limma(counts, meta, ['B - A'], **base, filter_method='unknown')
    with pytest.raises(ValueError, match='min_cpm'):
        run_bulk_limma(counts, meta, ['B - A'], **base, filter_method='cpm')
