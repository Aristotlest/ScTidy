import copy

import numpy as np
import pandas as pd
import pytest

from sctidy.plotting.expression_violin import plot_bulk_violin, prepare_bulk_violin


def violin(*args, **kwargs):
    """prepare_bulk_violin, then plot_bulk_violin on the prepared dict."""
    prepared = prepare_bulk_violin(*args, **kwargs)
    return dict(prepared, plot=plot_bulk_violin(prepared))


def fixture():
    x = pd.DataFrame(
        [[0, 0, 1, 2, 3, 4, 5, 6],
         [2, 3, 4, 3, 1, 2, 4, 5],
         [0] * 8,
         [np.nan, 1, 2, 3, np.nan, 4, 5, 6]],
        index=['G1', 'CCN2', 'Constant', 'Partial'],
        columns=[f's{i}' for i in range(1, 9)],
    )
    meta = pd.DataFrame({'sample_id': x.columns, 'groups_': ['low'] * 4 + ['high'] * 4,
                         'extra': range(1, 9)})
    return x, meta


def test_sample_level_wilcoxon_bh_alias_missing_and_render():
    import matplotlib
    matplotlib.use('Agg')
    from plotnine import ggplot

    x, meta = fixture()
    x_before, meta_before = x.copy(deep=True), meta.copy(deep=True)
    np.random.seed(884)
    rng_before = np.random.get_state()
    result = violin(x, meta, ['G1', 'CTGF', 'Constant', 'Missing', 'Partial'],
                              [['low', 'high']], feature_aliases={'CTGF': 'CCN2'}, log_transform=True, random_seed=0)
    stats = result['stats']
    expected = np.log2(x.loc['G1'].to_numpy() + 1)
    from scipy.stats import mannwhitneyu
    oracle = mannwhitneyu(expected[:4], expected[4:], alternative='two-sided', method='asymptotic', use_continuity=True).pvalue
    assert stats.loc[0, 'p_value'] == pytest.approx(oracle)
    valid = stats.p_value.to_numpy()
    order = np.argsort(valid[np.isfinite(valid)], kind='mergesort')
    idx = np.flatnonzero(np.isfinite(valid))[order]
    raw = valid[idx] * len(valid) / np.arange(1, len(idx) + 1)
    adjusted = np.minimum.accumulate(raw[::-1])[::-1].clip(max=1)
    expected_bh = np.full(len(valid), np.nan)
    expected_bh[idx] = adjusted
    np.testing.assert_allclose(stats.fdr, expected_bh, equal_nan=True)
    assert stats.loc[1, 'gene_id'] == 'CCN2'
    assert stats.loc[2, 'testability'] == 'constant_expression' and np.isnan(stats.loc[2, 'p_value'])
    assert stats.loc[3, 'testability'] == 'missing_gene' and np.isnan(stats.loc[3, 'p_value'])
    assert (stats.loc[4, ['n_group1', 'n_group2']].to_numpy() == [3, 3]).all()
    assert result['sample_metadata'].extra.tolist() == meta.extra.tolist()
    assert isinstance(result['plot'], ggplot)
    result['plot'].draw()
    with pytest.raises(TypeError, match='prepare_bulk_violin'):
        plot_bulk_violin(x)
    pd.testing.assert_frame_equal(x, x_before)
    pd.testing.assert_frame_equal(meta, meta_before)
    after = np.random.get_state()
    assert rng_before[0] == after[0] and np.array_equal(rng_before[1], after[1]) and rng_before[2:] == after[2:]


def test_dataframe_equivalence_order_invariance_and_input_validation():
    x, meta = fixture()
    first = violin(x, meta, ['G1', 'CTGF'], [['low', 'high']], feature_aliases={'CTGF': 'CCN2'})
    shuffled = violin(x, meta.iloc[::-1], ['G1', 'CTGF'], [['low', 'high']], feature_aliases={'CTGF': 'CCN2'})
    pd.testing.assert_frame_equal(first['stats'], shuffled['stats'])
    frame = x.rename_axis('SYMBOL').reset_index()
    converted = violin(frame, meta, ['G1', 'CTGF'], [['low', 'high']], gene_column='SYMBOL', feature_aliases={'CTGF': 'CCN2'})
    pd.testing.assert_frame_equal(first['stats'], converted['stats'])
    with pytest.raises(ValueError):
        violin(x, meta, ['G1', 'G1'], [['low', 'high']])
    with pytest.raises(ValueError):
        violin(x, meta, ['G1'], [['low', 'missing']])
    negative = x.copy(); negative.iloc[0, 0] = -1
    with pytest.raises(ValueError):
        violin(negative, meta, ['G1'], [['low', 'high']], log_transform=True)
    with pytest.raises(ValueError):
        violin(x, meta.iloc[:-1], ['G1'], [['low', 'high']])


def test_numeric_matrix_input_and_explicit_colors():
    x, meta = fixture()
    result = violin(x.to_numpy(), meta, ['G1'], [['low', 'high']],
                              row_names=x.index.tolist(), sample_names=x.columns.tolist(),
                              color_values={'low': '#336699', 'high': '#CC5533'})
    assert result['stats'].loc[0, 'testability'] == 'tested'
    result['plot'].draw()
