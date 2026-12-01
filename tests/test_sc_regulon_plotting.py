"""Synthetic sample-level plotting contracts and real rendering."""
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sctidy.sc_regulon_specificity import summarize_pyscenic_auc
from sctidy.sc_regulon_plotting import plot_pyscenic_sample_diagnostics as plot


def summary():
    auc = pd.DataFrame({'R1': [0., np.nan, 0.8, 0.6], 'R2': [np.nan]*4},
                       index=['c1', 'c2', 'c3', 'c4'])
    meta = pd.DataFrame({'celltype': ['A']*4, 'sample_id': ['s1','s1','s2','s2']}, index=auc.index)
    return summarize_pyscenic_auc(auc, meta, level='sample')


def test_preserve_na_zero_support_equal_sample_line_and_draw():
    table = summary(); before = table.copy(deep=True)
    p = plot(table, sample_order=['s2','s1'])
    assert_frame_equal(table, before)
    assert p.data['sample_id'].cat.categories.tolist() == ['s2','s1']
    # Rows follow R's dplyr key order (sample axis order); all-NA R2 has no rows, as in R.
    assert p.data.query("regulon == 'R1'").mean_auc.tolist() == pytest.approx([0.7, 0.])
    assert p.data.query("regulon == 'R2'").empty
    assert p.data.query("regulon == 'R1'").n_cells_valid.tolist() == [2,1]
    assert p.data.group_mean_auc.tolist() == pytest.approx([0.35, 0.35])
    assert plot(table).data['sample_id'].cat.categories.tolist() == ['s1','s2']
    p.draw()


def test_conditions_alignment_render_and_no_line():
    table = summary()
    meta = pd.DataFrame({'genotype':['KO','WT'], 'treatment':['drug','vehicle']}, index=['s2','s1'])
    p = plot(table, regulon_names=['R1'], condition_columns=['genotype','treatment'], sample_metadata=meta)
    assert p.data.condition_0.tolist() == ['WT','KO']
    p.draw()
    q = plot(table, show_mean_line=False)
    assert len(q.layers) == 1
    q.draw()


def test_invalid_inputs():
    table = summary()
    for invalid in [pd.concat([table, table.iloc[:1]]), table.assign(mean_auc=True), table.assign(mean_auc='bad'), table.assign(mean_auc=np.inf)]:
        with pytest.raises((ValueError, TypeError)):
            plot(invalid)
    with pytest.raises(ValueError):
        plot(table, regulon_names=['absent'])
    with pytest.raises(ValueError):
        plot(table, condition_columns=['treatment'])
    meta = pd.DataFrame({'treatment':['a','b']}, index=['s1','s1'])
    with pytest.raises(ValueError):
        plot(table, condition_columns=['treatment'], sample_metadata=meta)
