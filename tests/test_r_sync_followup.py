import anndata as ad
import numpy as np
import pandas as pd
import pytest


def qc_data():
    return ad.AnnData(np.ones((4, 2)), obs=pd.DataFrame({
        'batch': ['a', 'a', 'b', 'b'], 'nFeature_RNA': [1., 2., 1., np.nan],
        'nCount_RNA': [2., 3., 2., 4.], 'pct_mt': [0., 1., 0., 1.]},
        index=['c0','c1','c2','c3']))


def test_qc_preview_report_and_filter_both_nonmutating():
    from sctidy.qc.metrics import preview_qc
    from sctidy.qc.filtering import filter_qc
    a = qc_data(); before = a.obs.copy(deep=True)
    report = preview_qc(a, batch_column='batch', min_cells=1)
    assert set(report) == {'config', 'thresholds', 'cells', 'summary'}
    both = filter_qc(a, batch_column='batch', min_cells=1, return_type='both')
    assert set(both) == {'object', 'report'}
    pd.testing.assert_frame_equal(a.obs, before)
    with pytest.raises(ValueError): filter_qc(a, batch_column='batch', min_cells=1, return_type='bad')


def test_compare_groups_schema_and_boundaries():
    from sctidy.trajectory.monocle2_differential import compare_monocle2_groups
    counts = pd.DataFrame([[10, 20, 2, 4], [0, 1, 4, 8]], index=['g0','g1'], columns=['c0','c1','c2','c3'])
    meta = pd.DataFrame({'celltype':['A','A','B','B'], 'State':[1,1,2,2]}, index=counts.columns)
    sf = pd.Series(1., index=counts.columns)
    res = compare_monocle2_groups(counts, meta, group_1=('A',1), group_2=('B',2), size_factors=sf, dispersion_function=lambda m: .5)
    assert set(res) == {'differential_result','significant_genes','group_info','subset_cell_ids','comparison','parameters'}
    out = res['differential_result']
    assert {'gene','status','p_value','fdr','mean_A_State1','mean_B_State2','log2_fc','significant','preferred_group','color_group'} <= set(out)
    assert np.isclose(out.loc['g0','log2_fc'], np.log2(15.1/3.1))
    with pytest.raises(ValueError): compare_monocle2_groups(counts, meta, group_1=('A',1), group_2=('A',1), size_factors=sf, dispersion_function=lambda m: .5)
    with pytest.raises(ValueError): compare_monocle2_groups(counts, meta, group_1=('A',9), group_2=('B',2), size_factors=sf, dispersion_function=lambda m: .5)
