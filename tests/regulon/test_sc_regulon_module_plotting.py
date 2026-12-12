import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from scipy.cluster.hierarchy import linkage, leaves_list
from sctidy.regulon.specificity import analyze_pyscenic_modules
from sctidy.regulon.module_plotting import (
    prepare_pyscenic_modules_heatmap as prepare,
    plot_pyscenic_modules as plot,
)


def source():
    auc = pd.DataFrame({'R1':[0,1,3,4,8,9], 'R2':[9,8,3,4,0,1],
                        'R3':[1,2,8,9,2,3], 'constant':[1]*6},index=list('abcdef'))
    meta = pd.DataFrame({'celltype':['A','A','B','B','C','C']},index=auc.index)
    return analyze_pyscenic_modules(auc,meta,sample_column=None,row_cluster_k=2)['df']


def test_preserves_analysis_support_values_and_global_order():
    src=source(); before=src.copy(deep=True)
    table=prepare(src,group_order=['C','A'])
    assert_frame_equal(src,before)
    assert len(table)==len(src)
    assert table.loc[table.regulon.eq('constant'),'selected'].eq(False).all()
    assert table.cell_group.cat.categories.tolist()==['C','A','B']
    for col in src.columns:
        if col!='cell_group':
            pd.testing.assert_series_equal(table[col],src[col])
    expected=src.loc[src.hc_tree_eligible,['regulon','row_order']].drop_duplicates().sort_values('row_order').regulon.tolist()
    assert table.attrs['module_plot_regulon_order']==expected


def test_subsets_keep_global_modules_and_rows():
    src=source(); table=prepare(src,cluster_number=2)
    assert table.loc[table.selected,'module'].eq(2).all()
    assert len(table)==len(src)
    assert not table.selected.all()
    assert_frame_equal(table[['module','row_order']],src[['module','row_order']])
    with pytest.warns(UserWarning):
        subset=prepare(src,regulon_names=['R1','constant','absent'])
    assert set(subset.loc[subset.selected,'regulon'])=={'R1'}
    with pytest.raises(ValueError): prepare(src,cluster_number=99)
    with pytest.raises(ValueError): prepare(src,max_plot_entries=1)


def test_column_tree_uses_drawn_unclipped_z_and_no_rng_change():
    src=source(); state=np.random.get_state()
    with pytest.warns(UserWarning,match='ignored'):
        table=prepare(src,regulon_names=['R1','R3'],cluster_columns=True,group_order='invalid ignored')
    m=table.loc[table.selected].pivot(index='regulon',columns='cell_group',values='mean_auc_z').reindex(index=table.attrs['module_plot_regulon_order'],columns=['A','B','C'])
    expected=[['A','B','C'][i] for i in leaves_list(linkage(m.to_numpy().T,method='complete'))]
    assert table.cell_group.cat.categories.tolist()==expected
    now=np.random.get_state()
    assert np.array_equal(state[1],now[1]) and state[2:]==now[2:]
    broken=src.copy(); broken.loc[0,'mean_auc_z']=np.nan
    with pytest.raises(ValueError,match='finite'): prepare(broken,cluster_columns=True)
    with pytest.raises(ValueError): prepare(src,column_distance_method='cosine')
    assert prepare(src,cluster_columns=True,column_distance_method='manhattan',column_hclust_method='average').selected.any()


def test_render_save_labels_and_legend_do_not_change_values():
    table=prepare(source()); before=table.copy(deep=True)
    p=plot(table,show_row_names=True,legend_limits=(-.1,.1))
    q=plot(table,legend_limits=None)
    np.testing.assert_array_equal(p.data.mean_auc_z,q.data.mean_auc_z)
    fig=p.draw(); q.draw()
    assert 'R1' in [x.get_text() for x in fig.axes[0].get_yticklabels()]
    assert p.layout.layout.shape[0]==1
    with tempfile.TemporaryDirectory() as folder:
        image=Path(folder)/'module.png'
        p.save(image,width=5,height=3,dpi=80,verbose=False)
        assert image.stat().st_size>1000
    assert not image.exists()
    assert_frame_equal(table,before)


def test_invalid_keys_eligibility_and_empty_selection():
    src=source()
    with pytest.raises(ValueError): prepare(pd.concat([src,src.iloc[:1]]))
    # R stops before warning when no requested regulon is eligible.
    with pytest.raises(ValueError,match='None of `regulon_names`'): prepare(src,regulon_names=['constant'])
    with pytest.raises(ValueError): prepare(src,group_order=['A','A'])
    with pytest.raises(ValueError): plot(prepare(src),color_palette='R-only-palette')
