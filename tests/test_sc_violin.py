import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csr_matrix
from scipy.stats import mannwhitneyu
from pandas.testing import assert_frame_equal
from sctidy.expression_violin import prepare_seurat_violin as prepare, compare_seurat_violin_groups, plot_seurat_violin as plot


def data(sparse=False):
    x=np.column_stack([np.arange(12,dtype=float),np.ones(12)])
    return AnnData(csr_matrix(x) if sparse else x,obs=pd.DataFrame({'celltype':['A']*4+['B']*4+['C']*4,'State':['s']*12},index=[f'c{i}' for i in range(12)]),var=pd.DataFrame(index=['gene','constant']))


def test_preserve_metadata_values_and_sparse():
    a=data();before=a.X.copy()
    t=prepare(a,source='X',features=['constant','gene'],groupby='celltype')
    s=prepare(data(True),source='X',features=['constant','gene'],groupby='celltype')
    assert_frame_equal(t,s)
    assert len(t)==24 and 'obs:State' in t and t.selected.all()
    assert t.feature.cat.categories.tolist()==['constant','gene']
    np.testing.assert_array_equal(a.X,before)
    a.X[0,0]=np.nan
    t=prepare(a,source='X',features=['gene'],groupby='celltype')
    assert len(t)==12 and t.selected.sum()==11 and t.value.isna().sum()==1


def test_group_order_reorders_levels_and_keeps_all_observed_groups():
    t=prepare(data(),source='X',features=['gene'],groupby='celltype',group_order=['C','A'])
    assert t.group.cat.categories.tolist()==['C','A','B']
    with pytest.raises(ValueError):prepare(data(),source='X',features=['gene'],groupby='celltype',group_order=['A','A'])


def test_tests_oracle_and_per_feature_bh():
    from statsmodels.stats.multitest import multipletests
    t=prepare(data(),source='X',features=['gene','constant'],groupby='celltype')
    s=compare_seurat_violin_groups(t,comparisons=[['A','B'],['A','C']])
    raw=[mannwhitneyu(np.arange(4),np.arange(4,8),method='auto').pvalue,
         mannwhitneyu(np.arange(4),np.arange(8,12),method='auto').pvalue]
    np.testing.assert_allclose(s.loc[s.feature.eq('gene'),'p_value'],raw)
    np.testing.assert_allclose(s.loc[s.feature.eq('gene'),'fdr'],multipletests(raw,method='fdr_bh')[1])
    # R 4.6 wilcox.test: constant input with both n < 50 takes the exact branch, p = 1.
    assert (s.loc[s.feature.eq('constant'),'p_value']==1.0).all()
    with pytest.raises(ValueError):compare_seurat_violin_groups(t,comparisons=[['A','absent']])
    with pytest.raises(ValueError):compare_seurat_violin_groups(t,comparisons=[['A','B'],['B','A']])


def test_real_layers_annotations_draw_save_and_seed():
    t=prepare(data(),source='X',features=['gene'],groupby='celltype')
    before=t.copy(deep=True);state=np.random.get_state()
    s=compare_seurat_violin_groups(t,comparisons=[['A','B']])
    p=plot(t,stats=s,point_size=.2,random_seed=7)
    p.draw()
    assert len(p.layers)==8
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'violin.png';p.save(f,width=5,height=4,dpi=80,verbose=False)
        assert f.stat().st_size>1000
    assert not f.exists()
    assert_frame_equal(t,before)
    assert np.array_equal(state[1],np.random.get_state()[1])
    with pytest.raises(ValueError):plot(t,random_seed=-1)


def test_multiple_feature_facets_and_annotations():
    a=data();a.X[:,1]=a.X[:,0]*2
    t=prepare(a,source='X',features=['gene','constant'],groupby='celltype')
    s=compare_seurat_violin_groups(t,comparisons=[['A','B']])
    p=plot(t,stats=s,plot_n_columns=2,point_size=0)
    p.draw()
    # R: one ggplot per feature (title = feature) joined by wrap_plots(ncol = 2).
    assert [len(row.items) for row in p.items]==[2]
    assert [q.labels.get('title',None) for q in p.items[0].items]==['gene','constant']
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'facets.png';p.save(f,width=7,height=3,dpi=80,verbose=False)
        assert f.stat().st_size>1000
