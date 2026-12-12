import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sctidy.regulon.group_plotting import (
    prepare_pyscenic_auc_by_group as prep_auc,
    plot_pyscenic_auc_by_group as plot_auc,
)
from sctidy.trajectory.monocle2_volcano_plotting import (
    prepare_monocle2_branch_volcano as prep_v,
    plot_monocle2_branch_volcano as plot_v,
)


def test_auc_alignment_order_support_narrow_and_no_threshold_estimation():
    auc=pd.DataFrame({'R':[0.,1.,np.nan,2.], 'constant':[0.]*4},index=list('abcd'))
    meta=pd.DataFrame({'celltype':['Z','A','Z','A'],'State':[1,2,3,4]},index=list('dcba'))
    before=auc.copy(deep=True)
    p=prep_auc(auc,meta,'celltype',['R','constant'],group_order=['Z'],thresholds={'R':.5})
    t=p['df'];assert t.cell_group.cat.categories.tolist()==['Z','A']
    assert t.loc[t.regulon_name.eq('R'),'cell_id'].tolist()==list('dcba')
    np.testing.assert_allclose(t.loc[t.regulon_name.eq('R'),'auc'],[2,np.nan,1,0],equal_nan=True)
    assert 'obs:State' in t
    d=p['diagnostics'].set_index('regulon_name')
    assert d.loc['R','n_valid']==3 and not d.loc['R','narrow']
    assert d.loc['constant','narrow'] and np.isnan(d.loc['constant','threshold'])
    assert_frame_equal(auc,before)
    plots=plot_auc(p);assert set(plots)=={'R','constant'}
    assert len(plots['R'].layers)==3 and len(plots['constant'].layers)==2
    with tempfile.TemporaryDirectory() as folder:
        for name,plot in plots.items():
            plot.draw();f=Path(folder)/(name+'.png');plot.save(f,width=4,height=3,dpi=70,verbose=False)
            assert f.stat().st_size>1000


def result():
    return pd.DataFrame({'gene':['up','down','zero','missing'], 'log2_fc':[2.,-2.,0.,1.],
        'fdr':[.001,.02,0,np.nan], 'color_group':['A (sig)','B (sig)','Not significant','Not significant'],
        'significant':[True,True,False,False]})


def test_volcano_zero_na_threshold_labels_and_immutability():
    src=result();before=src.copy(deep=True)
    t=prep_v(src,'A','B',highlighted_genes=[['down','purple']],fold_change_cutoff=1.5)
    assert_frame_equal(src,before)
    assert t.fdr.isna().sum()==1 and t.fdr.iloc[2]==0
    assert t.plot_fdr.iloc[2]==np.finfo(float).tiny
    assert t.neg_log10_fdr.iloc[3]==0
    assert t.loc[t.label_selected,'gene'].tolist()==['up']
    assert t.loc[t.highlighted,'gene'].tolist()==['down']
    p=plot_v(t);p.draw()
    with tempfile.TemporaryDirectory() as folder:
        f=Path(folder)/'volcano.png';p.save(f,width=5,height=4,dpi=80,verbose=False)
        assert f.stat().st_size>1000


def test_validation_and_full_na_distribution():
    a=pd.DataFrame({'R':[np.nan]},index=['c'])
    m=pd.DataFrame({'group':['G']},index=['c'])
    p=prep_auc(a,m,'group',['R'])
    assert p['diagnostics'].narrow.all() and p['df'].auc.isna().all()
    with pytest.warns(UserWarning),pytest.raises(ValueError):prep_auc(a,m,'group',['absent'])
    b=result();b.loc[0,'fdr']=-.1
    with pytest.raises(ValueError):prep_v(b,'A','B')
    with pytest.raises(ValueError):prep_v(result(),'A','A')
