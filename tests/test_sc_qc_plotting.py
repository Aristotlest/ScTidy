import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sctidy.sc_qc_plotting import prepare_seurat_qc_plots as prepare,plot_seurat_qc_scatter as scatter,plot_seurat_qc_metrics as metrics


def source():
    x=np.arange(24,dtype=float)
    return pd.DataFrame({'nCount_RNA':x*10+1,'nFeature_RNA':x+1,'pct_mt':x/2,
        'batch':['A']*12+['B']*12,'State':['S']*24},index=[f'c{i}' for i in range(24)])


def flags():
    return pd.DataFrame({'cell_id':['c8','c9','c10','c11','c20','c21','c22','c23','extra'],
        'is_outlier':pd.array([True]*8+[pd.NA],dtype='boolean')})


def test_barcode_join_defaults_metadata_and_no_input_change():
    m=source();q=flags();before=m.copy(deep=True);qb=q.copy(deep=True)
    t=prepare(m,q.iloc[::-1]);assert len(t)==24 and t.is_outlier.sum()==8
    assert t.loc['c0','is_outlier']==False and t.loc['c8','is_outlier']==True
    assert t.State.eq('S').all()
    assert_frame_equal(m,before);assert_frame_equal(q,qb)
    assert not prepare(m).is_outlier.any()
    with pytest.raises(ValueError):prepare(m,pd.concat([q,q.iloc[:1]]))
    with pytest.raises(ValueError):prepare(m,pd.DataFrame({'cell_id':['c0'],'is_outlier':[1]}))


def test_scatter_before_after_counts_and_real_render():
    t=prepare(source(),flags());p=scatter(t)
    assert len(p.data)==40
    assert p.data.groupby('_stage',observed=True).size().tolist()==[24,16]
    p.draw()
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'scatter.png';p.save(f,width=6,height=3,dpi=70,verbose=False)
        assert f.stat().st_size>1000


@pytest.mark.parametrize('plot_type,batch,panels',[('violin',None,1),('violin','batch',2),('density',None,3),('density','batch',6)])
def test_metrics_all_branches_draw_save_preserve_values(plot_type,batch,panels):
    t=prepare(source(),flags());before=t.copy(deep=True);state=np.random.get_state()
    p=metrics(t,plot_type=plot_type,batch_column=batch,point_size=.1,facet_n_columns=2,random_seed=0)
    assert len(p.data)==72
    assert p.data.loc[p.data.metric.eq('nCount_RNA'),'value'].tolist()==t.nCount_RNA.tolist()
    p.draw()
    assert len(p.layout.layout)==panels
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'metrics.png';p.save(f,width=7,height=5,dpi=70,verbose=False)
        assert f.stat().st_size>1000
    assert_frame_equal(t,before)
    now=np.random.get_state();assert np.array_equal(state[1],now[1]) and state[2:]==now[2:]
