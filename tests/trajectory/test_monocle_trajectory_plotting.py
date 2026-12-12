import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sctidy.trajectory.monocle_trajectory_plotting import (
    prepare_monocle_trajectory,
    plot_monocle2_trajectory,
    plot_monocle3_trajectory,
    plot_monocle_trajectory,
)

def data():
    ids=[f'c{i}' for i in range(12)]
    theta=np.linspace(0,2*np.pi,12,endpoint=False)
    xy=pd.DataFrame({'x':np.cos(theta),'y':np.sin(theta)},index=ids)
    meta=pd.DataFrame({'celltype':pd.Categorical(['A']*4+['B']*4+['C']*4,categories=['C','B','A']),
        'State':['1']*6+['2']*6,'Pseudotime':np.linspace(0,1,12)},index=ids)
    nodes=pd.DataFrame({'x':[-.7,0,.7],'y':[0,0,0]},index=['n0','n1','n2'])
    edges=pd.DataFrame({'source':['n0','n1'],'target':['n1','n2']})
    return xy,meta,nodes,edges

def test_alignment_graph_and_input_immutability():
    xy,m,n,e=data();before=m.copy(deep=True);p=prepare_monocle_trajectory(xy.iloc[::-1],m,nodes=n,edges=e)
    assert p['cells'].cell_id.tolist()==m.index.tolist();assert len(p['segments'])==2
    assert_frame_equal(m,before)
    with pytest.raises(ValueError):prepare_monocle_trajectory(xy,m,nodes=n)
    with pytest.raises(ValueError):prepare_monocle_trajectory(xy,m,nodes=n,edges=pd.DataFrame({'source':['bad'],'target':['n1']}))

def test_monocle2_modes_and_real_render():
    xy,m,n,e=data();p=prepare_monocle_trajectory(xy,m,nodes=n,edges=e)
    plots=[plot_monocle2_trajectory(p,'celltype',facet_by_color_column=True),
        plot_monocle2_trajectory(p,'celltype',facet_by_color_column=False,facet_column='State',color_order=['A','B','C']),
        plot_monocle3_trajectory(p,'Pseudotime',facet_column='State',show_trajectory_graph=False)]
    for i,plot in enumerate(plots):
        plot.draw()
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/f'{i}.png';plot.save(f,width=6,height=5,dpi=70,verbose=False);assert f.stat().st_size>1000
    assert plot_monocle_trajectory(p,method='monocle2',color_column='celltype',facet_by_color_column=False) is not None

def test_boundaries():
    xy,m,n,e=data()
    with pytest.raises(ValueError):plot_monocle3_trajectory(prepare_monocle_trajectory(xy,m),show_trajectory_graph=True)
    # R plot_monocle3_trajectory passes label_cell_groups = FALSE for pseudotime.
    p=plot_monocle3_trajectory(prepare_monocle_trajectory(xy,m),'Pseudotime',label_cell_groups=True,show_trajectory_graph=False)
    assert len(p.layers)==2
    with pytest.raises(ValueError):plot_monocle2_trajectory(prepare_monocle_trajectory(xy,m),'Pseudotime',color_order=['A'])

def test_group_labels_are_global_medians_repeated_per_facet():
    # monocle3 plot_cells computes label positions before facet_wrap is added,
    # so every panel shows the same colour-group medians.
    xy,m,n,e=data();prepared=prepare_monocle_trajectory(xy,m,nodes=n,edges=e)
    before=prepared['cells'].copy(deep=True)
    p=plot_monocle3_trajectory(prepared,'celltype',facet_column='State',label_cell_groups=True)
    labels=p.layers[-1]._data
    expected=before.assign(celltype=before.celltype.astype(str)).groupby('celltype')[['x','y']].median()
    actual=labels.set_index('_label')[['x','y']]
    np.testing.assert_allclose(actual.loc[expected.index].to_numpy(),expected.to_numpy())
    p.draw()
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'groups.png';p.save(f,dpi=70,verbose=False);assert f.stat().st_size>1000
    assert_frame_equal(prepared['cells'],before)

def monocle2_result():
    xy,m,n,e=data()
    cells=pd.concat([xy,m],axis=1);cells.insert(0,'cell_id',cells.index)
    return {'cells':cells,'nodes':n,'edges':e,'ddrtree':{}}

def monocle3_result():
    import anndata as ad
    xy,m,n,e=data()
    a=ad.AnnData(np.zeros((12,1)),obs=m.drop(columns='Pseudotime').assign(
        monocle3_pseudotime=[np.inf]+list(np.linspace(0,1,11))))
    a.obs_names=xy.index
    a.uns['monocle3_graph']={'embedding':xy.rename(columns={'x':'UMAP_1','y':'UMAP_2'}).iloc[::-1],
                            'nodes':n.rename(columns={'x':'UMAP_1','y':'UMAP_2'}),'edges':e}
    a.uns['monocle3_ordering']={'root_pr_nodes':['n0']}
    return a

def test_trajectory_results_are_prepared_directly():
    xy,m,n,e=data()
    manual=prepare_monocle_trajectory(xy,m,nodes=n,edges=e)
    direct=prepare_monocle_trajectory(monocle2_result())
    assert_frame_equal(direct['cells'],manual['cells']);assert_frame_equal(direct['segments'],manual['segments'])
    for plot in (plot_monocle2_trajectory(monocle2_result(),'State'),
                 plot_monocle_trajectory(monocle2_result(),method='monocle2',color_column='State')):
        assert_frame_equal(plot.data,plot_monocle2_trajectory(manual,'State').data)
    a=monocle3_result();before=a.obs.copy(deep=True)
    p3=prepare_monocle_trajectory(a)
    assert p3['root_nodes']==['n0'] and p3['cells'].cell_id.tolist()==xy.index[::-1].tolist()
    assert np.isnan(p3['cells'].set_index('cell_id').loc['c0','Pseudotime'])
    assert len(p3['segments'])==2;assert_frame_equal(a.obs,before)
    plot_monocle3_trajectory(a,'Pseudotime').draw()
    with pytest.raises(ValueError):prepare_monocle_trajectory(monocle2_result(),m)
    with pytest.raises(ValueError):prepare_monocle_trajectory({'cells':xy})
    with pytest.raises(ValueError):prepare_monocle_trajectory(xy)


def test_numeric_categoricals_and_integer_state_are_discrete():
    xy,m,n,e=data()
    m=m.assign(State=[1]*6+[2]*6, cl=pd.Categorical([0]*6+[1]*6), size=pd.Categorical([1.0]*6+[2.5]*6))
    p=prepare_monocle_trajectory(xy,m,nodes=n,edges=e)
    for column, levels in (('State',['1','2']), ('cl',['0','1']), ('size',['1','2.5'])):
        plot=plot_monocle2_trajectory(p,column,facet_by_color_column=False)
        colours=plot.data['_color']
        assert list(colours.cat.categories)==levels and colours.notna().all(), column
        plot.draw()
