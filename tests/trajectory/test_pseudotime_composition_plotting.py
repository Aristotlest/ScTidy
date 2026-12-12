import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from sctidy.trajectory.monocle_trajectory_plotting import prepare_monocle_trajectory
from sctidy.trajectory.pseudotime_composition_plotting import plot_monocle2_pseudotime_composition_breakpoints
from sctidy.trajectory.pseudotime_composition import select_pseudotime_composition_bins

def test_breakpoint_plot_replays_saved_bins_and_renders():
    ids=[f'c{i}' for i in range(20)]
    pt=np.linspace(0,1,20)
    coords=pd.DataFrame({'x':pt,'y':np.sin(pt*4)},index=ids)
    meta=pd.DataFrame({'celltype':['A']*7+['B']*7+['C']*6,'Pseudotime':pt,'State':['1']*20},index=ids)  # R requires state_column
    selected=select_pseudotime_composition_bins(meta,pseudotime_column='Pseudotime',groupby='celltype',max_bins=4,min_cells_candidates=[4],group_order=['A','B','C'])
    result=plot_monocle2_pseudotime_composition_breakpoints(
        prepare_monocle_trajectory(coords,meta,nodes=coords.iloc[[0,-1]].rename(index={ids[0]:'start',ids[-1]:'end'}),edges=pd.DataFrame({'source':['start'],'target':['end']})),binning=selected['binning'],
        color_column='celltype',pseudotime_column='Pseudotime')
    assert result['composition_table'].bin.nunique()==selected['binning']['bin_count']
    # R return: marker columns live in boundary_table (no separate marker table).
    assert list(result)==['combined_plot','trajectory_plot','composition_plot','composition_table','boundary_table','cell_groups']
    table=result['boundary_table']
    assert table.marker_cell_id.notna().all() and table.draw_group.ge(1).all()
    assert result['cell_groups'].columns[:3].tolist()==['cell_id','composition_bin','composition_group_label']
    for name,plot in [('trajectory',result['trajectory_plot']),('composition',result['composition_plot']),('combined',result['combined_plot'])]:
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/(name+'.png')
            plot.draw()
            plot.save(f,width=6,height=4,dpi=70,verbose=False)
            assert f.stat().st_size>1000
