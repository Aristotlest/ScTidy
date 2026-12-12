"""Linear synthetic example for the Monocle2 composition breakpoint plot."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sctidy.trajectory.monocle_trajectory_plotting import prepare_monocle_trajectory
from sctidy.trajectory.pseudotime_composition_plotting import plot_monocle2_pseudotime_composition_breakpoints
from sctidy.trajectory.pseudotime_composition import select_pseudotime_composition_bins

ids=[f'cell_{i:02d}' for i in range(30)]
pseudotime=np.linspace(0,1,30)
coordinates=pd.DataFrame({'x':pseudotime,'y':np.sin(pseudotime*4)},index=ids)
metadata=pd.DataFrame({'celltype':np.where(pseudotime<.35,'A',np.where(pseudotime<.7,'B','C')),
                       'Pseudotime':pseudotime,'State':'1'},index=ids)
selected=select_pseudotime_composition_bins(metadata,pseudotime_column='Pseudotime',
    groupby='celltype',max_bins=5,min_cells_candidates=[5],group_order=['A','B','C'])
nodes=coordinates.iloc[[0,-1]].copy()
nodes.index=['start','end']
edges=pd.DataFrame({'source':['start'],'target':['end']})
prepared=prepare_monocle_trajectory(coordinates,metadata,nodes=nodes,edges=edges)
result=plot_monocle2_pseudotime_composition_breakpoints(prepared,
    binning=selected['binning'],color_column='celltype',pseudotime_column='Pseudotime',
    mark_boundary_cells=True)
print(result['composition_table'])
print(result['boundary_table'])   # boundary rows with marker-cell columns, as in R
result['combined_plot'].draw()
