"""Synthetic input -> saved coordinates -> labeled native Monocle3 plot."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sctidy.trajectory.monocle_trajectory_plotting import prepare_monocle_trajectory, plot_monocle3_trajectory

ids=[f'cell_{i}' for i in range(24)]
t=np.linspace(0,1,24)
coordinates=pd.DataFrame({'x':t,'y':np.sin(4*t)},index=ids)
metadata=pd.DataFrame({'celltype':['A']*8+['B']*8+['C']*8,
                       'State':['1']*12+['2']*12},index=ids)
prepared=prepare_monocle_trajectory(coordinates,metadata)
plot=plot_monocle3_trajectory(prepared,color_column='celltype',facet_column='State',
    label_cell_groups=True,show_trajectory_graph=False,
    color_values={'A':'#0072B2','B':'#D55E00','C':'#009E73'})
plot.draw()
