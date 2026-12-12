"""Synthetic VST/residual -> unchanged DDRTree, plus representation-only plots.

ICA PQ ordering is not implemented and is deliberately not demonstrated as MST.
No files are saved automatically.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from plotnine import ggplot, aes, geom_point, theme_bw
from sctidy.trajectory.monocle2_reduction import prepare_monocle2_expression, reduce_monocle2_dimension
from sctidy.trajectory.monocle2_trajectory import fit_monocle2_trajectory


def run_example():
    rng = np.random.default_rng(44)
    n = 90
    meta = pd.DataFrame({'batch':np.tile(['a','b','c'],30), 'time':np.linspace(0,1,n)},
                        index=[f'cell{i}' for i in range(n)])
    mu = np.exp(rng.normal(2,.3,(18,1))+rng.normal(0,1,(18,1))*meta.time.to_numpy())
    counts = pd.DataFrame(rng.poisson(mu),index=[f'gene{i}' for i in range(18)],columns=meta.index)
    before = counts.copy(deep=True)
    totals = counts.sum(axis=0)
    sf = totals/np.exp(np.mean(np.log(totals)))
    prepared = prepare_monocle2_expression(counts,meta,size_factors=sf,normalization_method='VST',
        asympt_disp=.2,extra_pois=.8,residual_formula='~C(batch)',scaling=True)
    reps = {method:reduce_monocle2_dimension(prepared,method=method,max_iter=750,
            perplexity=10,n_dims=8) for method in ['PCA','ICA','tSNE']}
    trajectory = fit_monocle2_trajectory(counts,meta,ordering_genes=counts.index,
        min_cells=1,remove_outliers=False,n_principal_points=8,max_iter=3,
        normalization_method='VST',asympt_disp=.2,extra_pois=.8,residual_formula='~C(batch)')
    plots = {}
    for method,result in reps.items():
        frame = result['embedding'].copy()
        frame.columns = ['x','y']
        frame['batch'] = meta.batch
        plot = ggplot(frame,aes('x','y',color='batch'))+geom_point()+theme_bw()
        plt.close(plot.draw())
        plots[method] = plot
    from sctidy.trajectory.monocle_trajectory_plotting import (
        prepare_monocle_trajectory,
        plot_monocle_trajectory,
    )
    frame = trajectory['cells']
    obj = prepare_monocle_trajectory(frame[['x','y']],frame.drop(columns=['x','y','cell_id']),
                                     nodes=trajectory['nodes'],edges=trajectory['edges'])
    plot = plot_monocle_trajectory(obj,color_column='Pseudotime')
    plt.close(plot.draw())
    plots['DDRTree'] = plot
    pd.testing.assert_frame_equal(counts,before)
    return dict(prepared=prepared,representations=reps,trajectory=trajectory,plots=plots)


if __name__ == '__main__':
    result = run_example()
    print('Synthetic VST/residual -> DDRTree ordering and four plotnine draws; no files saved.')
    print('ICA is representation only; PQ ordering remains unavailable.')
