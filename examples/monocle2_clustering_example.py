"""Synthetic counts -> normalization -> PCA -> optional clustering -> draw.

No annotation, trajectory, State or BEAM object is overwritten.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from plotnine import ggplot, aes, geom_point, theme_bw
import matplotlib.pyplot as plt
from sctidy.trajectory.monocle2_reduction import prepare_monocle2_expression, reduce_monocle2_dimension
from sctidy.trajectory.monocle2_clustering import prepare_monocle2_knn_graph, cluster_monocle2_cells


def run_example():
    rng = np.random.default_rng(71)
    ids = [f'c{i}' for i in range(48)]
    meta = pd.DataFrame({'celltype':pd.Categorical(['early']*24+['late']*24,
        categories=['early','late','unobserved']), 'State':[99]*48},index=ids)
    mu = np.full((16,48),4.)
    mu[:8,:24] = 18
    mu[8:,24:] = 18
    counts = pd.DataFrame(rng.poisson(mu),index=[f'g{i}' for i in range(16)],columns=ids)
    old_counts, old_meta = counts.copy(deep=True), meta.copy(deep=True)
    totals = counts.sum(axis=0)
    sf = totals/np.exp(np.log(totals).mean())
    prepared = prepare_monocle2_expression(counts,meta,size_factors=sf)
    reduced = reduce_monocle2_dimension(prepared,method='PCA')
    graph = prepare_monocle2_knn_graph(reduced,k=5,weight=True)
    clustered = cluster_monocle2_cells(graph_result=graph,method='leiden',random_seed=19,louvain_iter=3)
    frame = clustered['embedding'].copy()
    frame.columns = ['x','y']
    frame['celltype'] = clustered['cells']['celltype']
    frame['Cluster'] = clustered['cells']['Cluster']
    plots = {}
    for col in ['celltype','Cluster']:
        p = ggplot(frame,aes('x','y',color=col))+geom_point()+theme_bw()
        fig = p.draw()
        plt.close(fig)
        plots[col] = p
    pd.testing.assert_frame_equal(counts,old_counts)
    pd.testing.assert_frame_equal(meta,old_meta)
    pd.testing.assert_frame_equal(clustered['cells'].drop(columns='Cluster'),meta)
    assert 'Cluster' not in reduced['metadata']
    return dict(counts=counts,reduced=reduced,clustered=clustered,plots=plots)


if __name__ == '__main__':
    r = run_example()
    print('Synthetic counts -> log normalization -> PCA -> Leiden; two plotnine.draw calls; celltype/State unchanged.')
