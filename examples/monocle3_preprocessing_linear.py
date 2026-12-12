"""Synthetic linear example; no downloads, real data or R runtime.
Run from the repository root with the sctidy environment:
python -m examples.monocle3_preprocessing_linear
(Module execution avoids shadowing by examples/monocle3_trajectory.py.)
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from sctidy.core.tidy_object import sctidy_object
from sctidy.trajectory.monocle3_trajectory import plot_monocle3_graph

rng = np.random.default_rng(7)
time = np.linspace(0, 1, 80)
rates = np.exp(time[:, None]*np.linspace(-2, 2, 24)[None, :]+2)
counts = rng.poisson(rates)
a = ad.AnnData(sparse.csr_matrix(counts),
    obs=pd.DataFrame({'optional': pd.array([None, 1]*40, dtype='Int64')},
                     index=[f'cell{i}' for i in range(80)]),
    var=pd.DataFrame(index=[f'gene{i}' for i in range(24)]))
a.layers['counts'] = a.X.copy()
obj = sctidy_object(a)
prepared = obj.preprocess_monocle3_cds(source='layer:counts', method='PCA', n_dims=8)
reduced = prepared.reduce_monocle3_dimension(reduction='monocle3_pca', n_neighbors=10)
clustered = reduced.cluster_monocle3_cells(reduction='monocle3_umap', k=10)
learned = clustered.learn_monocle3_graph(reduction='monocle3_umap',
    partitions='monocle3_partitions', clusters='monocle3_clusters',
    n_centers=8, close_loop=False, prune_graph=False)
ordered = learned.order_monocle3_cells(root_cells=['cell0'])
# Computation and drawing stay separate. No files are implicitly written.
plot = plot_monocle3_graph(ordered.adata.uns['monocle3_graph'],
                              ordered.adata.uns['monocle3_ordering'])
figure = plot.draw()
