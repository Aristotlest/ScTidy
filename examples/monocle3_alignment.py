"""Synthetic counts -> PCA -> residual/MNN -> UMAP -> graph -> draw.

Run from repository root: python -m examples.monocle3_alignment
No real data, downloads, R production runtime or automatic file output.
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

rng = np.random.default_rng(2016)
t = np.tile(np.linspace(0, 1, 48), 2)
batch = np.repeat(['a', 'b'], 48)
qc = rng.normal(size=96)
rates = np.exp(2+t[:, None]*np.linspace(-1, 1, 30)+
    (batch == 'b')[:, None]*np.linspace(-.4, .6, 30)+.05*qc[:, None])
counts = sparse.csr_matrix(rng.poisson(rates))
a = ad.AnnData(counts, obs=pd.DataFrame({'batch': pd.Categorical(batch), 'qc': qc},
    index=[f'cell{i}' for i in range(96)]),
    var=pd.DataFrame(index=[f'g{i}' for i in range(30)]))
a.layers['counts'] = counts.copy()
pca = sctidy_object(a).preprocess_monocle3_cds(source='layer:counts', n_dims=8)
aligned = pca.align_monocle3_cds(reduction='monocle3_pca', alignment_group='batch',
    alignment_k=8, residual_model_formula_str='~ qc')
reduced = aligned.reduce_monocle3_dimension(reduction='monocle3_aligned', n_neighbors=10)
clustered = reduced.cluster_monocle3_cells(reduction='monocle3_umap', k=10)
learned = clustered.learn_monocle3_graph(reduction='monocle3_umap',
    partitions='monocle3_partitions', clusters='monocle3_clusters',
    n_centers=8, close_loop=False, prune_graph=False)
ordered = learned.order_monocle3_cells(root_cells=['cell0'])
plot = plot_monocle3_graph(ordered.adata.uns['monocle3_graph'],
    ordered.adata.uns['monocle3_ordering'])
figure = plot.draw()
