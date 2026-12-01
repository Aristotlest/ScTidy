"""Synthetic native plots; run from the repository root, no file output."""
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sctidy.sc_clustree_plotting import plot_seurat_clustree_overlay, prepare_clustree_overlay
from sctidy.sc_regulon_auc_plotting import plot_pyscenic_auc, prepare_pyscenic_auc
from sctidy.sc_tidy_object import ScTidyObject


def main():
    a = ad.AnnData(np.zeros((4, 2)), obs=pd.DataFrame({
        'seurat_louvain_res_0_2': [0, 0, 1, 1], 'seurat_louvain_res_0_8': [0, 1, 2, 2],
        'group': ['A', 'B', 'A', 'B'], 'library': ['synthetic']*4,
    }, index=['c1', 'c2', 'c3', 'c4']))
    a.obsm['X_umap'] = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    obj = ScTidyObject(a)
    overlay = prepare_clustree_overlay(obj, prefix='seurat_louvain_res_', library_column='library')
    overlay_plot = plot_seurat_clustree_overlay(overlay)
    activity = pd.DataFrame({'R1': [0., .1, .3, .5], 'R2': [.5, .3, .1, 0.],
                             'R0': [0., 0., 0., 0.]}, index=a.obs_names)
    heatmap = prepare_pyscenic_auc({'auc_mtx': activity}, obj, cell_type_column='group',
                                   row_cluster_k=2)
    heatmap_plot = plot_pyscenic_auc(heatmap, show_row_names=True)
    assert len(overlay['edges']) == 3
    assert len(heatmap) == 12
    return {'overlay': overlay, 'overlay_plot': overlay_plot, 'heatmap': heatmap,
            'heatmap_plot': heatmap_plot}


if __name__ == '__main__':
    main()
