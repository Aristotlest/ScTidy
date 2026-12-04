"""Existing-coordinate categorical and continuous plots; no UMAP fitting."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from anndata import AnnData
from sctidy.sc_embedding_plotting import prepare_seurat_umap, plot_umap

adata = AnnData(
    np.array([[0.], [1.], [2.], [3.], [4.], [5.]]),
    obs=pd.DataFrame({'celltype':['T','T','B','T','B','B'],
                      'patient':['P1']*3+['P2']*3},index=[f'c{i}' for i in range(6)]),
    var=pd.DataFrame(index=['GENE_A']),
)
# Replace with the existing obsm coordinates from your analysis.
adata.obsm['X_umap'] = np.array([[0.,0.],[1.,1.],[2.,0.],[0.,3.],[2.,4.],[3.,3.]])
umap_result = prepare_seurat_umap(
    adata, reduction='umap', cell_type_column='celltype', split_by='patient',
    split_levels=['P1','P2'], filter_unassigned=False,
)
# Counts and percentages use the selected cells within each patient panel.
umap_plot = plot_umap(
    umap_result, color_values={'T':'#E64B35','B':'#4DBBD5'},
    point_size=1.5, label_repel=False, show_counts=True, count_position=0,
)
feature_result = prepare_seurat_umap(
    adata, reduction='umap', features='GENE_A', source='X', split_by='patient', order=True,
)
feature_plot = plot_umap(
    feature_result, expression_range=(0,4), point_size=1.5,
    label_repel=False, show_counts=False,
)
