"""Synthetic linear example. Explicit log1p normalized X; no automatic saving."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.sparse import csr_matrix
from sctidy.sc_dotplot import prepare_seurat_dotplot, plot_dotplot

adata = AnnData(
    csr_matrix(np.log1p([[0., 2.], [1., 3.], [4., 0.], [6., 1.]])),
    obs=pd.DataFrame({'celltype': ['T', 'T', 'Myeloid', 'Myeloid']}, index=['c1','c2','c3','c4']),
    var=pd.DataFrame(index=['GENE_A','GENE_B']),
)
# Reuse your normalized AnnData; source can be X, raw, or layer:<name>.
# Scaling uses only retained groups. Default scale_min=0 follows the R wrapper.
dotplot_table = prepare_seurat_dotplot(
    adata, source='X', cell_type_column='celltype', features=['GENE_A','GENE_B'],
    input_scale='log1p', group_order=['T','Myeloid'], scale=True, scale_min=0, scale_max=2.5,
)
# Inspect n_valid/n_missing and avg_exp alongside the color values.
dotplot = plot_dotplot(
    dotplot_table, point_size=10, x_axis_text_angle=45, title='Expression by cell type',
)
