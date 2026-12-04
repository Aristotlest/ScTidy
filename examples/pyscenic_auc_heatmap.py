from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anndata as ad
import numpy as np
import pandas as pd
from sctidy.sc_regulon_auc_plotting import plot_pyscenic_auc, prepare_pyscenic_auc

# Input: cells x regulons; AnnData obs rows are indexed by the same barcodes.
auc = pd.DataFrame(
    {'TF_A(+)': [0.02, 0.04, 0.08, 0.10],
     'TF_B(+)': [0.30, 0.20, 0.10, 0.40],
     'TF_C(+)': [0.00, 0.00, 0.50, 0.50]},
    index=['cell_1', 'cell_2', 'cell_3', 'cell_4'],
)
data = ad.AnnData(
    np.zeros((4, 1)),
    obs=pd.DataFrame(
        {'cell_type': ['T cell', 'T cell', 'Myeloid', 'Myeloid']},
        index=['cell_1', 'cell_2', 'cell_3', 'cell_4'],
    ),
)

# Cell-level z-scores and global row clustering (R dist/hclust/cutree); cluster 1
# is selected after the global row tree has been cut. Nothing is saved or shown.
long_table = prepare_pyscenic_auc(
    {'auc_matrix': auc},
    data,
    cell_type_column='cell_type',
    top_n=3,
    row_cluster_k=2,
    cluster_number=1,
)
plot = plot_pyscenic_auc(long_table, legend_limits=(-2, 2), show_row_names=True)
