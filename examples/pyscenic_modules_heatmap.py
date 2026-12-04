"""Synthetic linear module-heatmap example; run from the ScTidy source root.
No automatic saving. A module is a regulon cluster, not a cell type.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sctidy.sc_regulon_specificity import analyze_pyscenic_modules
from sctidy.sc_regulon_module_plotting import (
    prepare_pyscenic_modules_heatmap, plot_pyscenic_modules,
)

auc = pd.DataFrame(
    {'TF_A(+)': [0, 1, 3, 4, 8, 9],
     'TF_B(+)': [9, 8, 3, 4, 0, 1],
     'TF_C(+)': [1, 2, 8, 9, 2, 3]},
    index=['c1', 'c2', 'c3', 'c4', 'c5', 'c6'],
)
metadata = pd.DataFrame(
    {'celltype': ['T', 'T', 'Myeloid', 'Myeloid', 'B', 'B']}, index=auc.index,
)
# For actual work reuse the existing analysis table instead of rerunning it.
# This synthetic example has no biological replicates: descriptive only.
module_result = analyze_pyscenic_modules(
    auc, metadata, cell_type_column='celltype', sample_column=None, row_cluster_k=2,
)
# mean_auc_z is already computed across group means, not across individual cells.
module_heatmap_table = prepare_pyscenic_modules_heatmap(
    module_result, cluster_columns=True,
    column_distance_method='euclidean', column_hclust_method='complete',
)
module_heatmap = plot_pyscenic_modules(
    module_heatmap_table, show_row_names=True, legend_limits=(-2, 2),
)
