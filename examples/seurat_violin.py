"""Linear synthetic cell-level violin example; no automatic output files."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from anndata import AnnData
from sctidy.expression_violin import (
    prepare_seurat_violin, compare_seurat_violin_groups, plot_seurat_violin,
)

adata = AnnData(
    np.column_stack([np.arange(12,dtype=float),np.arange(12,dtype=float)[::-1]]),
    obs=pd.DataFrame({'celltype':['A']*4+['B']*4+['C']*4,
                      'State':['S1']*6+['S2']*6}, index=[f'c{i}' for i in range(12)]),
    var=pd.DataFrame(index=['GENE_A','GENE_B']),
)
# Uses values in the explicit source as-is. In practice provide normalized data.
violin_table = prepare_seurat_violin(
    adata, source='X', features=['GENE_A','GENE_B'], groupby='celltype',
)
# Optional cell-level tests: descriptive only, not patient-level replication.
# Omit this call and omit stats= below when no comparison is wanted.
violin_stats = compare_seurat_violin_groups(
    violin_table, comparisons=[['A','B'],['A','C']],
)
violin_plot = plot_seurat_violin(
    violin_table, stats=violin_stats, point_size=.2,
    plot_n_columns=2, p_value_label_offset=.03, random_seed=0,
)
