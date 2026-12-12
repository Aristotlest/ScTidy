"""Synthetic examples: saved continuous AUC and precomputed branch results.
No regulon estimation or differential testing, no automatic file output.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sctidy.regulon.group_plotting import prepare_pyscenic_auc_by_group, plot_pyscenic_auc_by_group
from sctidy.trajectory.monocle2_volcano_plotting import (
    prepare_monocle2_branch_volcano,
    plot_monocle2_branch_volcano,
)

auc = pd.DataFrame({'TF_A(+)':[0.,.1,.4,.6], 'TF_B(+)':[.3,.2,.1,0.]},index=['c1','c2','c3','c4'])
metadata = pd.DataFrame({'celltype':['T','T','B','B'],'State':['1','1','2','2']},index=auc.index)
auc_group_result = prepare_pyscenic_auc_by_group(
    auc, metadata, 'celltype', ['TF_A(+)','TF_B(+)'],
    thresholds={'TF_A(+)':.25}, group_order=['T','B'],
)
# Thresholds are optional, supplied saved values; never estimated here.
auc_group_plots = plot_pyscenic_auc_by_group(auc_group_result)

# Positive log2_fc means group1/group2. Flags and q-values are existing results.
differential_result = pd.DataFrame({
    'gene':['GENE_A','GENE_B','GENE_C','GENE_D'],
    'log2_fc':[2.,-2.,0.,.2], 'fdr':[.001,.02,0.,np.nan],
    'color_group':['Branch1 (sig)','Branch2 (sig)','Not significant','Not significant'],
    'significant':[True,True,False,False],
})
volcano_table = prepare_monocle2_branch_volcano(
    differential_result, 'Branch1', 'Branch2', highlighted_genes=[['GENE_B','purple']],
    fold_change_cutoff=1.5, adjusted_p_value_cutoff=.01,
)
# Genuine adjustText repulsion; not pixel-identical to R ggrepel.
volcano_plot = plot_monocle2_branch_volcano(volcano_table)
