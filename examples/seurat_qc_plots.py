"""Existing QC metrics + saved outlier flags; no filtering/detection/file writes."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sctidy.sc_qc_plotting import prepare_qc_plots,plot_qc_scatter,plot_qc_metrics

x=np.arange(24,dtype=float)
metadata=pd.DataFrame({
    'nCount_RNA':x*10+1, 'nFeature_RNA':x+1, 'pct_mt':x/2,
    'batch':['A']*12+['B']*12, 'State':['S1']*12+['S2']*12,
},index=[f'c{i}' for i in range(24)])
qc_table=pd.DataFrame({
    'cell_id':['c8','c9','c10','c11','c20','c21','c22','c23'],
    'is_outlier':[True]*8,
})
# With actual AnnData pass adata.obs and your existing saved flag table.
qc_plot_table=prepare_qc_plots(metadata,qc_table)
qc_scatter=plot_qc_scatter(
    qc_plot_table,x='nCount_RNA',y='nFeature_RNA',point_size=.8,point_alpha=.7,
)
qc_violin=plot_qc_metrics(
    qc_plot_table,qc_columns=['nFeature_RNA','nCount_RNA','pct_mt'],
    batch_column='batch',plot_type='violin',facet_n_columns=2,point_size=.2,random_seed=0,
)
qc_density=plot_qc_metrics(
    qc_plot_table,qc_columns=['nFeature_RNA','nCount_RNA','pct_mt'],
    batch_column='batch',plot_type='density',point_alpha=.7,
)
