"""Synthetic offline annotation -> QC -> exploratory markers -> display labels.

Run from the project root: python -B examples/feature_labels_linear.py
No data downloads, file output, source-ID rewriting, or automatic annotation.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy import sparse
import matplotlib.pyplot as plt
from sctidy.object_io import create_sc_object
from sctidy.sc_features import annotate_sc_features
from sctidy.sc_qc import calculate_qc
from sctidy.sc_markers import find_all_markers
from sctidy.sc_dotplot import plot_seurat_dotplot, prepare_seurat_dotplot

ids = ['ENSG00000141510', 'ENSG00000146648', 'UNMAPPED_ID']
counts = sparse.csr_matrix(np.tile([[30, 0, 1], [0, 30, 1]], (12, 1)))
obs = pd.DataFrame({'cluster': ['A', 'B'] * 12}, index=[f'cell-{i}' for i in range(24)])
obj = create_sc_object(counts, obs=obs, obs_ids=list(obs.index), feature_ids=ids)
annotated = annotate_sc_features(obj, species='human', from_type='ENSEMBL')
assert annotated.features.gene_symbol.iloc[:2].tolist() == ['TP53', 'EGFR']
assert annotated.features.gene_label.iloc[2] == 'UNMAPPED_ID'
qc = calculate_qc(annotated, source='X')
# The test input is synthetic; natural-log1p scale is explicitly constructed.
qc.adata.layers['log1p'] = qc.adata.X.astype(float).copy()
qc.adata.layers['log1p'].data = np.log1p(qc.adata.layers['log1p'].data)
markers = find_all_markers(qc, source='layer:log1p', groupby='cluster', method='scanpy',
                           gene_symbol_column='gene_symbol', exclude_qc_genes=False)
assert set(markers.gene_id) == set(ids[:2])
table = prepare_seurat_dotplot(qc, source='layer:log1p', cell_type_column='cluster',
                               features=ids, sort_by_percent=False, feature_label='gene_label')
plot = plot_seurat_dotplot(table)
fig = plot.draw()
fig.canvas.draw()
assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == ['TP53', 'EGFR', 'UNMAPPED_ID']
assert (qc.adata.X != counts).nnz == 0
assert list(qc.adata.var_names) == ids
pd.testing.assert_frame_equal(qc.adata.obs[obs.columns], obs)
assert 'gene_label' not in obj.features
plt.close('all')
print('Synthetic offline annotation/QC/marker/render: OK (24 cells, 3 original IDs)')
