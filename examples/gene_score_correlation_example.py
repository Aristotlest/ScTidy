"""Synthetic runnable example; no real data and no automatic file output."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anndata as ad
import numpy as np
import pandas as pd

from sctidy.stats.gene_score_correlation import calculate_gene_score_correlation, correlate_gene_scores
from sctidy.stats.gene_score_correlation_plotting import plot_gene_score_correlation


# Replace this synthetic input with your already annotated AnnData.
rng = np.random.default_rng(42)
adata = ad.AnnData(
    X=rng.poisson(3, size=(96, 12)).astype(float),
    obs=pd.DataFrame({
        'celltype': ['Group_A', 'Group_B'] * 48,
        'sample_id': np.repeat([f's{i}' for i in range(8)], 12),
    }, index=[f'cell_{i}' for i in range(96)]),
    var=pd.DataFrame(index=[f'g{i}' for i in range(12)]),
)
adata.layers['counts'] = adata.X.copy()

# Compute first. Input metadata, matrices and existing annotations are unchanged.
result = calculate_gene_score_correlation(
    adata,
    gene_vec1=['g0', 'g1', 'g2'],
    gene_vec2=['g5', 'g6', 'g7'],
    score_names=['Program_A', 'Program_B'],
    source='layer:counts',
    groupby='celltype',
    sample_column='sample_id',
    correlation_method='spearman',
)
cell_correlation = result['correlation']
sample_correlation = result['sample_correlation']

# Then plot. Statistics are read from result; scores are not computed again.
cell_plot = plot_gene_score_correlation(result, plot_n_columns=2)
sample_plot = plot_gene_score_correlation(result, sample_level=True, plot_n_columns=2)

# Existing score tables can use the same statistical core without rescoring.
pearson_result = correlate_gene_scores(
    result['cell_scores'], score_names=['Program_A', 'Program_B'],
    groupby='celltype', sample_column='sample_id', correlation_method='pearson',
)
pearson_sample_plot = plot_gene_score_correlation(pearson_result, sample_level=True, plot_n_columns=2)

if __name__ == '__main__':
    print('Synthetic cell-level correlations (nominal p, not patient replication):')
    print(cell_correlation.to_string(index=False))
    print('\nSynthetic correlations across equally weighted sample means:')
    print(sample_correlation.to_string(index=False))
    cell_plot.draw()
    sample_plot.draw()
    pearson_sample_plot.draw()
