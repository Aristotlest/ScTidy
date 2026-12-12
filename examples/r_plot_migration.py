"""Linear, synthetic examples. Run from the scTidy source root; no file writes."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sctidy.regulon.specificity import summarize_pyscenic_auc
from sctidy.regulon.plotting import plot_pyscenic_sample_diagnostics
from sctidy.trajectory.monocle2_plotting import plot_monocle2_gene_trends
from sctidy.stats.gsea_plotting import prepare_preranked_gsea_curve, plot_preranked_gsea_gene

# Samples, not cells, are the points. Zero is observed; NA is not replaced by zero.
auc = pd.DataFrame({'TF(+)': [0., np.nan, 0.6, 0.8]}, index=['c1','c2','c3','c4'])
metadata = pd.DataFrame({'celltype':['CAF']*4, 'sample_id':['p1','p1','p2','p2']}, index=auc.index)
sample_means = summarize_pyscenic_auc(auc, metadata, level='sample')
sample_plot = plot_pyscenic_sample_diagnostics(sample_means)
sample_plot.draw()

# Supply exported expression and trajectory metadata; never infer pseudotime here.
cells = [f'c{i}' for i in range(40)]
cell_metadata = pd.DataFrame({'cell_id': cells, 'Pseudotime': np.arange(40.), 'State': ['1']*20 + ['2']*20})
expression = pd.DataFrame([np.sin(np.arange(40.) / 10) + 1], index=['ENSG_example'], columns=cells)
feature_metadata = pd.DataFrame({'gene_short_name':['GENE']}, index=expression.index)
# Returns the plotnine ggplot itself (R returns the ggplot); plot data in trend_plot.data.
trend_plot = plot_monocle2_gene_trends(expression, cell_metadata, feature_metadata,
                                       gene_ids=['GENE'], state_values=['1','2'], trend_mode='by_state',
                                       smooth_method='gam')
trend_plot.draw()

# Use the original ranking namespace. Marker d is intentionally outside the set.
ranking = pd.Series([3., 2., 1., -1., -2.], index=list('abcde'))
curve = prepare_preranked_gsea_curve(ranking, gene_sets={'pathway':['a','b']}, gene_set_id='pathway', weight=1)
# Three stacked gseaplot2 panels (plotnine Stack); marker table in gsea_plot.gene_marker.
# For SYMBOL markers pass gene_symbol=... and optionally symbol_map={'SYMBOL': ['ENTREZID', ...]}.
gsea_plot = plot_preranked_gsea_gene(curve, gene_set_id='pathway', gene_id='d', gene_label='GENE_D')
gsea_plot.draw()
