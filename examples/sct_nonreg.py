"""Synthetic full-cell fixed-theta nonreg NB after sampled SCT fitting."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anndata as ad
import numpy as np
from scipy import sparse
from sctidy.spatial_sct import sctransform_v2

rng = np.random.default_rng(812)
mu = np.exp(np.linspace(-.6, .6, 16))[:, None]*np.geomspace(1, 35, 20)
a = ad.AnnData(sparse.csr_matrix(rng.negative_binomial(2, 2/(2+mu))))
a.obs['condition_score'] = np.sin(np.arange(16)*1.7)
a.obs['nuisance_score'] = np.cos(np.arange(16)*.9)
result = sctransform_v2(a, source='X', library_column=None, covariates=[], random_seed=812,
    nonreg_predictors=['condition_score', 'nuisance_score'], n_cells=14, n_genes=15)
metadata = result.uns['sct_v2']
print(result.shape, metadata['nonreg_coefficient_names'],
      metadata['diagnostics']['pooled']['nonreg']['n_cells'])
