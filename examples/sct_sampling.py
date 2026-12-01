"""Actual synthetic sampled SCT; use the project interpreter, no file writes."""
from pathlib import Path
import sys

# Source checkout import, not an installation claim.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sctidy.spatial_sct import sctransform_v2

rng = np.random.default_rng(705)
n, g = 32, 28
mu = np.exp(np.linspace(.7, 3.5, g)[None, :] + np.linspace(-1, 1, n)[:, None]*.5)
a = ad.AnnData(sparse.csr_matrix(rng.negative_binomial(2, 2/(2+mu))),
               obs=pd.DataFrame(index=[f'cell{i}' for i in range(n)]),
               var=pd.DataFrame(index=[f'gene{i}' for i in range(g)]))
result = sctransform_v2(a, source='X', library_column=None, covariates=[],
                        random_seed=713, n_cells=23, n_genes=18)
sampling = result.uns['sct_v2']['diagnostics']['pooled']['sampling']
assert sampling['actual_cells'] == 23 and sampling['actual_genes'] == 18
assert result.layers['sct_residuals'].shape == a.shape
assert np.isfinite(result.layers['sct_residuals']).all()
print(sampling['actual_cells'], sampling['actual_genes'], result.shape)
