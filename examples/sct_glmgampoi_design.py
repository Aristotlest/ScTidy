"""Actual public SCT synthetic examples from a supported source checkout."""
from pathlib import Path
import sys

# Source checkout import, not a claim that this project is installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sctidy.spatial.sct import sctransform_glmgampoi

rng = np.random.default_rng(6042)
n, g = 28, 20
z = np.linspace(-1, 1, n)
group = np.tile([0., 1., 1., 0.], n//4)
mu = np.exp(np.linspace(1, 3, g)[None, :] + z[:, None]*.6 + group[:, None]*.2)
y = rng.negative_binomial(2, 2/(2+mu))
adata = ad.AnnData(sparse.csr_matrix(y), obs=pd.DataFrame(
    {'numeric_condition': z, 'group': group}, index=[f'cell{i}' for i in range(n)]))
adata.var_names = [f'gene{i}' for i in range(g)]
adata.layers['counts'] = adata.X.copy()
for predictors in [[], ['numeric_condition', 'group']]:
    result = sctransform_glmgampoi(
        adata, source='layer:counts', library_column=None,
        predictors=predictors, covariates=[], random_seed=6042,
    )
    metadata = result.uns['sct_glmgampoi']
    print('NB coefficient schema:', metadata['coefficient_names'])
    print('Residual shape:', result.layers['sct_residuals'].shape)
    print('Corrected UMI total:', float(result.layers['sct_corrected'].sum()))
    np.testing.assert_array_equal(result.layers['counts'].toarray(), y)
    assert np.isfinite(result.layers['sct_residuals']).all()
