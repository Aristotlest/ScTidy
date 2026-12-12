"""Small synthetic public batch example; no R, saving, or input mutation."""
from pathlib import Path
import sys

# This source-checkout example resolves imports independently of cwd/PYTHONPATH.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import sparse
from anndata import AnnData
from sctidy.spatial.sct import sctransform_nb_theta_given

rng = np.random.default_rng(1783)
n, p = 48, 72
means = np.exp(rng.uniform(.5, 4, p))
counts = rng.negative_binomial(3, 3/(3+means*rng.lognormal(0, .3, (n, p))))+1
obs = pd.DataFrame({'z': rng.normal(size=n), 'w': rng.normal(size=n)},
                   index=[f'cell_{j}' for j in range(n)])
obs['batch'] = pd.Categorical(np.resize(['B', 'A'], n), categories=['B', 'A'])
adata = AnnData(sparse.csr_matrix(counts), obs=obs)
adata.var_names = [f'gene_{j}' for j in range(p)]
adata.layers['counts'] = adata.X.copy()
result = sctransform_nb_theta_given(
    adata, source='layer:counts', library_column=None, batch_column='batch',
    predictors=['z'], nonreg_predictors=['w'], covariates=[], random_seed=19,
    theta_given=pd.Series(np.linspace(2, 8, p), index=adata.var_names),
    min_cells=1, n_cells=36, n_genes=56, exclude_poisson=False)
assert result is not adata and 'sct_residuals' not in adata.layers
assert (result.X != adata.X).nnz == 0
assert np.isfinite(result.layers['sct_residuals']).all()
print('Synthetic batch SCT:', result.shape, 'single AnnData; no files saved')
