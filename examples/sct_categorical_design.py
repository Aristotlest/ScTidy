"""Synthetic categorical SCT with explicit reference and native fixed theta."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sctidy.spatial_sct import sctransform_nb_theta_given

rng = np.random.default_rng(421)
a = ad.AnnData(sparse.csr_matrix(rng.negative_binomial(2, .3, (24, 5)) + 1))
a.obs_names = [f'cell{i}' for i in range(a.n_obs)]
a.var_names = [f'gene{i}' for i in range(a.n_vars)]
a.obs['condition'] = pd.Categorical(['control', 'treated'] * 12,
                                     categories=['control', 'treated'])
# Per-cell correction preserves categorical identity; median factors are undefined.
result = sctransform_nb_theta_given(
    a, source='X', library_column=None, predictors=['condition'], covariates=[],
    random_seed=3, theta_given=pd.Series(4., index=a.var_names), do_regularize=False,
    exclude_poisson=False, as_is=True)
assert result is not a and 'sct_corrected' not in a.layers
assert result.uns['sct_nb_theta_given']['coefficient_names'] == [
    'intercept', 'log10_depth', 'conditiontreated']
print(result.uns['sct_nb_theta_given']['categorical_design'])
