"""Synthetic fixed-control example; no files saved."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sctidy.spatial.sct import sctransform_glmgampoi, sctransform_nb_theta_given

rng = np.random.default_rng(421)
a = ad.AnnData(sparse.csr_matrix(rng.negative_binomial(2, .3, (12, 3))+1))
a.var_names = ['gene_a', 'gene_b', 'gene_c']
# No SCT regularization: either flag fixes BOTH raw coefficients in this branch.
fixed = sctransform_glmgampoi(a, source='X', library_column=None, predictors=[],
    covariates=[], random_seed=3, do_regularize=False, fix_intercept=True,
    use_geometric_mean_offset=True)
# A distinct source method: exact gene keys, no alpha trend or QL conversion.
theta = pd.Series([2., np.inf, 5.], index=a.var_names)
given = sctransform_nb_theta_given(a, source='X', library_column=None, predictors=[],
    covariates=[], random_seed=3, theta_given=theta.iloc[::-1],
    do_regularize=False, exclude_poisson=False)
np.testing.assert_array_equal(given.uns['sct_nb_theta_given']['models']['pooled'][:, 0], theta)
assert fixed is not a and given is not a
assert 'sct_residuals' not in a.layers
print('fixed controls: one AnnData per call; supplied raw theta invariant; no saving')
