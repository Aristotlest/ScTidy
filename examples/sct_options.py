"""Small synthetic fit with actual SCT scientific option overrides."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anndata as ad
import numpy as np
from scipy import sparse
from sctidy.spatial.sct import sctransform_v2

rng = np.random.default_rng(812)
mu = np.exp(np.linspace(-.6, .6, 16))[:, None]*np.geomspace(1, 35, 20)
a = ad.AnnData(sparse.csr_matrix(rng.negative_binomial(2, 2/(2+mu))))
result = sctransform_v2(a, source='X', library_column=None, covariates=[], random_seed=812,
    n_cells=None, n_genes=None, theta_regularization='log_theta', bw_adjust=2,
    min_variance='model_mean', res_clip_range=(-.4, .7), scale_factor=300)
assert 'sct_residuals' not in a.layers
assert np.isfinite(result.layers['sct_residuals']).all()
print(result.shape, result.uns['sct_v2']['theta_regularization'])
