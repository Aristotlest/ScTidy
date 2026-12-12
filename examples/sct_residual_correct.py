"""Synthetic native deviance, parameter-only, and signed correction example."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anndata as ad
import numpy as np
from scipy import sparse
from sctidy.spatial.sct import sctransform_v2

rng = np.random.default_rng(812)
mu = np.exp(np.linspace(-.6, .6, 16))[:, None]*np.geomspace(1, 35, 20)
a = ad.AnnData(sparse.csr_matrix(rng.negative_binomial(2, 2/(2+mu)))[:10, :12])
a.obs['nonreg'] = np.sin(np.arange(a.n_obs))
options = dict(source='X', library_column=None, covariates=[], random_seed=812,
               n_cells=None, n_genes=None)
dev = sctransform_v2(a, **options, residual_type='deviance', return_corrected_umi=False)
none = sctransform_v2(a, **options, residual_type='none', return_corrected_umi=False)
signed = sctransform_v2(a, **options, nonreg_predictors=['nonreg'],
    as_is=True, do_round=False, do_pos=False, scale_factor=2.)
eligible = dev.uns['sct_v2']['diagnostics']['pooled']['gene']['parameter_valid']
assert eligible.sum() >= 5 and np.isfinite(dev.layers['sct_residuals'][:, eligible]).all()
assert 'sct_corrected' not in dev.layers and not none.layers
values = signed.layers['sct_corrected'].toarray()
assert np.any(values < 0) and np.any(values != np.rint(values))
np.testing.assert_array_equal(a.X.toarray(), signed.X.toarray())
assert not a.layers
print('deviance finite; none has no output layers; correction fractional/signed; counts unchanged')
