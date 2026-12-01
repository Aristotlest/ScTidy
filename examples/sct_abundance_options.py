"""Synthetic abundance choices; no runtime R or automatic saving."""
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
options = dict(source='X', library_column=None, covariates=[], random_seed=812,
               n_cells=14, n_genes=15)
geo = sctransform_v2(a, **options, gmean_eps=.2)
arithmetic = sctransform_v2(a, **options, use_geometric_mean=False)
g = geo.uns['sct_v2']['diagnostics']['pooled']['sampling']
b = arithmetic.uns['sct_v2']['diagnostics']['pooled']['sampling']
np.testing.assert_allclose(g['gene_abundance'], .2*np.expm1(np.log1p(a.X.toarray()/.2).mean(0)))
np.testing.assert_allclose(b['gene_abundance'], a.X.toarray().mean(0))
assert not np.allclose(g['density_probabilities'], b['density_probabilities'])
np.testing.assert_array_equal(a.X.toarray(), geo.X.toarray())
assert not a.layers
print('full-library abundance changes actual density sampling; counts unchanged; no R runtime')
