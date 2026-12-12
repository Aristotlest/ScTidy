"""Synthetic native vst v2 example: no saving, R, PCA or UMAP.

Run the source checkout directly from any working directory. When distributed
as an installed example the ordinary installed spatial_sct import is used.
"""
from pathlib import Path
import sys

# Make the source checkout's sctidy package importable when it is not installed.
checkout = Path(__file__).resolve().parents[1]
if (checkout/'sctidy'/'spatial'/'sct.py').is_file():
    sys.path.insert(0, str(checkout))

import anndata as ad
import numpy as np
from scipy import sparse
from sctidy.spatial.sct import sctransform_v2


def main():
    rng = np.random.default_rng(812)
    mu = np.exp(np.linspace(-.6, .6, 16))[:, None]*np.geomspace(1, 35, 20)
    a = ad.AnnData(sparse.csr_matrix(rng.negative_binomial(2, 2/(2+mu))))
    a.layers['counts'] = a.X.copy()
    a.obsm['spatial'] = rng.normal(size=(16, 2))
    result = sctransform_v2(
        a, source='layer:counts', library_column=None, covariates=[], random_seed=812,
        sctransform_version='0.4.3', n_cells=None, n_genes=None)
    assert result is not a and 'sct_residuals' not in a.layers
    assert np.isfinite(result.layers['sct_residuals']).all()
    assert result.uns['sct_v2']['vst_flavor'] == 'v2'
    print('native vst v2 0.4.3:', result.shape, 'all-cell/all-gene subset')
    return result


if __name__ == '__main__':
    main()
