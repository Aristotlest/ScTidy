"""Small synthetic fixed-offset SCT example; no R, saving, PCA or QC."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anndata as ad
import numpy as np
from scipy import sparse
from sctidy.spatial.sct import sctransform_glmgampoi_offset


def main():
    rng = np.random.default_rng(812)
    exposure = np.exp(np.linspace(-.6, .6, 16))
    means = np.geomspace(1, 35, 20)
    mu = exposure[:, None]*means
    counts = rng.negative_binomial(2, 2/(2+mu))
    a = ad.AnnData(sparse.csr_matrix(counts))
    a.layers['counts'] = a.X.copy()
    a.obsm['spatial'] = rng.normal(size=(16, 2))
    result = sctransform_glmgampoi_offset(
        a, source='layer:counts', library_column=None, covariates=[], random_seed=812)
    assert result is not a and 'sct_residuals' not in a.layers
    assert np.isfinite(result.layers['sct_residuals']).all()
    print('fixed-offset SCT:', result.shape, 'corrected UMI:', result.layers['sct_corrected'].nnz)
    return result


if __name__ == '__main__':
    main()
