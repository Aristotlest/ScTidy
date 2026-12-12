"""Synthetic no-SCT-regularization example; no IO or scientific dataset."""
from pathlib import Path
import sys

# Resolve the source checkout explicitly, as in the adjacent SCT examples.
checkout = Path(__file__).resolve().parents[1]
if (checkout/'sctidy'/'spatial'/'sct.py').is_file():
    sys.path.insert(0, str(checkout))

import anndata as ad
import numpy as np
from scipy import sparse
from sctidy.spatial.sct import sctransform_glmgampoi_offset


def main():
    rng = np.random.default_rng(24)
    counts = np.column_stack([rng.negative_binomial(2, .25, 18)+1,
                              np.full(18, 3), np.zeros(18)])
    data = ad.AnnData(sparse.csr_matrix(counts))
    result = sctransform_glmgampoi_offset(data, source='X', library_column=None,
        covariates=[], random_seed=24, do_regularize=False, exclude_poisson=False,
        n_genes=1, min_variance='model_mean', scale_factor=100)
    controls = result.uns['sct_glmgampoi_offset']['effective_controls']
    assert controls['n_genes'] == 'all' and not controls['do_regularize']
    assert np.isfinite(result.layers['sct_residuals'][:, :2]).all()
    np.testing.assert_array_equal(data.X.toarray(), counts)
    return result


if __name__ == '__main__':
    main()
