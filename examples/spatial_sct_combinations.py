"""Run a bounded batch/factor/nonreg composition, without R or auto-saving.

This file bootstraps the adjacent source checkout; running from /tmp is not an
installed-package claim. Only synthetic data are used.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse
from sctidy.spatial.sct import sctransform_nb_theta_given


def main():
    rng = np.random.default_rng(1783)
    n, p = 48, 32
    means = np.exp(rng.uniform(.5, 4, p))
    counts = rng.negative_binomial(3, 3/(3+means*rng.lognormal(0, .3, (n, p))))+1
    obs = pd.DataFrame({'z': rng.normal(size=n), 'w': rng.normal(size=n)},
                       index=[f'cell_{j*7}' for j in range(n)])
    obs['batch'] = pd.Categorical(np.resize(['B', 'A'], n), categories=['B', 'A'])
    obs['group'] = pd.Categorical(np.resize(['Y', 'Y', 'X', 'X'], n),
                                  categories=['Y', 'X'], ordered=True)
    obs['nuisance'] = pd.Categorical(np.resize(['N']*4+['M']*4, n), categories=['N', 'M'])
    data = AnnData(sparse.csr_matrix(counts), obs=obs)
    data.var_names = [f'g{j*11}' for j in range(p)]
    data.layers['counts'] = data.X.copy()
    data.raw = data.copy()
    theta = pd.Series(np.linspace(2, 8, p), index=data.var_names)
    theta.iloc[0] = np.inf
    result = sctransform_nb_theta_given(
        data, source='layer:counts', library_column=None, predictors=['group', 'z'],
        nonreg_predictors=['nuisance'], batch_column='batch', covariates=[], random_seed=19,
        theta_given=theta, min_cells=1, n_cells=None, n_genes=None,
        exclude_poisson=False, as_is=True,
    )
    assert result is not data and 'sct_corrected' not in data.layers
    np.testing.assert_array_equal(data.layers['counts'].toarray(), counts)
    np.testing.assert_array_equal(result.raw.X.toarray(), counts)
    assert np.isfinite(result.layers['sct_residuals']).all()
    print('Synthetic batch + categorical/numeric latent + factor nonreg: passed')
    print('One independent AnnData:', result.shape, '; no files saved; source bootstrap, not installation')
    return result


if __name__ == '__main__':
    main()
