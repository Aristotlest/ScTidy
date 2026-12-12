"""Tiny native free-depth/multicovariate example; synthetic data, no saving."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sctidy._kernels.sct_glmgampoi_model import fit_glmgampoi

rng = np.random.default_rng(81)
n = 24
log_depth = np.linspace(7, 9, n)
# Centering is explicit, and the slope remains FREE (not a depth offset).
x = pd.DataFrame({'intercept': np.ones(n), 'log_depth': log_depth-8,
                  'treatment': np.tile([0., 1.], n//2)},
                 index=[f'cell{i}' for i in range(n)])
mu = np.exp(np.array([[1., .6, -.2], [2., 1.1, .4]]) @ x.to_numpy().T)
y = pd.DataFrame(rng.negative_binomial(2., 2./(2.+mu)),
                 index=['geneA', 'geneB'], columns=x.index)
fit = fit_glmgampoi(y, x, size_factors=False, overdispersion_shrinkage=False)
assert fit['usable'].all()
print(pd.DataFrame(fit['beta'], index=fit['gene_ids'], columns=fit['coefficient_names']))
print('raw NB alpha:', fit['alpha'])
