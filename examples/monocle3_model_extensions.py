"""Linear synthetic example: fit -> tables -> nested test -> new-cell prediction.
No R calls, no file writes, no mutations of the input object.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy import sparse
from anndata import AnnData
from sctidy.trajectory.monocle3_models import (
    fit_monocle3_models,
    get_monocle3_coefficient_table,
    evaluate_monocle3_fits,
    compare_monocle3_models,
    predict_monocle3_models,
)

rng = np.random.default_rng(17)
n = 1200
x = rng.uniform(-1, 1, n)
sf = np.exp(rng.normal(0, .3, n))
mu = sf*np.exp(1+.6*x)
y = rng.negative_binomial(2, 2/(2+mu))
y[rng.uniform(size=n) < .3] = 0
obs = pd.DataFrame({'x':x, 'monocle3_size_factor':sf}, index=[f'cell{i}' for i in range(n)])
a = AnnData(sparse.csr_matrix(y[:, None]), obs=obs, var=pd.DataFrame(index=['gene']))
a.layers['counts'] = a.X.copy()
# nb_size=None estimates NB2 dispersion. Explicit nb_size retains fixed-size GLM.
nb = fit_monocle3_models(a, '~ x', source='layer:counts', expression_family='negbinomial')
full = fit_monocle3_models(a, '~ x', source='layer:counts', expression_family='zinegbinomial')
reduced = fit_monocle3_models(a, '~ 1', source='layer:counts', expression_family='zinegbinomial')
coefficients = get_monocle3_coefficient_table(full)  # component separates inflation/count/alpha
fit_metrics = evaluate_monocle3_fits(full)
nested_test = compare_monocle3_models(full, reduced)  # same inflation design, not ZIP-vs-Poisson
new = pd.DataFrame({'x':[-.5,.5]}, index=['new1','new2'])
# Explicit total count offset, including any new-cell log size factor.
predicted_mean = predict_monocle3_models(full, new, offset=pd.Series(np.log([.8,1.3]),index=new.index))
zero_probability = predict_monocle3_models(full, response_type='zero')
print(coefficients)
print(fit_metrics)
print(nested_test)
print(predicted_mean)
