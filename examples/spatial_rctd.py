"""Synthetic native RCTD example; no save, R or real research data."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import sparse
from anndata import AnnData
from sctidy.spatial_deconvolution import run_rctd

rng = np.random.default_rng(81)
profiles = np.ones((30, 2))
profiles[:15, 0] = 8
profiles[15:, 1] = 8
profiles /= profiles.sum(axis=0)
ref_counts = np.array([rng.multinomial(1500, profiles[:, i//25]) for i in range(50)])
reference = AnnData(sparse.csr_matrix(ref_counts),
                    obs=pd.DataFrame({'cell_type': ['A']*25 + ['B']*25},
                                     index=[f'cell{i}' for i in range(50)]),
                    var=pd.DataFrame(index=[f'gene{i}' for i in range(30)]))
mixtures = np.array([[.9,.1], [.7,.3], [.5,.5], [.3,.7], [.1,.9], [.8,.2]])
expected = (mixtures @ profiles.T)*np.linspace(.7, 1.3, 30)
expected /= expected.sum(axis=1)[:, None]
spatial = AnnData(sparse.csr_matrix([rng.multinomial(1200, p) for p in expected]),
                  obs=pd.DataFrame({'library': ['section1']*6},
                                   index=[f'spot{i}' for i in range(6)]),
                  var=reference.var.copy())
spatial.obsm['spatial'] = np.arange(12).reshape(6, 2)
result = run_rctd(reference, spatial, cell_type_column='cell_type',
                  reference_source='X', spatial_source='X',
                  coordinate_key='spatial', library_column='library',
                  library='section1', units='um', mode='full')
print(result['weights'])
print('sigma:', result['fit']['sigma'])
