"""Standalone synthetic automatic estimation followed by explicit correction."""
from pathlib import Path
import sys

# Resolve the source checkout, independent of cwd and PYTHONPATH.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sctidy.qc.ambient_rna import (
    estimate_ambient_profile,
    auto_estimate_ambient_contamination,
    correct_ambient_counts,
)

rng = np.random.default_rng(61)
empty = np.zeros((1000, 6), dtype=int)
empty[:4, :4] = np.eye(4, dtype=int)
empty[:, 4] = 1
empty[:4, 4] = 0
blocks = [empty]
labels = ['empty'] * 1000
barcodes = [f'empty:{i}' for i in range(1000)]
true_rho = .1
for j in range(4):
    ambient = rng.poisson(true_rho*1000*np.array([.001]*4+[.996, 0]), (100, 6))
    ambient[:, j] += 900
    blocks.append(ambient)
    labels += [str(j)] * 100
    barcodes += [f'cluster{j}:{i}' for i in range(100)]
raw = ad.AnnData(sparse.csr_matrix(np.vstack(blocks)),
    obs=pd.DataFrame({'capture': 'capture0', 'cluster': labels}, index=barcodes),
    var=pd.DataFrame(index=['m0', 'm1', 'm2', 'm3', 'background', 'zero']))
cells = raw[raw.obs.cluster != 'empty'].copy()
profile = estimate_ambient_profile(raw, source='X', counts_source=True,
    capture_column='capture', raw_unfiltered=True, called_cells=cells.obs_names,
    soup_range=(0, 2))
estimation = auto_estimate_ambient_contamination(cells, profile=profile,
    source='X', counts_source=True, capture_column='capture', cluster_column='cluster',
    tfidf_min=.4, soup_quantile=0)
print(estimation['estimates'])
assert estimation['estimates'].supported.all()
assert abs(estimation['estimates'].iloc[0].rho-true_rho) < .04
# Estimation has not changed any counts. Correction is a separate explicit call.
correction = correct_ambient_counts(cells, profile=profile,
    contamination=estimation, source='X', counts_source=True,
    capture_column='capture', cluster_column='cluster')
assert correction['corrected_counts'].shape == cells.shape
assert (correction['corrected_counts']-cells.X).max() <= 1e-10
print(correction['capture_diagnostics'])
# No automatic file, layer, registry or metadata writes.
