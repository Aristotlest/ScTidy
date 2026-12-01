"""Linear, synthetic-only multinomial emptyDrops-based example.

Run from the repository: python examples/droplet_cell_calling.py
No input mutation, filtering, saving, or ambient correction is automatic.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.sc_cell_calling import call_droplet_cells, select_droplet_cells

rng = np.random.default_rng(2026)
n_genes = 80
ambient_profile = rng.dirichlet(np.ones(n_genes))
low_counts = np.array([rng.multinomial(int(n), ambient_profile)
                       for n in rng.integers(1, 6, size=40)])
# Ensure an identifiable Good-Turing frequency spectrum and singleton mass.
low_counts[:, 0] = 0
low_counts[0, 0] = 1
cell_profile = np.zeros(n_genes)
cell_profile[:3] = [0.7, 0.2, 0.1]
cell_counts = rng.multinomial(100, cell_profile, size=8)
counts = sparse.csr_matrix(np.vstack([low_counts, cell_counts]))
obs = pd.DataFrame({'capture': 'synthetic_capture'},
                   index=[f'droplet_{i:03d}' for i in range(counts.shape[0])])
var = pd.DataFrame(index=[f'gene_{i:03d}' for i in range(n_genes)])
droplets = ad.AnnData(counts, obs=obs, var=var)

result = call_droplet_cells(droplets, raw_droplets=True, source='X',
                         library_column='capture', lower=6, retain=np.inf,
                         null_model='multinomial', n_iter=9999, random_seed=42,
                         batch_size=128)
print(result['support'].to_string(index=False))
print(result['statistics'].tail(10).to_string())
# This threshold is illustrative, not tuned to a study or a universal setting.
selected = select_droplet_cells(result, fdr_cutoff=0.01)
print(f'Selected {selected.sum()} of {len(selected)} synthetic droplets')
print(f'Original object still has {droplets.n_obs} droplets')
# Optional explicit subset, only when wanted:
# cells = droplets[selected.to_numpy()].copy()
