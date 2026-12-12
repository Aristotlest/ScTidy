"""Runnable synthetic sample-level differential abundance example."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad
import numpy as np
import pandas as pd

from sctidy.stats.sample_differential_abundance import run_sample_differential_abundance

samples = pd.DataFrame({
    'sample_id': [f's{i}' for i in range(8)],
    'condition': ['control'] * 4 + ['treated'] * 4,
    'donor': [f'd{i}' for i in range(8)],
})
# Donor variation permits an actual uncertainty estimate, not a deterministic fit.
t_counts = [5, 8, 6, 9, 18, 21, 19, 23]
obs = pd.DataFrame({'sample': np.repeat(samples.sample_id, 30),
                    'cell_type': np.concatenate([
                        np.array(['T'] * n + ['B'] * (30 - n)) for n in t_counts])})
obs.index = [f'c{i}' for i in range(len(obs))]
adata = ad.AnnData(np.zeros((len(obs), 1)), obs=obs)
result = run_sample_differential_abundance(
    adata, sample_column='sample', groupby='cell_type', samples=samples,
    condition='condition', biological_unit='donor', reference='control',
    contrast='treated')
print(result.to_string(index=False))
