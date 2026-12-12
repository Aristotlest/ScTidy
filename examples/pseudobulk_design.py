"""Synthetic counts -> explicit design -> named contrast -> native DE; no files."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.stats.pseudobulk_design import build_pseudobulk_design, run_pseudobulk_design_de

# Independent biological donors, three conditions and an additive batch effect.
rng = np.random.default_rng(20261117)
obs = pd.DataFrame({'sample_id': [f's{i}' for i in range(12)], 'group': 'T',
                    'donor': [f'd{i}' for i in range(12)],
                    'condition': ['A'] * 4 + ['B'] * 4 + ['C'] * 4,
                    'batch': ['x', 'y'] * 6}, index=[f'pb{i}' for i in range(12)])
mu = np.tile(rng.uniform(30, 150, 80), (12, 1))
mu[4:8, :10] *= 2
mu[8:, :10] *= 4
counts = rng.negative_binomial(20, 20 / (20 + mu)).astype(np.int64)
pb = ad.AnnData(sparse.csr_matrix(counts), obs=obs,
                var=pd.DataFrame(index=[f'gene_{i}' for i in range(80)]))
built = build_pseudobulk_design(pb.obs, condition='condition', biological_unit='donor',
    design_mode='independent', categorical_references={'condition': 'A', 'batch': 'x'})
design = built['design_matrix']
mapping = built['column_mapping']
print(mapping.to_string(index=False))

# C - mean(A, B): select exact column IDs through the original-level mapping.
contrast = pd.Series(0., index=design.columns)
for level, weight in [('B', -.5), ('C', 1.)]:
    column = mapping.loc[(mapping.term == 'condition') & (mapping.level == level), 'column'].item()
    contrast.loc[column] = weight
result = run_pseudobulk_design_de(pb, source='X', group='T', condition='condition',
    biological_unit='donor', design_mode='independent', design=design, contrast=contrast)
assert len(result) == pb.n_vars
assert result.loc[:9, 'log2_fold_change'].median() > .5
print(result.head(10).to_string(index=False))

# Repeated measurements: two samples missing, never dropped or imputed by runner.
repeated = pb.copy()
repeated.obs['donor'] = [f'd{i}' for i in range(4)] * 3
repeated = repeated[[0, 1, 2, 3, 4, 5, 6, 8, 9, 11]].copy()
built_repeated = build_pseudobulk_design(repeated.obs, condition='condition',
    biological_unit='donor', design_mode='subject_fixed_effect', subject_reference='d0',
    categorical_references={'condition': 'A'})
design_repeated = built_repeated['design_matrix']
contrast_repeated = pd.Series(0., index=design_repeated.columns)
column_c = built_repeated['column_mapping'].loc[
    (built_repeated['column_mapping'].term == 'condition') &
    (built_repeated['column_mapping'].level == 'C'), 'column'].item()
contrast_repeated.loc[column_c] = 1.
result_repeated = run_pseudobulk_design_de(repeated, source='X', group='T',
    condition='condition', biological_unit='donor', design_mode='subject_fixed_effect',
    design=design_repeated, contrast=contrast_repeated)
assert len(result_repeated) == repeated.n_vars
assert len(result_repeated.attrs['sample_ids']) == 10
print('Incomplete repeated fixed-effect model:', result_repeated.shape,
      'residual_df=', result_repeated.attrs['residual_df'])
print('Fixed subject effects do not model arbitrary within-subject covariance.')
