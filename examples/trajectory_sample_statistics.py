"""Runnable linear synthetic example for patient-aware trajectory statistics."""
from pathlib import Path
import sys

# Resolve local modules and their sibling dependencies independently of cwd/PYTHONPATH.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sctidy.trajectory_sample_statistics import trajectory_sample_statistics

rng = np.random.default_rng(2025)
metadata = pd.DataFrame([
    (f'd{d}', f's{d}', branch, pt, rng.normal())
    for d in range(8) for branch in ('A', 'B') for pt in np.linspace(0, 1, 10)
], columns=['donor', 'sample', 'branch', 'pseudotime', 'batch_score'])
metadata.index = [f'cell{i}' for i in range(len(metadata))]
expression = pd.DataFrame({
    'continuous_score': 1 + 3*metadata.pseudotime + rng.normal(0, .2, len(metadata)),
    'branch_difference': 1 + 3*metadata.pseudotime*(metadata.branch == 'B') + rng.normal(0, .2, len(metadata)),
}, index=metadata.index)

result = trajectory_sample_statistics(
    expression, metadata, source='table', response_scale='continuous_score',
    pseudotime_column='pseudotime', donor_column='donor', sample_column='sample',
    branch_column='branch', branches=['A', 'B'],
    numeric_covariates=['batch_score'], spline_df=3,
)
print(result['statistics'][['feature_id', 'term', 'status', 'f_statistic', 'p_value', 'fdr']])
