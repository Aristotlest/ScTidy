"""Synthetic explicit designs: batch/age, paired patients and an interaction.

Run this source-checkout example from any working directory. No files are saved
and no sample names are used to infer independence or pairing.
"""
from pathlib import Path
import sys

# Resolve this checkout explicitly; do not rely on cwd or PYTHONPATH/install state.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from sctidy.stats.bulk_limma import run_bulk_limma_design


def main():
    rng = np.random.default_rng(802)
    samples = [f's{i}' for i in range(24)]
    metadata = pd.DataFrame({
        'treated': np.tile([0., 1.], 12),
        'batch_2': np.repeat([0., 1.], 12),
        'age': rng.normal(50, 8, 24),
        'patient': np.repeat([f'p{i}' for i in range(12)], 2),
    }, index=samples)
    # Already log-scaled continuous expression; signed values are legitimate.
    expression = pd.DataFrame(rng.normal(3, 1, (100, 24)),
                              index=[f'g{i}' for i in range(100)], columns=samples)
    expression.iloc[:20] += metadata['treated'].to_numpy()*1.5

    batch_design = pd.DataFrame({
        '(Intercept)': 1., 'treated - control': metadata['treated'],
        'batch.2': metadata['batch_2'],
        'age (centered)': metadata['age']-metadata['age'].mean(),
    }, index=samples)
    batch_contrasts = pd.DataFrame({
        'adjusted treatment': [0., 1., 0., 0.],
        'reverse': [0., -1., 0., 0.],
        'treatment plus ten years': [0., 1., 0., 10.],
    }, index=batch_design.columns)
    batch = run_bulk_limma_design(expression, batch_design, batch_contrasts)

    # One indicator per patient, no intercept, plus the within-patient condition.
    # Patient is explicit metadata, not extracted from expression column names.
    paired_design = pd.get_dummies(metadata['patient'], dtype=float)
    paired_design['treated'] = metadata['treated']
    paired_contrasts = pd.DataFrame(0., index=paired_design.columns,
                                    columns=['within patient treated-control'])
    paired_contrasts.loc['treated'] = 1.
    paired = run_bulk_limma_design(expression, paired_design, paired_contrasts)

    # Explicit product column estimates an actual difference of differences.
    interaction_design = pd.DataFrame({
        '(Intercept)': 1., 'condition': metadata['treated'],
        'context': metadata['batch_2'],
        'condition:context': metadata['treated']*metadata['batch_2'],
    }, index=samples)
    interaction_contrasts = pd.DataFrame({
        'interaction': [0., 0., 0., 1.],
        'condition in context 0': [0., 1., 0., 0.],
        'condition in context 1': [0., 1., 0., 1.],
    }, index=interaction_design.columns)
    interaction = run_bulk_limma_design(expression, interaction_design, interaction_contrasts)
    for name, result in [('batch', batch), ('paired', paired), ('interaction', interaction)]:
        print(name, 'rank=', result['provenance']['rank'],
              'residual df=', result['df_residual'].iloc[0],
              'comparisons=', list(result['df']))
    # Plot rendering is explicit, never automatic or saved.
    import matplotlib.pyplot as plt
    figure = interaction['plot']['interaction'].draw()
    assert len(figure.axes[0].collections) > 0
    plt.close(figure)
    return {'batch': batch, 'paired': paired, 'interaction': interaction}


if __name__ == '__main__':
    results = main()
