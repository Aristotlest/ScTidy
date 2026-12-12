"""Synthetic native counts -> automatic NB genes -> DDRTree -> plotnine, no saves.

Also shows the one-call AnnData route: run_monocle2_trajectory (trajectory input + Monocle 2)
followed by a plot made directly from its result.

Run from the project root with the production interpreter and threads set to 1:
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 python -B \
examples/monocle2_trajectory_example.py
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy import sparse

import anndata as ad

from sctidy.trajectory.monocle2_trajectory import run_monocle2_trajectory, fit_monocle2_trajectory
from sctidy.trajectory.monocle_trajectory_plotting import prepare_monocle_trajectory, plot_monocle_trajectory


def main():
    rng = np.random.default_rng(173)
    genes = pd.Index([f'gene_{i}' for i in range(160)])
    cells = pd.Index([f'cell_{i}' for i in range(36)])
    means = np.geomspace(.3, 60, len(genes))[:, None]
    size = 1/(.12+1.5/means)
    mu = means*np.linspace(.6, 1.8, len(cells))
    counts = sparse.csr_matrix(rng.negative_binomial(size, size/(size+mu)))
    metadata = pd.DataFrame({'celltype': ['early']*18+['late']*18,
                             'State': [0]*36, 'optional': [np.nan]*36}, index=cells)
    result = fit_monocle2_trajectory(
        counts, metadata.iloc[::-1], gene_ids=genes, cell_ids=cells,
        ordering_genes=None, cell_type_column='celltype', min_expression=.1, min_cells=2,
        adjusted_p_value_cutoff=0.05, max_variable_genes_for_de_test=100,
        n_principal_points=7, max_iter=10, root_cell='cell_0', random_seed=42)
    print('backend:', result['diagnostics']['backend'])
    print('cells/nodes/edges:', len(result['cells']), len(result['nodes']), len(result['edges']))
    print('ordering genes:', len(result['ordering_genes']))
    print('dispersion fit:', result['dispersion_fit'])
    print(result['cells'][['Pseudotime', 'State', 'metadata:State']].head())
    frame = result['cells']
    prepared = prepare_monocle_trajectory(
        frame[['x', 'y']], frame.drop(columns=['x', 'y', 'cell_id']),
        nodes=result['nodes'], edges=result['edges'])
    plot = plot_monocle_trajectory(prepared, color_column='Pseudotime')
    figure = plot.draw()
    print('plotnine consumer:', type(plot).__name__, '; draw:', type(figure).__name__)
    import matplotlib.pyplot as plt
    plt.close(figure)

    # AnnData route: cells x genes counts in a layer, cell metadata in obs.
    adata = ad.AnnData(sparse.csr_matrix(counts.T),
                       obs=metadata.drop(columns=['State', 'optional']), var=pd.DataFrame(index=genes))
    adata.layers['counts'] = adata.X.copy()
    one_call = run_monocle2_trajectory(
        adata, source='layer:counts', cell_type_column='celltype', min_cells_expressed=2,
        min_mean_counts=0.1, min_expression=.1, min_cells=2, max_variable_genes_for_de_test=100,
        n_principal_points=7, max_iter=10, root_cell='cell_0', random_seed=42)
    print('run_monocle2_trajectory input:', one_call['trajectory_input']['n_cells'], 'cells,',
          one_call['trajectory_input']['n_genes'], 'genes after the pre-filter')
    figure = plot_monocle_trajectory(one_call, color_column='State').draw()
    plt.close(figure)
    # Explicit user-side persistence is optional; this example never writes files.
    return result, plot


if __name__ == '__main__':
    main()
