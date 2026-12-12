"""Synthetic preprocessed DDRTree -> ordering -> explicit plotting adapter.

Run from repository root: PYTHONPATH=. python -B examples/monocle2_ordering_example.py
Nothing is automatically saved. No R or real research data are used.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from sctidy.trajectory.ddrtree import ddrtree
from sctidy.trajectory.monocle2_trajectory import order_monocle2_cells
from sctidy.trajectory.monocle_trajectory_plotting import prepare_monocle_trajectory, plot_monocle2_trajectory


def main():
    t = np.linspace(-2, 2, 30)
    preprocessed = np.vstack([t, np.sin(t), t ** 2])
    ids = [f'synthetic_{i:02d}' for i in range(len(t))]
    metadata = pd.DataFrame({'celltype': ['synthetic'] * len(t),
                             'State': [0] * len(t)}, index=ids)
    fitted = ddrtree(preprocessed, n_centers=7, max_iter=20, random_seed=7)
    result = order_monocle2_cells(fitted, metadata.iloc[::-1], cell_ids=ids, root_cell=ids[0])
    rerooted = order_monocle2_cells(fitted, metadata, cell_ids=ids, root_cell=ids[-1])
    prepared = prepare_monocle_trajectory(result['cells'][['x', 'y']],
        result['cells'].drop(columns=['x', 'y', 'cell_id']),
        nodes=result['nodes'][['x', 'y']], edges=result['edges'])
    plot = plot_monocle2_trajectory(prepared, 'Pseudotime')
    print(result['cells'][['cell_id', 'Pseudotime', 'State', 'branch', 'metadata:State']].head())
    print('fit converged:', fitted['converged'], 'iterations:', fitted['n_iter'])
    print('root:', result['trajectory_graph']['cell_root'],
          'reroot:', rerooted['trajectory_graph']['cell_root'])
    print('principal edges:', len(result['edges']), 'cell tree edges:', len(result['cell_tree']))
    print('offset:', result['parameters']['distance_offset'], 'plot:', type(plot).__name__)
    return result, rerooted, plot


if __name__ == '__main__':
    main()
