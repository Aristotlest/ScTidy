"""Synthetic existing branch workflow -> reuse BEAM -> ABC/ILR/divergence time.

Run from project root: PYTHONPATH=. python -B examples/monocle2_branch_metrics_example.py
No files saved. Branch statistics are descriptive, not BEAM significance.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.monocle2_beam_example import run_example as beam_example
from sctidy.monocle2_branch_metrics import (calculate_monocle2_abcs, calculate_monocle2_ilrs,
                                     detect_monocle2_bifurcation_points)


def run_example():
    result = beam_example()
    dataset = result['branch_dataset']
    stats = result['statistics']
    abc = calculate_monocle2_abcs(stats, n_grid_points=101)
    ilr = calculate_monocle2_ilrs(stats, n_grid_points=101)
    m = dataset['metadata']
    anchor = float(m.loc[m.original_cell_id.isin(dataset['topology']['common_ancestor_cells']),
                         'beam_pseudotime'].max())
    times = detect_monocle2_bifurcation_points(ilr, ancestor_anchor=anchor,
        return_cross_point=False, threshold=.1)
    reference_abc = calculate_monocle2_abcs(stats, n_grid_points=101, mode='reference')
    return dict(workflow=result, abcs=abc, ilrs=ilr, bifurcation_points=times,
                reference_abcs=reference_abc, ancestor_anchor=anchor)


if __name__ == '__main__':
    result = run_example()
    print(result['abcs'].to_string())
    print(result['bifurcation_points'].to_string())
    print('Reused BEAM full models; observed coverage default; reference extrapolation explicitly recorded.')
