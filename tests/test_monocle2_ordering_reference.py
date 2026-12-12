"""Independent analytical fixtures; optional isolated R artifacts are external."""
import numpy as np
import pandas as pd

from sctidy.trajectory.monocle2_trajectory import order_monocle2_cells


def test_independent_right_angle_projection_and_cell_mst():
    # Nearest internal vertex restricts to two incident segments. The point
    # (1.2,.3) lies closer to vertical x=1 than horizontal y=0.
    result = {'Y': np.array([[0., 1., 1.], [0., 0., 2.]]),
              'Z': np.array([[0., 1.2, 1.], [0., .3, 2.]]),
              'edges': np.array([[0, 1], [1, 2]])}
    ids = ['a', 'b', 'c']
    out = order_monocle2_cells(result, pd.DataFrame(index=ids), cell_ids=ids, root_cell='a')
    np.testing.assert_allclose(out['projections'][['x', 'y']], [[0, 0], [1, .3], [1, 2]])
    first = np.sqrt(1.09)
    # Unique MST: a-b length sqrt(1.09), b-c length 1.7.
    np.testing.assert_allclose(out['cells'].Pseudotime, [0, 2*first, 3*first + 1.7])
    assert out['cells'].State.nunique() == 1


def test_nearby_branches_can_shortcut_in_source_cell_mst():
    result = {'Y': np.array([[-2., 0., 2., 2.], [0., 0., .2, -.2]]),
              'Z': np.array([[-2., 0., 2., 2.], [0., 0., .2, -.2]]),
              'edges': np.array([[0, 1], [1, 2], [1, 3]])}
    ids = ['root', 'junction', 'upper', 'lower']
    out = order_monocle2_cells(result, pd.DataFrame(index=ids), cell_ids=ids, root_cell='root')
    pairs = {frozenset(row) for row in out['cell_tree'][['source', 'target']].to_numpy()}
    assert frozenset(['upper', 'lower']) in pairs
    # Deliberately NOT principal-node shortest-path replacement.
    assert out['cells'].loc['upper', 'State'] != out['cells'].loc['lower', 'State']
    assert out['diagnostics']['cell_mst_shortcut_risk']
