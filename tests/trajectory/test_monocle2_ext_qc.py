"""scTidy extension (not Monocle 2): trajectory diagnostics. Synthetic data, no R oracle."""
import copy

import numpy as np
import pandas as pd
import pytest

from sctidy.trajectory._monocle2_ext_common import EXTENSION_NOTE
from sctidy.trajectory.monocle2_ext_qc import diagnose_monocle2_trajectory

from tests._monocle2_ext_synthetic import clean_trajectory, noise_trajectory, stability


def test_clean_tree_passes_and_noise_is_flagged():
    _, _, clean = clean_trajectory()
    _, _, noisy = noise_trajectory()
    good = diagnose_monocle2_trajectory(clean, stability=stability('clean'))
    bad = diagnose_monocle2_trajectory(noisy, stability=stability('noise'))
    assert good['flags'] == []
    assert {'mean_neighbor_state_agreement', 'stability_spearman_median'} <= set(bad['flags'])
    checks = good['checks']
    assert checks.loc['ddrtree_converged', 'value'] is True
    assert checks.loc['n_branch_points', 'value'] == 2
    assert checks.loc['n_terminal_nodes', 'value'] == 3
    assert checks.loc['expression_knn_components', 'value'] == 1
    assert (bad['checks'].loc['mean_neighbor_state_agreement', 'value'] <
            checks.loc['mean_neighbor_state_agreement', 'value'])
    assert good['diagnostics']['extension'] == EXTENSION_NOTE


def test_cells_table_and_no_mutation():
    _, _, clean = clean_trajectory()
    before = copy.deepcopy(clean['cells'])
    out = diagnose_monocle2_trajectory(clean, stability=stability('clean'))
    pd.testing.assert_frame_equal(clean['cells'], before)
    cells = out['cells']
    assert list(cells.index) == list(clean['cells'].index)
    for column in ('neighbor_state_agreement', 'local_pseudotime_deviation', 'high_projection_error',
                   'stability_flagged', 'stability_pseudotime_iqr'):
        assert column in cells
    assert cells.neighbor_state_agreement.between(0, 1).all()


def test_thresholds_drive_flags():
    _, _, clean = clean_trajectory()
    strict = diagnose_monocle2_trajectory(clean, min_state_cells=10_000, min_neighbor_state_agreement=1.0,
                                          max_local_pseudotime_deviation=0.0)
    assert {'min_state_size', 'mean_neighbor_state_agreement',
            'median_local_pseudotime_deviation'} <= set(strict['flags'])
    assert strict['parameters']['min_state_cells'] == 10_000


def test_nonconverged_and_ordering_only_inputs():
    _, _, clean = clean_trajectory()
    stopped = dict(clean, ddrtree=dict(clean['ddrtree'], converged=False))
    assert 'ddrtree_converged' in diagnose_monocle2_trajectory(stopped)['flags']
    ordering_only = {k: clean[k] for k in ('cells', 'nodes', 'edges', 'trajectory_graph')}
    checks = diagnose_monocle2_trajectory(ordering_only)['checks']
    assert checks.loc['ddrtree_converged', 'value'] == 'not_available'
    assert checks.loc['expression_knn_components', 'value'] == 'not_available'


def test_gene_test_failures_are_counted():
    _, _, clean = clean_trajectory()
    status_table = pd.DataFrame({'status': ['OK', 'FAIL', 'FAIL'], 'reason': ['', 'singular', 'singular']},
                                index=['a', 'b', 'c'])
    pval_table = pd.DataFrame({'p_value': [0.1, np.nan]}, index=['a', 'b'])
    out = diagnose_monocle2_trajectory(clean, gene_tests={'de': status_table, 'beam': pval_table})
    tests = out['gene_tests']
    assert tests.loc['de', 'n_failed'] == 2 and tests.loc['de', 'failure_reasons'] == 'singular (2)'
    assert tests.loc['beam', 'n_failed'] == 1
    assert out['checks'].loc['gene_test_failures:de', 'value'] == 2


@pytest.mark.parametrize('kwargs, message', [
    (dict(n_neighbors=0), 'n_neighbors'),
    (dict(min_neighbor_state_agreement=1.5), 'min_neighbor_state_agreement'),
    (dict(min_stability_same_topology=0), 'min_stability_same_topology'),
    (dict(projection_error_mad_multiplier=-1), 'projection_error_mad_multiplier'),
    (dict(gene_tests=[pd.DataFrame()]), 'gene_tests must be a dict'),
    (dict(gene_tests={'x': pd.DataFrame({'a': [1]})}), 'status or p_value'),
    (dict(stability={'cells': None}), 'stability must be'),
])
def test_parameter_validation(kwargs, message):
    _, _, clean = clean_trajectory()
    with pytest.raises(ValueError, match=message):
        diagnose_monocle2_trajectory(clean, **kwargs)
