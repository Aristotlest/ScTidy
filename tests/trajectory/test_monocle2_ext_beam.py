"""scTidy extension (not Monocle 2): BEAM at every branch point. Synthetic data, no R oracle."""
import numpy as np
import pandas as pd
import pytest

import sctidy.trajectory.monocle2_beam as beam_module
from sctidy._r.stats import p_adjust_bh
from sctidy.trajectory.monocle2_beam import build_monocle2_branch_dataset, run_monocle2_branch_test
from sctidy.trajectory.monocle2_ext_beam import run_monocle2_beam_all_branch_points

from tests._monocle2_ext_synthetic import clean_trajectory, dispersion


def _beam(**kwargs):
    counts, _, ref = clean_trajectory()
    return run_monocle2_beam_all_branch_points(ref, counts, dispersion_function=dispersion, **kwargs)


def test_every_branch_point_matches_single_replicated_call():
    counts, _, ref = clean_trajectory()
    nodes = [str(v) for v in ref['trajectory_graph']['principal_branch_nodes']]
    assert len(nodes) == 2
    out = _beam()
    summary, stats = out['branch_points'], out['statistics']
    assert list(summary.index) == nodes and (summary.status == 'ok').all()
    assert sorted(summary.ordinal) == [1, 2]
    assert not stats.attrs
    for node in nodes:
        single = run_monocle2_branch_test(build_monocle2_branch_dataset(ref, counts, branch_point=node),
                                      dispersion_function=dispersion)
        mine = stats[stats.branch_point == node].set_index('gene_id')
        assert list(mine.index) == list(single.index)
        np.testing.assert_array_equal(mine.p_value.to_numpy(), single.p_value.to_numpy())
        np.testing.assert_array_equal(mine.fdr.to_numpy(), single.fdr.to_numpy())
        assert summary.loc[node, 'n_genes'] == len(single)
        assert set(out['details'][node]) == set(single.attrs['beam_details'])


def test_joint_adjustment_and_branch_specific_genes():
    stats = _beam()['statistics']
    finite = stats.p_value.notna()
    np.testing.assert_allclose(stats.fdr_all_branch_points[finite], p_adjust_bh(stats.p_value[finite].to_numpy()))
    assert stats.fdr_all_branch_points[~finite].isna().all()
    # Ground truth: one fork separates A (g15-g29) from B; the other separates B1/B2 (g45-g74).
    top = stats.sort_values('p_value').groupby('branch_point').head(10)
    programs = {node: {int(g[1:]) // 15 for g in frame.gene_id} for node, frame in top.groupby('branch_point')}
    assert sorted(map(sorted, programs.values())) == [[1], [3, 4]]

def test_single_thread_and_subset():
    one = _beam()
    with pytest.raises(ValueError, match='n_jobs=2'):
        _beam(n_jobs=2)   # only n_jobs=1 in this release
    node = one['branch_points'].index[1]
    sub = _beam(branch_points=[node])
    mine = one['statistics'][one['statistics'].branch_point == node].reset_index(drop=True)
    np.testing.assert_array_equal(sub['statistics'].p_value.to_numpy(), mine.p_value.to_numpy())
    np.testing.assert_array_equal(sub['statistics'].fdr_all_branch_points.to_numpy(), mine.fdr.to_numpy())


def test_failed_branch_point_is_reported(monkeypatch):
    counts, _, ref = clean_trajectory()
    bad = str(ref['trajectory_graph']['principal_branch_nodes'][0])
    original = beam_module.build_monocle2_branch_dataset

    def flaky(trajectory, counts=None, *, branch_point, **kwargs):
        if branch_point == bad:
            raise ValueError('synthetic branch failure')
        return original(trajectory, counts, branch_point=branch_point, **kwargs)

    monkeypatch.setattr(beam_module, 'build_monocle2_branch_dataset', flaky)
    out = _beam()
    assert out['branch_points'].loc[bad, 'status'] == 'failed'
    assert 'synthetic branch failure' in out['branch_points'].loc[bad, 'reason']
    assert bad not in set(out['statistics'].branch_point)
    assert (out['branch_points'].status == 'ok').sum() == 1


def test_all_failed_raises(monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError('nope')

    monkeypatch.setattr(beam_module, 'build_monocle2_branch_dataset', broken)
    with pytest.raises(RuntimeError, match='every branch point.*nope'):
        _beam()


@pytest.mark.parametrize('kwargs, message', [
    (dict(branch_points='Y_1'), 'list of principal node IDs'),
    (dict(branch_points=['not_a_node']), 'unique principal branch nodes'),
    (dict(n_jobs=0), 'n_jobs'),
    (dict(n_jobs=2), 'n_jobs'),
])
def test_parameter_validation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _beam(**kwargs)


def test_dispersion_function_and_trajectory_validation():
    counts, _, ref = clean_trajectory()
    with pytest.raises(ValueError, match='callable'):
        run_monocle2_beam_all_branch_points(ref, counts, dispersion_function=0.1)
    with pytest.raises(ValueError, match='trajectory must be'):
        run_monocle2_beam_all_branch_points({'cells': ref['cells']}, counts, dispersion_function=dispersion)
    nodes = ref['trajectory_graph']['principal_branch_nodes']
    with pytest.raises(ValueError, match='unique'):
        run_monocle2_beam_all_branch_points(ref, counts, dispersion_function=dispersion,
                                            branch_points=[nodes[0], nodes[0]])
