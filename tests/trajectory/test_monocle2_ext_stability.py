"""scTidy extension (not Monocle 2): resampling stability. Synthetic ground truth, no R oracle."""
import copy

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import sctidy.trajectory.monocle2_trajectory as trajectory_module
from sctidy.trajectory._monocle2_ext_common import EXTENSION_NOTE
from sctidy.trajectory.monocle2_ext_stability import assess_monocle2_trajectory_stability

from tests._monocle2_ext_synthetic import TRAJECTORY_KWARGS, clean_trajectory, stability


def _run(**kwargs):
    counts, meta, ref = clean_trajectory()
    options = dict(n_resamples=5, trajectory_kwargs=TRAJECTORY_KWARGS)
    options.update(kwargs)
    return assess_monocle2_trajectory_stability(counts, meta, ref, **options)


def test_clean_tree_is_stable_and_noise_is_not():
    clean, noisy = stability('clean')['summary'], stability('noise')['summary']
    assert clean['n_failed'] == 0 and noisy['n_failed'] == 0
    assert clean['spearman_median'] > 0.85
    assert noisy['spearman_median'] < 0.5
    assert clean['state_ari_median'] > noisy['state_ari_median'] + 0.3
    assert clean['fraction_same_n_branch_points'] == 1.0
    assert clean['fraction_cells_flagged'] < noisy['fraction_cells_flagged']


def test_output_structure_and_flags():
    out = stability('clean')
    _, _, ref = clean_trajectory()
    cells, runs, samples = out['cells'], out['runs'], out['pseudotime_samples']
    assert list(cells.index) == list(ref['cells'].index)
    assert samples.shape == (len(ref['cells']), 6)
    n_draw = round(0.8 * len(ref['cells']))
    assert (samples.notna().sum(axis=0) == n_draw).all()
    assert (cells.n_inclusions == samples.notna().sum(axis=1)).all()
    assert np.nanmax(samples.to_numpy()) == pytest.approx(1.0)
    assert set(runs.root_policy) <= {'reference_root', 'min_reference_pseudotime'}
    expected = cells[['insufficient_inclusions', 'unstable_pseudotime', 'unstable_state']].any(axis=1)
    assert (cells.flagged == expected).all()
    assert not (cells.insufficient_inclusions & cells.unstable_pseudotime).any()
    assert out['diagnostics']['extension'] == EXTENSION_NOTE


def test_deterministic_and_single_thread():
    one, again = _run(), _run()
    pd.testing.assert_frame_equal(one['cells'], again['cells'])
    pd.testing.assert_frame_equal(one['runs'], again['runs'])
    pd.testing.assert_frame_equal(one['pseudotime_samples'], again['pseudotime_samples'])
    assert one['parameters']['n_jobs'] == 1
    with pytest.raises(ValueError, match='n_jobs=2'):
        _run(n_jobs=2)   # only n_jobs=1 in this release


def test_reference_not_mutated_and_fixed_seed_option():
    _, _, ref = clean_trajectory()
    before = copy.deepcopy(ref['cells'])
    out = _run(vary_ddrtree_seed=False, gene_fraction=0.5)
    pd.testing.assert_frame_equal(ref['cells'], before)
    assert (out['runs'].ddrtree_seed == ref['parameters'].get('random_seed', 42)).all()
    assert (out['runs'].n_ordering_genes == round(0.5 * len(ref['ordering_genes']))).all()


def test_sparse_counts_match_dataframe():
    counts, meta, ref = clean_trajectory()
    dense = _run()
    sp = assess_monocle2_trajectory_stability(sparse.csr_matrix(counts.to_numpy()), meta, ref,
                                              gene_ids=counts.index, cell_ids=counts.columns,
                                              n_resamples=5, trajectory_kwargs=TRAJECTORY_KWARGS)
    pd.testing.assert_frame_equal(dense['cells'], sp['cells'])


def test_failed_resamples_are_reported(monkeypatch):
    clean_trajectory()  # build the cached reference before patching
    original = trajectory_module.fit_monocle2_trajectory
    calls = []

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError('synthetic failure')
        return original(*args, **kwargs)

    monkeypatch.setattr(trajectory_module, 'fit_monocle2_trajectory', flaky)
    out = _run()
    assert out['summary']['n_failed'] == 1 and out['summary']['n_succeeded'] == 4
    failed = out['runs'].loc[1]
    assert failed.status == 'failed' and 'synthetic failure' in failed.reason
    assert out['pseudotime_samples'][1].isna().all()


def test_all_failed_raises(monkeypatch):
    clean_trajectory()

    def broken(*args, **kwargs):
        raise RuntimeError('no tree')

    monkeypatch.setattr(trajectory_module, 'fit_monocle2_trajectory', broken)
    with pytest.raises(RuntimeError, match='every resample failed.*no tree'):
        _run()


@pytest.mark.parametrize('kwargs, message', [
    (dict(n_resamples=1), 'n_resamples'),
    (dict(n_resamples=True), 'n_resamples'),
    (dict(cell_fraction=1.0), 'cell_fraction'),
    (dict(cell_fraction=0), 'cell_fraction'),
    (dict(gene_fraction=1.5), 'gene_fraction'),
    (dict(min_inclusions=10), 'min_inclusions'),
    (dict(min_state_agreement=2), 'min_state_agreement'),
    (dict(max_pseudotime_iqr=-1), 'max_pseudotime_iqr'),
    (dict(n_jobs=0), 'n_jobs'),
    (dict(vary_ddrtree_seed=1), 'vary_ddrtree_seed'),
    (dict(trajectory_kwargs=[('min_cells', 5)]), 'trajectory_kwargs'),
    (dict(trajectory_kwargs=dict(root_cell='c0')), 'cannot set'),
])
def test_parameter_validation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _run(**kwargs)


def test_input_validation():
    counts, meta, ref = clean_trajectory()
    with pytest.raises(ValueError, match='reference must be'):
        assess_monocle2_trajectory_stability(counts, meta, {k: ref[k] for k in ('cells', 'nodes', 'edges',
                                                                                 'trajectory_graph')})
    with pytest.raises(ValueError, match='present in counts and metadata'):
        assess_monocle2_trajectory_stability(counts, meta.iloc[1:], ref)
    with pytest.raises(ValueError, match='explicit gene_ids'):
        assess_monocle2_trajectory_stability(counts.to_numpy(), meta, ref)
