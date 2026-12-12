"""Synthetic calibration for run_monocle2_sample_pseudotime_test (scTidy extension, no R oracle).

Ground truth: samples occupy shifted pseudotime ranges and carry their own gene
levels (so sample identity is confounded with pseudotime), and every
(sample, bin) unit has independent biological noise. Null genes have no trend;
signal genes share one trend across samples. A naive cell-level correlation
test, which counts cells as replicates, is the comparator.
"""
from tests import _paths  # noqa: F401
import numpy as np
import pandas as pd
import pytest
from scipy import sparse, stats

from sctidy.trajectory.monocle2_ext_sample import run_monocle2_sample_pseudotime_test as run

N_NULL, N_SIGNAL, N_BINS = 240, 60, 5


def simulate(seed=0, n_samples=8, cells=300, condition=False):
    """Return counts (genes x cells), metadata, pseudotime and the signal gene IDs."""
    rng = np.random.default_rng(seed)
    genes = [f'null{i}' for i in range(N_NULL)] + [f'sig{i}' for i in range(N_SIGNAL)]
    base = rng.uniform(np.log(2), np.log(20), len(genes))
    slope = np.r_[np.zeros(N_NULL), rng.choice([-1.5, 1.5], N_SIGNAL)]
    columns, sample, cond, pt, blocks = [], [], [], [], []
    for s in range(n_samples):
        group = 'B' if condition and s % 2 else 'A'
        centre = 0.2 + 0.6 * s / (n_samples - 1)  # samples shifted along pseudotime
        t = np.clip(rng.normal(centre, 0.25, cells), 0, 1)
        level = rng.normal(0, 0.5, len(genes))  # sample-specific gene levels
        unit_noise = rng.normal(0, 0.25, (len(genes), N_BINS))  # independent per (sample, bin)
        b = np.minimum((t * N_BINS).astype(int), N_BINS - 1)
        # condition mode: A has a common trend for every gene; B adds the signal genes' extra trend
        trend = np.outer(slope, t) if not condition or group == 'B' else 0.
        common = np.outer(np.full(len(genes), 0.8), t) if condition else 0.
        mu = np.exp(base[:, None] + level[:, None] + unit_noise[:, b] + trend + common)
        blocks.append(rng.negative_binomial(5., 5. / (5. + mu)))
        columns += [f's{s}_c{i}' for i in range(cells)]
        sample += [f's{s}'] * cells
        cond += [group] * cells
        pt.append(t)
    counts = pd.DataFrame(np.hstack(blocks), index=genes, columns=columns)
    meta = pd.DataFrame({'sample': sample, 'condition': cond}, index=columns)
    return counts, meta, pd.Series(np.concatenate(pt), index=columns), genes[N_NULL:]


def naive_cell_level(counts, pt):
    """Pearson test of log1p CPM on pseudotime with cells as replicates (the pseudoreplicated comparator)."""
    x = np.log1p(counts.to_numpy() / counts.to_numpy().sum(axis=0) * 1e4)
    return np.array([stats.pearsonr(row, pt.to_numpy())[1] for row in x])


@pytest.fixture(scope='module')
def trend_case():
    counts, meta, pt, signal = simulate()
    return counts, meta, pt, signal, run(pt, counts, meta, sample_column='sample', n_bins=N_BINS)


def test_null_calibrated_signal_detected_and_cell_level_inflated(trend_case):
    counts, meta, pt, signal, result = trend_case
    table = result['statistics'].set_index('gene_id')
    assert table['passed_filter'].all()
    null_p = table.loc[table.index.str.startswith('null'), 'p_value']
    assert stats.kstest(null_p, 'uniform').pvalue > 0.01
    assert (null_p < 0.05).mean() < 0.1
    assert (table.loc[signal, 'fdr'] < 0.05).mean() > 0.9
    assert table.loc[signal, 'trend_range_log2'].median() > 1
    assert table.loc[null_p.index, 'trend_range_log2'].median() < table.loc[signal, 'trend_range_log2'].min()
    naive = naive_cell_level(counts.loc[null_p.index], pt)
    assert (naive < 0.05).mean() > 0.3  # cells as replicates: the same null genes look significant
    d = result['diagnostics']
    assert d['biological_replicates'] is True and d['n_samples'] == 8 and 'scTidy extension' in d['extension']
    assert d['residual_df'] == d['n_units'] - 8 - 3


def test_units_design_and_input_forms(trend_case):
    counts, meta, pt, _, result = trend_case
    units, design = result['units'], result['design']
    assert set(units.columns) >= {'sample_id', 'bin', 'n_cells', 'mean_pseudotime', 'included', 'reason',
                                  'library_size', 'norm_factor'}
    assert units.loc[units.included, 'n_cells'].sum() == result['diagnostics']['n_cells']
    assert list(design.columns[-3:]) == ['ns1', 'ns2', 'ns3']
    assert list(design.index) == list(units.index[units.included])
    assert result['parameters']['tested_columns'] == ['ns1', 'ns2', 'ns3']
    # pseudobulk library sizes are the summed raw counts of each unit's cells
    first = units.index[units.included][0]
    s, b = units.loc[first, ['sample_id', 'bin']]
    edges = result['parameters']['bin_edges']
    in_unit = (meta['sample'] == s) & (np.searchsorted(edges[1:-1], pt, side='right') + 1 == b)
    assert units.loc[first, 'n_cells'] == in_unit.sum()
    sp = run(pt, sparse.csr_matrix(counts.to_numpy()), meta, sample_column='sample', n_bins=N_BINS,
             gene_ids=counts.index, cell_ids=counts.columns)
    pd.testing.assert_frame_equal(sp['statistics'], result['statistics'])
    # cell order and extra metadata/count cells are irrelevant
    perm = counts.columns[::-1]
    extra = counts[perm].assign(ghost=1)
    again = run(pt[perm], extra, pd.concat([meta, meta.iloc[:1].rename(index={meta.index[0]: 'ghost'})]),
                sample_column='sample', n_bins=N_BINS)
    pd.testing.assert_frame_equal(again['statistics'], result['statistics'], rtol=1e-10)


def test_condition_interaction_calibrated_and_powered():
    counts, meta, pt, signal = simulate(seed=3, condition=True)
    result = run(pt, counts, meta, sample_column='sample', condition_column='condition', n_bins=N_BINS)
    table = result['statistics'].set_index('gene_id')
    null_p = table.loc[table.index.str.startswith('null'), 'p_value']
    assert stats.kstest(null_p, 'uniform').pvalue > 0.01 and (null_p < 0.05).mean() < 0.1
    assert (table.loc[signal, 'fdr'] < 0.05).mean() > 0.8
    assert result['parameters']['reference_condition'] == 'A'
    assert result['parameters']['tested_columns'] == ['B:ns1', 'B:ns2', 'B:ns3']
    assert 'trend_difference_range_log2_B' in table
    assert result['diagnostics']['hypothesis'] == 'trend shape differs between conditions'


def test_condition_levels_must_share_pseudotime_and_effects_stay_inside_it():
    counts, meta, pt, _ = simulate(seed=3, condition=True)
    is_b = (meta['condition'] == 'B').to_numpy()
    apart = pd.Series(np.where(is_b, 0.55 + 0.45 * pt, 0.45 * pt), index=pt.index)
    with pytest.raises(ValueError, match='share no pseudotime range'):
        run(apart, counts, meta, sample_column='sample', condition_column='condition', n_bins=N_BINS)
    shifted = pd.Series(np.where(is_b, 0.3 + 0.7 * pt, 0.7 * pt), index=pt.index)
    with pytest.warns(UserWarning, match='cover different pseudotime bins'):
        result = run(shifted, counts, meta, sample_column='sample', condition_column='condition', n_bins=N_BINS)
    units = result['units'].loc[result['units'].included]
    lo, hi = result['parameters']['shared_pseudotime_range']
    per_level = units.groupby(units.sample_id.map(meta.groupby('sample')['condition'].first()))['mean_pseudotime']
    assert lo == pytest.approx(per_level.min().max()) and hi == pytest.approx(per_level.max().min())
    assert result['parameters']['spline_boundary'][0] < lo < hi < result['parameters']['spline_boundary'][1]
    effect = result['statistics']['trend_difference_range_log2_B']
    assert np.isfinite(effect[result['statistics'].passed_filter]).all()


def test_trajectory_states_unit_exclusion_and_linear_spline():
    counts, meta, pt, _ = simulate(seed=5, n_samples=4, cells=200)
    state = pd.Series(np.where(pt < 0.5, '1', '2'), index=pt.index)
    trajectory = dict(cells=pd.DataFrame({'Pseudotime': pt, 'State': state}), nodes=None, edges=None,
                      trajectory_graph=None)
    sub = run(trajectory, counts, meta, sample_column='sample', states=['1'], n_bins=3, min_cells_per_unit=15,
              spline_df=1)
    assert sub['diagnostics']['n_cells'] <= (state == '1').sum()
    assert sub['units']['mean_pseudotime'].max() < 0.5
    assert sub['parameters']['tested_columns'] == ['ns1']
    assert np.isfinite(sub['statistics']['f_statistic']).all()
    strict = run(pt, counts, meta, sample_column='sample', n_bins=N_BINS, min_cells_per_unit=40)
    units = strict['units']
    assert (units.loc[units.n_cells < 40, 'reason'] == 'too_few_cells').all()
    assert not units.loc[~units.included & (units.n_cells >= 40), 'reason'].eq('').any()
    assert set(units.loc[units.reason == 'sample_too_few_units', 'sample_id']) <= \
        set(strict['diagnostics']['samples_excluded'])


def test_invalid_inputs():
    counts, meta, pt, _ = simulate(seed=7, n_samples=4, cells=120)
    with pytest.raises(ValueError, match='distinct metadata columns'):
        run(pt, counts, meta, sample_column='nope')
    bad = meta.assign(condition=['A', 'B'] * (len(meta) // 2))
    with pytest.raises(ValueError, match='constant within each sample'):
        run(pt, counts, bad, sample_column='sample', condition_column='condition')
    with pytest.raises(ValueError, match='>= 2 levels'):
        run(pt, counts, meta, sample_column='sample', condition_column='condition')
    with pytest.raises(ValueError, match='at least two samples'):
        run(pt, counts, meta.assign(sample='one'), sample_column='sample')
    with pytest.raises(ValueError, match='rank deficient'):
        run(pt, counts, meta, sample_column='sample', n_bins=2, spline_df=4)
    with pytest.raises(ValueError, match='absent from counts'):
        run(pt, counts.iloc[:, 1:], meta, sample_column='sample')
    with pytest.raises(ValueError, match='finite'):
        run(pt.where(pt.index != pt.index[0], np.nan), counts, meta, sample_column='sample')
    with pytest.raises(ValueError, match='states needs'):
        run(pt, counts, meta, sample_column='sample', states=['1'])
    with pytest.raises(ValueError, match='nonmissing'):
        run(pt, counts, meta.assign(sample=None), sample_column='sample')
    with pytest.raises(ValueError, match='n_bins'):
        run(pt, counts, meta, sample_column='sample', n_bins=1)
    with pytest.raises(ValueError, match='raw finite nonnegative integers'):
        run(pt, counts + 0.5, meta, sample_column='sample')
