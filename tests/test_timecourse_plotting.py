"""Synthetic Mfuzz FPC and plot contracts; no research data or saved artifacts."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sctidy.stats.timecourse_analysis import calculate_fpc, run_mfuzz
from sctidy.stats.timecourse_plotting import plot_mfuzz_clusters, plot_mfuzz_fpc


def expression(genes=24, timepoints=4, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(size=(genes, timepoints)),
                        index=[f'g{i}' for i in range(genes)],
                        columns=[f't{i}' for i in range(timepoints)])


def test_calculate_fpc_known_values():
    assert calculate_fpc(np.array([[1., 0.], [0., 1.]])) == 1.
    assert calculate_fpc(np.array([[.5, .5], [.5, .5]])) == pytest.approx(.5)
    assert calculate_fpc(np.full((4, 3), 1 / 3)) == pytest.approx(1 / 3)
    # Integer and DataFrame inputs are numeric in R's is.numeric sense.
    assert calculate_fpc(np.array([[1, 0], [0, 1]])) == 1.
    assert calculate_fpc(pd.DataFrame([[1., 0.], [0., 1.]])) == 1.


def test_calculate_fpc_matches_run_mfuzz_diagnostics():
    out = run_mfuzz(expression(), n_clusters=3, m=2)
    assert calculate_fpc(out['membership']) == pytest.approx(out['diagnostics']['fpc'])


def test_calculate_fpc_validation():
    bad_dtype = [np.array([[True, False]]), np.array([['1', '0']]),
                 np.array([[1 + 0j, 0j]]), np.array([[1, None]], dtype=object)]
    for values in bad_dtype:
        with pytest.raises(ValueError):
            calculate_fpc(values)
    bad_shape = [np.array([]), np.ones((0, 2)), np.ones((2, 1)), np.ones(2)]
    for values in bad_shape:
        with pytest.raises(ValueError):
            calculate_fpc(values)
    bad_values = [np.array([[-.1, 1.1]]), np.array([[np.nan, 1.]]),
                  np.array([[np.inf, 0.]]), np.array([[.9, .2]]), np.array([[.4, .4]])]
    for values in bad_values:
        with pytest.raises(ValueError):
            calculate_fpc(values)
    with pytest.raises(ValueError):
        calculate_fpc(pd.DataFrame([[True, False]]))
    nullable = pd.DataFrame({'a': pd.array([1.0, None], dtype='Float64'),
                             'b': pd.array([0.0, 1.0], dtype='Float64')})
    with pytest.raises(ValueError):
        calculate_fpc(nullable)


def test_plot_mfuzz_clusters_frame_labels_and_render():
    data = expression()
    result = run_mfuzz(data, n_clusters=3, m=2)
    before = result['standardized'].copy(deep=True)
    plot = plot_mfuzz_clusters(result)
    core = int(result['clusters'].is_core.sum())
    assert len(plot.data) == core * data.shape[1]
    assert plot.data['membership'].is_monotonic_increasing
    assert list(plot.data['condition'].cat.categories) == list(data.columns)
    summary = result['cluster_summary']
    assert list(plot.data['cluster'].cat.categories) == [
        f'Cluster {c} (n = {n})' for c, n in zip(summary['cluster'], summary['n_core_genes'])]
    for gene, group in plot.data.groupby('gene'):
        expected = result['standardized'].loc[gene, list(data.columns)].to_numpy(dtype=float)
        np.testing.assert_allclose(group.set_index('condition')['value'].to_numpy(dtype=float),
                                   expected)
    pd.testing.assert_frame_equal(result['standardized'], before)
    plot.draw()
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / 'clusters.png'
        plot.save(target, width=7, height=4, dpi=70, verbose=False)
        assert target.stat().st_size > 1000


def test_plot_mfuzz_clusters_keeps_empty_clusters():
    result = run_mfuzz(expression(), n_clusters=3, m=2, min_membership=.999999)
    plot = plot_mfuzz_clusters(result)
    assert len(plot.data) == 0
    assert len(plot.data['cluster'].cat.categories) == 3
    plot.draw()


def test_plot_mfuzz_clusters_validation():
    result = run_mfuzz(expression(), n_clusters=2, m=2)
    before = {key: value.copy(deep=True) if isinstance(value, pd.DataFrame) else value
              for key, value in result.items()}
    with pytest.raises(TypeError):
        plot_mfuzz_clusters([result])
    for key in ('standardized', 'clusters', 'cluster_summary'):
        with pytest.raises(ValueError):
            plot_mfuzz_clusters({k: v for k, v in result.items() if k != key})
    shifted = dict(result)
    shifted['clusters'] = result['clusters'].iloc[::-1]
    with pytest.raises(ValueError):
        plot_mfuzz_clusters(shifted)
    for value in (0, 1.5, True, '2'):
        with pytest.raises(ValueError):
            plot_mfuzz_clusters(result, facet_n_columns=value)
    with pytest.raises(ValueError):
        plot_mfuzz_clusters(result, line_width=-1)
    for colors in ('red', ('red',), (1, 'red')):
        with pytest.raises(ValueError):
            plot_mfuzz_clusters(result, colors=colors)
    for key, value in before.items():
        if isinstance(value, pd.DataFrame):
            pd.testing.assert_frame_equal(result[key], value)


def test_plot_mfuzz_fpc_table_and_render():
    data = expression()
    before = data.copy(deep=True)
    out = plot_mfuzz_fpc(data, max_cluster_count=4, m=2)
    assert list(out) == ['table', 'plot']
    table = out['table']
    assert table.columns.tolist() == ['cluster_count', 'fpc', 'fpc_lower_bound']
    assert table['cluster_count'].tolist() == [2, 3, 4]
    for count in (2, 3, 4):
        expected = calculate_fpc(run_mfuzz(data, n_clusters=count, m=2)['membership'])
        assert table.loc[table.cluster_count == count, 'fpc'].iloc[0] == pytest.approx(expected)
    np.testing.assert_allclose(table['fpc_lower_bound'], 1 / table['cluster_count'])
    assert 1 / 4 <= table['fpc'].min() and table['fpc'].max() <= 1
    pd.testing.assert_frame_equal(data, before)
    out['plot'].draw()
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / 'fpc.png'
        out['plot'].save(target, width=5, height=4, dpi=70, verbose=False)
        assert target.stat().st_size > 1000


def test_plot_mfuzz_fpc_validation():
    data = expression()
    for value in (1, 2.0, True, '3'):
        with pytest.raises(ValueError):
            plot_mfuzz_fpc(data, max_cluster_count=value)
    with pytest.raises(ValueError):
        plot_mfuzz_fpc(expression(genes=4), max_cluster_count=6, m=2)
