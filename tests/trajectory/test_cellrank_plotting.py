"""Synthetic tests for plot_cellrank_result (port of py_scripts run_cellrank.py).

The py_scripts function is loaded from its path as a behavioural oracle on the
same synthetic memberships/fate probabilities; it needs scVelo to import.
"""
from tests import _paths
import importlib.util
import os
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from scipy import sparse

from sctidy.trajectory.cellrank_analysis import plot_cellrank_result, run_cellrank_fate
from sctidy.core.tidy_object import sctidy_object

PY_SCRIPTS = Path(_paths.setting('SCTIDY_PY_SCRIPTS') or _paths.MISSING_DIR)
STATES = {'A': ['end_A'], 'B': ['end_B'], 'C': ['end_C1', 'end_C2']}


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def mocked_fate():
    """Hand-built run_cellrank_fate-shaped output; no CellRank backend needed."""
    names = ['start', 'mid', 'end_A', 'end_B', 'end_C1', 'end_C2']
    a = ad.AnnData(np.ones((6, 2)), obs=pd.DataFrame({'group': list('xxyyzz')}, index=names))
    a.obsm['X_umap'] = np.array([[0., 0.], [1., .5], [2., 1.], [2., -1.], [3., 0.], [3., .3]])
    fate = pd.DataFrame([[.2, .3, .5], [.1, .6, .3], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]],
                        index=a.obs_names.copy(), columns=list(STATES))
    a.obsm['cellrank_fate_probabilities'] = fate
    terminal = pd.DataFrame([(k, c) for k, cells in STATES.items() for c in cells],
                            columns=['terminal_state', 'cell_id'])
    a.uns['sctidy'] = {'schema_version': '1.0', 'analyses': {'cellrank_fate': {'terminal_states': terminal}}}
    return a


def scatter_data(figure):
    panels = [axis for axis in figure.axes if axis.get_title()]
    out = []
    for axis in panels:
        (collection,) = [c for c in axis.collections if isinstance(c, PathCollection)]
        out.append((np.asarray(collection.get_offsets()), np.asarray(collection.get_array())))
    return panels, out


def test_plot_matches_oracle_without_mutation(tmp_path, monkeypatch):
    a = mocked_fate()
    before = a.copy()
    monkeypatch.chdir(tmp_path)
    ours = plot_cellrank_result(a)
    # Size is set by the caller on the returned figures, not by a parameter.
    ours['terminal_states'].set_size_inches(6, 3)
    ours['fate_probabilities'].set_size_inches(7, 4)
    assert list(ours) == ['terminal_states', 'fate_probabilities']
    assert all(isinstance(f, Figure) for f in ours.values())
    assert os.listdir(tmp_path) == []
    pd.testing.assert_frame_equal(a.obsm['cellrank_fate_probabilities'], before.obsm['cellrank_fate_probabilities'])
    assert sorted(a.obsm) == sorted(before.obsm) and sorted(a.uns) == sorted(before.uns)
    panels, data = scatter_data(ours['terminal_states'])
    assert [p.get_title() for p in panels] == ['terminal state: A', 'terminal state: B', 'terminal state: C']
    np.testing.assert_array_equal(np.column_stack([d[1] for d in data]),
                                  [[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]])
    pytest.importorskip('scvelo', reason='py_scripts run_cellrank oracle imports scVelo')
    if not (PY_SCRIPTS / 'run_cellrank.py').is_file():
        pytest.skip('external py_scripts run_cellrank.py oracle not available (set SCTIDY_PY_SCRIPTS)')
    # Oracle: native-style obsm arrays in the py_scripts result layout.
    native = a.copy()
    native.obsm['term_states_fwd_memberships'] = np.column_stack([d[1] for d in data])
    native.obsm['lineages_fwd'] = a.obsm['cellrank_fate_probabilities'].to_numpy()
    del native.obsm['cellrank_fate_probabilities']
    del native.uns['sctidy']
    target = tmp_path / 'oracle' / 'results' / 'sample1' / 'cellrank_result' / 'scvelo' / 'cellrank_result.h5ad'
    target.parent.mkdir(parents=True)
    native.write_h5ad(target)
    existing = set(plt.get_fignums())
    old_flag, old_path, modules = sys.dont_write_bytecode, list(sys.path), set(sys.modules)
    sys.dont_write_bytecode = True
    sys.path.append(str(PY_SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location('run_cellrank', PY_SCRIPTS / 'run_cellrank.py')
        oracle = importlib.util.module_from_spec(spec)
        sys.modules['run_cellrank'] = oracle
        spec.loader.exec_module(oracle)
        oracle.plot_cellrank_result('scvelo', seurat_input='sample1.rds', annotation_column='group',
                                    work_dir=tmp_path / 'oracle', figure_width=6, figure_height=3,
                                    fate_figure_width=7, fate_figure_height=4)
    finally:
        for name in set(sys.modules) - modules:
            sys.modules.pop(name, None)
        sys.path[:] = old_path
        sys.dont_write_bytecode = old_flag
    theirs = [plt.figure(n) for n in plt.get_fignums() if n not in existing]
    assert len(theirs) == 2
    for mine, other in zip(ours.values(), theirs, strict=True):
        assert tuple(mine.get_size_inches()) == tuple(other.get_size_inches())
        assert len(mine.axes) == len(other.axes)
        for (o1, v1), (o2, v2) in zip(scatter_data(mine)[1], scatter_data(other)[1], strict=True):
            np.testing.assert_array_equal(o1, o2)
            np.testing.assert_allclose(v1, v2)


def test_layout_extra_axes_and_wrapper():
    a = mocked_fate()
    figures = plot_cellrank_result(a)
    assert all(tuple(f.get_size_inches()) == (10.0, 8.0) for f in figures.values())
    figure = figures['fate_probabilities']
    # 3 panels + 3 colorbars in one row; py_scripts uses at most three columns.
    assert len(figure.axes) == 6
    wrapped = sctidy_object(a).plot_cellrank_result()
    assert set(wrapped) == {'terminal_states', 'fate_probabilities'}
    assert not hasattr(sctidy_object, 'PlotCellRankResult')


def broken(kind):
    a = mocked_fate()
    if kind == 'no_umap':
        del a.obsm['X_umap']
    elif kind == 'umap_3d':
        a.obsm['X_umap'] = np.ones((6, 3))
    elif kind == 'umap_nan':
        a.obsm['X_umap'][0, 0] = np.nan
    elif kind == 'no_fate':
        del a.obsm['cellrank_fate_probabilities']
    elif kind == 'no_record':
        del a.uns['sctidy']
    elif kind == 'fate_nan':
        a.obsm['cellrank_fate_probabilities'].iloc[0, 0] = np.nan
    elif kind == 'state_mismatch':
        a.uns['sctidy']['analyses']['cellrank_fate']['terminal_states'].loc[0, 'terminal_state'] = 'Z'
    elif kind == 'unknown_barcode':
        a.uns['sctidy']['analyses']['cellrank_fate']['terminal_states'].loc[0, 'cell_id'] = 'ghost'
    return a


@pytest.mark.parametrize('kind', ['no_umap', 'umap_3d', 'umap_nan', 'no_fate', 'no_record',
                                  'fate_nan', 'state_mismatch', 'unknown_barcode'])
def test_invalid_inputs(kind):
    with pytest.raises(ValueError):
        plot_cellrank_result(broken(kind))
    assert plt.get_fignums() == []


@pytest.mark.parametrize('size', [(6, 4), (12, 9)])
def test_post_hoc_resize_relayouts(size):
    from matplotlib.layout_engine import ConstrainedLayoutEngine
    for figure in plot_cellrank_result(mocked_fate()).values():
        assert isinstance(figure.get_layout_engine(), ConstrainedLayoutEngine)
        figure.set_size_inches(*size)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        canvas = figure.bbox
        for axis in figure.axes:
            for text in (axis.title, axis.xaxis.label, axis.yaxis.label):
                if text.get_text():
                    box = text.get_window_extent(renderer)
                    assert canvas.x0 <= box.x0 and box.x1 <= canvas.x1
                    assert canvas.y0 <= box.y0 and box.y1 <= canvas.y1


@pytest.mark.parametrize('kwargs', [{'figure_width': 6}, {'fate_figure_height': 4},
                                    {'figure_size': (6, 4)}, {'fate_figure_size': (6, 4)}])
def test_removed_size_parameters(kwargs):
    with pytest.raises(TypeError):
        plot_cellrank_result(mocked_fate(), **kwargs)
    with pytest.raises(TypeError):
        sctidy_object(mocked_fate()).plot_cellrank_result(**kwargs)
    assert plt.get_fignums() == []


def test_real_fate_output_roundtrip(tmp_path):
    if importlib.util.find_spec('cellrank') is None:
        pytest.skip('optional CellRank backend is not installed')
    a = ad.AnnData(np.ones((4, 2)), obs=pd.DataFrame(index=['start', 'mid', 'end_A', 'end_B']))
    a.obsp['cellrank_transition'] = sparse.csr_matrix([[.2, .3, .1, .4], [0, .5, .4, .1], [0, 0, 1, 0], [0, 0, 0, 1]])
    a.obsm['X_umap'] = np.array([[0., 0.], [1., 0.], [2., 1.], [2., -1.]])
    out = run_cellrank_fate(a, terminal_states={'A': ['end_A'], 'B': ['end_B']})
    out.write_h5ad(tmp_path / 'fate.h5ad')
    figures = plot_cellrank_result(ad.read_h5ad(tmp_path / 'fate.h5ad'))
    _, data = scatter_data(figures['fate_probabilities'])
    np.testing.assert_allclose(np.column_stack([d[1] for d in data]),
                               [[.425, .575], [.8, .2], [1, 0], [0, 1]], atol=1e-10)
