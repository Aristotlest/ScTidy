"""facet_column sync for pySCENIC AUC plots and Monocle2 gene trends (R .plot_facet)."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from sctidy.monocle2_plotting import plot_monocle2_gene_trends
from sctidy.sc_regulon_auc_plotting import plot_pyscenic_auc
from sctidy.sc_regulon_auc_plotting import prepare_pyscenic_auc
from sctidy.sc_regulon_group_plotting import plot_pyscenic_auc_by_group, prepare_pyscenic_auc_by_group
from sctidy.sc_regulon_plotting import plot_pyscenic_sample_diagnostics
from sctidy.sc_regulon_specificity import summarize_pyscenic_auc

NAME_ERROR = 'facet_column must name one existing metadata column'
LABEL_ERROR = 'facet_column must contain non-missing, non-blank categorical labels'
WARNING = 'Narrow activity distribution'


def bad_facets(meta):
    """(facet_column, metadata) pairs that the shared R contract rejects."""
    n = len(meta)
    cases = [(name, meta, NAME_ERROR) for name in ('absent', '', '  ', 1, ['batch'])]
    for values in ([np.nan] + ['x'] * (n - 1), [' '] + ['x'] * (n - 1),
                   [['x']] + ['x'] * (n - 1), [None] + ['x'] * (n - 1)):
        bad = meta.copy()
        bad['bad'] = pd.Series(values, index=meta.index, dtype=object)
        cases.append(('bad', bad, LABEL_ERROR))
    return cases


def warning_layers(plot):
    return [layer for layer in plot.layers if layer.geom.aes_params.get('label') == WARNING]


# ---------------------------------------------------------------- auc_by_group
def by_group_inputs():
    cells = [f'c{i}' for i in range(12)]
    # Stratum p is wide for R; stratum q is constant for R -> narrow only in q.
    auc = pd.DataFrame({'R': [0., .1, .2, .3, .4, .5, .6, .7, 1., 1., 1., 1.],
                        'constant': [0.] * 12}, index=cells)
    meta = pd.DataFrame({'celltype': ['X', 'Y'] * 6,
                         'batch': pd.Categorical(['p'] * 8 + ['q'] * 4, categories=['unused', 'q', 'p']),
                         'extra': 1}, index=cells)
    # Reverse metadata rows plus one metadata-only cell: labels must follow barcodes.
    meta = pd.concat([meta, pd.DataFrame({'celltype': ['X'], 'batch': pd.Categorical(['p'], categories=['unused', 'q', 'p']),
                                          'extra': 1}, index=['only_meta'])]).iloc[::-1]
    return auc, meta


def test_auc_by_group_facet_data_layer_aligned_and_pooled_diagnostics_unchanged():
    auc, meta = by_group_inputs()
    before = meta.copy(deep=True)
    plain = prepare_pyscenic_auc_by_group(auc, meta, 'celltype', ['R', 'constant'])
    faceted = prepare_pyscenic_auc_by_group(auc, meta, 'celltype', ['R', 'constant'], facet_column='batch')
    assert set(plain) == set(faceted) == {'df', 'diagnostics'}
    assert 'facet_value' not in plain['df']
    assert_frame_equal(faceted['df'].drop(columns='facet_value'), plain['df'])
    assert_frame_equal(faceted['diagnostics'], plain['diagnostics'])
    df = faceted['df']
    # R levels(droplevels(...)) keeps category order and drops unused levels.
    assert df.facet_value.cat.categories.tolist() == ['q', 'p']
    expected = meta.batch.astype(str).reindex(df.cell_id).to_numpy()
    assert df.facet_value.astype(str).tolist() == expected.tolist()
    assert_frame_equal(meta, before)


def test_auc_by_group_narrow_warning_only_without_facet_and_per_stratum_when_faceted():
    auc, meta = by_group_inputs()
    plain = prepare_pyscenic_auc_by_group(auc, meta, 'celltype', ['R', 'constant'])
    # Pooled R is not narrow, but its constant stratum q is: R recomputes per stratum.
    assert plain['diagnostics'].set_index('regulon_name').narrow.to_dict() == {'R': False, 'constant': True}
    plots = plot_pyscenic_auc_by_group(plain)
    assert warning_layers(plots['R']) == []
    layers = warning_layers(plots['constant'])
    assert len(layers) == 1 and 'facet_value' not in layers[0]._data
    assert all(type(plot.facet).__name__ == 'facet_null' for plot in plots.values())
    faceted = prepare_pyscenic_auc_by_group(auc, meta, 'celltype', ['R', 'constant'], facet_column='batch')
    plots = plot_pyscenic_auc_by_group(faceted)
    for name, flagged in {'R': ['q'], 'constant': ['q', 'p']}.items():
        plot = plots[name]
        assert type(plot.facet).__name__ == 'facet_wrap' and plot.facet.vars == ['facet_value']
        layers = warning_layers(plot)
        # No pooled annotation: every warning layer is tied to a facet stratum.
        assert len(layers) == 1 and 'facet_value' in layers[0]._data
        assert sorted(layers[0]._data.facet_value.astype(str)) == sorted(flagged)
        plot.draw()
        assert sorted(plot.layout.layout.facet_value.astype(str)) == ['p', 'q']


def test_auc_by_group_facet_validation():
    auc, meta = by_group_inputs()
    for name, data, message in bad_facets(meta):
        with pytest.raises(ValueError, match=message):
            prepare_pyscenic_auc_by_group(auc, data, 'celltype', ['R'], facet_column=name)


# --------------------------------------------------------- sample diagnostics
def stratified_summary():
    cells = [f'c{i}' for i in range(12)]
    auc = pd.DataFrame({'R1': np.linspace(0, 1.1, 12), 'R2': np.linspace(1, .1, 12)}, index=cells)
    meta = pd.DataFrame({'celltype': ['A', 'B'] * 6, 'sample_id': (['s1'] * 2 + ['s2'] * 2) * 3,
                         'batch': ['x'] * 4 + ['y'] * 8}, index=cells)
    parts = []
    for batch in ['y', 'x']:
        cell = meta.batch.eq(batch)
        part = summarize_pyscenic_auc(auc.loc[cell], meta.loc[cell], level='sample')
        part['batch'] = batch
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def test_sample_diagnostics_facet_keys_mean_line_and_panels():
    table = stratified_summary()
    before = table.copy(deep=True)
    with pytest.raises(ValueError, match='unique regulon/group/sample'):
        plot_pyscenic_sample_diagnostics(table)
    plain = plot_pyscenic_sample_diagnostics(table.loc[table.batch.eq('x')])
    assert plain.facet.vars == ['regulon', 'cell_group']
    plot = plot_pyscenic_sample_diagnostics(table, facet_column='batch', regulon_names=['R1'])
    assert plot.facet.vars == ['regulon', 'cell_group', 'facet_value']
    assert plot.data.facet_value.cat.categories.tolist() == ['y', 'x']
    assert (plot.data.facet_value.astype(str) == plot.data.batch).all()
    # As in R, the dashed line inherits the plot data: one hline row per sample point.
    assert plot.layers[0]._data is None
    lines = plot.data.drop_duplicates(['cell_group', 'facet_value'])
    expected = (table.loc[table.regulon.eq('R1')].groupby(['cell_group', 'batch']).mean_auc.mean())
    got = lines.set_index([lines.cell_group.astype(str), lines.facet_value.astype(str)]).group_mean_auc
    got.index.names = ['cell_group', 'batch']
    pd.testing.assert_series_equal(got.sort_index(), expected.sort_index(), check_names=False)
    plot.draw()
    assert len(plot.layout.layout) == 4  # one regulon x two groups x two strata
    assert plot.layout.layout.COL.max() == 4 and plot.layout.layout.ROW.max() == 1  # ncol=4
    assert_frame_equal(table, before)


def test_sample_diagnostics_facet_validation():
    table = stratified_summary()
    for name, data, message in bad_facets(table):
        with pytest.raises(ValueError, match=message):
            plot_pyscenic_sample_diagnostics(data, facet_column=name)
    dup = pd.concat([table, table.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match='unique'):
        plot_pyscenic_sample_diagnostics(dup, facet_column='batch')


# ------------------------------------------------------------- auc ggplot x2
def heatmap_inputs():
    cells = [f'c{i}' for i in range(8)]
    auc = pd.DataFrame({'R1': [0., 1., 2., 3., 4., 5., 6., 7.], 'R2': [1., 0., 1., 0., 2., 0., 1., 3.],
                        'R3': [7., 6., 5., 4., 3., 2., 1., 0.]}, index=cells)
    # Group A never occurs in batch y: that facet_grid column must be dropped.
    meta = pd.DataFrame({'group': ['B', 'A', 'B', 'A', 'B', 'B', 'B', 'A'],
                         'batch': ['x', 'x', 'y', 'x', 'y', 'y', 'x', 'x']}, index=cells).iloc[::-1]
    data = ad.AnnData(np.zeros((8, 1)), obs=meta.copy())
    return auc, meta, data


def prepared_and_plot(facet_column, **kwargs):
    """prepare_pyscenic_auc table and the plot that consumes it."""
    auc, meta, data = heatmap_inputs()
    frame = prepare_pyscenic_auc(auc.T, data, cell_type_column='group', facet_column=facet_column,
                                 row_cluster_k=2, **kwargs)
    return frame, plot_pyscenic_auc(frame)


def test_auc_ggplot_none_facets_by_cell_group():
    frame, b = prepared_and_plot(None)
    assert 'facet_value' not in frame
    assert b.facet.cols == ['cell_group']


def test_auc_ggplot_facet_grid():
    frame, b = prepared_and_plot('batch')
    assert 'facet_grid' in [c.__name__ for c in type(b.facet).__mro__]
    assert b.facet.cols == ['facet_value', 'cell_group'] and b.facet.rows == []
    assert b.facet.free == {'x': True, 'y': False} and b.facet.space == 'free_x'
    # Barcode-aligned labels and R first-appearance levels.
    _, meta, _ = heatmap_inputs()
    assert frame.facet_value.cat.categories.tolist() == ['x', 'y']
    assert frame.facet_value.astype(str).tolist() == meta.batch.reindex(frame.cell_id.astype(object)).tolist()
    b.draw()
    layout = b.layout.layout[['COL', 'facet_value', 'cell_group']].astype(str).reset_index(drop=True)
    assert layout[['facet_value', 'cell_group']].to_numpy().tolist() == [['x', 'B'], ['x', 'A'], ['y', 'B']]
    # Faceting changes neither clustering nor selected rows.
    plain, _ = prepared_and_plot(None)
    assert_frame_equal(frame.drop(columns='facet_value'), plain.native())


def test_auc_ggplot_facet_validation():
    auc, meta, _ = heatmap_inputs()
    for name, bad_meta, message in bad_facets(meta):
        data = ad.AnnData(np.zeros((len(bad_meta), 1)), obs=bad_meta.copy())
        with pytest.raises(ValueError, match=message):
            prepare_pyscenic_auc(auc.T, data, cell_type_column='group', facet_column=name)


# ------------------------------------------------------------ monocle2 trends
def trend_inputs():
    cells = [f'c{i}' for i in range(80)]
    meta = pd.DataFrame({'cell_id': cells, 'Pseudotime': np.tile(np.arange(20.), 4),
                         'State': ['1'] * 40 + ['2'] * 40,
                         'batch': pd.Categorical((['u'] * 20 + ['v'] * 20) * 2, categories=['w', 'v', 'u'])})
    meta.loc[0, 'Pseudotime'] = np.nan
    features = pd.DataFrame({'gene_short_name': ['A', 'B']}, index=['idA', 'idB'])
    expr = pd.DataFrame([np.sin(np.arange(80) / 4.), np.sqrt(np.arange(80.))], index=['idA', 'idB'], columns=cells)
    return expr, meta, features


def test_monocle2_gene_trends_none_facets_gene_only():
    expr, meta, features = trend_inputs()
    result = plot_monocle2_gene_trends(expr, meta, features, ['B', 'A'], ['1', '2'])
    assert result.facet.vars == ['gene'] and 'facet_value' not in result.data


@pytest.mark.parametrize('trend_mode', ['overall', 'by_state'])
@pytest.mark.parametrize('smooth_method', ['loess', 'gam'])
def test_monocle2_gene_trends_facet_gene_by_facet(trend_mode, smooth_method):
    expr, meta, features = trend_inputs()
    before = meta.copy(deep=True)
    plain = plot_monocle2_gene_trends(expr, meta, features, ['B', 'A'], ['1', '2'], trend_mode=trend_mode,
                                      smooth_method=smooth_method, gam_k=5)
    result = plot_monocle2_gene_trends(expr, meta, features, ['B', 'A'], ['1', '2'], trend_mode=trend_mode,
                                       smooth_method=smooth_method, gam_k=5, facet_column='batch')
    plot, df = result, result.data   # the plot itself is returned (R returns the ggplot)
    assert plot.facet.vars == ['gene', 'facet_value']
    assert df.facet_value.cat.categories.tolist() == ['v', 'u']
    lookup = dict(zip(meta.cell_id, meta.batch.astype(str)))
    assert df.facet_value.astype(str).tolist() == df.cell_id.map(lookup).tolist()
    assert_frame_equal(df.drop(columns='facet_value'), plain.data)
    if smooth_method == 'gam':
        curve_layers = [layer for layer in plot.layers if type(layer.geom).__name__ == 'geom_line']
        # Curves are fitted within gene x facet (x state) panels, not pooled across facets.
        for layer in curve_layers:
            keys = layer._data[['gene', 'facet_value']].astype(str).drop_duplicates()
            assert len(keys) == 4
            # The single outline layer holds every State curve (R: one outline layer).
            keys = ['gene', 'facet_value'] + (['state_value'] if trend_mode == 'by_state' else [])
            for key, part in layer._data.groupby(keys, observed=True):
                rows = df.loc[df.gene.eq(key[0]) & df.facet_value.eq(key[1])]
                if trend_mode == 'by_state':
                    rows = rows.loc[rows.state_value.eq(key[2])]
                assert part.Pseudotime.min() == rows.Pseudotime.min()
    plot.draw()
    layout = plot.layout.layout
    assert sorted(zip(layout.gene.astype(str), layout.facet_value.astype(str))) == \
        [('A', 'u'), ('A', 'v'), ('B', 'u'), ('B', 'v')]
    assert_frame_equal(meta, before)


def test_monocle2_gene_trends_facet_validation():
    expr, meta, features = trend_inputs()
    for name, data, message in bad_facets(meta):
        with pytest.raises(ValueError, match=message):
            plot_monocle2_gene_trends(expr, data, features, ['A'], ['1', '2'], facet_column=name)
