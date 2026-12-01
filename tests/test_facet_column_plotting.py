"""facet_column contracts (R facet_column sync) for cell-type percentage, UMAP,
spatial and dotplot plotting entries. Synthetic data only."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from pandas.testing import assert_frame_equal

from sctidy.sc_composition_plotting import (prepare_seurat_cell_type_percentage as prep_pct,
                                     plot_seurat_cell_type_percentage as plot_pct)
from sctidy.sc_embedding_plotting import prepare_seurat_umap as prep_umap, plot_seurat_umap as plot_umap
from sctidy.sc_spatial_plotting import prepare_seurat_spatial as prep_spatial, plot_seurat_spatial as plot_spatial
from sctidy.sc_dotplot import prepare_seurat_dotplot as prep_dot, plot_seurat_dotplot as plot_dot


def n_panels(p):
    try:
        return len(p.draw().axes)
    finally:
        plt.close('all')


def bad_facet_columns(frame):
    """Columns violating the R facet_column label contract."""
    n = len(frame)
    frame = frame.copy()
    frame['f_na'] = ['u'] * (n - 1) + [None]
    frame['f_blank'] = ['u'] * (n - 1) + ['  ']
    frame['f_list'] = [['u']] * n
    return frame


BAD = [('absent', 'name one existing'), ('', 'name one existing'), (3, 'name one existing'),
       ('f_na', 'non-missing, non-blank'), ('f_blank', 'non-missing, non-blank'),
       ('f_list', 'non-missing, non-blank')]


# ---------- cell-type percentage ----------

def pct_meta():
    return pd.DataFrame({'group': ['s1'] * 5 + ['s2'] * 4,
                         'celltype': ['A', 'A', 'B', 'C', 'C', 'A', 'B', 'B', 'C'],
                         'batch': ['b1', 'b2', 'b1', 'b2', 'b1', 'b1', 'b1', 'b1', 'b1']},
                        index=[f'c{i}' for i in range(9)])


def test_cell_type_percentage_facet_table_panels_and_render():
    m = pct_meta(); before = m.copy(deep=True)
    r = prep_pct(m, groupby='group', facet_column='batch')
    t = r['table']
    assert list(t.columns) == ['plot_facet', 'group', 'cell_category', 'n', 'percentage']
    assert r['facet_column'] == 'batch' and r['facet_levels'] == ['b1', 'b2']
    assert t['plot_facet'].cat.categories.tolist() == ['b1', 'b2']
    # b2 holds only s1 cells: groups are completed within each facet, not globally.
    assert t.loc[t['plot_facet'].eq('b2'), 'group'].astype(str).unique().tolist() == ['s1']
    assert len(t) == 9
    np.testing.assert_allclose(t.groupby(['plot_facet', 'group'], observed=True).percentage.sum(), 100)
    b2 = t.loc[t['plot_facet'].eq('b2')]
    assert dict(zip(b2.cell_category.astype(str), b2.n)) == {'A': 1, 'B': 0, 'C': 1}
    assert t.n.sum() == len(m)
    p = plot_pct(r)
    assert type(p.facet).__name__ == 'facet_wrap' and p.facet.vars == ['plot_facet']
    assert n_panels(p) == 2
    # R layer order: bars, boundary segments, labels.
    labels = p.layers[2]._data.label.tolist()
    assert all('%\n(n=' in x for x in labels)
    # Boundary segments stay inside each facet; b2 has a single group, so none.
    lines = p.layers[1]._data
    assert set(lines['plot_facet'].astype(str)) == {'b1'} and len(lines) == 2
    assert_frame_equal(m, before)


def test_cell_type_percentage_facet_categorical_level_order_drops_unused():
    m = pct_meta()
    m['batch'] = pd.Categorical(m.batch, categories=['unused', 'b2', 'b1'])
    r = prep_pct(m, groupby='group', facet_column='batch')
    assert r['facet_levels'] == ['b2', 'b1']
    assert r['table']['plot_facet'].cat.categories.tolist() == ['b2', 'b1']


def test_cell_type_percentage_facet_none_matches_default():
    m = pct_meta()
    a = prep_pct(m, groupby='group')
    b = prep_pct(m, groupby='group', facet_column=None)
    assert set(a) == set(b) == {'table', 'group_levels', 'cell_type_levels'}
    assert_frame_equal(a['table'], b['table'])
    assert 'plot_facet' not in a['table']
    p = plot_pct(a)
    assert type(p.facet).__name__ == 'facet_null'
    assert p.layers[2]._data.label.iloc[0] == '40.0% (n=2)'


@pytest.mark.parametrize('column,message', BAD)
def test_cell_type_percentage_facet_validation_errors(column, message):
    with pytest.raises(ValueError, match=message):
        prep_pct(bad_facet_columns(pct_meta()), groupby='group', facet_column=column)


# ---------- UMAP ----------

def umap_data():
    a = AnnData(np.arange(6, dtype=float)[:, None],
                obs=pd.DataFrame({'celltype': ['10', '2', '2', '2', '10', '10'],
                                  'patient': ['P2', 'P1', 'P2', 'P1', 'P2', 'P1'],
                                  'sample_id': ['o'] * 6,
                                  'score': [2., 0, 1, 5, 3, 1]}, index=list('abcdef')),
                var=pd.DataFrame(index=['gene']))
    a.obsm['X_umap'] = np.array([[0., 0], [1, 2], [2, 1], [3, 4], [4, 3], [5, 5]])
    return a


def test_umap_facet_column_sets_split_and_panels():
    a = umap_data(); obs = a.obs.copy(deep=True)
    r = prep_umap(a, cell_type_column='celltype', facet_column='patient')
    assert r['split_by'] == 'patient' and r['facet_column'] == 'patient'
    assert r['df'].Split.cat.categories.tolist() == ['P2', 'P1']
    np.testing.assert_allclose(r['counts'].groupby('Split', observed=True).percent.sum(), [100, 100])
    p = plot_umap(r)
    assert p.facet.vars == ['Split'] and n_panels(p) == 2
    assert_frame_equal(a.obs, obs)


def test_umap_facet_column_categorical_levels_and_feature_panels():
    a = umap_data()
    a.obs['patient'] = pd.Categorical(a.obs.patient, categories=['P1', 'P9', 'P2'])
    r = prep_umap(a, cell_type_column='celltype', facet_column='patient')
    assert r['df'].Split.cat.categories.tolist() == ['P1', 'P2']
    panels = prep_umap(a, features=['score'], source='obs', facet_column='patient')['feature_panels']
    assert panels['score']['split_by'] == 'patient' and panels['score']['facet_column'] == 'patient'
    # Deliberate deviation: R's multi-feature recursion drops facet_column (first
    # appearance, P2 then P1); Python keeps the categorical levels.
    assert panels['score']['df'].Split.cat.categories.tolist() == ['P1', 'P2']
    a.obs['patient'] = a.obs.patient.astype(str)
    plain = prep_umap(a, features=['score'], source='obs', facet_column='patient')['feature_panels']
    single = prep_umap(a, features='score', source='obs', facet_column='patient')
    # Non-categorical: same rule as the single-feature path (first appearance).
    assert (plain['score']['df'].Split.cat.categories.tolist()
            == single['df'].Split.cat.categories.tolist() == ['P2', 'P1'])


def test_umap_facet_column_split_by_same_column_passes_conflict_raises():
    a = umap_data()
    same = prep_umap(a, cell_type_column='celltype', facet_column='patient', split_by='patient')
    only = prep_umap(a, cell_type_column='celltype', facet_column='patient')
    assert_frame_equal(same['df'], only['df'])
    with pytest.raises(ValueError, match='same column'):
        prep_umap(a, cell_type_column='celltype', facet_column='patient', split_by='celltype')
    with pytest.raises(ValueError, match='same column'):
        prep_umap(a, cell_type_column='celltype', facet_column='patient', split_by=True)
    r = prep_umap(a, cell_type_column='celltype', facet_column='sample_id', split_by=True)
    assert r['split_by'] == 'sample_id'


def test_umap_facet_none_matches_default():
    a = umap_data()
    x = prep_umap(a, cell_type_column='celltype', split_by='patient')
    y = prep_umap(a, cell_type_column='celltype', split_by='patient', facet_column=None)
    assert set(x) == set(y) and 'facet_column' not in x
    for key in ('df', 'counts', 'medians'):
        assert_frame_equal(x[key], y[key])


@pytest.mark.parametrize('column,message', BAD)
def test_umap_facet_validation_errors(column, message):
    a = umap_data(); a.obs = bad_facet_columns(a.obs)
    with pytest.raises(ValueError, match=message):
        prep_umap(a, cell_type_column='celltype', facet_column=column)


# ---------- spatial ----------

def spatial_data():
    obs = pd.DataFrame({'group': pd.Categorical(['b', 'a', 'b', 'a', 'b', 'a'], categories=['a', 'b']),
                        'split': ['s2', 's1', 's2', 's1', 's2', 's1'],
                        'score': [0., 1., 2., 3., 4., 5.]}, index=[f'c{i}' for i in range(6)])
    a = AnnData(np.arange(12, dtype=float).reshape(6, 2), obs=obs, var=pd.DataFrame(index=['g1', 'g2']))
    a.obsm['spatial'] = np.array([[0., 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1]])
    return a


def test_spatial_facet_column_sets_split_and_panels():
    a = spatial_data(); obs = a.obs.copy(deep=True)
    r = prep_spatial(a, coordinate_key='spatial', cell_type_column='group', facet_column='split')
    assert r['split_by'] == 'split' and r['facet_column'] == 'split'
    f = r['panels']['group']['df']
    assert f.Split.cat.categories.tolist() == ['s2', 's1'] and f.valid_split.all() and f.selected.all()
    p = plot_spatial(r, y_direction='up')
    assert p.facet.vars == ['Split'] and n_panels(p) == 2
    c = prep_spatial(a, coordinate_key='spatial', features='score', source='obs', facet_column='group')
    assert c['panels']['score']['df'].Split.cat.categories.tolist() == ['a', 'b']
    assert n_panels(plot_spatial(c, y_direction='down')) == 2
    assert_frame_equal(a.obs, obs)


def test_spatial_facet_column_split_by_same_column_passes_conflict_raises():
    a = spatial_data()
    same = prep_spatial(a, coordinate_key='spatial', cell_type_column='group', facet_column='split', split_by='split')
    assert same['split_by'] == 'split'
    with pytest.raises(ValueError, match='same column'):
        prep_spatial(a, coordinate_key='spatial', cell_type_column='group', facet_column='split', split_by='group')
    with pytest.raises(ValueError, match='same column'):
        prep_spatial(a, coordinate_key='spatial', cell_type_column='group', facet_column='split', split_by=True)


def test_spatial_facet_column_propagates_to_image_mapping():
    a = spatial_data()
    mapping = {'img1': {'library': 's1', 'coordinate_unit': 'um', 'y_direction': 'up'},
               'img2': {'library': 's2', 'coordinate_unit': 'um', 'y_direction': 'up'}}
    r = prep_spatial(a, coordinate_key='spatial', cell_type_column='group', facet_column='group',
                     library_column='split', image_mapping=mapping)
    assert r['split_by'] == 'group' and r['facet_column'] == 'group'
    assert r['panels']['group']['df'].Split.cat.categories.tolist() == ['a', 'b']
    try:
        plot_spatial(r).draw()
    finally:
        plt.close('all')


def test_spatial_facet_none_matches_default():
    a = spatial_data()
    x = prep_spatial(a, coordinate_key='spatial', cell_type_column='group', split_by='split')
    y = prep_spatial(a, coordinate_key='spatial', cell_type_column='group', split_by='split', facet_column=None)
    assert set(x) == set(y) and 'facet_column' not in x
    assert_frame_equal(x['panels']['group']['df'], y['panels']['group']['df'])


@pytest.mark.parametrize('column,message', BAD)
def test_spatial_facet_validation_errors(column, message):
    a = spatial_data(); a.obs = bad_facet_columns(a.obs)
    with pytest.raises(ValueError, match=message):
        prep_spatial(a, coordinate_key='spatial', cell_type_column='group', facet_column=column)


# ---------- dotplot ----------

def dot_data():
    x = np.array([[0., 1., 0.], [2., 1., 0.], [4., 1., 0.], [6., 1., 0.], [8., 1., 0.], [10., 1., 0.]])
    return AnnData(np.log1p(x),
                   obs=pd.DataFrame({'celltype': ['A', 'A', 'B', 'B', 'C', 'C'],
                                     'batch': ['x', 'y', 'x', 'y', 'x', 'x']}, index=list('abcdef')),
                   var=pd.DataFrame(index=['g1', 'constant', 'zero']))


def test_dotplot_facet_combinations_and_global_scaling():
    a = dot_data(); before = a.X.copy()
    t = prep_dot(a, source='X', cell_type_column='celltype', features=['g1', 'constant', 'zero'],
                 facet_column='batch', scale_min=-5, scale_max=5)
    assert list(t.columns[:3]) == ['group', 'plot_facet', 'feature']
    assert t.attrs['facet_column'] == 'batch'
    assert t['plot_facet'].cat.categories.tolist() == ['x', 'y']
    g = t.loc[t.feature.eq('g1')]
    # Observed group x facet combinations only (C has no 'y' cells).
    assert list(zip(g.group.astype(str), g['plot_facet'].astype(str))) == [
        ('A', 'x'), ('A', 'y'), ('B', 'x'), ('B', 'y'), ('C', 'x')]
    np.testing.assert_allclose(g.avg_exp, [0, 2, 4, 6, 9])
    np.testing.assert_allclose(g.pct_exp, [0, 100, 100, 100, 100])
    assert g.n_cells.tolist() == [1, 1, 1, 1, 2]
    v = np.log1p([0, 2, 4, 6, 9])
    np.testing.assert_allclose(g.avg_exp_scaled, (v - v.mean()) / v.std(ddof=1))
    assert t.loc[t.feature.isin(['constant', 'zero']), 'avg_exp_scaled'].isna().all()
    np.testing.assert_array_equal(a.X, before)
    p = plot_dot(t)
    assert type(p.facet).__name__ == 'facet_wrap' and p.facet.vars == ['plot_facet']
    assert n_panels(p) == 2


def test_dotplot_facet_grid_rows_with_feature_panels():
    t = prep_dot(dot_data(), source='X', cell_type_column='celltype',
                 features={'P1': ['g1'], 'P2': ['constant', 'zero']}, facet_column='batch')
    p = plot_dot(t)
    assert type(p.facet).__mro__[1].__name__ == 'facet_grid'
    assert p.facet.rows == ['plot_facet'] and p.facet.cols == ['feature_panel']
    assert p.facet.free['x'] and p.facet.space == 'free_x'
    assert n_panels(p) == 4  # 2 facet rows x 2 feature-panel columns


def test_dotplot_facet_group_order_drops_and_levels():
    a = dot_data()
    a.obs['batch'] = pd.Categorical(a.obs.batch, categories=['y', 'x', 'unused'])
    with pytest.warns(UserWarning, match='drops'):
        t = prep_dot(a, source='X', cell_type_column='celltype', features=['g1'],
                     facet_column='batch', group_order=['C'])
    assert t['plot_facet'].cat.categories.tolist() == ['x']
    assert t.group.astype(str).tolist() == ['C']


def test_dotplot_facet_none_matches_default():
    kw = dict(source='X', cell_type_column='celltype', features={'P1': ['g1'], 'P2': ['constant', 'zero']})
    x = prep_dot(dot_data(), **kw)
    y = prep_dot(dot_data(), facet_column=None, **kw)
    assert_frame_equal(x, y) and x.attrs == y.attrs
    assert 'plot_facet' not in x and 'facet_column' not in x.attrs
    p = plot_dot(x)
    assert p.facet.rows == [] and p.facet.cols == ['feature_panel']


@pytest.mark.parametrize('column,message', BAD)
def test_dotplot_facet_validation_errors(column, message):
    a = dot_data(); a.obs = bad_facet_columns(a.obs)
    with pytest.raises(ValueError, match=message):
        prep_dot(a, source='X', cell_type_column='celltype', features=['g1'], facet_column=column)
