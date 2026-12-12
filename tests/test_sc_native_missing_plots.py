"""Synthetic-only tests for native overlay and cell-level AUC plotting."""
import json
from pathlib import Path
import tomllib

from tests import _package

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from sctidy.core.tidy_object import sctidy_object
from sctidy.clustering.clustree_plotting import prepare_clustree_overlay, plot_clustree_overlay
from sctidy.regulon.auc_plotting import prepare_pyscenic_auc, plot_pyscenic_auc


def test_public_inventory_and_packaging():
    from scripts.source_inventory import inventory
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / 'docs/api_manifest.json').read_text())
    # Modules ship inside the sctidy package (packages.find include sctidy*).
    assert tomllib.loads((root / 'pyproject.toml').read_text())['tool']['setuptools']['packages']['find']['include'] == ['sctidy*']
    modules = {_package.module_name(p) for p in _package.source_files()}
    actual = inventory()
    for name in ('clustering.clustree_plotting', 'regulon.auc_plotting'):
        assert manifest[name] == actual[name]
        assert name in modules


@pytest.fixture
def data():
    a = ad.AnnData(np.zeros((4, 2)), obs=pd.DataFrame({
        'r0_2': [0, 0, 1, 1], 'r1_0': ['a', 'b', 'b', 'b'],
        'r0_5': ['x', 'x', 'y', 'y'], 'rnotes': ['n']*4,
        'group': pd.Categorical(['B', 'A', 'B', 'A'], categories=['A', 'B', 'unused']),
        'library': ['one']*4}, index=['c1', 'c2', 'c3', 'c4']))
    a.obsm['X_umap'] = np.array([[0., 0.], [2., 0.], [0., 2.], [2., 2.]])
    return a


@pytest.fixture
def auc():
    return pd.DataFrame([[0., 2., 4., 6.], [0., 0., 0., 0.], [6., 4., 2., 0.]],
                        index=['R1', 'R0', 'R2'], columns=['c1', 'c2', 'c3', 'c4'])


def test_overlay_numeric_order_means_and_incoming(data):
    result = prepare_clustree_overlay(sctidy_object(data), prefix='r', library_column='library')
    assert result['resolutions'].resolution.tolist() == [.2, .5, 1.]
    nodes = result['nodes']
    np.testing.assert_allclose(nodes.iloc[0][['x', 'y']].to_numpy(dtype=float), [1., 0.])
    assert nodes.iloc[0].cluster == 0
    edges = result['edges']
    np.testing.assert_allclose(edges.groupby('target').incoming_proportion.sum(), 1.)
    assert sorted(edges.loc[edges.resolution.eq(1.), 'incoming_proportion']) == [1/3, 2/3, 1.]
    assert edges.n.sum() == 8


def test_overlay_plot_stretch_filter_and_immutability(data):
    from plotnine import ggplot
    before = data.copy()
    result = prepare_clustree_overlay(data, prefix='r')
    plot = plot_clustree_overlay(result, stretch=False, prop_filter=.8)
    assert isinstance(plot, ggplot)
    assert isinstance(plot_clustree_overlay(result, stretch=True), ggplot)
    with pytest.raises(TypeError, match='prepare_clustree_overlay'):
        plot_clustree_overlay(data)
    with pytest.raises(ValueError, match="use reduction='umap'"):
        prepare_clustree_overlay(data, prefix='r', reduction='X_umap')
    method = sctidy_object(data).plot_clustree_overlay(prefix='r', stretch=False, prop_filter=.8)
    assert len(method.layers) == len(plot.layers)
    # R clustree layer order: background, then per resolution (highest first) nodes + incoming
    # edges; drawn edges satisfy the strict incoming_proportion > prop_filter.
    segments = [l._data for l in plot.layers if type(l.geom).__name__ == 'geom_segment']
    assert len(segments) == 3 and len(segments[-1]) == 0
    drawn = pd.concat(segments)
    assert 0 < len(drawn) < len(result['edges']) and (drawn.incoming_proportion > .8).all()
    fig = plot.draw()
    import matplotlib.pyplot as plt
    plt.close(fig)
    assert_frame_equal(data.obs, before.obs)
    np.testing.assert_array_equal(data.X, before.X)
    np.testing.assert_array_equal(data.obsm['X_umap'], before.obsm['X_umap'])


@pytest.mark.parametrize('kwargs', [dict(prop_filter=-1), dict(point_alpha=2),
    dict(stretch='yes'), dict(point_size=0), dict(node_size_range=(5, 1))])
def test_overlay_bad_plot_parameters(data, kwargs):
    with pytest.raises((ValueError, TypeError)):
        plot_clustree_overlay(prepare_clustree_overlay(data, prefix='r'), **kwargs)


@pytest.mark.parametrize('kwargs', [dict(components=(0, 0)), dict(prefix='absent'),
    dict(library_column='absent'), dict(reduction='UMAP')])
def test_overlay_bad_prepare_parameters(data, kwargs):
    with pytest.raises((ValueError, TypeError, KeyError)):
        prepare_clustree_overlay(data, prefix=kwargs.pop('prefix', 'r'), **kwargs)


def test_overlay_reject_missing_duplicate_multi_library(data):
    data.obs.loc['c1', 'r0_2'] = np.nan
    with pytest.raises(ValueError, match='missing'):
        prepare_clustree_overlay(data, prefix='r')
    data.obs.loc['c1', 'r0_2'] = 0
    data.obs['r0_20'] = data.obs['r0_2']
    with pytest.raises(ValueError, match='unique'):
        prepare_clustree_overlay(data, prefix='r')
    del data.obs['r0_20']
    data.obs.loc['c1', 'library'] = 'two'
    with pytest.raises(ValueError, match='one nonmissing library'):
        prepare_clustree_overlay(data, prefix='r', library_column='library')


def test_auc_orientation_alias_groups_and_raw_zero(data, auc):
    original = auc.copy(deep=True)
    a = prepare_pyscenic_auc({'auc_matrix': auc}, data, cell_type_column='group',
                            cluster_rows=False, scale_rows=False, group_order=['B'])
    b = prepare_pyscenic_auc({'auc_mtx': auc.T}, sctidy_object(data), cell_type_column='group',
                            cluster_rows=False, scale_rows=False, group_order=['B'])
    assert_frame_equal(a, b)
    assert a.attrs['cell_order'] == ['c1', 'c3', 'c2', 'c4']
    assert a.cell_group.cat.categories.tolist() == ['B', 'A']
    assert a.cluster.isna().all()
    assert a.loc[a.regulon.eq('R0'), 'auc_score'].eq(0).all()
    assert len(a) == 12
    assert_frame_equal(auc, original)


def test_auc_na_and_zero_standardization(data, auc):
    auc.loc['R1', 'c1'] = np.nan
    out = prepare_pyscenic_auc(auc, data, cell_type_column='group', cluster_rows=False)
    row = out.loc[out.regulon.eq('R1')].set_index('cell_id')
    assert np.isnan(row.loc['c1', 'auc_score'])
    assert np.isnan(row.loc['c1', 'auc_raw'])
    assert row.loc['c2', 'auc_score'] == -1.
    assert row.loc['c3', 'auc_score'] == 0.
    assert out.loc[out.regulon.eq('R0'), 'auc_score'].eq(0).all()
    with pytest.raises(ValueError, match='complete finite'):
        prepare_pyscenic_auc(auc, data, cell_type_column='group')
    auc.loc['R2'] = np.nan
    out = prepare_pyscenic_auc(auc, data, cell_type_column='group', cluster_rows=False)
    assert out.loc[out.regulon.eq('R2'), 'auc_score'].isna().all()


def test_auc_clustering_filter_legend_and_plot(data, auc):
    from plotnine import ggplot
    before = data.copy()
    prepared = prepare_pyscenic_auc(auc, data, cell_type_column='group', row_cluster_k=2,
                                    cluster_number=1)
    first = {'df': prepared, 'plot': plot_pyscenic_auc(prepared, legend_limits=(-.1, .1))}
    second_df = prepare_pyscenic_auc(auc, data, cell_type_column='group', row_cluster_k=2)
    second = {'df': second_df, 'plot': plot_pyscenic_auc(second_df, legend_limits=None)}
    assert isinstance(first['plot'], ggplot)
    with pytest.raises(TypeError, match='prepare_pyscenic_auc'):
        plot_pyscenic_auc(auc)
    assert len(first['df']) == 12
    assert first['df'].cluster.nunique() == 2
    assert first['plot'].data.cluster.eq(1).all()
    assert first['df'].auc_score.abs().max() > .1
    assert_frame_equal(first['df'].drop(columns='selected'), second['df'].drop(columns='selected'))
    assert first['df'].drop_duplicates('regulon').cluster.tolist()[0] == 1
    fig = first['plot'].draw()
    import matplotlib.pyplot as plt
    plt.close(fig)
    assert_frame_equal(data.obs, before.obs)
    np.testing.assert_array_equal(data.X, before.X)


def test_auc_selection_stable_sd_explicit_order_singleton(data, auc):
    out = prepare_pyscenic_auc(auc, data, cell_type_column='group', top_n=2,
                               cluster_rows=False, scale_rows=False)
    assert out.regulon.unique().tolist() == ['R1', 'R2']
    out = prepare_pyscenic_auc(auc, data, cell_type_column='group', regulon_names=['R0', 'R1'],
                               top_n=1, cluster_rows=False)
    assert out.regulon.unique().tolist() == ['R0', 'R1']
    out = prepare_pyscenic_auc(auc.loc[['R0']], data, cell_type_column='group', row_cluster_k=1)
    assert out.cluster.eq(1).all()
    assert out.auc_score.eq(0).all()
    with pytest.raises(ValueError, match='exceeds'):
        prepare_pyscenic_auc(auc.loc[['R0']], data, cell_type_column='group')


@pytest.mark.parametrize('kwargs', [dict(top_n=0), dict(top_n=True), dict(scale_rows='yes'),
    dict(cluster_rows=False, cluster_number=1), dict(row_cluster_k=4), dict(cluster_number=3),
    dict(max_plot_entries=11), dict(max_plot_entries=11, cluster_number=1),
    dict(regulon_names=['missing']), dict(regulon_names=['R1', 'R1']),
    dict(row_distance_method='cosine'), dict(row_hclust_method='ward.D2'),
    dict(group_order=['A', 'A'])])
def test_auc_bad_prepare_parameters(data, auc, kwargs):
    with pytest.raises((ValueError, TypeError)):
        prepare_pyscenic_auc(auc, data, cell_type_column='group', **kwargs)


@pytest.mark.parametrize('kwargs', [dict(legend_limits=(1, 1)), dict(color_palette='Dark3'),
    dict(color_palette=['red']), dict(color_palette=['red', 'notacolour']),
    dict(show_row_names='yes')])
def test_auc_bad_plot_parameters(data, auc, kwargs):
    prepared = prepare_pyscenic_auc(auc, data, cell_type_column='group', row_cluster_k=2)
    with pytest.raises((ValueError, TypeError)):
        plot_pyscenic_auc(prepared, **kwargs)


def test_auc_input_rejections_and_intersection(data, auc):
    with pytest.raises(ValueError, match='conflict'):
        prepare_pyscenic_auc({'auc_matrix': auc, 'auc_mtx': auc+1}, data, cell_type_column='group')
    ambiguous = auc.rename(index={'R1': 'c1'})
    with pytest.raises(ValueError, match='orientation'):
        prepare_pyscenic_auc(ambiguous, data, cell_type_column='group')
    with pytest.raises(ValueError, match='orientation'):
        prepare_pyscenic_auc(auc.rename(columns=lambda c: 'absent'+c), data, cell_type_column='group')
    with pytest.raises(ValueError):
        prepare_pyscenic_auc(auc.rename(index={'R1': 'R0'}), data, cell_type_column='group')
    bad = auc.copy()
    bad.iloc[0, 0] = np.inf
    with pytest.raises(ValueError, match='infinite'):
        prepare_pyscenic_auc(bad, data, cell_type_column='group')
    subset = auc[['c3', 'c1']].copy()
    subset['unmatched'] = 1.
    out = prepare_pyscenic_auc(subset, data, cell_type_column='group', row_cluster_k=1)
    assert out.attrs['cell_order'] == ['c3', 'c1']
    data.obs['group'] = data.obs.group.astype(object)
    data.obs.loc['c3', 'group'] = None
    with pytest.warns(UserWarning, match='lack'):
        out = prepare_pyscenic_auc(subset, data, cell_type_column='group', row_cluster_k=1)
    assert out.cell_id.unique().tolist() == ['c1']
