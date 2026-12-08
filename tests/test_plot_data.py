"""prepare_*(...).plot_*(): typed plot data, object methods and unchanged native results."""
import importlib
import inspect
import pickle

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sctidy import sctidy_dict, sctidy_object
from sctidy import plot_data as pdm
from sctidy.plot_data import sctidy_plot_dict, sctidy_plot_table
from sctidy.sc_composition_plotting import prepare_seurat_cell_type_percentage
from sctidy.sc_dotplot import plot_dotplot, prepare_seurat_dotplot
from sctidy.sc_embedding_plotting import plot_umap, prepare_seurat_umap
from sctidy.sc_qc_plotting import prepare_qc_plots


@pytest.fixture
def adata():
    rng = np.random.default_rng(0)
    x = sp.csr_matrix(rng.poisson(1, (60, 5)).astype(float))
    obs = pd.DataFrame({'cl': pd.Categorical(rng.choice(['a', 'b'], 60)),
                        'sample_id': rng.choice(['s1', 's2'], 60),
                        'nCount_RNA': rng.integers(100, 200, 60),
                        'nFeature_RNA': rng.integers(50, 90, 60), 'pct_mt': rng.random(60)},
                       index=[f'c{i}' for i in range(60)])
    a = ad.AnnData(x, obs=obs, var=pd.DataFrame(index=list('ABCDE')))
    a.layers['lognorm'] = x.copy()
    a.obsm['X_umap'] = rng.normal(size=(60, 2))
    return a


def test_every_registered_plot_function_exists_and_takes_the_prepared_data():
    for prepared_by, paths in pdm._PLOTS.items():
        modules = {p.rsplit('.', 1)[0] for p in paths}
        assert any(hasattr(importlib.import_module(f'sctidy.{m}'), prepared_by) for m in modules), \
            prepared_by
        for path in paths:
            module, name = path.rsplit('.', 1)
            function = getattr(importlib.import_module(f'sctidy.{module}'), name)
            first = next(iter(inspect.signature(function).parameters.values()))
            assert first.kind in (first.POSITIONAL_ONLY, first.POSITIONAL_OR_KEYWORD), path
            assert hasattr(sctidy_plot_dict, name) and hasattr(sctidy_plot_table, name)


def test_every_prepare_function_is_decorated():
    for prepared_by, paths in pdm._PLOTS.items():
        found = [getattr(importlib.import_module(f'sctidy.{p.rsplit(".", 1)[0]}'), prepared_by, None)
                 for p in paths]
        found = [f for f in found if f is not None]
        assert found and all(getattr(f, '_plot_data', False) for f in found), prepared_by


def test_dict_result_chains_and_matches_the_function_form(adata):
    umap = prepare_seurat_umap(adata, cell_type_column='cl')
    assert type(umap) is sctidy_plot_dict and isinstance(umap, sctidy_dict)
    assert umap.prepared_by == 'prepare_seurat_umap' and umap.plot_functions == ('plot_umap',)
    assert type(umap.native()) is dict and umap.native().keys() == umap.keys()
    assert umap.plot_umap().data.equals(plot_umap(umap.native()).data)
    assert not hasattr(umap, 'plot')


def test_table_result_chains_keeps_values_and_degrades_on_selection(adata):
    dots = prepare_seurat_dotplot(adata, source='layer:lognorm', cell_type_column='cl',
                                  features=['A', 'B'])
    assert type(dots) is sctidy_plot_table and isinstance(dots, pd.DataFrame)
    assert dots.type == 'sctidy_plot_table'
    native = dots.native()
    assert type(native) is pd.DataFrame
    pd.testing.assert_frame_equal(native, pd.DataFrame(dots))
    assert type(dots[['group']]) is pd.DataFrame and type(dots.copy()) is pd.DataFrame
    assert dots.plot_dotplot().data.equals(plot_dotplot(native).data)

def test_table_keeps_the_pandas_plot_accessor(adata):
    from pandas.plotting import PlotAccessor
    dots = prepare_seurat_dotplot(adata, source='layer:lognorm', cell_type_column='cl',
                                  features=['A', 'B'])
    assert type(dots.plot) is PlotAccessor
    ax = dots.plot.scatter(x='avg_exp_scaled', y='pct_exp')
    assert type(ax).__name__ == 'Axes'


def test_wrong_plot_method_names_the_right_one(adata):
    umap = prepare_seurat_umap(adata, cell_type_column='cl')
    with pytest.raises(TypeError, match=r'plot_dotplot does not draw the result of '
                                        r'prepare_seurat_umap; use \.plot_umap\(\)'):
        umap.plot_dotplot()


def test_several_plot_functions_default_first(adata):
    qc = prepare_qc_plots(adata.obs)
    assert qc.plot_functions == ('plot_qc_metrics', 'plot_qc_scatter')
    qc.plot_qc_metrics()
    qc.plot_qc_scatter()


def test_feature_panels_chain(adata):
    panels = prepare_seurat_umap(adata, features=['A', 'B'], source='layer:lognorm')
    assert type(panels) is sctidy_plot_dict
    panels.plot_umap()


def test_object_methods_return_plot_data_with_the_function_values(adata):
    obj = sctidy_object(adata)
    umap = obj.prepare_seurat_umap(cell_type_column='cl')
    assert type(umap) is sctidy_plot_dict
    pd.testing.assert_frame_equal(umap['df'], prepare_seurat_umap(adata, cell_type_column='cl')['df'])
    dots = obj.prepare_seurat_dotplot(source='layer:lognorm', cell_type_column='cl', features=['A'])
    assert type(dots) is sctidy_plot_table
    violin = obj.prepare_seurat_violin(source='layer:lognorm', features=['A'], groupby='cl')
    assert type(violin) is sctidy_plot_table
    violin.plot_seurat_violin()
    share = obj.prepare_seurat_cell_type_percentage('sample_id', 'cl')
    assert type(share) is sctidy_plot_dict
    expected = prepare_seurat_cell_type_percentage(adata.obs, 'sample_id', 'cl')
    pd.testing.assert_frame_equal(share['table'], expected['table'])
    share.plot_cell_type_percentage()


def test_internal_calls_receive_native_results(adata):
    # sc_qc_filter and nested feature panels call prepare_* from inside the package
    from sctidy import sc_embedding_plotting as emb
    panels = emb.prepare_seurat_umap(adata, features=['A', 'B'], source='layer:lognorm')
    assert all(type(v) is not sctidy_plot_dict for v in panels['feature_panels'].values())
    assert pdm._make_plot_data([1], 'prepare_seurat_umap') == [1]


def test_pickle_round_trip(adata):
    umap = prepare_seurat_umap(adata, cell_type_column='cl')
    dots = prepare_seurat_dotplot(adata, source='layer:lognorm', cell_type_column='cl', features=['A'])
    for value in (umap, dots):
        back = pickle.loads(pickle.dumps(value))
        assert type(back) is type(value) and back.prepared_by == value.prepared_by


def test_unknown_prepare_name_rejected():
    with pytest.raises(ValueError, match='unknown prepare function'):
        sctidy_plot_dict({}, prepared_by='prepare_nothing')
