"""Latest mutation API contracts on bounded synthetic native objects."""
import inspect
import numpy as np
import pandas as pd
import pytest
from sctidy.core import single_cell as s
from sctidy.pp import scanpy_workflow as w
from sctidy.pp import dimensionality as d
from sctidy.clustering import graph_clusters as gc
from tests.pp.test_scanpy_workflow import fixture
from sctidy.core.tidy_object import sctidy_object

CASES = [
    (s.set_metadata, lambda a: dict(table=pd.DataFrame({'obs_id': a.obs_names, 'new': 1}))),
    (s.map_annotations, lambda a: dict(groupby='group', mapping={'a': 'A'}, column='new')),
    (s.transfer_annotations, lambda a: dict(child=a, columns=['group'] , overwrite=True)),
    (w.normalize_log1p, lambda a: dict(source='layer:counts')),
    (w.mark_low_expression, lambda a: dict(source='layer:counts')),
    (w.scale_data, lambda a: dict(source='layer:counts', allow_dense=True)),
    (w.select_highly_variable, lambda a: dict(source='layer:counts', route='scanpy', n_top_genes=3)),
    (d.run_pca, lambda a: dict(source='layer:counts', n_comps=2)),
    (d.build_neighbors, lambda a: dict(route='scanpy', reduction='rep', n_neighbors=3, key_added='contract_neighbors')),
    (d.run_scanpy_umap, lambda a: dict(neighbors_key='neighbors')),
    (gc._cluster_leiden, lambda a: dict(neighbors_key='neighbors')),
    (gc.find_clusters, lambda a: dict(route='scanpy', graph_key='neighbors', resolutions=[0.5, 1.])),
]


def prepared():
    a = fixture()
    a.obs['group'] = 'a'
    a.obsm['rep'] = np.random.default_rng(32).normal(size=(a.n_obs, 3))
    d.build_neighbors(a, route='scanpy', reduction='rep', n_neighbors=3, inplace=True)
    return a


@pytest.mark.parametrize('func,options', CASES, ids=[f.__name__ for f, _ in CASES])
def test_latest_contract(func, options):
    assert inspect.signature(func).parameters['inplace'].default is False
    assert 'copy' not in inspect.signature(func).parameters
    a = prepared()
    before = a.copy()
    kw = options(a)
    for legacy in (True, False, None):
        with pytest.raises(TypeError, match='copy'):
            func(a, **kw, copy=legacy)
    for invalid in (None, 1, 'yes'):
        with pytest.raises((TypeError, ValueError), match='inplace'):
            func(a, **kw, inplace=invalid)
    pd.testing.assert_frame_equal(a.obs, before.obs)
    np.testing.assert_array_equal(a.layers['counts'].toarray(), before.layers['counts'].toarray())
    result = func(a, **kw)
    assert result is not a
    pd.testing.assert_frame_equal(a.obs, before.obs)
    result.obs['nested'].iloc[0]['v'].append(-1)
    assert a.obs['nested'].iloc[0] == before.obs['nested'].iloc[0]
    assert func(a, **kw, inplace=np.bool_(True)) is a
    view = before[:].view() if hasattr(before, 'view') else before[:]
    with pytest.raises(ValueError, match='view'):
        func(view, **options(view), inplace=True)
    assert func(view, **options(view)) is not view


def test_facade_copy_and_identity():
    a = prepared()
    obj = sctidy_object(a)
    result = obj.normalize_log1p(source='layer:counts')
    assert result is not obj and result.adata is not a
    assert obj.normalize_log1p(source='layer:counts', inplace=True) is obj
    with pytest.raises(TypeError):
        obj.run_pca(source='layer:counts', copy=True)
