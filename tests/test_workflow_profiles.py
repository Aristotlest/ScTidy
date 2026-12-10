"""Workflow profiles (set_workflow): route arguments left None follow the object's workflow."""
import json

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

from sctidy.dimensionality import build_neighbors, find_clusters, run_pca
from sctidy.history import get_history, methods_text
from sctidy.sc_markers import find_all_markers
from sctidy.sc_tidy_dict import sctidy_dict
from sctidy.sc_tidy_object import sctidy_object
from sctidy.sc_workflow import get_workflow, run_samples_integration, set_workflow
from sctidy.scanpy_workflow import normalize_log1p, scale_data, select_highly_variable


def _counts(n_obs=90, n_vars=40, seed=0):
    rng = np.random.default_rng(seed)
    a = ad.AnnData(sp.csr_matrix(rng.poisson(1.0, (n_obs, n_vars)).astype(np.float32)))
    a.obs_names = [f'c{i}' for i in range(n_obs)]
    a.var_names = [f'g{i}' for i in range(n_vars)]
    a.layers['counts'] = a.X.copy()
    return a


@pytest.fixture(scope='module')
def embedded():
    a = normalize_log1p(_counts(), source='layer:counts', flavor='seurat')
    a = scale_data(a, source='layer:lognorm', allow_dense=True, flavor='seurat')
    return run_pca(a, source='layer:scaled', n_comps=8)


def _defaults(adata, function):
    history = get_history(adata)
    row = history[history['function'] == function].iloc[-1]
    value = row['defaults']
    return json.loads(value) if isinstance(value, str) else dict(value)


def _label_columns(adata):
    return [c for c in adata.obs.columns if '_res_' in c]


def test_without_a_workflow_the_sctidy_profile_applies(embedded):
    assert get_workflow(embedded) == 'sctidy'
    a = build_neighbors(embedded, reduction='pca', dims=8)
    a = find_clusters(a, resolutions=[0.5])
    assert _label_columns(a) == ['seurat_leiden_igraph_res_0_5']
    recorded = _defaults(a, 'find_clusters')
    assert recorded['workflow'] == 'sctidy'
    assert (recorded['method'], recorded['cluster_method'], recorded['leiden_method']) == \
        ('seurat', 'leiden', 'igraph')


def test_seurat_default_profile_uses_seurat_findclusters_defaults(embedded):
    a = set_workflow(embedded, 'seurat_default')
    a = find_clusters(build_neighbors(a, reduction='pca', dims=8), resolutions=[0.5])
    assert _label_columns(a) == ['seurat_louvain_res_0_5']
    recorded = _defaults(a, 'find_clusters')
    assert (recorded['workflow'], recorded['cluster_method']) == ('seurat_default', 'louvain')
    assert recorded.get('leiden_method') is None


def test_seurat_default_profile_runs_leiden_with_leidenbase(embedded):
    pytest.importorskip('leidenalg')
    a = set_workflow(embedded, 'seurat_default')
    a = find_clusters(build_neighbors(a, reduction='pca', dims=8), cluster_method='leiden',
                      resolutions=[0.5])
    assert _label_columns(a) == ['seurat_leiden_res_0_5']
    assert _defaults(a, 'find_clusters')['leiden_method'] == 'leidenbase'


def test_scanpy_default_profile_routes_every_step_to_scanpy():
    a = set_workflow(_counts(), 'scanpy_default')
    a = normalize_log1p(a, source='layer:counts')
    a = select_highly_variable(a, source='layer:lognorm', n_top_genes=20)
    a = scale_data(a, source='layer:lognorm', allow_dense=True)
    a = run_pca(a, source='layer:scaled', n_comps=8)
    a = find_clusters(build_neighbors(a, reduction='pca', dims=8), resolutions=[0.5])
    assert _label_columns(a) == ['scanpy_leiden_res_0_5']
    for function, parameter in (('normalize_log1p', 'flavor'), ('select_highly_variable', 'flavor'),
                                ('scale_data', 'flavor'), ('build_neighbors', 'method'),
                                ('find_clusters', 'method')):
        recorded = _defaults(a, function)
        assert (recorded[parameter], recorded['workflow']) == ('scanpy', 'scanpy_default'), function
    markers = find_all_markers(a, source='layer:lognorm', groupby='scanpy_leiden_res_0_5')
    assert markers.attrs['method'] == 'scanpy'


def test_explicit_arguments_win_over_the_profile(embedded):
    a = set_workflow(embedded, 'scanpy_default')
    a = build_neighbors(a, method='seurat', reduction='pca', dims=8)
    # A Seurat route under a Scanpy profile takes the 'sctidy' clustering choice.
    b = find_clusters(a, method='seurat', resolutions=[0.5])
    assert _label_columns(b) == ['seurat_leiden_igraph_res_0_5']
    c = find_clusters(a, method='seurat', cluster_method='louvain', resolutions=[0.5])
    assert _label_columns(c) == ['seurat_louvain_res_0_5']
    assert 'workflow' not in _defaults(
        find_clusters(a, method='seurat', cluster_method='louvain', resolutions=[0.6]), 'find_clusters')


def test_hvg_batch_combine_follows_flavor():
    a = set_workflow(_counts(), 'scanpy_default')
    a.obs['batch'] = np.where(np.arange(a.n_obs) % 2, 'b1', 'b2')
    a = normalize_log1p(a, source='layer:counts')
    a = select_highly_variable(a, source='layer:lognorm', n_top_genes=20, batch_column='batch')
    assert _defaults(a, 'select_highly_variable')['batch_combine'] == 'scanpy'


def test_set_workflow_copies_unless_inplace_and_validates():
    a = _counts()
    b = set_workflow(a, 'seurat_default')
    assert get_workflow(a) == 'sctidy' and get_workflow(b) == 'seurat_default'
    assert b.uns['sctidy']['defaults']['workflow'] == 'seurat_default'
    assert set_workflow(a, 'scanpy_default', inplace=True) is a
    assert get_workflow(a) == 'scanpy_default'
    obj = sctidy_object(_counts())
    out = obj.set_workflow('seurat_default')
    assert isinstance(out, sctidy_object) and out.get_workflow() == 'seurat_default'
    assert obj.get_workflow() == 'sctidy'
    with pytest.raises(ValueError, match='workflow must be one of'):
        set_workflow(a, 'seurat')
    a.uns['sctidy']['defaults']['workflow'] = 'unknown'
    with pytest.raises(ValueError, match='workflow must be one of'):
        normalize_log1p(a, source='layer:counts')


def test_sample_mapping_workflow_reaches_the_merged_object():
    samples = sctidy_dict(s1=_counts(seed=1), s2=_counts(seed=2))
    chosen = samples.set_workflow('seurat_default')
    assert isinstance(chosen, sctidy_dict)
    assert chosen.get_workflow() == 'seurat_default' and samples.get_workflow() == 'sctidy'
    assert all(isinstance(v, sctidy_object) for v in chosen.values())
    from sctidy.sc_workflow import _merge_samples
    merged = _merge_samples(chosen, 'sample_id')
    assert get_workflow(merged) == 'seurat_default'
    mixed = {'s1': set_workflow(_counts(seed=1), 'scanpy_default'), 's2': _counts(seed=2)}
    with pytest.raises(ValueError, match='different workflows'):
        get_workflow(mixed)
    with pytest.raises(ValueError, match='different workflows'):
        run_samples_integration(mixed, source='layer:counts')


def test_methods_text_names_the_workflow(embedded):
    a = set_workflow(embedded, 'seurat_default')
    a = find_clusters(build_neighbors(a, reduction='pca', dims=8), resolutions=[0.5])
    text = methods_text(a)
    assert "followed the scTidy workflow 'seurat_default'" in text
    assert 'set_workflow' not in text
