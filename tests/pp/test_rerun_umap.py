"""rerun_umap: recompute an existing UMAP from its recorded call, changing only the seed."""
import warnings

import anndata as ad
import numpy as np
import pytest

from sctidy.core.history import methods_text
from sctidy.core.tidy_dict import sctidy_dict
from sctidy.core.tidy_object import sctidy_object
from sctidy.workflows.samples_workflow import rerun_umap

warnings.filterwarnings('ignore', message='Tensorflow not installed')


def _adata(n_per=50, seed=0):
    rng = np.random.default_rng(seed)
    x = np.vstack([c + rng.normal(0, 1, (n_per, 10)) for c in rng.normal(0, 6, (3, 10))])
    return ad.AnnData(np.zeros((len(x), 3)), obsm={'X_pca': x})


def _clustered(method, seed=42):
    return sctidy_object(_adata()).run_samples_clustering(
        route=method, reduction='pca', dims=10, resolutions=[0.5], random_seed=seed)


@pytest.mark.parametrize('method', ['seurat', 'scanpy'])
def test_rerun_reproduces_and_a_new_seed_matches_a_full_rerun(method):
    obj = _clustered(method)
    labels = [c for c in obj.obs if '_res_' in c]
    np.testing.assert_array_equal(obj.rerun_umap().obsm['X_umap'], obj.obsm['X_umap'])
    moved = obj.rerun_umap(random_seed=7, key_added='umap_seed7')
    assert 'umap_seed7' not in obj.obsm and 'X_umap_seed7' not in obj.obsm
    np.testing.assert_array_equal(moved.obsm['X_umap'], obj.obsm['X_umap'])
    np.testing.assert_array_equal(moved.obsm['X_umap_seed7'], _clustered(method, seed=7).obsm['X_umap'])
    assert not np.allclose(moved.obsm['X_umap_seed7'], obj.obsm['X_umap'])
    for column in labels:
        assert moved.obs[column].equals(obj.obs[column])
    record = moved.uns['sctidy']['workflows']['rerun_umap']
    assert (record['route'], record['source'], record['key_added']) == (method, 'run_samples_clustering',
                                                                        'umap_seed7')
    assert record['arguments']['random_seed'] == 7
    # A rerun of a rerun follows the chain back to the clustering call.
    np.testing.assert_array_equal(moved.rerun_umap(umap_key='umap_seed7').obsm['X_umap_seed7'],
                                  moved.obsm['X_umap_seed7'])
    assert 'UMAP embedding was recomputed' in methods_text(moved)


def test_rerun_of_run_seurat_and_run_scanpy_umap_calls():
    from sctidy.pp.dimensionality import build_neighbors, run_scanpy_umap
    from sctidy.pp.snn_graph import run_seurat_umap
    a = run_seurat_umap(_adata(), reduction='pca', dims=8, min_dist=0.2, reduction_name='u8')
    out = rerun_umap(a, umap_key='u8', random_seed=5)
    assert isinstance(out, ad.AnnData) and 'X_u8' in a.obsm
    np.testing.assert_array_equal(
        out.obsm['X_u8'],
        run_seurat_umap(_adata(), reduction='pca', dims=8, min_dist=0.2, random_seed=5,
                        reduction_name='u8').obsm['X_u8'])
    g = build_neighbors(_adata(), route='scanpy', reduction='pca', dims=10)
    s = run_scanpy_umap(g, neighbors_key='neighbors', spread=1.5, random_seed=1)
    out = rerun_umap(s, random_seed=2, min_dist=0.1)
    np.testing.assert_array_equal(
        out.obsm['X_umap'],
        run_scanpy_umap(g, neighbors_key='neighbors', spread=1.5, min_dist=0.1, random_seed=2).obsm['X_umap'])


def test_rerun_refuses_unrecorded_replaced_or_foreign_umaps():
    a = _adata()
    a.obsm['X_umap'] = np.zeros((a.n_obs, 2))
    with pytest.raises(ValueError, match='no recorded scTidy call wrote'):
        rerun_umap(a)
    with pytest.raises(ValueError, match="obsm\\['X_other'\\] not found"):
        rerun_umap(a, umap_key='other')
    with pytest.raises(ValueError, match="without the 'X_' prefix"):
        rerun_umap(a, umap_key='X_umap')
    from sctidy.pp.dimensionality import build_neighbors
    regraphed = build_neighbors(_clustered('scanpy').adata, route='scanpy', reduction='pca', dims=5,
                                overwrite=True)
    with pytest.raises(ValueError, match="graph 'neighbors' may have changed"):
        rerun_umap(regraphed)
    obj = _clustered('seurat')
    obj.obs['batch'] = np.where(np.arange(obj.n_obs) % 2, 'b1', 'b2')
    harmonised = obj.run_harmony(batch_column='batch', reduction='pca', key_added='X_pca_harmony',
                                 n_clusters=3)
    with pytest.raises(ValueError, match="reduction 'pca' may have changed .*run_harmony"):
        harmonised.rerun_umap()
    # Replacing umap_key itself needs no flag; another existing output does.
    second = obj.rerun_umap(random_seed=1).rerun_umap(key_added='umap_b')
    with pytest.raises(ValueError, match='overwrite'):
        second.rerun_umap(key_added='umap_b')
    second.rerun_umap(key_added='umap_b', overwrite=True)


def test_dict_rerun_per_sample_and_inplace():
    samples = sctidy_dict(b=_clustered('seurat'), a=_clustered('scanpy'))
    out = samples.rerun_umap(random_seed=3)
    assert isinstance(out, sctidy_dict) and list(out) == ['b', 'a']
    for key in out:
        assert not np.allclose(out[key].obsm['X_umap'], samples[key].obsm['X_umap'])
    before = samples['a'].obsm['X_umap'].copy()
    assert samples.rerun_umap(random_seed=3, inplace=True) is samples
    np.testing.assert_array_equal(samples['a'].obsm['X_umap'], out['a'].obsm['X_umap'])
    assert not np.array_equal(samples['a'].obsm['X_umap'], before)


def test_rerun_rejects_non_anndata():
    with pytest.raises(TypeError, match='AnnData'):
        rerun_umap({'obsm': {}})
