"""run_seurat_umap: Seurat RunUMAP argument/default contract and R structural oracle.

UMAP coordinates differ between uwot and umap-learn, so the R comparison checks
neighbourhood preservation relative to Seurat's own seed-to-seed variation, not
coordinates. Synthetic data only.
"""
from tests import _paths
import inspect
import json
import os
import subprocess
import warnings

import anndata as ad
import numpy as np
import pytest

from sctidy.pp.snn_graph import run_seurat_umap

R = _paths.RSCRIPT
warnings.filterwarnings('ignore', message='Tensorflow not installed')


def embedding(n_per=80, groups=4, dims=12, seed=3):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 6, (groups, dims))
    x = np.vstack([c + rng.normal(0, 1, (n_per, dims)) for c in centers])
    return x, np.repeat(np.arange(groups), n_per)


def adata(x):
    return ad.AnnData(np.zeros((len(x), 2)), obsm={'X_pca': x})


def knn_sets(x, k):
    from sklearn.neighbors import NearestNeighbors
    idx = NearestNeighbors(n_neighbors=k + 1).fit(x).kneighbors(x, return_distance=False)[:, 1:]
    return [set(row) for row in idx]


def overlap(a, b, k=15):
    return float(np.mean([len(p & q) / k for p, q in zip(knn_sets(a, k), knn_sets(b, k))]))


def test_signature_matches_seurat_defaults():
    p = inspect.signature(run_seurat_umap).parameters
    want = dict(reduction='pca', n_neighbors=30, n_components=2, metric='cosine', n_epochs=None,
                learning_rate=1.0, min_dist=0.3, spread=1.0, set_op_mix_ratio=1.0,
                local_connectivity=1, repulsion_strength=1.0, negative_sample_rate=5,
                a=None, b=None, random_seed=42, reduction_name='umap')
    assert {k: p[k].default for k in want} == want


def test_outputs_record_determinism_and_nonmutation():
    x, _ = embedding()
    a = adata(x)
    out = run_seurat_umap(a, dims=10)
    assert 'X_umap' not in a.obsm and 'umap' not in a.uns
    assert out.obsm['X_umap'].shape == (len(x), 2) and out.obsm['X_umap'].dtype == np.float64
    rec = out.uns['sctidy']['snn_clustering']['run_seurat_umap']
    assert rec['dims'] == 10 and rec['n_epochs'] == 500 and rec['metric'] == 'cosine'
    assert set(out.uns['umap']['params']) == {'a', 'b'}
    np.testing.assert_array_equal(out.obsm['X_umap'], run_seurat_umap(a, dims=10).obsm['X_umap'])
    assert not np.array_equal(out.obsm['X_umap'], run_seurat_umap(a, dims=10, random_seed=7).obsm['X_umap'])
    with pytest.raises(ValueError, match="use reduction='pca'"):
        run_seurat_umap(a, reduction='X_pca', dims=10)
    same = run_seurat_umap(a, reduction='pca', dims=10, inplace=True)
    assert same is a and 'X_umap' in a.obsm
    with pytest.raises(ValueError, match='overwrite'):
        run_seurat_umap(a, dims=10)
    run_seurat_umap(a, dims=10, overwrite=True, inplace=True)


def test_scdtidy_object_and_rejections():
    from sctidy.core.tidy_object import sctidy_object
    x, _ = embedding(n_per=20, groups=2)
    obj = sctidy_object(adata(x))
    out = run_seurat_umap(obj, dims=5, n_neighbors=10, reduction_name='umap5')
    assert isinstance(out, sctidy_object) and 'X_umap5' in out.adata.obsm and 'X_umap5' not in obj.adata.obsm
    a = adata(x)
    with pytest.raises(KeyError, match='unknown reduction'):
        run_seurat_umap(a, reduction='harmony')
    for kwargs, msg in [({'dims': 13}, 'exceeds'),
                        ({'dims': 1}, 'as many or more dims'), ({'n_neighbors': 41}, 'exceeds'),
                        ({'min_dist': 2.0}, 'min_dist'), ({'a': 1.0}, 'together'),
                        ({'random_seed': True}, 'random_seed'), ({'reduction_name': 'pca'}, 'overwrite the input'),
                        ({'set_op_mix_ratio': 1.5}, r'\[0, 1\]')]:
        with pytest.raises(ValueError, match=msg):
            run_seurat_umap(a, **kwargs)


R_SCRIPT = r'''
suppressPackageStartupMessages(library(Seurat))
x <- as.matrix(read.csv("emb.csv", header = FALSE))
rownames(x) <- paste0("c", seq_len(nrow(x))); colnames(x) <- paste0("PC_", seq_len(ncol(x)))
counts <- Matrix::Matrix(0, nrow = 3, ncol = nrow(x), sparse = TRUE,
                         dimnames = list(c("g1", "g2", "g3"), rownames(x)))
counts[1, ] <- 1
obj <- CreateSeuratObject(counts)
obj[["pca"]] <- CreateDimReducObject(embeddings = x, key = "PC_", assay = "RNA")
out <- list()
for (s in c(42L, 7L)) {
  r <- RunUMAP(obj, reduction = "pca", dims = 1:10, seed.use = s, verbose = FALSE)
  out[[paste0("seed", s)]] <- sprintf("%.17g", as.vector(Embeddings(r, "umap")))
}
writeLines(jsonlite::toJSON(out), "out.json")
'''


@pytest.mark.skipif(not os.path.exists(R), reason='reference Rscript missing')
def test_neighbourhood_preservation_matches_seurat(tmp_path):
    x, labels = embedding()
    np.savetxt(tmp_path / 'emb.csv', x, delimiter=',', fmt='%.17g')
    (tmp_path / 'oracle.R').write_text(R_SCRIPT)
    run = subprocess.run([R, '--vanilla', 'oracle.R'], cwd=tmp_path, capture_output=True, text=True,
                         timeout=600)
    assert run.returncode == 0, run.stderr[-3000:]
    out = json.loads((tmp_path / 'out.json').read_text())
    r42, r7 = (np.array(out[k], dtype=float).reshape(2, -1).T for k in ('seed42', 'seed7'))
    py = run_seurat_umap(adata(x), dims=10).obsm['X_umap']
    from sklearn.manifold import trustworthiness
    from sklearn.metrics import silhouette_score
    tw = {k: trustworthiness(x[:, :10], v, n_neighbors=15) for k, v in [('r', r42), ('py', py)]}
    assert tw['py'] >= tw['r'] - 0.02, tw
    sil = {k: silhouette_score(v, labels) for k, v in [('r', r42), ('py', py)]}
    assert sil['py'] >= sil['r'] - 0.1, sil
    # R vs Python neighbour agreement is within Seurat's own seed-to-seed range.
    assert overlap(r42, py) >= overlap(r42, r7) - 0.1


def test_object_and_dict_methods_rerun_only_the_umap():
    import pandas as pd
    from sctidy.core.tidy_dict import sctidy_dict
    from sctidy.core.tidy_object import sctidy_object
    x, labels = embedding(n_per=40)
    base = adata(x)
    base.obs['seurat_louvain_res_0_5'] = pd.Categorical(labels.astype(str))
    obj = sctidy_object(base)
    first = run_seurat_umap(base, dims=10)
    # The method equals the function; a new seed keeps the labels and adds a named layout.
    np.testing.assert_array_equal(obj.run_seurat_umap(dims=10).obsm['X_umap'], first.obsm['X_umap'])
    reseeded = sctidy_object(first).run_seurat_umap(dims=10, random_seed=7, reduction_name='umap_seed7')
    assert isinstance(reseeded, sctidy_object) and 'X_umap' not in obj.obsm
    assert not np.array_equal(reseeded.obsm['X_umap_seed7'], reseeded.obsm['X_umap'])
    assert reseeded.obs['seurat_louvain_res_0_5'].equals(first.obs['seurat_louvain_res_0_5'])
    assert obj.run_seurat_umap(dims=10, inplace=True) is obj and 'X_umap' in obj.obsm

    samples = sctidy_dict(s2=adata(x[:80]), s1=sctidy_object(adata(x[80:])))
    out = samples.run_seurat_umap(dims=10, random_seed=7)
    assert isinstance(out, sctidy_dict) and list(out) == ['s2', 's1']
    assert all(isinstance(v, sctidy_object) for v in out.values())
    assert 'X_umap' not in samples['s2'].obsm
    np.testing.assert_array_equal(out['s1'].obsm['X_umap'],
                                  run_seurat_umap(adata(x[80:]), dims=10, random_seed=7).obsm['X_umap'])
    assert samples.run_seurat_umap(dims=10, inplace=True) is samples and 'X_umap' in samples['s2'].obsm
    with pytest.raises(TypeError, match=r"not for \['bad'\]"):
        sctidy_dict(ok=adata(x), bad='path.h5ad').run_seurat_umap(dims=10)
    with pytest.raises(ValueError, match='at least one sample'):
        sctidy_dict().run_seurat_umap()


def test_dict_inplace_is_all_or_nothing():
    # A sample that fails leaves every sample of the dict unchanged.
    from sctidy.core.tidy_dict import sctidy_dict
    from sctidy.core.tidy_object import sctidy_object
    x, _ = embedding(n_per=40)
    good, bad = sctidy_object(adata(x[:80])), sctidy_object(adata(x[80:, :5]))   # 5 < dims=10
    samples = sctidy_dict(good=good, bad=bad)
    with pytest.raises(ValueError):
        samples.run_seurat_umap(dims=10, inplace=True)
    assert samples['good'] is good and 'X_umap' not in good.obsm and 'X_umap' not in bad.obsm
    samples = sctidy_dict(s1=sctidy_object(adata(x[:80])), s2=sctidy_object(adata(x[80:])))
    pca = samples['s1'].obsm['X_pca'].copy()
    assert samples.run_seurat_umap(dims=10, inplace=True) is samples
    assert all('X_umap' in v.obsm for v in samples.values())
    np.testing.assert_array_equal(samples['s1'].obsm['X_pca'], pca)
