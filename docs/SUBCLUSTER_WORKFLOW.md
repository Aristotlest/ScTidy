# Subclustering: `find_subclusters` and `rerun_subclustering`

Two functions, two return shapes, matching the R scripts:

- `find_subclusters` clusters the selected groups again on the existing graph and returns the **whole object** with new label columns (Seurat `FindSubCluster`).
- `rerun_subclustering` reprocesses the selected cells from counts (normalisation, HVG, PCA, graph, clustering, UMAP) and returns **the subset only**. `transfer_cell_labels` maps its labels back to the parent.

Both take explicit `groupby`, non-empty `groups` and `resolutions`. Several groups are merged into one target cell set and clustered together, in the parent's order. String and numeric labels are not coerced (`1` and `'1'` are different groups); bool, blank, missing and absent groups are rejected, and missing values in `groupby` are never selected. Neither function picks cell types or resolutions. `sctidy_object.find_subclusters` and `sctidy_object.rerun_subclustering` delegate to these functions; AnnData in gives AnnData out, a wrapper in gives a wrapper out.

## find_subclusters

```python
from sctidy.clustering.subcluster import find_subclusters
adata = find_subclusters(adata, groupby='seurat_clusters', groups=['3'], resolutions=[0.3, 0.6])
# adata.obs['subcluster_seurat_leiden_igraph_res_0_3']: '3_1', '3_2', ... for cluster 3; other cells keep their label
```

`find_subclusters(data, *, groupby, groups, resolutions, route=None, cluster_method=None, leiden_method=None, graph_key=None, cluster_prefix='subcluster', random_seed=0, overwrite=False, inplace=False)`.

The selected cells are cut from the existing graph as the exact induced subgraph, and `find_clusters` runs once on it for all resolutions. No graph is rebuilt and the embedding is not recomputed. `route`, `cluster_method` and `leiden_method` follow the workflow profile like `find_clusters`: under the default `'sctidy'` profile this is the Seurat SNN graph (`graph_key='snn'`) with igraph Leiden; `'seurat_default'` uses Louvain; `route='scanpy'` uses the Scanpy neighbors graph (`graph_key='neighbors'`) with Scanpy Leiden. On the Seurat route this is `FindSubCluster`: `FindClusters` on `graph[cells, cells]` with seed 0, labels pasted as `<cluster>_<sub>`. `graph_key` names a different existing graph; the full graph, including unselected cells, is validated first.

Each resolution writes one categorical column named like `find_clusters` (`<cluster_prefix>_<route>_<method>_res_<r>`). Selected cells get `<target>_<k>`, where the target is the group label, or the selected labels joined by `+` when several groups are clustered together; all other cells keep their `groupby` label. In the categories the subclusters take the place of the target group. A subcluster label that already names another group raises. Existing columns raise unless `overwrite=True`. The function returns a copy by default; `inplace=True` writes into the input. `uns['sctidy']['cluster_columns']` records each column with `subcluster_of`, and `uns['sctidy']['subcluster']` records the groups, the number of selected cells, the route, the graph and the seed.

At least two cells must be selected and the induced graph must have edges. Isolated cells stay isolated; no edges are added.

## rerun_subclustering

```python
from sctidy.clustering.subcluster import rerun_subclustering
from sctidy.annotation.label_transfer import transfer_cell_labels
sub = rerun_subclustering(
    adata, groupby='seurat_clusters', groups=['3'],
    counts_source='layer:counts', resolutions=[0.3, 0.6],
    n_top_genes=2000, n_comps=20, n_neighbors=15, output_prefix='rerun_sub',
    integration_method='none', random_seed=42, hvg_route='scanpy',
)
adata = transfer_cell_labels(adata, sub, columns=['rerun_sub_scanpy_leiden_res_0_3'],
                             output_column='cluster_3_sub', fallback_column='seurat_clusters')
```

Parameters must suit the size of the subset: the number of PCA components must be smaller than both the number of selected cells and the number of HVGs, and UMAP needs at least 4 cells.

The chain is explicit counts source → normalize_total/log1p → HVG (`hvg_route`) → optional scale → centered arpack PCA → optional harmonypy → fresh neighbors → multi-resolution igraph Leiden → graph UMAP. `hvg_route='scanpy'` (default) ranks dispersion on the lognorm layer and is not equivalent to R's vst. `hvg_route='seurat'` computes the loess (span 0.3) clipped standardized variance on the raw counts of the selected subset, which is the algorithm of Seurat `FindVariableFeatures(selection.method='vst')`; it needs scikit-misc and raises an error without fallback when that is missing. In the `benchmarks/seurat_vst` oracle (Seurat 5.4.0, 240/140 cells, 200 HVG), the relative errors of mean/variance/expected/standardized are ≤1e-13 and the HVG sets agree. Near-tied genes (identical count patterns) may swap ranks relative to R, and when there is a tie exactly at the n-th rank boundary the sets may differ by a few genes. `'seurat'` writes `<prefix>_variances/variances_norm/highly_variable_rank/highly_variable_nbatches` and no dispersions columns. Genes are not removed, and the original X, layers/counts/raw are not changed. Normalization writes `<prefix>_lognorm`; local HVG statistics write `<prefix>_highly_variable/means/dispersions/dispersions_norm` and `uns[<prefix>_hvg]`; the inherited HVG is kept. The PCA family is `X_<prefix>_pca` / `varm[<prefix>_pca]` / `uns[<prefix>_pca]`. The local graph is the `<prefix>_neighbors` family, labels are `<prefix>_<resolution>`, and the new local UMAP is `X_<prefix>_umap`.

`scale=True` is optional and writes `<prefix>_scaled`; metadata is not regressed out. Sparse scaling needs `allow_dense=True` and is limited by `max_dense_bytes` (bytes); by default densification is not triggered. `counts_source` is required and can be X, a layer, or raw with the same feature axis as the main one. raw with a different feature axis cannot be the rerun source, but it is always kept in full. Sources declared as non-counts are rejected, and counts are not guessed. Zero libraries are kept with a warning, following the existing normalize rules. Degenerate PCA and similar cases raise explicit errors, with no algorithmic fallback.

For Harmony, choose `integration_method='harmony'` with an explicit `batch_column`; at least two actual batches are needed. A single batch raises an error; choose none explicitly instead. PCA is never copied and presented as a corrected result. `harmony_n_clusters` can be given to support small synthetic objects (for example 3). The existing harmonypy 0.0.10 version constraint is kept: a missing dependency or unsupported version raises an error, with no installation and no fallback. The corrected embedding is `X_<prefix>_harmony`; counts are not corrected. Confounding of batch/condition still needs human judgement. Seurat Assay5, JoinLayers and IntegrateLayers are not implemented.

## What is kept

`rerun_subclustering` writes only new names in the subset; existing outputs raise, so choose a new `output_prefix`. Nested obs/var/varm/obsm/uns/raw.var metadata is copied, the source IDs, feature axis, layers and raw are kept, and the parent is unchanged. `uns['sctidy']['subcluster']` records the route, groups, cell IDs and seed. Inherited graphs, clusterings and embeddings in the subset are history, not results for the subset.

R `run_seurat_subclustering` reprocesses the subset, like `rerun_subclustering`. R `find_seurat_subclusters` calls `FindNeighbors` on the whole object and then `FindSubCluster`; `find_subclusters` takes the graph already on the object and does not rebuild it.
