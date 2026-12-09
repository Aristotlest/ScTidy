# Subcluster analysis 7.1: direct / rerun

`sc_subcluster.run_subcluster_workflow`; `sctidy_object.run_subcluster_workflow` is a thin forwarder. Native AnnData input returns AnnData, and wrapper input returns a wrapper. It always returns an independent child, provides no inplace mode, and does not write back to the parent object. It never picks cell types, resolutions or biological labels automatically. 7.2 (splitting by sample into a Python list) and 7.3 (barcode label transfer between objects of different sizes) are to be implemented and validated separately.

Both routes require explicit `groupby`, non-empty `groups` and `resolutions`; `mode` must be `direct` or `rerun`. Several groups are merged into one target cell set and clustered together, kept in the parent's order. String and numeric labels are not coerced to strings (`1` and `'1'` are not merged). bool, blank and missing requests and groups that do not exist are rejected; missing values in the source column are not selected. seed defaults to 42, can be overridden, and is passed to all random backends.

## direct

```python
from sctidy.sc_subcluster import run_subcluster_workflow
child = run_subcluster_workflow(
    parent, mode='direct', groupby='main_cluster', groups=['A'],
    resolutions=[0.3, 0.6], neighbors_key='parent_neighbors',
    cluster_prefix='direct_sub', random_seed=42,
)
```

`find_subclusters(data, *, groupby, groups, neighbors_key, resolutions, cluster_prefix='subcluster', random_seed=42)` is the engine that can be called on its own. `neighbors_key` must explicitly refer to an existing `uns` graph configuration with separate `distances_key` and `connectivities_key` that point to valid sparse graphs. The full parent graph (including unselected cells) is validated first; then the existing `single_cell.subset` gives the exact induced subgraph, and the Scanpy route of `find_clusters` is called once for all resolutions. No neighbor graph is built, and there is no preprocessing, PCA, integration or UMAP.

At least two cells must be selected, and the induced connectivity must have positive edges. Disconnected components and isolated nodes are allowed; igraph handles isolated nodes as they are, and no edges are added. With no edges at all, the existing backend validation raises an explicit error. The output is a categorical column `<cluster_prefix>_scanpy_leiden_res_<r>` (default `subcluster_scanpy_leiden_res_0_5`) (`r` comes from `_api_utils.format_resolution`, 0.8 -> `0_8`), and all labels refer only to the child. The inherited embedding is a slice of the whole-object coordinates; it is not optimized for local signal and is not a new local UMAP. The old registry, graphs and clusterings are all kept as historical context and need to be re-evaluated.

## rerun

```python
child = run_subcluster_workflow(
    parent, mode='rerun', groupby='main_cluster', groups=['A'],
    counts_source='layer:counts', resolutions=[0.3, 0.6],
    n_top_genes=2000, n_comps=20, n_neighbors=15,
    output_prefix='rerun_sub', target_sum=10000.0,
    scale=False, allow_dense=False, max_dense_bytes=20_000_000_000,
    integration_method='none', batch_column=None, harmony_n_clusters=None,
    min_dist=0.5, spread=1.0, random_seed=42, hvg_flavor='scanpy',
)
```

Parameters must suit the actual size of the child: the number of PCA components must be strictly smaller than both the number of selected cells and the number of effective HVGs, and UMAP needs at least 4 cells. The signature of the `rerun_subclustering` engine matches the route parameters in the example above; the standalone function has no `mode`. The unified entry point passes only route parameters to the selected engine; using parameters of the other route by mistake raises TypeError and is not ignored silently.

The chain is explicit counts source → normalize_total/log1p → HVG (`hvg_flavor`) → optional scale → centered arpack PCA → optional harmonypy → fresh neighbors → multi-resolution igraph Leiden → graph UMAP. `hvg_flavor='scanpy'` (default, keeps the existing behaviour; named `'seurat'` before 2026-12-09) ranks dispersion on the lognorm layer and is not equivalent to R's vst. `hvg_flavor='seurat'` (named `'seurat_v3'` before 2026-12-09) computes the loess (span 0.3) clipped standardized variance on the raw counts of the selected subset, which is the algorithm of Seurat `FindVariableFeatures(selection.method='vst')`; it needs scikit-misc and raises an error without fallback when that is missing. In the `benchmarks/seurat_vst` oracle (Seurat 5.4.0, 240/140 cells, 200 HVG), the relative errors of mean/variance/expected/standardized are ≤1e-13 and the HVG sets agree. Near-tied genes (identical count patterns) may swap ranks relative to R, and when there is a tie exactly at the n-th rank boundary the sets may differ by a few genes. `'seurat'` writes `<prefix>_variances/variances_norm/highly_variable_rank/highly_variable_nbatches` and no dispersions columns. Genes are not removed, and the original X, layers/counts/raw are not changed. Normalization writes `<prefix>_lognorm`; local HVG statistics write `<prefix>_highly_variable/means/dispersions/dispersions_norm` and `uns[<prefix>_hvg]`; the inherited HVG is kept. The PCA family is `X_<prefix>_pca` / `varm[<prefix>_pca]` / `uns[<prefix>_pca]`. The local graph is the `<prefix>_neighbors` family, labels are `<prefix>_<resolution>`, and the new local UMAP is `X_<prefix>_umap`.

`scale=True` is optional and writes `<prefix>_scaled`; metadata is not regressed out. Sparse scaling needs `allow_dense=True` and is limited by `max_dense_bytes` (bytes); by default densification is not triggered. `counts_source` is required and can be X, a layer, or raw with the same feature axis as the main one. raw with a different feature axis cannot be the rerun source, but it is always kept in full. Sources declared as non-counts are rejected, and counts are not guessed. Zero libraries are kept with a warning, following the existing normalize rules. Degenerate PCA and similar cases raise explicit errors, with no algorithmic fallback.

For Harmony, choose `integration_method='harmony'` with an explicit `batch_column`; at least two actual batches are needed. A single batch raises an error; choose none explicitly instead. PCA is never copied and presented as a corrected result. `harmony_n_clusters` can be given to support small synthetic objects (for example 3). The existing harmonypy 0.0.10 version constraint is kept: a missing dependency or unsupported version raises an error, with no installation and no fallback. The corrected embedding is `X_<prefix>_harmony`; counts are not corrected. Confounding of batch/condition still needs human judgement. Seurat Assay5, JoinLayers and IntegrateLayers are not implemented.

## What is kept and differences

All new outputs must be unoccupied in the slots and registry that the child inherits. overwrite is not provided, and active identities, old clusters, PCA/graph families or annotations are not overwritten; you can use a new output prefix instead. Ordinary nested pandas/list/dict metadata and obs/var/varm/obsm/uns/raw.var are all independent. Source IDs, the feature axis, layers and raw are kept, and the parent object is unchanged. `uns['sctidy']['subcluster']` records the route, selected groups, cell IDs, seed, and the meaning of the graph and embedding. Old downstream outputs are only historical information and are not certified as valid; read new outputs explicitly by their new names.

R `run_seurat_subclustering` reprocesses the subset. R `find_seurat_subclusters` actually first calls FindNeighbors on the whole object with the inherited reduction, then FindSubCluster, and returns the whole parent object. Python, as this task's contract requires, needs an existing graph and cuts out the child directly, so the semantics of the container and of graph preparation differ. Both routes use Python's existing Leiden backend; they are not a substitute for the two algorithms Louvain/Leiden, and there is no claim that the Scanpy fuzzy graph equals the Seurat SNN or that the partitions are equal.

A runnable linear synthetic example is in `examples/subcluster_workflow.ipynb`. Validation is limited to Python synthetic tests and the code cells of the designated notebook.
