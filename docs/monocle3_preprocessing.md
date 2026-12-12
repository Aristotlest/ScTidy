# Monocle3 preprocessing / reduction / clustering

Scope: explicit counts layer → geometric-total size factors → log2 normalization
→ PCA or LSI → explicit UMAP → Monocle3 kNN multigraph / CPM Leiden or Louvain
→ statistical partitions → existing SimplePPT learn/order. No run_monocle3_graph_test,
alignment, MNN, R-object compatibility layer or automatic workflow is added.
No runtime import of monocle3-python and no runtime R process is used.

## Linear API

See `examples/monocle3_preprocessing_linear.py` for an executable synthetic example.

```python
from sctidy.trajectory.monocle3_preprocessing import preprocess_monocle3_cds, reduce_monocle3_dimension
from sctidy.trajectory.monocle3_clustering import cluster_monocle3_cells

prepared = preprocess_monocle3_cds(adata, source='layer:counts', n_dims=20)
reduced = reduce_monocle3_dimension(prepared, reduction='monocle3_pca')
clustered = cluster_monocle3_cells(reduced, reduction='monocle3_umap', k=20)
```

`preprocess_monocle3_cds`, `reduce_monocle3_dimension`, `cluster_monocle3_cells` are thin sctidy_object
wrappers of the snake_case module functions; they return a new sctidy_object
unless `inplace=True`. The computation functions accept AnnData or sctidy_object
and return AnnData.

The trajectory step has one function each: `learn_monocle3_graph` and
`order_monocle3_cells` accept either the plain inputs (a barcode-indexed
embedding DataFrame; the graph dict) and return dicts, or an AnnData /
sctidy_object and return the same type with `uns['monocle3_graph']`, or
`obs['monocle3_pseudotime']` plus `uns['monocle3_ordering']`. For object input
the embedding is chosen with `reduction='monocle3_umap'` (storage
`obsm['X_monocle3_umap']`), and `partitions`/`clusters` may name obs columns.
`sctidy_object.learn_monocle3_graph` / `order_monocle3_cells` call these functions.

Defaults deliberately use `X_monocle3_pca`, `X_monocle3_lsi`, and
`X_monocle3_umap`, not existing `X_pca`/`X_umap`. X, raw, count layers, feature
metadata, categorical levels, nullable metadata and unrelated results are retained.
All new entry points reject output collisions. Choose new keys/columns for reruns;
learn/order fixed result slots also reject collisions. `inplace=False` is default.
Validation precedes writes, and backed/view inplace writes are rejected. Copy mode
uses native AnnData copying plus existing metadata detachment helpers.

Counts must be nonnegative integer-valued, finite, and every library positive.
Size factors use all input features before `use_genes` filtering. Supported
normalizations: `log` (log2(count/SF+1)), `size_only`, `none`. Pseudocount is fixed
to one for log normalization, avoiding sparse zero-background densification.
`n_dims` must be strictly less than both cells and retained features. Feature
selection is explicit; zero-total features are removed from the fitted model,
not from the AnnData. LSI also rejects cells with zero selected-feature totals.

## Scientific semantics / differences

- PCA always centers; `scaling=False` disables SD scaling only. Sparse implicit
  SVD avoids dense feature/cell matrices, uses local seeded starts and loading
  sign canonicalization. Full variance is the explained-variance denominator.
  This corrects Python upstream's uncentered `scaling=False` and truncated
  explained-variance normalization. Repeated singular subspaces may rotate;
  bitwise cross-library/platform equality is not promised.
- LSI retains the source pipeline: chosen normalized counts → per-cell frequency
  → log1p(TF*1e5) → log1p(ncells/expressing_cells) IDF → uncentered truncated SVD.
  It is not PCA or Harmony. Output includes fitted loadings/statistics/features.
- Exact Euclidean/cosine neighbors replace approximate Annoy. Self exclusion is
  by row identity; ties use distance then original row ID. Mutual/duplicate
  edges are retained as an undirected multigraph, with the source Jaccard
  zero-overlap-one rule. Graph and partition calculations use sparse storage.
- CPM Leiden uses installed igraph, unweighted edges and unit node sizes, as
  the source CPM call does; `weight=True` does not change that objective.
  Louvain uses Jaccard weights only when requested. A resolution supplied to
  Louvain raises instead of silently switching methods. Seeded isolated
  subprocess execution reuses an existing accepted scTidy worker, not R.
- Partition null statistics use unweighted multigraph adjacency, zero diagonal,
  normal upper tails and full K*K Holm correction including both triangles.
  Accepted edge weights follow actual R `(observed/total-theta)/total`, correcting
  Python upstream's uncentered magnitude. Sparse observed-pair evaluation avoids
  K*K dense allocation (even singleton-per-cell clusters). For this reason
  thresholds are restricted to `[0,0.5)`: omitted pairs cannot pass. Diagnostics
  contain observed pairs only, not a dense complete p/q matrix.
- UMAP uses seeded single-thread umap-learn with random initialization. It is not
  claimed coordinate-equivalent to R uwot, and no MNN/alignment is implemented.
- Plotting stays in `monocle3_trajectory.plot_monocle3_graph` (the R `plot_cells`
  parity plot is `monocle_trajectory_plotting.plot_monocle3_trajectory`); call `.draw()` explicitly. No
  plotting is triggered by computation. Unrooted partitions retain Inf pseudotime.

## Provenance and validation limits

Pinned Bio-Babel source: `11897dba008b4c1e00710b1b8178162a233ce138`.
Authorship, source hashes, modifications and Artistic-2.0 / R-origin MIT terms
are in `licenses/monocle3/NOTICE.md` and `PREPROCESSING-SOURCES.json`, shipped in
wheels.
Offline installed R is a mathematical reference, not certified identical to the
pinned R commit. Tests compare PCA/SVD mathematical quantities, not uwot
coordinates or Leiden/Louvain labels across implementations. No real data or
large-scale performance validation is claimed.
