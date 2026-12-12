# Scanpy clustering route

The public one-step entry of the scanpy route is
`sc_workflow.run_samples_clustering(route='scanpy')` (see
[SAMPLE_INTEGRATION_WORKFLOW.md](SAMPLE_INTEGRATION_WORKFLOW.md)). It runs the private
`sc_clustering._run_clustering`, which combines the Scanpy route of
`dimensionality.build_neighbors`, the Leiden partition of `find_clusters` (one call per
resolution) and `run_scanpy_umap`; `build_neighbors(route='scanpy')`,
`find_clusters(route='scanpy')` and `run_scanpy_umap` stay public for other graph or UMAP keys. `run_clustering` and `sctidy_object.run_clustering`
were public until 2026-12-09. This page is the contract of `_run_clustering`; the wrapper
fixes `neighbors_key`, `umap_key` and the identity selection (see the wrapper's page).

```python
from sctidy.workflows.samples_workflow import run_samples_clustering
clustered = run_samples_clustering(
    integrated, route='scanpy', reduction='pca_harmony', dims=20,
    resolutions=(0.2, 0.4, 0.8), cluster_prefix='cluster', n_neighbors=15,
    umap_min_dist=0.3, spread=1.0, random_seed=17, default_resolution=0.4)
labels = clustered.obs['cluster_scanpy_leiden_res_0_4']
```

Input must be native AnnData or sctidy_object; output preserves that container
type. Default `inplace=False` returns a complete independent copy, including
ordinary nested pandas/dict/list metadata. `inplace=True` returns the same object
and preserves wrapper `.adata` identity; no expression, layers, raw, features,
input embedding or Harmony configuration is changed. Backed objects and inplace
views are rejected. At least four cells, one representation dimension, and
`2 <= n_neighbors <= n_obs-1` are required (2D UMAP contract). No automatic
neighbor clipping occurs. Stochastic backends all receive `random_seed` (default
0; integer 0..2**32-1, excluding bool).

Defaults are `reduction='pca_harmony'`, `n_pcs=None`, resolutions 0.1 through 0.9,
`neighbors_key='neighbors'`, `cluster_prefix='leiden'`, `umap_key='umap'`,
`n_neighbors=15`, `min_dist=0.5`, `spread=1.0`, `overwrite=False`.
The representation must already exist and be finite. There is no silent PCA
fallback, normalization, HVG, PCA or Harmony calculation. `n_pcs` is a positive
leading-dimension count, at most the supplied width; None uses all dimensions.
This differs from arbitrary R 1-based `dims`. Resolutions are an explicit nonempty
positive finite non-bool sequence, without numeric duplicates or column name
collisions. `0 <= min_dist <= spread`, with finite positive spread.

All resolutions remain categorical obs columns named
`[{cluster_prefix}_]scanpy_{cluster_method}_res_{r}`, where `r` is
`_api_utils.format_resolution` (0.8 -> `0_8`, 1 -> `1_0`; default
`scanpy_leiden_res_0_8`). `cluster_prefix` defaults to None (no prefix).
`cluster_method='leiden'` (default) runs igraph Leiden; `'louvain'` runs igraph
multilevel Louvain (`find_clusters(route='scanpy', cluster_method='louvain')`, weighted, with resolution
and `random_seed`), which is not the vtraag `louvain` package. An existing column
of the same name raises unless `overwrite=True`; the message lists the existing
and new graph/reduction and suggests `cluster_prefix='<reduction>'` (for example
`'harmony'`) only when the new run's reduction is known, differs from the
existing column's and the prefixed name is free; graph keys are never suggested.
Per-column records (source, algorithm, implementation, graph key, graph type,
`use_rep` (the obsm key the graph was built on when the column was made, None if
unknown; the collision message names it as "built on"), resolution, random
seed) are kept in `uns['sctidy']['cluster_columns']`;
each also has a same-name native uns record. Graph type (naming batch 3):
scanpy-route columns use the UMAP-weighted connectivities
(`graph_type='umap_connectivities'`, from `uns[neighbors_key]['params']['method']`);
Seurat-route columns (`find_clusters(route='seurat')`) default to the SNN
graph (`'snn'`), with `'nn'` for the binary kNN graph and `'unknown'` for a graph
without a `build_neighbors(route='seurat')` record, which also gives a warning suggesting a
marking `cluster_prefix`. The graph type is recorded in uns, not in the column
name. Default identity is unchanged when
`default_resolution=None`. Selection requires an explicit `identity_column` and
exactly one requested resolution within absolute tolerance 1e-10; no nearest
resolution guessing. Copied selected categorical labels are registered through
the existing set_idents implementation at `uns['sctidy']['defaults']['idents']`
for both native and wrapped inputs. Native AnnData does not gain an Idents API.
Existing caller metadata is protected, even with overwrite. Only a previously
workflow-selected, currently active identity column may be explicitly replaced
with overwrite. A new explicit identity name is otherwise required.

Neighbors own uns `<neighbors_key>` plus obsp `<key>_distances` and
`<key>_connectivities`; the default neighbors name uses `distances` and
`connectivities`. UMAP owns uns `<umap_key>` and obsm `X_<umap_key>`. Preflight
checks native named families, latest dimensionality registry, occupied physical
names across axes, active identities, registered reductions and graph source
representations. `overwrite=True` permits compatible owned outputs, never the
input representation, unowned embedding/graph slots, caller annotation or
cross-kind families. Existing other outputs remain available; their scientific
validity after upstream changes is the caller's responsibility.

The workflow computes on one detached full candidate and prepares identity,
metadata and facade before committing intended outputs. Backend and metadata
errors leave the input unchanged even with inplace. Commit restores intended
slots if a write fails. This is exception atomicity within one synchronous call,
not concurrent-reader transaction isolation or protection against arbitrary
user-defined deepcopy/setter side effects.

Latest configuration at `uns['sctidy']['clustering']` records source width,
zero-based selected dimensions, graph/label keys, resolutions, UMAP settings,
identity selection, seed and backend versions. Optional unset values use the
string `unset`, keeping the record h5ad-safe. It is not immutable provenance;
writing h5ad still requires unrelated user metadata to be serializable.

This preserves the R reference's explicit representation → neighbors → all
resolutions → UMAP → optional identity workflow. Scanpy constructs Euclidean
UMAP kNN connectivities, then weighted undirected igraph Leiden with two
iterations. Seurat's SNN and default Louvain can produce different partitions.
Python UMAP uses the graph with random initialization and 200 epochs; the R
reference runs UMAP directly from the representation. Neither numerical
partitions nor UMAP coordinates are claimed equivalent. Labels are exploratory
partitions, not biological cell types. No resolution optimizer, plots, clustree,
annotation, marker testing or fake hard memory limit is included.

The fully synthetic [linear notebook](../examples/clustering_workflow.ipynb)
shows independent primitives and the optional workflow on separate copies of
one Harmony-derived source, with inline parameters and named returned variables.
Validation uses the actual `scripts/validate.py` auto-discovery of
`examples/*.ipynb`; no separate notebook allowlist or configuration is required.
Source notebooks retain unique IDs and no execution outputs.

Occupied canonical neighbor graph slots require explicit matching references from the target native neighbors record and no references from another uns family. `overwrite=True` does not bypass this check. Noncanonical old graph references remain preserved; migration to canonical slots is allowed when those slots are vacant.
