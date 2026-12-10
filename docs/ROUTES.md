# Analysis routes

scTidy runs single-cell data along two parallel routes, **Seurat** (the default, through the `'sctidy'` workflow profile) and **scanpy**. They share every step where the two ecosystems do the same thing. Spatial data are not a third route: they take the same steps and the same route choice, skip the steps that assume cells, and add spatial-only calls. The figure `docs/images/workflow_routes.png` (drawn by `scripts/workflow_routes_figure.py`) shows this map.

## Naming rule

- A shared step has one generic name (`run_pca`, `find_all_markers`).
- A step that both routes run differently keeps one name and takes a route parameter: `flavor=` for preprocessing, `method=` for graphs, clusters and markers. Its values are `'seurat'` and `'scanpy'`; left `None`, it follows the object's workflow profile (below).
- A call that exists on one route only carries the route name: `run_seurat_*` or `run_scanpy_*`.
- Old names are removed without aliases; the decisions are logged in [API_PARAMETER_DECISIONS.md](API_PARAMETER_DECISIONS.md).

## Workflow profiles

The route is chosen once per object with `set_workflow` (AnnData, `sctidy_object` or a sample mapping such as a `sctidy_dict`); `get_workflow` reads it back. The profile is stored in `uns['sctidy']['defaults']['workflow']`; an object without one uses `'sctidy'`. A route argument passed explicitly always wins over the profile.

| Workflow | Route | Seurat-route clustering (`find_clusters`, `run_samples_clustering`) |
| --- | --- | --- |
| `'sctidy'` (default) | Seurat | Leiden on the weighted SNN graph (`cluster_method='leiden'`, `leiden_method='igraph'`) |
| `'seurat_default'` | Seurat | Seurat `FindClusters` defaults: Louvain (algorithm 1); Leiden, if requested, with `leiden_method='leidenbase'` |
| `'scanpy_default'` | scanpy | (the scanpy route clusters with igraph Leiden) |

`'sctidy'` prefers Leiden because it guarantees connected communities, which Louvain does not (Traag et al. 2019), and it keeps the SNN edge weights that Seurat's default Leiden backend drops. `read_sc_object`/`read_sc_objects` set the profile of an imported object from its processing results (Seurat results -> `'seurat_default'`, Scanpy results -> `'scanpy_default'`, scTidy history -> `'sctidy'`; [OBJECT_IMPORT.md](OBJECT_IMPORT.md)) unless `workflow=` is passed. Each call records the resolved route values and the profile name in its history `defaults`, and `methods_text` names the profile. Samples merged by `run_samples_integration` keep a profile they share; samples with different profiles raise.

## Step by step (13 calls)

| Step | Call | Seurat route | scanpy route |
| --- | --- | --- | --- |
| 1 | `load_samples` | shared | shared |
| 2 | `remove_doublets_scdblfinder` | shared | shared |
| 3 | `run_qc_report` | shared | shared |
| 4 | `normalize_log1p` | `flavor='seurat'`: LogNormalize port | `flavor='scanpy'`: `scanpy.pp.normalize_total` + `log1p` |
| 5 | `select_highly_variable` | `flavor='seurat'`: vst on counts, split-layer consensus across batches | `flavor='scanpy'`: dispersion on log-normalised values |
| 6 | `scale_data` | `flavor='seurat'`: ScaleData port (optional regression) | `flavor='scanpy'`: `scanpy.pp.scale` |
| 7 | `run_pca` | shared | shared |
| 8 | `run_harmony` | shared | shared |
| 9 | `build_neighbors` | `method='seurat'`: FindNeighbors SNN graph | `method='scanpy'`: `scanpy.pp.neighbors` |
| 10 | `find_clusters` | `method='seurat'`: FindClusters (Leiden igraph under `'sctidy'`, Louvain under `'seurat_default'`) | `method='scanpy'`: Leiden |
| 11 | UMAP | `run_seurat_umap` (uwot) | `run_scanpy_umap` (umap-learn) |
| 12 | `find_all_markers` | `method='seurat'`: FindAllMarkers port | `method='scanpy'`: `rank_genes_groups` |
| 13 | `methods_text` | shared | shared |

`remove_ambient_rna` (SoupX) is an optional shared step between 3 and 4.

## Integrated (7 calls)

| Call | Steps | Route |
| --- | --- | --- |
| `load_samples` | 1 | shared |
| `remove_doublets_scdblfinder` | 2 | shared |
| `run_qc_report` | 3 | shared |
| `run_samples_integration` | 4–8 | `flavor='seurat'` or `'scanpy'` (profile when None); shared PCA + Harmony |
| `run_samples_clustering` | 9–11 | `method='seurat'` or `'scanpy'` (profile when None) |
| `find_all_markers` | 12 | `method='seurat'` or `'scanpy'` (profile when None) |
| `methods_text` | 13 | shared |

## Calls on one route only

| Route | Calls |
| --- | --- |
| Seurat | `run_seurat_umap`, `run_seurat_integration` (IntegrateLayers CCA/RPCA), `run_seurat_label_transfer` |
| scanpy | `run_scanpy_umap`, `run_scanpy_label_transfer` (`scanpy.tl.ingest`) |

## Spatial layer

- Load with `load_samples` or `read_sc_object` and `platform='visium'`, `'visium_hd'` or `'stereoseq'`. The readers set `obs['observation_unit']` to `'spot'` or `'square_bin'` and keep coordinates in `obsm['spatial']`.
- Skip steps that model single cells. Spots and bins hold several cells, so `run_scrublet`, `run_scdblfinder`, `remove_doublets_scdblfinder` and `remove_ambient_rna` raise `ValueError` on them.
- Steps 3–13 take the same calls and route parameters as single-cell data. QC thresholds made for cells need review for spots and bins ([SPATIAL_WORKFLOW.md](SPATIAL_WORKFLOW.md)).
- Spatial-only calls: `build_spatial_neighbors`, `spatial_autocorrelation`, `summarize_spatial_neighborhoods`, `spatial_neighborhood_enrichment`, `find_spatially_variable_features`, `build_banksy_matrix`, `build_niche_assay`, `run_rctd`, `run_rctd_list`, `prepare_spatial`, `plot_spatial`.

See [SPATIAL_WORKFLOW.md](SPATIAL_WORKFLOW.md) for the readers and the spatial contracts.
