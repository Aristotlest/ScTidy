# Synthetic basic mainline

Run `examples/basic_mainline_workflow.ipynb` linearly from the project root in the
sctidy environment. It creates only synthetic counts, calls the public APIs
explicitly, and keeps every result in memory (no automatic h5ad, figure or
registry output). Source notebook cells have no saved outputs. Sample and
capture-library identifiers are separate declarations.

## Notebook design and interpretation

The notebook generates 200 cells and 80 current features; `raw` intentionally has
an independent 83-feature axis. No study data, network access or R is used. Two
planted expression programs are crossed with two technical sample labels, so
sample and program are not perfectly confounded; this does not establish that
Harmony removed a real technical effect or preserved biology. Harmony writes only
`X_pca_harmony`; counts and `X_pca` remain available. Clustering explicitly uses
that representation with preselected resolutions 0.4 and 0.8, and marker review
explicitly uses `scanpy_leiden_res_0_4`; its cell-level one-vs-rest results are
exploratory, not replicate-aware differential expression.

The manual `Synthetic_A`/`Synthetic_B` mapping comes from explicit review of the
planted `synthetic_group` programs. It is not inferred from Leiden, marker ranking
or an optimisation against cluster scores, and it is not biological cell typing.
The subcluster example deliberately selects synthetic A as a stable demonstration
subset: `direct` induces the selected population's graph and inherits full-context
coordinates; `rerun` recomputes local preprocessing, Harmony, graph, clustering and
UMAP. Neither route is automatically preferred or biologically validated.

Sample splitting returns independent per-sample children in first-observed order.
Inherited integrated coordinates retain the parent context, and induced graphs/uns
need reassessment. The final exact-barcode transfer copies only the selected
`selected_label` column among shared barcodes, preserving unmatched target labels
and other columns; it is not predictive transfer to a different query population.

`tests/test_task8_mainline.py` executes the notebook code cells in one namespace and
checks ID mapping, protected source representations, the raw feature axis,
missing/zero/categorical metadata, child isolation, sample partitions and
selected-column label writeback. It does not establish biological accuracy,
batch-removal performance or generalisation.

| Step | Executable entry point / boundary |
| --- | --- |
| 1 | `sc_input.check_sc_input`: read-only issues; species and filtered-cell status are declarations, not inferred facts. |
| 2 | `sc_features.annotate_sc_features`: local species SQLite; original IDs retained, ambiguous/unmapped symbols stay NA. Symbol storage is categorical so all-NA output roundtrips. |
| 3 | `sc_qc.calculate_qc`, `calculate_gene_qc`: cell metrics and four per-feature detection/count metrics. Same-axis counts source required for gene QC; valid zero is not NA. |
| 4 | `sc_qc_flags.flag_sc_qc`: independent fixed/MAD flags with reasons, missingness and review severity. Shared FilterQC MAD constant and directions. High counts are review-only by default; no doublet calls or removal. |
| 5 | `filter_flagged_cells`: explicit copy-by-default subset, per-sample counts, cell-ID audit. Review/missing cells remain by default; `exclude_review=True` explicitly removes review severity including missing QC. |
| 6 | `run_scrublet`: official Scrublet scoring on the declared counts layer and capture library; returns scores and calls on a copy. |
| 7 | `remove_doublets` followed by `summarize_cell_retention`: explicit removal and retention summary; unassessed calls are kept by default. |
| 8 | `scanpy_workflow.normalize_log1p`: separate log-normalized layer; original counts and splice layers retained. |
| 9 | `mark_low_expression`: explicit detection thresholds, flag only; distinct from batch-aware `select_highly_variable`. No feature removal. |
| 10 | `scale_data`, `dimensionality.run_pca`: optional scaling into its own full-width layer (dense without `mask_var`; CSR over the selected features with `mask_var`), explicit sparse densification permission and allocation budget; explicit PCA source/mask/seed. Regression only via explicit `flavor='seurat', vars_to_regress=[...]` (Seurat ScaleData semantics). |
| 11 | Optional `sc_integration.run_harmony`: explicit precomputed embedding and technical batch column; copy by default, corrected embedding only. See HARMONY_INTEGRATION.md and harmony_integration_workflow.ipynb. The original basic notebook continues to use unintegrated PCA. |
| 12 | `build_neighbors`, `cluster_leiden_multiresolution`: explicit representation/graph, distinct resolution names; individual native output records retain each resolution/seed. |
| 13 | `run_umap`: explicit graph/seed, separate from plotting. Appearance is not validation. |
| 14 | `sc_markers.find_all_markers(method='scanpy')`: exploratory Scanpy Wilcoxon one-vs-rest ranking with detection and sample support, post-ranking filters and seeded optional subsampling (`method='seurat'` is the Seurat `FindAllMarkers` port; see [MARKERS.md](MARKERS.md)). Caller must supply natural-log1p expression. This is not sample-level condition DE or biological-replicate inference. For display only, `prepare_seurat_dotplot(..., feature_label='gene_label')` then `plot_seurat_dotplot` reads an existing source-var label column while marker `feature` IDs and expression matching remain unchanged; see [feature_labels_linear.py](../examples/feature_labels_linear.py). |
| 15 | `sc_annotation.annotate_cells_manual`: user-declared labels, evidence and uncertain/unmapped policy; original cluster retained. No automatic cell-type inference. |
| 16 | `summarize_celltype_qc`: observed sample × cell-type support; unavailable flags/calls are NA counts rather than invented zeros. No automatic cluster removal. |
| 17 | Native `write_h5ad` / `read_h5ad`: linear synthetic notebook and regression test preserve matrices, metadata NA/zero/categories, raw, splice layers, graphs, embeddings, parameters and seeds. |

Minimal usage after QC, before normalization (see [Scrublet](SCRUBLET.md)):

```python
from sctidy.sc_doublets import run_scrublet, remove_doublets
from sctidy.sc_qc_flags import summarize_cell_retention
scored = run_scrublet(qc, source='layer:counts', library_column='library', random_seed=42)
filtered = remove_doublets(scored)
retention = summarize_cell_retention(filtered, sample_column='sample')
```

The 13 migrated mutation entrypoints accept `inplace=False` only; explicit `inplace=True` mutates the input. Capture returned objects from default-copy calls. Constructor, read accessors, and backend-specific `copy` arguments retain their existing semantics. Wrapper methods forward to the same implementation; no duplicate `calculate_sc_qc` API was introduced. Existing `FilterQC` remains available.

Gene QC columns are `gene_qc_n_cells_detected`, `gene_qc_pct_cells_detected`,
`gene_qc_total_counts`, and `gene_qc_mean_counts`. Detection is `count > 0`; percent
uses all cells, and a feature with no counts has valid zeros in every metric.

Retention uses the union of current IDs and available stage audits. It preserves
sample labels recorded by flag filtering, never substitutes capture library for
sample, and labels unavailable sample history `unknown`. `reconciles` is an
arithmetic property; `chain_verified` additionally requires recorded QC and
explicit doublet removal with cell audits, contiguous ordered QC-stage axes,
and an expected doublet-removal output axis exactly matching the current axis,
with no unknown cell loss or conflicts. It does not invent
input cells absent from every available audit. Records are latest-operation
configuration, not a complete immutable history.

Scaling uses the existing Scanpy per-feature convention and preserves counts.
The allocation budget includes the selected work array plus the output layer
(dense full width without a mask; with a mask a CSR storing only the selected
features); it is an allocation guard, not a bound on whole-process peak RSS.
Features outside a scale mask have no stored entries in the CSR scaled layer
(dense equivalent: exactly zero); PCA should use the same mask and copies only
the masked columns. Marker detection ignores explicitly stored sparse zeros.

Raw droplets/cell calling and ambient correction remain conditional scientific
branches requiring their own method/input specifications. No real study data,
package installation, provider configuration, or security changes are needed.


Task1 independent-fix boundaries: `filter_flagged_cells` rejects sample column
names `flag`, `review`, `keep`, and `reasons` before writing, because those names
belong to its cell audit. Other names retain their existing audit layout. Finite
numeric sample values retain their numeric identity; missing/invalid historical
labels remain `unknown`, and capture libraries never fill sample history.

`calculate_gene_qc(inplace=False)` detaches ordinary nested dict/list object cells
in obs using the existing metadata helper, in addition to its var isolation.
The call itself must not mutate the input; later edits of these returned metadata
cells must also leave the input unchanged. This bounded repair does not change
AnnData's general copy contract: pandas/AnnData native copies do not recursively
isolate arbitrary object cells. Custom `__deepcopy__` side effects and arbitrary
nested objects in other containers/APIs are not guaranteed. No extra matrix copy
or whole-library recursive-copy policy is introduced.

Integration is not part of this mainline. The optional harmonypy 0.0.10
representation adapter is described in [Harmony integration](HARMONY_INTEGRATION.md).

Task4 adds an optional convenience composition for steps 12–13:
[clustering workflow](CLUSTERING_WORKFLOW.md) and
[synthetic example](../examples/clustering_workflow.ipynb). Existing independent
neighbors/Leiden/UMAP calls remain valid. The optional flow takes a precomputed
explicit representation and never silently performs integration.

写 API 统一使用 `inplace=False`（默认独立副本）或 `inplace=True`（返回同一对象），13 个迁移入口不再接受旧 `copy=`。ScTidyObject 的 NormalizeData / FindVariableFeatures / ScaleData / RunPCA / FindNeighbors / RunUMAP 是共享函数实现的薄门面；FindAllMarkers 返回原生 DataFrame。构造器与只读 accessor 的 copy 语义不变。
