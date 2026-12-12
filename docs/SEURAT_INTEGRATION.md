# Seurat CCA/RPCA integration (`sc_seurat_integration`)

Native Python port of Seurat 6.0.1
`IntegrateLayers(method = CCAIntegration | RPCAIntegration)` for LogNormalize data.
Every default and code path was transcribed from the installed Seurat 6.0.1 R and
C++ sources (`IntegrateLayers`, `CCAIntegration`, `RPCAIntegration`,
`FindIntegrationAnchors`, `RunCCA`, `ReciprocalProject`, `FindAnchorPairs`,
`ScoreAnchors`, `FilterAnchors`, `IntegrateEmbeddings.IntegrationAnchorSet`,
`PairwiseIntegrateReference`, `MapQueryData`, `RunIntegration`, `FindWeights`,
`FindWeightsC`, `IntegrateDataC`, `CountAnchors`, `AdjustSampleTree`). No R runtime
is used; R is a test-only oracle. Licence: MIT (`licenses/seurat6/NOTICE.md`).

```python
run_seurat_integration(data, *, source, batch_column, method='cca', reduction='pca',
    features=None, dims=30, k_anchor=5, k_score=30, k_filter=None, max_features=200,
    l2_norm=True, dims_to_integrate=None, k_weight=100, sd_weight=1., reference=None,
    sample_tree=None, preserve_order=False, weight_reduction=None,
    normalization_method='LogNormalize', nn_method='exact', key_added=None,
    overwrite=False, inplace=False, max_dense_bytes=4294967296, scale_source=None)
sctidy_object.run_seurat_integration(...)   # same keyword arguments, delegates
```

## Exact mode

Seurat's default run is not deterministic across implementations: it uses
`irlba` (CCA; `RSpectra` when the cell-by-cell cross product has at least 1e6
entries), `EigenGramPCA`/`irlba` (per-batch PCA in RPCA) and Annoy approximate
neighbours (`nn.method = "annoy"`). scTidy implements the declared exact mode:

- CCA: exact SVD of the standardized cross product (thin QR of both batches, then
  SVD of the small core); column signs follow Seurat (`sign(cca.data[1, ])`).
- RPCA: exact uncentered SVD for each batch PCA (`npcs = min(max(dims), nrow-1, ncol-1)`).
- All neighbour searches (anchor kNN, filtering, weights) are exact Euclidean;
  ties are broken by data order (R RANN kd-tree with `eps = 0`).

`nn_method` accepts only `'exact'`; Annoy is not ported.

## Inputs and the scale.data step

- `batch_column`: the Seurat layers. Batches are ordered by first appearance (the
  order of `split(f = ...)`); cells keep their order within a batch.
- `source`: the explicit LogNormalize expression (Seurat `data` layer), e.g.
  `'layer:lognorm'`; never counts.
- `features=None` uses the existing boolean `var['highly_variable']` in var order
  (Seurat `VariableFeatures`).
- `reduction` (resolved by `resolve_reduction`): the embedding to correct (Seurat
  `orig.reduction`); its columns are the integrated dimensions.
- With `scale_source=None` (default) scale.data is recomputed from `source` for `features` with the arithmetic of
  Seurat's default `ScaleData` fast path (`FastSparseRowScale` /
  `FastDenseRowScale`): sequential per-feature sums of x and x² over the cells in
  layer order, mean = sum/n, sd = sqrt((sumsq − sum²/n)/(n−1)), value =
  (x − mean)·(1/sd), rows with sd not > 0 set to 0, upper-only clip at 10, no
  regression. For `method='cca'` the
  scaling is joint over all cells (`ScaleData` on joined layers, `by.layer=FALSE`),
  which is what CCAIntegration reads. For `method='rpca'` the user scale.data is
  ignored by Seurat: `ScaleData` and `RunPCA(npcs = max(dims))` run on each batch;
  scTidy does the same.
- `scale_source` (CCA only): CCAIntegration reads the user's `scale.data` layer, so
  when that layer was made with `ScaleData(vars.to.regress = ...)` the anchors use
  the regressed values. Pass those values as `scale_source` (for example the
  `scale_data(route='seurat', vars_to_regress=..., mask_var='highly_variable')`
  layer, `'layer:scaled'`). Every `features` entry must be present and finite;
  the values are used as given for all cells, followed by the same per-batch
  `CheckFeatures` zero-variance screen. A non-None `scale_source` with
  `method='rpca'` raises, because Seurat 6.0.1 RPCAIntegration rescales each batch
  without regression. The record stores `scale_source` (`'recomputed'` for None).
  Oracle: `test_cca_scale_source_regressed_matches_seurat` (R `ScaleData` with
  `vars.to.regress`, R scale.data and PCA fed to scTidy, `integrated.dr` to 1e-10).

## Upstream to scTidy names

| Seurat 6.0.1 | scTidy |
|---|---|
| `IntegrateLayers(object, method = CCAIntegration)` | `run_seurat_integration(data, method='cca')`, `sctidy_object.run_seurat_integration` |
| `method = RPCAIntegration` | `method='rpca'` |
| layers from `split(f = batch)` | `batch_column` |
| `data` layer | `source` |
| `scale.data` layer | recomputed from `source`, or `scale_source` for CCA (see above) |
| `orig.reduction = "pca"` | `reduction='pca'` |
| `new.reduction = "integrated.dr"` | `key_added` (default `X_integrated_cca` / `X_integrated_rpca`) |
| `features` (`VariableFeatures`) | `features` (`var['highly_variable']`) |
| `normalization.method` | `normalization_method` (`'LogNormalize'` only) |
| `dims = 1:30` | `dims=30` |
| `k.anchor`, `k.score`, `k.filter = NA`, `max.features` | `k_anchor`, `k_score`, `k_filter=None`, `max_features` |
| `l2.norm` | `l2_norm` |
| `dims.to.integrate` (all columns) | `dims_to_integrate=None` or 1-based indices |
| `k.weight`, `sd.weight`, `weight.reduction = NULL` | `k_weight`, `sd_weight`, `weight_reduction=None` |
| `reference` (dataset indices) | `reference` (batch labels) |
| `sample.tree` (merge matrix) | `sample_tree` (same matrix; leaves are -1-based batch positions) |
| `preserve.order` | `preserve_order` |
| `nn.method = "annoy"` | `nn_method='exact'` |

## Outputs

`obsm[key_added]`: the integrated embedding in obs order, same width as the used
`dims_to_integrate`. `uns['sctidy']['integration']['run_seurat_integration'][key_added]`
is a JSON/h5ad-safe record with the method id
(`seurat_6.0.1_log_normalize_{cca|rpca}_integration_exact_v1`), all parameters with
their effective values, batch order and sizes, `reference` (sorted into batch order,
as Seurat sorts reference indices), the used `sample_tree`, the number of anchors
and the per-pair anchor counts. Copy by default; `inplace=True` writes into the
input; an existing key needs `overwrite=True`. Nothing is saved.

## Seurat behaviour reproduced

- Zero-variance screens. CCA: `RunCCA` calls `CheckFeatures` on the scale.data
  of both objects of every pair and drops a feature for that pair iff
  `RowVar` returns exactly 0 in either batch. RPCA: `RunPCA` → `PrepDR` keeps a
  feature in a batch iff `RowVar` of that batch's scale.data is > 0, and
  `ReciprocalProject` uses the features kept in both batches. A non-constant row
  never has zero variance. For a row of one repeated value c (typically a feature
  that is all zero within a batch) the C++ `RowVar` returns 0 iff its Eigen mean
  equals c bitwise; scTidy emulates Eigen's vectorized sum redux
  (`LinearVectorizedTraversal`, two packet accumulators, packet size 2 doubles =
  SSE2) and reproduces the decision of the reference build: Seurat 6.0.1 on R 4.6.2,
  x86-64 with SSE2 packets (checked against `Seurat:::RowVar` on constant rows and
  through the traced `CheckFeatures`/`PrepDR` results in the oracle). A Seurat
  build with AVX packets (4 doubles) can decide differently for such rows.
  The decision also needs the bitwise scale.data value, hence the ScaleData
  arithmetic above.
- `FindIntegrationAnchors` stops if a batch has no more than `max(dims)` cells;
  `rpca` forces `k.filter = NA` (a value raises); with `reference`, only pairs that
  include a reference batch are searched.
- Warnings and errors with Seurat's wording: fewer anchors than `k.weight` for a
  pair (k.weight lowered), anchor cells fewer than `k.weight` (`FindWeights`
  stop), `k.weight` larger than the smallest batch, `dims.to.integrate` beyond the
  reduction width (reset to all columns).
- Sample tree from anchor similarity and R `hclust` (complete linkage), then
  `AdjustSampleTree`; merges swap pairs by size unless `preserve_order=True`.
  With a strict subset of reference batches, the queries are mapped onto the
  integrated reference (`MapQueryData`); a single reference keeps its embedding.

## Validation

`tests/integration/test_seurat_integration_r_oracle.py` runs the real `IntegrateLayers` in
R 4.6.2 / Seurat 6.0.1 / SeuratObject 5.4.0 on a fixed-seed synthetic dataset
(4 batches of 150/125/110/104 cells, 200 features, 40-column PCA). Exact mode is
forced in R with `trace()`: `irlba`/`EigenGramPCA` replaced by base `svd` in
`RunCCA.default` and `RunPCA.default`, `nn.method = "rann"` in
`FindIntegrationAnchors` and `FindWeights`; the call counts and the neighbour
method of every `NNHelper` call are asserted. Configurations: CCA 2 batches;
RPCA 2 batches; CCA 3 batches and RPCA 4 batches with computed sample trees;
CCA 4 batches with `dims=12, k_anchor=4, k_score=20, k_filter=60, k_weight=40,
sd_weight=1.5, dims_to_integrate=1:15`; RPCA with one reference; CCA with two
references; RPCA with a user `sample_tree` and `preserve_order=True`; four
configurations with selected features set to zero within one batch (CCA 2 batches;
CCA 3 batches with a computed sample tree; CCA 4 batches with `k_filter`; RPCA 3
batches, also with a nonzero constant within a batch), chosen so that both the
"drop" and the "keep" RowVar decisions occur; and RPCA at default `k_weight=100`,
where both Seurat and scTidy stop with the same message. The feature sets returned
by `CheckFeatures` (per pair) and `PrepDR`/`PrepDR5` (per batch) are traced in R and
must equal scTidy's. A separate test compares the RowVar emulation with
`Seurat:::RowVar` on constant rows (n = 2 to 24562, 13 values each).

Tolerances: anchors (cells, datasets, order) must be identical; anchor scores
`atol=1e-12`; sample trees identical; integrated embedding `atol=1e-10`.
Measured on 2026-11-29 (all 12 configurations): anchors identical (378 to 4748
anchors per case), maximum anchor-score difference 6.7e-16, maximum
embedding difference 1.5e-14; CheckFeatures/PrepDR feature sets identical; the
k.weight error message is identical.

R default mode (irlba/EigenGramPCA + Annoy, unmodified) versus scTidy exact mode,
reported as a diagnostic only (zero-feature configurations: Jaccard 1.0,
embedding max |diff| 1.8e-7 and 2.2e-7 for CCA with default `dims`, 0.038 for
CCA with `k_filter`, 0.043 for RPCA): anchor sets identical in all configurations
(Jaccard 1.0); embedding max |diff| 2.2e-7 to 3.3e-7 for CCA with default `dims`
(irlba truncation), 0.021 for the custom CCA case (relative 2.0e-3), and 0.044 to
0.13 for RPCA (relative 4.3e-3 to 1.4e-2); with identical anchors this is consistent with the approximate per-batch
EigenGramPCA and Annoy neighbours in the weighting step.

## Limitations

- LogNormalize only; `SCT`, `JointPCAIntegration`, `weight.reduction` other than
  NULL and Annoy neighbours are not implemented.
- The keep/drop decision for features constant within a batch follows the
  SSE2 reference build (see above); results can differ from a Seurat build that
  sums with AVX packets.
- The dense scale.data is bounded by `max_dense_bytes`.
