# Predictive label transfer

## Distinct estimators

The APIs below remain the **reference PCA + uniform exact-kNN baseline**;
its scientific estimator is unchanged. The separate native, source-derived
anchor implementation is `sc_anchor_transfer.find_transfer_anchors` followed by
`transfer_anchor_labels`. See [ANCHOR_TRANSFER.md](ANCHOR_TRANSFER.md) for the
pinned Seurat 5.4.0 branch, exact-mode declaration and limitations. It is not a
full Seurat replacement. Do not relabel baseline kNN votes as anchor transfer.

The public `sc_anchor_transfer.run_seurat_label_transfer` wrapper defaults to
`features=None` (existing reference var['highly_variable'], in var order) and
`k_filter=200`, matching the R wrapper. It uses exact PCA/neighbors in place of
R's default approximate backends; no HVGs are computed automatically.
`reduction='pcaproject'|'rpca'|'cca'` and `weight_reduction` follow the R wrapper;
cca needs `weight_reduction='cca'` and jpca is rejected, both as in Seurat 5.4.0.

The scanpy route is `sc_ingest_transfer.run_scanpy_label_transfer`, a wrapper of
`scanpy.tl.ingest`: the query, centred on its own feature means, is projected onto the
reference PCA loadings and takes the most frequent label of its nearest reference cells in
the PCA space of the reference graph (`build_neighbors(route='scanpy', reduction='pca')`).
It writes `<prefix>predicted_id` and `X_pca_ingest`/`X_umap_ingest`; it reports no scores.
The neighbour search is pynndescent's approximate search, not the exact search of
`sc_label_prediction`.

`sc_label_prediction` offers reference-only PCA followed by exact Euclidean kNN with uniform votes. It is not anchor transfer, integration, calibrated probability, accuracy validation, or OOD detection. The caller must assert `same_scale=True` and describe shared units and preprocessing; no transformation is inferred.

```python
from sctidy.annotation.label_prediction import predict_cell_labels, apply_cell_label_prediction

predictions = predict_cell_labels(
    reference, query, label_column="cell_type",
    reference_source="layer:lognorm", query_source="layer:lognorm",
    same_scale=True, scale_description="same log-normalized units",
)
result = apply_cell_label_prediction(query, predictions)
```

Sources are explicitly `X`, an existing `layer:<key>`, or `raw`. Features are exact IDs; omitted features use the reference-ordered intersection. PCA fits sorted reference cells only, centers by the reference mean, uses full SVD and does not scale features. Query values are only projected. `random_seed` defaults to 42, accepts backend-compatible integers from 0 through 2**32-1, and is recorded. Reference labels must be complete, homogeneous nonblank strings or non-bool integers; zero is a valid class.

Neighbors are exact Euclidean distances in reference PCA scores. All reference distances are retrieved per query and sorted by distance then canonical reference cell ID. The first `n_neighbors` receive equal votes, including exact zero-distance neighbors. Ties among classes use lexical string or ascending integer class order. `vote_support` and `vote_margin` are vote fractions, not probabilities. `min_support` and `min_score_margin` are inclusive rejection thresholds; either failed rule writes an unassigned `predicted_label` while preserving the winner and vote statistics. The margin is the normalized difference between the top two class vote counts, not a calibrated score.

The conservative float64 workspace estimate is checked before selected matrices are materialized. It bounds algorithm-accounted arrays, not process RSS. Runtime is O(query cells x reference cells x components); no approximate-neighbor backend is used. In-memory ndarray and CSR/CSC sources are accepted; backed and lazy storage is rejected. Inputs are read-only.

Prediction and application are separate. Apply requires the exact complete five-column schema, aligned unique `obs_id` index, and provenance attrs emitted by prediction. It validates the entire table before preparing a detached candidate, preserves ordinary metadata including NA masks and categories, and changes only five prefixed obs columns. Copy is default; `inplace=True` changes only obs after successful preparation. `sctidy_object` provides lazy `predict_cell_labels` and `apply_cell_label_prediction` methods. No model object, automatic IO, registry update, persistence, or evaluation is provided.
