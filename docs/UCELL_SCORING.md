# UCell scoring

`ucell_scoring.add_ucell_score` is a thin adapter over a **pinned upstream pyUCell 0.8.0 CPU-derived** backend in `_vendor/pyucell`; it does not run the external pyucell package or reimplement UCell. The official CPU ranking, scoring, signature helpers and joblib/loky chunk execution are retained; GPU branches/helpers and unrelated KNN smoothing are omitted. External pyucell is used only as a test oracle. No scanpy or torch import is required by this closure. The upstream MIT text, source URLs, SHA-256 hashes and exact extraction changes are packaged in `_vendor/pyucell/{LICENSE,NOTICE,SOURCE_MANIFEST.json}`. The backend writes `obs` and returns `None`, so the adapter runs it on a temporary AnnData containing only the selected expression matrix and its exact observation/feature axes, then aligns scores by `obs_names`.

## R UCell parity patches

Two documented changes (recorded in `SOURCE_MANIFEST.json`) make the vendored backend follow R UCell 2.18.0 (the R reference environment) rather than upstream pyUCell 0.8.0. The patches were first written against UCell 2.15.0; the 2.18.0 ranking and scoring code is identical (2.18.0 changes only input coercion to dgCMatrix, the default BiocParallel back end and a guard against passing a Seurat object to `ScoreSignatures_UCell`/`StoreRankings_UCell`):

- **Zero ties.** R ranks each dense cell column with `data.table::frankv(order=-1)`, so zero-expression genes share the rank of their tie block (`average`: n_nonzero + (n_zero + 1) / 2) and count at that rank whenever it is `<= max_rank`. Upstream pyUCell drops zeros unconditionally (treated as `max_rank`). The patch assigns the zero block its R rank and keeps it when `<= max_rank`. The results differ only when that rank is `<= max_rank`: small gene panels, bulk tables, `max_rank` close to the number of features, or cells with few detected genes relative to `max_rank`. For typical single-cell data (e.g. 20,000 features, `max_rank=1500`) the zero block ranks far above `max_rank` and scores are unchanged. One visible consequence: an all-zero cell scores above zero when its zero block ranks `<= max_rank`, exactly as in R.
- **Double precision.** Rank sums and scores are float64, as in R, rather than float32. Scores agree with R to about 1e-15, and exact ties between sample means of discrete UCell scores are preserved (relevant for Spearman sample correlations).

Validation: `tests/pp/test_ucell_r_oracle.py` runs `r_scripts/add_ucell_score.R` and `calculate_seurat_gene_score_correlation.R` in the R reference environment (R 4.6.2, UCell 2.18.0; tolerance 1e-12). Tiny-panel unit tests use a dense R-semantics reference (`tests/_ucell_r_reference.py`). Installed upstream pyUCell is used as an oracle only where the zero block cannot rank `<= max_rank`.

## Contract

- `source` is explicitly `X`, `layer:<key>`, or `raw`. Raw uses `raw.X` and `raw.var_names`, which may differ from the main axis. CSR, CSC, and dense matrices remain in their original storage; the complete expression matrix is never densified by the adapter.
- Matrix values must be finite, real, and nonnegative. Observation and feature IDs, signature names, and parsed signature genes must be unique nonempty strings.
- Signature entries use the official syntax: `GENE+` is positive and `GENE-` is negative; an unmarked gene is positive. Exactly one trailing sign is parsed; surrounding whitespace is rejected rather than silently stripped, and the remaining feature ID is matched exactly. Duplicate parsed genes and positive/negative conflicts are rejected. Signature gene collections must be sequence-like, not mappings or DataFrames. A completely absent signature is an error; partial absence warns and follows `missing_genes='impute'` or `'skip'`.
- `max_rank` is a positive integer and is never silently reduced to the number of features. Signature sizes are checked before backend execution. `ties_method` is limited to the CPU-supported SciPy values (`average`, `min`, `max`, `dense`, `ordinal`). Defaults use `device='cpu'`, `n_jobs=1`, and no random algorithm or seed. Only `n_jobs=1` is supported in this release; other values raise `ValueError`.
- Scores are named `<signature><suffix>`. `overwrite=True` is the default, matching the current R source; `overwrite=False` rejects existing result columns before computation. Only requested scores and explicitly requested rank storage are replaced. `inplace=False` returns an isolated same-type copy and leaves the source unchanged; `inplace=True` returns the same `sctidy_object` or AnnData reference. Existing `X`, layers, raw, obsm, and unrelated metadata are preserved.
- The upstream implementation clips negative combined scores to zero. Negative-only signatures therefore produce zero rather than signed negative scores.

## Explicit rank storage and reuse

Both `add_ucell_score(..., store_ranks=False, ranks=None)` and
`score_ucell_bulk(..., store_ranks=False, ranks=None)` retain their old default
scoring path. Opt-in paths use only the vendored `get_rankings` and
`compute_scores_from_ranks` (with the R parity patches above); the adapter
reimplements no ranking or U-statistic.

`store_ranks=True` puts one record in `adata.uns['ucell_ranks']` (also for a
sctidy_object input). It never writes ranks to layers: the official orientation
is **genes × cells**, not cells × genes. The record has exactly these fields:

- `matrix`: canonical CSR rank matrix; a stored zero denotes an unranked gene
  (rank above `max_rank`). Zero-expression genes carry their tie-block rank
  when it is `<= max_rank`, as in R. Nonzero ranks lie in
  `[1, min(max_rank, n_features)]`; fractional average ties are valid.
- `feature_ids`, `obs_ids`: ordered unique string arrays. Raw records use raw's
  independent feature axis and the input observation order.
- `max_rank`, `ties_method`, `source`: exact requested ranking parameters.
- `schema_version`: integer `1`.

The record contains no None values and supports native h5ad roundtrips. Scores
and rank-storage collisions are checked before backend computation and require
`overwrite=True`; this does not imply `inplace=True`. Copies isolate stored
ranks from the input/reused record. Default execution remains non-mutating.

Reuse is explicit: `add_ucell_score(data, signatures=new_signatures,
ranks=previous.uns['ucell_ranks'], ...)`. No old `uns` record is implicitly
reused. Fields, canonical CSR, finite nonnegative values, shape, ordered axes
and ranking metadata must match exactly; wrong order/axes/parameters are errors,
not invitations to reorder. **These checks do not authenticate that expression
values are unchanged.** The caller must ensure reuse is against the original
data; each explicit reuse warns about this limitation.

Opt-in paths require `n_jobs=1` because official rank APIs expose no worker
parameter. `chunk_size` is honored as the number of cells per official ranking
and scoring call (scoring only for reuse), without invented parallelism. All
stored ranks remain in memory; chunking is not an overall memory bound. The
default CPU path keeps its existing `n_jobs`/`chunk_size` forwarding.

## Bulk tables

`score_ucell_bulk` accepts a complete genes × samples DataFrame, optionally with
an explicit `gene_column` and matched `sample_metadata`. The default result
remains exactly `sample_scores`, `module_scores`, `group_scores` (the last is
None without metadata). Group scores are descriptive equal-weight sample means,
not tests. Only `store_ranks=True` adds a fourth `ranks` field (source `X`);
`ranks=record` alone does not add a return field. No AnnData is returned. Bulk
records use sample IDs as `obs_ids`. This Python bulk storage interface differs
from the R wrapper, which rejects bulk `store_ranks`.

GPU, R BiocParallel/`bpparam`, assay dispatch and `force_gc` are not implemented.
The adapter's tests cover synthetic dense/CSR/CSC, layer, raw-axis,
signed/clipped, ties, missing-gene, max-rank, h5ad, validation, copy, and
container cases. The comparisons are against the R UCell oracle, the R-semantics
reference, or upstream pyUCell where the two agree. This is functional backend
evidence on synthetic data, not a claim of biological accuracy on real data. R
assay dispatch, BiocParallel and `force_gc` remain unimplemented.
