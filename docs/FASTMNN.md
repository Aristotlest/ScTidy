# Native batchelor 1.30.0 fastMNN / reducedMNN (batches 9, 11)

```python
from sctidy.integration.fastmnn import run_fastmnn

run_fastmnn(data, *, batch_column, source=None, reduction=None, features=None,
            k=20, prop_k=None, cos_norm=True, n_dist=3, n_comps=50, weights=None,
            merge_order=None, auto_merge=False, min_batch_skip=0,
            correct_all=False, get_variance=False, nn_method='kmknn',
            key_added='X_fastmnn', overwrite=False, inplace=False,
            max_dense_bytes=4294967296)
```

A native Python port of the single-object paths of Bioconductor batchelor
1.30.0: `fastMNN(x, batch = ...)` (cosine normalization, multi-batch PCA and
mutual-nearest-neighbour correction) when `source` is given, and
`reducedMNN(x, batch = ...)` (the same correction applied to an existing
embedding, no cosine normalization or PCA) when `reduction` is given. The
arithmetic is taken from the installed R code of batchelor 1.30.0 and the
exact-mode routines it reaches in BiocNeighbors 2.8.0, BiocSingular 1.30.0
and the knncolle, knncolle_kmknn, kmeans (CppKmeans) and aarand headers of
assorthead 1.8.0. No R runtime is used; R is only
the test oracle. Licences and ported functions: `licenses/batchelor/NOTICE.md`.

This is a separate method from the Monocle3-derived `reduced_mnn` /
`align_monocle3_cds` (batchelor 1.22.0 via Monocle3 `align_cds`), which is
unchanged.

Reference: Haghverdi L, Lun ATL, Morgan MD, Marioni JC (2018). Batch effects in
single-cell RNA-sequencing data are corrected by matching mutual nearest
neighbors. Nature Biotechnology 36:421-427. doi:10.1038/nbt.4091

## Inputs

* `data`: AnnData or `sctidy_object`, in memory, unique `obs_names`.
* Exactly one of:
  * `source`: `'X'`, `'raw'` or `'layer:<key>'`, the explicit
    log-expression values (R `logcounts`), dense or CSR/CSC; never counts.
  * `reduction`: name of an existing embedding such as `'pca'` (obsm
    `X_pca`; storage keys are rejected as elsewhere in scTidy). `features`,
    `cos_norm`, `n_comps`, `weights`, `correct_all` and `get_variance` must
    stay at their defaults in this mode (R `reducedMNN` has no such step).
* `batch_column`: obs column used as R `batch`. Batches are ordered as R
  `factor(batch)`: categorical levels in order (unused levels dropped),
  otherwise sorted values. Every batch needs at least two cells.
* `features=None` uses the boolean `var['highly_variable']` in var order
  (R `subset.row`). R's own default `subset.row = NULL` (all genes) is
  `features=list(adata.var_names)`.

## Upstream -> scTidy names

| batchelor 1.30.0 | scTidy |
| --- | --- |
| `fastMNN(x, batch)` | `run_fastmnn(data, source=..., batch_column=...)` |
| `reducedMNN(x, batch)` | `run_fastmnn(data, reduction=..., batch_column=...)` |
| `batch` | `batch_column` (obs column) |
| `subset.row` | `features` (default: `var['highly_variable']`) |
| `k`, `prop.k`, `ndist` | `k`, `prop_k`, `n_dist` |
| `cos.norm` | `cos_norm` |
| `d` | `n_comps` |
| `weights` (`NULL` / `FALSE` / named numeric / list tree) | `weights` (`None` / `False` / mapping or `pandas.Series` label -> weight / nested list of labels) |
| `merge.order` (names, flat or nested list) | `merge_order` (batch labels, flat or nested list) |
| `auto.merge` | `auto_merge` |
| `min.batch.skip` (`NA` = no check) | `min_batch_skip` (`None` = R `NA`) |
| `correct.all` | `correct_all` |
| `get.variance` | `get_variance` |
| `BSPARAM` (default `IrlbaParam()`) | fixed: exact SVD = `ExactParam()` |
| `BNPARAM` (default `KmknnParam()`) | `nn_method`: `'kmknn'` (default) = `KmknnParam()`, `'exhaustive'` = `ExhaustiveParam()` |
| `reducedDim(out, "corrected")` | `obsm[key_added]` |
| `rowData(out)$rotation` | `varm[key_added + '_rotation']` (or record `rotation` for `source='raw'`) |
| `metadata(out)$merge.info` (`left`, `right`, `pairs`, `batch.size`, `skipped`, `lost.var`) | record `merges['1'..]` (`left`, `right`, `pairs_left`, `pairs_right`, `n_pairs`, `batch_size`, `skipped`) and `lost_var` |
| `metadata(out)$pca.info` (`var.explained`, `var.total`) | record `var_explained`, `var_total` (with `get_variance=True`) |
| `assay(out, "reconstructed")` | not stored (= corrected @ rotation.T) |

## Outputs

* `obsm[key_added]`: corrected embedding, cells in input order (R restores
  the original order after merging).
* With `source`: `varm[key_added + '_rotation']` (genes x `n_comps_used`; rows
  of genes that were not used are zero unless `correct_all=True`, which fills
  them with R's `get.all.genes` rotation). For `source='raw'` the rotation and
  its gene list are stored in the record (`rotation`, `rotation_features`)
  because raw has its own var axis.
* Record `uns['sctidy']['integration']['run_fastmnn'][key_added]`
  (JSON/h5ad-safe): method id (`batchelor_1.30.0_fastmnn_exact_v1` or
  `batchelor_1.30.0_reducedmnn_exact_v1`), all parameters (`prop_k`, `min_batch_skip`
  and `merge_order` are `None` when unset; `merge_order` otherwise as text such as
  `"(B3, (B1, B2))"`), `batch_order`, `batch_sizes`, the weight
  vector used, `n_comps_used`, `nn_method` with a text description (`nn`),
  per merge the left/right batch labels, the MNN
  pairs as 0-based obs positions (R: 1-based positions in the input), the
  batch magnitude (`None` when not checked) and `skipped`, and `lost_var`
  (merges x batches, batch order).
* Copy by default; `inplace=True` writes into and returns the input; existing
  outputs (obsm key, rotation key or record) need `overwrite=True`; nothing is
  saved. The input is never modified on the copy path.

## Reproduced behaviour

* **Cosine normalization**: l2 norm per cell over the selected features,
  `x / max(1e-8, l2)`; with `correct_all` the same factors scale the other
  genes (`.apply_cosine_norm`).
* **Multi-batch PCA** (`.process_single_matrix_for_pca`): centre = weighted
  mean of the per-batch feature means; cells are scaled by
  `sqrt(n_batch / weight_batch)`; exact SVD of the features x cells matrix;
  PCs = centred^T U (unscaled cells); `d` above min(features, cells) is capped
  with R's warning "more singular values/vectors requested than available".
  `var.explained = d^2 / nbatches`, `var.total = sum(scaled^2) / nbatches`.
* **Weights**: `None` = equal, `False` = cell counts, a label mapping (R named
  vector), or a nested list tree whose weight is split equally among children
  (`.get_list_weights`). An unnamed numeric sequence is rejected: in R's
  single-object path the vector is indexed by batch name (`weights[b]`), so
  unnamed weights give `NA` and `svd` fails ("infinite or missing values").
* **Merge order**: progressive in batch order by default; a flat
  `merge_order` merges progressively; nested lists form a tree that is
  binarized as `.binarize_tree` and merged depth-first, second child first
  (`.get_next_merge`). `auto_merge` counts MNN pairs for all batch pairs
  (left re-orthogonalized cumulatively as in `.count_mnn_pairs`), merges the
  first maximum in column-major order of the lower triangle, and updates the
  counts after every merge (`.update_remainders`). `merge_order` together
  with `auto_merge` is rejected (R silently ignores `merge_order`).
* **Per merge** (`.fast_mnn_core`): per-batch variances; orthogonalization of
  each side against the other's previous batch vectors; MNN pairs with
  `k1 = choose_k(k, prop_k, n_left)`, `k2 = choose_k(k, prop_k, n_right)`;
  average correction per right cell; overall batch vector = column means;
  batch magnitude and skip when below `min_batch_skip`; centring both sides
  along the batch vector; tricube-weighted correction of the right side
  (bandwidth = distance to neighbour `ceiling(k/2)` x `n_dist`, at least 1e-8);
  `lost.var = 1 - new/old`. A merge without MNN pairs raises (R fails too).
* **Neighbour search**: exact Euclidean; raw distance = sequential sum over
  dimensions of squared differences, reported distance = square root (knncolle
  `EuclideanDistance`); `k` above the number of points is capped with R's
  warning "'k' capped at the number of observations".
* **R arithmetic paths**: sums, means, column means and row sums are
  accumulated sequentially in long double as R does, `x %*% v` uses BLAS
  dgemv on column-major storage, and `x^3` uses C `pow`. With numpy's pairwise
  sums, the corrected values after a merge differed from R in the last bits
  and distances that were exactly tied before the merge resolved differently
  in the next merge; with R's paths they match.

### Neighbour search method and tie rule (`nn_method`)

Both methods are exact Euclidean searches: they return the same neighbours and
distances, and **`nn_method` only changes results when distances are exactly
tied** (neighbours listed in a different order, or a different choice among
points tied at the k-th distance). On continuous data both give identical MNN
pairs and corrections (every non-tie oracle configuration; ifnb probe below).

* `'kmknn'` (default) = R's default `BNPARAM = KmknnParam()`, ported from the
  installed BiocNeighbors 2.8.0 / assorthead 1.8.0 C++ (`sctidy/_r/knncolle_kmknn.py`,
  `sctidy/_r/mt19937_64.py`): `ceil(sqrt(n))` k-means centres from
  `InitializeKmeanspp` (`std::mt19937_64` seeded 6523, aarand
  `standard_uniform`) refined by `RefineHartiganWong` (10 iterations, 50
  quick-transfer iterations; vantage-point tree `QuickSearch` with libstdc++
  `std::nth_element`); points reordered by (cluster, distance to centroid,
  input index); queries visit centres by increasing distance with
  triangle-inequality pruning and keep the k best in knncolle's
  `NeighborQueue`. Exactly tied neighbours are therefore ordered (and
  truncated at the k-th distance) by their position in the KMKNN index.
  Identical points share a cluster and a distance to the centroid, so exact
  duplicates are still ordered by input index; only distinct points at the
  same distance (e.g. grids) can be ordered differently from `'exhaustive'`.
  The index is rebuilt for every R `queryKNN` call site (both directions of
  the MNN search, the tricube step, `auto_merge` pair counts), as in R.
* `'exhaustive'` = `ExhaustiveParam()` (knncolle brute force): among exactly
  equal distances the lower data index is kept and listed first. This is the
  batch-9 rule; the code path is unchanged (bit-identical output on all oracle
  fixtures).

The arithmetic follows the C++ (double precision, no FMA: the installed
`BiocNeighbors.so` was built by gcc 16.2.0 with `-O2 -march=nocona`), so the
k-means centres, the index order and every reported distance are bit-identical
to R (`tests/_r/test_knncolle_kmknn.py`, via `saveIndex()`).

### Singular-vector signs

R (`svd`, LAPACK dgesdd) and scTidy (`scipy.linalg.svd(lapack_driver='gesdd')`)
both return LAPACK's signs without a convention; different BLAS/LAPACK builds
may flip individual components. Every MNN step is a function of Euclidean
distances and projections, so the corrected embedding is exactly
sign-equivariant per component. The oracle aligns signs per component by the
rotation inner product before comparing (one flipped component in three of the
thirteen fastMNN configurations).

### `deferred`

`fastMNN(deferred = TRUE)` (default for the exact SVD here) only changes how R
represents the centred/scaled matrix (`ScaledMatrix` versus `DelayedArray`);
the oracle found at most 1.0e-13 difference in the corrected embedding between
`deferred = TRUE` and `FALSE`, and scTidy matches both within 1e-10.

## Not ported

Non-default `KmknnParam` options (`distance`, k-means initialiser/refiner
options), `VptreeParam`, approximate `BNPARAM` (Annoy, HNSW), `IrlbaParam` /
`RandomParam` (R's default `BSPARAM` is `IrlbaParam()`), `restrict`,
`BPPARAM`, list or multi-object input, `d = NA`, the `reconstructed` assay,
`mnnCorrect`, `clusterMNN`, `correctExperiments`, `quickCorrect`. No graph,
clustering or UMAP is computed.

## Precision and validation

`tests/integration/test_fastmnn_r_oracle.py` runs live R 4.6.2 / batchelor 1.30.0 with
`BSPARAM = ExactParam()` on fixed-seed synthetic log-expression (630 cells,
5 batches, 300 genes, 250 features) passed as raw float64. Exact mode is
enforced with `trace()`: every SVD goes through `runExactSVD`, `runIrlbaSVD`
is never called, and every `queryKNN` call receives the requested `BNPARAM`
class. Nineteen configurations (13 fastMNN, 6 reducedMNN): two to five batches,
default/progressive/tree merge orders, `auto_merge`, `cos_norm=False`,
custom `k`/`n_dist`/`d`, `prop_k`, `min_batch_skip` with one skipped merge,
`min_batch_skip=NA`, named/tree/`FALSE` weights, `correct_all` with
`get_variance`, a 15-cell batch (k capped with warning), and four tie-heavy
fixtures with exactly tied distances in both the MNN search and the tricube
step: a coarse 3-D grid, a coarse 2-D grid with `auto_merge`, a coarse 4-D grid
of duplicated rows with `prop_k`, and fastMNN on duplicated expression cells.
Every configuration is run twice: R default `KmknnParam()` against scTidy's
default `nn_method='kmknn'`, and `ExhaustiveParam()` against
`nn_method='exhaustive'`. Criteria: MNN pairs (order included), merge order,
`skipped` and warnings identical; rotation, corrected embedding, `lost.var`
and `batch.size` within 1e-10 after sign alignment (observed maxima:
corrected 2.4e-12 without cosine normalization, otherwise below 5e-14);
variance explained within relative 1e-12. On the three grid fixtures
`KmknnParam()` and `ExhaustiveParam()` give different pairs (corrected
embeddings differ by up to 0.069, 0.91 and 0.66) and scTidy matches each
(maximum corrected difference 5.3e-15); on the duplicated-cell fixture both R
methods agree, as expected for exact duplicates.

`tests/_r/test_knncolle_kmknn.py` checks the components against R `buildIndex(x,
KmknnParam())` + `saveIndex()` and `queryKNN` / `findKNN`: centres, cluster
sizes, offsets, observation order and distances to centroids bit-exact, and
neighbour indices (order included) and distances bit-exact for k in {1, 3, 10,
n} on Gaussian, grid, duplicated, all-identical and 1-D lattice data and on
1-3 point edge cases; `std::mt19937_64` passes the standard's check value
(10000th output for seed 5489 = 9981545732273789042).

R's default mode (`IrlbaParam()`, `set.seed(1000)`) versus scTidy exact on
the same data: identical MNN pairs, corrected embedding difference
1.1e-8 (two batches) and 4.1e-8 (three batches), i.e. the irlba convergence
tolerance.

Real-data probe (not part of the test suite): GSE96583 batch 2 (ifnb), 4000
demuxlet singlets per condition (ctrl, stim; `numpy.random.default_rng(20261129)`),
log1p(count / total x 1e4), the 2000 highest-variance genes as `features`,
batch = condition, defaults otherwise. scTidy default (`nn_method='kmknn'`)
against R `fastMNN(BSPARAM = ExactParam())` with R's default `KmknnParam()`:
all 12465 MNN pairs identical in order, corrected embedding max difference
3.6e-14 (values up to 0.69), rotation 1.1e-13, `lost.var` and `batch.size`
2.2e-16, one sign-flipped component. `nn_method='exhaustive'` against
`ExhaustiveParam()`: the same figures; on these data (no exact ties) the two
scTidy methods give bit-identical output. Single-thread time: scTidy 9.1 s
(`'kmknn'`; 13.6 s for the first call in a process, including numba
compilation) and 15.8 s (`'exhaustive'`); R 13.6 s (`KmknnParam()`) / 12.3 s
(`ExhaustiveParam()`). R's default `IrlbaParam()` on the same data: identical
pairs, corrected difference 8.8e-7.
