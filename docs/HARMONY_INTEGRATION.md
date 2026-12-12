# Harmony embedding integration

`sc_integration.run_harmony` accepts native
AnnData or a thin sctidy_object and returns the same type. The wrapper's
`RunHarmony` delegates to this function. Default `inplace=False` returns an
independent copy, including ordinary nested metadata;
`inplace=True` explicitly returns and updates the input. Views may be copied but
not updated inplace. Backed input requires explicit `.to_memory()` first.

```python
from sctidy.integration.harmony import run_harmony
integrated = run_harmony(adata, batch_column='capture_batch',
                         reduction='pca', key_added='X_pca_harmony',
                         random_seed=0, n_clusters=3)
```

## Backends

`backend='harmonypy'` (default, unchanged behaviour) calls the vendored
harmonypy 0.0.10. `backend='harmony_r'` runs `sctidy.integration._harmony_r`, a pure-Python
port of **R harmony 2.1.0** (`RunHarmony` / `HarmonyMatrix` C++ core,
GPL-3). It reproduces R's float32 arithmetic, Armadillo's k-means
(`kmeans_centers` + 10 one-iteration `arma::kmeans` rounds, dead-mean
replacement) and the R Mersenne-Twister stream consumed through RcppArmadillo
(`randu`, `shuffle`, `randi`). For a given `random_seed` the result corresponds
to `set.seed(random_seed); RunHarmony(...)` in R with the same embedding and
batch labels; no R runtime is used.

To match Seurat 6.0.1 `IntegrateLayers(method = HarmonyIntegration)` use
`backend='harmony_r', lamb=None, max_iter_kmeans=20, epsilon_cluster=1e-5` and the
backend default `epsilon_harmony` (1e-2); Seurat passes `lambda = NULL` (harmony 2.1
estimates lambda automatically), `tau=0`, `block.size=0.05`, `sigma=0.1` and all input
dimensions. The reference script `run_seurat_integration.R` sets `harmony_lambda = 1`;
pass `lamb=1` to match it. `max_iter_kmeans`
corresponds to `harmony_options(max.iter.cluster)` (R default 4 when RunHarmony
is called directly; scTidy keeps 20 for both backends).

Batch levels are ordered like R factor levels in the C locale: numeric labels
numerically, all other labels by code point. `random_seed` must be in
0..2**31-1 for `harmony_r` (R `set.seed` integer range).

Validation (`tests/integration/test_harmony_r_port.py`, fixture from
`benchmarks/harmony_r/exporter.R`, R 4.6.2 / harmony 2.1.0 / RcppArmadillo
15.8.0.1): initial k-means centres are bitwise identical; corrected embeddings
agree to max relative error 1e-5 or better in three configurations (Seurat call,
RunHarmony defaults, two covariates); k-means round counts per iteration and
objectives (6 significant digits) match. On the Kang ifnb data
(~23,000 cells, 30 R PCs, seeds 1-5) the 20-NN Jaccard between the ported and R
embeddings was 0.9998-1.0 with identical iteration counts, versus 0.945 for
harmonypy-vs-R and 0.963 for R between seeds. Residual differences are
float32 summation-order noise; bitwise identity is not claimed.

The caller must prepare the input embedding. No normalization, PCA, graph, UMAP,
count correction or covariate regression runs implicitly. `X`, layers (including
spliced/unspliced), raw, obs, var, original PCA, and existing graph/embedding
families are preserved. Existing downstream outputs are retained, not certified
valid for the new representation. Choose an explicit technical batch column:
sample, library and condition are not inferred to be equivalent. Assess batch /
condition confounding scientifically; the adapter cannot identify causal
confounding and Harmony may remove biological signal when these are confounded.

`reduction` names an existing dense finite real ndarray or aligned DataFrame in obsm (`'pca'` reads `obsm['X_pca']`),
with string unique DataFrame columns and nonzero cell vectors. It fully selects
the dimensions; there is no separate n_pcs selector. `key_added` is the **exact
obsm key**, unlike dimensionality's logical family names that add `X_`.
Input/output dimensions are n_obs × input_dim. Source keys, PCA/UMAP families,
registered reductions, dimensionality-owned representations and graph source
references cannot be overwritten even with `overwrite=True`. Native Scanpy PCA
uses `X_pca`/`PCs`/`pca` by default and the exact custom key for
obsm/varm/uns; matching scores, loadings and variance structure protects that
physical custom key. scTidy logical PCA families retain their `X_` convention. Other existing
output keys require explicit overwrite. Recomputing a graph source requires a new
key and explicit downstream recomputation.

One `batch_column` is supported: observed finite numeric identities or nonempty
strings, including categorical columns with unused levels. Missing, empty,
bool, mixed-type or single observed batch values fail. Internal factorization
preserves group identity without modifying obs or coercing numeric groups into
possibly colliding user strings. Strict unique nonblank cell/feature IDs apply.

The harmonypy backend is lazily imported. Only the inspected **harmonypy 0.0.10** API and
Z_corr orientation are currently supported; other versions are explicitly
rejected pending review. No installation or upgrade is performed. Backend input
matrices and metadata are independent. Backend errors or malformed/nonfinite
output do not commit inplace results. Ordinary metadata is isolated, not arbitrary
custom objects with side-effecting deepcopy methods. Ordinary uns metadata
includes nested dict/list/tuple/arrays and DataFrame/Series object cells (also
inside the sctidy subtree); mutable cell contents are recursively isolated while
pandas dtype, index and categorical information are retained. This copy policy
is local to the Harmony adapter and does not change pandas or global deepcopy. The backend seeds NumPy's
legacy global RNG; the adapter restores caller state, but does not promise
concurrent thread RNG isolation or cross-hardware numerical identity. The `harmony_r` backend uses
its own R-compatible generator and does not touch NumPy's global RNG.

Scientific parameters are scalar `theta=None` (backend default 1, or >=0),
`lamb=None` (harmonypy: 1; harmony_r: R's automatic lambda estimation; or >0), `sigma=0.1` (>0), `n_clusters=None`,
`max_iter_harmony=10`, `max_iter_kmeans=20` (positive integers),
`epsilon_harmony=None` (1e-4 for harmonypy, 1e-2 for harmony_r),
`epsilon_cluster=1e-5` (positive finite tolerances).
`random_seed=0` is a non-bool integer in 0..2**32-1 (0..2**31-1 for harmony_r). Explicit n_clusters is 2..n_obs.
The backend default is min(round(n_obs/30),100); values below 2 are rejected with
an explicit-n_clusters instruction, not silently repaired. Boolean scientific numbers
are rejected. No catch-all backend kwargs or multi-version parity promise.

Latest h5ad-safe configuration is recorded at
`uns['sctidy']['integration']['run_harmony']`: config/backend version, input/output
keys, batch column/count, dimensions, scalar parameters, seed, effective cluster
count, `backend`, and `convergence` (`'not_certified'` for harmonypy;
`'converged'` or `'max_iter_reached'` for harmony_r, which also records
`n_iter`, `kmeans_rounds` and `batch_levels`). Backend defaults use the string
`backend_default`, not None. There is no fitted object, convergence certificate,
immutable run history or biological integration quality claim. An iteration cap
is not evidence of convergence.

The linear [synthetic notebook](../examples/harmony_integration_workflow.ipynb)
shows explicit PCA → Harmony → neighbors → UMAP. The validation runner discovers
it through its existing examples/*.ipynb mechanism. All tests use synthetic data;
real study integration and biological acceptance remain outside this delivery.
