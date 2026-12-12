# Native Monocle3 alignment / residual / reducedMNN

```python
from sctidy.trajectory.monocle3_alignment import align_monocle3_cds
out = align_monocle3_cds(adata, reduction='monocle3_pca',
    alignment_group='batch', alignment_k=20,
    residual_model_formula_str='~ Q("bg.300.loading") + qc',
    output_key='X_monocle3_aligned', result_key='monocle3_alignment')
# Or sctidy_object(adata).align_monocle3_cds(...); default inplace=False.
```

Explicit existing embedding required, never infer PCA or mutate X/count layers.
Choose at least a residual formula or a batch column. Regression precedes MNN.
Output keys must be new. All cells/barcodes/metadata and original PCA survive.
Missing batch labels are rejected before any coercion; numeric labels stay numeric.
No Harmony, external monocle3-python, R production runtime, or global RNG use.
No seed argument is needed for deterministic exact neighbors and OLS.

## Residual semantics

One-sided **safe Patsy** syntax, not arbitrary R code. Quote dots/spaces exactly
with `Q("column.name")`; no dotted-to-underscore substitutions. `C(batch)` or
categorical dtype specifies factors; unused categories are removed. Intercept
is mandatory and retained. Reject missing/nonfinite referenced values, rank
aliases, saturated designs, and no-intercept formulas. Unreferenced NA is okay.
R Monocle3 always drops its first design column, even without an intercept;
this implementation rejects that scientifically ambiguous case rather than
mimic the bug. Safe formula scope inherits the existing scTidy validator;
only matched model matrices imply numeric parity. Do not assume R spline or
arbitrary contrast equivalence. Fit coefficients/design are recorded under
`uns[result_key]['residual']` (coefficients orientation: design x dimensions).
Dense embedding/design workspace is intentional; expression remains sparse.

## MNN semantics

True exact Euclidean mutual nearest neighbors, sequential left-fold merges,
per-MNN-anchor average correction, overall batch-vector variance projection on
both sides, accumulated previous-direction orthogonalization of later batches,
and tricube nearest-anchor local correction with ndist=3. No mean-alignment
substitution, cosine normalization or fresh PCA. k is positive integer, capped
independently to available batches and correction anchors, as in batchelor.

Merge order is categorical observed level order, otherwise sorted numeric or
Python Unicode string order; pass `batch_order` explicitly to override or match
R factors/locale. Mixed numeric/string labels require explicit order. Empty
unused categories are dropped. Single batch is an explicit unchanged copy.
No-MNN and zero/nonfinite overall correction direction raise; no silent
uncorrected concatenation, NaN output, or uniform-weight fallback. For finite
nonempty Euclidean batches with k>=1, at least a globally closest mutual pair
exists; no-pair rejection is a defensive invariant check. Exact duplicates and
boundary ties resolve by reference row ID, not necessarily R Kmknn tie order.
Singleton batches can be corrected, but their sample variance diagnostic is NA.

No auto.merge, restrictions, prop.k, custom merge tree, min.batch.skip or entire
batchelor API is provided. Batch confounded with biology can remove genuine
signal; MNN assumes shared populations and approximately orthogonal batch
variation. Inspect `mnn['merges']` diagnostics (string-indexed mapping for HDF5):
original zero-based row pairs, direction, standardized magnitude, effective k,
and per-original-batch lost variance before local smoothing. Zero original
variance yields NA/Inf ratio diagnostics, not fabricated zero loss. Direct
`reduced_mnn()` returns merges as a Python list; facade stores a mapping.

Memory: cKDTree rowwise exact kNN and tie expansion; sparse neighbor intersection.
No dense cell-by-cell distance matrix. Returned neighbors/pairs cost O(n*k);
large k approaching n intrinsically increases neighbor storage. Runtime tree
search may degrade in high dimensions; no large-data performance claim.

## Validation / limits

Synthetic two/three-batch, k=1 and k>small-batch actual R batchelor 1.22.0
comparisons agree in mutual-pair sets, coordinates and variance diagnostics to
floating-point tolerance. Residual comparison uses actual R Monocle3 1.4.26
align_monocle3_cds, including dotted/underscore collision columns and factor ordering.
These installed references are not asserted to equal the pinned R git commit.
Not a whole-package validation; ties, rank-deficient designs and unsupported
formula languages are not claimed numerically equivalent.

Runnable synthetic pipeline and separate draw: `python -m examples.monocle3_alignment`.
Licensing and mandatory attribution: `licenses/monocle3/ALIGNMENT-NOTICE.md`.
Estimated NB dispersion and zero-inflated/mixed models are not included or
silently enabled.
