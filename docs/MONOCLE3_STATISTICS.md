# Native Monocle3 statistics (bounded integration)

Source: Bio-Babel/Monocle3-python `11897dba008b4c1e00710b1b8178162a233ce138`;
official R Monocle3 is the scientific reference, not a runtime dependency.
See `licenses/monocle3/NOTICE.md` and `STATISTICS-SOURCES.json`.

## APIs and scales

- `monocle3_graph_test.run_monocle3_graph_test`: explicit `source` (`'X'` or `'layer:<key>'`), `reduction`,
  `neighbor_graph='knn'|'principal_graph'`, `method='Moran_I'|'Geary_C'`.
  Returns a feature-indexed DataFrame preserving noncolliding var metadata.
  Native graph testing is graph autocorrelation, **not** regression along PT.
  It does not infer regulon dynamics and never replaces them with average PT.
- `compute_monocle3_graph_weights` exposes row-standardized directed exact kNN; principal graph
  keeps kNN edges whose closest principal nodes coincide or are adjacent.
  It evaluates only observed edges, not a cell-square feasibility matrix.
  Self exclusion is by row ID; distance ties resolve by row position.
- Expression transform defaults to `log10(count/SF+0.1)` with positive finite
  `monocle3_size_factor`. `expression_transform='identity'` is explicit.
  Expression is densified one gene at a time, not as a cell-by-gene matrix.
- Moments use official `zero.policy=TRUE, adjust.n=TRUE`: zero outgoing rows
  remain in the data and mean/centering, but adjusted n excludes them.
  Moran explicitly computes n/S0. Its kurtosis uses total N, while Geary's
  uses adjusted n; Geary moments preserve total N at the locations used in
  the installed official helper. No normality fallback for invalid variance.
  Constant/NA/nonfinite/small-effective-n/nonpositive-variance tests fail with
  reason and NA; no I=0,p=1 fiction. BH includes only evaluable finite p-values.

## Expression models

`monocle3_models.fit_monocle3_models(adata, '~ x + C(group)', source='layer:counts', ...)`
returns a named dict with `table` (gene-local status/reason and feature metadata),
`models`, frozen `design_info`, `design`, `metadata`, `offset`, `responses`, and IDs.
It does not mutate the source AnnData. Model objects/design_info are in-memory
objects, not an h5ad serialization promise. Metadata NA or rank-deficient design
fails globally; invalid gene responses/nonconvergence fail that gene only.

All families default to an additive log(SF) offset, matching official Monocle3,
including Gaussian and Bernoulli. Set `use_size_factors=False` explicitly to
suppress it. A barcode-indexed `offset` Series adds to that baseline. Responses
are never silently divided by SF. Formula `offset()` is unsupported; pass it
explicitly. Formula safety and frozen natural-spline/categorical state reuse
existing Monocle2 helpers read-only: columns, `C`, `Q`, `ns`, interactions; no
arbitrary Python functions, R syntax, mixed random effects or formula offsets.

| family | response | coefficient inference | nested comparison |
|---|---|---|---|
| poisson | nonnegative integer | Wald z, scale 1 | chi-square LRT |
| quasipoisson | nonnegative integer | Pearson scale, Wald t | deviance difference / full Pearson scale, F |
| gaussian | finite real, raw scale | estimated scale, t | residual deviance F |
| binomial | Bernoulli 0/1 only | Wald z; separation detection | chi-square LRT |
| negbinomial | integer, explicit positive `nb_size` | fixed NB2 size, scale 1, z | fixed common-size chi-square LRT |

`get_monocle3_coefficient_table` applies BH across valid genes **separately per term**
(R `coefficient_table` and `compare_models` use the `p.adjust` default, Holm; BH is kept by decision).
`evaluate_monocle3_fits` reports deviance, Pearson chi-square, scale and residual df;
quasi log likelihood and AIC are NA. No quasi LRT is offered. `compare_monocle3_models`
requires a strict nested design subspace, identical family/NB size, gene order,
cells, responses and total offsets; BH is over valid gene comparisons.
`predict_monocle3_models` returns cells x genes with NA for failed fits, response or
link scale. Newdata uses the frozen design and requires an explicit total
indexed offset (including SF). Unknown levels, missing covariates, out-of-range
splines and nonfinite designs fail, rather than refitting a different basis.

### Estimated NB2 and zero-inflated extensions

`negbinomial, nb_size=None` now estimates NB2 alpha (variance `mu+alpha*mu²`,
size `1/alpha`) by statsmodels discrete maximum likelihood. Explicit positive
`nb_size` retains the fixed-size GLM semantics above. `zipoisson` and
`zinegbinomial` use statsmodels ZIP and ZINB-P (`p=2`), with a separate logit
`inflation_formula_str='~ 1'` by default; e.g. `'~ C(batch)'` is explicit.
ZINB estimates alpha; supplying `nb_size` to ZINB is rejected rather than ignored.
The total offset applies **only to the count component**, never to inflation.
This follows the upstream Python intercept-inflation default; official R pscl
without `|` may reuse count covariates for inflation. R comparisons must specify
both designs explicitly. No monocle3-python installation/import or R runtime call.

Observed information/covariance use statsmodels central-difference Hessian of
the true likelihood, not the current ZIP analytic cross-Hessian (which failed
real pscl SE parity under offsets). Both BFGS and L-BFGS starts must converge,
yield agreeing likelihoods, small
normalized scores, finite SEs and positive well-conditioned observed information.
All-zero genes, missing responses, no-zero inflation boundaries, near-zero alpha,
near-zero/one fitted inflation probabilities, nonconvergence and singular Hessians
are gene-local failures/NA. The numerical boundary cutoff is `1e-6` for alpha and
inflation probability, information eigenvalue `1e-8`, condition number `1e12`,
score per cell at most `max(1e-5,10*tol)`. These are conservative diagnostics, not
proof of global mixture optimality. Increasing `max_iter` cannot cure boundaries.

`get_monocle3_coefficient_table` includes `component=count|inflation|dispersion`; alpha is on
the original alpha scale, not log size. Dispersion SE is descriptive and its
zero-boundary Wald p/q/statistic are NA. BH groups by **component and term**.
`evaluate_monocle3_fits` reports true ll, `AIC=-2*ll+2*k`, fitted `alpha`/`nb_size`, and
`n_parameters` including every inflation coefficient and estimated alpha
(and Gaussian variance). `df_residual=n-k`; unavailable mixture deviance/Pearson
are NA, not a fabricated GLM diagnostic. `dispersion=1` is the likelihood scale,
not the estimated NB alpha.

`compare_monocle3_models` requires the same NB estimation mode/fixed size, exact ordered
cohort/response/total offset, strict nested full-rank count designs and identical
inflation design (columns and values). Estimated alpha is reestimated under both
models and counts toward each model's parameter count; it cancels in LRT df.
Cross-family comparisons, ZIP vs Poisson, estimated vs fixed NB, and changes to
inflation design are rejected. The reported chi-square LRT is asymptotic only
for interior regular fits, not a mixture-boundary test or a small-sample guarantee.

Prediction freezes both designs. `response` is marginal `(1-pi)*mu`, `count` is
conditional `mu`, `link` is conditional count eta, `inflation` is structural-zero
pi, and `zero` is total `pi+(1-pi)*P_count(0)`. Newdata requires an explicit
barcode-indexed total count offset; alpha/inflation parameters never multiply
the count design accidentally. Failed genes stay NA. See the linear synthetic
`examples/monocle3_model_extensions.py` (no saving).

Unsupported: grouped binomial trials, hurdle, mixed models, arbitrary contrasts,
R-specific formula environments, whole-R-package parity. Fixed-size NB does
**not** claim MASS::glm.nb equivalence. Mixed NB remains explicitly unsupported:
upstream raises NotImplementedError, statsmodels MixedLM is Gaussian and its
Bayesian count mixed backend is Poisson, not NB. Fixed patient effects are not
random effects.

## Gene modules and aggregation

`monocle3_gene_modules.find_monocle3_gene_modules` uses retained preprocessing loadings
`V * sqrt(explained_variance)` (= V*sdev), UMAP on genes, then exact gene kNN,
unweighted CPM Leiden and statistical partitions. It reuses the native reduction
and clustering implementations, not kmeans. `random_seed` is passed to UMAP, transform
and the isolated igraph worker subprocess.
Results are a native DataFrame with id/module/supermodule/dim_1/dim_2 and algorithm
metadata. Default `inplace=False` leaves all source metadata/barcodes/results
untouched; explicit True stores a detached uns table and rejects collisions.
Only genes with retained loadings are returned. UMAP is umap-learn, not R uwot
coordinate equality. k and UMAP neighbor count must be below retained gene count;
no silent truncation, no automatic resolution selection or parameter grid.

`aggregate_monocle3_gene_expression` requires unique ID-indexed gene/cell group Series;
subsets are explicit, unknown IDs/NA/duplicate IDs fail. Sparse indicator products
aggregate normalized expression; only the final module-by-group matrix is dense,
under `max_dense_bytes`. Normalization: none, size_only, or log10(count/SF+pseudocount) (R `normalized_counts`).
Arbitrary positive pseudocount includes implicit zeros analytically. Default gene
sum and cell mean; sum/mean supported on each axis. Optional row sample z-score
across groups with clipping; constant rows and single-group scales are NA.
Returns a named dict: expression, unscaled, gene_support, cell_support, parameters.
Support counts are features/cells, **not biological replicate counts**. Aggregates
are descriptive, not replicate-aware DE or regulon dynamic inference.

## Validation and plotting

`tests/trajectory/test_monocle3_statistics.py` covers synthetic failures, BH, masks, model
families, nesting, frozen predictions, aggregation and end-to-end
counts -> preprocess -> reduce -> cluster -> learn -> order -> graph statistics /
modules / models -> plotnine draw. `examples/monocle3_statistics.py` is synthetic
only and never saves plots automatically. Computation and plotting are separate.

