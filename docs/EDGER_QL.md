# edgeR 5.0.0 quasi-likelihood port (`method='edger_qlf'`, Milo `solver='edger'`)

`run_pseudobulk_de` and `run_pseudobulk_design_de` accept `method='deseq2'` (default; the native DESeq2 1.54.0 port in `sctidy/_vendor/deseq2`; `'pydeseq2'` is a deprecated alias with identical results and a `FutureWarning`) or `method='edger_qlf'`. The second runs a native Python port of the edgeR 5.0.0 quasi-likelihood pipeline in `sctidy/_vendor/edger` (GPL (>=2), with LICENSE, NOTICE and SOURCE_MANIFEST.json recording the SHA-256 of every edgeR source file read). R is not needed at runtime; R edgeR 5.0.0 is used only as a test oracle.

```python
run_pseudobulk_de(..., method='edger_qlf', robust=False)
run_pseudobulk_design_de(..., method='edger_qlf', robust=False)
```

## Pipeline

The validation, design construction and contrast are the same as for the DESeq2 route. The counts of the selected group (samples x features) then follow edgeR:

1. `filterByExpr(y, design)` with `min.count=min_count` and the other edgeR defaults (`min.total.count=15`, `large.n=10`, `min.prop=0.7`, the edgeR 5 cap of 40 samples). The required sample support is `1/max(hat(design))`. `min_samples` and `alpha` are not used by this method.
2. `y[keep, , keep.lib.sizes=FALSE]`: library sizes are recomputed on the kept features.
3. TMM normalisation (`normLibSizes`, automatic reference), through the existing scTidy TMM port.
4. `glmQLFit(y, design, robust=robust)` with `legacy=FALSE`:
   - AveLogCPM;
   - common Cox-Reid dispersion from the most abundant genes;
   - average QL dispersion from two prior updates;
   - GLM fit at the scaled dispersion with prior.count 0.125;
   - bias-adjusted deviances and residual df (QL weights);
   - `squeezeVar` with an AveLogCPM trend (vendored limma `squeeze_var`, `legacy=FALSE`).
5. `glmQLFTest`:
   - coefficient test for a unit contrast, `contrast=` otherwise (limma `contrastAsCoef`);
   - `df.total = pmin(df.prior + df.residual.adj, sum(df.residual))`;
   - with `fc=1` the TREAT/upshot branch of `glm_ftest_mat` is inactive. The branch is ported and tested, but it is not exposed through the public API.

## Output columns

The six common columns are kept for every source feature, in source order. Filtered-out features have NaN statistics.

| Column | edger_qlf content |
| --- | --- |
| `base_mean` | mean over samples of counts / (TMM effective library size / geometric mean of the effective library sizes) |
| `log2_fold_change` | edgeR `logFC`: contrast dot coefficients / log 2, from the glmFit with prior.count 0.125 |
| `lfc_se` | NaN (the QL F-test reports no standard error) |
| `stat` | quasi-likelihood F statistic |
| `p_value` | QL F-test p-value |
| `fdr` | Benjamini-Hochberg over the filterByExpr-passing features |
| `passed_filter` | filterByExpr result |
| `log_cpm` | edgeR `AveLogCPM` (extra column, edger_qlf only) |

`attrs` records the following, alongside the common design attrs:
- `method` and `backend`;
- `filtering` and `normalization`;
- `norm_factors`;
- `robust`;
- `dispersion` (common NB dispersion);
- `average_ql_dispersion`;
- `df_prior`;
- the column definitions above;
- `fdr_scope`.

The DESeq2-route-only attrs `size_factors_fit_type`, `size_factors_rule`, `alpha`, `backend_version`, `cooks_two_group_heuristic` and `dispersion_*` are omitted.

## Agreement with R edgeR 5.0.0

`tests/stats/test_edger_ql_port.py` runs R edgeR 5.0.0 (limma 4.0.0, R oracle environment from `tests/_paths.py`) on synthetic negative binomial counts. It compares every quantity of the pipeline:
- the filter mask;
- `norm.factors`, `AveLogCPM`, `dispersion` and `average.ql.dispersion`;
- `coefficients`, `unshrunk.coefficients`, `fitted.values` and `deviance`;
- `df.residual.adj`, `deviance.adj`, `s2.post`, `s2.prior`, `df.prior` and `df.total`;
- `logFC`, `F`, `PValue` and the BH FDR.

The scenarios are:
- two groups, with and without `robust`, filtered and unfiltered (all-zero, low-count and one-sided genes);
- three groups with a contrast;
- a paired subject design;
- the TREAT branch;
- the public APIs.

The tolerance is `|diff| <= 1e-6 |R| + 1e-7` (P-values and FDR: relative only). Most quantities agree to between 1e-9 and 1e-14 relative.

The largest observed differences come from genes that are zero in a whole block of libraries of the paired design. There the fitted values tend to zero and the Levenberg fit is ill-conditioned. Rounding differences between this port's Cholesky and R's OpenBLAS LAPACK are amplified there:
- the common dispersion moves by about 1e-7 relative;
- coefficients of order 1e-5 differ by up to about 6e-5 relative (3e-8 absolute).

Without such genes the same design agrees to about 1e-8. Variance squeezing differs by about 3e-7 relative in `df.prior`, because limma's `optimize` is replaced by scipy's bounded Brent minimiser in the vendored `squeeze_var`.

## estimateDisp and `glmQLFit(legacy=TRUE)` (Milo `solver='edger'`)

The same package also ports the classic edgeR quasi-likelihood path that R miloR 2.10.0 `testNhoods` runs (`DGEList(lib.size)` → `calcNormFactors(TMM)` → `estimateDisp(y, design)` → `glmQLFit(y, design, robust=TRUE, legacy=TRUE)` → `glmQLFTest`). It is used by `run_milo_da(..., solver='edger')` (docs/MILO.md) and is not exposed through the pseudobulk APIs.

- `edger.estimate_disp` (`R/estimateDisp.R`, `estimateDisp.DGEList` → `estimateDisp.default` with a design, and `WLEB`):
  - genes with `rowSums >= min.row.sum` (5);
  - a 21-point grid `0.1 * 2^seq(-10, 10)`;
  - the GLM at dispersion 0.05 locates zero fitted values; genes are grouped by zero pattern (`.comboGroups`), and the design is reduced to the non-zero libraries (`qr` pivot and rank, LINPACK `dqrdc2`, tol 1e-7);
  - `adjustedProfileLik` with the previous grid point's coefficients as starting values (`fit_apl`: `fit_glm_mat` with `start` + `compute_adj_profile_ll`);
  - common dispersion by `maximizeInterpolant` of the column sums (`interpolator.c`, with the FMM cubic spline of `spline.f`);
  - trend by `locfitByCol(degree=0)` against AveLogCPM with `span = chooseLowessSpan(n)` (`locfit_lite.c`, including R's `rsort_with_index` and the adaptive vertex tree); `trend.method='movingave'` (`movingAverageByCol`) and `'none'` are also ported;
  - `prior.df` from `squeezeVar` of `deviance / .residDF` at the trended dispersion; tagwise dispersions from `l0 + prior.n * m0`; `robust=TRUE` as in R (`prior.n > 1e6` guard, `Inf` for unselected genes).
- `edger.glm_ql_fit_legacy` (`R/glmQLFTest.R`, `legacy=TRUE` branch): `glmFit` at the trended dispersion (prior.count 0.125), `df.residual.zeros = .residDF(fitted < 1e-4 & counts < 1e-4, design)`, `s2 = deviance / df` (0 where df is 0) and `squeezeVar(legacy=TRUE)` with AveLogCPM as covariate.
- `edger.glm_ql_ftest` on a legacy fit uses the NB dispersion unscaled and `df.residual.zeros`, and applies the Poisson bound: genes with `s2.post * (1 + disp * mu) < 1` in any library (`.isBelowPoissonBound`, `check_poisson_bound`) are refitted with dispersion 0 from the unshrunk coefficients and tested with `glmLRT` (`edger.glm_lrt`, including the `qr.Q(complete=TRUE, Dvec)` reparametrisation for contrasts); their p-value is the larger of the two.

`tests/stats/test_edger_estimate_disp.py` compares with R edgeR 5.0.0:
- the helpers `maximizeInterpolant`, `locfitByCol` (spans 0.3, 0.7 and the default, a covariate with ties), `movingAverageByCol` (odd and even widths), `chooseLowessSpan` and `.residDF`: identical (difference 0);
- the full pipeline `DGEList` → [`filterByExpr`] → `normLibSizes` → `estimateDisp(robust)` → `glmQLFit(legacy=TRUE, robust)` → `glmQLFTest`, on ten scenarios (two groups, three groups with a contrast, paired subjects and a batch design; filtered and unfiltered with all-zero, low-count and one-sided genes; robust and non-robust; Poisson counts where the Poisson bound is active).

Every compared quantity (common, trended and tagwise dispersions, `prior.df`, `prior.n`, `span`, `AveLogCPM`, `deviance`, `df.residual.zeros`, `s2.post`, `s2.prior`, `df.prior`, `df.total`, the Poisson-bound genes, `logFC`, `logCPM`, `F`, `PValue` and the BH FDR) meets `|diff| <= 1e-6 |R| + 1e-7` (P-values and FDR: relative only). The largest relative differences are `prior.df`/`prior.n` 2.8e-7 and tagwise dispersion 1.7e-7 (robust, three groups unfiltered: the `optimize`/`uniroot` replacements of the vendored `squeeze_var`), F 1.1e-8, logFC 1.6e-12 and PValue 4.8e-11; the common and trended dispersions agree to 3e-14.

## Scope and deviations

- The `legacy=FALSE` path is the one used by `method='edger_qlf'`; `legacy=TRUE` is used only by Milo `solver='edger'`. Observation weights are fixed at 1, and offsets come only from library sizes and normalisation factors.
- Not ported:
  - the classic (design-free) mode of `estimateDisp`, its `loess` and `locfit.mixed` trends (local fits of degree > 0) and `legacy.span`;
  - the other dispersion estimators (`estimateGLM*Disp`, `dispCoxReid*`, ...);
  - `exactTest` and `glmTreat`;
  - binomial QL weights;
  - plotting.
- Non-converged GLM fits return the last iterate as in the C code, without R's warning. With starting values, the one-group Newton iteration of the C code leaves the coefficient unassigned when it does not converge; the port returns the last iterate there as well.
- `estimate_disp` raises `ValueError` where R returns NA dispersions with a warning (no residual df) or stops with an unrelated error (no gene reaches `min.row.sum`). `locfitByCol` windows without positive weights are interpolated with a warning, as in `locfit_lite.c`.
- The upper F quantile of the TREAT branch is computed from the beta quantile, the same identity R uses.

## References

- Chen Y, Chen L, Lun ATL, Baldoni PL, Smyth GK. edgeR v4: powerful differential analysis of sequencing data with expanded functionality and improved support for small counts and larger datasets. Nucleic Acids Research 53(2):gkaf018 (2025). doi:10.1093/nar/gkaf018
- Lund SP, Nettleton D, McCarthy DJ, Smyth GK. Detecting differential expression in RNA-sequence data using quasi-likelihood with shrunken dispersion estimates. Statistical Applications in Genetics and Molecular Biology 11(5) (2012). doi:10.1515/1544-6115.1826
- Robinson MD, McCarthy DJ, Smyth GK. edgeR: a Bioconductor package for differential expression analysis of digital gene expression data. Bioinformatics 26(1):139-140 (2010). doi:10.1093/bioinformatics/btp616
