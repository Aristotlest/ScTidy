# Provenance: glmnet_irls.py (stage 2 clean-room implementation, 2026-11-23)

## Inputs read
- <cleanroom>/glmnet_irls/SPEC.md and DECISIONS.md (sole method
  source; DECISIONS override, in particular D2: `thresh` is ABSOLUTE).
- Rendered help prose `?glmnet` (argument descriptions of standardize,
  intercept) and `?glmnet.control`; the prose of vignette glmnet.Rmd
  Appendix 0 (convergence criteria) and Appendix 1. The vignette code-chunk
  files (*.R in glmnet/doc) were not opened.

## Isolation statement
- Not opened/printed/grepped/diffed: any `_glmnet_binomial.py` (ScTidy tree,
  the temporary ScTidy snapshot, backups, tarballs), anything in the separate glmnet source-audit directory,
  docs/REGULON_RESPONSE_AND_ENET.md, or glmnet R/Fortran/C++ source (no
  print/body/deparse/getAnywhere, no tarballs, no R or src directories).
- The ScTidy checkout was not modified; work confined to this directory.
- glmnet 4.1.10 used only as a black box via `glmnet_oracle.R` (glmnet(),
  coef(), $lambda, $dev.ratio, $nulldev, $npasses) through
  `Rscript --vanilla`, LC_ALL=C.

## Files
- glmnet_irls.py: `binomial_null_deviance`, `binomial_deviance`,
  `irls_wls_binomial` (all @numba.njit, nopython).
- glmnet_oracle.R: black-box oracle driver.
- test_glmnet_irls.py: test-only path driver + pytest suite + report
  (`python -B test_glmnet_irls.py`).
- report.txt: raw output of the last report run.

## Commands run
```
cd <cleanroom>/glmnet_irls/impl
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m pytest -q -p no:cacheprovider -rxX test_glmnet_irls.py   # 8 passed, 1 xfailed
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B test_glmnet_irls.py > report.txt
```
numba 0.61.2, numpy 2.2.6.

## Scenarios
S1 n=300 p=8 a=1 unit w; S2 n=150 p=20 a=0.5 w~U(0.2,3); S3 n=80 p=40 a=0.9
weights; S4 n=500 p=5 a=1 beta=(9,9,4.5); S5 n=200 p=10 a=0.5 weights,
pf incl. 0 and 2, upper 0.5 on x1, lower -0.2 on x2; S6 intercept=FALSE,
non-zero-mean X, a=0.7, weights; S7 box limits (lower 0 on 3 vars, upper 0
on 1 var, lower=upper=0 on 1 var, finite two-sided bounds), pf in {0.5,1,3},
a=0.3, weights, explicit 60-point lambda grid (glmnet's automatic path stops
after 7 all-zero lambdas there). Lambda sequence copied from R.

## Measured results
Gate 1 (no oracle, thresh 1e-14): max KKT violation per scenario
4.8e-9, 3.4e-9, 1.6e-8, 1.7e-8, 1.1e-9, 1.1e-9, 2.7e-9 (<= 1e-7); all
converged; bounds hold bitwise; lower=upper=0 coefficient exactly 0; weight
scale x37.25 invariance <= 1e-12; lambda >= lambda_max (x(1+1e-9), x1.5, x10)
gives beta == 0 exactly; null deviance x sum(raw w) equals R nulldev to 1e-12.
Gate 2 (thresh 1e-16 both sides): coef rel err S1..S7 = 9.9e-9, 1.5e-8,
1.2e-6, 4.3e-8, 2.8e-9, 1.9e-9, 1.9e-13 (<= 1e-5); |d dev.ratio| <= 2.7e-9;
0 sign mismatches; |coef_py| = 0 wherever coef_R = 0.
Gate 3 (thresh 1e-7, reported metric per DECISIONS D1(b)), caller tol =
thresh x nulldev (SPEC section 5 reading):
| | E | py-vs-R(1e-7) | py-vs-tight | passes py/R |
|---|---|---|---|---|
| S1 | 1.0e-4 | 6.04E | 6.08E | 264/274 |
| S2 | 9.9e-4 | 1.33E | 1.39E | 339/360 |
| S3 | 1.7e-1 | 0.64E | 1.42E | 1544/1870 |
| S4 | 2.0e-2 | 0.46E | 1.44E | 1154/1318 |
| S5 | 2.9e-5 | 1.20E | 1.24E | 260/269 |
| S6 | 3.4e-5 | 6.83E | 6.84E | 251/261 |
| S7 | 1.1e-5 | 0.00E | 1.00E | 223/225 |
The 3E/4E rule fails for S1 and S6 (test marked xfail, not loosened).
Support/sign mismatches: at most 1 entry per scenario, largest |coef| 6.2e-3
(S3, 0.04E).

Black-box finding (for the maintainer): if the CALLER passes
tol = 0.5 x thresh x nulldev, the pass counts equal glmnet's exactly in S1,
S4, S6 (274, 1318, 261) and nearly in S2/S3/S5/S7 (353/360, 1808/1870,
271/269, 224/225), and py-vs-R(1e-7) becomes 0.01E, 0.07E, 0.53E, 0.00E,
1.20E, 0.00E, 0.00E (abs 7.1e-7, 7.3e-5, 9.1e-2, 1.4e-7, 3.5e-5, 4.5e-16,
5.1e-9); the 3E/4E rule then passes in all scenarios
(test_default_threshold_rule_half_nulldev_caller). I.e. glmnet's effective
stopping scale is consistent with comparing xv_j*delta^2 to
thresh x nulldev / 2 (the -loglik scale). Because thresh is absolute (D2),
this is purely a caller-side choice; the inner solver is unchanged.

## Black-box convention added beyond the SPEC
- intercept=FALSE: x is scaled by the weighted, CENTRED 1/N standard
  deviation but not centred (xm = 0 in the back-transform). Probe: KKT on
  glmnet's thresh=1e-14 solution is 4.4e-8 with this xs vs 6.7e-2 with the
  uncentred RMS; gate-2 parity for S6 (1.9e-9) confirms it.

## Deviations from SPEC
1. D2 applied: `irls_wls_binomial` uses `thresh` as the absolute tolerance;
   SPEC section 5's internal `thresh * binomial_null_deviance(...)` is the
   caller's job (done in the test driver).
2. Gate (a) of DECISIONS D1 (tests/test_regulon_elastic_net_glmnet_oracle.py
   unchanged) was NOT run: it requires installing this module into ScTidy
   and the caller `fit_glmnet_binomial`, which lives in a file this
   implementer may not open or modify. Left to the maintainer.

## Integration into ScTidy (2026-11-24, integrator)

- Module copied unchanged to `sctidy/_glmnet_irls.py`; `_glmnet_binomial.py`
  imports `binomial_null_deviance` and `irls_wls_binomial` from it.
- The old `compute_null_deviance`, `compute_deviance` and `irls_wls_binomial`
  were removed from `_glmnet_binomial.py` by AST line ranges. Disclosure: one
  whole-file read of the old `_glmnet_binomial.py` by the integrator
  displayed those bodies; no code was written from it (the solver is this
  unmodified clean-room module, and the caller change is the tolerance line).
- D7 decided at integration: the caller scales the absolute tolerance as
  `0.5 * thresh * nulldev`. Gate (a) (`tests/test_glmnet_binomial_oracle.py`,
  `tests/test_regulon_elastic_net_glmnet_oracle.py`, unchanged) passed with
  factor 1.0 and 0.5 (13 passed each); regulon metrics were identical for both.
