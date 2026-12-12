# Provenance: kernel_pls.py (stage 2 clean-room implementation, 2026-11-23)

## Inputs read
- <cleanroom>/kernelpls/SPEC.md and DECISIONS.md (sole method source).
- Rendered help prose `?pls::kernelpls.fit` (usage/arguments/value only, via
  `tools::Rd2txt`), to confirm the `center=` argument and output names.

## Isolation statement
- Not opened/printed/grepped/diffed: any `stats/_scslide_core.py` (scTidy tree,
  the temporary scTidy snapshot, backups, tarballs), anything in the separate glmnet source-audit directory,
  docs/REGULON_RESPONSE_AND_ENET.md, or any source of the R package pls
  (no print/body/deparse/getAnywhere, no tarballs or R/ directories).
- The scTidy checkout was not modified; work confined to this directory.
- R pls 2.9.0 used only as a black box via `pls_oracle.R`
  (`kernelpls.fit`, `plsr(method="kernelpls")`, `R2`, `RMSEP`, public list
  elements), with data passed as little-endian float64 files.

## Files
- kernel_pls.py: `kernel_pls(x, y, ncomp) -> dict`, `pls_r2_rmsep(y, fitted)`; NumPy only.
- pls_oracle.R: black-box oracle driver (sctidy Rscript --vanilla).
- test_kernel_pls.py: pytest suite + `python -B test_kernel_pls.py` report.
- report.txt: raw output of the last report run.

## Commands run
```
cd <cleanroom>/kernelpls/impl
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m pytest -q -p no:cacheprovider test_kernel_pls.py   # 15 passed
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B test_kernel_pls.py > report.txt
```

## Test grid
160 random problems (SPEC generator: n in [8,60], p in [2,40], column scales
exp(N(0,1)), q = 1 for even index, q in 2..5 otherwise), each fitted at
ncomp in {1, random, min(10, max), max = min(n-1, p)}, plus edge cases
(q > p: n=50,p=5,q=6; p > n with ncomp = n-1 for q=1 and q=3; ncomp = p < n
for q=1,2; near-collinear design). 561 fits, 284 with q = 1.

## Measured max relative error vs pls (max|py-R|/max|R|)
- Invariants (fitted, residuals, x_var, x_total_var, x_means, y_means,
  coefficients, R2, RMSEP): max 1.1e-13 (coefficients, ncomp = max); fitted
  2.0e-14; R2 1.4e-14; RMSEP 5.0e-15. Tolerance 1e-10.
- Per-component, component 1: max 1.4e-15 (tolerance 1e-12).
- Per-component, ncomp <= 10 (all comps): loading_weights 1.9e-11, others
  <= 8.5e-13 (tolerance 1e-8).
- Per-component, ncomp > 10 incl. max: loading_weights 4.0e-9, projection
  4.1e-11, y_scores 5.7e-12, loadings 1.3e-12, scores 4.8e-14 (tolerance 1e-6).
- q = 1: no sign flips (unaligned comparison passes). q > 1: 1326 component
  sign flips relative to pls (permitted per SPEC section 4 / DECISIONS).
- plsr(...)$fitted.values == kernelpls.fit(...)$fitted.values exactly.
- Structure: ||w||-1 <= 3.3e-16; T'T off-diagonal <= 6.2e-16 rel; T = Xc R
  <= 6.0e-16; U'T strict lower <= 1.3e-12 rel; sum x_var vs x_total_var at
  full rank <= 7.7e-16; r2 vs squared correlation <= 1.4e-15; r2[:,0] == 0.
- p > n, ncomp = n-1: residuals <= 6.5e-16 of y scale.
- Near-collinear case: component 6 flagged degenerate (tt < 1e-8 tt_1) and
  excluded as per SPEC 6.6.

## Deviations from SPEC
1. SPEC 6.4 "W'W = I (<= 1e-12)": not attainable — pls 2.9.0 itself shows
   W'W off-diagonal up to 3.6e-9 (74 of 561 fits above 1e-12) because
   orthogonality of the deflation scheme degrades with component count. The
   test gates ||w_a|| = 1 to 1e-12 and W'W "no worse than 10x the oracle's own
   off-diagonal (floor 1e-12)". Measured Python max 5.8e-10 vs pls 3.6e-9
   on non-degenerate fits.
2. Non-integer ncomp (e.g. 2.0) raises ValueError (interpretation of "ncomp
   int"). x must be 2-D; 1-D y is accepted.
No other deviations; the algorithm is SPEC section 3 verbatim (q x q
eigenproblem when q < p, else p x p; r-recursion; modified Gram-Schmidt for U).

## Integration into scTidy (2026-11-24, integrator)

- Module copied to `sctidy/_r/kernel_pls.py` (one docstring line added);
  `sc_sample_density.run_pls` now calls `kernel_pls` / `pls_r2_rmsep`.
- The old `_first_eigvec`, `_kernelpls` and `_r2_rmsep` were removed from
  `sctidy/stats/_scslide_core.py` by AST line ranges without reading their bodies.
