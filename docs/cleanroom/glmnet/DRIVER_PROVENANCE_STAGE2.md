# PROVENANCE: stage-2 implementation of the glmnet binomial path driver and CV

- Date: 2026-12-05 (work done between about 12:52 and 13:10 UTC).
- Author: the stage-2 implementer agent (Claude Code subagent). Its system prompt identifies the model as `claude-opus-5-5`. The agent had no request-level audit inside the session, so provider, upstream host and request/session IDs were not visible to it.
- Deliverables, all in `<cleanroom>/glmnet_driver/impl/`:
  - `glmnet_binomial.py`: the module.
  - `test_glmnet_driver.py`: acceptance tests A1-A16 (as amended by D8 and Q2), interface checks and further rule checks.
  - `PROVENANCE.md`: this file.
  - `report.txt`: raw output of the final test run.
  - `probes/Q1_no_eligible.R` and `probes/Q1_no_eligible.log`: the one new black-box probe of this stage.

## 1. Isolation statement

The author did **not** open, print, grep, diff, list the contents of, or summarise:

- `spec/probes/proto_driver.py` or any other Python file in `spec/probes/` (`P02_analyse.py`, `P02b_analyse.py`, `P02c_analyse.py`, `P03_analyse.py`, `P04_analyse.py`, `P04_analyse2.py`, `P05_analyse.py`, `P06_analyse.py`, `P08_analyse.py`, `P09_analyse.py`, `P12_compare.py`, `P14_noint_tol.py`, `P15_compare_edges.py`, `P16_budget.py`, `P18_compare.py`, `common_py.py`, `kwmap.py`).
  - Their **names** appeared once, in an `ls -la` of `spec/probes/` at the start of the work. No file content was shown.
  - The comparison and argument-mapping code in `test_glmnet_driver.py` was written from scratch.
- The stage-1 prototype's comparison outputs in `spec/probes/out/` (`*_analyse.out`, `P12_compare_tf0.5*.out`, `P14_noint_tol.out`, `P15_compare_edges.out`, `P16_budget.out`, `P18_compare.out`). They are allowed inputs, but they were not needed and were not opened. The prototype figures quoted in this file come from `SPEC_DRIVER.md`.
- `spec/probes/command_log.md`, `spec/probes/render_help*.R` and `render_help*.out`. They are not on the allowed list and were not opened.
- Any glmnet source code: the installed package's `R/`, `mortran/` and `libs/` directories, source tarballs, GitHub or CRAN source pages. No directory of the installed glmnet package was listed.
- In R, no function body was printed: no bare function names, `body()`, `deparse()`, `getAnywhere()`, `:::`, `trace()`, `debug()`, `browser()` or `edit()`. Only `glmnet()` was called, and only `length(f$lambda)`, `f$lambda[1]`, `f$df`, `f$jerr`, warnings and error messages were inspected.
- Anything under `<scTidy>` other than `sctidy/_r/glmnet_irls.py` and `docs/cleanroom/glmnet/{SPEC.md,DECISIONS.md,PROVENANCE.md}`. In particular:
  - no file named `_r/glmnet_binomial.py`;
  - no scTidy tests, `benchmarks/glmnet_binomial/`, `tests/fixtures/glmnet_binomial/`, `regulon/elastic_net.py` or `docs/REGULON_RESPONSE_AND_ENET.md`.
  - The allowed `docs/cleanroom/glmnet/PROVENANCE.md` *mentions* some of these names; reading it did not open them.
- Anything in `<project>/{backups,validation,evidence,staging}`.

Run-time note: `sctidy` is not installed in the `sctidy` conda environment. The test module therefore puts `<scTidy>` on `sys.path` before `import glmnet_binomial`. Importing `sctidy._r.glmnet_irls` executes the package's `sctidy/__init__.py`. That file was executed by Python but never opened, printed or read by the author.

Nothing outside `impl/` was modified. `git status --short` in the scTidy checkout printed nothing (0 lines) after the final run. No package was installed. BLAS, OpenMP and numba were limited to 1 thread in every test run, and R was run single-threaded.

## 2. Files read

| file | how |
|---|---|
| `cleanroom/glmnet_driver/INTERFACE.md` | full read |
| `cleanroom/glmnet_driver/spec/SPEC_DRIVER.md` | full read |
| `cleanroom/glmnet_driver/spec/PROVENANCE.md` | full read |
| `scTidy/sctidy/_r/glmnet_irls.py` | full read |
| `scTidy/docs/cleanroom/glmnet/SPEC.md`, `DECISIONS.md`, `PROVENANCE.md` | full read |
| `spec/probes/common.R`, `run_r.sh` | full read |
| `spec/probes/P02_lambdamax.R`, `P03_lambdaseq.R`, `P04_earlystop.R`, `P05_userlambda.R`, `P06_devscale_misc.R`, `P08_interp.R`, `P09_cv.R`, `P10_cv_extra.R`, `P11_errors.R`, `P12_reference.R`, `P13_limits_stop.R`, `P13b_limits_stop.R`, `P13c_limits_devmax.R`, `P17_control_defaults.R`, `P18_pf_inf.R`, `P19_maxit_small.R` | full read |
| `spec/probes/out/*.log` for P02, P03, P05, P06, P08, P09, P10, P11, P12, P13, P13b, P13c, P17, P18, P19 | full read |
| `spec/probes/out/P02, P03, P05, P06, P08, P09, P10, P12, P13, P18, P19 .json` | loaded in Python (key listing, argument fields; used as test fixtures) |
| `spec/probes/help/glmnet.txt`, `glmnet.control.txt`, `cv.glmnet.txt` | `grep` for `maxit`, `npasses`, `keep` and `grouped` (lines quoted in the SPEC) |
| directory listings | `cleanroom/glmnet_driver/`, `spec/`, `spec/probes/`, `spec/probes/out/`, `spec/probes/help/`, `spec/probes/vignettes/`, `scTidy/docs/cleanroom/glmnet/` |

The vignette texts in `spec/probes/vignettes/` were not opened.

## 3. Commands run

All Python runs used `<sctidy-env>/bin/python -B` (Python 3.12.16, numpy 2.2.6, numba 0.61.2; printed in `report.txt`). The environment was `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, plus `NUMBA_NUM_THREADS=1` for every run after the import check.

1. `ls` and `cat` of the files in §2 (plus the Read tool for `SPEC_DRIVER.md`), and the `grep` of the three help pages.
2. JSON inspection: Python heredocs printing the keys and `args` of the fixture files (no files written).
3. Import check: `PYTHONPATH=<scTidy> python -B -c "from sctidy._r.glmnet_irls import irls_wls_binomial"`. Without `PYTHONPATH`, the import failed (`ModuleNotFoundError: No module named 'sctidy'`), and `pip show sctidy` reported the package as not installed.
4. New black-box probe (R1.16, §4):
   `LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 <R-4.6.2-env>/bin/Rscript --vanilla Q1_no_eligible.R > Q1_no_eligible.log 2>&1` (in `impl/probes/`, exit 0).
5. Development smoke runs: Python heredocs that called `fit_glmnet_binomial` on the P12 fits and on the P06/P19/P03 budget cases, printing metrics (no files written).
6. Test runs: `python -B -m pytest -q -p no:cacheprovider [-x] [-s] test_glmnet_driver.py` in `impl/`. The first run stopped at one test assertion (§6). After that fix, all runs passed.
7. Final run, written to `report.txt`:
   `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 <sctidy-env>/bin/python -B -m pytest -q -p no:cacheprovider -s test_glmnet_driver.py`
   - Result: **142 passed in 4.80 s**, exit status 0.
   - `-s` is added so that the `METRIC` lines (the reported, non-gating metrics) appear in the report.
8. `git status --short | wc -l` in the scTidy checkout printed `0`.

## 4. New black-box evidence (glmnet 5.2, R 4.6.2)

`impl/probes/Q1_no_eligible.R`: n = 80, column 1 constant (2.5), columns 2 and 3 random normal, penalty factors `(1, 0, 0)`. The log reads:

```
auto_pf_100        OK nlam=5 lambda1=NaN df_last=2 jerr=0
user_pf_100        OK nlam=2 lambda1=0.1 df_last=2 jerr=0
auto_pf_110        OK nlam=50 lambda1=0.156419 df_last=2 jerr=0
```

So, when no column is eligible for lambda_max:

- R's data-derived path returns a degenerate result with a NaN lambda.
- R's user path fits normally.

## 5. Deviations from the specification and implementation choices

Maintainer decisions applied:

- **D8 replaces R7.1/R9.4.**
  - The k-th solver call receives `max_cd = max(1, max_passes - passes_used_so_far)`, where `passes_used_so_far` sums the `npass` of all earlier calls on the path.
  - `test_solver_call_contract` checks this at the solver boundary, together with the D7 tolerance `0.5 * thresh * nd`.
  - The D5-dependent tests became gates with the cumulative-budget lengths: P06 maxit 10/40/100/200 → 3/7/17/37, and P03 np_gt, flmin_1e-8, flmin_2e-6, flmin_0 → 100.
- **Q2.** With `intr=False`, path length at thresh 1e-7 may differ from R by one lambda (A3b, A10 C_noint/E_nostd_noint, A12 w_raw_noint). At thresh 1e-14 lengths must agree, and they do.
- **Q7.** Negative weights and `nlam < 1` raise `ValueError`.

Choices beyond the specification. Each was made without other sources.

1. **R1.16 applies to data-derived paths only.** Evidence §4: R fits a user path normally in this case, while its data-derived path yields a NaN lambda. The module raises `ValueError("All penalty factors are <= 0")` only when `lambda_user is None`. With `lambda_user` the path is fitted, as in R.
2. **A data-derived `lambda_max` that is zero or non-finite raises `ValueError`.** This can only happen in degenerate data, where the R8.4 extrapolation would otherwise produce NaN. Not probed.
3. **Zero-weight rows are removed before standardisation and solving** (R2.2: "behave exactly as if they had been dropped").
   - `n` for the default `flmin` still counts all rows (R8.1), and the class-count check R1.4 still counts all rows.
   - The test checks that the result equals the dropped-row fit to 1e-12 (in practice bitwise).
4. **Additional input checks raise `ValueError`, not in the spec's table:**
   - non-finite `alpha`, `thresh <= 0`, non-integer or `< 1` `max_passes`;
   - NaN `flmin`, empty or non-finite `lambda_user`;
   - NaN in `penalty_factor`, `cl_lower` or `cl_upper`;
   - `prob_min` outside `[0, 0.5)`.
5. **Extra `ValueError` cases in CV:**
   - `cv_glmnet_binomial` raises if the full-data fit, or a fold fit, returns no lambda (R9.3 case), because there is nothing to align or predict.
   - A fold with zero total weight (R13.7) is checked before any fit.
   - Random folds with `nfolds < 3` raise with the R message, and `nfolds > n` raises too.
6. **Message texts.**
   - `x` with non-finite values: `"x has missing values; non-finite entries are not allowed"`. The SPEC only fixes the prefix.
   - `y` errors use the interface's wording, not R's internal error.
   - The convergence warning reads `"glmnet path did not converge at lambda index m (lambda = ...); solutions for larger lambdas returned"`.
7. **Private helpers** used by the tests: `_coef_at` (R12), `_cv_aggregate` (R13.5, R13.7-R13.9), `_cv_select` (R13.10-R13.11), `_binomial_deviance_matrix` (R13.5), and the private constants of R0.
8. **Test A16** checks both readings of the prefix property:
   - (a) the early-stopped fit equals the user-lambda fit on its own lambda values (the spec's wording; measured difference 0);
   - (b) it is a bitwise prefix of the same automatic path with early stopping disabled (`_FDEV = 0`, `_DEVMAX = 1`).

## 6. Results (from `report.txt`)

The first test run failed one assertion that the author had written in the test, not in the module: `zv_nostd` expected a non-zero coefficient for the column that varies by 1e-9. R itself has 0 non-zero values there with `standardize = FALSE` (checked from `P06.json`). The assertion was corrected to compare with R: in `zv`, R has 36 non-zero values for that column, and the implementation matches within 1.

Gates (all pass):

| id | measured |
|---|---|
| A1 lambda rel | ≤ 1.9e-15 (all 26 P12 fits) |
| A2 nulldev rel | ≤ 3.4e-15 |
| A3 nfit at 1e-14 | 13/13 equal |
| A3b nfit at 1e-7 | 12/13 equal; S4 (no intercept) 65 vs 64 (Q2) |
| A4 coef at 1e-14 | ≤ 4.3e-6 (S3); all others ≤ 4.3e-7 |
| A5 dev_ratio at 1e-14 | ≤ 4.2e-8 |
| A7 index | 14/14 equal |
| A8 lambda_min / lambda_1se | equal (rel 0) |
| A9 / A9b / A9c at 1e-14 | cvm ≤ 1.1e-6; cvsd ≤ 5.8e-6; coef_min ≤ 3.3e-7 |
| A9e | C4 warns "grouped=FALSE" at both thresholds |
| A10 (P02, 15 fits) | lambda ≤ 1.7e-15; coef ≤ 4.95e-6 with intercept; nfit equal except C_noint 64/63, E_nostd_noint 73/74 |
| A11 (P05, 19 fits) | all nfit equal; user lambdas bitwise; coef ≤ 8.6e-6 |
| A12 (P06, 6 fits) | nfit equal; dev identity ≤ 1e-12; zero-weight ≡ dropped (≤ 1e-12); coef ≤ 1.9e-6 |
| A13 | first lambda `== 9.9e35` for P03 nlam_1, P05 auto_nlam1, auto_nlam2 |
| A14 | r1 57/57, r4 100/100, coef ≤ 8.0e-8, npasses 304/304 and 371/371 |
| A15 | weight × 13.7: lambda, β, dev_ratio ≤ 1e-12; nulldev scales by 13.7 |
| A16 | user-path prefix difference 0; bitwise prefix of the no-stop path |
| D8 | P06 3/7/17/37; P03 hard cases 100/100 |

Reported metrics, not gates:

- A6 (coefficients at thresh 1e-7): S3 8.7e-3, S4 1.3e-3, S12 7.2e-4, S5 9.0e-5, S2 2.7e-5; S1 5.3e-8; S8 and S10 ≤ 6.9e-16.
- A9d (CV at 1e-7): cvm ≤ 3.0e-3 (C2), coef_min ≤ 1.1e-3 (C6).

Additional rule checks (all pass):

- P03 lambda sequences: ≤ 1e-15.
- P13 zero-limit rule: 12/12 path lengths.
- P13c devmax/fdev: 6/6 path lengths.
- P08 interpolation on R's own fit: ≤ 1e-14.
- P09 CV aggregation rebuilt from R's per-fold fits: cvm ≤ 1.3e-15, cvsd ≤ 3.6e-14, indices 12/12.
- P10: clip bound reproduces `assess.glmnet` for all 7 values of q; ties give lambda.min = lambda.1se = 50.
- R1 errors and warnings, and R13.1/R13.6 errors and warnings.

## 7. Residual differences from R

1. **Pass budget (D8).** R checks its path-total budget at a coarser granularity than single passes: it reports `npasses = maxit + 1` or more. With the cumulative per-call budget:
   - P06 maxit 100 returns 17 lambdas (R 18), and maxit 200 returns 37 (R 38). maxit 10 and 40 match (3, 7).
   - P19 maxit 1..8 returns 1,1,1,**1**,2,2,2,2 against R's 1,1,1,**2**,2,2,2,2. At maxit 4, the second lambda needs 4 passes, but only 3 remain after the first call's 1 pass. R completes it (R's total 5 > 4).
   - Our `npasses.sum()` never exceeds `max_passes`, whereas R's total exceeds `maxit`.
2. **intercept = FALSE at the default threshold (Q2).** Path length differs by one lambda in P12 S4 (65 vs 64), P02 C_noint (64 vs 63) and E_nostd_noint (73 vs 74). Pass totals also differ (S4 872 vs 749). At thresh 1e-14 the lengths agree.
3. **Pass counts in general (SPEC Q4)** are close but not always equal. Examples: S3 886 vs 846, S12 1893 vs 2003, S13 283 vs 295, P05 user_single 12 vs 21, P03 np_gt 26936 vs 26525. `npasses` is informative, not a gate.
4. **Coefficients at the default threshold** differ from R by up to 8.7e-3 (S3, relative to max(1, max|coef|)). This is glmnet's own convergence level (A6), and it disappears at thresh 1e-14 (≤ 4.3e-6).
5. **R behaviours deliberately not reproduced:**
   - Negative weights and `nlambda = 0` raise `ValueError` (Q7). R accepts them.
   - Non-contiguous fold labels raise a clear `ValueError`; R fails with an unrelated message.
   - A data-derived path with no eligible column raises `ValueError`; R returns NaN lambdas (§4).
   - Random folds (`foldid=None`) come from NumPy and cannot reproduce R's random stream.
