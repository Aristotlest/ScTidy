# SPEC_DRIVER: binomial elastic-net path driver and cross-validation (clean-room, stage 1)

Target behaviour: R package glmnet 5.2 under R 4.6.2. It covers `glmnet(family = "binomial")` and `cv.glmnet(family = "binomial", type.measure = "deviance")`.
Target module: `glmnet_binomial.py`, with the signatures fixed in `../INTERFACE.md`.
Date: 2026-12-05. How every source was obtained is recorded in `PROVENANCE.md`.

This document contains no glmnet source code and was derived from none. Every rule is tagged with its evidence:

- `H:<page> "<quoted phrase>"`: the glmnet 5.2 help page as rendered by `tools::Rd_db` + `Rd2txt` (stored in `probes/help/<page>.txt`).
- `V:<section>`: prose of the glmnet vignette `glmnet.pdf`. The text is in `probes/vignettes/glmnet.clean.txt`.
- `N:` is `NEWS.md` of the installed package.
- `P<nn>`: a black-box probe. The script is `probes/P<nn>_*.R` or `.py`, and its raw output is in `probes/out/`.
- `I:` is `../INTERFACE.md`. `D2`, `D5` and `D7` are the maintainer decisions in `scTidy/docs/cleanroom/glmnet/DECISIONS.md`.

"Observed" means a probe measured it. "Inferred" means it is the simplest rule consistent with all observations, and the probe that tested the rule is named.

`probes/proto_driver.py` is a validation prototype that the spec author wrote from these rules, solely to measure how well the rules reproduce R. It is not the deliverable. It calls the existing solver. Its agreement with R is quoted as evidence (P12, P15, P16, P18).

---

## Notation

| symbol | meaning |
|---|---|
| `n, p` | rows and columns of `x` |
| `w` | raw case weights. `W = Σ w` |
| `wn` | `w / W` (normalised weights) |
| `ȳ` | `Σ wn·y` (weighted proportion of ones) |
| `xm, xs` | centring and scaling vectors (R3) |
| `z` | standardised design `(x − xm)/xs` passed to the solver |
| `vp` | rescaled penalty factors (R4) |
| `lo_s, hi_s` | limits on the standardised scale (R5) |
| `nd` | null deviance with normalised weights (R6) |
| `L` | number of lambda values requested: `nlam`, or `len(lambda_user)` |
| `dr_k` | `1 − dev_k / nd`, the deviance ratio at the k-th fitted lambda (1-based) |
| `big` | 9.9e35 |

Solver functions (existing, in `sctidy/_r/glmnet_irls.py`; must not be rewritten):

- `irls_wls_binomial(x, y, w, alpha, lam, penalty, cl_lower, cl_upper, intr, thresh, max_irls, max_cd, exmx, pmin, beta_init, intercept_init) -> (beta, intercept, dev, n_pass, converged)`
- `binomial_null_deviance(y, w, intercept, pmin)`
- `binomial_deviance(y, w, prob, pmin)`

---

## R0. Fixed constants

Use the glmnet 5.2 factory defaults below. The interface exposes none of them as arguments.

| name | value | evidence |
|---|---|---|
| `FDEV` | 1e-5 | P17 (`glmnet.control()` returns `fdev 1e-05`); H:glmnet.control "minimum fractional change in deviance between consecutive lambdas for the path to continue" |
| `DEVMAX` | 0.999 | P17; H:glmnet.control "maximum fraction of null deviance the path is allowed to explain before stopping" |
| `EPS` | 1e-6 | P17; H:glmnet.control "floor on 'lambda.min.ratio'" |
| `BIG` | 9.9e35 | P17; H:glmnet.control "finite substitute for 'Inf' in 'lower.limits' / 'upper.limits'" |
| `MNLAM` | 5 | P17; H:glmnet.control "minimum number of lambda values to compute before early stopping is allowed" |
| `PMIN` | 1e-9 | P17. H:glmnet.control "floor on predicted probability ... Factory default '1.0e-9'". V:Appendix 1 still says "pmin ... factory default = 1.0e-5". That prose is stale for 5.2, as P17 shows. |
| `EXMX` | 250.0 | P17; H:glmnet.control "cap on 'exp()' arguments" |
| `MAX_IRLS` | 25 | P17 (`mxitnr 25`). Earlier clean-room solver SPEC (§ Python path) |
| `ALPHA_FLOOR` | 1e-3 | P02 (R2.6) |

The implementation **may** keep these as private module constants, for example `_FDEV`, so that tests can monkeypatch them to replay the control-based probes P03, P04, P05 and P13c. It must not expose them as public arguments.

---

## R1. Input validation (fit)

The table below states R's behaviour (P11 unless noted) and the required Python behaviour. Python raises `ValueError` where R raises an error.

| # | condition | R 5.2 (observed) | Python |
|---|---|---|---|
| R1.1 | `x` not 2-D, or `p < 2` | error "x should be a matrix with 2 or more columns" | `ValueError` with the same text |
| R1.2 | any non-finite value in `x` | error "x has missing values; ..." | `ValueError` |
| R1.3 | `y` has values other than 0/1, length differs from n, or is non-finite | "More than two classes; use multinomial family instead" for 3 values | `ValueError` |
| R1.4 | only one class, or either class has ≤ 1 observation (counted over all rows) | error (one class: internal error; one minority obs: "one multinomial or binomial class has 1 or 0 observations; not allowed") | `ValueError("one binomial class has 1 or 0 observations; not allowed")` |
| R1.5 | `w`: wrong length, non-finite, any `w < 0`, or `Σw ≤ 0` | a negative weight was accepted silently (P11 `w_negative`) | `ValueError`. This is a deliberate deviation, because the solver requires non-negative weights (solver docstring "non-negative, summing to 1"). |
| R1.6 | `alpha > 1` | warning "alpha >1; set to 1", alpha := 1 | `warnings.warn(UserWarning)`; alpha := 1 |
| R1.7 | `alpha < 0` | warning "alpha<0; set to 0", alpha := 0 | `UserWarning`; alpha := 0 |
| R1.8 | `penalty_factor` entry < 0 | warning "values for penalty.factor must be between 0 and Inf; negative values set to zero" | `UserWarning`; set to 0 |
| R1.9 | after R1.8 and R4.2, no `vp_j > 0` | error 10000 "All penalty factors are <= 0" | `ValueError` |
| R1.10 | any `cl_lower > 0` | error "Lower limits should be non-positive" (H:glmnet "Each of these must be non-positive") | `ValueError` |
| R1.11 | any `cl_upper < 0` | error "Upper limits should be non-negative" | `ValueError` |
| R1.12 | every column constant or excluded (R3.3) | error 7777 "All used predictors have zero variance" | `ValueError` |
| R1.13 | `flmin >= 1` | error "lambda.min.ratio should be less than 1" (P03) | `ValueError` |
| R1.14 | any `lambda_user < 0` | error "lambdas should be non-negative" (P05) | `ValueError` |
| R1.15 | `nlam < 1` (with `lambda_user is None`) | `nlambda=0` returned a 1-point empty model plus warning "an empty model has been returned; probably a convergence issue" | `ValueError`. This is a deliberate deviation. |
| R1.16 | there is no eligible column for lambda_max (every non-constant, non-excluded column has `vp_j = 0`, while some constant column has `vp > 0`) | not probed | `ValueError` (same text as R1.9) |

`cl_lower`, `cl_upper` and `penalty_factor` accept `None`, a scalar (broadcast), or a (p,) array (H:glmnet lower.limits "Can be presented as a single value (which will then be replicated)"). `y` is converted to float64 0/1. `x` is converted to a C-contiguous float64 copy, and the input is never modified.

---

## R2. Weights

- R2.1 `wn = w / Σw`. If `w is None`, `w = ones(n)`. Every quantity passed to the solver uses `wn`.
  - Evidence: P02 J_wscale, P10. Multiplying all weights by 13.7 changes neither the lambda path (rel 0) nor cvm (rel 2.2e-16).
- R2.2 Rows with `w_i = 0` behave exactly as if they had been dropped (P06 `zero_w` vs `zero_w_drop`: lambda equal, max|dβ| = 0, max|da0| = 0).
  - They take part in no mean, sd or constancy check (R3.3).

## R3. Centring, scaling, constant and excluded columns

Evidence for R3.1–R3.2: P02 (lambda_max reproduced to ≤ 1.0e-15 in cases A–K), P12 S4/S5 and the earlier clean-room SPEC. Supporting help text: H:glmnet standardize "The coefficients are always returned on the original scale"; V: "using 1/n rather than 1/(n-1) formula".

- R3.1 Weighted centred moments, always computed:
  - `m_j = Σ wn_i x_ij`
  - `s_j = sqrt(Σ wn_i (x_ij − m_j)²)`, the 1/N form.
- R3.2 `xm = m` if `intr` else `zeros(p)`. `xs = s` if `isd` else `ones(p)`.
  - With `intr = False, isd = True`, `x` is **not** centred but is still scaled by the **centred** sd `s_j` (P02 C_noint, lmax rel 4.4e-16; P12 S4).
  - With `isd = False`, `x` is still centred when `intr = True` (P02 D_nostd, lmax rel 1.1e-16).
- R3.3 A column is **constant** if all its values over rows with `w_i > 0` are identical (exact equality).
  - Observed: constant columns have a floating-point `s` of 4.4e-16 (P06 zv) or 8.9e-16 (P02b H_const) and are treated as constant.
  - A column that varies by 1e-9 has `s = 1.6e-9` and is not constant (P06 zv: non-zero lambda contributions; P12 S7 matches 65/65).
  - A column that varies only on zero-weight rows is constant (P06 zv_zero_w).
  - For constant columns set `xs_j = 1` and, if `intr`, keep `xm_j = m_j`. These values are reported in `xstd` / `xmean`.
  - H:glmnet Details: "The coefficients for any predictor variables with zero variance are set to zero for all values of lambda."
- R3.4 **Excluded** columns are those with `penalty_factor_j = +Inf`. They are treated exactly like constant columns for R5 and R7 (bounds 0, never eligible for lambda_max, β = 0).
  - Their pf is reset to 1 **before** the rescaling in R4 (H:glmnet "any 'penalty.factor' that is set to 'inf' is converted to an 'exclude', and then internally reset to 1").
  - Observed, P18:
    - pf = (1, 2, Inf, 0.5, 1, 1) gives a fit identical to `exclude = 3` with pf_3 = 1.
    - Its lambdas differ by the factor (6/6.5)/(5/5.5) from dropping column 3 (rel 0.01515), while β matches to 5.6e-16.
    - The prototype using this rule matches R: 57/57 lambdas, coef 8.0e-8, npasses 304/304.
  - Exclusion does **not** trigger the zero-limit rule R8.3 (P18 r1 has 57 lambdas, while r4 with an explicit `lower = 0` on that column has 100).
  - Set `xs_j = 1` for excluded columns as well.
- R3.5 `z = (x − xm) / xs`, column-wise, float64, C-contiguous.

## R4. Penalty factors

- R4.1 `pf = ones(p)` if `None`. Apply R1.8 (negatives → 0) and R3.4 (Inf → 1, column excluded).
- R4.2 `vp = pf · p / Σ_j pf_j`. The sum runs over **all** p columns, including constant and excluded columns (H:glmnet "the penalty factors are internally rescaled to sum to 'nvars', and the lambda sequence will reflect this change").
  - Observed: P02 B_w_pf and H_const_pf. Rescaling over all p gives rel 0; over non-constant columns only, rel 0.42 (P02b).
- R4.3 `vp_j = 0` means the column is unpenalised (H:glmnet "Can be 0 for some variables, which implies no shrinkage, and that variable is always included in the model"). See R7.3 for how it enters the first fit.

## R5. Box constraints

- R5.1 `lo = full(p, −inf)` and `hi = full(p, +inf)` if `None`; broadcast scalars. Validate per R1.10/R1.11.
- R5.2 `zero_limit = any(lo == 0.0) or any(hi == 0.0)`.
  - This uses the **user-supplied** limits after broadcasting and before R5.3. Exact comparison with 0.0, so −0.0 also counts. See R8.3.
- R5.3 Map to the solver scale:
  - `lo_s = max(lo, −BIG) · xs`
  - `hi_s = min(hi, BIG) · xs`
  - then, for constant or excluded columns, `lo_s = hi_s = 0`.
  - Evidence: H:glmnet.control `big` "finite substitute for 'Inf'". P02 I_lim (100/100, coef 5.9e-8). P12 S6 (pf, finite and zero limits: 100/100 at both thresholds; coef 1.4e-5 at 1e-7 and 8.5e-9 at 1e-14).

## R6. Null deviance and solver tolerance

- R6.1 `nd = binomial_null_deviance(y, wn, intr, PMIN)`.
  - This is the intercept-only deviance with `q0 = clip(ȳ, PMIN, 1−PMIN)` when `intr`, else `q0 = 0.5`.
  - Evidence: P02 (rel ≤ 2.2e-16 in all cases, including C_noint and E_nostd_noint); P12 (≤ 3.4e-15).
  - H:glmnet nulldev: "The NULL model refers to the intercept model".
- R6.2 `nulldev (returned) = nd · Σw`, on the raw weight scale.
  - Observed: P06 `w_raw` (`nulldev / (nd_norm·Σw) − 1 = 4.4e-16`, with Σw = 930.57 and n = 150).
  - This holds even though H:glmnet calls it "Null deviance (per observation)". The returned value is a weighted sum, not a mean.
- R6.3 `tol = _NULLDEV_TOL_FACTOR · thresh · nd`, with `_NULLDEV_TOL_FACTOR = 0.5`.
  - This follows D7 and I ("`_NULLDEV_TOL_FACTOR * thresh * nulldev_normalized`").
  - `tol` is passed as the solver's `thresh` argument, and the solver does not rescale it (D2).
  - H:glmnet.control thresh: "until the maximum change in the objective after any coefficient update is less than 'thresh' times the null deviance".
  - The interface's `thresh` corresponds one-to-one to R's `control = list(thresh = ...)`. Acceptance tests pass the same number to both.

## R7. The path loop and the exact solver call

- R7.1 Pass budget per solver call (D5): `max_cd = max(1, max_passes // L)`, with `L = nlam` (data-derived path) or `L = len(lambda_user)`. Every solver call on the path uses this same `max_cd`. See R9 and open question Q1.
- R7.2 Every solver call has the form:

```text
beta, b0, dev, npass, conv = irls_wls_binomial(
    z, y, wn, alpha, lam_k, vp, lo_s, hi_s, intr,
    tol, MAX_IRLS, max_cd, EXMX, PMIN,
    beta_prev, b0_prev)
```

  - `alpha` is the possibly clamped alpha of R1.6/R1.7. It is **not** floored by `ALPHA_FLOOR`; the floor is used only in R10.2.
  - P02 F_alpha0 shows this. With `alpha = 0`, the first column of R's β has entries of about 1.8e-37 and df = 8. That is the solver's ridge step at `lam = BIG`, reproduced to 5.8e-16.
  - All arrays are float64 and contiguous; `y` is float64 0/1; `intr` is bool.
- R7.3 First solver call, data-derived path:
  - `lam_1 = BIG`
  - `beta_prev = zeros(p)`
  - `b0_prev = log(q/(1−q))` with `q = clip(ȳ, PMIN, 1−PMIN)` if `intr`, else `b0_prev = 0.0`.
  - Fitting at `BIG` returns the intercept-only model. When some `vp_j = 0`, it returns the unpenalised fit on those columns.
  - Evidence for the intercept-only case: P02 `|a0[1] − logit(ȳ)|` ≤ 4.2e-16; P05 `a0[1]` = 0.2886292427365796 vs logit(ȳ) = 0.2886292427365802.
  - Evidence for the `vp_j = 0` case: P02b G_pf0. glmnet's first column equals an independent unpenalised weighted logistic fit on the pf = 0 column to rel 1.4e-7 (convergence level), all other β are 0, and dev.ratio[1] equals that fit's deviance ratio to 3.7e-16.
  - Evidence that the reported first lambda equals BIG whenever fewer than 3 lambdas are returned: P03 nlam_1 and P05 auto_nlam1/auto_nlam2/auto_mnlam*_fdev1 (`lambda[1] = 9.9e35`); P19 maxit 1..8.
  - The prototype doing exactly this matches all those cases to ≤ 2.8e-16.
- R7.4 First solver call, user path: `lam_1 = lambda_sorted[0]` (not BIG), with the same `beta_prev`/`b0_prev` as R7.3.
  - Evidence: P05 user_same. At the user value equal to R's reported `lambda[1]`, R's β is not all zero, while the auto fit (solved at BIG) is all zero. That shows the user path does not start at BIG.
- R7.5 Warm starts: call k+1 uses the `beta, b0` returned by call k (V: "warm starts"; H:glmnet lambda "'glmnet' relies on its warms starts for speed").
- R7.6 After each call, check `conv` **before** storing (R9). If it converged, store `beta` (standardised scale), `b0`, `dev`, `npass` and `lam_k`, then apply R8.

## R8. Lambda sequence and early stopping

### Data-derived path (`lambda_user is None`)

- R8.1 `flmin`:
  - If `None`, `flmin = 0.01` if `n < p` else `1e-4`. `n == p` uses 1e-4 (P03 np_eq).
    - H:glmnet `lambda.min.ratio = ifelse(nobs < nvars, 0.01, 1e-04)`.
    - `n` is the number of rows passed, including zero-weight rows. Not separately probed; inferred from the help default expression `nobs`.
  - Then `flmin = max(flmin, EPS)`. Observed: `flmin = 0` and `1e-8` give results identical to `1e-6` (P03 flmin_0/flmin_1e-8/flmin_1e-6, same lambda and npasses).
- R8.2 After the first call (R7.3), compute `lambda_max` from the returned solution, per R10. Then build the remaining requested lambdas by repeated multiplication:

```text
alf = flmin ** (1.0 / (nlam − 1))        # only if nlam > 1
cur = lambda_max
for k = 2..nlam:  cur = cur * alf ;  lam_k = cur
```

  - So `lam_k = lambda_max·alf^(k−1)` in exact arithmetic, and `lam_nlam = lambda_max·flmin`.
  - P03 (10 cases, table "cumprod alf"): the cumulative product matches R to maxrel ≤ 8.9e-16 in every case, and bitwise for 94–99 of 99 values in 6 cases. The closed form `lmax·flmin^((k−1)/(nlam−1))` differs by up to 5.6e-15.
  - V: "The program generates nlambda values linear on the log scale from lambda.max down to lambda.min".
- R8.3 Early stopping is applied after storing the k-th fitted lambda (k is 1-based and counts the first, BIG, fit):

```text
dr_0 = 0
dr_k = 1 − dev_k / nd
stop after storing k  if  k ≥ MNLAM  and  ( (not zero_limit and dr_k − dr_{k−1} < FDEV)  or  dr_k > DEVMAX )
```

  - P04: 164/164 control settings (fdev ∈ {0.1, 0.03, 0.01, 1e-3, 1e-4}, devmax ∈ {0.05, 0.2, 0.5, ...}, mnlam ∈ {1, 2, 5, 10, 20}) are reproduced exactly with: absolute (not relative) change, `k ≥ mnlam`, strict `>` for devmax, and `dr_0 = 0`.
  - Alternatives fail: relative change 91/164, `k > mnlam` 94/164, no `dr_0` 139/164.
  - Truncated paths are bitwise prefixes of the untruncated path, so stopping never alters the stored solutions (P04 164/164).
  - `zero_limit` (R5.2) disables only the fdev test; the devmax test still applies (P13c: devmax 0.2 stops at 16 with and without a zero limit).
    - P13: a single lower or upper limit equal to 0 gives 100 lambdas instead of 69. Limits of −1e-300, 1e-12 or −100 do not (P13, P13b).
    - P18 r4: a zero lower limit on an excluded column also gives 100.
    - The prototype with this rule reproduces P12 S6 (100/100).
- R8.4 Reported lambdas:
  - If the returned path has `nfit ≥ 3`, replace the first lambda (BIG) by `exp(2·log(lam_2) − log(lam_3))`. This is bitwise equal in all 10 P03 cases (whereas `lam_2²/lam_3` is not) and approximately `lambda_max`.
  - If `nfit ≤ 2`, the first reported lambda stays `BIG` (P05 auto_nlam1, auto_nlam2, auto_mnlam1/2_fdev1; P19).
  - `nlam = 2` reports `(BIG, lambda_max·flmin)` (P05 auto_nlam2, 2.2e-16).

### User path (`lambda_user` given)

- R8.5 `lam = sort(lambda_user)` in **decreasing** order. Duplicates are kept. A scalar is allowed and treated as length 1. Zero is allowed.
  - P05 user_shuffled (sorted decreasing), user_rev (equal to the auto values), user_dupe (9 values kept), user_zero (λ = 0 fitted, df 6).
- R8.6 No early stopping on a user path (neither fdev nor devmax).
  - P05 user_long_fdev: 300 points fitted although the fdev condition first holds at k = 106.
  - P06 user_devmax and user_fdev_big: 55 points kept under control settings that would stop an auto path.
- R8.7 Reported lambdas are the sorted user values, unchanged (P05; prototype rel 0).
- R8.8 User lambdas ≥ lambda_max give β = 0 (P05 user_above). This needs no special code; the solver produces it.

## R9. Non-convergence and the pass budget

- R9.1 If a call returns `conv = False` at the m-th lambda (1-based):
  - stop the path;
  - discard that lambda;
  - return lambdas 1..m−1;
  - issue `GlmnetConvergenceWarning` whose message contains `did not converge`, for example: `"glmnet path did not converge at lambda index m (lambda = <value>); solutions for larger lambdas returned"`.
  - Evidence that R returns m−1 lambdas and warns: P06 maxit10/40/100/200, with warning "Convergence for mth lambda value not reached after maxit=... iterations; solutions for larger lambdas returned" and `jerr = −m`; P19 maxit 1..8.
  - R8.4 applies to the truncated path, so with `nfit ≤ 2` the first lambda reads BIG (P19: maxit 1–3 return `lambda = 9.9e35` only; maxit 4–8 return `(9.9e35, 0.246)`).
- R9.2 Because R9.1 truncates, every returned `converged` entry is `True`. `converged` keeps the interface shape, (nfit,) bool.
- R9.3 If the first call fails (nfit = 0), return empty arrays of the right shapes (`beta` (p, 0), and so on) together with the warning. R's behaviour here was not observed: in P19 the first lambda always converged with 1 pass.
- R9.4 Divergence from R imposed by D5. The help pages define `maxit` as a **path total**:
  - H:glmnet maxit "Maximum number of passes over the data for all lambda values"
  - H:glmnet.control "maximum total passes over the data across all lambda values"
  - H:glmnet npasses "total passes over the data summed over all lambda values"
  - P06/P19 confirm this: the path is truncated at the lambda where the running total exceeds `maxit`, and `npasses` is then `maxit+1`, or slightly more (P19 maxit 2 → 4).
  - D5 instead gives each lambda `max_passes // L` passes. Consequences, measured in P16 at R's default thresh:
    - With small `max_passes`, the prototype truncates at lambda 2 where R reaches 3/7/18/38 lambdas (P06 maxit 10/40/100/200).
    - On hard paths with defaults `max_passes = 1e5`, `L = 100` (P03 np_gt, flmin_1e-8/2e-6 with fdev = 0, devmax = 1), a single lambda needs more than 1000 passes. The prototype then stops at 77/52/54 lambdas while R fits all 100.
    - A cumulative variant (`max_cd = max(1, max_passes − passes_used_so_far)`) reproduces R's path lengths in all these cases: 3/7 exactly, 17 vs 18 and 37 vs 38 for maxit 100/200, and 100/100 on the P03 cases.
  - D5 is binding on this spec, so R7.1 stands. The choice is raised as Q1.

## R10. lambda_max (data-derived path only)

- R10.1 Let `(β¹, b0¹)` be the solution of the first call (R7.3). Then:
  - `η = clip(b0¹ + z β¹, −EXMX, EXMX)`
  - `μ = 1/(1+exp(−η))`
  - `g_j = Σ_i z_ij · wn_i · (y_i − μ_i)`
  - Without `vp_j = 0` columns, `β¹ = 0` and `μ = ȳ` (intr) or 0.5 (no intercept), so `g_j` is the weighted covariance of `y` with the standardised column.
- R10.2 `lambda_max = max over eligible j of |g_j| / (max(alpha, ALPHA_FLOOR) · vp_j)`. A column is eligible if `vp_j > 0` and it is neither constant nor excluded.
  - P02 matches this in all 15 cases to ≤ 1.0e-15. Case G_pf0 matches to 3.6e-9, which is the convergence level of the first-fit residual.
  - alpha = 0 and alpha = 0.0005 both give the value for 0.001 (P02 F_alpha0/F_alpha0005: lmax 166.0119, identical); alpha = 0.002 gives exactly half (83.0059).
  - V: "For alpha = 0 (ridge) lambda.max would be ∞: in this case we pick a value corresponding to a small value for alpha close to zero."
  - Constant columns are excluded from the max (P02b H_const_pf: the column with s = 8.9e-16 does not determine lmax).
- R10.3 `lambda_max` itself is never reported directly; see R8.4.

## R11. Back-transformation and returned fields (fit)

For each stored lambda k (standardised `β_k`, `b0_k`, solver `dev_k` on `wn`):

- R11.1 `beta[:, k] = β_k / xs`. Constant and excluded columns are exactly 0.
- R11.2 `intercept[k] = b0_k − Σ_j xm_j · beta[j, k]` if `intr`, else exactly `0.0` (P02c: all a0 == 0 for C_noint, E_nostd_noint).
- R11.3 `dev_ratio[k] = 1 − dev_k / nd`.
  - H:glmnet "dev.ratio=1-dev/nulldev"; H:deviance.glmnet "this 'deviance' method returns (1-dev.ratio)*nulldev".
- R11.4 `dev[k] = dev_k · Σw`, on the raw weight scale.
  - P06: `deviance()` equals `(1−dev.ratio)·nulldev` exactly, and equals a recomputation from the coefficients with raw weights to 1.1e-15.
- R11.5 `nulldev = nd · Σw` (R6.2), a float.
- R11.6 `lambda`: per R8.4/R8.7, float64, non-increasing.
- R11.7 `npasses[k] = npass` returned by the k-th call.
  - R's `npasses` is the path total (H:glmnet "total passes ... summed over all lambda values"), so `npasses.sum()` is the comparable quantity.
  - Agreement is not exact in every case (see Q2 and acceptance A6).
- R11.8 `converged`: all True (R9.2).
- R11.9 `xmean = xm`, `xstd = xs`, as in R3.2–R3.4. Both are (p,) float64.
- R11.10 The number of nonzero coefficients per lambda (glmnet's `df`) is `count_nonzero(beta[:, k])`, excluding the intercept.
  - This equals R's `df`, including the ridge case where β ≈ 1e-37 still counts (P02c F_alpha0 df = 8).

## R12. Coefficients at an arbitrary lambda `s` (`coef(fit, s)`, exact = FALSE)

Used inside CV (R13.4). For a fitted path with lambdas `Λ_1 > … > Λ_m`, and coefficient columns `A_k = [intercept_k, beta[:, k]]`:

- R12.1 If `s ≥ Λ_1`, return `A_1`. If `s ≤ Λ_m`, return `A_m` (clamping).
- R12.2 Otherwise find `k` with `Λ_k > s ≥ Λ_{k+1}`. Let `f = (s − Λ_{k+1}) / (Λ_k − Λ_{k+1})` and return `f·A_k + (1−f)·A_{k+1}`. This is linear **in lambda**, not in log lambda.
  - P08: linear in lambda gives max|d| ≤ 1.1e-16, while linear in log lambda gives 2e-4–6e-4. Clamping is exact at both ends, including `s = 0`.
  - H:predict.glmnet: "the predict function uses linear interpolation to make predictions for values of 's' (lambda) that do not coincide with those used in the fitting algorithm".
- R12.3 If `s` equals some `Λ_k` exactly, the result must be exactly `A_k`. R12.2 gives that when the bracket `Λ_k > s ≥ Λ_{k+1}` is used (f = 0).
  - Duplicate lambdas on a user path: R12.2 never divides by zero because of the strict `Λ_k > s`. If a zero denominator can still arise, return `A_{k+1}`.
- R12.4 Link = `intercept + x·beta`; probability = `1/(1+exp(−link))` (P08: `predict(type="link")` equals `a0 + xβ` to 4.4e-16, and `type="response"` is its logistic).

## R13. Cross-validation (`cv_glmnet_binomial`)

H:cv.glmnet Details: "The function runs 'glmnet' 'nfolds'+1 times; the first to get the 'lambda' sequence, and then the remainder to compute the fit with each of the folds omitted."

- R13.1 Folds.
  - If `foldid` is given, it must have length n and integer values. Its distinct labels must be exactly `{1, …, K}`, with `K = max(foldid)`, and `K ≥ 3`. `nfolds` is then ignored.
    - H:cv.glmnet foldid "values between 1 and 'nfolds' ... If supplied, 'nfolds' can be missing". P10: foldid with nfolds=10 given equals nfolds missing.
    - R itself fails on labels {2, 5, 9} ("'x' and 'w' must have the same length", P09 CV9_labels), so raise `ValueError` for non-contiguous labels.
    - `K < 3`: R errors with "nfolds must be bigger than 3; nfolds=10 recommended" (P10, foldid with 2 folds; H:cv.glmnet "Smallest value allowable is 'nfolds=3'"). Raise `ValueError` with that text.
  - If `foldid is None`: require `3 ≤ nfolds ≤ n`. Then set `rng = numpy.random.default_rng(seed)` and `foldid = rng.permutation(np.resize(np.arange(1, nfolds+1), n))`.
    - This is a design choice that gives balanced sizes. I says these folds "cannot reproduce R's random stream".
- R13.2 Full fit: `full = fit_glmnet_binomial(x, y, w, **kwargs)`. The master lambda is `full["lambda"]`, the reported values after R8.4.
  - P09: `cv$glmnet.fit` and `cv$lambda` are identical to a plain `glmnet` call (lambda == full lambda: True in all 12 cases).
- R13.3 Fold fits: for each label k in ascending order, call `fit_glmnet_binomial(x[tr], y[tr], w[tr], **kwargs)` with `tr = foldid != k`, using the **same kwargs**.
  - With the data-derived path, each fold therefore computes its own `lambda_max`, its own default `flmin` (from its own n_train and p), and its own early stopping. With `lambda_user`, every fold uses that same sequence.
  - H:cv.glmnet lambda: "this is done for the full model (master sequence), and separately for each fold. The fits are then alligned using the master sequence", and "When 'lambda' is supplied, the same sequence is used everywhere". N: "let each model use its own lambdas, then predict at original set".
  - P09: rebuilding cvm/cvsd from independent plain `glmnet` fits on the training rows reproduces R to ≤ 4.4e-16 (cvm) and ≤ 3.6e-14 (cvsd) in all grouped cases.
  - A fold fit can raise `ValueError`, for example a single class in the training rows (R1.4). Let it propagate.
  - A `GlmnetConvergenceWarning` from a fold is passed through, and that fold's shorter path is used as is.
- R13.4 Out-of-fold predictions. For test rows `te = foldid == k`:
  - `C = coef_at(fold_fit_k, master_lambda)` per R12, which clamps outside the fold's own lambda range;
  - `η = C_0 + x[te] · C_{1:}`;
  - `P[te, :] = 1/(1+exp(−η))`.
  - P09: master lambdas outside a fold's range occurred in 11 of 12 cases (up to 19 values), and clamping reproduced R. `fit.preval` never contained NA.
  - P10: `fit.preval` equals the training-fold fit's link predictions (max|d| = 0).
- R13.5 Deviance per observation and lambda:
  - `Pc = clip(P, prob_min, 1 − prob_min)`
  - `D_il = −2·(y_i·log Pc_il + (1−y_i)·log(1 − Pc_il))`
  - Justification for `prob_min = 1e-5`:
    - P09 CV3_sep, a near-separable case with out-of-fold probabilities up to 1 − 7.4e-7: clip 1e-5 reproduces cvm to 1.3e-15 and cvsd to 3.8e-15. Clips 1e-6, 1e-9 and no clip leave 1.3e-7 errors; clip 1e-4 leaves 3.7e-6.
    - P10: `assess.glmnet` deviance for a supplied link is constant for q ∈ {1e-6, 5e-6, 9e-6, 1e-5} (12.20607264553245) and changes at q = 1.1e-5.
    - This bound is distinct from the solver's `PMIN = 1e-9`.
- R13.6 Grouped versus ungrouped (H:cv.glmnet grouped). With `N = n` (rows) and K folds, `grouped = (N / K ≥ 3)`.
  - Observed: N = 30, K = 10 (exactly 3) is grouped without warning. N = 30, K = 11 issues the warning "Option grouped=FALSE enforced in cv.glmnet, since < 3 observations per fold" (P10).
  - If not grouped, issue a `UserWarning` with that text.
- R13.7 Per-fold raw error (always computed; returned as `cvraw`, shape (K, nlam), rows in ascending label order): `W_k = Σ_{i∈k} w_i` and `cvraw[k, l] = Σ_{i∈k} w_i·D_il / W_k`.
  - Raw weights are used; R13 is invariant to weight scale (P10, 13.7×: cvm rel 2.2e-16).
  - A fold with `W_k = 0` would divide by zero. Not probed; raise `ValueError`.
- R13.8 If grouped (P09: CV1, CV2, CV3, CV4, CV5, CV6, CV7, CV8, CV10, CV13; cvm ≤ 1.3e-15, cvsd ≤ 3.6e-14):
  - `cvm[l] = Σ_k W_k·cvraw[k,l] / Σ_k W_k`
  - `cvsd[l] = sqrt( Σ_k W_k·(cvraw[k,l] − cvm[l])² / Σ_k W_k / (K − 1) )`
- R13.9 If ungrouped (P09 CV11_loo, CV12_lt3):
  - `cvm[l] = Σ_i w_i·D_il / Σ_i w_i`
  - `cvsd[l] = sqrt( Σ_i w_i·(D_il − cvm[l])² / Σ_i w_i / (N − 1) )`
- R13.10 `imin = min{ l : cvm[l] ≤ min(cvm) }` (the first index, which is the largest lambda among ties), and `lambda_min = lambda[imin]`.
  - P10 ties: four equal cvm values give index 1. P09: rule holds in all 12 cases.
  - H:cv.glmnet lambda.min: "value of 'lambda' that gives minimum 'cvm'".
- R13.11 `i1se = min{ l : cvm[l] ≤ cvm[imin] + cvsd[imin] }`, and `lambda_1se = lambda[i1se]`.
  - H:cv.glmnet: "largest value of 'lambda' such that error is within 1 standard error of the minimum". P09: 12/12.
  - With `cvup = cvm + cvsd` and `cvlo = cvm − cvsd` (P09; not part of the interface).
- R13.12 `nzero[l] = count_nonzero(full["beta"][:, l])`.
  - N 5.2: "'cv.glmnet()' now takes 'nzero' from the fitted object's 'df'". P09: nzero == full df in 12/12.
- R13.13 `coef_lambda_min = concat([full["intercept"][imin]], full["beta"][:, imin])`. Same for `coef_lambda_1se` with `i1se`.
  - These are the stored columns, not interpolated (P09: `coef(cv, s="lambda.min")` equals the full-fit column exactly, 12/12).
- R13.14 Returned dict: `lambda`, `cvm`, `cvsd`, `cvraw`, `nzero`, `lambda_min`, `lambda_1se`, `coef_lambda_min`, `coef_lambda_1se`, `glmnet_fit = full`, as I specifies.

## R14. Numerical hygiene (non-normative guidance)

- Use float64 throughout, and compute `alf` and the cumulative product exactly as in R8.2. Do not use `np.geomspace`, `np.logspace` or other closed forms, which differ by up to 5.6e-15 (P03).
- `n_pass` from the solver is `int64`; `npasses` is an int array.
- Do not modify inputs. Do not call R. Run single-threaded. Use no scikit-learn.

---

## A. Acceptance tests

The reference outputs are JSON files in `probes/out/`, written by the probe scripts.

- Layout of every file: matrices are stored **column-major as lists of columns**.
  - `data[...]["x"]` is a list of p columns, each of length n. In NumPy that is `np.array(x).T`.
  - `fits[key]["beta"]` is a list of nfit columns, each of length p.
  - Scalars may appear unboxed, so use `np.atleast_1d`.
  - In `args`, a `null` inside `upper.limits` means +Inf, and inside `lower.limits` it means −Inf. A `null` `args` means no extra arguments.
- Argument mapping from the R names in `args` to the interface: `alpha → alpha`, `nlambda → nlam`, `lambda → lambda_user`, `lambda.min.ratio → flmin`, `intercept → intr`, `standardize → isd`, `penalty.factor → penalty_factor`, `lower.limits → cl_lower`, `upper.limits → cl_upper`, `control$thresh → thresh`, `control$maxit → max_passes`.
  - Other `control` entries require the optional private constants of R0.
- `probes/kwmap.py` implements this mapping. `probes/P12_compare.py` and `P15_compare_edges.py` are working comparison harnesses.

Errors are "rel" = `max|py/R − 1|`, or, for coefficients, `max|py − R| / max(1, max|R|)` over the intercept row and the β rows of the common prefix.

### A1–A6: path fits, P12 scenarios S1–S13 (`probes/out/P12.json`, keys `S<i>_t1e-07` and `S<i>_t1e-14`)

| scenario | n | p | settings |
|---|---|---|---|
| S1 | 200 | 6 | unit weights, defaults |
| S2 | 150 | 8 | random weights, shifted/scaled x, alpha 0.5 |
| S3 | 60 | 100 | n < p, random weights, alpha 0.9 |
| S4 | 150 | 8 | random weights, intercept = FALSE, alpha 0.7 |
| S5 | 150 | 8 | S2 data, standardize = FALSE, alpha 0.7 |
| S6 | 150 | 8 | S2 data, alpha 0.5, penalty factors with zeros, finite and zero limits |
| S7 | 150 | 8 | S2 data with one constant column and one column varying by 1e-9 on 10 rows, pf |
| S8 | 150 | 8 | S2 data, alpha 0 |
| S9 | 150 | 8 | S2 data, alpha 0.6, 37 shuffled user lambdas |
| S10 | 200 | 6 | S1 data, nlambda 30, lambda.min.ratio 1e-3 |
| S11 | 300 | 10 | random weights, intercept −2.5 |
| S12 | 500 | 5 | strong signal, near-saturated |
| S13 | 200 | 6 | random weights, 25 zero weights, alpha 0.5 |

| id | check | tolerance | prototype result (P12) |
|---|---|---|---|
| A1 | `lambda` rel, all returned values, both thresholds | ≤ 1e-12 | ≤ 1.9e-15 |
| A2 | `nulldev` rel | ≤ 1e-12 | ≤ 3.4e-15 |
| A3 | path length `nfit` at thresh 1e-14 | equal | 13/13 equal |
| A3b | path length at thresh 1e-7 | equal, except ±1 allowed when `intr=False` (Q2) | 12/13 equal (S4: R 64, py 65) |
| A4 | coefficients at thresh 1e-14 (common prefix) | ≤ 1e-5 | ≤ 4.3e-6 (S3); others ≤ 4.3e-7 |
| A5 | `dev_ratio` absolute difference at thresh 1e-14 | ≤ 1e-6 | ≤ 4.2e-8 |
| A6 | coefficients at thresh 1e-7, reported metric (not a gate; D1 3E/4E rule) | report | ≤ 8.7e-3 (S3); S1 5.3e-8, S8/S10 ≤ 6.9e-16 |

### A7–A9: cross-validation, P12 scenarios C1–C7 (`cvs` keys `C<i>_t1e-07` and `C<i>_t1e-14`, using the stored `foldid`)

| scenario | based on | K | notes |
|---|---|---|---|
| C1 | S2 | 5 | unequal fold sizes |
| C2 | S3 | 5 | n < p |
| C3 | S9 | 4 | user lambda |
| C4 | S1 | 80 | ungrouped |
| C5 | S12 | 10 | — |
| C6 | S4 | 6 | no intercept |
| C7 | S6 | 5 | pf and limits |

| id | check | tolerance | prototype |
|---|---|---|---|
| A7 | `index` (lambda_min, lambda_1se) equal to R's 1-based `index` | exact, both thresholds | 14/14 |
| A8 | `lambda_min`, `lambda_1se` rel | ≤ 1e-12 | equal |
| A9 | `cvm` rel at thresh 1e-14 | ≤ 1e-5 | ≤ 1.1e-6 |
| A9b | `cvsd` rel at thresh 1e-14 | ≤ 2e-5 | ≤ 5.8e-6 (C2) |
| A9c | `coef_lambda_min` vs R `coef_min` at 1e-14 | ≤ 1e-5 | ≤ 4.0e-7 |
| A9d | the same at thresh 1e-7 | report | cvm ≤ 3.0e-3 (C2), coef ≤ 1.3e-3 |
| A9e | C4 (N/K = 2.5) issues the "grouped=FALSE" warning | present | — |

### A10–A16: edge behaviour (thresh 1e-7 unless stated; data and args in the named JSON; results of the prototype in `probes/out/P15_compare_edges.out`, `P16_budget.out`, `P18_compare.out`)

| id | source | check | expected |
|---|---|---|---|
| A10 | P02 (A_unit … K_unbal, 15 fits) | lambda rel ≤ 1e-12; nulldev rel ≤ 1e-12; nfit equal except ±1 for C_noint / E_nostd_noint; coef ≤ 1e-5 for the cases with intercept | prototype: lambda ≤ 1.7e-15, coef ≤ 4.9e-6 with intercept, ≤ 1e-3 without |
| A11 | P05 (user / auto variants, 19 fits; `auto_big1e30` and `auto_mnlam*_fdev1` need the optional private constants of R0) | nfit equal; lambda rel ≤ 1e-12, exact for λ = 0 (user values returned verbatim, sorted decreasing); coef ≤ 1e-5 | prototype: all nfit equal, coef ≤ 8.6e-6 |
| A12 | P06 `w_raw`, `w_raw_noint`, `zero_w`, `zv`, `zv_nostd`, `zv_zero_w` | nfit equal; `dev` equals `(1 − dev_ratio)·nulldev` to 1e-12 rel; zero-weight rows ≡ dropped rows (β equal to 1e-12) | prototype: equal nfit, coef ≤ 1.9e-6 |
| A13 | P03 nlam_1, P05 auto_nlam1/auto_nlam2 | first lambda `== 9.9e35` exactly when nfit ≤ 2 | met |
| A14 | P18 `r1`, `r4` | pf = Inf rule (R3.4): nfit 57 and 100, coef ≤ 1e-5 | 57/57, 100/100, 8e-8 |
| A15 | synthetic | weight-scale invariance: `w` and `13.7·w` give lambda, β and dev_ratio equal to 1e-12 rel; `nulldev` scales by 13.7 | — |
| A16 | synthetic | early stopping prefix property: a fit stopped early is the prefix of a user-lambda fit on the same `lambda` values (β to 1e-12) | — |

Tests that require D5 to be replaced (Q1), and are therefore **not** acceptance gates under this spec:

- P06 maxit10/40/100/200 and P19: R path lengths 3/7/18/38 and 1/1/1/2/2/2/2/2.
- P03 np_gt, flmin_1e-8, flmin_2e-6 and flmin_0 (control fdev = 0, devmax = 1): R returns 100 lambdas.

The prototype with D5 returns 1 lambda for the maxit cases and 77/52/54/52 lambdas for the P03 cases. With the cumulative budget it returns 3/7/17/37 and 100/100/100.

Error and warning tests (R1 and R13): each row of the R1 table and R13.1/R13.6 must produce the stated exception or warning class. Message text is required only where this spec quotes it (R13.1 nfolds message, R13.6 grouped message, R9.1 "did not converge").

---

## Q. Open questions (not resolvable from the allowed sources)

- **Q1 (D5 versus R's cumulative budget).**
  - The help pages and P06/P16/P19 show `maxit` is a path-total budget. D5's per-lambda split truncates paths that R completes (P03 np_gt: 77 vs 100 lambdas at default `max_passes`; P06 maxit10: 1 vs 3).
  - The alternative `max_cd = max(1, max_passes − passes_used)` matches R's lengths, but needs a maintainer decision to override D5.
  - R's exact accounting is not reproduced by either option. R reports `npasses = maxit + 1` (P06) or `maxit + 2` (P19 maxit 2 → 4, 6 → 8), which suggests the budget is checked at a coarser granularity than single passes. That is an inference.
- **Q2 (intercept = FALSE convergence scale).**
  - With `intr = False`, path lengths at thresh 1e-7 differ by one (P12 S4: 64 vs 65; P15 C_noint 63 vs 64, E_nostd_noint 74 vs 73), and pass totals differ (S4 749 vs 872).
  - P14 tried tolerance factors 1.0, 0.5 and 0.25, and a null deviance based on ȳ instead of 0.5. None reproduced R's pass counts. At thresh 1e-14 the paths agree (S4 64/64, coef 4.3e-7).
  - The scale R uses for its convergence test when there is no intercept is unknown.
- **Q3 (exact constancy criterion).**
  - Exact equality over positive-weight rows (R3.3) reproduces every case probed: s = 4.4e-16 or 8.9e-16 → constant; s = 1.6e-9 → not.
  - Whether R uses a small threshold between these values is unknown.
- **Q4 (pass counts in general).**
  - Per-path totals often match exactly (S1 336/336, S7, S8, S9, S10, P02 most cases), but not always (S3 846 vs 886, S12 2003 vs 1893; P05 user_single 21 vs 12).
  - The solver's internals are out of scope for this stage. `npasses` should be treated as informative, not as an acceptance gate.
- **Q5 (first lambda literally solved at BIG?).**
  - Fitting at `BIG` reproduces every first column, the reported `lambda = 9.9e35` when nfit ≤ 2, and the pf = 0 unpenalised start. That R does exactly this is an inference; R could also compute the null or unpenalised model directly.
  - For `alpha = 0`, R's tiny non-zero first-column β (≈ 1.8e-37) is reproduced to 5.8e-16 by solving at BIG, which supports the inference.
- **Q6 (behaviour when the first lambda fails).** Not observed (R9.3).
- **Q7 (negative weights; nlambda = 0).**
  - R accepts a negative weight silently and returns an empty model for `nlambda = 0` with a warning.
  - This spec raises `ValueError` for both (R1.5, R1.15). The maintainer may prefer otherwise.
- **Q8 (fold labels).**
  - R fails on non-contiguous labels with an unrelated error message (P09 CV9_labels). The spec raises a clear `ValueError` instead.
  - Whether a fold whose weights are all zero is handled by R was not probed (R13.7).
- **Q9 (the JSS paper).** Friedman, Hastie & Tibshirani (2010) and Tibshirani et al. (2012) are allowed sources, but the network fetch was blocked (see PROVENANCE). No rule here depends on them.
- **Q10 (`nulldev` wording).** H:glmnet describes `nulldev` as "Null deviance (per observation)", but the returned value is the weighted sum `nd·Σw` (P06). This spec follows the observation.
