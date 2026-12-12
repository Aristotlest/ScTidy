# SPEC B — Weighted binomial elastic-net inner solver (IRLS + coordinate descent)

Status: implementation-ready method specification for a clean-room Python/
numba reimplementation inside scTidy (GPL-3). Written 2026-11-23 by the
stage-1 specification author. The implementer must work from this document
only. Every rule is tagged FROM PAPER, FROM HELP TEXT (R help pages or
package vignette prose), FROM CALLER CONTRACT, or DESIGN DECISION.

## 0. Isolation statement (stage 1 compliance)

- No glmnet R code, Fortran or C++ (glmnetpp) was read; nothing under
  `the separate glmnet source-audit directory` was opened.
- No scTidy implementation was read (`_r/glmnet_binomial.py` and any copy;
  `docs/REGULON_RESPONSE_AND_ENET.md` was not opened). A file-NAME-only grep
  showed that the interface names occur only in `sctidy/_r/glmnet_binomial.py`;
  its contents were not opened, so no caller code was seen.
- Sources: Friedman, Hastie & Tibshirani (2010) as published; rendered help
  prose of `?glmnet`, `?glmnet.control`, `?glmnet.fit`; prose of the glmnet
  vignettes shipped with glmnet 4.1.10 ("An Introduction to glmnet",
  Appendix 0 "Convergence Criteria" and Appendix 1; "The family argument",
  IRLS section). Black-box runs of `glmnet(family="binomial")` (glmnet 4.1.10,
  `Rscript --vanilla`) on synthetic data.
- The spec author wrote a throwaway R prototype of THIS spec (from the paper
  and vignette text only, run inline from stdin, not kept) to measure the
  acceptance envelopes quoted in §8. It is not part of the deliverable.

## 1. Interfaces (FROM CALLER CONTRACT)

All three functions are `@numba.njit` (nopython; plain loops and NumPy
ufuncs/reductions only; no Python objects, no scipy). Arrays float64,
C-contiguous. No input array is modified in place.

```
binomial_null_deviance(y, w, intercept, pmin) -> float
binomial_deviance(y, w, prob, pmin) -> float
irls_wls_binomial(x, y, w, alpha, lam, penalty, cl_lower, cl_upper, intr,
                  thresh, max_irls, max_cd, exmx, pmin,
                  beta_init, intercept_init)
    -> (beta, intercept, dev, n_pass, converged)
```

| arg | type | meaning |
|---|---|---|
| x | (n, p) | standardized predictors (see §2) |
| y | (n,) | binary response, values exactly 0.0 or 1.0 |
| w | (n,) | observation weights, w_i ≥ 0, Σ w_i = 1 |
| alpha | float | elastic-net mixing, 0 ≤ α ≤ 1 |
| lam | float | λ ≥ 0 on the glmnet scale |
| penalty | (p,) | penalty factors vp_j ≥ 0, finite, already rescaled by the caller |
| cl_lower, cl_upper | (p,) | box limits on the STANDARDIZED coefficient scale, lower ≤ 0 ≤ upper; ±inf or ±9.9e35 allowed |
| intr | bool | fit an intercept |
| thresh | float | relative CD threshold as defined in the glmnet help (NOT pre-multiplied by the null deviance) |
| max_irls | int | max outer (IRLS) iterations in this call |
| max_cd | int | max coordinate-descent passes in this call (cumulative over IRLS iterations) |
| exmx | float | max |linear predictor| (glmnet.control default 250) |
| pmin | float | probability floor (glmnet.control default 1e-9) |
| beta_init | (p,) | warm start (standardized scale) |
| intercept_init | float | warm-start intercept |

Returns: `beta` new (p,) float64 array; `intercept` float; `dev` = deviance
(§3) at the returned solution; `n_pass` int64 = number of CD passes performed
in this call; `converged` bool.

## 2. Problem solved

Standardized-scale objective (FROM HELP TEXT `?glmnet` Details:
"−loglik/nobs + lambda*penalty"; penalty definition from the `alpha`
argument; penalty factor "multiplies lambda"; vignette: binomial objective):

```
F(β0, β) = −Σ_i w_i [ y_i η_i − log(1 + e^{η_i}) ]
           + λ Σ_j vp_j [ (1−α)/2 β_j² + α |β_j| ],   η_i = β0 + x_iᵀβ
subject to cl_lower_j ≤ β_j ≤ cl_upper_j;  β0 free (fixed at intercept_init if not intr)
```

With Σw = 1 the first term equals −loglik/nobs for unit weights. The
intercept is not penalized (FROM PAPER §2/§3).

Caller-side preprocessing (FROM HELP TEXT; not done inside these functions,
but required in the acceptance harness §8):
- weights normalised to sum 1 (scale-invariant problem; vignette notes glmnet
  rescales weights internally);
- x standardized with weighted mean and weighted 1/N variance:
  xm_j = Σ w_i x_ij, xs_j = sqrt(Σ w_i (x_ij − xm_j)²), Z = (x − xm)/xs
  (help: "standardize"; vignette: "1/N variance formula"; black-box KKT check
  in §7 holds only with this standardization);
- penalty factors rescaled to sum p: vp = pf · p / Σ pf ("internally rescaled
  to sum to nvars");
- limits transformed to the standardized scale: cl = limit · xs_j (because
  β_std,j = β_orig,j · xs_j; help: coefficients and limits are on the
  original scale; black-box: returned original-scale coefficients hit the
  limits exactly, e.g. range [0, 0.5] for upper.limits = 0.5);
- back-transform: β_orig = β/xs, a0 = β0 − Σ_j β_orig,j xm_j.

## 3. Deviance functions

Binary-y form only (saturated log-likelihood is 0 for y ∈ {0,1}; help:
"deviance = 2*(loglike_sat − loglike)").

`binomial_deviance(y, w, prob, pmin)` (FROM HELP TEXT definition; clipping
DESIGN DECISION):
```
pc_i = min(max(prob_i, pmin), 1 − pmin)
dev  = −2 Σ_i w_i · ( log(pc_i) if y_i > 0.5 else log(1 − pc_i) )
```

`binomial_null_deviance(y, w, intercept, pmin)`:
```
q0 = (Σ w_i y_i)/(Σ w_i)   if intercept      # FROM HELP: null = intercept model
q0 = 0.5                   otherwise         # FROM CALLER CONTRACT
q0 = min(max(q0, pmin), 1 − pmin)            # DESIGN DECISION (vignette calls
                                             #  pmin "minimum null probability")
dev0 = −2 Σ_i w_i ( y_i log q0 + (1−y_i) log(1−q0) )
```
Black-box (glmnet 4.1.10): `fit$nulldev` = dev0(w normalised) · Σ raw
weights (i.e. glmnet reports the weighted total, despite the help phrase "per
observation"); with intercept=FALSE, `nulldev` = 2·N·log 2 (q0 = 0.5
confirmed); `dev.ratio` = 1 − dev/dev0 to 8.5e-16 using unclipped fitted
probabilities.

## 4. Quadratic approximation (FROM PAPER §3; probability bounds DESIGN DECISION)

At the current (β0, β) at the start of each IRLS iteration:
```
η_i  = clip(β0 + x_iᵀβ, −exmx, exmx)          # DESIGN DECISION (exmx = "maximum allowed exponent")
p_i  = 1/(1 + exp(−η_i))
p_i  = clip(p_i, pmin, 1 − pmin)              # DESIGN DECISION (pmin; "implies a pmax of 1−pmin")
v_i  = w_i p_i (1 − p_i)                      # Newton weights (help: type.logistic="Newton", exact Hessian;
                                              #  vignette App. 0: w*_i = w_i p̂_i(1−p̂_i))
z_i  = η_i + (y_i − p_i)/(p_i(1 − p_i))       # working response (paper §3)
```
The paper's ε-rule (probabilities within 1e-5 of 0/1 set to 0/1 with weight
ε) is replaced by the pmin clip because glmnet.control exposes pmin, and the
help text defines it as the minimum probability with implied maximum 1−pmin;
clipping keeps v_i ≥ w_i·pmin(1−pmin) > 0 and z_i finite. On data without
(quasi-)separation no fitted probability approaches pmin and the rule has no
effect on results.

Never form z explicitly. Work with the weighted working residual
r_i = v_i (z_i − η_i) = w_i (y_i − p_i), updated as coefficients change.
Per IRLS iteration also precompute
xv_j = Σ_i v_i x_ij² and sv = Σ_i v_i.

## 5. Inner loop: penalized weighted least squares by cyclic CD

Minimise ½ Σ v_i (z_i − β0 − x_iᵀβ)² + λ Σ vp_j[(1−α)/2 β_j² + α|β_j|] in the box.

Coordinate update (FROM PAPER: soft-threshold operator S(z,γ) = sign(z)(|z|−γ)₊
and the weighted update of §2.4, generalized with penalty factor vp_j —
penalty factor FROM HELP TEXT; box projection DESIGN DECISION, exact because a
1-D convex function's minimiser on an interval is the projection of its
unconstrained minimiser):
```
u      = Σ_i x_ij r_i + xv_j β_j
den    = xv_j + λ (1 − α) vp_j
β_j'   = S(u, λ α vp_j) / den            if den > 0
β_j'   = 0                               if den == 0   # zero-variance column (help: such
                                                       #  coefficients "are set to zero")
β_j'   = min(max(β_j', cl_lower_j), cl_upper_j)
Δ      = β_j' − β_j
if Δ != 0:  r_i ← r_i − Δ v_i x_ij  (all i);  β_j ← β_j';  dlx ← max(dlx, xv_j Δ²)
```
Intercept update after each sweep, if intr (FROM PAPER: unpenalized
intercept, weighted mean of the partial residual):
```
Δ0 = (Σ_i r_i)/sv ;  β0 ← β0 + Δ0 ;  r_i ← r_i − Δ0 v_i ;  dlx ← max(dlx, sv Δ0²)
```
(Intercept term in dlx: DESIGN DECISION by analogy with v_j; black-box
prototype results were identical with and without it.)

Convergence measure (FROM HELP TEXT + vignette Appendix 0): `thresh` is
"the maximum change in the objective after any coefficient update ... less
than thresh times the null deviance". For an exact coordinate step the
quadratic loss changes by ½ xv_j Δ², i.e. by xv_j Δ² on the deviance
(2 × −loglik) scale; vignette Appendix 0 states exactly this measure,
Δ_j = v_j(β^o − β^n)² with v_j the weighted sum of squares, and its max over
a complete cycle. Hence
```
tol = thresh · binomial_null_deviance(y, w, intr, pmin)       # computed inside
sweep converged  ⇔  dlx < tol      (dlx reset to 0 at the start of each sweep)
```

Sweep schedule (FROM PAPER §2.6 "active set" strategy; exact switching rule
DESIGN DECISION):
```
full ← True
loop:
    if n_pass ≥ max_cd: inner_failed ← True; exit loop
    n_pass ← n_pass + 1
    sweep over j = 0..p−1 if full, else over {j : β_j ≠ 0} (evaluated at sweep start),
        in increasing j; then intercept update
    if dlx < tol:
        if full: exit loop (inner converged)
        else:    full ← True          # confirm with a complete cycle
    else:
        full ← False                  # iterate on the active set
```
Every sweep (full or active-set) counts as one pass (help: npasses = "total
passes over the data").

## 6. Outer loop (IRLS) and termination (vignette Appendix 0 + DESIGN DECISION)

```
β ← copy(beta_init); β0 ← intercept_init; n_pass ← 0; converged ← False
for it in 1..max_irls:
    build §4 quantities at (β0, β); save β_old ← copy(β), β0_old ← β0
    run §5 inner loop
    if inner_failed: break                     # converged stays False
    ch = max_j xv_j (β_j − β_old_j)²  (and sv (β0 − β0_old)² if intr)
    if ch < tol: converged ← True; break       # vignette: "if this Newton step had no
                                               #  impact, we declare outer-loop convergence"
η = clip(β0 + xβ, −exmx, exmx); prob = 1/(1+exp(−η))
dev = binomial_deviance(y, w, prob, pmin)
return β, β0, dev, n_pass, converged
```
- xv, sv in `ch` are those of the current IRLS iteration (weights "as we
  entered the current inner loop").
- Unit Newton steps, no step halving (vignette "family" IRLS section: built-in
  families take a unit Newton step).
- Non-convergence (max_irls exhausted or max_cd exceeded): return the current
  iterate, its deviance, the true n_pass, converged=False. Never return NaN,
  never raise inside the njit function. Callers decide whether to warn
  (glmnet signals this via jerr; not reproduced).
- intr=False: β0 stays exactly intercept_init (callers pass 0.0) and
  tol uses the q0 = 0.5 null deviance.
- lam = 0 is allowed (unpenalized IRLS); separable data may then hit the
  pmin/exmx bounds and/or max_irls — documented, not special-cased.

## 7. KKT conditions (derived; used as unit acceptance)

Let p_i = sigmoid(β0 + x_iᵀβ) (clip irrelevant on non-separable test data),
g_j = −Σ_i w_i x_ij (y_i − p_i) + λ(1−α) vp_j β_j, c_j = λ α vp_j.
Optimality of F (convex, box-constrained, subgradient of |·|):

| state | condition | violation measure |
|---|---|---|
| intercept (intr) | Σ w_i (y_i − p_i) = 0 | |Σ w_i (y_i − p_i)| |
| l_j < β_j < u_j, β_j ≠ 0 | g_j + c_j sign(β_j) = 0 | |g_j + c_j sign β_j| |
| β_j = 0, l_j < 0 < u_j | |g_j| ≤ c_j | max(0, |g_j| − c_j) |
| β_j = u_j > 0 | g_j + c_j ≤ 0 | max(0, g_j + c_j) |
| β_j = l_j < 0 | g_j − c_j ≥ 0 | max(0, c_j − g_j) |
| β_j = 0 = l_j < u_j | g_j + c_j ≥ 0 | max(0, −g_j − c_j) |
| β_j = 0 = u_j > l_j | g_j − c_j ≤ 0 | max(0, g_j − c_j) |
| l_j = u_j = 0 | none | 0 |

"At a bound" means |β_j − bound| ≤ 1e-12·max(1, |bound|).
Black-box check of this derivation on glmnet itself (n=200, p=10, random
weights, α=0.5, penalty factors incl. 0 and 2, upper limit 0.5 on x1, lower
limit −0.2 on x2, harness of §2, 71 lambdas): max violation 1.7e-5 at
thresh=1e-7, 9.8e-7 at 1e-10, 7.2e-9 at 1e-14; intercept score ≤ 1.1e-15.
This confirms the standardization, penalty-factor rescaling and limit
scaling conventions in §2.

## 8. Acceptance

Harness (test code, not part of the module): implement §2 preprocessing; get
the λ sequence from `glmnet(x, y, family="binomial", weights=wr, alpha=α,
penalty.factor=pf, lower.limits=L, upper.limits=U, thresh=1e-7)$lambda`;
refit R with `lambda=` that sequence at thresh=1e-16 ("tight reference").
Python path: first λ starts from β = 0, β0 = logit(clip(Σ w y, pmin, 1−pmin));
each next λ warm-starts from the previous solution; max_irls = 25 (mxitnr
default, FROM HELP TEXT), max_cd = 1e5, exmx = 250, pmin = 1e-9 (current
glmnet.control() values; note the vignette prose lists pmin 1e-5 but the
installed control reports 1e-9). Compare original-scale `coef()` incl.
intercept. Scenarios (at least): (S1) n=300, p=8, α=1, unit weights;
(S2) n=150, p=20, α=0.5, random weights U(0.2,3); (S3) n=80, p=40 (p > n),
α=0.9, random weights; (S4) n=500, p=5, α=1, large coefficients (true
β ≈ 9, 9, 4.5); (S5) the KKT dataset of §7 with penalty factors and limits.
Data: X ~ N(0,1), y ~ Bernoulli(sigmoid(0.3 + Xβ)) with fixed seeds.

Gates:

1. Unit/KKT (no oracle): at thresh = 1e-14, every λ of S1–S5: all §7
   violations ≤ 1e-7 (glmnet itself: 7.2e-9); converged=True; bounds
   respected exactly (cl_lower ≤ β ≤ cl_upper bitwise); β_j = 0 whenever
   cl_lower_j = cl_upper_j = 0; result independent of the scale of w after
   renormalisation (≤ 1e-12 rel); with all vp_j > 0, α > 0, warm start at the
   null model (β = 0, β0 = logit ȳ_w) and λ ≥ λ_max =
   max_j |Σ_i w_i x_ij (y_i − ȳ_w)| / (α vp_j), the result is β = 0 exactly.
2. Tight parity (solver correctness): Python at thresh = 1e-16 vs R tight
   reference: per λ, max |Δcoef| ≤ 1e-5 · max(1, max|coef_R|); dev.ratio
   |Δ| ≤ 1e-8; for |coef_R| > 1e-6·max|coef_R| identical signs; where
   coef_R = 0, |coef_py| ≤ 1e-6·max|coef_R|.
   Spec-author prototype measured (S1–S4): rel 4.0e-8, 6.6e-8, 9.1e-7,
   5.3e-8; signs identical; |coef_py| ≤ 1.2e-16 where coef_R = 0.
3. Default-threshold parity (thresh = 1e-7 on both sides). Let
   E = max over path |coef_R(1e-7) − coef_R(tight)| (glmnet's own
   convergence error). Require max |coef_py(1e-7) − coef_R(1e-7)| ≤ 3E and
   max |coef_py(1e-7) − coef_R(tight)| ≤ 4E; support/sign mismatches vs
   coef_R(1e-7) allowed only for entries with max(|coef_py|, |coef_R|) ≤ 2E.
   Spec-author prototype measured (S1–S4): E = 2.8e-3, 2.9e-2, 5.4e-2,
   1.9e-2; py-vs-R(1e-7) = 1.71E, 0.43E, 0.62E, 0.45E; py-vs-tight = 2.71E,
   1.43E, 1.20E, 1.43E; support mismatches 1/568, 1/2000, 3/3640, 1/420
   entries, largest |coef| among them 6.0e-3 (S3, ≈ 0.11E).
4. Project targets (report, see open decision D1): selected λ rel err
   ≤ 1.6e-15, identical selected sets/signs, coefficient abs diff ≤ 4.5e-3 on
   magnitude-45 coefficients (≈ 1e-4 relative). These are reproducible by
   construction for the λ grid (λ is copied), but the coefficient target is
   tighter than glmnet's own default-threshold error in the scenarios above
   (E/max|coef| = 1e-3 … 7e-3), so it can only be guaranteed when compared
   at a tight threshold (gate 2) or if the implementation happens to follow
   glmnet's internal iteration order. The spec-author prototype reached
   0.43E–1.71E against glmnet at thresh 1e-7, i.e. 1e-3–5e-3 relative, not
   1e-4.

## 9. Open design decisions

- D1. Default-threshold parity: the documented information (paper + help +
  vignette) fixes the optimum and the stopping measure, not glmnet's exact
  iteration order (strong-rule screening, ever-active sets, path-level
  bookkeeping are outside this inner solver). Recommend gating on §8.2/§8.3
  and treating the project's 4.5e-3/≈1e-4-relative figure as a report item,
  or re-baselining it with thresh ≤ 1e-12 on both sides.
- D2. `thresh` is interpreted as the help-text relative threshold and is
  multiplied by the null deviance inside `irls_wls_binomial`. If the path
  driver that calls it already pre-multiplies, it must be changed to pass the
  raw value (both live in the replacement module; no other caller exists).
- D3. pmin clipping of probabilities (instead of the paper's ε = 1e-5 rule)
  and of the null probability q0; exmx clipping of η. Only affects
  (quasi-)separable data.
- D4. Active set = currently non-zero coefficients; full confirmation sweep
  after active-set convergence. Intercept included in dlx and ch.
- D5. max_cd is cumulative over IRLS iterations within one call.
- D6. Column with den = 0 is set to 0 (then clipped; bounds contain 0).

## 10. Provenance log

1. Friedman, J., Hastie, T., Tibshirani, R. (2010) Regularization Paths for
   Generalized Linear Models via Coordinate Descent. J. Stat. Softw. 33(1):
   1–22. doi:10.18637/jss.v033.i01. Used: §2.1 naive update and
   soft-threshold operator (caller cites eq. (5)); §2.4 weighted update with
   denominator Σ w_i x_ij² + λ(1−α) (caller cites eq. (8)); §2.6 active-set
   cycling; §3 logistic quadratic approximation (z_i, w_i = p̃(1−p̃)), outer/
   middle/inner loops, unpenalized intercept, ε-guard on probabilities.
   Equation numbers are quoted as given by the caller; the article could not
   be re-fetched in this session (network access to jstatsoft.org /
   PMC / Europe PMC blocked or erroring), so the formulas are restated from
   the published text and validated by the KKT and parity experiments.
2. glmnet 4.1.10 help prose (rendered via `tools::Rd2txt`): `?glmnet`
   (thresh, alpha penalty, penalty.factor rescaling, lower/upper.limits,
   standardize, objective, dev.ratio, nulldev, npasses, type.logistic),
   `?glmnet.control` (pmin "minimum probability ... implies a pmax of
   1−pmin", exmx "maximum allowed exponent", big, mxitnr, epsnr), `?glmnet.fit`
   (IRLS description, thresh wording).
3. glmnet vignette "An Introduction to glmnet" (glmnet/doc/glmnet.Rmd,
   also https://glmnet.stanford.edu/articles/glmnet.html): logistic objective
   and proximal-Newton description; weights rescaled internally;
   Appendix 0 "Convergence Criteria" (Δ_j = v_j(β^o−β^n)², max over a cycle;
   logistic weights w_i p̂_i(1−p̂_i); outer loop uses the same measure between
   the coefficients before and after the inner loop); Appendix 1 internal
   parameters.
4. glmnet vignette "The family Argument for glmnet" (glmnetFamily.Rmd):
   built-in families take unit Newton steps, no step-size halving.
5. Tibshirani et al. (2012) Strong rules for discarding predictors in
   lasso-type problems, JRSSB 74(2):245–266 (cited by `?glmnet`; background
   for D1 only, not used in the inner solver).
6. Black-box experiments (glmnet 4.1.10, R-oracle Rscript, 2026-11-23): null
   deviance scale with/without intercept; dev.ratio formula; exact limit
   attainment; KKT on standardized scale at three thresholds; glmnet
   self-envelope 1e-7 vs 1e-16 over 4 scenarios; prototype parity (§8).
   Inline stdin scripts; no files kept.
