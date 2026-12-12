# SPEC A — Kernel PLS regression (Dayal & MacGregor 1997, algorithm 1)

Status: implementation-ready method specification for a clean-room Python
reimplementation inside scTidy (GPL-3). Written 2026-11-23 by the stage-1
specification author. The implementer must work from this document only.

## 0. Isolation statement (stage 1 compliance)

- No source code of R package `pls` was read, printed or deparsed (no
  `body()`, `getAnywhere`, printing `kernelpls.fit`, no R/ directory or tarball).
- No scTidy implementation was read (`stats/_scslide_core.py` and any copy, in any
  location). A file-name-only grep showed that the interface names
  `kernel_pls`/`pls_r2_rmsep` are not referenced anywhere else in the repo;
  no file contents were opened.
- Sources used: published algorithm description (Dayal & MacGregor 1997),
  general PLS theory, rendered R help-page prose (`?pls::kernelpls.fit`,
  `?pls::mvr`, `?pls::R2`/`mvrVal`), and black-box runs of
  `pls::kernelpls.fit` / `pls::plsr` / `pls::R2` / `pls::RMSEP` (pls 2.9.0,
  `Rscript --vanilla`) on synthetic data.
  Black-box runs only compared pls outputs with formulas written from this
  spec; no pls internals were inspected.

## 1. Scope and interface (fixed by callers)

```
kernel_pls(x, y, ncomp) -> dict
pls_r2_rmsep(y, fitted) -> (r2, rmsep)
```

Inputs: `x` float64 (n, p); `y` float64 (n, q) — a 1-D `y` of length n is
accepted and treated as (n, 1); `ncomp` int. Centering is always applied
(pls `center=TRUE`); no scaling.

Validation (DESIGN DECISION): raise `ValueError` if x/y are not finite, if
row counts differ, if n < 2, or unless `1 <= ncomp <= min(n - 1, p)`.
Black-box: pls accepts `ncomp = n` when p > n but the extra component is pure
rounding noise (normalised noise vector), so it is excluded by contract.

Returned dict (all float64 `numpy.ndarray`, C-order, no dimnames):

| key | shape | meaning (pls name) |
|---|---|---|
| `scores` | (n, ncomp) | X scores T (`scores`) |
| `loadings` | (p, ncomp) | X loadings P (`loadings`) |
| `loading_weights` | (p, ncomp) | weights W (`loading.weights`) |
| `projection` | (p, ncomp) | R with T = Xc R (`projection`) |
| `y_loadings` | (q, ncomp) | Q (`Yloadings`) |
| `y_scores` | (n, ncomp) | U (`Yscores`) |
| `x_means` | (p,) | column means of x (`Xmeans`) |
| `y_means` | (q,) | column means of y (`Ymeans`) |
| `fitted` | (n, q, ncomp) | cumulative fitted values, ORIGINAL y scale (`fitted.values`) |
| `residuals` | (n, q, ncomp) | y − fitted (`residuals`) |
| `x_var` | (ncomp,) | X variance explained per component (`Xvar`) |
| `x_total_var` | scalar float | total X sum of squares (`Xtotvar`) |

`x_total_var` is returned as a Python `float` (0-d). For q = 1, `y_loadings`
is (1, ncomp) and `fitted`/`residuals` are (n, 1, ncomp) — no squeezing.

## 2. Notation

Xc = x − 1 x̄ᵀ, Yc = y − 1 ȳᵀ (x̄, ȳ are plain arithmetic column means).
a = 1..A indexes components, A = ncomp. ‖·‖ is the Euclidean norm.

## 3. Algorithm (FROM PAPER: Dayal & MacGregor 1997, algorithm 1; sign rule DESIGN DECISION)

Algorithm 1 deflates only the cross-product matrix XᵀY; X itself is never
deflated and XᵀX is never formed (consistent with the pls help text: "the
fastest of the latter, not calculating the crossproduct matrix of X ... In the
Dayal & MacGregor paper, this is 'algorithm 1'").

```
S ← Xcᵀ Yc                                  # (p, q)
for a = 1..A:
    # 3.1 weight vector
    if q == 1:
        w ← S[:,0]
    else:
        # dominant eigenvector of S Sᵀ (p×p) — or equivalently, via the
        # smaller problem: v = dominant eigenvector of Sᵀ S (q×q), w ← S v.
        # Either route; use the smaller matrix (q < p → q×q, else p×p).
        w ← dominant eigenvector (see 3.1a)
    w ← w / ‖w‖
    # 3.1b sign rule (DESIGN DECISION, see §4)
    g ← Sᵀ w ;  k ← argmax_i |g_i| (first index on ties)
    if g_k < 0: w ← −w
    # 3.2 projection vector (so that t = Xc r)
    r ← w − Σ_{j<a} (p_jᵀ w) r_j
    # 3.3 scores and loadings
    t  ← Xc r
    tt ← tᵀ t
    p_a ← Xcᵀ t / tt                         # X loading
    q_a ← Sᵀ r / tt                          # Y loading (= Ycᵀ t / tt)
    # 3.4 deflate the cross-product only
    S ← S − tt · p_a q_aᵀ
    store w, r, t, p_a, q_a, tt
```

3.1a Eigenvector: use a symmetric eigensolver (`numpy.linalg.eigh`) and take
the eigenvector of the largest eigenvalue. If the q×q route is used,
w = S v then normalise. (FROM PAPER: the paper recommends the smaller of the
two eigenproblems.) For q = 1 never call an eigensolver: w = S/‖S‖ exactly
(black-box: pls W[:,1] equals Xcᵀyc/‖Xcᵀyc‖ to 0 ulp-level difference).

3.2 The recursion for r is the published one; it is algebraically equal to
R = W (PᵀW)⁻¹ (black-box verified, max diff 3e-16). Implement the recursion
(numerically what was validated), not the inverse.

Derived quantities (all FROM PAPER/standard PLS, black-box verified):

- `scores` T = [t_1..t_A]; T = Xc R (verified 4e-16); columns of T are
  mutually orthogonal; W has orthonormal columns.
- `loadings` P = Xcᵀ T diag(tt)⁻¹ (verified 2e-16).
- `y_loadings` Q = Ycᵀ T diag(tt)⁻¹ (verified 1e-16).
- `y_scores` U (black-box determined; pls U is NOT simply Yc Q diag(qᵀq)⁻¹):
  ```
  u_a ← Yc q_a / (q_aᵀ q_a)
  for j < a:  u_a ← u_a − t_j (t_jᵀ u_a) / tt_j       # modified Gram–Schmidt
  ```
  Equivalent forms (all agree with pls to ≤ 2e-14): orthogonalising the
  un-updated vector against previous t's, or u_a = Y_a q_a/(q_aᵀq_a) with the
  deflated Y_a = Yc − Σ_{j<a} t_j q_jᵀ. Consequence: Uᵀ T is upper triangular.
- `x_means`, `y_means`: arithmetic column means.
- `fitted[:, :, a−1]` = ȳᵀ (broadcast) + T[:, :a] Q[:, :a]ᵀ (original y
  scale, means INCLUDED; black-box diff 0).
- `residuals[:, :, a−1]` = y − fitted[:, :, a−1].
- `x_var[a]` = ‖p_a‖² · tt_a (pls `Xvar`, verified 4e-15).
- `x_total_var` = Σ_ij Xc_ij² (pls `Xtotvar`, verified exact). With
  A = rank(Xc), Σ x_var = x_total_var (verified, ratio 1).
- Regression coefficients (not returned, useful for tests):
  B_a = R[:, :a] Q[:, :a]ᵀ; pls `coefficients[,,a]` matches (diff 0).

Degeneracy (DESIGN DECISION): if ‖w‖ before normalisation is exactly 0, or
tt is exactly 0, raise `FloatingPointError` with a message suggesting a
smaller ncomp. Black-box: pls itself does not stop — when the deflated XᵀY is
zero up to rounding, it normalises the rounding residue, producing arbitrary
but finite components (observed on an orthogonal design). Such components are
not reproducible by any implementation and are excluded from acceptance
(see §6, "numerically degenerate component").

## 4. Sign conventions (black-box findings)

- q = 1: pls output is deterministic; w = +S/‖S‖ at every component, hence
  every output column has a definite sign. The rule in 3.1b never flips w
  when q = 1 (g = Sᵀw = ‖S‖ > 0). **No sign flips permitted for q = 1.**
- q > 1: pls takes the eigenvector sign returned by R's LAPACK
  `eigen(symmetric=TRUE)`. Black-box (300 random problems, 910 components):
  component 1 always matched R `eigen()` of the smaller cross-product matrix,
  but at components ≥ 2 the sign agreed with an independently recomputed
  R `eigen()` only 85–95 % of the time; no simple rule (first element, largest
  element, sum, Sᵀw element, SVD sign) reproduced it (each ≈ 50 %). The sign
  is therefore an artefact of LAPACK arithmetic and cannot be reproduced
  portably. **For q > 1, a per-component sign flip relative to pls is
  permitted.** A flip of component a negates, consistently, column a of
  W, R, T, P, Q and U; fitted, residuals, coefficients, x_var, x_total_var
  are invariant. The rule 3.1b makes the Python output deterministic.

## 5. `pls_r2_rmsep(y, fitted)` (FROM HELP TEXT `?pls::R2`; black-box verified)

Inputs: y (n, q) or (n,), fitted (n, q, A) as returned above.
Outputs: r2, rmsep, each float64 (q, A + 1); column 0 is the intercept-only
(0-component) model, column a is the a-component model
(`estimate="train"`, `intercept=TRUE`).

```
SST_k   = Σ_i (y_ik − ȳ_k)²
SSE_k,0 = SST_k ;  SSE_k,a = Σ_i (y_ik − fitted_ika)²
r2[k,a]    = 1 − SSE_k,a / SST_k          # r2[:,0] == 0 exactly
rmsep[k,a] = sqrt(SSE_k,a / n)            # divisor n, not n−1
```

Help text: "R² ... calculated as 1 − SSE/SST, where SST is the (corrected)
total sum of squares"; "RMSEP simply calls MSEP and takes the square root".
Black-box: divisor n confirmed (rmsep[:,0] = sqrt(SST/n); diff 4e-16);
r2 diff 1e-16; q = 1 output shape is (1, A+1).
Constant response column (SST_k = 0): pls would yield −Inf/NaN; DESIGN
DECISION: follow IEEE arithmetic (`numpy.errstate(divide="ignore",
invalid="ignore")`), returning nan/−inf without raising, so the behaviour
matches R's division semantics.

## 6. Acceptance tests (black-box oracle: pls 2.9.0)

Oracle call: `pls::kernelpls.fit(X, Y, ncomp)` (equals `plsr(Y ~ X, ncomp,
method="kernelpls")$...`, verified identical), and
`R2(m, estimate="train", intercept=TRUE)$val[1,,]`,
`RMSEP(m, estimate="train", intercept=TRUE)$val[1,,]`.
Error metric per key: rel = max|py − R| / max|R| over the whole array. For
q > 1 first align signs per component: s_a = sign(Σ_j W_py[j,a]·W_R[j,a]),
multiply column a of W, R, T, P, Q, U by s_a.

Data generator for the measured envelope: X = N(0,1) n×p with column scales
exp(N(0,1)); Y = X[:, :2] B + N(0,1) noise; n ∈ [8, 60], p ∈ [2, 40],
q ∈ {1, 2..5}. Measured max rel error of a paper-derived reference (written by
the spec author directly from §3, in R) vs pls, 300 problems:

| key group | ncomp ≤ 10 | ncomp = min(n−1,p) |
|---|---|---|
| fitted, residuals, x_var, x_total_var, coefficients | ≤ 5e-15 | ≤ 2.3e-13 |
| scores, projection, y_loadings, y_scores | ≤ 7e-13 | ≤ 6e-12 |
| loadings, loading_weights | ≤ 4e-10 | ≤ 3.5e-9 |

(Error growth across components is the usual loss of orthogonality of
Krylov/deflation schemes; different summation order between BLAS builds
causes it, not a method difference.)

Required tolerances:

1. Invariant quantities (fitted, residuals, x_var, x_total_var, x_means,
   y_means, coefficients B_a, r2, rmsep): rel ≤ 1e-10 for all ncomp.
2. Per-component arrays (sign-aligned for q > 1): component 1 rel ≤ 1e-12;
   all components rel ≤ 1e-8 when ncomp ≤ 10; rel ≤ 1e-6 at
   ncomp = min(n−1, p).
3. q = 1: no sign alignment applied; test (2) must pass unaligned.
4. Structural properties (no oracle): ‖w_a‖ = 1 and WᵀW = I (≤ 1e-12);
   TᵀT diagonal (off-diagonal ≤ 1e-10·max tt); T = Xc R (≤ 1e-12 rel);
   Uᵀ T upper triangular (strict lower part ≤ 1e-10 rel); Σ x_var =
   x_total_var at ncomp = rank (≤ 1e-10 rel); r2[:,0] == 0;
   r2 equals squared correlation of y and fitted (help text) ≤ 1e-10.
5. Edge cases: q = 1 with 1-D y input; q > p (e.g. n=50, p=5, q=6); p > n
   with ncomp = n−1 (residuals ≈ 0, ≤ 1e-12 rel to y scale); ncomp = p with
   p < n; ncomp out of range → ValueError.
6. Exclusion: a component is "numerically degenerate" if tt_a < 1e-8·tt_1
   (e.g. near-collinear columns, observed tt ≈ 2e-11 vs 150 → loadings rel
   err up to 1); such components and all later ones are excluded from (2)
   but (1) is still checked for components before them.

Black-box script requirement: the R oracle must be invoked only through the
public functions listed above with data written as numbers (e.g. via a CSV/
.npy bridge); do not print pls internals.

## 7. Provenance log

1. Dayal, B.S. & MacGregor, J.F. (1997) Improved PLS algorithms.
   J. Chemometrics 11(1):73–85. doi:10.1002/(SICI)1099-128X(199701)11:1<73::AID-CEM435>3.0.CO;2-#
   — algorithm 1 (deflate XᵀY only, r-recursion, loadings via scores,
   smaller eigenproblem). Not re-fetched in this session (publisher paywall;
   network fetch blocked); algorithm restated from the published description
   and confirmed black-box as recorded in §3.
2. de Jong, S. (1993) SIMPLS: an alternative approach to partial least
   squares regression. Chemom. Intell. Lab. Syst. 18:251–263.
   doi:10.1016/0169-7439(93)85002-X — background: R = W(PᵀW)⁻¹, T = XR.
3. Lindgren, F., Geladi, P. & Wold, S. (1993) The kernel algorithm for PLS.
   J. Chemometrics 7:45–59. doi:10.1002/cem.1180070104 — kernel/NIPALS
   equivalence background.
4. de Jong, S. & ter Braak, C.J.F. (1994) Comments on the PLS kernel
   algorithm. J. Chemometrics 8:169–174. doi:10.1002/cem.1180080208 (cited by
   the pls help page; background only).
5. R help text, pls 2.9.0: `?kernelpls.fit` (Value: component names and
   dimensions; "results are equal to the NIPALS algorithm"; algorithm 1),
   `?mvr` (centering), `?mvrVal` (R2 = 1 − SSE/SST; RMSEP = sqrt(MSEP);
   intercept column; train estimate). Rendered with
   `tools::Rd2txt(utils:::.getHelpFile(help(...)))`.
6. Mevik, B.-H. & Wehrens, R. (2007) The pls package. J. Stat. Softw.
   18(2). doi:10.18637/jss.v018.i02 — general documentation (not needed for
   formulas).
7. Black-box experiments (pls 2.9.0, sctidy env Rscript, 2026-11-23):
   output-convention identities (§3), Yscores hypothesis tests (4 problem
   shapes), sign study (300 problems), R2/RMSEP divisor, ncomp edge cases,
   degenerate orthogonal design, tolerance envelope (300 problems × 2 ncomp
   regimes). Probes were inline Rscript stdin programs; no files kept.
