# Maintainer decisions on glmnet_irls SPEC open items (2026-11-23)

- D1: There are two gates and both block.
  - (a) The existing project oracle test `tests/regulon/test_regulon_elastic_net_glmnet_oracle.py` must still pass unchanged. It checks selected sets, signs and frequencies, and the selected-lambda relative error.
  - (b) The SPEC tight-threshold gate: thresh=1e-16 on both sides, coefficient relative error <=1e-5. The default-thresh coefficient difference is a reported metric with the SPEC 3E/4E rule.
  - If (a)'s coefficient tolerance (4.5e-3) fails while (b) passes, report it to the maintainer. Do not loosen tests.
- D2: The caller `fit_glmnet_binomial` is kept and already passes an ABSOLUTE threshold (`thresh * nulldev`). So the `irls_wls_binomial` `thresh` argument is absolute, and the inner function must not multiply it again.
- D3: Accepted. Clip probabilities to [pmin, 1-pmin] and eta to ±exmx. Document it.
- D4: Accepted (active set + full confirmation sweep; intercept included in the convergence measure).
- D5: `max_cd` is the per-call total across IRLS iterations. The caller sets `max_cd = max(1, max_passes // nlam)` per lambda. Accepted.
- D6: Accepted (zero-denominator column gives coefficient 0).

## D7 (maintainer, 2026-11-23, after stage-2 report)
The black-box evidence supports a caller tolerance of 0.5 * thresh * nulldev: CD pass counts are identical to glmnet in S1, S4 and S6, and the 3E/4E rule passes in every scenario.
At integration, the integrator runs the existing scTidy oracle test (gate a) twice:
1. the caller unchanged (thresh * nulldev);
2. the caller changed to 0.5 * thresh * nulldev.

Adopt 0.5 if gate (a) passes with it. If both pass, still adopt 0.5, because it matches glmnet's pass counts. If neither passes, report both. Inner-solver semantics stay absolute (D2).

## Path driver (maintainer, 2026-12-05)

The lambda-path driver and cross-validation in `_r/glmnet_binomial.py` were re-implemented in a second clean room. The documents for that work are:

- interface: `DRIVER_INTERFACE.md`;
- specification: `DRIVER_SPEC.md`;
- stage records: `DRIVER_PROVENANCE_STAGE1.md` and `DRIVER_PROVENANCE_STAGE2.md`.

The maintainer answered the open questions of the specification as follows.

- **D8 (replaces D5).** `max_passes` is a path total, as glmnet's help pages define `maxit`. The k-th solver call receives `max(1, max_passes - passes used by the earlier calls)`.
  - Under D5, each lambda received `max_passes // nlam`. That split truncated paths that glmnet completes, for example 77 against 100 lambdas on a p > n probe.
  - Under D8, the path lengths equal glmnet's, or are one lambda shorter when glmnet overshoots its budget.
- **Q2.** With `intr=False`, the path may be one lambda longer or shorter than glmnet's at the default threshold. This is accepted as a known difference; the paths agree at a tight threshold. scTidy's callers always fit an intercept.
- **Q7.** Negative weights and `nlam < 1` raise `ValueError`, where glmnet accepts them.
- **Integration change.** `thresh = 0` is accepted: the solver then runs until the pass budget is spent and reports non-convergence. Stage 2 had required `thresh > 0`. This is an input check only. It was changed by the integrator, who had read the earlier driver and wrote no other code in the module.
