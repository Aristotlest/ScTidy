# Maintainer decisions on glmnet_irls SPEC open items (2026-11-23)

- D1: There are two gates and both block.
  - (a) The existing project oracle test `tests/test_regulon_elastic_net_glmnet_oracle.py` must still pass unchanged. It checks selected sets, signs and frequencies, and the selected-lambda relative error.
  - (b) The SPEC tight-threshold gate: thresh=1e-16 on both sides, coefficient relative error <=1e-5. The default-thresh coefficient difference is a reported metric with the SPEC 3E/4E rule.
  - If (a)'s coefficient tolerance (4.5e-3) fails while (b) passes, report it to the maintainer. Do not loosen tests.
- D2: The caller `fit_glmnet_binomial` is kept and already passes an ABSOLUTE threshold (`thresh * nulldev`). So the `irls_wls_binomial` `thresh` argument is absolute, and the inner function must not multiply it again.
- D3: Accepted. Clip probabilities to [pmin, 1-pmin] and eta to ±exmx. Document it.
- D4: Accepted (active set + full confirmation sweep; intercept included in the convergence measure).
- D5: `max_cd` is the per-call total across IRLS iterations. The caller sets `max_cd = max(1, max_passes // nlam)` per lambda. Accepted.
- D6: Accepted (zero-denominator column gives coefficient 0).

## D7 (maintainer, 2026-11-23, after stage-2 report)
The black-box evidence supports a caller tolerance of 0.5 * thresh * nulldev: CD pass counts are identical to glmnet in S1, S4 and S6, and the 3E/4E rule passes in every scenario.
At integration, the integrator runs the existing ScTidy oracle test (gate a) twice:
1. the caller unchanged (thresh * nulldev);
2. the caller changed to 0.5 * thresh * nulldev.

Adopt 0.5 if gate (a) passes with it. If both pass, still adopt 0.5, because it matches glmnet's pass counts. If neither passes, report both. Inner-solver semantics stay absolute (D2).
