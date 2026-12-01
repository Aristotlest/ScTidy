# Maintainer decisions on kernelpls SPEC (2026-11-23)
- Sign rule: q=1 has no sign freedom and must match pls exactly. q>1 uses the SPEC's deterministic rule (largest |S'w| element positive). Existing R oracle tests that compare q>1 component-wise must be adapted to compare up to a per-component sign. Invariants (fitted, residuals, x_var, R2, RMSEP) are compared without sign freedom.
- Tolerances: per SPEC (invariants <=1e-10; per-component tiers). Degenerate components are excluded.
- The ncomp range check raises ValueError, as in SPEC.
