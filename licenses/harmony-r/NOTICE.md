# R harmony 2.1.0 port

Module: `sctidy/_harmony_r.py` (used by `sc_integration.run_harmony(backend='harmony_r')`).
It is a native Python port of the R harmony 2.1.0 package: the R entry point
`RunHarmony` / `HarmonyMatrix` argument handling and the C++ core
(`harmony.cpp`: `init_cluster_cpp`, `cluster_cpp`, `update_R`, `moe_correct_ridge_cpp`,
`compute_objective`, `check_convergence`; `utils.cpp`; `harmony_options`), together
with the parts of RcppArmadillo 15.8.0.1 / Armadillo it depends on (`arma::kmeans`
with `keep_existing` seeding, `randu`/`randi`/`shuffle` through RcppArmadillo's
R-RNG bridge). No R runtime is used.

- Upstream: harmony 2.1.0 (CRAN); https://github.com/immunogenomics/harmony
- Upstream licence: GPL-3 (`UPSTREAM-DESCRIPTION`). The port is distributed under
  GPL-3; the GPL-3 text is in the top-level `LICENSE`.
- Armadillo is Apache-2.0; RcppArmadillo is GPL (>= 2). Only algorithmic behaviour
  (iteration order, tie rules, RNG consumption) was reproduced.
- Validation oracle: R 4.6.2, harmony 2.1.0, RcppArmadillo 15.8.0.1,
  OpenBLAS 0.3.34 single-threaded (`benchmarks/harmony_r/exporter.R`).

Citation (2026-11-30): scTidy Methods text cites Harmony, for both
`run_harmony` backends (vendored harmonypy and this port), as (verified via
Crossref 2026-11-30): Korsunsky I, Millard N, Fan J, et al. Fast, sensitive and
accurate integration of single-cell data with Harmony. Nat Methods
16:1289-1296 (2019). doi:10.1038/s41592-019-0619-0.
