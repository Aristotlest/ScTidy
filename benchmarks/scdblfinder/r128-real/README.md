# scDblFinder 1.28.0 vs scTidy: ranking check on public real-doublet benchmarks

Native R `scDblFinder()` 1.28.0 (R 4.6.2) and scTidy `run_scdblfinder()`
(`scDblFinder-1.28.0-port`) on the 16 datasets of the Xi & Li (2021) doublet
benchmark (Zenodo 4562782; experimentally annotated doublets). Random mode
(`clusters=NULL`), one library per dataset, package defaults on both sides
(expected rate 0.008 x cells/1000, 1352 features, 20 dims, 3 iterations).
Seeds 1-5 per side. Truth labels are used only for AUROC/AP; cells with labels
other than singlet/doublet are kept in the runs and excluded from AUROC/AP.

## Acceptance criteria (identical to r128-comparison; fixed before the runs)

R's own seed-to-seed spread is the reference.

- A1: median Spearman(Py, R) >= min Spearman(R, R) - 0.05
- A2: median Cohen's kappa(Py, R) >= min kappa(R, R) - 0.10
- A3: mean AUROC(Py) >= mean AUROC(R) - 0.02
- A4: no R run warns "A training iteration failed"; every Python run assessed

Run: `run_all.sh WORK_DIR [JOBS]` (extracts the RDS files, runs both sides,
writes comparison.json / comparison.md here).

## Result (2026-11-28)

All 16 datasets pass A1-A4 (160 runs; table in [comparison.md](comparison.md)).
Median Py-R Spearman is at or above the R-R minimum on every dataset, and the
per-dataset mean AUROC difference (Py - R) lies within -0.005..+0.003. The first
attempt exposed a crash in the Python port when a library has fewer cells than
selected features (J293t-dm, 500 cells < 1352 features; truncated-SVD adjoint
path); it was fixed in `sctidy/qc/_scdblfinder.py` (`_assessable`) with a regression
test before the comparison was resumed. These Xi & Li data were used during
scDblFinder development and are not an unseen external validation set.
