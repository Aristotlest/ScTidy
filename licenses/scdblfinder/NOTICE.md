# scTidy scDblFinder-style derived module notices

The new files `qc/doublets.py`, `qc/_scdblfinder.py`, and their new test
`tests/qc/test_sc_doublets.py` are distributed under **GPL-3.0-or-later**.
Copyright (C) 2026 scTidy contributors. The full GNU GPL version 3 is in
[COPYING](COPYING). This notice does not relicense unrelated scTidy files.
Changes to the existing wrapper only forward to the new optional module.

Algorithm rules and implementation structure were adapted from / informed by:

* ETHZ-INS/scDblFinderPy, GPL v3, revision
  `9f09ca0c4b491b517902130c7d42fb96427f970e`:
  https://github.com/ETHZ-INS/scDblFinderPy/tree/9f09ca0c4b491b517902130c7d42fb96427f970e
  (scDblFinder.py, doublet_generation.py, misc.py, clustering.py,
  thresholding.py, rng.py; upstream authors/contributors ETHZ-INS).
* omicverse/py-scDblFinder, GPL v3, revision
  `5af42f9336302dad6e3de9b0e605e47edfe6ba7b`:
  https://github.com/omicverse/py-scDblFinder/tree/5af42f9336302dad6e3de9b0e605e47edfe6ba7b
  (core, artificial, cxds, preprocessing, knn_features, classifier,
  thresholding; upstream authors/contributors omicverse).
* Pierre-Luc Germain and scDblFinder contributors, R scDblFinder, GPL-3,
  revision `1a0831bd096dad402af8c3b3e4d6e472b88ffab8`:
  https://github.com/plger/scDblFinder/tree/1a0831bd096dad402af8c3b3e4d6e472b88ffab8
  Used as algorithm specification only; no R runtime or executed R scripts.
  That revision is the GitHub development line (DESCRIPTION Version 1.27.12,
  committed 2026-10-18), not a Bioconductor release. The current validation
  target is the installed release scDblFinder 1.28.0 (Bioconductor 3.24,
  RELEASE_3_24 git_last_commit 819c580, 2026-11-23); the earlier port targeted
  scDblFinder 1.20.2 (Bioconductor 3.20, RELEASE_3_20 git_last_commit 474bce8,
  2025-02-06); see below.
  Consult upstream DESCRIPTION and source notices for original author credits.

Reference: Germain P-L, Lun A, Garcia Meixide C, et al. Doublet identification
  in single-cell sequencing data using scDblFinder. F1000Research 10:979 (2022).
  doi:10.12688/f1000research.73600.2 (verified via Crossref 2026-11-30).

These are modified, independently integrated Python implementations, not
upstream releases. In particular CV round selection and squared expected-count
loss correct the inspected omicverse simplifications; CV folds are trained
directly to avoid xgboost.cv's global NumPy seed mutation. Scope and all known
scientific deviations are documented in `docs/SCDBLFINDER.md`.
No warranty; no claim of published R accuracy, numerical or bitwise parity.

Development v2 additionally translates rules from the **installed stable
scDblFinder 1.20.2** R namespace (GPL-3): cxds2, getArtificialDoublets,
createDoublets, selFeatures, .defaultKnnKs, .evaluateKNN, .defTrainFeatures,
and .scDblscore. Pierre-Luc Germain and scDblFinder contributors retain
upstream authorship. Stable introspection, formulas, Python changes and
remaining deviations are recorded in benchmarks/scdblfinder/development-v2.
R is used only for independent reference/evaluation, never detector runtime.

The current release aligns these translated rules with the **installed
scDblFinder 1.28.0** namespace (GPL-3): `.scDblscore` (dbr.sd, decaying
dbr.importance, exclusion cap), `.optimThreshold`, `.xgbtrain` (final-fit
subsample), `.evaluateKNN` (exact index), scDblFinder's own `logNormCounts`
and `createDoublets`. Unchanged stages (`cxds2`, `getArtificialDoublets`,
`getCellPairs`, `.getMetaCells`) were rechecked against 1.28.0. Two R
vector-recycling behaviours (kNN `weighted`, `createDoublets` size
adjustment) are reproduced as R computes them; see `docs/SCDBLFINDER.md`.

Development v3 (not distributed; the simulation module and v3 mechanism tests
are kept under `internal/legacy/` since 2026-11-26) contained GPL-3.0-or-later
derived implementations of stable1.20.2 getCellPairs,
createDoublets, getArtificialDoublets, .getMetaCells and
.filterUnrecognizableDoublets, credited to Pierre-Luc Germain and contributors.
Intentional boundary/index fixes and scientific differences are specified in
benchmarks/scdblfinder/development-v3/MECHANISMS.md. GPL-compatible distribution
obligations for combined derived software require review; per-file notices alone
do not establish that an otherwise incompatible combined distribution is allowed.

The `.defaultProcessing` size rule (`doNorm <- ncol(e) <= 50000`) is
translated from the installed scDblFinder 1.28.0 namespace (GPL-3), as above.
The private threshold search `_brent_fmin` in `qc/_scdblfinder.py` is a Python
translation of `Brent_fmin` and the `do_fmin` value handling in R 4.6.2
`src/library/stats/src/optimize.c` (called by `optimize()` in
`src/library/stats/R/nlm.R`): Copyright (C) 1998--2025 The R Core Team,
Copyright (C) 1995, 1996 Robert Gentleman and Ross Ihaka, Copyright (C)
2003-2004 The R Foundation; GNU GPL version 2 or (at your option) any later
version, used here under GPL-3.0-or-later. The C code derives from the f2c
translation of `fmin.f`, a modified version of the Algol 60 procedure
`localmin` in Richard Brent, *Algorithms for Minimization without
Derivatives* (Prentice-Hall, 1973). R source: https://www.r-project.org/ .
