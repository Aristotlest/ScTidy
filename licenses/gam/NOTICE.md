# Gaussian cs + REML provenance and license boundary

`_r/gam_cs.py` implements the natural cardinal cubic-spline curvature construction and cubic-shrinkage penalty described by mgcv's cr/cs smooth constructors. The curvature operation order follows `getFS` in mgcv; the numerical adapter was developed through source inspection and reference comparison. Conservatively this adapter is distributed under GPL-3.0-only, compatible with mgcv's GPL-2.0-or-later terms. Full GPLv3 text is in COPYING. This notice does not relicense unrelated scTidy files.

Reference source: mgcv 1.9-4, CRAN source tarball https://cran.r-project.org/src/contrib/Archive/mgcv/mgcv_1.9-4.tar.gz (SHA-256 a98159698afb269e06a46cac1f945bf2b3427a2dd587c6f2efd67ede90089372), the version used by the frozen GAM references until 2026-11-30, when they were refit with R 4.6.2/mgcv 1.9-5. The port was first inspected at GitHub commit cran/mgcv b04bb43dd857c56e44b0473fae3937e7e7544f25 (mgcv 1.9-5); the followed functions are identical in 1.9-4 and 1.9-5: src/mgcv.c getFS and crspl; R/smooth.r cr/cs constructors, place.knots and Predict.matrix.cr.smooth; R/gam.fit3.r totalPenaltySpace and newton; R/mgcv.r estimate.gam.
Relevant files: R/smooth.r (cr/cs constructors) and src/mgcv.c (getFS/crspl). Upstream mgcv copyright and attribution remain with Simon N. Wood and contributors. No C oracle/shared library or R runtime is shipped with this adapter.

mssm 1.2.5 was used only by the historical fixed-penalty diagnostic, not by the GAM production fitter; it is not a scTidy dependency and is not vendored. It is authored by Joshua Krause and distributed under GPLv3; its original package license remains applicable. SciPy/NumPy/pandas remain external dependencies with their own terms.

The existing mixed-license scTidy distribution has not been declared uniformly permissive. Any combined redistribution must satisfy the applicable GPL terms and retain these notices; packaging/release legal review remains separate from source-runtime acceptance. A local smoke-test wheel was built and its GAM modules/notices inspected; no wheel was published or installed. This is not a release-wide licensing clearance.

Numerical scope: Gaussian identity, unweighted one-dimensional cubic-shrinkage spline, k=3..30, intercept and REML. The common solver for all validated dimensions follows the numerical penalty-space split inspected in mgcv's R/gam.fit3.r, functions totalPenaltySpace and estimate.gam, verified against R 4.5.3/mgcv 1.9-4 on synthetic regular, repeated and uneven fixtures (the frozen test references are R 4.6.2/mgcv 1.9-5 refits of the same inputs and settings, 2026-11-30; earlier R 4.4.3/mgcv 1.9-4). It uses QR, SVD and scalar profile optimization in Python, with no external R/BLAS environment borrowed at runtime. Solver/basis roundoff may vary with BLAS/LAPACK. This is not parity for other families, weights or multi-smooth models. k>30, other numerical stacks and untested model families remain unsupported by this acceptance.


The 2026-11-11 arithmetic closure translates the bounded DDOT, lower DSYMV,
DAXPY and lower DSYR2 operation graphs of OpenBLAS v0.3.33/current installed
SkylakeX binary into Python. R one-based type7 index rounding is preserved.
No per-dimension eigenvector exchange or penalty change is used. Installed
SciPy LAPACK handles reflectors, tridiagonal eigensolution and backtransform.
OpenBLAS/LAPACK BSD notices and the DSYR2 University of Texas notice are
retained in OPENBLAS-LAPACK-contract.txt, OPENBLAS-DSYMV.txt and
OPENBLAS-DSYR2.txt, and embedded in _r/gam_cs.py for packaged redistribution.
The bounded validation against original mgcv full fits and the remaining
limitations are summarised in docs/VALIDATION.md.

2026-11-12 arithmetic increment: `_r/gam_cs.py` now includes bounded long DDOT
(n<=160), DGEMV, DLATRD, DSYR2K and blocked DSYTRD (n<=99, NB=28/32,
NX=32), derived from retained OpenBLAS v0.3.33 source and the original R
library's SkylakeX binary. Public fitting remains k=3..30 because the high-k
REML matrix has unresolved failures; arithmetic closure is not fit acceptance.
Negative integer k follows mgcv's default sentinel 10; nonnegative k<3 warns
and becomes 3. The newly translated routines retain the OpenBLAS BSD and
University of Texas notices embedded in the module and in OPENBLAS-DSYR2.txt;
LAPACK provenance remains in OPENBLAS-LAPACK-contract.txt. Exact source,
disassembly, Rscript-only reference generators and failures are retained in
`docs/validation/gam/run-20261112-k-closure/` and the prior source directory.

The Poisson and joint-smooth research fitters are no longer shipped; they and
their provenance records are kept under `internal/research-gam/` (version
unification U1, 2026-11-26).
