# Native Python DDRTree

## Scope

`trajectory/ddrtree.py::ddrtree` implements the DDRTree joint optimization,
not a frozen PCA embedding followed by a minimum spanning tree. Runtime uses
NumPy, SciPy and scikit-learn (initial KMeans only); no R or C++ build is needed.

This is an independent Python formulation of the mathematical updates checked
against the CRAN DDRTree 0.1.5 R entry and C++ optimization source (the version in
the legacy R environment). It is not a vendored copy of those files. Upstream
declares Artistic License 2.0; the 0.1.5 authors are Xiaojie Qiu, Cole Trapnell,
Qi Mao and Li Wang (CRAN 0.1.6 adds Brent Ewing as maintainer). Reference:
Mao et al., “Dimensionality Reduction Via Graph Structure Learning”, KDD 2015.
A bounded, same-initialization R DDRTree 0.1.5 comparison has now been executed
(single update, tight-tolerance budget, and normal-tolerance full fit). This is
reference evidence, not general R numerical or Monocle2 business equivalence;
Python acceptance remains independent of an R installation.

## Objective and updates

For input X (D features x N observations), orthonormal W (D x d), cell coordinates
Z (d x N), principal points Y (d x K), row-stochastic assignments R (N x K), and
unweighted tree Laplacian L, minimize

    ||X - W Z||_F^2 + lambda * tr(Y L Y.T)
    + gamma * (sum_ik R_ik ||z_i-y_k||^2 + sigma * sum_ik R_ik log R_ik)
    subject to W.T W = I, R >= 0, R 1 = 1, and a spanning tree on Y.

Each round rebuilds the MST on Y, updates R via a stable softmax of squared
distances, and jointly solves the W/Z/Y block. Writing

    A = diag(R.T 1) + (lambda/gamma) L
    T = solve(((1+gamma)/gamma) A - R.T R, R.T).T
    C = (X + (X T) R.T) / (1+gamma)

W is the leading d-dimensional eigenspace of sym(C X.T), Z = W.T C, and
Y = solve(A, (Z R).T).T. No explicit matrix inverse or N x N Q is formed.
KMeans only initializes Y when K < N; it is not the trajectory algorithm.

Convergence uses the full Frobenius reconstruction objective plus tree and
entropy terms, evaluated consistently after each completed joint update and
fresh tree/assignment calculation. The upstream C++ convergence helper uses a
different reconstruction diagnostic; that helper is deliberately not reproduced.
Final tree edges and assignments are rebuilt from final Y/Z, rather than returning
a stale previous-iteration tree. Equal-distance MST ties can differ from Boost.
Negative total objective values are valid because the entropy term is negative.

Upstream R initializes W from uncentered X X.T using its `pca_projection_R`
(eigen/irlba), then Z=W.T X. For explicit K it starts R `kmeans` from evenly
spaced observation rows; Python instead uses exact symmetric `eigh` and seeded
sklearn k-means++ with 10 starts. For K=N both start Y=Z. `initial_centers`
allows controlled Y initialization; repeated-eigenspace rotations/signs and MST
ties can still differ. The R low-level reference receives identical W0/Z0/Y0.
Upstream C++ evaluates its diagnostic **before** an update, stops before the next
update, divides by abs(previous), and returns the previous tree. Its helper
uses `get_major_eigenvalue` and then squares its output, not the full Frobenius
reconstruction loss. Python deliberately retains the full objective, checks
`abs(delta)/max(1,abs(previous)) < tol` after a completed update, and rebuilds
the final tree. Thus iteration/history counts and stopping can legitimately differ.

End-to-end R evidence (2026-11-22, `tests/trajectory/test_monocle_trajectory_r_oracle.py`):
on a 90-cell / 160-gene branched synthetic fixture, R `run_monocle_trajectory(
trajectory_method = "monocle2")` (monocle 2.34.0, DDRTree 0.1.5, K = N) stops after
3 updates, while the Python default converges after more. With
`fit_monocle2_trajectory(..., max_iter=3)` Python reproduces R's Z and Y to
rtol 1e-10 (observed ~5e-14) up to a per-axis sign (here Component 2 is
mirrored; the sign is the PCA eigenvector convention, which R does not fix),
and the downstream Pseudotime, State, root cell and branch points exactly.
Default runs therefore differ end to end; this stopping-rule difference is
retained rather than emulating the before-update diagnostic.

## API

Pass a preprocessed real feature x observation matrix to `ddrtree`, with
`dimensions`, `n_centers`, `max_iter`, `sigma`, `lambda_value`, `gamma`, `tol`, and
`random_seed` explicitly adjustable in the call. `initial_centers` can supply
controlled d x K initialization. No implicit normalization, centering or
feature selection is applied. Sparse input is accepted but currently densified.

Returns a named dict containing W, Z, Y, R, edges (zero-based endpoint IDs), stree
(K x K CSR **squared** edge lengths), binary adjacency, objective_vals,
converged, n_iter, parameters and diagnostics. Binary adjacency is authoritative
for connectivity when repeated points produce zero-length edges. n_iter counts
completed updates; objective_vals includes the initial value. Hitting max_iter
returns converged=False, not a false success. Singular updates or material
objective increases fail explicitly without hidden regularization/fallback.

`n_centers=None` follows DDRTree's default K=N. R consumes O(N K), and dense graph
and solve storage is O(K^2); covariance storage is O(D^2). This first implementation
is not a large-data scalability claim. Use an explicit representative-point
count and suitably selected/preprocessed genes for practical runs.

`max_memory_bytes` is the single memory-budget control (positive integer bytes,
**default 1 GiB**, explicitly overridable). Before sparse `toarray()` or dense float
copying, the estimate is checked using shape and K:

    8 * (8*D*N + 6*D*D + 12*K*K + 10*N*K + 4*D*K
         + 8*d*(D+N+K)) + 1 MiB

The simultaneous-buffer allowance includes input/copies/reconstruction/C,
eigensolver covariance/workspace, tree/Laplacian/solve factors, assignment,
softmax and solve temporaries, and initialization. This is deliberately
conservative, not a hard process RSS cap: allocator/BLAS/sklearn overhead, Python
objects and already-held caller memory vary. Array-like conversion to discover
shape may itself allocate; ndarray and sparse shapes are checked before copies.
The estimated bytes are returned in diagnostics. Over-budget fits raise
`ValueError` before densification; reduce D/K or explicitly raise the budget.

Distances use SciPy `cdist(..., metric='sqeuclidean')`, accumulating coordinate
differences rather than subtracting large squared norms. Input is **not**
implicitly centered, so the reconstruction objective retains its stated semantics.
Distances beyond representable float64 squared range fail with a rescaling
message; this does not promise reliable arbitrary-offset eigenspaces.
KMeans uses 10 seeded k-means++ starts (sklearn defaults: Lloyd, 300 iterations);
collapsed-center warnings or reaching its iteration cap are rejected. SPD solves
use Cholesky plus reciprocal-condition estimation; `rcond < 1e-12`, non-finite
systems, or gamma > 1e12 fail explicitly, without diagonal jitter, fallback or
pretending convergence. Extreme positive parameters may therefore be rejected.

The core produces no pseudotime, State, branch labels, root inference or p-values.
The earlier `trajectory/monocle2_trajectory.py` prototype has NOT been silently relabeled or
wired to this backend; its old projection/State semantics require separate work.
Thus completion of this primitive does not establish Monocle2 business equivalence.

## Validation

`tests/trajectory/test_ddrtree.py` checks the full objective independently, compares the
optimized solve against a separately constructed dense Schur system, tests
orthogonality, soft-assignment normalization, input immutability, sparse/dense
agreement, seed reproducibility, explicit centers, duplicates/zero-weight tree
edges, invalid inputs and max-iteration status. Synthetic linear and bifurcating
fixtures check topology (two versus three leaves, zero versus one branch point)
and linear ordering. `tests/trajectory/test_ddrtree_reference.py` additionally checks direct
(N+K)-block equations with independently constructed incidence Laplacian,
large-offset distances/assignments, pre-densification budgets and overrides,
pathological gamma and KMeans failure diagnostics. Four-arm synthetic fixtures
include unequal branch sizes and two noise levels, with three fixed seeds each:
connectivity, objective descent, arm coverage and bounded leaf counts are tested,
not a guarantee that all random seeds yield identical topology.

Executed R comparison scripts and logs are kept with the local validation
artefacts (not distributed): R 4.4.3, installed DDRTree 0.1.5,
no dependency installation. A five-feature/60-observation/12-center bifurcation
uses identical exported W0/Z0/Y0 via `DDRTree_reduce_dim`. Pairwise Z/Y distances,
W projectors, final fresh-tree leaf/branch counts and length are compared, not
coordinate signs or arbitrary node labels. The pinned source is the same 0.1.5
release that the R comparison runs. Python-only tests remain the validation path;
no real scientific data or ordering layer is used.

Pinned reference: CRAN `DDRTree_0.1.5.tar.gz`
(SHA256 d351ec029461b43c0dcc7c30d9f378753b31ba16c6dbf667869df279b874459b):

- R/DDRTree.R SHA256: 617d83bba7699c32eb47c27619aa03afe7252f1f60e5ee48e250b954f944dc51
- src/DDRTree.cpp SHA256: 99df16eb564fa7634727c6941ef6c31a4a7dcd8e568e3ad8bddb01b2136166e5
- DESCRIPTION SHA256: 360306d47520e2f3115f0650cb0bc99d31523c1bfcbd48c0335138bfede1b4ca

Historical note: the port was first checked against a DDRTree 0.1.6 snapshot from
https://github.com/cran/DDRTree (DESCRIPTION SHA256
7a49eb52838b17f1696b444b9c364cc592a2aa1118469e7b44171cd747ddbb47). A 2026-11-26
comparison of the CRAN 0.1.5 and 0.1.6 tarballs (0.1.6 SHA256
c7284c89fb7bdd0b584965f00d1889d52a75d9d19405be680c92dce5b3c3df25) found every file
under `R/` and `src/` byte-identical, including the two files above; only
DESCRIPTION (version, date, authors/maintainer, SystemRequirements), MD5, the
NEWS file name and one URL scheme in `man/DDRTree.Rd` differ. Source snapshots
were stored outside the package.

Citation (2026-11-30): scTidy Methods text cites (verified via Crossref 2026-11-30):
Mao Q, Wang L, Goodison S, et al. Dimensionality reduction via graph structure
learning. Proceedings of the 21st ACM SIGKDD International Conference on
Knowledge Discovery and Data Mining, 765-774 (2015). doi:10.1145/2783258.2783309.
