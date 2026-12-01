# RCTD source and resource attribution

`spatial_deconvolution.py`, `_vendor/rctd/__init__.py` and
`_vendor/rctd/modes.py` are derived from
Dylan Cable and spacexr contributors' RCTD implementation, spacexr 2.2.1,
https://github.com/dmcable/spacexr at revision
`9f5dc33c8060f946c6072a138b70e189636e1435` (installed R package RemoteSha and
fixed GitHub source). Their redistribution/adaptation and the reduced likelihood
resource are under GNU GPL v3, included as COPYING. This does not relicense
unrelated project modules; distribution of a combined work requires GPL review.

Specific source: R/IRWLS.R (damped Newton/PSD/QP), R/prob_model.R (heavy-tailed
Poisson log-effect probabilities, natural spline),
R/platform_effect_normalization.R (bulk platform factors, sigma search),
R/spacexr.R (filter/default pipeline), R/RCTD_helper.R and R/runRCTD.R
(full-mode output; doublet candidate search, likelihood classification and
normalized pair fits; greedy multi selection and replacement confidence), and
installed get_cell_type_info/get_de_genes/prepareBulkData. Restricted modes use
identity classes by default and create.RCTD default thresholds 5/20, not helper
 defaults. Doublet optionally accepts an explicit complete type-to-class mapping;
 check_pairs_type class presence, alternative singlet scores and process_bead_doublet
 ordering/flags are ported without get_class_df(use_classes=TRUE)'s mouse-brain
 hardcoded grouping. Installed namespace functions were read using get() and
 deparse(); the synthetic oracle calls the installed check_pairs_type directly.
NumPy/SciPy supply numerical kernels; each Newton QP is solved by an independent
primal active-set method with Cholesky solves and a KKT check (no SciPy optimizer,
no copied quadprog code); its unique minimiser equals quadprog::solve.QP's up to rounding.
The R RNG replay of the sigma selection uses ScTidy's own port of R's
Mersenne-Twister/R_unif_index/do_sample (sctidy/_r_random.py), not copied R source.
Source file and resource SHA256 hashes are in SOURCE-HASHES.json.

The installed package carries GPL v3 in DESCRIPTION and matching upstream LICENSE;
no separate Qmat-specific license was found in the official file tree. The
precomputed files are shipped inside the official GPL package, not downloaded
scientific reference datasets. No vignette or real research counts are vendored.
The resource's derivation under that package license is recorded, not a legal
opinion or claim of a distinct dataset license.

Resource `_vendor/rctd/likelihood.npz` is an offline conversion of the installed
package's five extdata/Qmat/Q_mat_*.rds lists and X_vals.rds. For all 126 sigma
entries it retains rows for count 0..102 (103 rows), 439 grid points, float64.
Counts 0..100 use this resource directly; 101..1000 use the source-based extension
below, with 101/102 table rows retained as oracles; no runtime R conversion.
The export script and installed-file hashes are in the external validation folder.
The original installed K=1000 tables are not replaced by a false K=100 truncation.

Python candidate surveyed: https://github.com/p-gueguen/rctd-py at
`798bccb5160ccaea6df5382b88515217cdeeab47`, GPL-3.0-or-later in pyproject,
by Paul Gueguen. Its likelihood NumPy table/spline construction was inspected;
its end-to-end solver is PyTorch and torch is absent in the authorized environment.
No Python candidate source is copied into production and no torch dependency is
installed. Its framework/CLI/automatic resource download is not vendored.
A GitHub Python repository search found no other dedicated RCTD
implementation in the returned results; this is not an exhaustive literature claim.

Changes: independent AnnData API and strict explicit sources/library/coordinates;
SciPy natural cubic spline; exact active-set Newton QPs with R's L1 stopping rule
(batch 20, replacing SciPy SLSQP); R set.seed replay of the sigma-selection draws;
bounded official table subset;
bounded 101..1000-count quadrature extension; no runtime bridge, side effects or doublet stubs.

Priority6c adds `_vendor/rctd/extension.py`, an adaptation of the same pinned
`R/prob_model.R` lines 61..120 (`ht_pdf_norm`, `get_Q`, `calc_Q_par`). It evaluates
exactly the official finite quadrature at N_Y=5000, gamma=0.004, then takes log
probabilities and the natural spline on unchanged X_vals. Sigma integer keys are
converted to sigma/100 for the density (0.10..2.00, the original 126 keys).
Log-sum-exp avoids underflow without replacing the probability distribution.
Analytic first/second derivatives are spline derivatives, as in `calc_Q_all`.
Counts <=100 keep their original table evaluation. The extra two shipped rows
101/102 are validation oracles, not saturated replacements for larger counts.
There is no resource download, full-table vendoring, or alternate NB distribution.
The original installed GPL resources remain unchanged. K1000 support evaluates
observed rows on demand, not a conversion of the ~390 MB installed R resources.
The 1800-row LRU stores two full high-count sigma working sets with bounded
quadrature temporaries; no entry-count cutoff or all-sigma eager generation is
used. Source revision, probability model, sigma keys and lambda grid are unchanged.
No new third-party resource is redistributed and production does not invoke R.
