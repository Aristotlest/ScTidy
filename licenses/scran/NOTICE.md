# scran `scoreMarkers` port

`sctidy/_scran_markers.py` (numba kernels) and `sc_markers.score_markers` port scran's
`scoreMarkers` with default arguments (effect sizes Cohen's d, AUC, log-fold change of
means and of detected proportions with scran's size-scaled pseudo-counts, their
summaries and `computeMinRank`). No R runtime is used.

- Upstream: scran 1.34.0, Bioconductor 3.20 (git_last_commit `a517459`), author and
  maintainer Aaron Lun; https://bioconductor.org/packages/scran. Installed
  DESCRIPTION reproduced as `scran-DESCRIPTION`; `License: GPL-3`.
- Validation reference: scran 1.42.0 / scuttle 1.24.0 in the R 4.6.2 environment
  (`tests/annotation/test_score_markers_oracle.py`, rtol 1e-12; values identical to the 1.34.0
  fixture). scran 1.42.0 also declares `License: GPL-3`.

The GPL version 3 text is the scTidy `LICENSE`. As with the other GPL-3 (version 3 only)
ports listed in the top-level NOTICE.md, these modules are conveyed under GPL-3.0-only.
This notice is not a legal opinion.
