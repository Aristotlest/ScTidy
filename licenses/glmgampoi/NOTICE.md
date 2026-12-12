# glmGamPoi 1.18.0 reference for the SCT Gamma-Poisson modules

`sctidy/_sct_glmgampoi_design.py`, `_kernels/sct_glmgampoi_model.py`,
`_kernels/sct_glmgampoi_pipeline.py` and `_kernels/sct_glmgampoi_shrinkage.py` reproduce the behaviour of glmGamPoi 1.18.0
(Bioconductor 3.20) for the SCTransform glmGamPoi routes of `spatial/sct.py`. Their
module docstrings state the exact upstream functions and source lines used as the
scientific reference and which parts are independent implementations. No R
runtime is used.

- Upstream: glmGamPoi 1.18.0, Bioconductor 3.20 (git_last_commit `cadcedb`),
  author/maintainer Constantin Ahlmann-Eltze; https://github.com/const-ae/glmGamPoi
- Upstream licence: `License: GPL-3` (installed DESCRIPTION of the legacy validation
  environment, R 4.4.3 / Bioconductor 3.20, reproduced as `UPSTREAM-DESCRIPTION`).
  The full GNU GPL version 3 text is in `COPYING`.
- Licence review (2026-11-30): the ports derive from the GPL-3 1.18.0 source and are
  conveyed under GPL-3.0-only, like the other GPL-3 ports in the top-level NOTICE.md;
  this directory retains the upstream licence text and DESCRIPTION.

The glmGamPoi 1.22.0 port used by the Seurat 6 `TrajDETest` port
(`sctidy/_glmgampoi_122.py`) was parked in `internal/seurat6/` in version
unification U1 (2026-11-26) and shipped again on 2026-11-28 with the Seurat 6.0.1
ports; its notice is in `glmgampoi-1.22/`. The parked copy was deleted on
2026-11-28. This notice is not a legal opinion.

Validation reference (2026-11-27): the modules are validated against glmGamPoi
1.26.0 (Bioconductor 3.24, R 4.6.2 reference environment). The ports were written
from the 1.18.0 source, and the source line references in the module docstrings
point to 1.18.0. The installed 1.26.0 DESCRIPTION declares
`License: MIT + file LICENSE` (LICENSE: "YEAR: 2026, COPYRIGHT HOLDER: Constantin
Ahlmann-Eltze"), whereas 1.18.0 declared `GPL-3`. `UPSTREAM-DESCRIPTION` and
`COPYING` still reproduce the 1.18.0 source the ports derive from. The later MIT
licence does not narrow the terms of the GPL-3 1.18.0-derived code.

## glmGamPoi 1.26.0 exact port (batch 10c, 2026-11-29)

`sctidy/_glmgampoi_overdisp.py` is a literal port of glmGamPoi 1.26.0 (Bioconductor
3.24; tarball `glmGamPoi_1.26.0.tar.gz`, md5 `81b43e7b4db04a538ff5b1d1785eb9ee`,
read-only copy from bioconductor.org): R code `conventional_overdispersion_mle`,
`overdispersion_mle` (intercept design), `estimate_dispersions_by_moment`,
`estimate_betas_roughly_group_wise`, `loc_median_fit` and the `glm_gp_impl` sequence
for `glm_gp(~ 1, offset, size_factors = FALSE)`; C++ `make_table_if_small`,
`conventional_loglikelihood_fast`, `conventional_score_function_fast`,
`conventional_deriv_score_function_fast` (`src/overdispersion.cpp`) and
`fitBeta_one_group` (`src/beta_estimation.cpp`). It uses the R `nlminb` port
`sctidy/_r_nlminb.py` (notice in `licenses/r-stats-port/`). The former Decimal solver
`_sct_glmgampoi_solver.py` was deleted in this batch.

Licences: glmGamPoi 1.26.0 DESCRIPTION `License: MIT + file LICENSE` (LICENSE: "YEAR:
2026, COPYRIGHT HOLDER: Constantin Ahlmann-Eltze"). `src/overdispersion.cpp` contains
functions taken from DESeq2 (`DESeq2.cpp`, "Author: Michael I. Love, Constantin
Ahlmann-Eltze ... License: LGPL (>= 3)"); the three likelihood functions ported here
are of that origin. MIT and LGPL (>= 3) code may be combined into GPL-3 scTidy. This
notice is not a legal opinion.
