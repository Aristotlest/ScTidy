# glmGamPoi 1.22.0-derived numerics

`sctidy/_glmgampoi_122.py` (used by `sctidy.trajectory_differential_expression`) is a
native Python port of the glmGamPoi 1.22.0 code path `glm_gp(data, design = <matrix>,
size_factors = FALSE, on_disk = FALSE)` followed by `test_de(fit, contrast = <coef>)`.
No R runtime is used.

- Upstream: glmGamPoi 1.22.0, Bioconductor 3.22 (git_last_commit `908cde9`),
  author/maintainer Constantin Ahlmann-Eltze; https://github.com/const-ae/glmGamPoi
- Upstream licence: `License: GPL-3` (installed DESCRIPTION reproduced as
  `UPSTREAM-DESCRIPTION`). The full GNU GPL version 3 text is in `COPYING`.
- The derived module is distributed under GPL version 3 terms (treated as
  GPL-3.0-only, see destiny/NOTICE.md for the same reasoning).

The older glmGamPoi 1.18-pinned SCT modules (`_sct_glmgampoi_*.py`) are not covered
by this notice; see `licenses/glmgampoi/NOTICE.md`. This notice is not a legal opinion.

2026-11-28: the port is re-included in the package and its R oracle passes
unchanged against glmGamPoi 1.26.0 (R 4.6.2, Seurat 6.0.1). The Cox-Reid
log-likelihood defect described above is still present in 1.26.0. glmGamPoi
1.26.0 is distributed under MIT; this code was written from the 1.22.0 (GPL-3)
source, so the GPL-3 notice above is retained.
