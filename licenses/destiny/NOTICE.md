# destiny-derived diffusion map

`sctidy/_destiny_diffmap.py` (used by `sctidy.dimensionality.run_diffusion_map`) is a
native Python port of destiny 3.24.0 `DiffusionMap` as called by Seurat 6.0.0
`RunDiffusionMap` (local sigma, density normalisation, `find_dm_k`, knn.covertree 1.1
distance definitions). No R runtime is used.

- Upstream: destiny 3.24.0, Bioconductor 3.22 (git_last_commit `9280aaa`),
  maintainer Philipp Angerer; https://theislab.github.io/destiny/
- Upstream licence: `License: GPL-3` (installed DESCRIPTION reproduced as
  `UPSTREAM-DESCRIPTION`). The full GNU GPL version 3 text is in `COPYING`.
- The derived module is distributed under GPL version 3 terms. R's `GPL-3` field
  does not by itself grant "or later" permission, so this module is treated as
  GPL-3.0-only inside the GPL-3.0-or-later scTidy distribution.

Source evidence: the installed package at
`<sctidy env>/lib/R/library/destiny` (DESCRIPTION SHA-256
`d4c0708c7c5b1c44c1c85e138df732759f26302213a2295b5234a9dd799c3277` for the copied file).
This notice is not a legal opinion.

2026-11-28: the port is re-included in the package; its R oracle passes
unchanged under R 4.6.2 with Seurat 6.0.1, destiny 3.28.0, ComplexHeatmap
2.30.0, circlize 0.4.18 and colorspace 2.1.4.

Citation (2026-11-30): scTidy Methods text cites (verified via Crossref 2026-11-30):
Angerer P, Haghverdi L, Büttner M, et al. destiny: diffusion maps for
large-scale single-cell data in R. Bioinformatics 32:1241-1243 (2016).
doi:10.1093/bioinformatics/btv715.
