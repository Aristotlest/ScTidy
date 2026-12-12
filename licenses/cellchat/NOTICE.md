# CellChat-derived communication core

scTidy's `communication/cellchat.py` adapts equations and algorithms from CellChat by
Suoqin Jin (Author and Maintainer in the pinned upstream DESCRIPTION),
https://github.com/jinworks/CellChat, commit
`623f48f7bb0ddf3b317055d1581150fcc5fad4e3` (CellChat 2.2.0, the version installed in
the legacy R 4.4.3 / Bioconductor 3.20 validation baseline).
Upstream declares **GPL-3**; the complete upstream LICENSE is reproduced
byte-for-byte in `GPL-3.txt`. This notice does not change the root project license.

Pinned source: https://github.com/jinworks/CellChat/blob/623f48f7bb0ddf3b317055d1581150fcc5fad4e3/R/modeling.R
The exact upstream file is supplied as `db-selection-modeling.R` (shared with the
native selection port, see `DB-SELECTION-NOTICE.md`); URLs and SHA-256 checksums
are recorded in `SOURCE-HASHES.json`. Preserve the license, source and attribution
when redistributing this adaptation, subject to GPL-3 obligations.

History: the core was first pinned to commit
`75253cd0c9e68410e6e721a6d3a0419a1d7e358f`; that exact `R/modeling.R` is kept as
`modeling.R`. Between the two commits the adapted functions differ only in
`triMean` (`collapse::fquantile` at 75253cd, `stats::quantile` at 623f48f) and in
the `computeCommunProb` bootstrap loop (`my.sapply` replaced by `sapply`, an
execution-only change); the port follows 623f48f.

Validation reference: the R 4.6.2 / Bioconductor 3.24 reference environment
installs CellChat 2.2.0.9001 from the 75253cd tarball; `tests/communication/test_sc_cellchat_r_oracle.py`
runs against it (both triMean variants are quantile type 7 and agree to rounding).

Adapted functions: `computeCommunProb`, `computeCommunProbPathway`, `aggregateNet`,
`computeExpr_LR`, `computeExpr_complex`, `.computeExprGroup_complex`,
`.computeExprGroup_coreceptor`, `computeExprGroup_agonist`,
`computeExprGroup_antagonist`, `geometricMean`, and `triMean`.
Adaptations cover global-max scaling, group aggregation, complex geometric means,
Hill mass action, co-receptor and agonist/antagonist factors, cell-label permutation
comparisons, and thresholded pathway/network aggregation. This is a native Python
subset, not an unmodified R port: resource fields are flattened genes, RNG is
NumPy-based, and full zero grids are retained. See `docs/CELLCHAT.md` for boundaries.

No CellChat database or other curated ligand–receptor resource is bundled.
The bundled R file is source-availability material, not runtime R execution.
