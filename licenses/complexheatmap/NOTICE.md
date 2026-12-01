# ComplexHeatmap / circlize-derived heatmap rules

`sctidy/sc_annotated_heatmap.py` reproduces, in matplotlib, the colour mapping of
circlize 0.4.18 `colorRamp2` (CIE LAB interpolation) and the default clustering /
dendrogram reordering of ComplexHeatmap 2.26.1 as used by Seurat 6.0.0
`PlotAnnotatedHeatmap`. No R runtime is used.

- ComplexHeatmap 2.26.1, Bioconductor 3.22 (git_last_commit `880562b`), author
  Zuguang Gu; https://github.com/jokergoo/ComplexHeatmap. Licence `MIT + file LICENSE`
  (`YEAR: 2020`, `COPYRIGHT HOLDER: Zuguang Gu`): `ComplexHeatmap-DESCRIPTION`,
  `ComplexHeatmap-LICENSE`, full text `ComplexHeatmap-MIT.txt`.
- circlize 0.4.18 (CRAN), author Zuguang Gu; https://github.com/jokergoo/circlize.
  Licence `MIT + file LICENSE` (`YEAR: 2024`, `COPYRIGHT HOLDER: Zuguang Gu`):
  `circlize-DESCRIPTION`, `circlize-LICENSE`, full text `circlize-MIT.txt`.

- colorspace (CRAN): the sRGB/XYZ/CIE-LAB conversion constants and order of
  `colorspace.c` (2.1.3 source; oracle-checked against 2.1.4, whose installed
  `colorspace-DESCRIPTION` and `colorspace-LICENSE` are reproduced here). Licence
  `BSD_3_clause + file LICENSE` (`YEAR: 2005-2018`, `COPYRIGHT HOLDER`/`ORGANIZATION`:
  Ross Ihaka, Paul Murrell, Kurt Hornik, Jason C. Fisher, Reto Stauffer, Claus O.
  Wilke, Claire D. McWhite, Achim Zeileis); full text `colorspace-BSD-3.txt` (R's
  installed BSD_3_clause template completed with those fields).
The `*-MIT.txt` files are R's installed MIT template completed with the upstream
YEAR/COPYRIGHT HOLDER fields. This notice is not a legal opinion.

2026-11-28: the port is re-included in the package; its R oracle passes
unchanged under R 4.6.2 with Seurat 6.0.1, destiny 3.28.0, ComplexHeatmap
2.30.0, circlize 0.4.18 and colorspace 2.1.4.
