# Seurat 6.0.0-derived sample-level (scSLIDE) and TrajDETest ports

Modules: `sctidy/sc_sample_density.py`, `sctidy/_scslide_core.py`,
`sctidy/trajectory_differential_expression.py` and the Seurat part of
`sctidy/sc_annotated_heatmap.py` (`PlotAnnotatedHeatmap`). They are native Python
ports of Seurat 6.0.0 functions (`NormalizeChiSquared`, `SketchData`,
`SketchDataByGroup`, `QuickCorTest`, `RunPLS`, `ProjectCellEmbeddings`, `FindsmNN`,
`FindmmNN`, `GenerateSampleObject`, `PrepareSampleObject`, `TrajDETest`,
`PlotAnnotatedHeatmap`); see docs/SEURAT6_SAMPLE_LEVEL.md. No R runtime is used.

- Upstream: Seurat 6.0.0 (CRAN), maintainer Rahul Satija;
  https://github.com/satijalab/seurat
- Upstream licence: `MIT + file LICENSE` with `YEAR: 2021`,
  `COPYRIGHT HOLDER: Seurat authors` (`UPSTREAM-DESCRIPTION`, `UPSTREAM-LICENSE`).
  `MIT.txt` is the complete MIT permission notice built from R's installed MIT
  template with those fields. The MIT notice must be retained with the ports.

`RunPLS` (`run_pls`) uses the clean-room kernel PLS solver `sctidy/_kernel_pls.py`,
which is not derived from pls (GPL-2); see "Clean-room reimplementations" in the
top-level NOTICE.md and docs/cleanroom/kernelpls/.
2026-11-29: `sctidy/sc_markers.py` gained ports of Seurat 6.0.1 `DiffTTest`, `LRDETest`
and `FindConservedMarkers` (the metap 1.14 `minimump` formula is reimplemented, metap is
not used), and `sctidy/spatial_niche.py` ports Seurat 6.0.1 `BuildNicheAssay` and
`FastSparseRowScale`; see docs/MARKERS.md and docs/SPATIAL_NICHE.md. Its k-means step
uses `sctidy/_r_kmeans.py`, a translation of R 4.6.2 stats (GPL-2 | GPL-3), recorded
in `licenses/r-stats-port/NOTICE.md`.
2026-11-29: `sctidy/sc_seurat_integration.py` ports Seurat 6.0.1 `IntegrateLayers`
with `CCAIntegration` / `RPCAIntegration` (`FindIntegrationAnchors`, `RunCCA`,
`ReciprocalProject`, `FindAnchorPairs`, `ScoreAnchors`, `FilterAnchors`,
`IntegrateEmbeddings`, `PairwiseIntegrateReference`, `MapQueryData`,
`RunIntegration`, `FindWeights`, `FindWeightsC`, `IntegrateDataC`) for LogNormalize
data in exact mode; see docs/SEURAT_INTEGRATION.md. The sample-tree clustering
uses `sctidy/_r_hclust.py` (R stats `hclust`), already listed in the top-level
NOTICE.md.
Seurat 5.x-derived modules are covered by `licenses/seurat/NOTICE.md`.
This notice is not a legal opinion.

2026-11-28: the port is re-included in the package; its R oracle passes
unchanged under R 4.6.2 with Seurat 6.0.1, destiny 3.28.0, ComplexHeatmap
2.30.0, circlize 0.4.18 and colorspace 2.1.4.

Citation (2026-11-30): the upstream Seurat DESCRIPTION files
(`UPSTREAM-DESCRIPTION`, `../seurat/INSTALLED-DESCRIPTION`; both retained
unmodified) cite the 2020 bioRxiv preprint doi:10.1101/2020.10.12.335331.
ScTidy Methods text cites its journal version instead (verified via Crossref
2026-11-30): Hao Y, Hao S, Andersen-Nissen E, et al. Integrated analysis of
multimodal single-cell data. Cell 184:3573-3587.e29 (2021).
doi:10.1016/j.cell.2021.04.048.

Citation (2026-11-30, continued): the other three Seurat references cited by the
upstream DESCRIPTION files are given in ScTidy Methods text in full (verified via
Crossref 2026-11-30): Satija R, Farrell JA, Gennert D, et al. Spatial
reconstruction of single-cell gene expression data. Nat Biotechnol 33:495-502
(2015). doi:10.1038/nbt.3192. Macosko EZ, Basu A, Satija R, et al. Highly
parallel genome-wide expression profiling of individual cells using nanoliter
droplets. Cell 161:1202-1214 (2015). doi:10.1016/j.cell.2015.05.002. Stuart T,
Butler A, Hoffman P, et al. Comprehensive integration of single-cell data. Cell
177:1888-1902.e21 (2019). doi:10.1016/j.cell.2019.05.031.
