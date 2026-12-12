# Seurat anchor-transfer source provenance

`annotation/anchor_transfer.py` is a source-derived Python implementation of the bounded
Seurat 5.4.0 LogNormalize/pcaproject branch and categorical transfer. The
upstream software is copyright (c) 2021 Seurat authors, licensed MIT + file
LICENSE. The installed and public LICENSE both specify YEAR: 2021 and
COPYRIGHT HOLDER: Seurat authors. `MIT.txt` supplies the complete permission
text using R's installed MIT template and these upstream fields.

Inspected installed package:
the installed R package Seurat, packageVersion 5.4.0.
`INSTALLED-DESCRIPTION` records installed metadata. `installed-functions.R`
contains deparsed installed functions without process-specific bytecode
addresses: FindTransferAnchors, ProjectCellEmbeddings methods, RunPCA.default,
ScaleData.default, PrepDR, FastRowScale, scaling wrappers, FindAnchors,
FindAnchors_v3, FindNN, FindAnchorPairs, FilterAnchors, ScoreAnchors,
TransferData, FindWeights. These are the R semantic source used for the port,
not a guessed moving main branch. The public integration.R download timed out
and its partial bytes were NOT used or included as a source artifact.

Public C++ sources fetched from the exact release tag:
- https://raw.githubusercontent.com/satijalab/seurat/v5.4.0/src/integration.cpp
- https://raw.githubusercontent.com/satijalab/seurat/v5.4.0/src/data_manipulation.cpp
- https://raw.githubusercontent.com/satijalab/seurat/v5.4.0/LICENSE

Included C++ source is unmodified; FindWeightsC lines 13–86 determine duplicate
query-anchor expansion, truncation, exponential kernel and normalization.
FastSparseRowScaleWithKnownStats lines 198–222 determine query upper clipping.
The synthetic R oracle executes the installed binary, independently checking
that the fetched-tag semantics used here agree numerically on this branch.
`SOURCE-HASHES.json` records SHA-256 of retained source/license files.

No upstream R/C++ production bridge is shipped or executed by the Python API.
Full contract and deliberately missing branches: docs/ANCHOR_TRANSFER.md.

## SNN graph and ModularityOptimizer clustering (consolidated 2026-11-30)

`sctidy/_seurat_louvain.py` ports Seurat's `ComputeSNN` (`src/snn.cpp`),
`RunModularityClusteringCpp` (`src/RModularityOptimizer.cpp`) and the C++ translation
of Waltman & van Eck's ModularityOptimizer (`src/ModularityOptimizer.cpp`: Java
`Random` LCG, node visiting order, tie rules, reduced networks), as used by
`sctidy/sc_snn_clustering.py` (`FindNeighbors` / `FindClusters`, Louvain, Louvain with
multilevel refinement and SLM). The port was written from the Seurat 5.x sources (the
`sc_snn_clustering` docstring cites 5.4.0) and is validated against Seurat 6.0.1
(`tests/clustering/test_sc_snn_clustering_oracle.py`). These C++ files are part of the Seurat
package and are covered by its `MIT + file LICENSE` (YEAR 2021, COPYRIGHT HOLDER
Seurat authors; Seurat 6.0.1 declares the same, see `licenses/seurat6/`); the
complete permission text is `MIT.txt` in this directory.
