# Modified Monocle3 core in scTidy

Primary source: https://github.com/Bio-Babel/Monocle3-python
commit 11897dba008b4c1e00710b1b8178162a233ce138.
Author declared in pyproject.toml: Jeffery Liu (Bio-Babel project).
Upstream did not supply a separate Python copyright notice; none is invented here.
Its pyproject declares Artistic-2.0; its LICENSE is only a short pointer to the R
DESCRIPTION. Both originals are retained. Complete, unaltered Artistic-2.0 text
is supplied from https://github.com/spdx/license-list-data/blob/main/text/Artistic-2.0.txt
(the actual fetched text hash is in SOURCE-HASHES.json).

R source identified by that Python pyproject:
https://github.com/cole-trapnell-lab/monocle3
commit 4f4239a0afb0dd1941a0359ba6bec95eb0ccf628.
Its DESCRIPTION actually declares MIT + file LICENSE, not Artistic-2.0.
R LICENSE: YEAR: 2019; COPYRIGHT HOLDER: Cole Trapnell.
R authors: Hannah Pliner, Xiaojie Qiu, Cole Trapnell; maintainer Brent Ewing.
The original DESCRIPTION/LICENSE and a complete MIT license with that copyright
are included. MIT template obtained from official SPDX license-list-data repository.
These distinct source declarations are retained, not silently relicensed.
The Python-derived modified core is distributed under Artistic-2.0, with the
underlying R-origin material's MIT notice retained. scTidy's umbrella license
does not replace these third-party terms. Modified modules are plainly named
_monocle3_core / monocle3_trajectory, not the Standard Version or monocle3 package.
This supplies the distinct naming/interface required by Artistic-2.0 section 4(c).

## Local changes (2026-11-13)

- Extract learn_graph.py numerical helpers into trajectory/_monocle3_core.py. No upstream
  package import, registry, downloader, preprocessing or visualization framework.
- Native exact sklearn neighbors replace search_nn_matrix; scipy norm.sf replaces
  the small R pnorm elementwise helper (including zero variance semantics).
- Squared distances use scipy cdist's direct coordinate differences to avoid
  cancellation of unit distances under large common translations, without a
  cell x cell x dimension tensor. Exact sklearn KD-tree neighbors likewise
  avoid the brute squared-norm cancellation in the sibling loop kNN path;
  equal-distance neighbor order is unspecified.
- SimplePPT keeps explicit zero-length MST edges, aligns final
  objective/assignments/centers, reports finite-budget
  convergence. Public input orientation is cells x dimensions.
- Loop q-values index final principal-node membership, including empty groups;
  final assignments replace stale kmeans membership. Q-value and geometric
  criteria are retained. Pruning/projection helpers retain upstream logic.
- Barcode-safe internal cell IDs; partition factorization preserves zero and
  mixed labels. Singleton partitions are retained. No silent partition fallback
  is used by public assembly: one connected graph is built per partition.
- Root-nearest search constrained to the corresponding partition; multiple roots
  use shortest paths, and unreachable cells retain Inf. Corrected upstream
  projection chain closure, Euclidean weights and positive offset are retained;
  this is not claimed to be exact R bug-for-bug pseudotime parity.
- New explicit dictionary/AnnData/facade interfaces and minimal plotnine display.

Source file SHA256 inventory: SOURCE-HASHES.json. Full downloaded snapshots and
mathematical probes are kept with the local validation artefacts (not distributed).
No upstream test suite is installed/imported as a package dependency.

## Incremental preprocessing/clustering integration (2026-11-13)

Modified, distinctly named modules `trajectory/monocle3_preprocessing.py` and
`trajectory/monocle3_clustering.py` derive algorithms from Bio-Babel commit above:
`monocle3/preprocess.py` (geometric-total size factors, log2 normalization,
implicit PCA operator, TF-IDF/LSI), `reduce_dimensions.py` (UMAP delegation),
`cluster_cells.py` and `_clustering_cpp.py` (kNN multigraph, Jaccard, CPM/Louvain,
normal/Holm statistical partitions). Jeffery Liu's declared authorship and the
Artistic-2.0 terms above apply; underlying Monocle3 R-origin MIT notices remain.
`PREPROCESSING-SOURCES.json` records exact source hashes and modified file hashes.
Existing scTidy Monocle2 validators/Jaccard/isolated igraph worker are reused
without modifying Monocle2 or presenting its trajectory algorithm as Monocle3.

Scientific corrections and deliberate interface/backend differences:
- PCA always centers, even scaling=False; uses clamped nonnegative sample variance,
  deterministic local seeded truncated SVD and canonical signs, no dense cell square.
  Explained variance uses full feature variance, not only retained singular values.
- Reject zero libraries/noninteger counts rather than replacing invalid SF with 1.
- LSI retains upstream normalization-before-TF-IDF, log TF scale 1e5 and uncentered
  SVD; dimensions are explicit, never silently reduced. No alternative latent model.
- Partition observed edge weights are R's centered excess divided by total,
  correcting Python's uncentered weights. Holm counts all K*K hypotheses. Sparse
  evaluation supports q<0.5 only; omitted zero-link/diagonal p-values cannot pass
  this range. Disconnected/no-intercluster-edge groups remain separate.
- Exact Euclidean/cosine kNN replaces Annoy; equal distances resolve by row ID.
  Duplicate/mutual neighbor edges remain a multigraph; self is excluded by ID.
- Existing igraph CPM Leiden uses unweighted unit node sizes, as upstream;
  no leidenalg dependency. Louvain retains weights only when requested. Seeded
  multiple trials are reproducible (unlike upstream dropping seeds after trial 1).
- UMAP is explicit seeded single-thread umap-learn, not uwot/Annoy coordinate
  parity. Alignment/MNN/Harmony is not implemented by these entry points.
- Explicit AnnData layer/embedding/result keys; copy default, collision rejection,
  metadata preservation and no R container/registry/workflow or graph_test layer.

Offline installed R is a mathematical reference, not asserted to be the exact
pinned R commit. Its function dump and sessionInfo are validation artifacts;
only the pinned downloaded Python files are direct new source inputs.

## Incremental statistics integration (2026-11-13)

`trajectory/monocle3_graph_test.py`, `trajectory/monocle3_models.py`, and `trajectory/monocle3_gene_modules.py`
are modified, distinctly named adaptations of the same pinned Bio-Babel
`graph_test.py`, `expr_models.py`, and `cluster_genes.py`. Jeffery Liu's declared
attribution and Artistic-2.0 terms, and the underlying R MIT notices above,
remain applicable. Exact incremental source/output hashes: STATISTICS-SOURCES.json.

Changes: native explicit count layers; sparse edge-only principal feasibility;
spdep adjusted-n randomisation moments (including explicit n/S0); invalid tests
stay NA, no fabricated constant-gene p=1 or variance fallback; valid-set BH.
Formula safety/frozen spline design and separation detection reuse existing
Monocle2 helpers without edits. True fixed-size NB2 only; quasi uses Pearson
scale/t/F, with no likelihood/AIC/LRT. Complex zero-inflated/mixed and estimated
NB size explicitly unsupported. Gene V*sdev -> UMAP -> kNN CPM Leiden reuses the
native preprocessing/clustering path; seed passes to all stochastic components.
Sparse group aggregation exposes normalization and feature/cell support.
Installed official R source dumps and actual offline numeric comparisons are
validation artifacts, not an assertion of whole-package or pinned-R equivalence.

## Incremental expression model extensions (2026-11-13)

The earlier estimated-size/zero-inflation restriction is superseded for
`trajectory/monocle3_models.py` by estimated independent NB2, ZIP and ZINB2 using existing
statsmodels likelihoods and central-difference observed information. Fixed-size
NB retains its original semantics. Both count/inflation designs are frozen;
count offsets, full parameter accounting, conservative multi-start diagnostics
and NA boundary behavior are explicit. Mixed NB is still unsupported, as it is
in pinned upstream expr_models.py and its test. No upstream package or R runtime
is imported. `MODEL-EXTENSIONS-SOURCES.json` records exact source and modified
hashes; the same Jeffery Liu/Bio-Babel attribution, Artistic-2.0 and underlying R
MIT notices above apply. Official R MASS/pscl/lme4 comparisons are separate
scientific validation, not copied implementations or a native mixed NB claim.
