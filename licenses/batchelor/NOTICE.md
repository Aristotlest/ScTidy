# batchelor 1.30.0-derived fastMNN / reducedMNN port

Modules: `sctidy/sc_fastmnn.py` (`run_fastmnn`), `sctidy/_fastmnn_core.py`,
`sctidy/_knncolle_kmknn.py` (KMKNN index and search, CppKmeans k-means) and
`sctidy/_mt19937_64.py` (`std::mt19937_64`, aarand `standard_uniform`).
They are a native Python port of the single-object `fastMNN(x, batch = ...)` and
`reducedMNN(x, batch = ...)` paths of the Bioconductor package batchelor 1.30.0,
including the parts of BiocNeighbors 2.8.0, BiocSingular 1.30.0 and the knncolle,
knncolle_kmknn, kmeans and aarand headers (assorthead 1.8.0) that these paths
reach in exact mode with the default `KmknnParam()` or with `ExhaustiveParam()`. No R runtime is
used; R is only the test oracle (`tests/integration/test_fastmnn_r_oracle.py`). See
docs/FASTMNN.md.

This port is independent of the Monocle3-derived `reduced_mnn`
(`trajectory/_monocle3_mnn.py`, batchelor 1.22.0 via Monocle3 `align_cds`; see
licenses/monocle3/ALIGNMENT-NOTICE.md), which is unchanged.

## Upstream sources and licences

| Upstream | Version | Licence | Files here | Ported parts |
| --- | --- | --- | --- | --- |
| batchelor (Bioconductor; Aaron Lun aut/cre, Laleh Haghverdi ctb) | 1.30.0 | GPL-3 | `BATCHELOR-DESCRIPTION`, `GPL-3.txt` | R code of `fastMNN`, `reducedMNN`, `.fast_mnn_single`, `.fast_mnn`, `.fast_mnn_core`, `cosineNorm` / `.apply_cosine_norm`, `multiBatchPCA` single-matrix path (`.multi_pca_single`, `.process_single_matrix_for_pca`, `.run_scaled_SVD`, `.make_pca_metadata`), `.construct_weight_vector`, `.get_list_weights`, `.create_tree_predefined`, `.binarize_tree`, `.fill_tree`, `.get_next_merge`, `.update_tree`, `.initialize_auto_search`, `.pick_best_merge`, `.update_remainders`, `.count_mnn_pairs`, `.restricted_mnn` (no restriction), `.average_correction`, `.center_along_batch_vector`, `.orthogonalize_other`, `.tricube_weighted_correction`, `.compute_tricube_average`, `.compute_perbatch_var`, `.get_batch_magnitude`, `.choose_k`, `divideIntoBatches` / `.restore_original_order` / `.reindex_pairings` (cell order and pair indices) |
| BiocNeighbors (Bioconductor; Aaron Lun) | 2.8.0 | GPL-3 | `BIOCNEIGHBORS-DESCRIPTION` | `findMutualNN` (R) and the order of its compiled `find_mutual_nns` output (left index, then neighbour rank; reproduced from behaviour and checked pair-for-pair by the oracle, C++ source not shipped with the installed package); `queryKNN` k capping warning; `ExhaustiveParam` search semantics; `KmknnParam()` defaults (`buildIndex` -> knncolle_kmknn `KmknnBuilder` with default options; only `InitializeKmeanspp` / `RefineHartiganWong` are instantiated in `BiocNeighbors.so`) |
| knncolle (in assorthead 1.8.0) | v3.1.2 | MIT | `LICENSE-knncolle` | `distances.hpp` (`EuclideanDistance`: sequential sum of squared differences, square root on output), `NeighborQueue.hpp` (k smallest by distance, lower index kept on exact ties), `Bruteforce.hpp` |
| knncolle_kmknn (in assorthead 1.8.0; Aaron Lun) | v0.2.1 | MIT | `LICENSE-knncolle_kmknn` | `Kmknn.hpp`: `KmknnOptions` (power 0.5), `KmknnBuilder`, `KmknnPrebuilt` (cluster reordering, observation ids, distances to centroids), `KmknnSearcher::search` (query vector and indexed observation; centre ordering, triangle-inequality pruning) -> `sctidy/_knncolle_kmknn.py` |
| kmeans / CppKmeans (in assorthead 1.8.0; Aaron Lun) | v4.0.7 | MIT | `LICENSE-kmeans` | `compute`, `InitializeKmeanspp` (seed 6523), `RefineHartiganWong` (default options; the library states it is derived from the Fortran AS 136 code of R `stats::kmeans`, Hartigan & Wong 1979), `QuickSearch` (vantage-point tree), `compute_centroid(s)`, `is_edge_case` / `process_edge_case`, `remove_unused_centers` -> `sctidy/_knncolle_kmknn.py` |
| aarand (in assorthead 1.8.0; Aaron Lun) | v1.1.0 | MIT | `LICENSE-aarand` | `standard_uniform<double>` (redraw on 1), used by `InitializeKmeanspp` weighted sampling -> `sctidy/_mt19937_64.py` |
| libstdc++ (GCC 16.2.0, compiler of the installed BiocNeighbors) | 16.2.0 | GPL-3 with GCC Runtime Library Exception | - | behaviour of `std::mt19937_64` (C++ standard parameters) and of `std::nth_element` (introselect, heap select, insertion sort) as used by kmeans `QuickSearch`; re-implemented from the algorithm, no code copied |
| BiocSingular (Bioconductor; Aaron Lun) | 1.30.0 | GPL-3 | `BIOCSINGULAR-DESCRIPTION` | `ExactParam` / `runExactSVD` (`fold = Inf`: base `svd` = LAPACK dgesdd), `check_numbers` warning |

The MIT notices of knncolle, knncolle_kmknn, kmeans and aarand (all
Copyright (c) Aaron Lun; `LICENSE-knncolle`, `LICENSE-knncolle_kmknn`,
`LICENSE-kmeans`, `LICENSE-aarand`, byte-identical to
`assorthead/licenses/<library>/LICENSE` of the installed assorthead 1.8.0) must
be retained with the port. The port as a whole
is distributed under GPL-3 (licence of batchelor, BiocNeighbors and
BiocSingular, also scTidy's); `GPL-3.txt` is identical to the top-level
`LICENSE`.

Sources were read from the installed packages of the R 4.6.2 oracle environment
(the R 4.6.2 reference environment, Bioconductor 3.24) by printing the
R functions; SHA-256 of the installed `batchelor/R/batchelor.rdb`:
9d35a3a9cc5630422372a1ebdd17b7d0a2381534dab8b42fd3528baa87a880dc.

Header sources: `assorthead/include/{knncolle,knncolle_kmknn,kmeans,aarand}` of
the installed assorthead 1.8.0 (versions from its `manifest.csv`).

Not ported: other `KmknnParam` options (non-default `distance`, `power`,
k-means initialisers/refiners), approximate `BNPARAM` (Annoy, HNSW),
`VptreeParam`, `IrlbaParam` / `RandomParam` SVD, `restrict`,
`BPPARAM`, list/multi-object input, `mnnCorrect`, `clusterMNN`,
`correctExperiments`, `d = NA`.

Citation: Haghverdi L, Lun ATL, Morgan MD, Marioni JC (2018). Batch effects in
single-cell RNA-sequencing data are corrected by matching mutual nearest
neighbors. Nature Biotechnology 36:421-427. doi:10.1038/nbt.4091

This notice is not a legal opinion.

Citation (2026-11-30): scTidy Methods text cites (verified via Crossref 2026-11-30):
Haghverdi L, Lun ATL, Morgan MD, et al. Batch effects in single-cell
RNA-sequencing data are corrected by matching mutual nearest neighbors. Nat
Biotechnol 36:421-427 (2018). doi:10.1038/nbt.4091.
