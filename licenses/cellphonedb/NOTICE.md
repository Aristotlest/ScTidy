# CellPhoneDB-derived statistical analysis

`sctidy/_cellphonedb_native.py` (used by
`sctidy.sc_cellphonedb.run_cellphonedb_statistical`) is a native port of the
CellPhoneDB `statistical_analysis` (cell-label permutation) method. The `cellphonedb`
package and its geosketch, fbpca, ktplotspy, pyCirclize, biopython and numpy-groupies
dependencies are not required.

- Upstream: CellPhoneDB 5.0.1 (PyPI wheel installed in the sctidy environment),
  https://github.com/ventolab/cellphonedb. Copyright (c) 2023 Wellcome Sanger Institute.
- Upstream licence: MIT; reproduced verbatim in `LICENSE` (copied from
  `cellphonedb-5.0.1.dist-info/LICENSE`, SHA-256
  `b5481e34a31b3b1c7d166d8216b4b24dd1414937809f852ba06fb438c67d0e7e`). MIT is compatible
  with distribution under GPL-3.0-or-later.
- The CellPhoneDB database zip is user-supplied and is not distributed with scTidy.

Ported (SHA-256 of the installed upstream files):

| Upstream file | SHA-256 | Ported parts |
| --- | --- | --- |
| `cellphonedb/utils/db_utils.py` | `c6763bea2e0e7abf231907f1cdfee417fd019c5eb598fe05c87a144b30b30f02` | `get_interactions_genes_complex`, `extract_dataframes_from_db`, `unzip` |
| `cellphonedb/src/core/preprocessors/counts_preprocessors.py` | `edd611801f07e53630656c57779bda1682d8ab8c68909b0af1c01c10f9805f8f` | `counts_preprocessor` |
| `cellphonedb/src/core/preprocessors/method_preprocessors.py` | `cc6a35e672a979f9b5c662fabcef9d306553aec6564271e386439b902ee95452` | `meta_preprocessor` (`cell`/`cell_type` path; applied in memory) |
| `cellphonedb/src/core/methods/cpdb_statistical_analysis_method.py` | `478045ec14c74b3e0caed1f218a9291a29e033b3e22ea39e2721951b58ad8568` | `call` (rank reassignment and sort) |
| `cellphonedb/src/core/methods/cpdb_statistical_analysis_complex_method.py` | `cfc8888c48d29dd62d58ccd8b09c615a4509cce855b9d66e0f8ee3265d757f41` | `call`, `build_results`, `deconvoluted_complex_result_build`, `deconvolute_interaction_component`, `deconvolute_complex_interaction_component` |
| `cellphonedb/src/core/methods/cpdb_statistical_analysis_helper.py` | `1bc978e023d948100112a61b974163ef28dfa70267eabc45a085690e47548589` | `get_significant_means`, `shuffle_meta`, `build_clusters`, `filter_counts_by_interactions`, `filter_empty_cluster_counts`, `get_cluster_combinations`, `build_result_matrix`, `mean_analysis`, `percent_analysis`, `shuffled_analysis`, `_statistical_analysis`, `shuffled_greater_than_real`, `build_percent_result`, `interacting_pair_build`, `build_significant_means`, `filter_interactions_by_counts`, `prefilters`, `get_involved_complex_from_counts`, `add_multidata_and_means_to_counts` |
| `cellphonedb/src/core/models/complex/complex_helper.py` | `a5028af9eb66c02506dde93dd0b434b3fe0ad5d9eb7f43f8b02804b32de3f089` | `get_involved_complex_composition_from_protein`, `map_complex_to_protein_row_ids` |
| `cellphonedb/src/core/utils/cellsign.py` | `3cc6fdfefa13a84b87e549c2c067c41756564ab93222f2e9eda520cb2d9d2c2e` | no-active-TF branch only (the `pd.DataFrame` class sentinel) |

Modifications:

- Inputs are an in-memory AnnData and a cell -> cell_type table instead of a metadata
  TSV; scTidy's adapter rejects labels whose TSV round trip would not be lossless, so
  the two are equivalent. No result files are written.
- Subsampling (geosketch/fbpca), interaction scoring, microenvironments, DEG and
  active-TF files, debug pickles and progress output are not ported.
- `numpy_groupies.aggregate(..., func='mean', axis=1)` is replaced by an explicit
  Numba float32 accumulation in cell order. This equals numpy_groupies 0.16.3 with one
  Numba thread; numpy_groupies' multithreaded path sums float32 chunks per thread and
  can differ in the last float32 bits on large inputs.
- Permutations are drawn serially from the NumPy global RNG seeded with `debug_seed`,
  exactly as the upstream `threads=1` path. With `threads > 1` the same permutations are
  evaluated in joblib workers (RNG state snapshots), so results do not depend on
  `threads`; upstream's forked `multiprocessing.Pool` workers instead reused the parent
  RNG state.
- An input with no usable interaction raises `ValueError` (upstream: `KeyError`).

Oracle: `tests/communication/test_cellphonedb_native_oracle.py` runs the installed CellPhoneDB 5.0.1
in a subprocess (`NUMBA_NUM_THREADS=1`, `threads=1`) on synthetic data over the real
v5.0.0 database; means, p-values, significant means and both deconvoluted tables are
equal (`check_exact=True`) for `threads=1` and `threads=2`.

This notice is not a legal opinion.
