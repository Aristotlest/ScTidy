# pySCENIC-derived AUCell, modules, cisTarget pruning and regulons

`sctidy/_pyscenic_native.py` (used by `sctidy.sc_regulon_inference.run_pyscenic_aucell`,
`sctidy.sc_regulon_cistarget.run_pyscenic_cistarget` and
`finalize_pyscenic_regulons`) is a native port of the pySCENIC functions listed below.
Dask, distributed and loompy are not used.

- Upstream: pySCENIC 0.12.1 (PyPI wheel installed in the sctidy environment),
  https://github.com/aertslab/pySCENIC. Author: Bram Van de Sande and contributors.
- Upstream licence: GPL-3.0-or-later (`License: GPL-3.0+` in the wheel metadata). The
  GNU GPL version 3 text shipped with the wheel is reproduced verbatim in `COPYING`
  (`pyscenic-0.12.1.dist-info/LICENSE.txt`, SHA-256
  `480cf3b68c7be050bd59d28f5f7b67cd6c837001411dd087a4858273d167c7c6`).

Ported (SHA-256 of the installed upstream files):

| Upstream file | SHA-256 | Ported parts |
| --- | --- | --- |
| `pyscenic/aucell.py` | `07d5ab5854ab8cdec44a89e34b0a0cd2f1e5429aca88562bef64c72c5a069196` | `create_rankings`, `aucell4r` single-worker path |
| `pyscenic/utils.py` | `5d73ee991328e7b7d4770fe91d29d5af33c7bedfabbcacd07e2dc2bc86cbcf8c` | `load_motif_annotations`, `add_correlation`, `_create_idx_pairs`, `modules4thr`, `modules4top_targets`, `modules4top_factors`, `modules_from_adjacencies` |
| `pyscenic/math.py` | `f747ae0d7adf82bec7c1692f845aec484732dfa7a6c2690280a652716d4fd18f` | `masked_rho`, `masked_rho4pairs` |
| `pyscenic/transform.py` | `4041e7cbb15e901ae4b465047f9d6379034aebb3f45b70a88892ccea26cbe530` | `module2features_auc1st_impl`, `module2df`, `df2regulons` |
| `pyscenic/prune.py` | `7c6a736ab537dedb8a0943b3fa6a0b774fcb476789aa22b05576b28b80a817d3` | `prune2df` aggregation order |

Modifications: the Dask/multiprocessing schedulers are replaced by an ordered loop over
(database, module) that concatenates the non-empty partial tables in the order Dask
produced; `modules4top_factors` uses an explicit per-group concat instead of
`groupby.apply`; regulon score/annotation slots, progress output and loom I/O are not
ported; `masked_rho4pairs` runs serially. Oracle: `tests/regulon/test_regulon_native_oracle.py`
(AUCell, modules, motif enrichment tables and regulons equal to the installed pySCENIC;
max numeric difference 0).

This notice is not a legal opinion.
