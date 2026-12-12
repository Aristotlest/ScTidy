# arboreto-derived GRN inference

`sctidy/_grn_native.py` (used by `sctidy.sc_regulon_inference.run_pyscenic_grn`) is a
native port of the GRNBoost2/GENIE3 per-target regressions of arboreto. Dask is not
used.

- Upstream: arboreto 0.1.6 (PyPI wheel installed in the sctidy environment),
  https://github.com/aertslab/arboreto. Copyright (c) 2017, Thomas Moerman.
- Upstream licence: BSD 3-Clause; reproduced verbatim in `LICENSE` (copied from
  `arboreto-0.1.6.dist-info/LICENSE.txt`, SHA-256
  `1767715f948d6b5a92caf10897e1d93a71a7da4fae06b0cf8d79e1df8d4d7864`). BSD-3-Clause is
  compatible with distribution under GPL-3.0-or-later.

Ported (SHA-256 of the installed upstream files):

| Upstream file | SHA-256 | Ported parts |
| --- | --- | --- |
| `arboreto/core.py` | `7ed3cc5d7c85265720dea5332867c3d00ff3c24cc2c4e8f37b180ef63ec9f75d` | `SGBM_KWARGS`, `RF_KWARGS`, `to_tf_matrix`, `clean`, `fit_model`, `EarlyStopMonitor`, `to_feature_importances`, `to_links_df`, `retry`, `infer_partial_network` |
| `arboreto/algo.py` | `ad2a47bea2243415c4c8411a956655da72c5ca17e9e734772c5006a42ac6f603` | `grnboost2` / `genie3` regressor choices |

Modifications: the Dask graph and scheduler (`create_graph`, client scatter,
`from_delayed`, repartition) are replaced by an ordered per-target loop that may be
dispatched with joblib; each target uses `random_state=seed`, so results do not depend
on the worker count. Sparse input, the xgboost/ExtraTrees regressors, `limit` and the
meta output are not ported. Oracle: `tests/regulon/test_regulon_native_oracle.py` (max
importance difference 0 against the installed arboreto for both methods).

This notice is not a legal opinion.
