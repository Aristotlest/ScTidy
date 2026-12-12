# Standalone AUCell inference

```python
run_pyscenic_aucell(expression, regulons, *, expression_scale,
    auc_threshold=0.05, noweights=False, normalize=False,
    random_seed=42, n_jobs=1)
```

`sc_regulon_inference.run_pyscenic_aucell` accepts a dense pandas expression DataFrame with cells in rows and genes in columns, and returns a detached float64 cells-by-regulons DataFrame. `expression_scale` is an explicit declaration (`counts` or `normalized`), not a transformation request or proof of upstream preprocessing. Counts must be finite, nonnegative integer-valued data. No normalization, log transform, scaling, filtering, imputation, ID conversion, saving, AnnData mutation, threshold estimation, or binarization is performed.

The `regulons` argument is a final-membership table with exactly `regulon`, `tf`, `target`, `weight` columns. Each regulon has one TF and unique targets. Raw CTX occurrence tables, paths, pySCENIC objects, and additional provenance columns are not accepted. Names and IDs are matched exactly and signed/extended regulon names are retained. Weights must always be real, finite, nonnegative, and have a positive finite total, including with `noweights=True`.

Weight provenance is the caller's responsibility: a raw CTX edge value may represent rank or importance depending on its generating path. Numeric validity does not establish that it is an appropriate positive AUCell weight. Keep the original CTX evidence separately and explicitly supply scientifically justified final membership; `noweights=True` changes the method and does not validate unknown provenance.

Each regulon needs at least 80% of its unique targets present on the expression gene axis and positive matched weight. Partial coverage at or above 80% emits a warning and is summarized in result attrs; targets are not silently removed before coverage is measured. AUC results are computed by `sctidy.regulon._pyscenic_native.aucell`, a direct port of pySCENIC 0.12.1 `pyscenic.aucell` (ranking with seeded tie shuffling, ctxcore recovery/AUC kernels); the oracle test `tests/regulon/test_regulon_native_oracle.py` reproduces the original package's AUC values with a maximum absolute difference of 0. The native Regulon `score=0` is an unused placeholder, and `gene2occurrence`/empty context do not preserve CTX evidence.

`auc_threshold` is a finite recovery-rank fraction in `(0, 1]`, not an activity threshold. Its rounded rank cutoff must satisfy the ported ctxcore `derive_rank_cutoff` requirements for the expression width. `random_seed` is forwarded to the backend and accepts uint32 values; ties can be shuffled reproducibly. Only `n_jobs=1` is supported. `normalize=True` uses native per-regulon maximum normalization and errors if the result contains non-finite values (for example, an all-zero regulon); zeros are never replaced. Output axes are validated as exact sets before restoring input-cell and first-seen regulon order.

pySCENIC, ctxcore, arboreto, Dask and distributed are no longer runtime dependencies: the required parts are ported into `sctidy/regulon/_pyscenic_native.py`, `sctidy/regulon/_ctxcore_native.py` and `sctidy/regulon/_grn_native.py` (GPL-3.0 / BSD-3-Clause provenance in `NOTICE.md` and `licenses/`). AUCell and GRN need only NumPy/pandas/numba/scikit-learn; no environment variable or Dask configuration is required. The original packages are used only as test oracles and the oracle tests skip when they are not importable.

Expression and pySCENIC ranking/sorting workspaces can require several dense matrices. This interface accepts dense DataFrames only and does not promise a memory budget. AUCell scores are computational enrichment scores, not inferred activity thresholds, validated biological evidence, or proof of regulon activity. The small result attrs record parameters and matched-target coverage only.

```python
import numpy as np
import pandas as pd
from sctidy.regulon.inference import run_pyscenic_aucell

expression = pd.DataFrame(
    np.arange(1, 301, dtype=np.int64).reshape(3, 100),
    index=["cell-A", "cell-B", "cell-C"],
    columns=[f"gene-{i}" for i in range(100)],
)
regulons = pd.DataFrame({
    "regulon": ["TF(+)"] * 5,
    "tf": ["TF"] * 5,
    "target": [f"gene-{i}" for i in range(5)],
    "weight": [1.0, 2.0, 1.0, 1.0, 1.0],
})
auc = run_pyscenic_aucell(
    expression, regulons, expression_scale="counts", auc_threshold=0.05,
    noweights=False, normalize=False, random_seed=42, n_jobs=1,
)
```

## Standalone native GRN inference (Module6 batch5)

```python
run_pyscenic_grn(expression, *, tf_names, expression_scale,
    method="grnboost2", random_seed=42, n_jobs=1)
```

`run_pyscenic_grn` accepts only a dense cells-by-genes pandas DataFrame and an explicit iterable of unique, nonblank string TF IDs. Axes are exact, unique string IDs; no aliasing, case changes, automatic `all` TFs, normalization, log transform or feature filtering occurs. `expression_scale` is a required declaration (`counts` or `normalized`), not preprocessing. Values must use dense real NumPy numeric dtypes and be finite/nonnegative; counts must be integer-valued. At least two cells and two genes are required. Sparse, extension, boolean, object, complex and missing values are rejected before casting.

`method` selects the ported Arboreto 0.1.6 `grnboost2` (scikit-learn GradientBoostingRegressor with Arboreto's early stopping) or `genie3` (RandomForestRegressor) in `sctidy.regulon._grn_native`. The uint32 `random_seed` is used exactly as Arboreto's seed: each target regression gets `random_state=seed`, so results do not depend on the worker count. `n_jobs`: only 1 is supported in this release (other values raise `ValueError`); targets are trained sequentially in the calling process. The internal joblib dispatch of the port is kept for a later release but is not reachable from the public API. Missing TFs warn and are counted in result attrs; if none match, inference fails. Constant matched TF predictors warn and are explicitly excluded; all-constant matched TFs fail. Constant target genes are left to the native algorithm, which may legitimately return an empty network. The detached result has `TF`, `target`, `importance` columns, unique validated edges and stable descending-importance/lexical order. Nonzero-edge results are never fabricated. Importance is predictive feature importance, not an activation/repression sign, causal effect, or biological validation.

The GRN port runs in-process; there is no Dask scheduler, cluster, client, dashboard or network service, and no `DASK_DATAFRAME__QUERY_PLANNING` selection. BLAS/OpenMP thread pools and numba are limited to one thread for the call (see the Threading section of [DESIGN.md](DESIGN.md)). Failures raise with their cause and never become a fake empty result.

Dense copies and regression workspaces may be substantial; this is not a strict thread or memory guarantee. No output files are saved. The adapter restores process-global Python and NumPy RNG states even on setup or training failure, but this global-state operation means calls are not thread-concurrent safe.

`tests/regulon/test_regulon_native_oracle.py` runs the original Arboreto 0.1.6 (in a subprocess with the legacy Dask dataframe selected) and the port on a synthetic 70-cell, 14-gene, 5-TF fixture: the edge sets are identical and the maximum absolute importance difference is 0 for both `grnboost2` and `genie3`, and the internal port called with `n_jobs=2` gives identical results (the public `n_jobs` accepts only 1 in this release). This validates numerical parity with the original implementation, not biological truth.


## One named result container, without automatic saves

A plain Python `dict` serves the same named-container purpose as an R named list: access tables by name, not by positional list indices. The existing primitive functions still return DataFrames unchanged; no new wrapper, public API, or workflow framework is needed. Independently called stages can accumulate into the same `result` dict by explicit assignment:

```python
result = {}
result['adjacency'] = run_pyscenic_grn(
    expression, tf_names=tf_names, expression_scale='counts',
    method='grnboost2', random_seed=42, n_jobs=1,
)
result['adjacency'].head()
```

Only if a scientifically justified final-membership DataFrame has actually been supplied, retain it and score it explicitly (the membership must correspond to the expression gene IDs):

```python
result['regulons'] = supplied_final_membership.copy(deep=True)
result['auc'] = run_pyscenic_aucell(
    expression, result['regulons'], expression_scale='counts',
    auc_threshold=0.05, noweights=False, normalize=False,
    random_seed=42, n_jobs=1,
)
result['auc']
```

These are independent calls, not a completed GRN-to-regulon workflow. Adjacency is not final membership. These two calls run no cisTarget stage (motif pruning is `run_pyscenic_cistarget`, below); do not create a placeholder `motif_enrichment` key or imply motif pruning occurred. The GRN notebook contains only `adjacency`; the AUCell notebook contains the supplied `regulons` and computed `auc`. Keys describe only supplied meaningful tables and successfully executed stages. No automatic file output parameters or intermediate/final CSV, loom, pickle, or other result saves are introduced. Users explicitly save selected results themselves if desired.

Reference resources already on disk (for example, TF lists or reference ranking databases) are inputs, not saved intermediates or evidence that a stage ran. GRN and AUCell create no temporary files. Dense in-memory workspaces remain a separate resource consideration. The examples retain synthetic inputs and do not load real data.

## Native cisTarget (Module6 batch6)

`sc_regulon_cistarget.run_pyscenic_cistarget` returns one native typed motif-enrichment DataFrame; `finalize_pyscenic_regulons` returns one detached `regulon, tf, target, weight` DataFrame, directly compatible with the existing AUCell function. Full signatures are in API_REFERENCE.md and the AST manifest.

Expression requires dense cells×genes NumPy real dtypes, exact unique nonblank string axes, finite nonnegative values and at least two cells. Boolean/object/complex/extension/sparse representations are rejected. `expression_scale` explicitly declares counts (integer-valued) or normalized (including nonnegative log1p); no transformation occurs, and Pearson signs depend on scale. Adjacency requires exactly TF/target/importance, matching expression genes, finite nonnegative numeric importance, no self-loops or duplicate pairs, and no extra metadata. Boolean/numeric/sequence parameters are strictly checked even for empty adjacency.

Resources must be explicit existing complete local files; no URLs, .part, discovery, registry or downloads. Callers own species/assembly/namespace compatibility; official metadata alone is not biological validation. Each native ranking database validates its own cutoff. Rank 5000 on the 200-gene fixture errors rather than shrinking. Module ranking coverage below 80% errors; partial coverage at or above 80% warns that recovery uses matched genes only. Unassessable constant/dropout correlations warn, not fabricate signed evidence. min_genes includes native add_tf. The defaults `auc_threshold=0.01`, `min_genes=5` and `mask_dropouts=True` follow the reference script `pyscenic_process.py` (`pyscenic ctx --auc_threshold 0.01 --min_genes 5 --mask_dropouts`); the pySCENIC CLI defaults are 0.05, 20 and no masking.

Motif evidence has the native TF/MotifID index and eight Enrichment fields. Context is typed frozenset[str] with exactly one sign; TargetGenes contains typed (ID, finite nonnegative weight) tuples. Legal missing annotation/orthology/similarity evidence is preserved. Serialized payloads, ambiguous signs and within-row duplicate targets are rejected, including malformed empty schemas. Native df2regulons controls grouping/names and cross-evidence maximum-weight union; membership does not retain motif evidence. Leading-edge weights originate from adjacency importance, except native add_tf self-TF default weight 1.0. weighted_recovery=False does not make all membership weights one. AUCell's coverage and positive-weight checks remain separate.

No automatic output, CSV/loom, external pickle loading, GRN or AUCell occurs in either primitive. Module creation, recovery/AUC, pruning and `df2regulons` run through the in-process ports in `sctidy.regulon._pyscenic_native` and `sctidy.regulon._ctxcore_native` (pySCENIC 0.12.1 / ctxcore 0.2.0); there is no Dask scheduler, client or temporary scratch. Ranking databases are read with pyarrow (included in `sctidy[all]`), imported lazily. The oracle test reproduces the original `modules_from_adjacencies`, `prune2df` and `df2regulons` outputs exactly (two synthetic cases, 30 and 52 enriched motifs; maximum AUC/NES/q/identity difference 0, identical target lists and weights). Numba JIT caches may persist after a call. Python/NumPy RNG states are restored around setup/compute/cleanup, not a thread-concurrency guarantee. Inputs and arbitrary attrs are not deep-copied or mutated; nested targets are detached.

The synthetic ordinary-Python notebook explicitly runs CTX → final membership → existing AUCell and stores only computed tables in one result dict. It runs in the default project interpreter without any Dask environment variable.
