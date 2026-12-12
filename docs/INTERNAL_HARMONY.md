# Built-in Harmony source closure

## Scope and entry point

The production entry point is still `sc_integration.run_harmony` (wrapper method `sctidy_object.run_harmony`). It calls the pinned **harmonypy 0.0.10** algorithm from `_vendor.harmony.harmony`. The internal `UPSTREAM_VERSION` replaces the query of external distribution metadata, and importing an external `harmonypy` is no longer required. Scientific dependencies such as NumPy, pandas, SciPy, scikit-learn and AnnData are still kept; nothing was installed, uninstalled or changed in the environment.

`_vendor/harmony/harmony.py` is byte-for-byte identical to the file in the pinned archive. It contains only the original four algorithm definitions `run_harmony`, `Harmony`, `safe_entropy` and `moe_correct_ridge`, plus the original imports/logger. lisi and the full upstream package are not included. KMeans, inv, entropy, block updates, dtype, convergence and randomization behaviour are not adjusted. The original behaviour where reloading the logger can add handlers has not been cleaned up either.

The existing batch factorization, input checks, copy/inplace, failure atomicity, RNG restoration and metadata contracts are all kept. provenance still records `backend='harmonypy'`, `backend_version='0.0.10'` and the existing fields. The archive source is recorded separately in the manifest, and the business metadata schema is not changed. There is no guarantee of global RNG isolation under multithreading.

## Source and license

The pinned source, archive hash, source hash and license hash are in `_vendor/harmony/SOURCE_MANIFEST.json`.

- archive SHA256: `27bd39a6f9ada1708ffa577e46c9b7363d1e2fd62740e477ce11fd61819a54df`
- harmony.py SHA256: `4ae9995b5425bff9f998b41cd842aa816e4131af69f1251d90b4cd4b728b6105`
- LICENSE SHA256: `3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986`

The source copyright header and the full GPL-3.0-or-later license are kept as they are in the vendor directory. The project root license is unchanged. Combined distribution must meet GPL compatibility, corresponding-source and related obligations; technical validation is not a legal conclusion.

## Validation and reproduction

Only small synthetic inputs are used. The oracle of `tests/integration/test_internal_harmony.py` is resolved in this order: (1) the pinned source archive under `HARMONY_EVIDENCE_DIR` (harmonypy-0.0.10.tar.gz, checked by SHA256); (2) otherwise the installed harmonypy distribution, accepted only if its version is exactly 0.0.10 and the bytes of `harmonypy/harmony.py` match both the pinned wheel RECORD hash (`sha256=SumZW1Qlv_n5mLQc2EKqgW5BMa9p8SUdkLTNS3KLYQU`, 12783 bytes) and the installed RECORD entry; (3) if neither is available, an explicit skip. The oracle source runs in a separate namespace; harmonypy is not imported and nothing is downloaded. The full adapter equivalence test runs with the oracle replacing the vendored backend imported by the current adapter, and compares every item exactly with an unreplaced run (history timestamps are removed with a fixed clock). The historical source comparison with the pre-integration adapter backup `integration/harmony.py.before` and the historical adapter branch were retired in version unification U1 (2026-11-26).

```bash
# HARMONY_EVIDENCE_DIR=<directory with the pinned archive> is optional (see above)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
timeout 110s python -B -m tests.integration.test_internal_harmony
```

Production tests compare the full state, outputs and shape/dtype against the archive-namespace oracle, including multiple seeds, default/explicit nclust, parameters, limited iterations and the default iteration/convergence settings. They cover AnnData/sctidy_object, copy/inplace, axes, nested metadata, and failure/RNG/input boundaries. A fresh process blocks external harmonypy imports and version queries before the actual public entry point runs, and confirms that the module comes from the production path. Test mocks now point to the internal module, and the test for the pinned-version rejection branch is also kept.

Downstream neighbors/UMAP and custom Scanpy PCA chains are not run. No real data is used, and there is no claim of biological validity, consistency across hardware/dependency versions, performance, or R Harmony parity. The official shape bug when a categorical batch with unobserved categories is passed directly is kept (the archive and the production implementation fail in the same way); the adapter's existing factorization is not affected by this input form.

## Boundaries

Only the pinned minimal closure of Harmony is built in. Components such as GSVA that depend on R/Bioconductor object semantics, method choices or large dependency chains are not suitable for direct built-in inclusion this way; they continue to use explicit external backends with version/input contracts.
