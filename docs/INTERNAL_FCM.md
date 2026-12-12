# Built-in FCM backend

`timecourse_analysis.run_mfuzz` now uses `_vendor.fcm`, taken from the official PyPI
`scikit-fuzzy==0.5.0` sdist, instead of reimplementing the algorithm or copying the whole package.

## Source and license

- Metadata: https://pypi.org/pypi/scikit-fuzzy/0.5.0/json
- Exact archive URL, the SHA256 published by PyPI, the verification time and file hashes:
  `_vendor/fcm/source-manifest.json`.
- The archive SHA256 was verified after download; the selected source and license are byte-for-byte identical to the currently installed 0.5.0.
- `_cmeans.py` extracts only `_cmeans0`, `_distance`, `_fp_coeff` and `cmeans`,
  with unchanged function source. Only the necessary imports are kept, and normalization uses an internal relative import.
- `normalize_columns.py` and `LICENSE.txt` are kept as they are. The full BSD-3-Clause attribution,
  conditions and disclaimer are in `LICENSE.txt`; the description of changes is in `NOTICE`.
- `cmeans_predict`, the fuzzy controllers and other upstream modules are not included.

## Contract unchanged

Unchanged: input checks, standardization by sample SD (ddof=1), the default seed, restoring the global NumPy RNG,
Schwämmle–Jensen m estimation, the memory budget, the strict `membership > min_membership`,
FPC, the iteration-limit warning and the result structure. The diagnostics `backend` and `backend_version` keep
`skfuzzy.cluster.cmeans` / `0.5.0` as the identity of the upstream algorithm, to keep the full output compatible.
The code actually runs from the internal `_vendor.fcm.cmeans`; this must not be used to claim that the external package is loaded at runtime.

## Validation and limits

The only validation interpreter: `python`.

```bash
python -B -m pytest -q -p no:cacheprovider tests/stats/test_vendor_fcm.py tests/stats/test_timecourse_analysis.py
```

The new tests cover 18 exact direct-upstream seven-slot oracles; the full adapter dict, DataFrame order and dtype/NA, and unchanged RNG/input under multiple seeds/default m/fixed m/
non-convergence/threshold boundaries;
and a fresh-process `run_mfuzz` with the external `skfuzzy` blocked.
The original contract tests only change the backend mock path and still keep the installed upstream as an independent oracle.

Production no longer depends on the external scikit-fuzzy, but it still depends on NumPy, SciPy and pandas; removing one higher-level
runtime dependency does not mean zero dependencies. No packages were uninstalled or installed. There is currently no packaging configuration, and
`pip install` was not verified. Historical descriptions of the external backend in other documents do not reflect the current import path; this change does not widen
its scope. The scientific evidence is limited to numerical and contract equivalence on fixed synthetic inputs; it does not mean that clustering results on real data
have biological validation.
