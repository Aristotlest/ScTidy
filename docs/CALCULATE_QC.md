# calculate_qc: per-cell counts QC only

There is also an R pattern entry point `add_qc_metrics(data, *, source, species='human', mitochondrial_column='pct_mt', hemoglobin_column='pct_hb', ribosomal_column='pct_rb', preserve_existing_mitochondrial=False, overwrite=True, inplace=False)`. It computes percentages on an explicit counts source from case-sensitive gene-name patterns for human (`^MT-`) / mouse (`^mt-`), and does not use the feature flags described below. A zero total returns NaN. `preserve_existing_mitochondrial=True` keeps an existing mt column and excludes it from the overwrite collision check. With the False overwrite policy only the columns actually written are checked; the input is unchanged by default. No file is saved. R `run_qc_report.R` does not compute these percentages; it only reads existing metadata columns. Its Python counterparts `sc_qc_filter.preview_qc_mad/filter_qc_mad/run_qc_report` (see [FILTER_QC.md](FILTER_QC.md#r-run_qc_reportr-entry-point)) use the `pct_mt` and other columns written by this function directly.

Contract for basic item 3, calculate_qc. This page describes only calculate_qc and does not cover the separate, later filter_qc; for filter_qc/MAD see [FILTER_QC.md](FILTER_QC.md).

```text
calculate_qc(data, *, source, overwrite=False, inplace=False)
obj.calculate_qc(*, source, overwrite=False, inplace=False)
```

The new module `sc_qc` accepts AnnData or sctidy_object and returns the same type. By default it returns a complete independent copy; an explicit inplace=True returns the same object. Options accept only Python bool. source is required and must be X, layer:<key> or raw. It does not search for counts, does not infer the source and does not change the default source. Backed/lazy objects and in-place views are rejected (a view can be copied in the default mode). An empty cell axis or selected feature axis is rejected. All ordinary validation and candidate construction happen before committing. There is no promise of transactional rollback for out-of-memory, concurrency or malicious custom objects.

## Output and missing values

Only eight obs columns are written: int64 `nCount_{assay}`, `nFeature_{assay}`; float64 `pct_mt/pct_rb/pct_hb` and `pct_mt_unknown/pct_rb_unknown/pct_hb_unknown`. `{assay}` is `RNA` (single-cell, default) or `Spatial`. `Spatial` is used only when `uns['sctidy']['assay'] == 'Spatial'` (written by the spatial readers and by Seurat imports whose assay is named Spatial); in all other cases it is `RNA`. It is not inferred from the data shape. There is no `qc:` prefix, status or per-feature QC. Non-output metadata, old qc: columns, matrices/raw/layers/graphs stay unchanged. In-place mode does not replace any matrix reference. The default copy isolates ordinary nested obs/var/raw.var, uns and native slots (including categories and NA). A full copy of a large object costs memory; there is no general isolation guarantee for arbitrary custom objects.

The var of the selected source must contain qc_mt/qc_ribo/qc_hb. For raw only raw.var is checked; the main var is not used to fill in or reorder it. If columns are missing, annotate that feature axis first. Flags may be bool or numeric 0/1/NA; strings, complex, inf and other numbers are not accepted. NA must not be treated as 0.

- nCount_{assay} = sum of all counts per cell; nFeature_{assay} = number of features with positive counts after merging duplicate sparse entries and removing stored zeros.
- pct_{set} = 100 * sum(counts[flag == 1]) / nCount_{assay} (set: mt, rb (qc_ribo), hb).
- pct_{set}_unknown = 100 * sum(counts[isNA(flag)]) / nCount_{assay}.
- Partial NA: the confirmed-member percentage is a lower bound of the true set percentage; it does not assume the set is complete. If some members are known but a cell expresses only unknown features, the confirmed percentage is 0 and unknown is 100.
- An entire class all NA: the confirmed percentage is NA; with a non-zero total, unknown is 100. A fully known empty set: both percentages are 0.
- nCount_{assay}=0: all six percentages are NA and nFeature_{assay}=0. Percentages are on 0–100, not 0–1.

Reuses sample_analysis._counts: it accepts only finite non-negative integer values (not bool/complex), with a conservative upper limit that the total of all stored values does not exceed int64 max. CSR/CSC/sparse arrays are supported. sum_duplicates/eliminate_zeros run only on an independent copy of the counts; there is no full todense and the source storage is not modified.

## Registry and overwriting

`uns['sctidy']['qc']` is a latest-only dict. It records source, declared_kind, metric_version, the known/unknown/member feature counts of each set, the flag columns, the formulas and the partial interpretation. It does not store mapping tables/DataFrames or unsupported None values. If any output column or a qc record already exists, overwrite=True is required; a non-dict namespace is rejected even when overwriting. Overwriting replaces only the eight columns and the qc record; other uns/sources/defaults and the old qc: namespace are all kept.

root/sources/defaults/registry entries must be structurally valid. A selected registry kind other than counts/unknown is rejected. A missing or unknown kind allows an explicit source and issues one UserWarning: the numeric check does not prove raw counts. declared_kind='unknown' is recorded; no registry entry or source is invented.

## Directly runnable synthetic linear example

Only the real internal annotation database is used as a reference; the expression is fully synthetic. No fake paths are read, and no analysis results are saved. annotate_sc_features annotates only the main var; if raw has its own axis, prepare flags for that axis first.

```python
import numpy as np
import pandas as pd
from sctidy.object_io import create_sc_object
from sctidy.sc_features import annotate_sc_features
from sctidy.sc_qc import calculate_qc

# TP53 / MT-CYB / an explicitly unknown ID; the counts below are not research data.
obj = create_sc_object(
    np.array([[2, 3, 5], [0, 0, 4], [0, 0, 0]], dtype=np.int64),
    obs_ids=['synthetic_c1', 'synthetic_c2', 'synthetic_zero'],
    feature_ids=['TP53', 'MT-CYB', 'SCTIDY_UNKNOWN_FEATURE'],
    obs=pd.DataFrame(index=['synthetic_c1', 'synthetic_c2', 'synthetic_zero']),
    var=pd.DataFrame(index=['TP53', 'MT-CYB', 'SCTIDY_UNKNOWN_FEATURE']),
)
annotated = annotate_sc_features(obj, species='human', from_type='SYMBOL')
qc = calculate_qc(annotated, source='X')
assert qc.meta.nCount_RNA.tolist() == [10, 4, 0]
assert qc.meta.nFeature_RNA.tolist() == [3, 1, 0]
np.testing.assert_allclose(qc.meta.pct_mt, [30., 0., np.nan], equal_nan=True)
np.testing.assert_allclose(qc.meta.pct_mt_unknown, [50., 100., np.nan], equal_nan=True)
assert 'nCount_RNA' not in annotated.meta
# Same implementation, wrapper style (starting from annotated, which has no QC written)
qc_wrapper = annotated.calculate_qc(source='X')
pd.testing.assert_frame_equal(qc.meta, qc_wrapper.meta)
```

The Scanpy version `scanpy_workflow.calculate_scanpy_qc` (formerly `calculate_qc`, renamed to avoid clashing with this function) keeps its bool/nonmissing qc_vars, percent_top, copy and qc: output, and its per-feature scope. It differs from this missing-aware eight-column interface. calculate_qc itself does not implement preview_qc, MAD, plotting, percent_top, saving or filtering; filtering is handled by the separate filter_qc API. The two are not aliases of each other.
