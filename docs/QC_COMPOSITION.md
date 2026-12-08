# Composed cell and feature QC

`sc_qc.calculate_qc_metrics(data, *, source, overwrite=False, inplace=False)` composes the existing cell-QC and gene-QC operations. `sctidy_object.calculate_qc_metrics` provides the wrapper API. `calculate_qc` and `calculate_gene_qc` remain independently callable.

`source` is required and uses the existing `X`, `layer:<key>`, or `raw` conventions. Feature QC requires the selected source feature IDs and order to match the main feature axis; in particular, a differently indexed `raw` is rejected. Existing source-kind, annotation, output-collision, and registry validation behavior is retained. Both `qc` and `gene_qc` records are kept alongside unrelated `uns['sctidy']` entries.

The default returns a same-type result on an isolated candidate. The candidate uses the repository's metadata detachment helpers, including `_copy_uns` for nested pandas payloads; `AnnData.copy()` alone is not relied on to isolate nested pandas object cells. `inplace=True` returns the input object by identity. Candidate calculation failures do not mutate the input. Final in-place commit is limited to cell-QC `obs` columns, feature-QC `var` columns, and the two QC registry entries; if a slot setter raises during commit, original `obs`, `var`, and `uns` slot references are restored.

Counts and raw expression are not changed. This API does not annotate features, filter cells/features, flag QC, run doublet detection, normalize, integrate, save, or trigger a larger workflow.
