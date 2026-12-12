# Split by sample (7.2)

```python
from sctidy.qc.sample_split import split_by_sample
items = split_by_sample(parent, sample_column='sample', missing='error')
sample_b = items[0]
sample_a = items[1]
labels = [item.obs['sample'].iloc[0] for item in items]
# sctidy_object: items = obj.split_by_sample(sample_column='sample')
# labels = [item.adata.obs['sample'].iloc[0] for item in items]
```

Returns a real Python list. AnnData input gives AnnData elements; wrapper input gives sctidy_object elements of the same class. Items are ordered by first appearance of each sample. Each child object keeps the parent's cell order, the original sample column, all metadata and unused categorical levels. Categories that do not occur produce no object. X, layers, the raw object's own feature axis, sliced obsm/varm and the exactly induced obsp are kept.

Signature `split_by_sample(data, *, sample_column, missing='error')`. You must give the name of an existing obs column. Only missing='error' is supported. Missing values, blank labels, bool, non-finite numbers and unsupported types raise an error; empty input raises an error. Strings and finite real numbers are grouped by their actual Python scalar type and value, so 1, 1.0 and '1' are not merged. Type conversions that pandas made before the call cannot be undone. Views return independent in-memory objects. Backed objects are rejected explicitly; call to_memory() yourself first.

Each result is isolated from the parent and from its siblings, including ordinary nested metadata, pandas object cells, raw.var, varm and the registry in uns. Side effects of deepcopy on arbitrary custom objects are not covered by this isolation guarantee. There is no inplace mode, no writing to disk, no renaming, no QC, no normalization and no clustering. Each successful call issues one warning: inherited embeddings still carry the global context of the integrated parent. They must not be treated as undoing Harmony or as an independent recomputation. Induced graphs and inherited uns results must be re-evaluated; the function does not certify that they are valid for within-sample analysis.

A complete small synthetic example is in `examples/split_by_sample_workflow.ipynb`. 7.3 is not implemented.

## R split_seurat_by_ident composition

```python
from sctidy.qc.sample_split import split_by_ident, rename_cells_to_barcode, remove_cell_prefix
samples = split_by_ident(parent, source='layer:counts', identity_column='sample_id', species='human',
                         keep_metadata_columns=['celltype'])
# {'S1': AnnData, 'S2': AnnData, ...}; sctidy_object: obj.split_by_ident(source='layer:counts')
```

This entry point reproduces `r_scripts/split_seurat_by_ident.R` with `run_qc = FALSE` (default) and `run_qc = TRUE`. It is separate from `split_by_sample` and does not change that function's semantics.

- Labels are converted the way R's `as.character` does: integers and integral floats become strings such as `'1'`, so `1` and `'1'` fall into the same sample. Missing or blank labels raise an error. Samples keep their order of first appearance, and the result is a dict whose keys are the sample labels.
- `obs` must already contain `orig_ident` (R `orig.ident`, as named by the Seurat import), `nCount_RNA` and `nFeature_RNA`, as R requires. `identity_column` defaults to `sample_id`; `orig_ident` is never copied to `sample_id`. Columns in `keep_metadata_columns` must exist in the input.
- Each sample goes through four steps in order:
  1. Subset, keeping the parent's cell order.
  2. Rename cells with `rename_cells_to_barcode`.
  3. Compute `pct_mt`, `pct_hb` and `pct_rb` with `sc_qc.add_qc_metrics(source=...)`.
  4. With `run_qc=True`, filter the sample (see below).
  5. Set `sample` to the sample label, then crop `obs` to `orig_ident, nCount_RNA, nFeature_RNA, pct_mt` plus `keep_metadata_columns`. As in R, `sample`, `pct_hb` and `pct_rb` are dropped unless they are listed explicitly.
- `preserve_existing_mitochondrial=True` keeps an existing `pct_mt`, which must already be in percentage units.
- If the active identities column is not among the output columns, the function raises an error.
- `run_qc=True` applies the filter of R `run_qc_report(batch_column = NULL)` to each sample through `sc_qc_filter.filter_qc(method='mad', min_cells=1, missing='drop')`: per-sample median ± `n_mads` × 1.4826 × MAD (scuttle `isOutlier`), `log10(x + 1)` for `log_columns`, inclusive bounds, and a missing metric (for example `pct_mt` of a zero-count cell) removes the cell. Defaults follow R: `qc_columns=('nFeature_RNA','nCount_RNA','pct_mt')`, `n_mads=4`, `directions=('both','both','higher')` (a single direction is recycled), `log_columns=('nFeature_RNA','nCount_RNA')`. QC runs before the metadata crop, so `pct_rb`/`pct_hb` can be QC columns. A sample left with no cells raises "QC filtering removed all cells from at least one sample." `return_qc_report=True` returns `{'objects': {...}, 'qc_reports': {sample: filter_qc report}}` (reports `None` without QC). The R report's preview printing, plots and file saving (`save_qc_plot`, `save_qc_table`, `qc_output_directory`) are not composed; use `sc_qc_plotting` explicitly. The R argument `remove_prefix`, which R itself has deprecated, is not provided.
- `rename_cells_to_barcode` extracts the barcode with `(?:^|_)([ACGT]+-[0-9]+)$`. Names that do not match, or barcodes that are duplicated within the object, raise an error, and no cells are removed. Barcodes may repeat across samples, which is why the split must happen first.
- `remove_cell_prefix` with `prefix=None` removes each cell's own `^<identity>_+`. With an explicit `prefix` it removes `^<prefix>_*` from every cell. The R original has a defect in the explicit-prefix mode: it builds only one pattern but indexes `patterns[[cell]]`, so any object with more than one cell fails with "subscript out of bounds". Python follows the documented intent instead of reproducing that crash.
- Difference from R: Seurat `PercentageFeatureSet` divides by the stored `nCount_<assay>`, whereas Python divides by the actual totals of the `source` counts. The two agree when nCount is current.
- Embeddings and graphs keep the parent's global context, and one warning is issued per call. The function does not mutate its input or write to disk.
- R oracle: `tests/qc/test_split_by_ident_r_oracle.py` runs in the legacy R environment and covers:
  - orig.ident (Python `orig_ident`) with kept columns;
  - numeric identities with `pct_mt` preserved;
  - `run_qc = TRUE` with defaults, with custom columns/`nmads`/directions (including `pct_rb`), and with a recycled scalar direction and no log columns; cell sets per sample are identical and QC removes cells in every case;
  - the barcode and identity-prefix helpers;
  - duplicated and unmatched barcodes.

  Sample order, cell names, column order and categorical values are identical to R, and percentages agree within rtol 1e-14.
