# Exact cell-label transfer

`sc_annotation_transfer.transfer_cell_labels(data, source, *, columns, overwrite=True, unmatched='keep', source_only='error', missing_labels='error', inplace=False, output_column=None, fallback_column=None)` copies explicitly selected `source.obs` labels to `target.obs` by exact shared barcode only. `sctidy_object.transfer_cell_labels(source, ...)` lazily delegates to it. AnnData and sctidy_object may be mixed; result type follows target.

By default the result is independent; `inplace=True` returns the identical target and commits only the completed `obs` frame. `columns` must be a nonempty explicit sequence of unique nonempty strings present in source; `obs_id` is not a label. Existing target columns require `overwrite=True`, which authorizes only selected columns. `source_only='error'` rejects source rows without a target; `'ignore'` excludes them before update. `unmatched='keep'` retains target values, with new-column gaps as NA; `'error'` rejects any unmatched target row. `missing_labels='error'` checks selected labels only on shared source rows; `'propagate'` explicitly permits NA. Zero is a valid label. Existing low-level categorical update behavior retains category levels/ordered state and nullable dtypes where supported.

Empty objects and zero shared barcodes are rejected. IDs use `single_cell._validate` semantics: unique, nonempty strings. Backed objects are unsupported. A target view is allowed only in default-copy mode; inplace view writes are rejected. Feature axes, dimensions and row order may differ. No nearest-neighbor prediction, ID renaming, registry changes, saving or matrix mutation occurs.

Default copying detaches ordinary nested metadata in obs/var/raw.var/uns and aligned DataFrames in obsm/varm/raw.varm, including their attrs, using existing local copy helpers. Raw expression matrices are not rebuilt. This does not promise isolation for malicious/custom deepcopy implementations or resource failures.

```python
from sctidy.annotation.label_transfer import transfer_cell_labels

annotated = transfer_cell_labels(
    target, reference, columns=['cell_type'],
    unmatched='keep', source_only='ignore', missing_labels='error',
)
```
