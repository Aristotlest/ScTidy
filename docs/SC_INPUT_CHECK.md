# Basic input check

This is item 1 of the basic workflow. Its only job is a read-only, problem-oriented structural check of single-cell input. It does not do annotation, QC, doublet detection, filtering, species inference, ID conversion or downstream analysis.

## Interface and issue table

```python
check_sc_input(data, *, source=None, sample_column=None, library_column=None,
               gene_symbol_column=None, species=None, cell_calling='unknown')
```

`data` can be a native `anndata.AnnData` or a `sctidy_object`. It returns a native `pandas.DataFrame` with exactly these columns:

| Column | Meaning |
|---|---|
| `severity` | `error`, `warning` or `info` |
| `check` | a stable check name |
| `message` | a short reason and count; no barcodes or large lists |
| `n_affected` | the quantifiable number affected; when unknown it is `NA` of pandas nullable `Int64`, not 0 |

Checks without problems produce no success rows. An empty table only means this function found no problems; it does not mean the input passed, and it does not mean it is ready for downstream steps. The function does not print, does not call `warnings.warn`, and does not save problems into the input object. `sc_input.check_sc_input` is an alias of the same function; `sctidy_object.check_sc_input` forwards through a local import.

## Source and matrix

`source` can only be `X`, `layer:<name>` or `raw`. When omitted, only `uns['sctidy']['defaults']['source']` is read; if that is missing or broken, a problem is reported, and `X`, a counts layer or a file name is never guessed. An explicit source can be checked even without a registry, but provenance gives an unknown warning. `kind='counts'` in the registry is only an upstream declaration of source, not proof of scientific truth; a matrix that looks like integers or a layer named `counts` does not change this. A registered non-counts source (for example `log_normalized`) is reported as an error and is not registered automatically.

Only in-memory NumPy and SciPy sparse matrices are supported. Backed objects get an explicit error, and the matrix is never read or loaded. lazy/Dask/other matrices are reported as unsupported, and there is never an implicit `np.asarray` or triggered computation. For sparse matrices, a COO copy is made first to check the original stored entries; the copy is then converted to CSR, duplicates are merged, and it is checked again. There is no densifying and no modification of the input. It checks for finite, non-negative real counts that are not bool/complex/string; integer-valued floats are valid, and zero is valid. It does not compute total counts, numbers of detected genes or proportions, and does not remove cells.

Observation IDs and the feature IDs of the selected source must be unique, non-empty, non-missing strings; empty axes and shape mismatches are checked. `raw` uses `raw.var`/`raw.var_names` and may have a different feature axis from `adata.var`. obs metadata column names are also checked to be valid and unique. Explicit sample/library/symbol columns that are missing, or with missing, blank or invalid values, are reported as errors. Numeric identity values are allowed and are not changed. When sample/library are not given, only info is reported; `orig.ident`, sample, library and donor are never guessed to be the same identity. A missing library only gives a hint that capture-based doublet checks need more information.

`species` accepts only `human`, `mouse` or `None`; None gives an unknown info. When `gene_symbol_column` is not given, `var_names` are not guessed to be SYMBOL; when it is given, only the selected var column is checked, and duplicate symbols are valid. `cell_calling` accepts only `unknown`, `filtered` or `raw_droplets`: unknown gives info, raw droplets gives a warning, and filtered only records the caller's declaration without verifying it.

## Synthetic call

The example below builds its input fully and linearly and does not read real research data:

```python
import anndata as ad
import numpy as np
import pandas as pd
from sctidy.io.input_checks import check_sc_input

X = np.array([[3, 0, 1], [0, 2, 0]], dtype=float)
adata = ad.AnnData(
    X=X,
    obs=pd.DataFrame(
        {'sample_id': ['s1', 's2'], 'library_id': ['lib1', 'lib1']},
        index=['cell-1', 'cell-2'],
    ),
    var=pd.DataFrame(
        {'symbol': ['GeneA', 'GeneB', 'GeneC']},
        index=['feature-1', 'feature-2', 'feature-3'],
    ),
)
adata.layers['counts'] = X.copy()
adata.uns['sctidy'] = {
    'sources': {
        'layer:counts': {'kind': 'counts'},
    },
    'defaults': {'source': 'layer:counts'},
}
issues = check_sc_input(
    adata,
    sample_column='sample_id',
    library_column='library_id',
    gene_symbol_column='symbol',
    species='human',
    cell_calling='filtered',
)
print(issues)
```

After the check, `adata.obs`, `adata.var`, `adata.X`, layers, raw, obsm, obsp and uns all keep their content from before the call. Later QC, annotation and doublet steps need a separate scope confirmation.

For the related object and import contracts see [OBJECT_IMPORT.md](OBJECT_IMPORT.md); the public API index is in [API_REFERENCE.md](API_REFERENCE.md).
