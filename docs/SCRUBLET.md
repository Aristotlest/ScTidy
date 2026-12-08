# Scrublet tidy adapter

`sc_doublets.run_scrublet` (wrapper `sctidy_object.run_scrublet`) wraps the embedded official Scrublet 0.2.3 scoring closure in `_vendor/scrublet/` without replacing simulation, preprocessing, PCA, neighbor scoring or thresholding. Run after explicit QC filtering and before normalization. Declare integer counts with `source='X'`, `'layer:counts'` or `'raw'`, and an independent capture-library `library_column`; sample/donor/batch is not inferred to be a capture.

```python
from sctidy.sc_doublets import run_scrublet, remove_doublets
scored = run_scrublet(adata, source='layer:counts', library_column='capture', random_seed=42)
filtered = remove_doublets(scored, unassessed='keep')
```

Defaults: `n_prin_comps=30`, `n_neighbors=None`, `sim_doublet_ratio=2.0`, `expected_doublet_rate=0.1`, `threshold=None`, `min_cells=30`, `random_seed=42`, `overwrite=False`, `inplace=False`. The expected rate is a fixed prior, not a library-size estimate. Rate and threshold may be mappings covering exactly the observed libraries. `min_cells` gates wrapper eligibility, not upstream gene selection. Small feature spaces can require an explicitly smaller PC count; backend failures propagate rather than silently changing parameters.

Scores and categorical calls are `obs['scrublet_score']` and `obs['scrublet_class']`; configuration, backend defaults, dependency versions, per-library summaries and cell records are under `uns['sctidy']['scrublet']`. Zero-count cells and below-minimum libraries remain unassessed. Official automatic-threshold failure retains finite scores with NA calls; there is no fallback threshold. Removal is separate, with `unassessed='keep'` (default), `'drop'` or `'error'`. Inherited embeddings/graphs are not recomputed. Both operations preserve input by default.

Cells are sorted by ID within each library. Library seeds use SHA256 of the typed label and NumPy SeedSequence, followed by modulo `2**31` for Annoy's signed-int32 seed range. The adapter restores legacy NumPy RNG state around official calls and serializes its own calls; this does not isolate unrelated concurrent users of NumPy's global RNG. Reproducibility remains dependent on installed backend versions/platform.

The default `use_approx_neighbors=True` still uses upstream Annoy 1.17.3 (10 trees, original seed/search settings), compiled from unmodified bundled C++ sources. No external `scrublet` or `annoy` import or distribution metadata is required. Building from source requires a C++ compiler; the private extension must be built before running from a source checkout. An absent extension fails explicitly, not by switching to exact sklearn neighbors. Platform wheels include the extension and source bytes; upstream `-march=native` build flags limit cross-CPU portability. NumPy/SciPy/sklearn remain base dependencies; scikit-image `threshold_minimum` is ported into `_vendor/scrublet/_threshold.py` (BSD licence retained), so scikit-image is no longer required; matplotlib is only used for explicit helper plotting. UMAP/fa2/community/networkx graph/embedding utilities are outside the extracted closure. MIT/Apache-2.0 licenses, original sources, per-file SHA256 and provenance are packaged beside the implementation. Audit `backend` and dependency-version keys retain their meanings; `backend_implementation` identifies the embedded class, and scrublet/annoy versions describe bundled sources, not installed distributions.

The linear synthetic example is [basic_mainline_workflow.ipynb](../examples/basic_mainline_workflow.ipynb). Historical scDblFinder modules/docs are retained but are not the active public scoring API. No real data, plotting, saving or additional workflow is implicitly launched.
