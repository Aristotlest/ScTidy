# Trajectory input

`sc_trajectory_input` provides independent cell sampling and count-source filtering for downstream trajectory methods. It performs no trajectory inference, normalization, plotting, or file I/O.

```python
from sctidy.trajectory.inputs import prepare_trajectory_input

result = prepare_trajectory_input(
    adata,
    source='layer:counts',
    groupby='celltype',
    target_cells=6000,
    random_seed=42,
    min_cells_expressed=20,
    min_mean_counts=0.1,
)
```

For Monocle 2, `monocle2_trajectory.run_monocle2_trajectory(adata, source=..., ...)` runs this preparation and the trajectory in one call (see [MONOCLE2_PYTHON_CORE.md](MONOCLE2_PYTHON_CORE.md)).

`source` is an explicit same-axis `X` or `layer:name` source. `raw` is rejected because its feature axis may differ. Counts are validated before any filtering or sampling; they must be finite, non-negative integer-valued, and numeric. Sparse matrices are handled without whole-matrix densification; duplicate coordinates are summed semantically and explicit zeros are not detections.

`downsample_cells` supports global proportional allocation, R-compatible per-group fractions, and balanced per-sample caps. A balanced `target_cells` is a cap per sample, limited by the smallest observed sample, and allocation is stratified within each sample. Balanced sampling does not make samples biological replicates. With neither target nor fraction, `prepare_trajectory_input` keeps all cells.

`rng='numpy'` (default) samples with `numpy.random.default_rng(random_seed)` in first-appearance group order. `rng='r'` reproduces the cell selection of `r_scripts/build_trajectory_input_from_seurat.R` (`downsample_seurat_cells`). It uses R's `set.seed(random_state)` Mersenne-Twister/Rejection stream with `sample.int` (the port shared with `sc_cell_cycle`), and visits groups in R factor-level order. That order is the categorical categories, unused levels included, or otherwise the sorted labels. Strings sort by code point, which matches R in the C locale; other locales may collate mixed case differently. Mixed string/number labels are rejected. Per-sample streams use seed `random_state + i`, where i is the sample-level index. A global target at or above the cell count keeps all cells without drawing. Fewer than two present samples fall back to global sampling with a warning, as in R. For R parity, pass the R defaults explicitly (`random_state=123`, `target_cells=6000`). The record gains `rng='r'`. A legacy-R oracle (`tests/trajectory/test_trajectory_input_r_oracle.py`) covers five cases: global, fraction with numeric labels, balanced, single-sample fallback and an unused level. In each case the selected cells and kept genes are identical to R.

All functions return an independent object of the same kind as the input. Existing metadata categories, raw, layers, embeddings, graphs, and unrelated registry entries are retained. Inherited representations and graphs require reassessment after subsetting. A registered source with `kind` other than `counts` is rejected; an absent registration does not prove counts provenance but is allowed when the source is explicit. The latest sampling configuration is recorded in the h5ad-serializable `uns['sctidy']['sampling']` record, with mode, grouping, requested options, seed, input/output counts, and balanced quota when relevant. Keep-all records `mode='keep-all'` and no performed RNG seed. Filtering is recorded separately in `uns['sctidy']['trajectory_input']`; both are latest-only.
