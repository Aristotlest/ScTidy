# Gene-set score correlation

## Scope

This follows the business contract of R `calculate_seurat_gene_score_correlation`, but the input is AnnData/sctidy_object, and it does not pretend to be a Seurat assay interface. It reuses the existing `ucell_scoring.add_ucell_score` and calls the vendored pyUCell backend once to compute two undirected gene-set scores; the UCell ranking algorithm is not rewritten in this module. The backend is patched to follow R UCell (ranking of zero-value tie blocks, float64 scores; see [UCELL_SCORING.md](UCELL_SCORING.md)). Computation and plotting are separate, the input object is not changed, and no results are saved automatically.

This module uses Spearman by default and also supports Pearson. It can compute separately for each value of one metadata column (for example celltype), and can compute sample means and cross-sample correlation from a sample column. There is no network construction, pairwise screening of all gene sets, condition difference or repeated-measures model.

## Usage

Run from the project root or after installing scTidy. It uses the existing anndata, NumPy, pandas, SciPy, pyUCell and plotnine; there are no new dependencies.

```python
from sctidy.stats.gene_score_correlation import calculate_gene_score_correlation
from sctidy.stats.gene_score_correlation_plotting import plot_gene_score_correlation

result = calculate_gene_score_correlation(
    adata,
    gene_vec1=['CD3D', 'CD3E', 'TRAC'],
    gene_vec2=['IL7R', 'CCR7', 'TCF7'],
    score_names=['T_cell', 'Naive_T'],
    source='layer:counts',
    groupby='celltype',
    sample_column='sample_id',
    correlation_method='spearman',
    max_rank=1500,
)
cell_table = result['correlation']
sample_table = result['sample_correlation']
cell_plot = plot_gene_score_correlation(result, plot_n_columns=2)
sample_plot = plot_gene_score_correlation(result, sample_level=True, plot_n_columns=2)
```

Gene IDs must match the feature IDs of the selected expression source; SYMBOL/Ensembl are not converted automatically.
`source` uses the existing `'X'`, `'raw'` or `'layer:<key>'`; it is not an assay. The default X is suitable only for a finite non-negative matrix; if X is already centered, explicitly choose a counts or non-negative lognorm layer. raw uses its own feature axis. `max_rank` is capped automatically at the number of genes in the selected source. If the gene-set size and cutoff give an invalid denominator for the U statistic, the existing adapter raises an explicit error and returns no fake scores.

You can use the thin facade `obj.calculate_gene_score_correlation(...)` directly; it returns the same result contract. With the existing pipeline compiler enabled, you can use `adata >>> calculate_gene_score_correlation([...], [...], ...)`; no new pipeline framework is needed.

Existing GSVA/UCell or other scores do not need to be recomputed:

```python
from sctidy.stats.gene_score_correlation import correlate_gene_scores
result = correlate_gene_scores(
    score_table,  # one row per cell; contains unique string barcodes, two score columns and metadata
    score_names=['Program_A', 'Program_B'],
    groupby='celltype', sample_column='sample_id',
    correlation_method='pearson',
)
```

Precomputed scores may be negative; score columns must be real numeric. The correlation interface does not re-evaluate the scoring algorithm or the direction of the gene sets.

A complete self-contained synthetic example: [examples/gene_score_correlation_example.py](../examples/gene_score_correlation_example.py). Run it from the project root:

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg \
python -B examples/gene_score_correlation_example.py
```

## Results

Returns a named dict:

- `cell_scores`: barcode, all original metadata and the two score columns. It keeps the original cell order, categorical dtypes, missing values and valid 0 values; the returned ordinary nested metadata is also detached from the input.
- `correlation`: optional grouping columns, `n_cells`, `correlation`, `r_squared`, `p_value`, `reason`.
- `sample_scores`: optional grouping, sample, number of valid paired cells, and the two sample-mean columns; None when sample_column is not given.
- `sample_correlation`: a correlation table with the same structure, using the number of valid samples `n_samples` as the support; None when sample_column is not given.
- `parameters`: method, grouping, sample and score columns. The new scoring entry point also records source, requested/effective max rank, backend and the fixed skip/average semantics.
- `gene_sets`: returned only by the new scoring entry point, with requested, used, missing and overlap. Genes are de-duplicated within each gene set. Missing genes are excluded with a warning. Overlap between the two gene sets is kept with a warning and is not removed silently.

There is no extra ok/status column. For successful results reason is None. With fewer than 3 finite pairs, or when one score is constant, the statistics are NA and reason explains why.

## How to read the statistics and plots

- Correlation and sample means use only the same set of cells where both columns are finite; NaN/inf are not filled with 0. A sample with no valid pairs has an NA mean and keeps n_cells=0.
- Cells with a missing group/sample stay in the full table and are excluded only from the matching summaries, with a warning. No summary rows are created for categorical levels that are not observed.
- Each sample mean has equal weight and is not weighted by cell number; imbalanced cell numbers between samples within a celltype do not become sample weights automatically.
- Sample means are computed with R's `mean()` algorithm (sequential long-double accumulation followed by one correction), so exact ties (identical sample means) produced by discrete UCell scores are kept in the Spearman sample correlation the same way as in R. The row order of `sample_scores` is the same as R: first by the grouping columns, then by the sample column, nested in order of first appearance among valid cells.
- R oracle (`tests/pp/test_ucell_r_oracle.py`, with UCell 2.18.0 in the reference R 4.6.2 environment): cell scores, sample means, and cell-level and sample-level correlation/r²/p all agree (scores 1e-12, correlation tables 1e-9).
- The cell-level p is only a nominal descriptive test and is not evidence from independent biological replicates. Sample-level interpretation requires sample_column to correspond to a suitable independent biological unit; repeated patients/paired measurements need an appropriate separate model.
- Spearman uses average ties and SciPy's asymptotic t approximation for p, which is close to the business contract of R `cor.test(..., exact=FALSE)`. Be careful with p for small samples; no full point-by-point equivalence with R/UCell is claimed. p_value is the two-sided raw p, with no automatic multiple-testing correction.
- `r_squared` is always the Pearson r² of the same set of observations, that is the R² of a simple linear fit with intercept; it **is not Spearman rho²**. Spearman plots show rho+p; Pearson plots show R²+p; the raw table keeps the signed correlation.
- Grey points are cells or sample means. The red line is only a visual linear trend without a confidence band; it is not a Spearman model. Groups where the statistic is undefined are labelled NA and get no fitted line. Plotting reads the existing statistics and does not recompute scores or correlation tests.
- Overlapping genes, shared expression rankings and mixing of cell populations can all create correlation by themselves; correlation does not mean causation.

## Validation limits

The synthetic targeted tests cover dense/CSR/CSC, layer/raw, a single-call comparison with official pyUCell, SciPy values and an independent check of the rank definition, missing pairs, valid 0, different cell numbers per sample, constant/empty results, unchanged nested metadata, the facade, `>>>` and actual plotting.
No real research data was run, and the R UCell end-to-end reference was not rerun; this is not a full project suite or a full-platform release validation.
