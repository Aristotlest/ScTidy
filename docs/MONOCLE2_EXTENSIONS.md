# Monocle 2 extensions (scTidy extensions, not Monocle 2 behavior)

The five functions on this page are features that scTidy **adds on top of** the Monocle 2 port. They are kept separate from the ported part:

- The code lives in separate `sctidy/monocle2_ext_*.py` modules (shared helpers are in `sctidy/_monocle2_ext_common.py`).
- They only call ported functions (`fit_monocle2_trajectory`, `build_monocle2_branch_dataset`, `run_monocle2_branch_test`; the sample-level test calls the same edgeR/limma port as `run_bulk_limma`). They do not modify the ported algorithms and do not change the defaults or outputs of the ported functions.
- They have **no R oracle**: Monocle 2 has no matching feature. Tests use only synthetic data with known truth (`tests/_monocle2_ext_synthetic.py`: a negative binomial count tree with two bifurcations, plus a signal-free noise dataset of the same shape).
- `diagnostics['extension']` of each result (`uns[key]['extension']` in AnnData) carries the same statement: this is a scTidy extension; the diagnostic values describe only this run and cannot prove that a biological trajectory exists.

The contract of the ported part is in [MONOCLE2_PYTHON_CORE.md](MONOCLE2_PYTHON_CORE.md).

| Function | Module | Purpose |
|---|---|---|
| `assess_monocle2_trajectory_stability` | `monocle2_ext_stability` | Resampling stability: pseudotime intervals, State agreement, topology agreement |
| `diagnose_monocle2_trajectory` | `monocle2_ext_qc` | Trajectory QC report: DDRTree convergence, topology, local agreement in expression space, stability, per-gene fit failures |
| `add_monocle2_trajectory_to_anndata` | `monocle2_ext_anndata` | Explicitly write trajectory results back to AnnData (does not modify the original object by default) |
| `run_monocle2_beam_all_branch_points` | `monocle2_ext_beam` | Run the ported BEAM at every branch point, optionally in parallel, plus a joint BH across branch points |
| `run_monocle2_sample_pseudotime_test` | `monocle2_ext_sample` | Pseudotime trend test with the biological sample as the replicate unit (pseudobulk limma-voom) |

Every parallel parameter `n_jobs` must be an explicit positive integer, at most the number of visible CPUs; `-1` is not accepted. Parallel runs use joblib loky processes, each limited to 1 BLAS/OpenMP thread. With the same `random_seed`, results do not depend on `n_jobs` (compared element by element in tests). No function saves files automatically.

## Resampling stability

```python
from sctidy.monocle2_trajectory import fit_monocle2_trajectory
from sctidy.monocle2_ext_stability import assess_monocle2_trajectory_stability

ref = fit_monocle2_trajectory(counts, metadata, ordering_genes=genes, min_cells=5, dimensions=3,
                              root_state='3')
stab = assess_monocle2_trajectory_stability(
    counts, metadata, ref, n_resamples=20, cell_fraction=0.8,
    trajectory_kwargs=dict(min_cells=5, dimensions=3), random_seed=0, n_jobs=4)
stab['summary']; stab['cells'].query('flagged')
```

- Each resample draws `round(cell_fraction × n_cells)` cells without replacement; if `gene_fraction < 1`, it also draws that fraction of the reference ordering genes. Then the ported workflow is **rerun in full**.
- `trajectory_kwargs` must repeat the non-default parameters used for the reference trajectory. Ordering genes, IDs, root and seed are set by this function; passing them raises an error.
- Root cell: if the reference root cell is drawn, it is used; otherwise the drawn cell with the smallest reference pseudotime is used. The choice for each run is recorded in `runs.root_policy`.
- With `vary_ddrtree_seed=True` each run uses a new DDRTree seed; with `False` the reference seed is reused.
- Before comparison, the pseudotime of each run is divided by that run's maximum. States are mapped to reference States by majority overlap.
- Outputs:
  - `cells`: number of inclusions, pseudotime quantiles, IQR, SD, State agreement rate, and explicit flags: `insufficient_inclusions`, `unstable_pseudotime` (IQR > `max_pseudotime_iqr`), `unstable_state` (agreement rate < `min_state_agreement`), `flagged`.
  - `runs`: per run Spearman, Kendall, State ARI, number of branch points, DDRTree convergence, failure reason.
  - `pseudotime_samples`: cells × resamples matrix.
  - `summary`, `parameters`, `diagnostics`.
- A single failed run is recorded with its reason and the rest are summarized as usual; if all runs fail an error is raised.
- Interpretation limit: these values show sensitivity to subsets of cells (and genes). They are not confidence intervals for a "true biological ordering".

On synthetic data (6 resamples, `tests/test_monocle2_ext_stability.py`):
- Clean two-bifurcation tree: median Spearman about 0.94, median State ARI about 0.79, 2 branch points recovered in every run.
- Signal-free noise data: median Spearman about 0.05, median State ARI about 0.20, about 99% of cells flagged.

## Trajectory QC report

```python
from sctidy.monocle2_ext_qc import diagnose_monocle2_trajectory

qc = diagnose_monocle2_trajectory(ref, stability=stab, gene_tests={'beam': beam['statistics']})
qc['checks']; qc['flags']
```

Each row of `checks` contains check, value, threshold, flagged and note; rows where `flagged` is NA are for reference only. Checks:

- **DDRTree**: `converged` (flagged when stopped by max_iter), number of iterations, relative objective change in the last step.
- **Topology**: number of States, number of branch points, number of terminal nodes, smallest State size (flagged when below `min_state_cells`).
- **Projection error**: fraction of cells above median + k × 1.4826 MAD. Diagnostic only; no cells are removed.
- **Expression space** (uses the trajectory's own preprocessed ordering-gene expression, Euclidean kNN with cells as points, independent of the DDRTree embedding):
  - number of connected components of the kNN graph;
  - mean fraction of neighbors in the same State;
  - median of |pseudotime − neighbor median| / pseudotime range;
  - State silhouette.
- **Stability** (when `stability` is given): median Spearman, fraction of runs with matching branch-point count, ARI, fraction of flagged cells, number of failed resamples.
- **Per-gene fit failures** (when `gene_tests` is given): reads the `status` column first (non-`OK` counts as failure), otherwise NaN `p_value`; when a `reason` column exists, counts by reason.

All thresholds are adjustable screening thresholds, not calibrated decision lines. This function does not filter or refit anything. A result that has only an ordering and no DDRTree skips the DDRTree and expression-space checks, and those rows are marked `not_available`.

## Explicit write-back to AnnData

```python
from sctidy.monocle2_ext_anndata import add_monocle2_trajectory_to_anndata

adata2 = add_monocle2_trajectory_to_anndata(adata, ref, key_added='monocle2', stability=stab)
```

Keys written:

- `obs['<key>_pseudotime']`, `obs['<key>_State']`, `obs['<key>_branch']` (the last two are categorical).
- When `stability` is given, also `obs['<key>_stability_flagged']` (nullable boolean) and `obs['<key>_pseudotime_iqr']`.
- `obsm['X_<key>']`: DDRTree coordinates; column names are recorded in `uns[key]['coordinate_axes']`.
- `uns[key]`: principal nodes/edges tables, root, terminal and branch node IDs, and the extension statement.

Behavior:

- Default `inplace=False` returns a copy; `inplace=True` modifies and returns the original object. sctidy_object is also accepted.
- Cells not in the trajectory get NaN or missing values.
- No key that is already in use is overwritten; choose a new `key_added`.
- The trajectory is not recomputed.
- The written object can be saved with `write_h5ad` and read back (covered by tests).

## BEAM at multiple branch points

```python
from sctidy.monocle2_ext_beam import run_monocle2_beam_all_branch_points

beam = run_monocle2_beam_all_branch_points(ref, counts, dispersion_function=disp, n_jobs=2)
beam['branch_points']; beam['statistics']
```

- Monocle 2 BEAM tests only one `branch_point` per call. By default this function calls the unchanged ported function once for each branch point in `trajectory_graph['principal_branch_nodes']`; a subset can be given with `branch_points`.
- The `p_value` and `fdr` (monocle's single-call BH) of each branch point are **identical element by element** to calling the ported function on its own (covered by tests).
- New column `fdr_all_branch_points`: one joint BH over all finite p values from all branch points; genes whose fit failed stay NaN.
- The `branch_points` summary table gives, for each branch point, the status, failure reason, ordinal, branch labels, number of cells after duplication, number of genes and number of fit failures.
- A failure at one branch point is recorded and the rest run as usual; if all fail an error is raised.
- The ported BEAM requires the trajectory root to be on a leaf node of the root State (it does not re-root), so the trajectory should be rooted with `root_state`, not an arbitrary `root_cell`.
- On the synthetic tree, the top genes at the two branch points fall in the known A/B program and B1/B2 program respectively.

## Sample-level pseudotime trend test

```python
from sctidy.monocle2_ext_sample import run_monocle2_sample_pseudotime_test

res = run_monocle2_sample_pseudotime_test(ref, counts, metadata, sample_column='donor',
                                          states=['1', '3'], n_bins=5, spline_df=3)
res['statistics'].sort_values('p_value'); res['units'].query('~included')
```

The Monocle 2 pseudotime test treats each cell as an independent observation. Cells from the same sample are not independent, so those p values describe cells, not biological replicates. This function uses the sample as the replicate unit instead:

1. Split into `n_bins` intervals by pseudotime quantiles of all cells used;
2. For each (sample, interval) unit, sum the raw counts to get a pseudobulk;
3. Apply filterByExpr to the units (`group` is the interval; with a condition, condition × interval), TMM and voom (limma 4.0 adaptive span), using the same port as `run_bulk_limma`;
4. The design matrix has one fixed effect per sample plus a natural spline `ns(df=spline_df)` (R `splines::ns`) of the unit mean pseudotime, i.e. the time-course design with subjects from the limma User's Guide;
5. Jointly test the spline columns with the eBayes moderated F statistic, then apply BH within the kept genes.

- `trajectory` can be a trajectory result (restrict States with `states`, for example one lineage) or a pseudotime Series indexed by barcode. A branched trajectory should be restricted to one lineage: pseudotime of different branches is not comparable.
- `counts` must be raw integer counts (a genes × cells DataFrame, or a sparse matrix with `gene_ids`/`cell_ids`); only cells in the trajectory are used, and `metadata` must contain these cells.
- Units with fewer than `min_cells_per_unit` cells are excluded first; then samples with fewer than `min_units_per_sample` kept units are excluded as a whole. The `units` table records `included` and `reason` per unit. At least 2 samples are needed.
- When a sample-level `condition_column` is given, condition × spline interaction columns are added and only the interaction columns are tested. H0 is that the trend shape is the same in all conditions; the condition main effect is absorbed by the sample fixed effects. The reference level is the first level after sorting, and each level needs at least 2 samples. The condition must be constant within a sample.
- `statistics` has one row per gene: `passed_filter`, `ave_expr`, `f_statistic` (limma `F`), `p_value`, `fdr`, and a shift-invariant effect size. Without a condition it is `trend_range_log2`, the maximum minus the minimum of the fitted log2-CPM trend over the observed pseudotime range; with a condition it is `trend_difference_range_log2_<level>`, the range of the trend difference of that level relative to the reference level. Filtered genes are NaN.
- `diagnostics['biological_replicates']` is True and records the number of samples, number of units, residual degrees of freedom, `df_prior` and the model assumption.

Synthetic-data calibration (`tests/test_monocle2_ext_sample.py`): 8 samples, staggered along pseudotime, each with its own gene-level offset, and independent biological noise for each unit; 240 null genes and 60 signal genes. Across 5 seeds:

| Metric | Result |
|---|---|
| Fraction of null genes with p < 0.05 (this function) | 4.2%–7.5% |
| Detection rate of signal genes at BH < 0.05 | 100% |
| Same null genes, naive correlation test treating cells as replicates, fraction with p < 0.05 | 72%–78% |
| Condition interaction: null fraction with p < 0.05 / signal detection rate | 5.0%–7.5% / 90%–95% |

Model assumption: given the sample effects, the units of the same sample are independent. Sample-specific trend shapes (random slopes) are not modeled. If random slopes exist, the common trend test is anti-conservative: under a synthetic null with an independent random slope per sample (mean 0, SD 0.8), the fraction with p < 0.05 is 20.5%. That case needs a mixed model, which is outside the scope of this function.

## Out of scope

The following are **not implemented**:

- **Random effects / mixed models** (for example sample-specific random slopes, `duplicateCorrelation`): the sample-level test uses only sample fixed effects.
- **Sample awareness in cell-level tests**: the ported functions (BEAM, `run_monocle2_differential_gene_test` and others) still use the cell as the unit, and `diagnostics['biological_replicates']` is False; sample-level inference is provided only by `run_monocle2_sample_pseudotime_test`.
- **Automatic outlier filtering**: cells are only flagged, not removed.
- **Caching or resuming from checkpoints**: conflicts with the principle of not saving automatically by default.
- **Batch-aware pseudotime**: this would be a new method.
- **Extra Wald, permutation or alternative FDR schemes**.
