# Regulon condition response and elastic net

Two separate, optional auxiliary analysis entry points. They do not change the existing HC + pseudotime candidate grading. Condition responses do not enter Tier1 automatically, and selection by elastic net does not replace HC/PT evidence.

The business contract follows `r_scripts/analyze_pyscenic_conditions.R` and `select_pyscenic_elastic_net.R`. Python reuses the existing AUC validation, SciPy/NumPy and scikit-learn, and does not call R at runtime. Elastic net defaults to `backend='sklearn'`; `backend='glmnet'` uses `_glmnet_binomial` to reproduce R's cv.glmnet path (see "glmnet backend" below).

## Input and shared conventions

- `auc`: a continuous raw AUC DataFrame of cells × regulons, not a z-score, binary activity or expression matrix. Regulon names (including (+)/(-)) are kept as they are.
- `metadata`: a barcode-indexed DataFrame. It must have exactly the same unique, non-empty string cell IDs as the AUC. The AUC is aligned to metadata automatically, and metadata is not modified. celltype/sample labels are non-missing, non-empty strings; unused categorical levels do not create fake groups.
- A single result table stays a DataFrame, and multiple results are a named dict; there is no implicit file saving or writing to the input.
- No new dependencies; the backend used in tests is scikit-learn 1.7.1.

## 1. Four-condition response

```python
from sctidy.regulon.conditions import analyze_pyscenic_conditions

conditions = analyze_pyscenic_conditions(
    auc, metadata,
    sample_design=sample_design,
    genotype_levels=['reference', 'comparison'],
    treatment_levels=['baseline', 'target'],
    cell_type_column='celltype',
    sample_column='sample_id',
    min_cells_per_sample_group=1,
    module_table=hc_result,  # optional; the analyze_pyscenic_modules result (dict or its df)
)
response = conditions['response_df']
sample_auc = conditions['sample_df']
module_response = conditions['module_summary']
```

`sample_design` must have exactly four rows and only the three columns `sample_id`, `genotype` and `treatment`, covering the explicitly given 2×2 combinations, with one sample per condition. Sample IDs are not parsed or guessed. The order of levels determines the direction, regardless of the row order of the design table or alphabetical order; separators inside strings are not used to build combination keys.

`sample_df` covers every regulon × observed celltype × the four design samples, including design samples with no input cells at all. `cond_n_cells` is the total number of cells, and `cond_n_valid` is the non-missing support for that regulon. Means ignore NA but keep valid 0. Below `min_cells_per_sample_group` the mean is NA, not zero. Inf/negative values in the AUC raise an error. Input samples may be a subset of the design but must not include samples outside the design.

`response_df` keeps all regulon × celltype rows and lists the four condition means and:

- `cond_reference_treatment_delta = reference target − reference baseline`
- `cond_comparison_treatment_delta = comparison target − comparison baseline`
- `cond_response_difference = comparison delta − reference delta`

If any required comparison term is missing, the related difference is NA, and there are three `cond_*_comparable` flags. There are no cell p values, proportions, logFC or CI. The difference of differences is only an arithmetic response difference, **not an interaction test**. This is a descriptive design with one sample per condition and no biological replicates; it does not support inference models with multiple replicates.

The optional `module_table` accepts `regulon`, `module` and `hc_tree_eligible` from the native HC long table (corresponding to R `module_result$modules$hc_eligible`); a separate mapping table may also name the column `hc_module` explicitly. The module/tree eligibility of each regulon must be consistent; repeated group rows for the same regulon are collapsed only if their assignments agree. As in R, `hc_tree_eligible` may be a nullable boolean, and NA counts as not eligible; an eligible regulon with NA `hc_module` does not enter the module summary (no error). `hc_module` must be a positive integer or NA (R's `as.integer` truncation is not reproduced; non-integers raise an error). The output mapping columns are `hc_module` (Int64) and `hc_tree_eligible` (boolean; NA for regulons not in the table). This is not hc_main_eligible, and it is not used to remove response rows.

The denominator of `module_summary` is all tree-eligible module members; the denominator is not reduced even when a member is not in the current AUC or cannot be compared. The comparable fraction, mean/median difference and positive/negative/zero counts are given separately. Positive and negative fractions use the comparable members as denominator; with no comparable members they are NA. This is a summary of member consistency, not an independent-sample test. When no modules are passed, the module table is empty.

Row order matches R: `sample_df` is ordered by sample (design-table row order) → cell group → regulon (AUC column order); `response_df` by cell group → regulon; `module_summary` by module number ascending → cell group → contrast (`reference_treatment`, `comparison_treatment`, `response_difference`). The cell group order is the same as R `.psm_group_levels`: for categorical, the order of observed categories (unused removed); otherwise order of first appearance along AUC rows (cells). The output `cell_group` keeps the dtype of the metadata column.

The keys of `diagnostics` and `settings` match the R lists (including `group_levels`, `group_counts`, `sample_coverage` (with `cond_n_groups_with_cells`), `observed_input_samples` (code-point order, equal to the R C locale), `missing_design_samples`, `condition_sample_ids`, `response_contrasts`, `contrast_labels`, `module_result_supplied` and so on). Because the native interface fixes a cells × regulons DataFrame and an exact barcode policy, `annotation_source='cell_metadata'`, `auc_orientation='cells_by_regulons'`, `n_cells_unmatched=0` and `n_cells_excluded_missing_annotation=0`.

R oracle (`tests/regulon/test_regulon_conditions_r_oracle.py`, sources the original R script without changes): 3 parameter sets (default; `min_cells_per_sample_group=3` + module table + factor grouping with unused levels; one missing design sample + reversed genotype/treatment levels + threshold 2). They include NA AUC, an all-zero regulon, a rare cell population, different cell orders in AUC and metadata, and shuffled design row order. Row order, strings, integers, logicals and NA positions of `sample_df`/`response_df`/`module_summary` agree item by item, with floating point rtol 1e-10; the 11 R `stop()` branches also raise errors in Python. Not covered: R's partial barcode intersection and removal of cells with missing annotations (scTidy does not provide this behaviour: the native interface uses an exact barcode policy and raises an error), and Seurat object input.

## 2. Elastic net with folds split by sample

```python
from sctidy.regulon.elastic_net import select_pyscenic_elastic_net

enet = select_pyscenic_elastic_net(
    auc, metadata,
    cell_type_column='celltype', sample_column='sample_id',
    alpha=.5, n_folds=3, n_repeats=5,
    cs=(.01, .1, 1., 10.), selection_rule='1se',
    min_selection_frequency=.5, random_seed=123,
)
all_coefficients = enet['df']
candidates = enet['candidates']
fold_assignments = enet['fold_assignments']
```

For each celltype, one one-vs-rest binomial elastic-net selection is run. Each repeat tunes parameters with grouped CV and then refits the coefficients on all input cells. All non-constant regulons enter the model; there is no pre-screening by HC, RSS, condition or PT. Globally constant regulons are kept with coefficient=0, frequency=0 and the reason constant, and are never selected. scikit-learn supports a single non-constant feature, so no columns need to be added artificially for glmnet compatibility.

### glmnet backend (`backend='glmnet'`)

Reproduces the semantics of R `select_pyscenic_elastic_net`. The λ path and CV are driven by `_glmnet_binomial` (clean-room re-implementation of 2026-12-05 from glmnet's help pages and black-box runs of glmnet 5.2; `docs/cleanroom/glmnet/DRIVER_*.md`), and the IRLS + coordinate descent solver for each λ is the clean-room implementation `_glmnet_irls` (written from Friedman, Hastie & Tibshirani 2010 and the glmnet help pages/vignette; glmnet 4.1.10 was used only as a black-box oracle; the current oracle is glmnet 5.2 / R 4.6.2, and the regenerated fixture values are byte-for-byte identical to the 4.1.10 version; the specification, decisions and sources are in `docs/cleanroom/glmnet/`). There is no strong-rule screening; every coefficient takes part in the cycles. The convergence threshold is the absolute quantity `0.5 × thresh × null deviance` (on the normalized weight scale; decision D7: this factor reproduces glmnet's number of coordinate descent rounds in the black-box comparison; the two oracle tests in this repository pass with both factor 1.0 and 0.5, and 0.5 is used per D7):

- Each repeat runs the equivalent of `cv.glmnet(family='binomial', type.measure='deviance', standardize=TRUE)`: the λ path from the full data, each fold fitted along the same path, and the coefficients taken from the full-data fit at the selected λ (on the original AUC scale).
- `selection_rule='1se'`/`'min'` correspond to `lambda.1se`/`lambda.min`. A non-finite λ is reported as a numerical failure and is not replaced silently.
- Class-balance weights are computed once on all cells as R does (`raw_w/mean(raw_w)`) and then subset by fold; this differs from the sklearn backend, which "recomputes weights within the training fold".
- Sample folds follow R: unique samples are shuffled and assigned in rotation, with at most 100 attempts, and both training and test folds must contain both classes. Random numbers use R's default RNG (Mersenne-Twister + Rejection sampling, `sc_cell_cycle._RRandom`) on the same stream after `set.seed(random_seed)`. Cells follow AUC row order and groups follow the R level order (for categorical, the order of observed categories; otherwise first appearance). So with the same input and seed the fold numbers are bit-identical to R. It also means fold numbers change with AUC row order (as in R; the sklearn backend sorts by barcode and is not affected by row order). `random_seed` must be <2**31 (R integer seed).
- With fewer than two non-constant features, `insufficient_nonconstant_features` is reported as in R, and nothing is fitted.
- `cs`, `max_iter` and `tol` belong only to the sklearn backend; passing non-default values with the glmnet backend raises an error directly. R defaults to `nfolds=5`, but this function still defaults to 3; pass it explicitly when you need to match R.
- The `cv_summary` columns are `enet_lambda_choice, enet_lambda, enet_deviance, enet_deviance_sd, enet_nfolds, enet_intercept, enet_reason`; `cv_path` is the deviance for each λ×fold (`enet_lambda` replaces `enet_C`). Failed repeats are reported the same way as in the sklearn backend (R stops directly).

R oracle: `benchmarks/regulon_elastic_net/exporter.R` runs the R function on a synthetic AUC (180 cells, 6 samples, 3 groups, 8 varying regulons + 1 constant) and exports fold numbers and results. `tests/regulon/test_regulon_elastic_net_glmnet_oracle.py` runs end to end with the same seed and compares results after confirming the fold numbers are bit-identical. In the two cases (`lambda.1se` + class balance, `lambda.min` + equal weights), the relative error of the selected λ is ≤1.6e-15, and the selected sets, directions, selection frequencies and non-zero patterns are identical. The maximum absolute difference of the CV deviance is 1.4e-4 and of the SD 4.7e-5; the maximum absolute difference of the repeat coefficients is 4.5e-3 (coefficients are of order 45, about 1e-4 relative), caused by the different convergence precision of the two solvers. These numbers were re-measured after switching to the clean-room solver (2026-11-24; the threshold factors 0.5 and 1.0 give the same results).

### Folds, preprocessing and weights (sklearn backend; the sample_column requirement is the same for both backends)

- A valid sample_column must be used, explicitly or by default. None is not allowed, and there is no fallback to random cell folds. The default n_folds=3 allows exploratory selection on four-sample data when each sample contains both classes; this differs from the old R default of five folds.
- StratifiedGroupKFold is used, and each sample goes into one fold as a whole. At most 32 deterministic layouts are tried for feasibility, **checking only class coverage, not fit quality**. The number of folds is not reduced and folds are not skipped silently. Both training and test folds must contain both classes.
- When there are fewer samples than folds, not enough samples carrying either class, no valid layout can be built, or all predictors are constant in a training fold, the candidate table is kept and marked explicitly as not evaluable. Do not read "could not be evaluated" as "no signal".
- StandardScaler is fitted only on the training fold, and the test fold is only transformed; the final coefficient model is fitted separately on the full data. There is no leakage from standardizing the full data before CV.
- `class_balance=True` (default) makes the total weights of the two classes in the training fold equal, with equal weights for cells within a class; the validation deviance is class-balanced in the same way. `False` gives equal cell weights. Neither **gives equal sample weights**. Splitting folds by sample prevents samples from crossing folds, but does not remove the cell weight of large samples in the fitting objective.
- Elastic net requires a complete raw AUC. Any NA/Inf/negative value raises an explicit error; missing values are not imputed, and rows/columns are not dropped silently. The user must explicitly choose a suitable complete matrix upstream.

### Parameter selection and coefficients (sklearn backend)

The backend is `LogisticRegression(penalty='elasticnet', solver='saga')`. alpha is the L1 mixing ratio, in the range `(0,1]`; pure ridge does no sparse selection.

cs is a positive finite candidate grid of scikit-learn's **inverse penalty**. It is not glmnet's lambda and cannot be converted numerically and presented as equivalent. The validation deviance of each C is twice the binary log loss; folds are averaged with equal weight, and SE is the between-fold SD/√(number of folds).

- `selection_rule='min'`: the smallest mean validation deviance.
- `'1se'`: within the best value plus its SE, choose the smallest C, that is the strongest penalty. This is not a bit-identical implementation of R lambda.1se.

All full-data coefficients are converted back to the original raw AUC scale, and the intercept is restored accordingly and stored in cv_summary. `enet_coef` is the mean over all requested repeats (including true zero coefficients); `enet_selection_frequency` is the number of non-zero repeats / the number of requested repeats. The direction across repeats may be positive, negative, mixed or zero. A regulon is selected only when it reaches the frequency threshold and is non-zero at least once; there is no top-N truncation. The original-scale coefficient sizes of different regulons should not be compared directly with each other.

If any requested repeat fails/does not converge, the overall frequency/coef summary of that group stays NA with selected=False; the denominator is not changed quietly to the number of successful repeats. The coefficients and actual CV paths of successful repeats are still kept for review.

Returns:
- `df`: all regulon × celltype rows, including constant, unselected and non-evaluable rows.
- `candidates`, `regulon_names`: the explicitly selected subset and the unique IDs.
- `repeat_coefficients`: full-data original-scale coefficients of successful repeats.
- `cv_summary`: per repeat, the selected C, deviance, SE, original-scale intercept and reason.
- `cv_path`: the validation deviance for each C × fold that was actually completed.
- `fold_assignments`: repeat, target group, barcode, sample and fold, so sample leakage can be checked directly.
- `diagnostics`: per group, the number of completed/requested repeats, whether it is evaluable and why.
- `settings`: the actual backend, seed, penalty grid, preprocessing, weights and inference boundaries.

These are **tuning CV and selection sensitivity within the current dataset**, not external test-set performance, stability across independent patients or causal effects. No nested CV, correction for repeated measurements of patients, or condition attribution is done. If several sequencing samples come from the same patient, pass a patient-level ID so that the patient does not cross folds. When there are not enough folds, accept the not-evaluable conclusion instead of splitting cells to make up replicates.

## Example and entry points

A complete synthetic example: [regulon_response_and_enet_example.py](../examples/regulon_response_and_enet_example.py). Run it from the project root:

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -B examples/regulon_response_and_enet_example.py
```

With the existing `>>>` compiler, the AUC can be the first argument; metadata and the design remain explicit arguments.

This module does not merge results into integrate_pyscenic_evidence automatically, and it does not change its HC + PT definition of Tier1.
