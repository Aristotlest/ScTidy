# Regulon pseudotime and evidence (Module6 batch2)

Two independent pure DataFrame pseudotime APIs (plus the separate R-parity `analyze_pyscenic_pseudotime_by_cell`, described below) consume saved cells×regulons AUC and barcode-indexed metadata; `integrate_pyscenic_evidence` (R port, below) combines a candidate table with the `analyze_pyscenic_pseudotime_by_cell` association table. They neither infer/recompute pseudotime or State nor run R, Scanpy, Monocle, GRN/AUCell, plots, IO, or autosave. Existing [global HC/candidate APIs](REGULON_ANALYSIS.md) are unchanged. HC means hierarchical clustering, not high confidence. The complete linear synthetic example is [regulon_pseudotime_workflow.ipynb](../examples/regulon_pseudotime_workflow.ipynb).

```python
from sctidy.regulon.pseudotime import analyze_pyscenic_pseudotime_by_sample, summarize_pyscenic_pseudotime
from sctidy.regulon.evidence import integrate_pyscenic_evidence

analyze_pyscenic_pseudotime_by_sample(auc, metadata, *, cell_type_column='celltype', state_column='State', pseudotime_column='Pseudotime', sample_column='sample_id', level='state', min_cells_for_association=20, min_abs_rho=0.3, min_samples=2, min_pt_coverage=0.5, n_coverage_bins=4, min_covered_bins=3, min_shared_pt_coverage=0.5, min_shared_bins=3, cell_policy='exact')
summarize_pyscenic_pseudotime(auc, metadata, *, cell_type_column='celltype', state_column='State', pseudotime_column='Pseudotime', sample_column='sample_id', level='sample', binning='equal_width', n_bins=4, min_cells_per_bin=20, group_weighting='sample_balanced', cell_policy='exact')
integrate_pyscenic_evidence(table, pseudotime=None, *, hc_min_gap=0, hc_require_candidate=True, hc_require_module=True, pseudotime_require_dynamic=True)

# R-parity cell-level variant (separate function; the three APIs above are unchanged)
from sctidy.regulon.pseudotime import analyze_pyscenic_pseudotime_by_cell
analyze_pyscenic_pseudotime_by_cell(auc, metadata, *, cell_type_column='celltype', state_column='State', pseudotime_column='Pseudotime', sample_column='sample_id', min_cells_for_association=20, min_cells_per_bin=20, min_pt_range=0.0, min_abs_rho=0.3, fdr_cutoff=0.05, row_cluster_k=None, row_distance_method='euclidean', row_hclust_method='complete', cell_policy='exact')
```

The signature lines above are API notation, not executable calls. Ordinary calls use the AUC first and metadata second. The existing compiler supports `auc >>> analyze_pyscenic_pseudotime_by_sample(metadata)` and `candidates >>> integrate_pyscenic_evidence(pt_r)` without a new facade, configuration object, or Result class.

## Inputs and coordinates

- AUC is real numeric, nonnegative, finite or NA; zero is valid. No string coercion, boolean/complex AUC, infinity, signed-regulon aliasing, or guessed orientation. Barcode sets must match exactly and be unique nonblank strings. Computation aligns AUC to metadata order.
- Group/sample labels are nonmissing nonblank strings. An explicit sample column is required; `sample_id` labels do **not** prove independent patients or biological replicates.
- State accepts nonblank strings or finite real numbers, including zero, preserving numeric/nullable/categorical dtype and unused category levels. Missing, bool, nonfinite and mixed Python-equal colliding label types are rejected. No State is guessed from DPT/PAGA or branch annotations.
- PT is real numeric dtype, finite or nullable NA. Original zero/negative coordinates are preserved, without normalization, truncation, direction correction or root inference. Infinity is an error. Reference spans that overflow float64 are explicitly rejected.
- Every observed group×State pair uses **all finite metadata PT** for reference endpoints L/U, even when a regulon has missing endpoint AUC. Unused categorical combinations are not fabricated. Full input metadata remain unchanged with the caller, not copied into attrs.

## Descriptive monotonic association

The defaults below are configurable descriptive prioritization rules, **not universally validated thresholds or statistical inference**. Every observed pair×global observed sample×regulon is returned at sample level, including absent samples with known total/valid counts zero. Valid cells have both finite PT and observed AUC for that regulon.

For each sample, valid count must be at least 20, valid observed span/(U−L) at least .5, and at least 3 of 4 equal-width reference bins actually occupied. Internal boundaries fall right; U belongs to the final bin. Bin occupancy uses actual cells, not the endpoint envelope. Constant/all-NA reference gives undefined span/bin statistics, not 100% or zero. Sample rho uses actual `scipy.stats.spearmanr` on the full valid sample, only with sufficient cells and nonconstant PT/AUC. Undefined rho remains NA, never fake zero. Pooled rho is descriptive and never qualifies main evidence.

All coverage-adequate samples are retained in the main rule; weak, reversed or constant effects are **not** removed to select a good subset. If at least two are adequate, I=[max(sample lower), min(sample upper)]. Shared span is max(0,width(I))/(U−L). Shared bins are the intersection, over **all** adequate samples, of actual occupied reference bins using only cells within I. Nonpositive I width gives shared span/bins zero. Fewer than two adequate samples gives both shared statistics NA.

Main requires at least `min_samples` adequate samples (hard lower bound 2), shared span≥.5, shared bins≥3, and **every** adequate sample finite rho with abs(rho)≥.3 and the same nonzero sign. Correlations remain fitted over each full valid sample, not refitted inside I. Therefore passing this rule does **not** prove locally identical trends on the common domain. Reference endpoints are outlier-sensitive; occupied wide bins do not prove continuous coverage. There is no hidden minimum-20-cells-per-common-bin constraint.

Support is `multi_sample_main` when main passes, otherwise `single_sample_exploratory` for exactly one adequate sample (even a weak/undefined effect), `multi_sample_exploratory` for ≥2, or `insufficient_support` for zero. `analyze_pyscenic_pseudotime_by_sample` itself emits no cell p/BH/FDR statistics (see `analyze_pyscenic_pseudotime_by_cell`). U-shaped or other nonmonotonic dynamics can yield rho zero despite genuine variation; this is a monotonic-association blind spot, not proof of no dynamics. Nonmonotonic tests and local trajectory HC remain future work; no fake `pt_module` or alias to the global HC module is emitted.

Numeric arguments reject bool, string, NaN/Inf and out-of-bounds values before computation: association minimum≥3, samples≥2, coverage bins≥2, occupied thresholds in [1,K], rho/coverage fractions in (0,1]. Curves require positive integer `n_bins` and `min_cells_per_bin`, including unused `n_bins` in equal-count mode.

### Stable association schema

State (`level='state'`):

`regulon, cell_group, State, pt_n_cells_total, pt_n_cells_valid, pt_n_samples_valid, pt_n_samples_adequate, pt_reference_min, pt_reference_max, pt_rho_pooled, pt_shared_span_fraction, pt_shared_bins, pt_support_level, pt_main_eligible, pt_reason`.

Sample (`level='sample'`):

`regulon, cell_group, State, sample_id, pt_n_cells_total, pt_n_cells_valid, pt_reference_min, pt_reference_max, pt_min, pt_max, pt_span_fraction, pt_covered_bins, pt_rho, pt_coverage_adequate, pt_reason`.

Rows follow regulon column order, observed pair first-appearance order, and global sample first-appearance order. Label columns preserve metadata dtype. Counts use nullable Int64, undefined continuous statistics float NA, flags nonmissing bool. All-NA PT still retains the full association grid. `pt_reason` is NA on success, otherwise comma-separated failures in fixed order:

- Sample: `insufficient_cells, no_reference_pt, constant_pseudotime, constant_auc, insufficient_span, insufficient_bins` (only applicable failures included).
- State: `insufficient_adequate_samples, insufficient_shared_span, insufficient_shared_bins, undefined_sample_rho, weak_sample_effect, discordant_sample_direction`. Shared failures are not evaluated with fewer than two adequate samples.

## Curves

Equal-width is default: one metadata pair reference and shared boundaries across all samples/regulons, including empty bins. Constant PT is one degenerate bin. All-NA PT produces zero curve rows with stable typed schema. The endpoints `pt_bin_min/max` describe the metadata-defined bin domain (equal-width boundaries, equal-count observed extrema), **not** an observed curve point. Only `pt_mean` is the actual mean PT of the same valid cells used for `mean_auc`; no bin center/index or regulon-level representative PT is substituted. Per-regulon missingness never rebuilds bins. Empty/inadequate bins have true valid counts and NA means, never zero-filled means.

Sample curves require at least `min_cells_per_bin` valid cells per regulon×sample×bin. Group `sample_balanced` uses those qualifying samples equally for **both** PT and AUC coordinates. Group valid counts include all valid cells, including those in nonparticipating samples; `pt_n_samples_participating` reports contributors separately. Explicit `group_weighting='pooled'` uses direct valid-cell means and qualifies by pooled valid count; it is not sample-balanced.

Optional equal-count sorts finite metadata PT by (PT, barcode). Sample level bins within each sample; group level first bins pooled pair metadata, then summarizes samples on those common bins, never averages unrelated sample bin IDs. Blocks have `min_cells_per_bin` cells with an undersized final block merged into the preceding block: 45/20→20,25; 40→20,20; 19→one inadequate bin. `n_bins` is validated but unused, recorded in scalar attrs. Ties are allowed and PT coordinates can be equal, not strictly increasing. Curve bins are **not** independent replicates and never enter association eligibility or tiers.

Sample columns: `regulon, cell_group, State, sample_id, pt_bin, pt_bin_min, pt_bin_max, pt_n_cells_total, pt_n_cells_valid, pt_mean, mean_auc` (the sample column is `sample_id` whatever `sample_column` is). Group removes `sample_id` and adds `pt_n_samples_participating`.

## HC + pseudotime evidence integration (R port of `integrate_pyscenic_evidence.R`)

`table` is the native `select_pyscenic_candidates` output (every `analyze_pyscenic_modules()['df']` row plus candidate flags). R joins two tables (`analyze_pyscenic_modules()$df`, `select_pyscenic_candidates()$df`); the native candidate table already holds both, so it is the single HC base. Required columns (R name in brackets): `regulon`, `cell_group`, `hc_tree_eligible` [`hc_eligible`], `mean_auc`, `delta_auc`, `rss`, `module` [`hc_module`], `row_order`, `nearest_group_gap` [`hc_nearest_group_gap`], `candidate_exploratory` [`hc_candidate` = `hc_difference_candidate`]. Keys must be unique nonblank strings (R's join is one-to-one); logical flags may be missing (nullable boolean) and then count as False, as R `coalesce(..., FALSE)`.

`pseudotime` is the `analyze_pyscenic_pseudotime_by_cell` dict or its `association_df` (`regulon`, `cell_group` or legacy `celltype`, `pt_rho`, `pt_fdr`, `pt_dynamic`). The State-level table of `analyze_pyscenic_pseudotime_by_sample` lacks `pt_fdr`/`pt_dynamic` and is rejected.

- **HC evidence** = `hc_tree_eligible` AND (`candidate_exploratory` if `hc_require_candidate`) AND (non-NA `module` if `hc_require_module`) AND `nearest_group_gap > hc_min_gap` (strict; NA gap fails).
- **Pseudotime summary** per regulon×cell_group over all States: `pt_max_abs_rho` (max |rho|), `pt_min_fdr` (min FDR), NA when all values are NA or the extreme is non-finite; `pt_any_dynamic` = any State with `pt_dynamic` True (NA flags count as False). The two numeric summaries can come from different States and are descriptive; evidence uses `pt_any_dynamic`, or with `pseudotime_require_dynamic=False` a defined `pt_max_abs_rho`. HC rows without a pseudotime row get NA summaries (`pt_any_dynamic` NA); without `pseudotime` all are NA/False. Pseudotime pairs absent from `table` are dropped (R left join).
- **Tiers.** `evidence_count` = HC + pseudotime; `Tier1_both` (2), `Tier2_single_line` (1), `no_evidence` (0); `evidence_sources` `HC,pseudotime` / `HC` / `pseudotime` / `""`. Same-row co-occurrence is prioritization, not independent validation.
- **`hc_selection_rank`** is R's `select_pyscenic_candidates` rank (not a native column): within each cell_group, candidates ordered by RSS desc, `delta_auc` desc, regulon; NA for non-candidates. It equals the native `candidate_rank` of the same table.

Returns one dict like the R list: `integrated_df` (all input rows, order, index and columns, plus `hc_selection_rank`, `hc_evidence`, `pt_max_abs_rho`, `pt_min_fdr`, `pt_any_dynamic`, `pseudotime_evidence`, `evidence_count`, `evidence_tier`, `evidence_sources` in R order), `tier1_regulons`, `tier2_regulons` (rows of the tier ordered by `hc_selection_rank` with NA last, then regulon by code point or categorical code as R/dplyr C-locale `arrange`; stable; new RangeIndex) and `settings` (the four options, `has_pseudotime_data`, `n_total_rows`, `n_tier1`, `n_tier2`). Inputs are not modified (object values and attrs are deep-copied); nothing is saved.

Differences from R, all raising instead of coercing: output-name collisions (R would suffix `.x/.y` or overwrite), non-string or missing keys, non-boolean flags (R `%in% TRUE` / `coalesce` coercion), non-numeric rho/FDR/gap, and non-string legacy `celltype` (R `as.character`).

**Verification.** `tests/regulon/test_regulon_evidence_r_oracle.py` sources `integrate_pyscenic_evidence.R` unchanged (after `analyze_pyscenic_modules.R` and `analyze_pyscenic_pseudotime.R`) and runs the same synthetic data through the R and native pipelines for six parameter sets (defaults; no pseudotime; relaxed flags with `hc_min_gap` 0.004, `unique_highest`/`min_rss` candidates and a group without finite pseudotime; legacy `celltype` schema with negative gap threshold; cell mode without a sample column; `State` as sample column with a one-sample group removed by `min_consistency=0.5`, `min_comparable_samples=2`), plus perturbed R tables (cell mode; NA eligibility/module/gap/candidate/dynamic and infinite rho) fed to both, and 15 R error branches (`stop()` plus dplyr one-to-one join and `coalesce` type errors) that also raise in Python. Rows, keys, logicals with NA positions, integers, strings, appended column names/order, tier row order and settings match exactly; floats at rtol 1e-10. Synthetic CPU evidence only.

## R-parity cell-level analysis (`analyze_pyscenic_pseudotime_by_cell`)

This function replicates `analyze_pyscenic_pseudotime.R` and is separate from the sample-level APIs above, which keep their own contract. It returns one dict with exactly six keys: `association_df`, `sample_curve_df`, `trajectory_profile_df`, `trajectory_modules`, `diagnostics`, `settings`. The sample column of `sample_curve_df` is `sample_id` (R names it after its sample column).

- **Association.** One row per regulon×cell_group×State. Spearman rho and p-value come from raw cells that have finite pseudotime and finite AUC (`scipy.stats.spearmanr`, default arguments); binned means are never used for p-values. `pt_fdr` is a single BH pass over **all** tested rows, not per group. `pt_dynamic` requires `abs(rho) >= min_abs_rho`, `pt_fdr <= fdr_cutoff` and `pt_pt_range >= min_pt_range`. Exclusion reasons are checked in R order: `insufficient_cells`, `insufficient_pseudotime_range`, `constant_auc`, `constant_pseudotime`. Support levels are `multi_sample_descriptive`, `single_sample_exploratory` and `insufficient_support`.
- **Inference caveat.** Cells within a sample are not biological replicates, so p-values and FDR are exploratory cell-level quantities and conclusions stay descriptive.
- **Bins.** Cells are sorted by (pseudotime, barcode) within each cell_group×State, and bin id is `ceiling(rank / min_cells_per_bin)`. A group with fewer than `min_cells_per_bin` cells gets no bins. The **last bin can be smaller** than `min_cells_per_bin` (45 cells with 20 per bin give 20/20/5); this follows the R code, whose comment says the last bin may be larger. This differs from the tail merge in `summarize_pyscenic_pseudotime`. Pooled and per-sample profiles are for HC and plotting only.
- **Trajectory HC.** Local to each cell_group×State, on regulons flagged `pt_dynamic` with at least two finite bins and nonzero variance. `row_distance_method` accepts `euclidean`, `maximum`, `manhattan`; `row_hclust_method` accepts `complete`, `average`, `single`, `mcquitty`, `ward` (R `ward.D2`). Other R methods (including `correlation` distance, which R `dist` does not offer, and `centroid`/`median`/`ward.D`) raise `ValueError` rather than being approximated. Default k is `min(3, n_regulons)`; modules are renumbered by first appearance along the leaf order.
- **Verification.** `tests/regulon/test_regulon_pseudotime_r_oracle.py` compares against the R source on synthetic data for four parameter sets (6 tests passed). Rows are aligned by key; rho, FDR, profiles and module/row order match at rtol 1e-10, p-values at rtol 1e-8. Synthetic CPU evidence only; not run on real data. Its `association_df` (dict or table) is the pseudotime input of `integrate_pyscenic_evidence`.

## Differences from the source R concept

The user-authored R scripts supplied the analysis concepts. This implementation uses mature generic SciPy primitives, without copying GPL implementation boilerplate. It deliberately differs from R: exact barcodes instead of inferred orientation/intersection; no string-coerced labels/PT; all-adequate-sample common-domain support instead of pooled cell FDR; corrected equal-count tail merge; actual valid-set coordinates/counts; independent functions instead of lists/workflows; no local trajectory HC and no pooled cell FDR in the three APIs above (both are provided by `analyze_pyscenic_pseudotime_by_cell`); no cross-State max-rho/min-FDR evidence fusion in the two sample-level pseudotime APIs (`integrate_pyscenic_evidence` now follows the R any-State summary). Release/source redistribution authorization remains a separate review item. Synthetic CPU verification is implementation evidence only.
