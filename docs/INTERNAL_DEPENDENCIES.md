# Internal dependencies and stability boundaries

The AST basis is [api_manifest.json](api_manifest.json); `scripts/source_inventory.py` can recompute it, and tests compare it item by item. Below are all internal from-imports (including imports inside functions); no acyclicity promise is written by hand. The dynamic compiler loader also loads pipeline by file path, so it does not depend only on the from-import graph.

The public API's compatibility contract is API_REFERENCE. Underscore helpers are implementation coupling between modules, not stable user interfaces. This page is an inventory; the allowed import direction between layers is in [MODULE_LAYERS.md](MODULE_LAYERS.md) and is enforced by `tests/test_module_layers.py`.

## Internal from-import edges

- `differential_expression → sample_analysis`: `_column`, `_counts`, `_strings`, `check_sample_design`
- `differential_expression → single_cell`: `_columns`, `_copy_metadata`, `_ids`, `_validate`, `get_expression`
- `dimensionality → scanpy_workflow`: `_bool`, `_positive_int`, `_positive_real`, `_same_axis`, `_source` (re-export of `single_cell._source`), `_target`
- `dimensionality → single_cell`: `_columns`, `_copy_metadata`, `_writable`
- `paired_differential_expression → differential_expression`: `_STATS`, `_label`, `_positive`
- `paired_differential_expression → sample_analysis`: `_column`, `_counts`, `_strings`, `check_sample_design`
- `paired_differential_expression → single_cell`: `_columns`, `_copy_metadata`, `_ids`, `_validate`, `get_expression`
- `sample_analysis → single_cell`: `_columns`, `_copy_metadata`, `_ids`, `_input_table`, `_table`, `_validate`
- `scanpy_workflow → sample_analysis`: `_column`, `_counts`, `_strings`
- `scanpy_workflow → single_cell`: `_columns`, `_copy_metadata`, `_detach_target_metadata`, `_ids`, `_writable`
- `visualization → single_cell`: `_columns`, `_ids`, `_select`, `_source`, `_validate`
- `sc_tidy_object → single_cell`: `_copy_metadata`, `_validate`, `get_embedding`, `get_expression`
- `object_io → sc_tidy_object`: `sctidy_object`
- `object_io → r_object_bridge`: function-local `_read_r_adata`/`_read_r_object` (lazy R bridge)
- `sc_features → gene_annotation_db`: function-local `convert_gene_ids` (internal SQLite lookup; database path resolved only by `_internal_db_path`)

`tidy_table` contains only pandas metadata helpers (the column check `_metadata_columns` and the object-metadata deep copy `_copy_metadata`) and does not depend on `single_cell`, AnnData or SciPy. `_tidy_frame` is the pure pandas core of the tidy verbs (selectors, `col` expressions, conditions, mutate, grouping, sorting, value functions and slice/distinct/rename/join). It depends only on pandas/numpy and `tidy_table._copy_metadata`. `verbs` builds the AnnData/sctidy_object side on top of it and lazily loads `single_cell`/`sc_tidy_object`.

### New dependencies for basic item 3

- `sc_qc → sample_analysis`: `_counts` (reused as is: conservative int64/non-negative integer checks and pairing with the source var).
- `sc_qc → single_cell`: `_validate`, `_copy_metadata`, `_detach_target_metadata`.
- `sc_qc → sc_features`: `_memory_only` (eager type check only; no algorithm is copied).
- `sc_qc → sc_tidy_object`: local `sctidy_object`, so native/wrapper inputs return the same type.
- `sc_tidy_object → sc_qc`: local `calculate_qc`; the wrapper does not copy the implementation.

`_source_name`, `_registry` and `_flag_masks` of `sc_qc` are module-private helpers; `_SETS`/`_OUTPUTS` are private output-contract constants. It does not depend on the Scanpy QC backend and does not move or modify existing helpers. The contract is in [CALCULATE_QC.md](CALCULATE_QC.md). The AST inventory enumerates only real `.py` modules in the root directory, and the manifest no longer contains any pseudo-entries without source.

### New dependencies for basic item 4

- `sc_qc_filter → single_cell`: `_validate`, `_ids`, `_copy_metadata`, `_detach_target_metadata`.
- `sc_qc_filter → sc_features`: `_memory_only` (eager type check only; expression values are not accessed).
- `sc_qc_filter → sc_tidy_object`: local `sctidy_object`, so native/wrapper inputs return the same type.
- `sc_tidy_object → sc_qc_filter`: local `filter_qc`; the wrapper only forwards to the same implementation.

`sc_qc_filter` does not read X/layers/raw expression values; it computes rules only from explicit metrics in obs. Native inplace uses AnnData 0.12 `_inplace_subset_obs`, a documented private compatibility dependency. Candidate construction still goes through public slicing and the existing metadata detach helper.

## Ownership and callers of private helpers

Responsibilities by module: pipeline does lexing/AST lowering; interactive handles compiler loading, token probing and prompt protection; single_cell handles ID/column/table conversion, metadata isolation and write candidates; sample_analysis handles sample support, labels and counts; scanpy_workflow handles parameters/source/same axis/audit/copy; dimensionality handles output families/numerics/graphs/candidate commit; visualization handles selection/labels/coordinates/plot style; DE handles positive-integer/label validation. Below are all top-level private functions, private classes and private constants. The callers column lists cross-module from-import consumers ("this module" does not mean the function is called every time). Nested closures/class methods are not counted as importable helpers.

### `differential_expression`

| helper | Owner / callers |
|---|---|
| `_positive` | differential_expression; paired_differential_expression |
| `_label` | differential_expression; paired_differential_expression |
### `dimensionality`

| helper | Owner / callers |
|---|---|
| `_start` | dimensionality |
| `_native_schema` | dimensionality |
| `_conflict` | dimensionality |
| `_numeric` | dimensionality |
| `_array` | dimensionality |
| `_graph` | dimensionality |
| `_graphs` | dimensionality |
| `_finish` | dimensionality |
| `_warn` | dimensionality |
### `paired_differential_expression`

| helper | Owner / callers |
|---|---|
### `pipeline`

| helper | Owner / callers |
|---|---|
| `_Compiler` | pipeline |
| `_lex` | pipeline |
### `pipeline_interactive`

| helper | Owner / callers |
|---|---|
| `_load_compiler` | pipeline_interactive |
| `_tokens` | pipeline_interactive |
| `_has_pipeline` | pipeline_interactive |
| `_probe_source` | pipeline_interactive |
| `_prompt_stripper` | pipeline_interactive |
### `sample_analysis`

| helper | Owner / callers |
|---|---|
| `_column` | sample_analysis; differential_expression, paired_differential_expression, scanpy_workflow |
| `_strings` | sample_analysis; differential_expression, paired_differential_expression, scanpy_workflow |
| `_levels` | sample_analysis |
| `_support` | sample_analysis |
| `_counts` | sample_analysis; differential_expression, paired_differential_expression, scanpy_workflow |
### `scanpy_workflow`

| helper | Owner / callers |
|---|---|
| `_bool` | scanpy_workflow; dimensionality |
| `_start` | scanpy_workflow |
| `_audit` | scanpy_workflow |
| `_target` | scanpy_workflow; dimensionality |
| `_source` | moved to single_cell (re-exported here); dimensionality |
| `_same_axis` | scanpy_workflow; dimensionality |
| `_positive_int` | scanpy_workflow; dimensionality |
| `_positive_real` | scanpy_workflow; dimensionality |
| `_warn_downstream` | scanpy_workflow |
| `_copy_uns_for_target` | scanpy_workflow |
| `_log_matrix` | scanpy_workflow |
### `single_cell`

| helper | Owner / callers |
|---|---|
| `_ids` | single_cell; differential_expression, paired_differential_expression, sample_analysis, scanpy_workflow, visualization |
| `_columns` | single_cell; differential_expression, dimensionality, paired_differential_expression, sample_analysis, scanpy_workflow, visualization |
| `_validate` | single_cell; differential_expression, paired_differential_expression, sample_analysis, visualization |
| `_select` | single_cell; visualization |
| `_source` | single_cell; scanpy_workflow (re-export), visualization |
| `_names` | single_cell |
| `_copy_metadata` | single_cell; differential_expression, dimensionality, paired_differential_expression, sample_analysis, scanpy_workflow |
| `_detach_target_metadata` | single_cell; scanpy_workflow |
| `_table` | single_cell; sample_analysis |
| `_axis_table` | single_cell |
| `_embedding` | single_cell |
| `_input_table` | single_cell; sample_analysis |
| `_writable` | single_cell; dimensionality, scanpy_workflow |
| `_updated_column` | single_cell |
### `visualization`

| helper | Owner / callers |
|---|---|
| `_start` | visualization |
| `_requests` | visualization |
| `_real` | visualization |
| `_numeric_selected` | visualization |
| `_expression` | visualization |
| `_column` | visualization |
| `_labels` | visualization |
| `_obs_column` | visualization |
| `_coordinates` | visualization |
| `_mpl` | visualization |
| `_new_axes` | visualization |
| `_point_style` | visualization |
| `_axes_labels` | visualization |
| `_continuous` | visualization |

## Shared checks

`_checks` (core) holds small argument checks that several modules had copied verbatim; the modules import them under their old private names. Checks that differ between modules stay local. See "Module layers and shared helpers" in [API_PARAMETER_DECISIONS.md](API_PARAMETER_DECISIONS.md).

`_boundary.sctidy_io` has two output modes: `wrap='always'` (default) converts results for user calls; `wrap='input'` converts them only when an argument held a scTidy type, so native calls stay native.

## Potential coupling (not moved for now)

paired imports `_positive/_label/_STATS` from differential_expression and does not call the old independent DE model. Both interfaces call the built-in native DESeq2 1.54.0 port (`sctidy._vendor.deseq2`) through `_fit_deseq2`.

A from-import does not mean every execution path calls it. External imports/backends and dynamic loading are not fully described by this lightweight graph. Later helper changes must be regression-tested against all consumers at the same time; private references must not be treated as freely renamable.

### sc_doublets

Reuses sample_analysis._counts, sc_features._memory_only, sc_qc._source_name/_registry
(only the counts kind/schema validation is reused; overwrite=True bypasses the QC output collision check),
and single_cell._validate/_copy_metadata/_detach_target_metadata. Removal reuses
the full feature/raw/categories subset rules of sc_qc_filter._candidate and restores the original qc_filter audit,
so no extra QC filter record is created. The new algorithm is only in _scdblfinder; the wrapper forwards locally to the public implementation.
Native inplace removal keeps the known private-API boundary of AnnData._inplace_subset_obs.
