# 内部依赖与稳定性边界

AST 依据为 [api_manifest.json](api_manifest.json)，`scripts/source_inventory.py` 可重新计算，测试逐项比对。以下是所有内部 from-import（包括函数内导入），不手写无环承诺；动态 compiler loader 还通过文件路径加载 pipeline，不只依赖 from-import 图。

公共 API 以 API_REFERENCE 为兼容契约；下划线 helper 是跨模块实现耦合，不是用户稳定接口。本文只盘点，不移动或重新导出 helper。

## 内部 from-import 边

- `differential_expression → sample_analysis`: `_column`, `_counts`, `_strings`, `check_sample_design`
- `differential_expression → single_cell`: `_columns`, `_copy_metadata`, `_ids`, `_validate`, `get_expression`
- `dimensionality → scanpy_workflow`: `_bool`, `_positive_int`, `_positive_real`, `_same_axis`, `_source`, `_target`
- `dimensionality → single_cell`: `_columns`, `_copy_metadata`, `_writable`
- `paired_differential_expression → differential_expression`: `_STATS`, `_label`, `_positive`
- `paired_differential_expression → sample_analysis`: `_column`, `_counts`, `_strings`, `check_sample_design`
- `paired_differential_expression → single_cell`: `_columns`, `_copy_metadata`, `_ids`, `_validate`, `get_expression`
- `sample_analysis → single_cell`: `_columns`, `_copy_metadata`, `_ids`, `_input_table`, `_table`, `_validate`
- `scanpy_workflow → sample_analysis`: `_column`, `_counts`, `_strings`
- `scanpy_workflow → single_cell`: `_columns`, `_copy_metadata`, `_detach_target_metadata`, `_ids`, `_writable`
- `visualization → scanpy_workflow`: `_source`
- `visualization → single_cell`: `_columns`, `_ids`, `_select`, `_validate`
- `sc_tidy_object → single_cell`: `_copy_metadata`, `_validate`, `get_embedding`, `get_expression`
- `object_io → sc_tidy_object`: `ScTidyObject`
- `object_io → r_object_bridge`: function-local `_read_r_adata`/`_read_r_object` (lazy R bridge)
- `sc_features → gene_annotation_db`: function-local `convert_gene_ids` (internal SQLite lookup; database path resolved only by `_internal_db_path`)

`tidy_table` 只含 pandas 元数据辅助（列校验 `_metadata_columns` 与 object metadata 深拷贝 `_copy_metadata`），不依赖 `single_cell`、AnnData 或 SciPy。`_tidy_frame` 是 tidy verbs 的纯 pandas 核心（选择器、`col` 表达式、条件、mutate、分组、排序、值函数与 slice/distinct/rename/join），只依赖 pandas/numpy 与 `tidy_table._copy_metadata`；`verbs` 在其上实现 AnnData/ScTidyObject 侧并懒加载 `single_cell`/`sc_tidy_object`。

### 基础第 3 项新增依赖

- `sc_qc → sample_analysis`: `_counts`（原样复用，保守 int64/非负整数校验与源 var 配对）。
- `sc_qc → single_cell`: `_validate`, `_copy_metadata`, `_detach_target_metadata`。
- `sc_qc → sc_features`: `_memory_only`（仅 eager 类型检查，不复制算法）。
- `sc_qc → sc_tidy_object`: 局部 `ScTidyObject`，保持 native/wrapper 同类型返回。
- `sc_tidy_object → sc_qc`: 局部 `calculate_qc`，wrapper 不复制实现。

`sc_qc` 的 `_source_name`, `_registry`, `_flag_masks` 为模块私有 helper；`_SETS`/`_OUTPUTS` 为私有输出契约常量。它不依赖 Scanpy QC 后端，不迁移或修改现有 helper。契约见 [CALCULATE_QC.md](CALCULATE_QC.md)；AST inventory 只枚举根目录真实 `.py` 模块，manifest 不再含任何无源码伪项。

### 基础第 4 项新增依赖

- `sc_qc_filter → single_cell`: `_validate`, `_ids`, `_copy_metadata`, `_detach_target_metadata`。
- `sc_qc_filter → sc_features`: `_memory_only`（仅 eager 类型检查，不访问表达值）。
- `sc_qc_filter → sc_tidy_object`: 局部 `ScTidyObject`，维持 native/wrapper 同类型返回。
- `sc_tidy_object → sc_qc_filter`: 局部 `filter_qc`，wrapper 只转发同一实现。

`sc_qc_filter` 不读取 X/layers/raw 表达值；只按 obs 中显式指标计算规则。native inplace 使用 AnnData 0.12 的 `_inplace_subset_obs`，这是文档化的私有兼容依赖；候选构造仍通过公开切片和现有 metadata detach helper 完成。

## 私有 helper 归属与调用方

职责按模块归属：pipeline 词法/AST lower；interactive compiler 加载、token 探测、提示符保护；single_cell ID/列/表转换/metadata 隔离及写候选；sample_analysis 样本支持、标签、counts；scanpy_workflow 参数/source/同轴/审计/copy；dimensionality 输出族/数值/图/候选提交；visualization 选取/标签/坐标/图形样式；DE 正整数/标签验证。以下列所有顶层私有函数、私有 class 和私有常量，调用方列为跨模块 from-import 消费者（“本模块”不代表函数每次均被调用）。nested closures/类方法不作可导入 helper。

### `differential_expression`

| helper | 责任归属 / 调用方 |
|---|---|
| `_positive` | differential_expression；paired_differential_expression |
| `_label` | differential_expression；paired_differential_expression |
### `dimensionality`

| helper | 责任归属 / 调用方 |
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

| helper | 责任归属 / 调用方 |
|---|---|
### `pipeline`

| helper | 责任归属 / 调用方 |
|---|---|
| `_Compiler` | pipeline |
| `_lex` | pipeline |
### `pipeline_interactive`

| helper | 责任归属 / 调用方 |
|---|---|
| `_load_compiler` | pipeline_interactive |
| `_tokens` | pipeline_interactive |
| `_has_pipeline` | pipeline_interactive |
| `_probe_source` | pipeline_interactive |
| `_prompt_stripper` | pipeline_interactive |
### `sample_analysis`

| helper | 责任归属 / 调用方 |
|---|---|
| `_column` | sample_analysis；differential_expression, paired_differential_expression, scanpy_workflow |
| `_strings` | sample_analysis；differential_expression, paired_differential_expression, scanpy_workflow |
| `_levels` | sample_analysis |
| `_support` | sample_analysis |
| `_counts` | sample_analysis；differential_expression, paired_differential_expression, scanpy_workflow |
### `scanpy_workflow`

| helper | 责任归属 / 调用方 |
|---|---|
| `_bool` | scanpy_workflow；dimensionality |
| `_start` | scanpy_workflow |
| `_audit` | scanpy_workflow |
| `_target` | scanpy_workflow；dimensionality |
| `_source` | scanpy_workflow；dimensionality, visualization |
| `_same_axis` | scanpy_workflow；dimensionality |
| `_positive_int` | scanpy_workflow；dimensionality |
| `_positive_real` | scanpy_workflow；dimensionality |
| `_warn_downstream` | scanpy_workflow |
| `_copy_uns_for_target` | scanpy_workflow |
| `_log_matrix` | scanpy_workflow |
### `single_cell`

| helper | 责任归属 / 调用方 |
|---|---|
| `_ids` | single_cell；differential_expression, paired_differential_expression, sample_analysis, scanpy_workflow, visualization |
| `_columns` | single_cell；differential_expression, dimensionality, paired_differential_expression, sample_analysis, scanpy_workflow, visualization |
| `_validate` | single_cell；differential_expression, paired_differential_expression, sample_analysis, visualization |
| `_select` | single_cell；visualization |
| `_names` | single_cell |
| `_copy_metadata` | single_cell；differential_expression, dimensionality, paired_differential_expression, sample_analysis, scanpy_workflow |
| `_detach_target_metadata` | single_cell；scanpy_workflow |
| `_table` | single_cell；sample_analysis |
| `_axis_table` | single_cell |
| `_embedding` | single_cell |
| `_input_table` | single_cell；sample_analysis |
| `_writable` | single_cell；dimensionality, scanpy_workflow |
| `_updated_column` | single_cell |
### `visualization`

| helper | 责任归属 / 调用方 |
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

## 潜在耦合（暂不迁移）

visualization 通过 scanpy_workflow 取 `_source`，并不实际调用 Scanpy；导入链仍经 single_cell 需要科学基础包。

paired 通过 differential_expression 引入 `_positive/_label/_STATS`，不调用旧独立 DE 模型；两个接口经 `_fit_deseq2` 调用内置原生 DESeq2 1.54.0 移植（`sctidy._vendor.deseq2`）。

from-import 不等于每条执行路径都会调用；外部 import/backend 和动态加载不由该轻量图完整描述。后续 helper 改动须同时回归所有消费者，不能把私有引用当作可自由更名。

### sc_doublets

复用 sample_analysis._counts、sc_features._memory_only、sc_qc._source_name/_registry
（只复用 counts kind/schema 验证，overwrite=True 绕过 QC 输出碰撞）、
single_cell._validate/_copy_metadata/_detach_target_metadata；删除复用
sc_qc_filter._candidate 的完整 feature/raw/categories 子集规则并恢复原 qc_filter audit，
不生成额外 QC filter 记录。新算法仅在 _scdblfinder；wrapper 局部转发公共实现。
原生 inplace 删除沿用 AnnData._inplace_subset_obs 的已知私有 API 边界。
